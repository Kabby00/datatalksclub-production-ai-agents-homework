"""Audit and safely stop/delete Nebius resources to protect credits.

Default mode (no flags) is read-only audit. Pass explicit flags to delete resources:
  --stop-compute   Cancel active Jobs and delete Endpoints / Compute VMs
  --delete-jobs    Delete finished Serverless AI Jobs (COMPLETED/CANCELLED/FAILED)
  --empty-bucket   Delete all objects in the configured Object Storage bucket
  --delete-bucket  Also delete the Object Storage bucket itself (implies --empty-bucket)
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import boto3
import certifi
from dotenv import dotenv_values

import nebius.base.tls_certificates as _nebius_tls

_nebius_tls.get_system_certificates = lambda: certifi.where()

import nebius_serverless as ns  # noqa: E402
from nebius.api.nebius.ai.v1 import (  # noqa: E402
    CancelJobRequest,
    DeleteEndpointRequest,
    DeleteJobRequest,
    EndpointServiceClient,
    JobServiceClient,
    ListEndpointsRequest,
    ListJobsRequest,
)
from nebius.api.nebius.compute.v1 import (  # noqa: E402
    DeleteDiskRequest,
    DeleteInstanceRequest,
    DiskServiceClient,
    InstanceServiceClient,
    ListDisksRequest,
    ListInstancesRequest,
)
from nebius.api.nebius.storage.v1 import (  # noqa: E402
    BucketServiceClient,
    DeleteBucketRequest,
    ListBucketsRequest,
)
from nebius_serverless.core.session import get_sdk  # noqa: E402

COURSE_REPO = Path(__file__).resolve().parents[2] / "production-ai-agents-for-media-generation"
TERMINAL_JOB_STATES = {"COMPLETED", "CANCELLED", "CANCELED", "FAILED", "ERROR"}


def load_env() -> dict[str, str]:
    v3 = dotenv_values(COURSE_REPO / "03-batch-media-generation-at-scale" / ".env")
    v2 = dotenv_values(COURSE_REPO / "02-multi-agent-media-workflows" / "code" / ".env")
    return {
        k: (v3.get(k) or v2.get(k) or os.getenv(k) or "").strip()
        for k in (
            "BUCKET",
            "NEBIUS_PROJECT_ID",
            "NEBIUS_IAM_TOKEN",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "S3_ENDPOINT_URL",
        )
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Audit and clean up Nebius Serverless/Compute/Storage resources.")
    p.add_argument("--stop-compute", action="store_true", help="Cancel running Jobs; delete Endpoints, VMs, and Disks.")
    p.add_argument("--delete-jobs", action="store_true", help="Delete finished Serverless AI Jobs.")
    p.add_argument("--empty-bucket", action="store_true", help="Delete all objects in the S3 bucket.")
    p.add_argument("--delete-bucket", action="store_true", help="Empty and delete the S3 bucket.")
    args = p.parse_args()
    if args.delete_bucket:
        args.empty_bucket = True

    env = load_env()
    os.environ["NEBIUS_IAM_TOKEN"] = env["NEBIUS_IAM_TOKEN"]
    project = env["NEBIUS_PROJECT_ID"]
    bucket = env["BUCKET"]

    ns.configure(project=project)
    sdk = get_sdk(None)

    jc = JobServiceClient(sdk)
    ec = EndpointServiceClient(sdk)
    ic = InstanceServiceClient(sdk)
    dc = DiskServiceClient(sdk)
    bc = BucketServiceClient(sdk)

    # 1. Serverless AI Jobs
    jobs = jc.list(ListJobsRequest(parent_id=project)).wait().items
    print(f"Serverless Jobs: {len(jobs)}")
    for j in jobs:
        state = j.status.state.name
        print(f"  - {j.metadata.name} ({j.metadata.id}): {state}")
        if args.stop_compute and state not in TERMINAL_JOB_STATES and state != "CANCELLING":
            print(f"    -> cancelling {j.metadata.id}...")
            jc.cancel(CancelJobRequest(id=j.metadata.id)).wait()
        if args.delete_jobs and state in TERMINAL_JOB_STATES:
            print(f"    -> deleting finished job {j.metadata.id}...")
            jc.delete(DeleteJobRequest(id=j.metadata.id)).wait()

    # 2. Serverless AI Endpoints
    eps = ec.list(ListEndpointsRequest(parent_id=project)).wait().items
    print(f"Serverless Endpoints: {len(eps)}")
    for ep in eps:
        print(f"  - {ep.metadata.name} ({ep.metadata.id}): {ep.status.state.name}")
        if args.stop_compute:
            print(f"    -> deleting endpoint {ep.metadata.id}...")
            ec.delete(DeleteEndpointRequest(id=ep.metadata.id)).wait()

    # 3. Compute VMs & Disks
    vms = ic.list(ListInstancesRequest(parent_id=project)).wait().items
    print(f"Compute VMs / DevLabs: {len(vms)}")
    for vm in vms:
        print(f"  - {vm.metadata.name} ({vm.metadata.id}): {vm.status.state.name}")
        if args.stop_compute:
            print(f"    -> deleting VM {vm.metadata.id}...")
            ic.delete(DeleteInstanceRequest(id=vm.metadata.id)).wait()

    disks = dc.list(ListDisksRequest(parent_id=project)).wait().items
    print(f"Compute Disks: {len(disks)}")
    for d in disks:
        print(f"  - {d.metadata.name} ({d.metadata.id}): {d.status.state.name}")
        if args.stop_compute:
            print(f"    -> deleting disk {d.metadata.id}...")
            dc.delete(DeleteDiskRequest(id=d.metadata.id)).wait()

    # 4. Object Storage Bucket
    buckets = bc.list(ListBucketsRequest(parent_id=project)).wait().items
    print(f"Storage Buckets: {len(buckets)}")
    for b in buckets:
        region = b.status.region
        s3 = boto3.client(
            "s3",
            region_name=region,
            endpoint_url=env.get("S3_ENDPOINT_URL") or f"https://storage.{region}.nebius.cloud",
            aws_access_key_id=env["AWS_ACCESS_KEY_ID"],
            aws_secret_access_key=env["AWS_SECRET_ACCESS_KEY"],
        )
        keys = []
        total_bytes = 0
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=b.metadata.name):
            for obj in page.get("Contents", []):
                keys.append({"Key": obj["Key"]})
                total_bytes += obj["Size"]
        print(f"  - {b.metadata.name} ({b.metadata.id}, {region}): {len(keys)} objects ({total_bytes / (1024*1024):.2f} MB)")

        if args.empty_bucket and b.metadata.name == bucket and keys:
            print(f"    -> deleting {len(keys)} objects from {bucket}...")
            for start in range(0, len(keys), 1000):
                s3.delete_objects(Bucket=bucket, Delete={"Objects": keys[start : start + 1000]})
            print(f"    -> emptied {bucket}.")

        if args.delete_bucket and b.metadata.name == bucket:
            time.sleep(2)
            print(f"    -> deleting bucket {bucket} ({b.metadata.id})...")
            bc.delete(DeleteBucketRequest(id=b.metadata.id)).wait()
            print(f"    -> deleted bucket {bucket}.")

    if not any((args.stop_compute, args.delete_jobs, args.empty_bucket, args.delete_bucket)):
        print("\nRead-only audit complete. No resources were modified.")


if __name__ == "__main__":
    main()
