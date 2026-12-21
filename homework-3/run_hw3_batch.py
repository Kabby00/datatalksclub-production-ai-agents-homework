"""Homework 3: Factory Scale Challenge — 200-order Spot batch controller.

Generates 200 personalized orange tabby kitten die-cut stickers on Nebius Serverless AI
Spot H100 GPUs, interrupts one shard mid-run, resumes with only missing orders,
verifies zero redraws & unchanged file fingerprints, reviews every saved picture
with Gemma 3 27B (Token Factory) against our custom sticker brief, enforces run
limits (budget, timeout, minimum judge pass rate), and writes summary.json.

Works natively on Windows via the Nebius Python SDK (`nebius` / `nebius-serverless`)
and `boto3` (S3) without requiring WSL or the `nebius` CLI binary.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import io
import json
import math
import os
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import boto3
import certifi
from dotenv import dotenv_values
from PIL import Image, ImageDraw

# Patch Nebius SDK system CA lookup on Windows so certifi is used natively.
import nebius.base.tls_certificates as _nebius_tls

_nebius_tls.get_system_certificates = lambda: certifi.where()

import nebius_serverless as ns  # noqa: E402
from nebius.api.nebius.ai.v1 import (  # noqa: E402
    CancelJobRequest,
    GetJobRequest,
    JobServiceClient,
)
from nebius.api.nebius.common.v1 import ListOperationsRequest  # noqa: E402
from nebius.api.nebius.storage.v1 import (  # noqa: E402
    BucketServiceClient,
    GetBucketByNameRequest,
)
from nebius_serverless.core.session import get_sdk  # noqa: E402

# Import course helpers from Module 1 & Module 3
HW3_DIR = Path(__file__).resolve().parent
COURSE_REPO = HW3_DIR.parents[1] / "production-ai-agents-for-media-generation"
MODULE1_CODE = COURSE_REPO / "01-consistent-media-generation-on-serverless-gpus" / "code"
MODULE3_CODE = COURSE_REPO / "03-batch-media-generation-at-scale" / "code"
for _p in (HW3_DIR, MODULE1_CODE, MODULE3_CODE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from batch_costs import review_picture, validate_png  # noqa: E402
from batch_inference import load_kids  # noqa: E402
from batch_jobs import (  # noqa: E402
    DISK_SIZE,
    JOB_TIMEOUT,
    PLATFORM,
    PNG_END,
    PRESET,
    TERMINAL,
    WORKER_IMAGE,
    Order,
    read_object,
    read_rows,
    write_shard,
)
from module2 import (  # noqa: E402
    INSTRUCTIONS,
    VISION_MODEL,
    LLMPrice,
    Review,
    check_judge_account,
    judge_model,
)
from pydantic_ai import Agent, PromptedOutput  # noqa: E402
from prepare_orders import featured_gift, sticker_brief  # noqa: E402
from run_limits import validate_order  # noqa: E402

ACTIVE_RUNNING_STATES = {"PROVISIONING", "STARTING", "RUNNING"}
JUDGE_PRICE = LLMPrice(input_per_m=0.10, output_per_m=0.30)  # google/gemma-3-27b-it live quote
PAUSE_WORKER_SCRIPT = MODULE3_CODE / "pause_worker.py"


def load_env() -> dict[str, str]:
    """Load Module 3 .env with fallback to Module 2 .env for shared credentials."""
    v3 = dotenv_values(COURSE_REPO / "03-batch-media-generation-at-scale" / ".env")
    v2 = dotenv_values(COURSE_REPO / "02-multi-agent-media-workflows" / "code" / ".env")
    merged: dict[str, str] = {}
    for key in (
        "BUCKET",
        "NEBIUS_PROJECT_ID",
        "NEBIUS_IAM_TOKEN",
        "NEBIUS_API_KEY",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "S3_ENDPOINT_URL",
        "NEBIUS_SUBNET_ID",
    ):
        val = (v3.get(key) or v2.get(key) or os.getenv(key) or "").strip()
        if val:
            merged[key] = val
    return merged


@dataclass
class BatchAdapter:
    """Adapter compatible with Module 3's `review_picture(batch, ...)` helper."""

    s3: Any
    bucket: str
    region: str
    bucket_id: str
    project: str
    run_id: str
    prefix: str
    folder: Path
    subnet: str | None = None


def build_adapter(env: dict[str, str], run_id: str) -> tuple[BatchAdapter, Any]:
    """Initialize Nebius SDK + S3 client and verify bucket access."""
    os.environ["NEBIUS_IAM_TOKEN"] = env["NEBIUS_IAM_TOKEN"]
    if "NEBIUS_API_KEY" in env:
        os.environ["NEBIUS_API_KEY"] = env["NEBIUS_API_KEY"]
    project = env["NEBIUS_PROJECT_ID"]
    bucket = env["BUCKET"]

    ns.configure(project=project)
    sdk = get_sdk(None)

    binfo = BucketServiceClient(sdk).get_by_name(
        GetBucketByNameRequest(parent_id=project, name=bucket)
    ).wait()
    region = binfo.status.region
    bucket_id = binfo.metadata.id

    endpoint_url = env.get("S3_ENDPOINT_URL") or f"https://storage.{region}.nebius.cloud"
    s3 = boto3.client(
        "s3",
        region_name=region,
        endpoint_url=endpoint_url,
        aws_access_key_id=env["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=env["AWS_SECRET_ACCESS_KEY"],
    )
    s3.head_bucket(Bucket=bucket)

    folder = HW3_DIR / "runs" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    prefix = f"runs/03-batch-media-generation-at-scale/{run_id}"
    adapter = BatchAdapter(
        s3=s3,
        bucket=bucket,
        region=region,
        bucket_id=bucket_id,
        project=project,
        run_id=run_id,
        prefix=prefix,
        folder=folder,
        subnet=env.get("NEBIUS_SUBNET_ID"),
    )
    return adapter, sdk


def job_dict(job_client: JobServiceClient, job_id: str) -> dict[str, Any]:
    """Fetch a Nebius Job as a plain JSON-style dict."""
    job = job_client.get(GetJobRequest(id=job_id)).wait()
    return json.loads(job.to_json(preserving_proto_field_name=True))


def job_finished_at(
    job_client: JobServiceClient,
    adapter: BatchAdapter,
    job_id: str,
    job_payload: dict[str, Any],
    *,
    fallback_key: str | None = None,
) -> datetime:
    """Return a Job's terminal timestamp (matching spot_resume.finished_time)."""
    status = job_payload.get("status", {})
    if status.get("finished_at"):
        return datetime.fromisoformat(status["finished_at"])
    state = status.get("state", "")
    if state in {"CANCELLED", "CANCELED", "FAILED", "ERROR"}:
        ops = job_client.operation_service().list(
            ListOperationsRequest(resource_id=job_id)
        ).wait()
        ops_dict = json.loads(ops.to_json(preserving_proto_field_name=True))
        if state in {"CANCELLED", "CANCELED"}:
            for op in ops_dict.get("operations", []):
                if (op.get("description") or "").lower() == "cancel job" and op.get("finished_at"):
                    return datetime.fromisoformat(op["finished_at"])
        for op in ops_dict.get("operations", []):
            if (op.get("description") or "").lower() == "create job" and op.get("finished_at"):
                return datetime.fromisoformat(op["finished_at"])
    if fallback_key is not None:
        head = adapter.s3.head_object(Bucket=adapter.bucket, Key=f"{adapter.prefix}/{fallback_key}")
        return head["LastModified"]
    return datetime.now(UTC)


def submit_spot_job(
    adapter: BatchAdapter,
    label: str,
    orders: list[Order],
    *,
    pause_after: int | None = None,
    dry_run: bool = False,
) -> str:
    """Submit one Spot H100 Job idempotently (reuses local receipt if already submitted)."""
    receipt = adapter.folder / f"{label}-job.json"
    if receipt.exists():
        saved = json.loads(receipt.read_text(encoding="utf-8"))
        if saved.get("job_id"):
            print(f"[reuse] {label} -> {saved['job_id']}", flush=True)
            return saved["job_id"]

    shard_csv = adapter.folder / f"{label}.csv"
    write_shard(shard_csv, orders)
    size_bytes = shard_csv.stat().st_size
    if size_bytes > 65536:
        raise ValueError(f"Shard {label}.csv is {size_bytes} bytes (> 64 KiB inject_files limit)")

    inject_files = [f"{shard_csv}:/inputs/kids.csv"]
    if pause_after is not None:
        command = [
            "python",
            "/app/pause_worker.py",
            "/inputs/kids.csv",
            f"/data/{adapter.prefix}/{label}",
            str(pause_after),
            str(len(orders)),
        ]
        inject_files.append(f"{PAUSE_WORKER_SCRIPT}:/app/pause_worker.py")
    else:
        command = [
            "python",
            "/app/batch_inference.py",
            "--kids",
            "/inputs/kids.csv",
            "--n",
            str(len(orders)),
            "--step",
            "text",
            "--step",
            "illustration",
            "--out",
            f"/data/{adapter.prefix}/{label}",
            "--region",
            adapter.region,
            "--platform",
            PLATFORM,
            "--preset",
            PRESET,
            "--billing",
            "preemptible",
        ]

    job = ns.Job(
        name=f"{adapter.run_id}-{label}",
        image=WORKER_IMAGE,
        command=command,
        platform=PLATFORM,
        preset=PRESET,
        pricing="spot",
        disk=DISK_SIZE,
        timeout=JOB_TIMEOUT,
        restart_attempts=0,
        inject_files=inject_files,
        volumes=[f"s3://{adapter.bucket}:/data:rw"],
        subnet_id=adapter.subnet,
        project=adapter.project,
    )
    job.dry_run()
    if dry_run:
        print(f"[dry-run OK] {label}: {len(orders)} orders ({size_bytes:,} bytes), pause_after={pause_after}")
        return f"dryrun-{label}"

    for attempt in range(1, 5):
        try:
            job.create()
            break
        except Exception as exc:
            if attempt == 4:
                raise
            print(
                f"[submit-retry] {label} attempt {attempt} failed ({exc}); waiting 15s...",
                flush=True,
            )
            time.sleep(15)
            # Recreate fresh Job wrapper for retry
            job = ns.Job(
                name=f"{adapter.run_id}-{label}",
                image=WORKER_IMAGE,
                command=command,
                platform=PLATFORM,
                preset=PRESET,
                pricing="spot",
                disk=DISK_SIZE,
                timeout=JOB_TIMEOUT,
                restart_attempts=0,
                inject_files=inject_files,
                volumes=[f"s3://{adapter.bucket}:/data:rw"],
                subnet_id=adapter.subnet,
                project=adapter.project,
            )
    job_id = job.id
    assert job_id, f"Nebius did not return a job id for {label}"
    receipt.write_text(
        json.dumps(
            {
                "label": label,
                "name": f"{adapter.run_id}-{label}",
                "job_id": job_id,
                "orders": [o["id"] for o in orders],
                "pause_after": pause_after,
                "submitted_at": datetime.now(UTC).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[submitted] {label} ({len(orders)} orders) -> {job_id}", flush=True)
    return job_id


def cancel_job_and_wait(
    job_client: JobServiceClient, job_id: str, label: str, interval: int = 5
) -> dict[str, Any]:
    """Cancel a running Job and poll until terminal."""
    payload = job_dict(job_client, job_id)
    state = payload["status"]["state"]
    if state not in TERMINAL and state not in {"CANCELLING", "CANCELING"}:
        print(f"[cancel] cancelling {label} ({job_id}, current state={state})", flush=True)
        try:
            job_client.cancel(CancelJobRequest(id=job_id)).wait()
        except Exception as exc:
            payload = job_dict(job_client, job_id)
            if payload["status"]["state"] not in TERMINAL:
                print(f"[cancel] warning: {exc}; continuing to poll state", flush=True)
    while True:
        payload = job_dict(job_client, job_id)
        state = payload["status"]["state"]
        print(f"[cancel-poll] {label} ({job_id}) -> {state}", flush=True)
        if state in TERMINAL:
            return payload
        time.sleep(interval)


def list_picture_keys(adapter: BatchAdapter, attempt_label: str) -> list[str]:
    """List illustration.png keys under one attempt prefix."""
    prefix = f"{adapter.prefix}/{attempt_label}/cards/"
    keys: list[str] = []
    paginator = adapter.s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=adapter.bucket, Prefix=prefix):
        for item in page.get("Contents", []):
            key = item["Key"]
            if key.endswith("/illustration.png"):
                keys.append(key)
    return sorted(keys)


def fingerprint_complete_pngs(adapter: BatchAdapter, attempt_label: str) -> dict[str, dict[str, str]]:
    """Verify every PNG in S3 is a complete 512x512 PNG with IEND and fingerprint it."""
    results: dict[str, dict[str, str]] = {}
    for key in list_picture_keys(adapter, attempt_label):
        obj = adapter.s3.get_object(Bucket=adapter.bucket, Key=key)
        with obj["Body"] as stream:
            data = stream.read()
        try:
            validate_png(data)
            if not data.endswith(PNG_END):
                raise ValueError("missing PNG end marker")
        except (OSError, ValueError, SyntaxError) as exc:
            print(f"[skip incomplete] {key}: {exc}", flush=True)
            continue
        order_id = key.split("/")[-2]
        results[order_id] = {
            "key": key,
            "sha256": hashlib.sha256(data).hexdigest(),
            "last_modified": obj["LastModified"].isoformat(),
            "bytes": str(len(data)),
        }
    return results


def save_json_both(adapter: BatchAdapter, filename: str, payload: Any) -> Path:
    """Save a JSON document locally (in run folder + HW3 dir if summary) and in S3."""
    text = json.dumps(payload, indent=2) + "\n"
    local_path = adapter.folder / filename
    local_path.write_text(text, encoding="utf-8")
    adapter.s3.put_object(
        Bucket=adapter.bucket,
        Key=f"{adapter.prefix}/{filename}",
        Body=text.encode("utf-8"),
        ContentType="application/json",
    )
    return local_path


def read_drawn_metrics(adapter: BatchAdapter, label: str) -> dict[str, Any] | None:
    """Read metrics_batch.json written by the Module 1 worker, if present."""
    raw = read_object(adapter.s3, adapter.bucket, f"{adapter.prefix}/{label}/metrics_batch.json")
    if raw is None:
        return None
    return json.loads(raw)


def estimate_live_gpu_usd(
    job_client: JobServiceClient,
    adapter: BatchAdapter,
    job_ids: dict[str, str],
    cached_final: dict[str, dict[str, Any]],
    spot_rate: float,
) -> float:
    """Estimate cumulative GPU spend across all created Jobs so far."""
    now = datetime.now(UTC)
    total_s = 0.0
    for label, jid in job_ids.items():
        payload = cached_final.get(label) or job_dict(job_client, jid)
        created = datetime.fromisoformat(payload["metadata"]["created_at"])
        state = payload["status"]["state"]
        if state in TERMINAL:
            end = job_finished_at(job_client, adapter, jid, payload)
        else:
            end = now
        total_s += max(0.0, (end - created).total_seconds())
    return total_s / 3600.0 * spot_rate


def gemma_judge() -> Agent:
    """Build Gemma 3 27B judge without a separate system/instructions message.

    Token Factory's Gemma 3 chat template enforces strict user/assistant role
    alternation, which rejects pydantic-ai v2.71's separate instructions message.
    We pass `module2.INSTRUCTIONS` directly at the top of `brief` instead.
    """
    response_format = {
        "type": "json_schema",
        "json_schema": {"name": "review", "schema": Review.model_json_schema()},
    }
    return Agent(
        judge_model(),
        output_type=PromptedOutput(Review),
        model_settings={"temperature": 0, "extra_body": {"response_format": response_format}},
        retries=0,
    )


async def review_orders_for_group(
    adapter: BatchAdapter,
    label: str,
    job_id: str,
    orders: list[Order],
    judge: Any,
    concurrency: int = 8,
) -> list[dict[str, Any]]:
    """Review all saved pictures in one shard concurrently using Module 3's review_picture."""
    sem = asyncio.Semaphore(concurrency)

    async def _one(order: Order) -> dict[str, Any]:
        async with sem:
            full_brief = f"{INSTRUCTIONS}\n\n{sticker_brief(order)}"
            return await review_picture(
                adapter,  # type: ignore[arg-type]
                label,
                job_id,
                order,
                judge,
                brief=full_brief,
            )

    return list(await asyncio.gather(*(_one(o) for o in orders)))


def build_sample_contact_sheet(
    adapter: BatchAdapter,
    order_sources: dict[str, tuple[str, Order]],
    verdicts_by_id: dict[str, str],
    dest: Path,
    sample_count: int = 20,
) -> None:
    """Download a representative sample of generated stickers and stitch a 5x4 contact sheet."""
    ordered_ids = sorted(order_sources.keys(), key=lambda x: int(x[1:]))
    step = max(1, len(ordered_ids) // sample_count)
    picked = ordered_ids[::step][:sample_count]

    cols = 5
    tile = 220
    pad = 14
    label_h = 34
    rows = math.ceil(len(picked) / cols)
    sheet = Image.new(
        "RGB",
        (cols * (tile + pad) + pad, rows * (tile + label_h + pad) + pad),
        (246, 247, 250),
    )
    draw = ImageDraw.Draw(sheet)

    for idx, oid in enumerate(picked):
        label, order = order_sources[oid]
        key = f"{adapter.prefix}/{label}/cards/{oid}/illustration.png"
        raw = read_object(adapter.s3, adapter.bucket, key)
        r, c = divmod(idx, cols)
        x = pad + c * (tile + pad)
        y = pad + r * (tile + label_h + pad)
        if raw:
            with Image.open(io.BytesIO(raw)) as img:
                thumb = img.convert("RGB").resize((tile, tile))
                sheet.paste(thumb, (x, y))
        primary, _, _ = featured_gift(order)
        verdict = verdicts_by_id.get(oid, "?")
        caption = f"{oid} {order['name']} [{verdict}]\n{primary[:28]}"
        draw.text((x + 2, y + tile + 4), caption, fill=(25, 25, 30))

    sheet.save(dest)
    print(f"[sheet] saved {dest} ({len(picked)} sample stickers)", flush=True)


def main(args: argparse.Namespace) -> None:
    env = load_env()
    for req in ("BUCKET", "NEBIUS_PROJECT_ID", "NEBIUS_IAM_TOKEN", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "NEBIUS_API_KEY"):
        if not env.get(req):
            raise RuntimeError(f"Missing required credential {req} in .env")

    csv_path = HW3_DIR / "kids_hw3.csv"
    orders = read_rows(csv_path)
    # Validate all 200 rows via Module 1 load_kids + Module 3 validate_order
    validated_kids = load_kids(len(orders), csv_path)
    if len(validated_kids) != 200:
        raise ValueError(f"Expected 200 orders, got {len(validated_kids)}")
    for order in orders:
        validate_order(order)
    print(f"[preflight] Validated {len(orders)} orders with load_kids & validate_order.", flush=True)

    adapter, sdk = build_adapter(env, args.run_id)
    job_client = JobServiceClient(sdk)
    print(f"[preflight] Bucket {adapter.bucket} ({adapter.region}), prefix {adapter.prefix}", flush=True)

    asyncio.run(check_judge_account())

    # Shard orders
    shard_size = args.shard_size
    groups: dict[str, list[Order]] = {}
    for idx, start in enumerate(range(0, len(orders), shard_size), start=1):
        groups[f"g{idx:02d}"] = orders[start : start + shard_size]
    group_labels = list(groups.keys())
    print(
        f"[plan] {len(groups)} groups of {shard_size} ({', '.join(group_labels)}), "
        f"max_parallel={args.max_parallel}, pause_group=g01 (after {args.pause_after} PNGs)",
        flush=True,
    )
    print(
        f"[limits] budget=${args.budget_usd:.2f}, deadline={args.deadline_min} min, "
        f"min_acceptance={args.min_acceptance:.0%}, spot_rate=${args.spot_rate:.2f}/hr, "
        f"on_demand=${args.on_demand_rate:.2f}/hr",
        flush=True,
    )

    # Pre-launch budget guard (expected GPU time for N+1 Jobs * ~8 min + 200 reviews)
    est_planned_gpu_usd = (len(groups) + 1) * (8.0 / 60.0) * args.spot_rate
    est_planned_judge_usd = len(orders) * 0.0003
    est_planned_total = est_planned_gpu_usd + est_planned_judge_usd
    print(
        f"[preflight] Expected run cost (~8 min/Job × {len(groups) + 1} Jobs + 200 reviews): "
        f"${est_planned_total:.3f} (budget ceiling: ${args.budget_usd:.2f})",
        flush=True,
    )
    if est_planned_total > args.budget_usd:
        raise RuntimeError(
            f"Planned estimate ${est_planned_total:.3f} exceeds budget_usd=${args.budget_usd:.2f}"
        )

    if args.dry_run:
        for lbl in group_labels:
            submit_spot_job(
                adapter,
                lbl,
                groups[lbl],
                pause_after=args.pause_after if lbl == "g01" else None,
                dry_run=True,
            )
        print("[dry-run] All shards validated cleanly. Pass --live to execute.", flush=True)
        return

    run_start_mono = time.monotonic()
    deadline_mono = run_start_mono + args.deadline_min * 60.0

    job_ids: dict[str, str] = {}
    job_order_lists: dict[str, list[Order]] = {}
    final_payloads: dict[str, dict[str, Any]] = {}
    observed_states: dict[str, str] = {}
    peak_parallel_observed = 0
    outcome = "completed"

    before_fingerprints: dict[str, dict[str, str]] = {}
    g01_interrupted = False
    g01_resume_submitted = False
    pending_groups = list(group_labels)

    try:
        # Submit initial wave up to max_parallel (including g01 pausing worker)
        while pending_groups or any(lbl not in final_payloads for lbl in job_ids):
            # 1. Check wall-clock deadline
            if time.monotonic() >= deadline_mono:
                outcome = "job_timeout"
                print("[limit] Run deadline exceeded; cancelling active Jobs.", flush=True)
                break

            # 2. Check budget ceiling
            live_gpu_usd = estimate_live_gpu_usd(
                job_client, adapter, job_ids, final_payloads, args.spot_rate
            )
            if live_gpu_usd >= args.budget_usd:
                outcome = "budget_limit"
                print(
                    f"[limit] Estimated GPU spend ${live_gpu_usd:.4f} reached budget ${args.budget_usd:.2f}",
                    flush=True,
                )
                break

            # 3. Launch pending shards while active slots < max_parallel
            active_now = [lbl for lbl in job_ids if lbl not in final_payloads]
            while pending_groups and len(active_now) < args.max_parallel:
                lbl = pending_groups.pop(0)
                jid = submit_spot_job(
                    adapter,
                    lbl,
                    groups[lbl],
                    pause_after=args.pause_after if lbl == "g01" else None,
                )
                job_ids[lbl] = jid
                job_order_lists[lbl] = groups[lbl]
                active_now.append(lbl)

            # 4. Poll every active Job
            running_in_poll = 0
            for lbl in list(job_ids.keys()):
                if lbl in final_payloads:
                    continue
                jid = job_ids[lbl]
                payload = job_dict(job_client, jid)
                state = payload["status"]["state"]
                if observed_states.get(lbl) != state:
                    elapsed_min = (time.monotonic() - run_start_mono) / 60.0
                    print(f"[{elapsed_min:5.1f}m] {lbl} ({jid}) -> {state}", flush=True)
                    observed_states[lbl] = state
                if state in ACTIVE_RUNNING_STATES:
                    running_in_poll += 1
                if state in TERMINAL:
                    final_payloads[lbl] = payload

            if running_in_poll > peak_parallel_observed:
                peak_parallel_observed = running_in_poll
                print(f"[parallel] New peak active Spot Jobs: {peak_parallel_observed}", flush=True)

            # 5. Controlled interruption of g01 once >= pause_after COMPLETE PNGs are in S3
            if "g01" in job_ids and not g01_interrupted:
                g01_keys = list_picture_keys(adapter, "g01")
                g01_state = observed_states.get("g01", "")
                ready_to_cancel = g01_state in TERMINAL or (
                    len(g01_keys) >= args.pause_after
                    and len(fingerprint_complete_pngs(adapter, "g01")) >= args.pause_after
                )
                if ready_to_cancel:
                    print(
                        f"[interrupt] g01 has {len(g01_keys)} verified PNGs in S3 (state={g01_state}). Cancelling g01...",
                        flush=True,
                    )
                    final_payloads["g01"] = cancel_job_and_wait(job_client, job_ids["g01"], "g01")
                    observed_states["g01"] = final_payloads["g01"]["status"]["state"]
                    before_file = adapter.folder / "before-resume.json"
                    if before_file.exists():
                        before_fingerprints = json.loads(before_file.read_text(encoding="utf-8"))
                        print(
                            f"[interrupt] Reusing existing before-resume.json with {len(before_fingerprints)} PNGs: "
                            f"{sorted(before_fingerprints)}",
                            flush=True,
                        )
                    else:
                        before_fingerprints = fingerprint_complete_pngs(adapter, "g01")
                        if not before_fingerprints:
                            raise RuntimeError("g01 stopped with 0 complete PNGs; cannot demonstrate resume.")
                        save_json_both(adapter, "before-resume.json", before_fingerprints)
                        print(
                            f"[interrupt] Saved before-resume.json with {len(before_fingerprints)} verified PNGs: "
                            f"{sorted(before_fingerprints)}",
                            flush=True,
                        )
                    g01_interrupted = True

                    # Queue g01-resume with ONLY the missing orders from g01
                    remaining_g01 = [o for o in groups["g01"] if o["id"] not in before_fingerprints]
                    print(
                        f"[resume] Preparing g01-resume for {len(remaining_g01)} missing orders "
                        f"(skipping {len(before_fingerprints)} already saved).",
                        flush=True,
                    )
                    if remaining_g01:
                        groups["g01-resume"] = remaining_g01
                        pending_groups.insert(0, "g01-resume")
                        g01_resume_submitted = True

            # 6. Auto-recover unexpected Spot preemption on any non-g01 shard
            for lbl in list(final_payloads.keys()):
                if lbl == "g01" or lbl.endswith("-retry"):
                    continue
                state = final_payloads[lbl]["status"]["state"]
                retry_lbl = f"{lbl}-retry"
                if state != "COMPLETED" and retry_lbl not in groups:
                    done_fp = fingerprint_complete_pngs(adapter, lbl)
                    missing = [o for o in job_order_lists[lbl] if o["id"] not in done_fp]
                    if missing:
                        print(
                            f"[spot-recovery] {lbl} ended {state} with {len(done_fp)}/{len(job_order_lists[lbl])} PNGs; "
                            f"queueing {retry_lbl} for {len(missing)} missing orders.",
                            flush=True,
                        )
                        groups[retry_lbl] = missing
                        pending_groups.append(retry_lbl)

            if pending_groups or any(lbl not in final_payloads for lbl in job_ids):
                time.sleep(args.poll_interval)

    finally:
        # Always cancel any non-terminal Jobs before exiting!
        for lbl, jid in job_ids.items():
            if lbl not in final_payloads:
                try:
                    final_payloads[lbl] = cancel_job_and_wait(job_client, jid, lbl)
                except Exception as exc:
                    print(f"[cleanup] Failed cancelling {lbl} ({jid}): {exc}", flush=True)

    # ---- Verify resume proof & unchanged fingerprints ----
    resume_metrics = read_drawn_metrics(adapter, "g01-resume") if g01_resume_submitted else None
    if resume_metrics and "steps" in resume_metrics and "illustration" in resume_metrics["steps"]:
        drawn_on_resume = sorted(
            resume_metrics["steps"]["illustration"]["latency_s"].keys(),
            key=lambda x: int(x[1:]),
        )
    else:
        drawn_on_resume = sorted(
            fingerprint_complete_pngs(adapter, "g01-resume").keys(),
            key=lambda x: int(x[1:]),
        )

    completed_before = sorted(before_fingerprints.keys(), key=lambda x: int(x[1:]))
    regenerated_ids = sorted(set(completed_before) & set(drawn_on_resume))

    # Re-verify original g01 PNG fingerprints after recovery
    after_g01_fingerprints = fingerprint_complete_pngs(adapter, "g01")
    fingerprints_unchanged = (
        set(after_g01_fingerprints.keys()) == set(before_fingerprints.keys())
        and all(
            after_g01_fingerprints[oid]["sha256"] == before_fingerprints[oid]["sha256"]
            and after_g01_fingerprints[oid]["last_modified"] == before_fingerprints[oid]["last_modified"]
            for oid in before_fingerprints
        )
    )
    print(
        f"[resume-proof] before={len(completed_before)}, drawn_on_resume={len(drawn_on_resume)}, "
        f"regenerated={len(regenerated_ids)}, fingerprints_unchanged={fingerprints_unchanged}",
        flush=True,
    )

    # ---- Collect all completed distinct PNGs across attempts ----
    # Order source map: order_id -> (attempt_label, order_row)
    order_sources: dict[str, tuple[str, Order]] = {}
    order_by_id = {o["id"]: o for o in orders}
    attempt_order = list(job_ids.keys())
    all_draw_latencies: list[float] = []
    job_timings: list[dict[str, Any]] = []

    for lbl in attempt_order:
        fp = fingerprint_complete_pngs(adapter, lbl)
        for oid in fp:
            if oid not in order_sources:
                order_sources[oid] = (lbl, order_by_id[oid])

        jid = job_ids[lbl]
        payload = final_payloads[lbl]
        created_dt = datetime.fromisoformat(payload["metadata"]["created_at"])
        fallback = "before-resume.json" if lbl == "g01" else None
        finished_dt = job_finished_at(job_client, adapter, jid, payload, fallback_key=fallback)
        elapsed_s = max(0.0, (finished_dt - created_dt).total_seconds())

        metrics = read_drawn_metrics(adapter, lbl)
        startup_and_load_s = None
        drawing_s = None
        if metrics and "steps" in metrics and "illustration" in metrics["steps"]:
            ill = metrics["steps"]["illustration"]
            lat_map = ill.get("latency_s", {})
            all_draw_latencies.extend(float(v) for v in lat_map.values())
            worker_start = datetime.fromisoformat(metrics["started_at"])
            startup_and_load_s = (worker_start - created_dt).total_seconds() + float(ill.get("load_s") or 0.0)
            drawing_s = sum(float(v) for v in lat_map.values())

        job_timings.append(
            {
                "label": lbl,
                "job_id": jid,
                "state": payload["status"]["state"],
                "created_at": created_dt.isoformat(),
                "finished_at": finished_dt.isoformat(),
                "elapsed_s": round(elapsed_s, 3),
                "startup_and_load_s": round(startup_and_load_s, 3) if startup_and_load_s is not None else None,
                "drawing_s": round(drawing_s, 3) if drawing_s is not None else None,
                "saved_pngs": len(fp),
                "requested_orders": len(job_order_lists[lbl]),
            }
        )

    # Also compute exact interval-overlap peak parallel from Nebius created/finished timestamps
    events: list[tuple[datetime, int]] = []
    for jt in job_timings:
        events.append((datetime.fromisoformat(jt["created_at"]), +1))
        events.append((datetime.fromisoformat(jt["finished_at"]), -1))
    events.sort(key=lambda x: (x[0], x[1]))
    cur_conc = 0
    peak_parallel_timestamps = 0
    for _, delta in events:
        cur_conc += delta
        peak_parallel_timestamps = max(peak_parallel_timestamps, cur_conc)
    peak_parallel_jobs = max(peak_parallel_observed, peak_parallel_timestamps)

    # ---- Review every completed PNG with Gemma 3 27B against custom sticker brief ----
    print(f"[judge] Reviewing {len(order_sources)} saved PNGs with Gemma 3 27B...", flush=True)
    all_reviews: list[dict[str, Any]] = []
    # Group by source label so review_picture reads the exact S3 key + job_id
    by_label: dict[str, list[Order]] = {}
    for oid in sorted(order_sources.keys(), key=lambda x: int(x[1:])):
        lbl, order = order_sources[oid]
        by_label.setdefault(lbl, []).append(order)

    async def _review_all() -> list[dict[str, Any]]:
        judge = gemma_judge()
        collected: list[dict[str, Any]] = []
        for lbl, group_orders in by_label.items():
            grp_reviews = await review_orders_for_group(
                adapter, lbl, job_ids[lbl], group_orders, judge, concurrency=args.judge_concurrency
            )
            collected.extend(grp_reviews)
            passed_so_far = sum(r["verdict"] == "PASS" for r in collected)
            reviewed_so_far = sum(r["verdict"] not in {"MISSING", "INVALID"} for r in collected)
            rate_so_far = passed_so_far / reviewed_so_far if reviewed_so_far else 0.0
            print(
                f"[judge] {lbl}: {sum(r['verdict'] == 'PASS' for r in grp_reviews)}/{len(grp_reviews)} PASS | "
                f"cumulative: {passed_so_far}/{reviewed_so_far} ({rate_so_far:.1%})",
                flush=True,
            )
        return collected

    all_reviews = asyncio.run(_review_all())

    verdict_counts = Counter(r["verdict"] for r in all_reviews)
    reviewed_count = sum(r["verdict"] not in {"MISSING", "INVALID"} for r in all_reviews)
    accepted_count = verdict_counts["PASS"]
    pass_rate = accepted_count / reviewed_count if reviewed_count else 0.0

    if outcome == "completed" and reviewed_count > 0 and pass_rate < args.min_acceptance:
        outcome = "acceptance_rate_below_minimum"

    # ---- Compute final wall time and total cost ----
    first_created = min(datetime.fromisoformat(jt["created_at"]) for jt in job_timings)
    final_end = datetime.now(UTC)
    actual_wall_min = round((final_end - first_created).total_seconds() / 60.0, 2)

    total_gpu_s = sum(jt["elapsed_s"] for jt in job_timings)
    total_gpu_hours = total_gpu_s / 3600.0
    gpu_usd = total_gpu_hours * args.spot_rate
    on_demand_usd = total_gpu_hours * args.on_demand_rate
    spot_saved_usd = on_demand_usd - gpu_usd

    tokens_in = sum(int(r.get("tokens_in", 0)) for r in all_reviews)
    tokens_out = sum(int(r.get("tokens_out", 0)) for r in all_reviews)
    judge_usd = JUDGE_PRICE.cost(tokens_in, tokens_out)
    total_cost_usd = round(gpu_usd + judge_usd, 4)

    # Latency stats (p50, p95) across all drawn images from metrics_batch.json
    p50_s = round(statistics.median(all_draw_latencies), 3) if all_draw_latencies else None
    p95_s = (
        round(sorted(all_draw_latencies)[max(0, math.ceil(0.95 * len(all_draw_latencies)) - 1)], 3)
        if all_draw_latencies
        else None
    )

    # ---- Build exact Homework 3 summary.json ----
    summary = {
        "records": len(orders),
        "completed_records": len(order_sources),
        "outcome": outcome,
        "job_ids": [job_ids[lbl] for lbl in attempt_order],
        "peak_parallel_jobs": peak_parallel_jobs,
        "actual_wall_min": actual_wall_min,
        "total_cost_usd": total_cost_usd,
        "accepted_illustrations": accepted_count,
        "reviewed_illustrations": reviewed_count,
        "completed_before_interruption": completed_before,
        "generated_on_resume": drawn_on_resume,
        "regenerated_count": len(regenerated_ids),
    }

    save_json_both(adapter, "summary.json", summary)
    (HW3_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    detailed = {
        "run_id": adapter.run_id,
        "bucket": adapter.bucket,
        "region": adapter.region,
        "prefix": adapter.prefix,
        "platform": PLATFORM,
        "preset": PRESET,
        "worker_image": WORKER_IMAGE,
        "limits": {
            "budget_usd": args.budget_usd,
            "job_timeout": JOB_TIMEOUT,
            "deadline_min": args.deadline_min,
            "min_acceptance": args.min_acceptance,
        },
        "pricing": {
            "spot_usd_per_hour": args.spot_rate,
            "on_demand_usd_per_hour": args.on_demand_rate,
            "judge_model": "google/gemma-3-27b-it",
            "judge_usd_per_million": JUDGE_PRICE.model_dump(),
            "rate_date": datetime.now(UTC).strftime("%Y-%m-%d"),
        },
        "costs": {
            "total_gpu_seconds": round(total_gpu_s, 2),
            "total_gpu_hours": round(total_gpu_hours, 4),
            "gpu_spot_usd": round(gpu_usd, 4),
            "gpu_on_demand_usd": round(on_demand_usd, 4),
            "spot_saved_usd": round(spot_saved_usd, 4),
            "judge_tokens_in": tokens_in,
            "judge_tokens_out": tokens_out,
            "judge_usd": round(judge_usd, 4),
            "total_cost_usd": total_cost_usd,
            "cost_per_accepted_usd": round(total_cost_usd / accepted_count, 5) if accepted_count else None,
        },
        "quality": {
            "verdicts": dict(verdict_counts),
            "pass_rate_pct": round(pass_rate * 100.0, 2),
            "p50_draw_s": p50_s,
            "p95_draw_s": p95_s,
        },
        "resume_proof": {
            "interrupted_group": "g01",
            "interrupted_job_id": job_ids.get("g01"),
            "resume_job_id": job_ids.get("g01-resume"),
            "completed_before_interruption": completed_before,
            "generated_on_resume": drawn_on_resume,
            "regenerated_ids": regenerated_ids,
            "regenerated_count": len(regenerated_ids),
            "original_fingerprints_unchanged": fingerprints_unchanged,
            "before_resume_fingerprints": before_fingerprints,
        },
        "jobs": job_timings,
        "summary": summary,
        "reviews": all_reviews,
    }
    save_json_both(adapter, "detailed_report.json", detailed)
    (HW3_DIR / "detailed_report.json").write_text(
        json.dumps(detailed, indent=2) + "\n", encoding="utf-8"
    )

    # Build a 20-sticker visual contact sheet from S3
    verdicts_by_id = {r["id"]: r["verdict"] for r in all_reviews}
    build_sample_contact_sheet(
        adapter, order_sources, verdicts_by_id, HW3_DIR / "sample-stickers-sheet.png"
    )

    print("\n================ HOMEWORK 3 SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(
        f"GPU Spot: ${gpu_usd:.4f} (saved ${spot_saved_usd:.4f} vs on-demand ${on_demand_usd:.4f}) | "
        f"Judge: ${judge_usd:.4f} | Total: ${total_cost_usd:.4f}",
        flush=True,
    )
    print(
        f"Quality: {accepted_count}/{reviewed_count} PASS ({pass_rate:.1%}) | "
        f"p50={p50_s}s, p95={p95_s}s | Fingerprints unchanged: {fingerprints_unchanged}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Homework 3 200-order Spot batch.")
    p.add_argument("--run-id", default="hw3-kittens-01", help="Lowercase run ID (2-37 chars)")
    p.add_argument("--shard-size", type=int, default=50, help="Orders per shard (50 -> 4 shards, 25 -> 8 shards)")
    p.add_argument("--max-parallel", type=int, default=4, help="Max Spot Jobs running at once")
    p.add_argument("--pause-after", type=int, default=5, help="Pictures drawn by g01 before pausing for cancel")
    p.add_argument("--budget-usd", type=float, default=4.00, help="Application spending limit in USD")
    p.add_argument("--deadline-min", type=float, default=90.0, help="Overall run deadline in minutes")
    p.add_argument("--min-acceptance", type=float, default=0.50, help="Minimum judge acceptance rate (0..1)")
    p.add_argument("--spot-rate", type=float, default=0.85, help="Spot H100 USD/hr (eu-north1)")
    p.add_argument("--on-demand-rate", type=float, default=4.50, help="On-demand H100 USD/hr (eu-north1)")
    p.add_argument("--poll-interval", type=int, default=10, help="Seconds between Job status polls")
    p.add_argument("--judge-concurrency", type=int, default=8, help="Concurrent Token Factory review requests")
    p.add_argument("--live", action="store_true", help="Actually submit paid Spot Jobs (default is dry-run)")
    args = p.parse_args()
    args.dry_run = not args.live
    return args


if __name__ == "__main__":
    main(parse_args())
