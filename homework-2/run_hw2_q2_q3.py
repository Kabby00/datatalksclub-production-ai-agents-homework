import asyncio
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import certifi
import dotenv
import nebius.base.tls_certificates as _tls
_tls.get_system_certificates = certifi.where
import nebius_serverless as ns
from pydantic_ai import Agent, ModelRetry

aws_dir = r"C:\Program Files\Amazon\AWSCLIV2"
if os.path.isdir(aws_dir) and aws_dir not in os.environ.get("PATH", ""):
    os.environ["PATH"] = aws_dir + os.pathsep + os.environ.get("PATH", "")

REPO = Path(r"c:\Users\User\OneDrive\Documents\DataTalks_Production AI Agents for Media Generation\production-ai-agents-for-media-generation")
CODE = REPO / "02-multi-agent-media-workflows" / "code"
sys.path.insert(0, str(CODE))
dotenv.load_dotenv(CODE / ".env", override=True)

ns.configure(project=os.environ["NEBIUS_PROJECT_ID"])

from agent_utils import NamedCallback, lesson_model
from gpu_utils import s3

IDEA = (
    "Leo's birthday card. Leo, 9, wished for a red bicycle. Show the bicycle with a big bow "
    "on its handlebars, on a green lawn on a sunny morning, with balloons tied to a fence "
    "behind it, in a whimsical children's-book style. "
    "No people, no faces, no text, no logos."
)
KEYFRAME_SIZE = (832, 480)
WORKER_IMAGE = "docker.io/mnrozhkov/santa-worker:v0.1.0"
BUCKET = os.environ["BUCKET"]
FINAL = {"COMPLETED", "FAILED", "ERROR", "CANCELLED"}
MAX_OPTIONS = 4

jobs = []
options = []
last_seconds = None
last_paths = []


def preempted(job) -> bool:
    details = job.record["status"].get("state_details") or {}
    return job.status == "ERROR" and details.get("code") == "Preempted"


def generate_keyframe_options(prompts: list[str]) -> list[str]:
    """
    Generate one image per prompt with sana, all in one GPU Job, and return their paths.
    Send 2 to 4 different prompts for the same idea.
    The Job starts a GPU, loads the model once, makes the images and stops by itself.
    It takes several minutes.
    """
    global last_seconds, last_paths
    if not 1 <= len(prompts) <= MAX_OPTIONS:
        raise ModelRetry(f"Send between 1 and {MAX_OPTIONS} prompts.")

    name = f"images-{datetime.now():%Y%m%d-%H%M%S}"
    local = Path("out/jobs") / name
    local.mkdir(parents=True, exist_ok=True)
    request = local / "request.json"
    width, height = KEYFRAME_SIZE
    request.write_text(
        json.dumps(
            {
                "kind": "images",
                "prompts": prompts,
                "width": width,
                "height": height,
                "out": f"/data/jobs/{name}",
            }
        )
    )

    started = time.monotonic()
    for attempt in (1, 2):
        job = ns.Job(
            name=f"{name}-{attempt}",
            image=WORKER_IMAGE,
            command=["python", "/job/job_gen.py", "/job/request.json"],
            gpu="h100",
            pricing="spot",
            timeout="1h",
            disk="500Gi",
            volumes=[f"s3://{BUCKET}:/data"],
            inject_files=[
                f"{CODE / 'job_gen.py'}:/job/job_gen.py",
                f"{request.resolve()}:/job/request.json",
            ],
        ).create()
        jobs.append(job)
        print(f"Created job {job.id}", flush=True)
        job.wait()
        if not preempted(job):
            break
        print(f"Job {job.id} was preempted: creating it once more", flush=True)
    seconds = time.monotonic() - started
    last_seconds = seconds
    print(f"Job seconds: {seconds:.2f}", flush=True)
    if job.status != "COMPLETED":
        raise RuntimeError(f"Job {job.id} ended {job.status}")

    files = [f"image-{i}.png" for i in range(len(prompts))]
    for f in [*files, "metrics.json"]:
        s3("cp", f"s3://{BUCKET}/jobs/{name}/{f}", str(local / f))
    paths = [str(local / f) for f in files]
    last_paths = paths
    options.extend(zip(paths, prompts, strict=True))
    return paths


def cancel_job(job) -> bool:
    job.get(quiet=True)
    if job.status in FINAL:
        return False
    job.cancel()
    return True


async def main():
    job_instructions = """
Write 6 different prompts for the idea and generate them with one call to
generate_keyframe_options. The call runs a GPU Job that takes several minutes
and costs money: call it only once.

Answer with the paths it returned.
""".strip()

    job_agent = Agent(
        name="job_agent",
        model=lesson_model(),
        tools=[generate_keyframe_options],
        output_type=list[str],
        instructions=job_instructions,
    )
    try:
        result = await job_agent.run(IDEA, event_stream_handler=NamedCallback(job_agent))
        print(f"Q2 len(options): {len(options)}", flush=True)
        if last_seconds is not None and last_paths:
            job_cost = last_seconds / 3600 * 2.07
            cost_per_image = job_cost / len(last_paths)
            print(f"Q3 seconds: {last_seconds:.2f}", flush=True)
            print(f"Q3 job_cost: ${job_cost:.4f}", flush=True)
            print(f"Q3 cost_per_image: ${cost_per_image:.4f}", flush=True)
        print(f"Q2 OUTPUT: {result.output}", flush=True)
    finally:
        for job in jobs:
            try:
                cancel_job(job)
            except Exception as e:
                print(f"cancel_job error: {e}", flush=True)


asyncio.run(main())
