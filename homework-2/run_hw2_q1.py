import asyncio
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Literal

import certifi
import dotenv
import nebius.base.tls_certificates as _tls
_tls.get_system_certificates = certifi.where
import nebius_serverless as ns
from pydantic_ai import Agent, ModelRetry

REPO = Path(r"c:\Users\User\OneDrive\Documents\DataTalks_Production AI Agents for Media Generation\production-ai-agents-for-media-generation")
CODE = REPO / "02-multi-agent-media-workflows" / "code"
sys.path.insert(0, str(CODE))
dotenv.load_dotenv(CODE / ".env", override=True)

ns.configure(project=os.environ["NEBIUS_PROJECT_ID"])

from agent_utils import NamedCallback, lesson_model
from gen import ImageGenerator

IDEA = (
    "Leo's birthday card. Leo, 9, wished for a red bicycle. Show the bicycle with a big bow "
    "on its handlebars, on a green lawn on a sunny morning, with balloons tied to a fence "
    "behind it, in a whimsical children's-book style. "
    "No people, no faces, no text, no logos."
)
SANA_MODEL = "Efficient-Large-Model/Sana_1600M_1024px_diffusers"

endpoints = {}
running_since = {}
images = []


def start_endpoint(model: Literal["sana"]) -> str:
    """
    Start a GPU endpoint for the model and wait until it's ready.
    sana generates images. It takes several minutes. A running endpoint is reused.
    """
    endpoint = endpoints.get(model)
    if endpoint is None:
        name = f"agent-sana-{datetime.now():%Y%m%d-%H%M%S}"
        endpoint = ns.Endpoint(
            name=name,
            image="cr.eu-north1.nebius.cloud/e00gw2b7v3pxetvpy7/sana-serve:d315ae1",
            port=8000,
            gpu="h100",
            pricing="spot",
            disk="500Gi",
            shm="16Gi",
        ).create()
        endpoints[model] = endpoint
        running_since[model] = time.monotonic()
        print(f"Created {name}: {endpoint.id}", flush=True)
    elif model not in running_since:
        endpoint.start()
        running_since[model] = time.monotonic()

    endpoint.wait("30m", probe="/v1/models")
    if endpoint.status != "RUNNING":
        raise RuntimeError(f"The {model} endpoint is {endpoint.status}: check its logs")
    return f"The {model} endpoint is ready"


def stop_endpoint(model: Literal["sana"]) -> str:
    """
    Stop the GPU endpoint for the model. Call it as soon as you don't need that model.
    start_endpoint starts it again.
    """
    if model not in running_since:
        return f"The {model} endpoint isn't running"
    endpoints[model].stop()
    endpoints[model].wait("10m", until="stopped")
    running_since.pop(model, None)
    return f"The {model} endpoint is stopped"


def stop_endpoints() -> None:
    for m in list(running_since):
        try:
            stop_endpoint(m)
        except Exception as e:
            print(f"stop_endpoint error: {e}", flush=True)


def delete_endpoints() -> None:
    for m in list(endpoints):
        try:
            endpoints.pop(m).delete()
            print(f"Deleted endpoint for {m}", flush=True)
        except Exception as e:
            print(f"delete_endpoint error: {e}", flush=True)


def running_endpoint(model: str) -> ns.Endpoint:
    if model not in running_since:
        raise ModelRetry(f"The {model} endpoint isn't running. Call start_endpoint('{model}') first.")
    return endpoints[model]


def generate_image(prompt: str) -> str:
    """
    Generate an image with the sana endpoint, save it and return the path.
    """
    endpoint = running_endpoint("sana")
    generator = ImageGenerator(endpoint.url, SANA_MODEL, token=endpoint.token, size="832x480")
    path = generator.generate_image_tool(prompt)
    images.append((path, prompt))
    return path


class CountingCallback(NamedCallback):
    def __init__(self, agent):
        super().__init__(agent)
        self.count = 0

    async def print_function_calls(self, ctx, event):
        if hasattr(event, "__aiter__"):
            async for sub in event:
                await self.print_function_calls(ctx, sub)
            return
        from pydantic_ai.messages import FunctionToolCallEvent
        if isinstance(event, FunctionToolCallEvent):
            self.count += 1
            print(f"TOOL CALL ({self.agent_name}): {event.part.tool_name}({event.part.args})", flush=True)


async def main():
    media_instructions = """
You make the keyframe for an animated Christmas card, based on the idea the user gives you.

You run the image model on a GPU endpoint. It costs money while it runs.
Start the sana endpoint, generate the image and stop the endpoint
as soon as you have it.

Answer with the path of the keyframe.
""".strip()

    media_agent = Agent(
        name="media_agent",
        model=lesson_model(),
        tools=[start_endpoint, stop_endpoint, generate_image],
        instructions=media_instructions,
    )
    cb = CountingCallback(media_agent)
    try:
        result = await media_agent.run(IDEA, event_stream_handler=cb)
        print(f"Q1 TOOL CALL COUNT: {cb.count}", flush=True)
        print(f"Q1 OUTPUT: {result.output}", flush=True)
    finally:
        stop_endpoints()
        delete_endpoints()


asyncio.run(main())
