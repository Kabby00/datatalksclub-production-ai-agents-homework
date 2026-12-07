"""Homework 1: 10-expression cute cat sticker pack (based on nb-first-generation-local.ipynb)."""
import statistics
import sys
import time
from pathlib import Path

from PIL import Image

MODULE = "01-consistent-media-generation-on-serverless-gpus"
candidates = [Path.cwd(), Path.cwd() / "code", Path.cwd() / MODULE / "code"]
found = [p for p in candidates if (p / "common.py").is_file()]
assert found, "Run this script from the repository (or its code/ folder)"
CODE = found[0].resolve()
sys.path.insert(0, str(CODE))

from common import (
    asset_record,
    calculate_cost,
    metrics,
    output_dir,
    setup_endpoint,
    wait_ready,
    write_json,
)
from image import ImageGenerator
from models import SANA

# 1. Connect to your Endpoint (reads code/.env)
BASE_URL, TOKEN = setup_endpoint()

# 2. Wait until it's ready
ready_start = time.perf_counter()
models = wait_ready(BASE_URL, TOKEN, deadline_s=600)
ready_wait_s = time.perf_counter() - ready_start
print("Served models:", [m.get("id") for m in models["data"]])

# 3. Generate 10 cat sticker expressions in one run
ENDPOINT_GPU = "L40S"
PRICE_PER_HOUR = 0.75  # preemptible L40S USD/hr
STARTUP_S = 0.0  # update if you timed container startup in the console

SEED = 7
CHARACTER = (
    "a cute little orange tabby kitten with big round amber eyes, white paws, "
    "and a small red collar with a gold bell"
)
STYLE = (
    "die-cut kawaii chibi sticker, exaggerated cartoon pose and facial expression, "
    "bold clean dark outline, thick white sticker border, flat cel-shaded vector "
    "illustration, full body, solid pure white background, no text"
)
EXPRESSIONS = [
    ("jump-happy", "jumping high in mid-air with all four paws stretched out and a huge joyful open-mouth grin"),
    ("belly-sleepy", "lying flat on its belly with chin resting on the floor, droopy eyes and a giant yawn"),
    ("back-laugh", "lying on its back rolling with paws in the air, laughing hysterically with closed eyes"),
    ("eat-fish", "sitting and happily munching on a big grilled fish held in both paws, puffed cheeks and starry eyes"),
    ("shocked-leap", "leaping backward in extreme shock, fur standing on end, jaw dropped wide and bulging eyes"),
    ("angry-stomp", "standing and stomping furiously with clenched paws, puffed angry cheeks and furrowed brows"),
    ("floor-cry", "lying face-down collapsed on the floor sobbing dramatically with waterfall anime tears"),
    ("peek-wink", "peeking sideways from the edge, waving one paw with a playful wink and silly tongue out"),
    ("curl-love", "curled up hugging a giant red heart tightly with huge glowing heart-shaped eyes"),
    ("cool-sit", "leaning back coolly with arms crossed, wearing oversized dark sunglasses and a confident smirk"),
]

folder = output_dir(None)
generator = ImageGenerator(BASE_URL, TOKEN)

prompts = [f"die-cut kawaii sticker of {CHARACTER}, {expr}, {STYLE}" for _, expr in EXPRESSIONS]
seeds = [SEED + index for index in range(len(EXPRESSIONS))]
paths, latencies = [], []
for index, ((label, _), prompt, s) in enumerate(zip(EXPRESSIONS, prompts, seeds)):
    print(f"[{index + 1:02d}/10] {label}...")
    out = folder / f"asset-{index:03d}-{label}.png"
    paths.append(generator.generate_image(prompt, out=out, seed=s))
    latencies.append(round(generator.last_s, 4))

# Stitch the 10 stickers into a 5x2 sticker pack sheet
imgs = [Image.open(p).convert("RGB") for p in paths]
w, h = imgs[0].size
pad = 24
sheet = Image.new("RGB", (5 * w + 6 * pad, 2 * h + 3 * pad), (245, 245, 247))
for idx, img in enumerate(imgs):
    r, c = divmod(idx, 5)
    sheet.paste(img, (pad + c * (w + pad), pad + r * (h + pad)))
sheet.save(folder / "sticker-pack-sheet.png")
print("Saved", folder / "sticker-pack-sheet.png")

# 4. Save metrics.json (Lesson 02 format)
m = metrics(
    {"model": generator.model, "prompts": prompts, "seeds": seeds, "params": SANA.params},
    mode="endpoint",
)
m["env"]["gpu"] = ENDPOINT_GPU
m["startup_s"] = STARTUP_S
m["ready_wait_s"] = round(ready_wait_s, 4)
m["load_s"] = round(ready_wait_s, 4)
m["latency_s"] = latencies
m["assets"] = [asset_record(path) for path in paths]
m["status"] = "completed"
write_json(folder / "metrics.json", m)
print("Saved", folder / "metrics.json")

# 5. Lesson 05 cost summary (N = 1000)
cost = calculate_cost(
    startup_s=STARTUP_S,
    ready_s=ready_wait_s,
    latency_s=latencies,
    price_per_hour=PRICE_PER_HOUR,
    counts=(1, 10, 100, 1000),
)
print(f"Median: {statistics.median(latencies):.3f} s | N=1000: ${cost['projected_compute_usd_per_asset']['1000']:.6f}/asset")
