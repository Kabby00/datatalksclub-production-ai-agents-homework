# Homework 1: GPU Media Worker — 10-Expression Cat Sticker Pack

Generated 10 die-cut kawaii cat stickers in a single GPU run on Nebius Serverless AI using **Sana** (`Efficient-Large-Model/Sana_1600M_1024px_diffusers`) on an **L40S** Endpoint.

![10-Expression Cat Sticker Pack](sticker-pack-sheet.png)

## Summary

- **Creative idea:** A 10-sticker pack of the same cute orange tabby kitten across 10 exaggerated expressions and postures (jumping in mid-air, lying on its belly yawning, lying on its back laughing, holding a fish, leaping in shock, stomping angrily, collapsed crying, waving, hugging a heart, and sitting cool in sunglasses).
- **Model:** `Efficient-Large-Model/Sana_1600M_1024px_diffusers` (Sana)
- **Modality:** Image
- **Execution mode:** Nebius Serverless AI Endpoint
- **GPU:** `L40S` (`$0.75/hr` preemptible)
- **Median generation time:** `2.920 s` (10 generations)
- **Readiness / load wait:** `27.815 s`
- **Projected cost at $N = 1000$:** `$0.000614` per asset

## Files

- `hw1_cat_stickers.py` — Script to generate all 10 stickers, stitch `sticker-pack-sheet.png`, record `metrics.json`, and compute the $N = 1000$ cost projection.
- `sticker-pack-sheet.png` — Combined 5×2 sticker pack sheet.
- `assets/` — Individual 512×512 PNG stickers (`asset-000-jump-happy.png` to `asset-009-cool-sit.png`).
- `metrics.json` — Recorded latencies, configuration, and SHA-256 asset hashes.

## Credits

Based on **Module 1** of the [DataTalksClub — Production AI Agents for Generative Media](https://github.com/DataTalksClub/production-ai-agents-for-media-generation) course, run on Nebius Serverless AI.
