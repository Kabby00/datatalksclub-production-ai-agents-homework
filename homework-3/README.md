# Homework 3: Factory Scale Challenge — 200-Sticker Orange Tabby Kitten Batch

Scaled the **Homework 1 Orange Tabby Kitten die-cut sticker factory** to **200 personalized orders** (`k01`–`k200` from `examples/mediafactory/data/kids.csv`) across **8 parallel Spot H100 Jobs** on Nebius Serverless AI (`eu-north1`), with controlled mid-run interruption, zero-redraw recovery, Gemma 3 27B automated visual review, and enforced run limits.

![Sample 20 Personalized Kitten Stickers](sample-stickers-sheet.png)

## Summary

| Metric | Result |
|---|---|
| **Orders / Completed PNGs** | `200 / 200` (`100%`) |
| **Outcome** | `completed` (within all limits) |
| **Sharding & Peak Parallelism** | `8` groups of `25` orders (`peak_parallel_jobs = 8`) + `1` recovery Job (`9` Jobs total) |
| **Elapsed Wall Time (Q1)** | **`22.2` minutes** (first Job submission through recovery + all 200 reviews) |
| **Peak Parallel Spot Jobs (Q2)** | **`8`** |
| **Total Estimated Cost (Q3)** | **`$2.1297`** (`$2.1147` Spot H100 GPU + `$0.0151` Gemma 3 27B judge) |
| **Spot Savings vs On-Demand** | **`$2.6079`** (`$4.7226` on-demand at `$4.50/hr` vs `$2.1147` Spot at live **`$2.015/hr`**, `1.0495` GPU-h, Nebius `SpotPriceService` SKU `sku-e00ljkedv5qtbwhikuoct`, effective `2026-12-21T15:36:00Z`) |
| **Judge Pass Rate (`google/gemma-3-27b-it`)** | **`137 / 200` PASS (`68.5%`)**, `63` RETRY |
| **Cost per Accepted Illustration** | **`$0.01555`** (`$2.1297 / 137`) |
| **Per-Image Draw Latency (Sana on H100)** | **`p50 = 0.741 s`**, **`p95 = 0.834 s`** *(vs `2.920 s` median on L40S in Homework 1)* |
| **Previously Saved Pictures Redrawn (Q4)** | **`0`** (`5` saved before cancel + `20` drawn on resume; SHA-256 & `LastModified` verified unchanged) |

## Pre-Launch Run Limits

- **Budget limit (`budget_usd`):** `$5.00` (actual estimated spend `$2.1297`)
- **Job timeout / Run deadline:** `1h` per Spot Job (`--preemptible --follows-spot-price`, `--restart-policy never`, `100Gi` disk), `90 min` run deadline (actual `22.2 min`)
- **Minimum judge acceptance rate:** `50%` (justified against Lesson 3.3's `48%` baseline; actual `68.5%`)

## Interruption & Resume Proof (`g01` → `g01-resume`)

1. Group `g01` (`k01`–`k25`) ran with the pausing worker (`pause_after=5`) alongside `g02`–`g08`.
2. Once 5 complete, decodable 512×512 PNGs (`k01`–`k05`) reached `s3://homework-w3-bucket`, `g01` (`aijob-e00kn3x8xbgvbe9fcp`) was cancelled and polled to terminal `CANCELLED`.
3. All 5 PNGs were fingerprinted (SHA-256 + S3 `LastModified`) into `before-resume.json`.
4. Replacement Job `g01-resume` (`aijob-e00nmya9fqr31fvhws`) received **only the 20 missing IDs (`k06`–`k25`)**.
5. After completion, `g01-resume/metrics_batch.json` confirmed the exact 20 drawn IDs (`k06`–`k25`), intersection with `before-resume.json` was **empty (`regenerated_count = 0`)**, and all 5 original PNGs retained identical SHA-256 hashes and S3 timestamps.

## Per-Job Breakdown

| Shard | Job ID | State | Elapsed | Startup + Load | Drawing | PNGs |
|---|---|---|---:|---:|---:|---:|
| `g01` *(interrupted)* | `aijob-e00kn3x8xbgvbe9fcp` | `CANCELLED` | `505.1 s` | — | — | `5/25` |
| `g02` | `aijob-e00r7w385d41c9vw66` | `COMPLETED` | `414.8 s` | `389.2 s` | `23.6 s` | `25/25` |
| `g03` | `aijob-e00b9z0t0gv9md4q2w` | `COMPLETED` | `404.4 s` | `378.6 s` | `23.9 s` | `25/25` |
| `g04` | `aijob-e00ts3pqhh9hp6r8w4` | `COMPLETED` | `403.6 s` | `377.9 s` | `23.7 s` | `25/25` |
| `g05` | `aijob-e00r8d1awqxvczpr3k` | `COMPLETED` | `405.5 s` | `379.7 s` | `23.9 s` | `25/25` |
| `g06` | `aijob-e00evc9a56eps6qwba` | `COMPLETED` | `413.4 s` | `387.4 s` | `24.0 s` | `25/25` |
| `g07` | `aijob-e00zz614vmb13871a3` | `COMPLETED` | `411.5 s` | `385.7 s` | `23.9 s` | `25/25` |
| `g08` | `aijob-e00j18qknrpm610wgy` | `COMPLETED` | `411.1 s` | `385.1 s` | `24.0 s` | `25/25` |
| `g01-resume` | `aijob-e00nmya9fqr31fvhws` | `COMPLETED` | `408.6 s` | `386.8 s` | `20.0 s` | `20/20` |

## Files

- `prepare_orders.py` — Maps all 200 rows from `examples/mediafactory/data/kids.csv` into Homework-1-style orange tabby kitten sticker prompts (Featured Gift per order) and defines `sticker_brief(order)` for Gemma 3 27B.
- `kids_hw3.csv` — Validated 200-order worker CSV (`load_kids` & `validate_order` passed).
- `run_hw3_batch.py` — Native Python SDK Spot batch controller (parallel submission, controlled cancellation, fingerprint verification, recovery, Gemma 3 27B judging, cost accounting, and contact sheet generation).
- `summary.json` — Official Homework 3 submission summary (also saved in Object Storage).
- `detailed_report.json` — Full per-Job timings, fingerprint proof, token usage, and all 200 judge verdicts.
- `sample-stickers-sheet.png` — 5×4 contact sheet of 20 representative generated kitten stickers with judge verdicts.

## Credits

Based on **Module 3** of [DataTalksClub — Production AI Agents for Generative Media](https://github.com/DataTalksClub/production-ai-agents-for-media-generation), run on Nebius Serverless AI.
