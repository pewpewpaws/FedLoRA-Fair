---
name: GPU Booking / Run Request
about: Book a GPU slot and record parameters before launching a run
title: "[GPU] Day __ — <method> (<seed>)"
labels: []
---

## Booking
- **Owner:** I__
- **Day & Time Slot:** Day __, __:__–__:__
- **Platform / GPU:** (e.g., local 8 GB / Colab T4 — note target VRAM limit is **8 GB / 8192 MB**)
- **Estimated duration:** __ min
- **Git commit / branch:** 

## Experiment Config
- **Method:** (`smoke` / `centralized` / `fedavg_lora` / `qffl_lora` / `ffa_lora` / `loss_weighted`)
- **Aggregation:** (`none` / `ab` / `b_only` / `product`)
- **Seeds:** 
- **Sites:** (≥4/6 fallback floor)
- **Budget:** `rounds=__, local_epochs=__, batch_size=__, max_steps=__`
- **Split version:** 

## Rule Checklist
- [ ] If **before Day 7**: duration ≤ 15 minutes, no tuning, **no test data**.
- [ ] Equal budget matches compared baselines (FedAvg-LoRA / q-FFL-style / new method).
- [ ] Scheduled **before Day 12, 15:00** (hard GPU cutoff).
- [ ] Will save `experiments/runs/<run_id>.json` (or `experiments/smoke_tests/<run_id>.json` for smoke tests) including if it fails, and record `peak_vram_mb`.

## Outcome (fill in after run)
- **Run log link(s):** 
- **Status:** `ok` / `failed`
- **Peak VRAM (MB):** 
