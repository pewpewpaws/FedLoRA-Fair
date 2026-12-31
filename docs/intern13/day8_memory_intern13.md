# Day 8 | Memory check, environment and runner

**Hidayath · I3 · Local draft pending GPU evidence.** Based on [PR #28](https://github.com/pewpewpaws/FedLoRA-Fair/pull/28) at 2fad39b. This extends the proposed runner. It does not change the team branch, resolve [#18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18) or certify a plan change.

## Work prepared

- [Runner](../../scripts/day8_memory.py) previews the work without using CUDA. A booked session uses separate child processes, new output paths, the verified SAM checkpoint and the [log validator](../../scripts/validate_logs.py).
- [SAM integration](../../scripts/smoke_test_lora_memcheck.py) keeps the encoder batch intact and calls SAM's mask decoder once for each matching image and prompt. This avoids repeating every image for every prompt. The [CPU regression test](../../tests/test_day8_batch.py) compares two-image output with single-image calls and checks gradient flow to both images.
- Both modes reseed adapter initialization, fingerprint the initial adapter and use separate deterministic image generators per client. Check B on step 1 and A on step 2 for each client. Check frozen weights, allocation growth after cleanup and a peak below 8,192 MiB. Investigate a failed check before comparing modes.

## Proposed workloads

Use the actual project day and valid team booking for every attempt. Include every planned configuration in the booking record. Use separate bookings if the team schedules each configuration separately. Confirm the allocation of 50 steps and any changes to the frozen plan before running.

| Suite | Block | Batch | Modes | Optimizer steps per mode and batch | Peak allocated / reserved | Timing |
| --- | --- | --- | --- | --- | --- | --- |
| Short follow-up | 11 | 1 | FP32 and INT8 | 3 per client × 2 = 6 | Pending | Pending |
| E0 | 11 | 1 | FP32 and INT8 | 25 per client × 2 = 50 | Pending | Pending |
| E0 | 11 | 2 | FP32 and INT8 | 25 per client × 2 = 50 | Pending | Pending |

Synthetic inputs only. No MRI or test-set evaluation. Rank and alpha 4, 1,024² input, seed 0, fresh AdamW and identical starting adapter per client. The median excludes each client's first two steps. The step timer excludes image generation and separate update checks. Use end-to-end measurements including validation and handoff when requesting training hours.

## Reproduction and remaining work

Preview locally with `python scripts/day8_memory.py --suite e0` or `--suite short`. For Colab, use a fresh T4, the supplied notebook and bundle. The notebook installs [base pins](../../env/requirements-base.txt) and bitsandbytes with Colab's installed CUDA PyTorch. It captures actual versions and pip conflicts outside Git. The final CUDA environment needs live verification. The CPU test needs the project's CPU PyTorch and pinned SAM.

The CLI in a prepared environment accepts the following arguments. Replace the example values with the real registration details. The output directory must be new and outside Git.

```sh
python scripts/day8_memory.py --run --suite e0 --day DAY --booking "BOOKING_REF" --start "YYYY-MM-DD HH:MM" --checkpoint /content/sam_vit_b_01ec64.pth --output /content/e0-results
```

Use the real IST window. The 15-minute guard is a conservative session limit. The driver stops on a failed arm or insufficient time. Keep every original JSON and identify any unattempted configuration. Review the generated memory table against the raw logs, then attach the results to the submission. Environment finalization, measured peaks and a working GPU demonstration remain pending.

## Secretary transition

Confirm the board and meeting decisions with I2. Record the current owner, evidence, next action and blocker on the shared board once the handoff is confirmed. The [board](../shared/task_board.md) has pending edits. This draft makes no shared board changes.
