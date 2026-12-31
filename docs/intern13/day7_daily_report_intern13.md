# Day 7 daily report | Model & Federation

**Hidayath · Intern 13 · Team 1 · Gate 2**

## Completed work

- Finalized the [model and memory section](day7_gate2_memory_intern13.md) with the interface for I2, historical evidence, quantization estimate and acceptance criteria. It builds on [PR #30](https://github.com/pewpewpaws/FedLoRA-Fair/pull/30).
- Prepared the [13-section proposal map, analysis decisions and GPU request](day7_gate2_handoff_intern13.md). These are review materials. The team-wide freeze, GPU booking and secretary handover are unconfirmed.
- Checked the [inference log](../../experiments/smoke_tests/d01-smoke-none-s0-20261224-183833.json) and [single-step training log](../../experiments/smoke_tests/d03-smoke-none-s0-20261226-162511.json). The measured FP32 peak was 3,537.25 MiB. The 243 MiB raw weight difference is an estimate. No Day 7 GPU experiment, held-out evaluation or new run log is claimed.

## Five-minute Gate 2 update for follow-up

Prepared as a written update. I missed the meeting and would like to reconcile these recommendations with the team's decisions.

**0:00–1:00 · Goal.** We want a shared prostate segmentation model that performs well at smaller sites. My responsibility is to make the model and training setup comparable across hospitals and aggregation methods. The team recorded approval for six sites, 268 patients and a 60/20/20 patient split in [#13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13) and [#17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17). We still need to verify the manifests.

**1:00–2:00 · Architecture.** Each simulated site starts from the same global adapter. We freeze the base SAM weights and train two small matrices in the last encoder block. Together they contain 12,288 values. We can communicate those updates while keeping images and masks in their site partitions. For the next implementation step, I2 and I need to agree on intensity mapping, image geometry, prompts and how to exclude padded pixels.

**2:00–3:00 · Evidence.** Inference used 2,771.21 MiB at peak. One synthetic training step used 3,537.25 MiB. Only B changed in that first step because it started at zero. We need more steps to check A and a second client to see whether the first client's GPU state was released. This is why [issue #18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18) remains open.

**3:00–4:00 · Quantization.** The mentor suggested 8-bit quantization. The [proposed runner](https://github.com/pewpewpaws/FedLoRA-Fair/pull/28) targets 48 encoder matrices. Their raw payload could fall from 324 to 81 MiB. Temporary storage and activations also affect the peak. We need paired logs before we can say what actually changes. If one method fails, we should revisit the common configuration before comparing methods.

**4:00–5:00 · Decisions and next steps.** Please confirm the shared input and adapter settings, the status of the short memory test and who will coordinate the first GPU slot. Day 8 E0 should provide sustained memory and timing measurements for the budget. I will reconcile the [secretary handoff](day7_gate2_handoff_intern13.md) with I2 and keep failed runs visible alongside successful ones.
