# Gate 2 | Model architecture and GPU memory

**FedLoRA-Fair · Day 7 · Hidayath, Intern 13 (I3) · Model & Federation**

**Recommendation for the proposal.** Retain a reproducible FP32 reference using a single rank-4 adapter in the final SAM ViT-B encoder block. Test 8-bit storage of the frozen encoder linear weights under matched conditions. Select a common configuration for all comparisons only after measuring memory during consecutive steps and client transitions. [Issue #18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18) remains open.

This final I3 section separates historical measurements, design choices and decisions requiring confirmation. It does not certify a team-wide freeze. Sources include the [architecture diagrams](day5_architecture_intern13.md), [Day 6 proposal in PR #30](https://github.com/pewpewpaws/FedLoRA-Fair/pull/30) and [mentor recommendation recorded on #18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18#issuecomment-8221585815).

## 1. What the measurements establish

Both reference runs used a Colab Tesla T4 and seed 0. The log fields ending in `mb` use bytes divided by 2²⁰. All memory values below are MiB.

| Source and workload | Peak allocated | Peak reserved | Wall time | What the check establishes |
| --- | ---: | ---: | ---: | --- |
| [Day 1](../../experiments/smoke_tests/d01-smoke-none-s0-20261224-183833.json) · synthetic inference | 2,771.21 | 3,104.00 | 16.304 s | The checkpoint could produce a mask. |
| [Day 3](../../experiments/smoke_tests/d03-smoke-none-s0-20261226-162511.json) · one FP32 optimizer step | 3,537.25 | 3,894.00 | 11.916 s | LoRA B changed and the frozen base stayed unchanged. |
| Matched FP32 and INT8 checks | Pending | Pending | Pending | No comparable pair of GPU logs yet. |

Day 3 used **766.04 MiB** more peak allocated memory than Day 1 and left **4,654.75 MiB** to the 8,192 MiB limit. Allocated memory is part of the reserved pool. Adding the two would double-count memory. The card had 14,912.69 MiB of physical VRAM. An allocator limit on that card cannot establish fit on every physical 8 GiB device.

Day 3 adapted only `image_encoder.blocks.11.attn.qkv`. The 12,288 trainable values were about 0.0131% of 93,747,760 parameters. With an initially zero B, the first loss gradient for A was zero. The B gradient norm was 0.0146588935. This explains the need for a second step. Moving the adapter earlier could retain activations through more blocks. Running successive clients could retain optimizer state or tensors. Neither cost can be inferred from the first step.

## 2. Proposed interface for I2 and I4

The team recorded approval of [the split in #13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13) and [the dataset in #17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17). Use Zenodo 7013610, institutions 2–7, under CC BY 4.0. The 268 patients divide into 160 training, 54 validation and 54 test cases under site-level 60/20/20 allocation. The minimum proposed site test count is four. I2 still needs to audit the archive and verify disjoint patient manifests. Confirm that the active code incorporates [PR #28](https://github.com/pewpewpaws/FedLoRA-Fair/pull/28) before relying on defaults.

| Interface | I3 recommendation for review | Acceptance check |
| --- | --- | --- |
| Input | Split 3D patients before slicing. Clip each T2 volume using its own 1st and 99th percentiles, map to [0,255] and replicate axial slices across three channels. | Reject a collapsed intensity range. Fit any population statistics on training patients only. |
| Geometry | Resize the longer side to 1,024 pixels, preserve aspect ratio and apply SAM normalization and bottom/right padding once. | Retain site, patient, slice order, spacing, original shape and inverse geometry locally. |
| Target | Whole gland is label 4 or 5. Resize masks by nearest neighbor and exclude padded pixels from loss. | Confirm image, mask and validity map alignment at the 256 × 256 logit grid. |
| Prompt | Fixed positive point at the center of the unpadded image in resized coordinates. | Use the same policy for every site and method. A center point can miss the gland. Never select it from a reference mask. |
| Model | Freeze SAM, prompt encoder and decoder weights. Train LoRA A and B in block 11 with rank 4, alpha 4, dropout 0 and batch size 1. | Check A is 4 × 768 and B is 2,304 × 4. Verify that gradients pass through the decoder. |
| Optimization | Start with binary cross-entropy on logits and AdamW at 0.0001 with zero weight decay. | Confirm the loss grid, masking and precision before primary runs. |
| Evaluation | Invert geometry and reconstruct 3D predictions by patient. | I4 reports each site, worst site and equal-site mean Dice with patient counts. |

Only the dataset and split decisions above are recorded as approved here. The model interface requires team confirmation. See [I2's draft](https://github.com/pewpewpaws/FedLoRA-Fair/pull/29) and [I4's analysis plan](../intern14/day5_analysis_plan_v1.md).

## 3. What 8-bit conversion could save

[The proposed runner at 2fad39b](https://github.com/pewpewpaws/FedLoRA-Fair/blob/2fad39b4ddce30055f56085f6bfcec36eef4112e/scripts/smoke_test_lora_memcheck.py) uses bitsandbytes for frozen image-encoder linear layers before injecting LoRA. This affects 4 matrices per block across 12 blocks. Only block 11 receives trainable adapters in the reference configuration.

| Component | Calculation | Payload |
| --- | --- | ---: |
| FP32 model parameters including adapter | 93,747,760 × 4 bytes | 357.62 MiB |
| Encoder linear matrices | 12 × (3 + 1 + 4 + 4) × 768² | 84,934,656 values |
| Same matrices stored in FP32 | 84,934,656 × 4 bytes | 324 MiB |
| Same matrices stored in INT8 | 84,934,656 × 1 byte | 81 MiB |
| Raw weight difference | 324 − 81 | **243 MiB** |
| FP32 A and B together | 12,288 × 4 bytes | 48 KiB |
| Adapter plus gradient and two FP32 Adam moments | 4 × 48 KiB | 0.1875 MiB |

The 324 MiB is already included in the model parameter total. Quantization scales, workspace, temporary conversions, activations and allocator behavior affect the measured peak. The 243 MiB difference cannot be subtracted from Day 3 to predict peak VRAM. Quantization of the frozen base alone leaves FP32 adapter communication unchanged.

## 4. Evidence required before selecting precision

1. **Book and identify the run.** Record the actual project day, booking, clean commit, package versions, GPU and verified SAM checkpoint. Keep weights outside Git. The default day in PR #28 is 7. Set the actual day explicitly to avoid mislabeling a later attempt.
2. **Check a matched pair.** Use the same reviewed runner, device, block 11, rank, alpha, batch, image size, optimizer and seed 0. Use three synthetic steps per client and two clients per mode. Record FP32 and INT8 separately. No tuning, real data or test evaluation. Log any failed attempt and distinguish an unattempted mode.
3. **Check the comparison.** Verify that initial adapters and synthetic inputs match across modes. A shared seed alone may be insufficient because layer construction can consume random draws. Verify the actual number of quantized matrices and trainable names. Do not silently fall back to FP32.
4. **Check both clients.** Reset from the same round-start adapter with a fresh optimizer. Confirm finite losses and gradients, B activity at step 1 and A activity at a later step for each client. Inspect actual parameter changes separately. A single run-wide nonzero flag cannot establish both clients updated.
5. **Check cleanup.** Save client results on CPU, clear gradients and optimizer state, release local tensors and synchronize. Compare allocated memory after client 2 with that after client 1. Record reserved memory separately. Investigate retained live allocations and repeat only under a valid booking.
6. **Decide conservatively.** Reject a configuration with an out-of-memory failure, peak allocation at or above 8,192 MiB, missing evidence, non-finite values or changes to the frozen base. Investigate unexplained growth. Compare FP32 peak minus INT8 peak only for complete matched runs. If INT8 fails, retain the failure and review compatibility before changing the shared design.

The short check and Day 8 E0 answer different questions. The former checks basic adapter and client behavior. E0 must measure a sustained 50-step workload, safe placement and batch choices, handoff behavior and steady-state time. A two-client run with `--steps 3` performs six steps per mode. It cannot count as the 50-step sweep. Confirm the E0 step allocation and budget before the run. Do not close #18 from a storage calculation or short smoke test alone.

## 5. Fair comparisons and evidence retention

Use one common precision, placement, site set, split version, initialization policy, round count, local epochs, batch and step budget for paired methods. Each client starts from the same global adapter. Compute the proposed validation-loss signal locally before training. Combine updates only after all scheduled clients have reported. A failed site requires explicit review. Reducing the budget for just one method would confound the comparison.

Follow [I1's method definitions](../intern11/day6_proposal_research_methods.md) and [the logging contract](../shared/run_log_spec.md). Preserve one immutable JSON per attempted run, including failures. Validate the logs before including numbers in the [Gate 2 handoff](day7_gate2_handoff_intern13.md). The earlier [risk analysis](day4_gate1_memory_intern13.md) remains the historical record.
