# FedLoRA-Fair | Proposal v1, section 7 — Architecture and memory estimate

**Day 6 · D6-I13-01 · Hidayath (Intern 13 / I3) · Model & Federation**

Prepared on 30 December 2026 against `main` at `d51b65e`. This section is ready for review. The GPU comparison remains pending under [issue #18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18).

We propose a single-GPU simulation of six hospitals training a common prostate segmentation model. Each hospital starts a round from the same adapter, trains on its own patients and returns a small update. We will test whether giving more weight to sites with higher validation loss improves the weakest site's Dice while preserving mean performance. We will use the same model and training budget across comparisons.

## 7.1 What each hospital receives and returns

The lead recorded approval for [the patient split in #13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13) and [the open data source in #17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17). The cohort is [Zenodo 7013610](https://doi.org/10.5281/zenodo.7013610), institutions 2–7, with 268 patients across six sites under CC BY 4.0. The per-site 60/20/20 plan totals **160 train, 54 validation and 54 test**, with at least four test patients per site. The full archive audit and final split manifests remain pending. [PR #28](https://github.com/pewpewpaws/FedLoRA-Fair/pull/28) carries the corresponding repository changes. Check their merge status before using repository defaults.

```mermaid
flowchart TD
    G["Round-start global adapter"] --> V["Local validation without gradients"]
    G --> T["Local training with a fresh optimizer"]
    D["Patient split at one site"] --> V
    D --> T
    V --> W["Server computes site weights"]
    T --> U["Copy adapter update to CPU"]
    U --> C["Release client GPU state"]
    C --> Q{"More sites?"}
    Q -->|Yes| G
    Q -->|No| A["Combine all client updates once"]
    W --> A
    U --> A
    A --> N["Next global adapter"]
```

The validation score is computed **before** local optimization, using that round's shared model. Each client receives a fresh copy of the same round-start adapter, even when clients run sequentially. The server waits for all scheduled clients before combining updates. A failed client invalidates the round until reviewed. The simulation keeps images, masks and patient identifiers within their site partition. Adapter updates and scalar statistics can still reveal information. No formal privacy guarantee is claimed.

### Proposed input contract for I2

| Stage | Rule for the implementation |
| --- | --- |
| Patient isolation | Assign a 3D patient to one partition before slicing or augmentation. Verify disjoint IDs and duplicates. Fit any population statistics on the training partition only. |
| Image | Start with one axial T2-weighted slice. Propose clipping to fixed per-volume 1st and 99th percentiles computed from that image volume alone, with linear scaling to [0,255]. Flag a collapsed range. Replicate the channel three times. This mapping needs agreement with I2 before use. |
| Geometry | Preserve aspect ratio, resize the longer side to 1,024 pixels and apply SAM normalization and bottom/right padding once. Preserve original shape, voxel spacing, slice order and inverse transform. |
| Mask and prompt | Combine labels 4 and 5 into a whole-gland mask. Use nearest-neighbor mask resizing and exclude padding from loss. The proposed positive point at the unpadded image center may miss the gland. Agree on a mask-independent prompt rule before comparisons. |
| Output | Use one `256 × 256` logit map per slice. Restore predictions to original geometry and reassemble them in slice order for patient-level 3D Dice. Keep the test partition sealed until the agreed evaluation phase. |

The clipping policy, prompt rule and loss grid above are design proposals. The approved cohort and split do not imply approval of these model choices. See [I2's leakage plan](../intern12/day5_split_and_leakage_plan.md) and [I2's proposal update](https://github.com/pewpewpaws/FedLoRA-Fair/pull/29).

## 7.2 Trainable path and communication

SAM ViT-B converts the image to features. Its prompt encoder represents the point prompt and its mask decoder predicts the segmentation. Freeze the original weights of all three components. Gradients still pass through the decoder to the trainable low-rank matrices in `image_encoder.blocks.11.attn.qkv`, the last of twelve encoder blocks. The [Day 3 script](../../scripts/smoke_test_lora.py) establishes the starting configuration of rank 4, LoRA alpha 4, dropout 0, batch size 1, binary cross-entropy on logits and AdamW with learning rate `1e-4` and zero weight decay.

For the fused query, key and value projection, the effective matrix is `W₀ + (α/r)BA`. Here `α/r = 1`. We keep `W₀` fixed. With the usual zero initialization of `B`, the first gradient of `A` is zero. A second step is needed to check that `A` can learn after `B` changes.

| FP32 object | Shape | Values | One-way payload per site |
| --- | --- | ---: | ---: |
| A | 4 × 768 | 3,072 | 12 KiB |
| B | 2,304 × 4 | 9,216 | 36 KiB |
| A and B | Both matrices | 12,288 | 48 KiB |
| Dense product BA | 2,304 × 768 | 1,769,472 | 6.75 MiB |

Sending both factors to six clients and receiving both factors back costs **576 KiB per round** before protocol overhead and scalar statistics. With a shared fixed A, sending B in both directions costs **432 KiB per round** after initialization. A dense product is 144 times the size of the two factors. These estimates assume one adapted block and FP32 transport. Quantizing the frozen base does not reduce the size of these FP32 messages.

## 7.3 How aggregation and fairness are tested

For each round, compute nonnegative client weights summing to one. For `ab`, average A and B separately using these weights. The product of averaged factors generally differs from the average of the individual products because it includes cross-client terms. In `b_only`, every client uses the same fixed A and trains B only. The two expressions then agree for that shared A.

| Comparison | Planned change | Keep fixed |
| --- | --- | --- |
| C1 | Compare `loss_weighted` with `fedavg_lora`. Uniform site weights are the proposed baseline. | Same trainable factors and client schedule |
| C2 | Compare `loss_weighted` with `qffl_lora`. Specify the exact q-FFL rule and loss source before running it. | Same architecture, training budget and splits |
| C3 | Compare trainable A and B with the fixed-A `ffa_lora` control. | Same base, placement, data and weighting rule for this control |

The proposed loss rule raises a floored validation loss to a fixed power, normalizes the scores and redistributes any excess over the per-site weight cap. Uniform fallback for all-zero losses, invalid-loss handling and the proposed cap are specified in [I1's methods](../intern11/day6_proposal_research_methods.md). Check that the q-FFL control is mathematically distinct. Never use test Dice to set weights.

Use matched sites, initialization, precision, split version, rounds, local epochs, batch size, step limits and seeds across paired runs. Follow [I4's evaluation plan](../intern14/day6_proposal_eval_risks.md) for individual site scores, minimum and unweighted mean site Dice, matched seeds and paired patient-level uncertainty. With as few as four test patients at a site, report sample counts and confidence intervals alongside each estimate.

## 7.4 What fits in 8,192 MiB

The logs use `mb` fields and divide bytes by 2²⁰. All memory values here are MiB. Allocated memory is contained within the reserved pool. Adding the two would double-count live allocations.

| Evidence on Colab Tesla T4 | Peak allocated | Peak reserved | Total runner time | Scope |
| --- | ---: | ---: | ---: | --- |
| [Day 1 log](../../experiments/smoke_tests/d01-smoke-none-s0-20261224-183833.json) | 2,771.21 | 3,104.00 | 16.304 s | Synthetic SAM inference |
| [Day 3 log](../../experiments/smoke_tests/d03-smoke-none-s0-20261226-162511.json) | 3,537.25 | 3,894.00 | 11.916 s | One synthetic FP32 LoRA step |
| Proposed paired check | Pending | Pending | Pending | Two sequential synthetic clients per mode |

Day 3 allocated **766.04 MiB** more at peak than Day 1 and left **4,654.75 MiB** below the software limit. These are different workloads. Their durations cannot estimate steady-state training speed. The T4 had 14,912.69 MiB of physical VRAM. A software allocator cap does not reproduce every constraint of a physical 8 GiB card.

### Weight-storage estimate for the mentor's 8-bit suggestion

[The mentor feedback recorded in #18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18#issuecomment-8221585815) calls for testing 8-bit quantization. [The lead's proposed implementation](https://github.com/pewpewpaws/FedLoRA-Fair/blob/2fad39b4ddce30055f56085f6bfcec36eef4112e/scripts/smoke_test_lora_memcheck.py) targets all frozen linear weights in the image encoder before LoRA injection. The projection count follows the [SAM encoder definition](https://github.com/facebookresearch/segment-anything/blob/dca509fe793f601edb92606367a655c15ac00fdf/segment_anything/modeling/image_encoder.py).

| Quantity | Calculation | Estimate |
| --- | --- | ---: |
| SAM with one FP32 adapter | 93,747,760 parameters × 4 bytes | 357.62 MiB |
| Eligible encoder weights | 12 blocks × (3 + 1 + 4 + 4) × 768² | 84,934,656 values |
| Same 48 matrices in FP32 | 84,934,656 × 4 bytes | 324.00 MiB |
| Same 48 matrices in INT8 | 84,934,656 × 1 byte | 81.00 MiB |
| Reduction in raw matrix storage | 324 − 81 | **243.00 MiB** |
| Adapter, gradient and two FP32 Adam moments | 12,288 × 4 bytes × 4 | 0.1875 MiB |

The **243 MiB** estimate covers weight payload only. Scales, workspaces, temporary conversions, activations, attention and CUDA allocations affect peak memory. Earlier trainable layers can retain more activations for backpropagation. Subtracting 243 from Day 3's peak would give an unsupported prediction. Even a smaller peak in the short test would leave full federation unverified.

## 7.5 One bounded memory check and decision rule

1. Record the booking, project day, repository commit and platform. Use one T4 slot of at most 900 seconds including setup. Use a clean checkout of the reviewed [PR #28 runner](https://github.com/pewpewpaws/FedLoRA-Fair/pull/28) with the verified Day 3 checkpoint outside Git. Keep the original Day 3 result unchanged.
2. Run `fp32` and `int8` once each within that shared budget. For each mode use block 11, rank and alpha 4, batch 1, input 1,024², seed 0, two sequential synthetic clients and three steps per client. No tuning, real MRI, test evaluation or aggregation. Use the actual project day in log metadata. Preserve a separate immutable JSON for each attempted mode, including failures.
3. Keep inputs and starting adapters matched. Check the actual initialization before interpreting differences, since creating replacement layers can consume random numbers. Start each client with a fresh optimizer and the same initial adapter. Check finite loss and gradients, B activity at step 1 and nonzero A gradients at step 2 or later **for each client**. A gradient alone cannot verify a weight change.
4. Record each mode's allocated and reserved peaks, per-client readings before and after cleanup, elapsed time, library versions and count of converted layers. Compare live allocations after the second cleanup with the first. Investigate persistent growth. Never combine the two peak figures or infer a speedup from one setup-heavy run.
5. Stop on timeout, incompatible kernels, out-of-memory errors or a failed integrity check. Preserve partial observations and report any unattempted arm. Require clean log validation, frozen base integrity and a peak strictly below 8,192 MiB in both arms before treating the limited check as passed. An unsuccessful pair cannot support a memory-saving claim.

**Decision requested.** Agree with I2 on input mapping and prompt geometry. Keep the one-block FP32 reference available while assessing INT8. Defer the precision decision and any block expansion until measured evidence supports a common configuration. Keep [#18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18) open for the broader Day 8 E0 memory and throughput check. [The logging contract](../shared/run_log_spec.md) applies to every attempt.

Related work in this repository includes the [Day 4 risk analysis](day4_gate1_memory_intern13.md), [Day 5 architecture and diagrams](day5_architecture_intern13.md) and [Day 6 daily report](day6_daily_report_intern13.md).
