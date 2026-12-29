# Day 5 | SAM ViT-B + LoRA Architecture and Federated Data Flow

- **Author / Role:** Intern 13 (I3) — Model & Federation (Team 1)
- **Date:** Day 5 (`2026-12-30`)
- **Status:** **Design proposal for Gate 2 review — provisional, pending Mentor confirmation** (no Mentor approval assumed; **8,192 MB** feasibility remains unresolved in [Issue #18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18))
- **Source Draft Integrated:** `D:\Downloads\day5_architecture_intern13.md` (reviewed, expanded, and aligned with repository specs, Day 3 JSON evidence, and teammate Day 5 PRs)
- **Related Issues:** [Issue #18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18) (`8,192 MB` VRAM feasibility), [Issue #13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13) (`n_test = 2` split scheme & Radboud overlap), [Issue #17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17) (`I2CVB` open-data blocker)
- **Related Team Docs & PRs:**
  - Merged on `main`: [`day3_daily_report_intern13.md`](day3_daily_report_intern13.md) · [`day4_gate1_memory_intern13.md`](day4_gate1_memory_intern13.md) (PR #19) · [`../intern12/day5_split_and_leakage_plan.md`](../intern12/day5_split_and_leakage_plan.md) (PR #23) · [`../intern14/day5_analysis_plan_v1.md`](../intern14/day5_analysis_plan_v1.md) & [`../intern14/day6_proposal_eval_risks.md`](../intern14/day6_proposal_eval_risks.md) (PR #24) · [`../intern11/day3_baselines.md`](../intern11/day3_baselines.md) · [`../intern11/day4_gate1_gap_and_hypothesis.md`](../intern11/day4_gate1_gap_and_hypothesis.md) (PR #21) · [`../shared/run_log_spec.md`](../shared/run_log_spec.md)
  - Open PRs (not yet merged on `main`): [PR #22](https://github.com/pewpewpaws/FedLoRA-Fair/pull/22) (`docs/intern11/day5_weighting_and_combining.md`) · [PR #25](https://github.com/pewpewpaws/FedLoRA-Fair/pull/25) (`docs/intern11/day6_proposal_research_methods.md`)

> **Pre-Day-7 & honesty notice:** This document describes **planned** architecture and interfaces only. **No new GPU experiment, real MRI training, hyperparameter tuning, or test-set evaluation** was executed here. The only verified training evidence in the repository is one synthetic step on one ViT-B block with zero federated rounds ([`d03-smoke-none-s0-20261226-162511.json`](../../experiments/smoke_tests/d03-smoke-none-s0-20261226-162511.json)). Every unconfirmed dataset, split, placement, resolution, prompt, loss, weighting, combining, and budget choice is marked **provisional** pending Day 7 (Gate 2) freeze.

---

## 1. SAM ViT-B + LoRA Architecture and Local Client Workflow

Each simulated hospital client runs the same frozen SAM ViT-B backbone (`sam_vit_b_01ec64.pth`, SHA-256 `ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912`) with a small LoRA adapter injected into the image encoder. Direct submodule calls (`image_encoder` -> `prompt_encoder` -> `mask_decoder`) are required during training because SAM's high-level `SamPredictor` disables gradients.

```mermaid
flowchart TD
    V["Local 3D MRI volumes and masks (kept on site)"] --> S["Split by 3D patient ID within site before slicing"]
    S --> TR["Train patients -> axial 2D slices"]
    S --> VA["Val patients -> axial 2D slices"]
    S --> TE["Test patients (sealed until post-Day-7 eval)"]

    TR --> PP["Fixed preprocessing: 3ch gray, resize, pad, SAM norm"]
    VA --> VP["Same fixed preprocessing (no augmentation)"]
    TE --> EP["Same fixed preprocessing + inverse metadata"]

    PP --> IE["SAM ViT-B image_encoder (blocks 0-10 frozen; LoRA in block 11 attn.qkv)"]
    VP --> IE
    PP --> PR["Fixed non-GT prompt policy -> frozen prompt_encoder"]
    VP --> PR

    IE --> LORA["LoRA update: W = W0 + (alpha / r) * B * A (A: 4x768, B: 2304x4)"]
    LORA --> MD["Frozen mask_decoder (gradients pass through to LoRA only)"]
    PR --> MD

    MD --> LOG["Mask logits [1, 1, 256, 256] (padding excluded)"]
    TR --> TGT["Aligned binary whole-gland mask (nearest-neighbor)"]
    VA --> VTGT["Aligned binary val mask (nearest-neighbor)"]

    LOG --> VLOSS["Pre-step val loss l_k^(val,t) with no_grad (round-start global adapter)"]
    VTGT --> VLOSS
    VLOSS --> VSTAT["Scalar site val loss sent to server (no scans or masks)"]

    LOG --> TLOSS["Binary segmentation loss (provisional: BCE / BCE+Dice)"]
    TGT --> TLOSS
    TLOSS --> BWD["Backward + optimizer step (update LoRA A,B or B-only)"]
    BWD --> SNAP["Detached adapter snapshot to CPU"]

    EP --> EVAL["Final frozen eval (no_grad) -> restore orig geometry -> threshold -> 3D stack"]
```

### 1.1 Provisional Model & Forward-Pass Specification

Starting from [`scripts/smoke_test_lora.py`](../../scripts/smoke_test_lora.py) (`peft 0.22.0`, `segment-anything 1.0`, `torch 2.14.1+cu130`, `python 3.13.18`, `CUDA 13.0`), the candidate configuration is:

| Component | Candidate / Provisional Design | Verified in Day 3? | Status |
| :--- | :--- | :---: | :--- |
| Backbone checkpoint | `sam_vit_b_01ec64.pth` (`93,735,472` base params; `93,747,760` w/ block-11 LoRA) | Yes | Fixed candidate |
| Frozen modules | `image_encoder` base weights, `prompt_encoder`, `mask_decoder` (`requires_grad = False`) | Yes (`frozen_unchanged: true`) | Provisional (any unfrozen decoder layers must match across methods) |
| Adapted projection | `image_encoder.blocks.11.attn.qkv` (fused QKV projection, `d_in = 768`, `d_out = 2304`) | Yes (1 block only) | **Provisional** — expanding to earlier blocks (`0–10`) or separate `q`/`v` requires new memory check ([Issue #18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18)) |
| LoRA factors | `A`: `[4, 768]` (`3,072` params, `12.0 KB` fp32); `B`: `[2304, 4]` (`9,216` params, `36.0 KB` fp32); total `12,288` (`48.0 KB` fp32, `0.0131%` of total) | Yes | **Provisional** (`r = 4`, `lora_alpha = 4`, `scale = alpha / r = 1.0`, `lora_dropout = 0.0`, `bias = "none"`) |
| `b_only` (`ffa_lora`) factor | Shared frozen `A^(0)` + trainable `B` only (`9,216` params, `36.0 KB` fp32 — **`-25.0%`** vs. `ab` on fused `attn.qkv`) | Not tested | **Provisional** (`50.0%` savings holds only when `d_in == d_out`, e.g., separate `q`+`v`) |
| Input canvas & precision | `[1, 3, 1024, 1024]`, `fp32`, `batch_size = 1` | Yes (synthetic) | **Provisional** (confirm resolution, AMP, and checkpointing after profiling) |
| Output logits | `[1, 1, 256, 256]` (mask decoder native resolution) | Yes (synthetic) | **Provisional** (confirm training loss at `256×256` vs. upsampled mask resolution) |
| Loss & optimizer | Day 3 used `binary_cross_entropy_with_logits` at `256×256` and `AdamW(lr=1e-4, weight_decay=0.0)` | Yes (1 synthetic step) | **Provisional** (confirm BCE vs. BCE+Dice, LR, weight decay before freeze) |
| Prompt strategy | Day 3 used 1 fixed foreground image-center point `[512.0, 512.0]` | Yes (synthetic) | **Provisional** — a fixed center point can miss the prostate gland; never derive eval prompts from reference masks |

> **Why validation-loss timing is explicitly called out:** In [PR #22](https://github.com/pewpewpaws/FedLoRA-Fair/pull/22) §0, site validation loss $\ell_k^{(\text{val}, t)}$ is computed locally on site $k$'s validation split using the **round-start global model** (before round $t$'s local steps, or right after round $t-1$ aggregation). The alternative—evaluating each site's post-local-training model—changes the weighting signal. The diagram above follows PR #22's **round-start global adapter** proposal (`torch.no_grad()`), with final timing marked **pending Gate 2 confirmation**.

### 1.2 Input Contract & Data Handoff with I2

All data-layer assumptions follow [`docs/intern12/day5_split_and_leakage_plan.md`](../intern12/day5_split_and_leakage_plan.md) (merged via PR #23 as a **proposed** switch pending Mentor sign-off at Gate 2):

- **Grayscale-to-RGB & normalization (provisional):** Replicate each 2D axial T2w slice across 3 channels, apply one fixed intensity mapping to SAM's `[0, 255]` input range, preserve aspect ratio, and apply SAM padding and normalization once. Agree with I2 on exact clipping/intensity mapping and target resolution before Week 2 `src/data/` implementation.
- **Mask alignment & padding:** Resample binary whole-gland masks with **nearest-neighbor** interpolation using identical crop/resize/padding geometry. **Exclude padded pixels from the segmentation loss** so border padding does not dominate gradients.
- **Metadata preserved locally:** Carry `site_id`, `patient_id`, `slice_index` (slice order), original volume shape, voxel spacing `(dx, dy, dz)`, and inverse image transform parameters locally so predictions can be restored to original patient geometry for 3D reconstruction.

---

## 2. Federated Learning Data-Flow Diagram (One Round + Final Evaluation)

Simulation runs sequentially across hospitals on one GPU. Sites remain logically isolated: **raw MRI scans, ground-truth masks, patient identifiers, and optimizer states never leave the site**. Keeping scans local alone does **not** guarantee formal privacy (e.g., differential privacy is out of scope).

```mermaid
flowchart TD
    G["Server holds global adapter for round t (plus fixed shared A0 if b_only)"] --> BCAST["Broadcast same round-t snapshot to each client k (fresh optimizer state)"]

    BCAST --> PREVAL["Client k optional val pass (no_grad) on val split -> scalar l_k^(val,t)"]
    PREVAL --> LTRAIN["Client k local training on train split only (never val or test)"]
    LTRAIN --> CPU["Detach adapter update (A_k, B_k or B_k) + method stats to CPU"]
    CPU --> CLEAN["Release client GPU state: opt, grads, batches, temp tensors"]
    CLEAN --> BAR{"All K planned clients finished round t?"}

    BAR -->|No| BCAST
    BAR -->|Yes| CHECK1{"Integrity checks: no missing site, exact shapes, finite values?"}
    CHECK1 -->|No| FAIL["Halt round; keep log with status=failed and error"]
    CHECK1 -->|Yes| WTS["Compute client weights w_k^(t) >= 0, sum = 1 (fedavg / qffl / loss_weighted / ffa)"]

    WTS --> COMB["Combine adapters using selected rule (ab / b_only / product) + optional dense layers"]
    COMB --> CHECK2{"Output shapes match and all tensors finite?"}
    CHECK2 -->|No| FAIL
    CHECK2 -->|Yes| NEXT["Store global adapter for round t + 1 (log w_k and loss stats)"]

    NEXT -->|More rounds| G
    NEXT -->|Training complete: final frozen eval only| FTEST["Load final global adapter (is_test_eval=true, post-Day-7 only)"]

    FTEST --> RECON["Each site predicts test slices, inverts geometry, thresholds, stacks 3D volume"]
    RECON --> DICE["Compute 3D patient Dice (no smoothing; empty rules logged)"]
    DICE --> AGGM["Per-site mean Dice_k + n_test,k -> aDice, wDice (+ w2Dice, Std, Gap, opt HD95)"]
    AGGM --> LOG["Write immutable experiments/runs/run_id.json + run validate_logs.py"]
```

### 2.1 Round-Boundary Isolation Rules

1. **Snapshot reset per site:** Load the exact round-`t` global adapter copy for every site `k`; **never** initialize site `k+1` from site `k`'s locally updated parameters.
2. **Fresh local optimizer:** Re-create optimizer state per client each round under the default proposal (avoiding cross-site momentum leakage).
3. **Barrier before aggregation:** Require updates from all `K` planned clients before computing weights or aggregating. Never silently drop a site that fails.
4. **Minimal server payload:** The server receives only detached CPU adapter tensors and the scalar statistics required by the active method (`n_k` if sample-weighted, training/val loss scalars, or `q-FedAvg` update/denominator scalars).
5. **No test-set feedback:** Held-out test splits remain sealed during development (`day < 7` enforces `is_test_eval: false`). Test losses or Dice scores **never** enter client weighting, smoothing, early stopping, or model selection.

---

## 3. Weighting Methods and LoRA Combining Rules (Aligned with PR #22)

Following [PR #22](https://github.com/pewpewpaws/FedLoRA-Fair/pull/22) (`docs/intern11/day5_weighting_and_combining.md`) and [`docs/intern14/day5_analysis_plan_v1.md`](../intern14/day5_analysis_plan_v1.md), **client weighting (`method`)** is decoupled from **LoRA factor combining (`aggregation`)**. Both keys match [`docs/shared/run_log_spec.md`](../shared/run_log_spec.md).

> **Hyperparameter naming alignment:** PR #22 and I4's analysis plan use `gamma` for the loss-weighting exponent so it does **not** collide with LoRA's scaling parameter `alpha` (`lora_alpha`). Note that [`docs/shared/run_log_spec.md`](../shared/run_log_spec.md) currently shows `{"alpha": 1.0}` only as an illustrative JSON example; actual Day 8+ runs should follow the frozen Gate 2 key names (`gamma`, `eps`, `w_max`, `ema_lambda`, `q`).

### 3.1 Client Weighting Methods (`method`)

| `method` | Role | Server Weighting Rule | Provisional `weighting_params` (Pending Gate 2) | Notes / Open Risks |
| :--- | :--- | :--- | :--- | :--- |
| `fedavg_lora` | Primary non-fairness baseline (**C1**) | Uniform `w_k = 1/K` *(recommended, matches equal-weight `aDice`)* or sample-count `n_k / sum(n_j)` | `{"scheme": "uniform"}` | Lock `uniform` vs. `sample_weighted` before Day 7 freeze |
| `qffl_lora` | Primary fairness baseline (**C2**) | **Exact `q-FedAvg`** (using `g_k`, `h_k` with Lipschitz constant `L` and loss `F_k^q`) **or** simplified normalized loss-power `p_k * max(F_k, eps)^q` | `{"variant": "<exact\|power>", "loss_src": "<train\|val>", "q": 2.0}` | **Critical:** If both `qffl_lora` and `loss_weighted` use normalized loss-power on the same loss with `q == gamma`, they become identical — lock distinct definitions at Gate 2 |
| `loss_weighted` | Proposed method (**ours**) | Power-law on site validation loss: `w_tilde_k = max(l_hat_k, eps)^gamma`, normalized to sum to 1, optional EMA `l_hat_k^(t) = (1 - ema_lambda)*l_hat_k^(t-1) + ema_lambda*l_k^(val,t)`, plus water-filling cap `w_k <= w_max` | `{"scheme": "power", "gamma": 1.0, "eps": 1e-6, "w_max": 0.5, "ema_lambda": 1.0}` | `gamma = 0.0` recovers uniform `fedavg_lora`. `softmax` (`beta`) is documented as an alternative in PR #22 only, not active. |
| `ffa_lora` | Adapter-aggregation control (**C3**) | Uniform `w_k = 1/K` with **no loss reweighting**; paired with `aggregation: "b_only"` | `{"scheme": "uniform"}` | **Not** a fairness-reweighting method — tests whether gains come from removing LoRA `A`/`B` cross-terms rather than loss weighting |

**Weighting edge cases (required for Week 2 implementation & Day 9 unit tests):**
- `NaN` or `Inf` in any site loss -> **fail the round** (`status: "failed"`, record offending `site_id`).
- Negative loss -> raise `ValueError` (segmentation loss must be >= 0).
- All site losses `0` or `< eps` -> fall back to uniform `1/K` and emit a warning in `notes`.
- Extreme loss on one site -> water-filling renormalization enforces `w_k <= w_max` (`w_max >= 1/K`) while maintaining `sum(w_k) = 1.0`.
- Small validation split (`n_val <= 3`–`5`) -> log per-round validation loss vectors and weights `w_k` in run metadata for variance diagnostics.

### 3.2 LoRA Combining Modes (`aggregation`)

All modes accept the same weights `{w_k}` computed above. Exact parameter and dense-matrix sizes below are verified for SAM ViT-B **fused `attn.qkv`** (`d_in = 768`, `d_out = 2304`, `r = 4`, `fp32`; multiply by `12` for all ViT-B blocks):

| `aggregation` | Update Rule | Cross-Term Error `E_cross` | Mutates Frozen `W0`? | Upload / Block (`attn.qkv`, `fp32`) | Server Dense Size / Block (`fp32`) | Status |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| `ab` | `A_bar = sum w_k A_k`, `B_bar = sum w_k B_k`, `dW = s * B_bar * A_bar` | **Non-zero** when sites diverge in `A` and `B` | No | `12,288` params (`48.0 KB`) | None (`O(r*(d_in+d_out))`) | Default candidate for `fedavg_lora`, `qffl_lora`, `loss_weighted` |
| `b_only` | Shared frozen `A^(0)` across all sites; `B_bar = sum w_k B_k`, `dW = s * B_bar * A^(0)` | **Zero** (exact linearity) | No | `9,216` params (`36.0 KB`, **`-25.0%`** vs. `ab`) | None | Mandatory **C3 control** (`ffa_lora`) & Day 12 ablation |
| `product` (3a: SVD, *FLAP-SAM*) | `dW_bar = s * sum w_k B_k A_k`; truncated SVD to rank `r` for redistribution | Zero cross-term (**SVD truncation error** if rank > `r`) | No | `12,288` params (`48.0 KB`) client | `1,769,472` params (`6.75 MB`, `144.0x` vs. `ab`) | Optional ablation pending compute budget |
| `product` (3b: Residual, *FedEx-LoRA*) | `R = dW_bar - s * B_bar * A_bar`; `W0^(t+1) = W0^(t) + R` | **Zero** (exact) | **Yes** | `12,288` params upload; `6.75 MB` dense `R` broadcast | `1,769,472` params (`6.75 MB`) | Optional exactness check / ablation reference |

- **Non-LoRA trainable layers (if ever unfrozen):** Aggregate dense parameters identically across methods with weighted averaging using the same `w_k`, keeping the exact unfrozen layer set identical across `fedavg_lora`, `qffl_lora`, `loss_weighted`, and `ffa_lora`.
- **Literature contrast (`FedSA-LoRA`, PR #21 row 20):** Shares `A` only and keeps `B` local (personalized per client, not a single global model). It is **not** an `aggregation` key in this global-model benchmark.
- **Keep C3 isolated:** Do not conflate `b_only` gains with fairness-weighting gains when interpreting `C1`/`C2`.

---

## 4. Patient-Level Splitting, Dataset Scope, and 3D Reconstruction

### 4.1 Latest Proposed Dataset Scope vs. Legacy `main` Manifest

The repository currently tracks **both** the legacy catalog (`data/metadata/site_manifest.csv`) and I2's newly merged **proposed** replacement ([`data/metadata/site_manifest_zenodo7013610_proposed.csv`](../../data/metadata/site_manifest_zenodo7013610_proposed.csv), [`day5_split_and_leakage_plan.md`](../intern12/day5_split_and_leakage_plan.md), PR #23). **No dataset switch is frozen until Mentor sign-off at Gate 2.**

| Option | Sites & Case Counts | License / Openness | Split & `n_test` Impact | Governance Status |
| :--- | :--- | :--- | :--- | :--- |
| **Proposed: `zenodo.7013610` (`Inst 2–7`)** | `INST2_PROSTATE3T` (45), `INST3_PROSTATEDX` (74), `INST4_PMRIDB` (82), `INST5_PROMISE12` (24), `INST6_PROMISE12` (24), `INST7_PROMISE12` (19) = **`268` patients** | `open`, **`CC BY 4.0`** (`589/589` paired volumes in `data.zip` incl. `Inst 1`) | **`60/20/20` (rec.):** `160/54/54` (`n_test = 9, 15, 16, 5, 5, 4`, **min `4`**). `70/15/15`: `188/41/39` (min `3`). | **Proposed — pending Mentor approval** (would resolve [Issue #13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13) & [Issue #17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17)) |
| **Legacy `site_manifest.csv`** | `RUNMC` (30), `BMC` (30), `I2CVB` (19, *restricted*), `UCL` (13), `BIDMC` (12), `HK` (12) = `116` cases | `I2CVB` **restricted**; raw TCIA `RUNMC`/`BMC` have **`0` masks**; `12` exact Radboud duplicates (`mid_slice_corr = 1.0`) vs. `PROMISE12` | `70/15/15`: `80/17/19` (`min n_test = 2` on `UCL`, `BIDMC`, `HK` — breaks `B = 5000` bootstrap) | Superseded by proposal unless Mentor directs otherwise |
| **Optional additions / backups** | `Inst 1` (`321` cases, capped 7th site); **Krakow / Ultragen** (`zenodo.7676958`, `114` `.tiff` pairs, `CC BY 4.0`); **BWH** (`QIN-PROSTATE-Repeatability`, `15` patients) | Open, `CC BY 4.0` | Optional external test / backup only | Krakow header `z = 1.0` looks like a TIFF default — **do not compute mm `HD95` until verified** |

**Explicitly excluded datasets (do not use):** `I2CVB` (restricted), `SAML` Google Drive bundle (no standalone license; includes `I2CVB`), `Prostate158` (`license: None`), `MSD Task05_Prostate` / `PROSTATEx` (Radboud overlap), and `UDE-prostate` (`other-open`, `9.95 GB`).

### 4.2 Data Integrity & Leakage Rules (Enforced Before Day 8 Split Freeze)

- **Whole-gland mask (`zenodo.7013610`):** `((mask == 4) | (mask == 5)).astype(np.uint8)`. Visually verified label swap on case `001000` slice 23: class `4` = Peripheral Zone (PZ), class `5` = Central Gland / Transition Zone (CG/TZ) (Zenodo text reverses those labels).
- **macOS archive filtering:** When reading `data.zip`, select only `m.startswith("data/") and m.endswith(".nii") and "/._" not in m`.
- **Variable voxel spacing:** `Inst 7` sample `005050` is `(512, 512, 50)` at `[0.273, 0.273, 2.2] mm`, whereas `Inst 1–6` samples are `[1.0, 1.0, 2.0] mm`. Inspect every volume header and resample explicitly in `src/data/`.
- **Strict patient-level ordering:** Split by 3D patient ID **strictly before** 2D slice extraction, z-clipping, cropping, normalization, or augmentation. Fit dataset-level stats strictly inside `train`.
- **I2 6-point leakage audit:** (1) pre-sliced filename rejection (`scripts/create_splits.py` exit code `2`), (2) disjoint `train/val/test` patient IDs + cross-site ID check (`--institution-map`), (3) all-pairs duplicate scan across all `589` volumes, (4) full header & non-empty mask audit, (5) `Inst 5/6/7` provenance documentation, (6) `test` split locked until post-Day-7 freeze.
- **Note on `scripts/create_splits.py` `LOSO`:** `loso_folds.json` is secondary only if GPU budget remains after primary in-domain comparisons.

### 4.3 3D Reconstruction & Evaluation Metric Flow

Following [`docs/intern14/day3_metric_definitions.md`](../intern14/day3_metric_definitions.md) and [`docs/intern14/day5_analysis_plan_v1.md`](../intern14/day5_analysis_plan_v1.md):

1. During final frozen evaluation (`is_test_eval: true`, post-Day-7 only), map each predicted 2D logit slice back to the patient's original in-plane spatial geometry using the locally stored inverse transforms (remove padding, invert resize).
2. Apply the agreed binarization threshold (provisional: logit `> 0` / prob `> 0.5`) and stack slices by stored `slice_index` to reconstruct the 3D patient binary prediction `P` aligned with ground-truth 3D mask `G`.
3. Compute exact binary **3D patient Dice** (no hidden smoothing): `Dice(P, G) = 2 * |P intersect G| / (|P| + |G|)`. Empty-mask rule: both empty -> `1.0`; exactly one empty -> `0.0` (count empty GT/predicted masks in `notes`).
4. Average patient Dice inside each site to obtain `Dice_k` (always reported alongside `n_test,k`).
5. Compute primary metrics: `aDice = (1/K) * sum(Dice_k)` (`avg_dice`) and `wDice = min_k(Dice_k)` (`worst_site_dice`). Secondary metrics: `Std`, `Gap`, `w2Dice` (mean of 2 lowest sites), optional `HD95` (mm, **only** if spacing verified for all included sites), `peak_vram_mb`, `duration_sec`, `gpu_name`.
6. **Note:** Whether to add an auxiliary 2D-slice Dice column for `FL-MedSegBench` comparison remains pending Day 7 confirmation.

---

## 5. GPU Memory Management and Sequential Client Cleanup

### 5.1 Genuine Verified Evidence (Day 3 & Day 1 Smoke Tests)

Cross-checked verbatim against [`experiments/smoke_tests/d03-smoke-none-s0-20261226-162511.json`](../../experiments/smoke_tests/d03-smoke-none-s0-20261226-162511.json) and [`d01-smoke-none-s0-20261224-183833.json`](../../experiments/smoke_tests/d01-smoke-none-s0-20261224-183833.json) (details in [`day4_gate1_memory_intern13.md`](day4_gate1_memory_intern13.md)):

| Field | Day 1 (`d01`, inference-only) | Day 3 (`d03`, 1-step LoRA) | Delta (`D3 - D1`) |
| :--- | :---: | :---: | :---: |
| Git commit / dirty | `ddab00c` (`false`) | `c15aeff` (`false`) | — |
| Hardware / platform | `Tesla T4` (`colab_t4`), `14,912.69 MB` total | `Tesla T4` (`colab_t4`), `14,912.69 MB` total | Software cap: `8,192 MB` |
| Peak allocated (`peak_vram_mb`) | `2,771.21 MB` (`5,420.79 MB` headroom) | **`3,537.25 MB`** (`4,654.75 MB` headroom) | **`+766.04 MB`** |
| Peak reserved (`notes.reserved`) | `3,104.0 MB` | **`3,894.0 MB`** | **`+790.0 MB`** |
| Wall-clock (`duration_sec`) | `16.304 s` | `11.916 s` (limit `900 s`) | `-4.388 s` |
| Trainable / total params | Inference only (`93,735,472` base) | `12,288 / 93,747,760` (`0.0131%`) | Block 11 `attn.qkv` only |
| Loss / grad norm / updates | N/A | `loss = 0.04692587`, `grad_norm = 0.0146588934` (`lora_A = 0.0`, `lora_B = 0.0146588935`), `frozen_unchanged = true` | Step 1 only (`B=0` init) |
| Scope | `rounds=0, epochs=0, max_steps=1, is_test_eval=false` | `rounds=0, epochs=0, max_steps=1, is_test_eval=false` | `SYNTHETIC` only |

> **Why 8,192 MB feasibility remains UNRESOLVED ([Issue #18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18)):**
> 1. **Blocks `0–10` activation retention:** Because only `blocks.11.attn.qkv` had `requires_grad=True`, PyTorch autograd did not retain activations for blocks `0–10`. Earlier-block LoRA will sharply increase peak VRAM.
> 2. **Step-1 `lora_A` gap:** Standard `B = 0` initialization yields `grad_norm(lora_A) = 0.0` on step 1; multi-step loops (`>= 2` steps) remain untested.
> 3. **Client handoff & allocator retention:** `rounds = 0` never exercised switching between hospital clients on one GPU.
> 4. **Software cap vs. physical 8 GB card:** `set_per_process_memory_fraction` on a `14,912.69 MB` Tesla T4 is not identical to a physical 8 GB GPU. Always record **both** allocated (`peak_vram_mb`) and reserved VRAM separately—do **not** add them together.

### 5.2 Planned Client Cleanup Protocol (Sequential Single-GPU Simulation)

After each client `k` completes its local steps (and before client `k+1` starts):
1. Copy the detached adapter tensors (`lora_A`, `lora_B`, or `lora_B` only) and scalar method statistics to **CPU** (no CUDA graph references retained).
2. Clear gradients (`optimizer.zero_grad(set_to_none=True)`), delete the client `optimizer`, loss/logit tensors, batch tensors, and temporary buffers.
3. Call `torch.cuda.synchronize()`, release unused cached blocks if needed (`torch.cuda.empty_cache()`), and record post-cleanup allocated and reserved VRAM to verify **no persistent growth across handoffs**.
4. Reset CUDA peak stats only **after** recording client `k`'s peak (never mask a peak from a prior client).
5. Reload the exact round-`t` global adapter onto the shared frozen backbone and instantiate a fresh optimizer for client `k+1`.

### 5.3 Staged Pre-Comparison Memory Verification

- **Proposed Day 6 synthetic check (I3, bounded slot):** In a booked synthetic-only slot (`<= 900 s`, `is_test_eval: false`, no tuning, no test data), run **`>= 2` consecutive steps** (verifying nonzero `lora_A` gradients/updates on step 2+) and a **simulated 2-client handoff**, logging allocated/reserved peaks, pre/post-cleanup memory, finite updates, frozen-weight integrity, and wall-clock time.
- **Planned Day 8 `E0` sweep (I4 [`day5_analysis_plan_v1.md`](../intern14/day5_analysis_plan_v1.md)):** Run the 50-step SAM + LoRA sweep across candidate batch sizes / block ranges to replace unmeasured GPU-hour formulas (`t_step`) before finalizing the shared frozen budget for `E1–E6`. *(No real throughput `t_step` has been measured yet.)*

---

## 6. Equal Computational Budgets & Evaluation Mapping

To keep primary comparisons (**C1**: `loss_weighted - fedavg_lora`; **C2**: `loss_weighted - qffl_lora`; **C3**: `loss_weighted` vs. `ffa_lora` `b_only` confound control) valid and unconfounded, **all compared methods must match identically** across:

- `sites` (identical site set; minimum viable floor `>= 4/6` open sites)
- `split_version` (frozen once on Day 8, e.g., `"v1-frozen-d08"`, separate split seed `42`)
- `budget` in run logs: `rounds`, `local_epochs`, `batch_size`, `max_steps`
- Model & training config: input resolution, intensity normalization, prompt policy, LoRA placement (`lora_blocks`, fused `attn.qkv` vs. `q`/`v`), rank `r`, `lora_alpha`, `lora_dropout`, precision (`fp32` vs. AMP), optimizer, learning rate, weight decay, training loss objective, and any unfrozen non-LoRA layers
- Random training seeds: proposed **`[42, 101, 202]`** (`S >= 3` matched seeds; never drop or replace a bad seed)
- Resampling protocol: patient-level non-parametric 95% **paired** bootstrap CIs (`B = 5000`, `bootstrap_seed = 2026`), proposed practical margins **`m_w = +0.03`**, **`m_a = 0.02`** (pending Day 7 freeze; see [`day5_analysis_plan_v1.md`](../intern14/day5_analysis_plan_v1.md) §4)

**Planned execution mapping (from I4 `day5_analysis_plan_v1.md` — unexecuted):** `E0` (D8 memory/throughput sweep) -> `E1` (D9 centralized + rerun) -> `E2` (D10 3-round FL smoke + Gate 3 rerun) -> `E3–E5` (D11 primary `fedavg_lora`, `qffl_lora`, `loss_weighted`, 3 seeds each) -> `E6` (C3 `ffa_lora` `b_only`, 3 seeds preferred or 1-seed fallback if GPU-tight) -> `A1–A2` (D12 `gamma` sweep & `product` vs. `ab`/`b_only`, **hard stop Day 12, 15:00**). Note: if any method hits OOM or needs a narrower config, **all** methods must adopt the same revised shared config under a newly logged check before running comparisons.

---

## 7. Failure Handling and Reproducibility

| Safeguard | Requirement |
| :--- | :--- |
| **Immutable run logs** | One JSON per run in `experiments/runs/<run_id>.json` (or `experiments/smoke_tests/<run_id>.json`) matching [`docs/shared/run_log_spec.md`](../shared/run_log_spec.md). Validate via `python scripts/validate_logs.py` (or `python3`). |
| **Preserve failed runs** | Log crashes, OOMs, disconnects, and integrity errors with `"status": "failed"` and non-null `"error"`. **Never delete or overwrite failed logs.** An OOM is a feasibility finding, not a Dice score. |
| **Hard stop conditions** | Stop and flag immediately on: missing client update, adapter shape/key mismatch, `NaN`/`Inf` in loss/grad/weights/adapters, negative loss, `weight_sum != 1` (tol `1e-6`), `w_k > w_max` after cap, OOM or `peak_vram_mb >= 8192`, or `duration_sec > 900` when `day < 7`. |
| **Clean commits & tracing** | Require `git_dirty: false` for Gate 3, Gate 4, and final paper tables. Store exact `command`, `git_commit`, `gpu_name`, `peak_vram_mb`, reserved VRAM, checkpoint SHA-256, and package versions. |
| **Seed separation** | Keep split seed (`42`), bootstrap seed (`2026`), and training seeds (proposed `[42, 101, 202]`) strictly separate and fixed across methods. |
| **Pre-Day-7 rules** | `day < 7` requires `is_test_eval: false`, `duration_sec <= 900`, no tuning, and **no test data**. |
| **Day 9 unit-test handoff** | Implement [PR #22](https://github.com/pewpewpaws/FedLoRA-Fair/pull/22) §5 tests before federated training: normalization, `gamma = 0.0` equivalence, water-filling cap, `NaN`/`Inf`/negative rejection, `b_only` zero cross-term, `ab` non-zero cross-term, `product`-Residual exactness, CPU determinism, and non-LoRA layer aggregation parity. |
| **Post-freeze changes** | After **Day 7 (Gate 2)** freeze, any change requires Mentor approval via `.github/ISSUE_TEMPLATE/plan_change.md` and disclosure in the paper. |
| **Known env caveat** | Colab's global `pip check` shows 4 preinstalled conflicts (`jedi`, `numba`, `datasets`/`fsspec`, `datasets`/`huggingface-hub`, logged in [`day3_daily_report_intern13.md`](day3_daily_report_intern13.md) §5); avoid unused imports or isolate a virtualenv if needed. |

---

## 8. Outstanding Mentor Decisions *(All Pending — No Approval Assumed)*

| # | Decision Needed Before Day 7 (Gate 2) Freeze | Options | Current Provisional Proposal | Owners / Tracking |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Dataset scope & 6 open sites** | `zenodo.7013610` (`Inst 2–7`, `268` patients, `CC BY 4.0`) vs. `Inst 1–7` vs. optional Krakow external test | `Inst 2–7` (6 balanced open sites; zero `I2CVB` / `SAML`) | I2 + Mentor ([Issue #17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17), PR #23) |
| **2** | **Split scheme** | `60/20/20` (`min n_test = 4`) vs. `70/15/15` (`min n_test = 3`) vs. 5-fold patient-level CV | `60/20/20` fixed patient-level split | I2 + I4 + Mentor ([Issue #13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13), PR #23) |
| **3** | **LoRA placement, rank & precision** | Keep `blocks.11.attn.qkv` (`r=4`, `alpha=4`, `fp32`) vs. expand blocks / separate `q+v` / AMP / checkpointing | Start at `blocks.11.attn.qkv`; gate expansion on new VRAM check | I3 + Mentor ([Issue #18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18), PR #19) |
| **4** | **Input preprocessing & loss/optimizer** | Target resolution, intensity mapping/clipping, padding exclusion, `256×256` vs. upsampled loss, BCE vs. BCE+Dice, LR/WD | `1024×1024` input, 3ch gray, SAM norm, nearest-neighbor masks, `AdamW(1e-4)` candidate | I2 + I3 + Mentor |
| **5** | **Prompt strategy** | Fixed image-center point vs. alternative non-GT-derived policy | Center point inherited from Day 3 — **flag miss risk**; confirm before freeze | I3 + Mentor |
| **6** | **Primary `aggregation` & `product` scope** | `ab` vs. `b_only` primary; whether `product`-SVD or `product`-Residual fits GPU-hour budget | `ab` primary; `b_only` for C3; `product` optional Day 12 ablation | I1 + I3 + Mentor ([PR #22](https://github.com/pewpewpaws/FedLoRA-Fair/pull/22)) |
| **7** | **Weighting formulas & val-loss timing** | `fedavg_lora` (`uniform` vs. `sample_weighted`); `qffl_lora` (`exact` vs. `power`, train vs. val loss, fixed `q`); `loss_weighted` (`gamma`, `eps`, `w_max`, `ema_lambda`); **val loss on round-start global vs. post-local model** | `uniform`, distinct `qffl_lora` (`q=2.0`), `gamma=1.0, w_max=0.5, ema_lambda=1.0`, **round-start global adapter** | I1 + I3 + I4 + Mentor ([PR #22](https://github.com/pewpewpaws/FedLoRA-Fair/pull/22)) |
| **8** | **Evaluation unit, margins & bootstrap** | 3D patient Dice (vs. +2D column); `w2Dice`; optional `HD95` (spacing-dependent); `m_w`, `m_a`; `percentile` vs. `BCa` | 3D patient Dice, `w2Dice`, `m_w=+0.03`, `m_a=0.02`, percentile `B=5000` | I4 + I2 + Mentor (PR #24) |
| **9** | **Equal budget, seeds & `ffa_lora` (C3) budget** | `rounds`, `local_epochs`, `batch_size`, `max_steps`; seeds; `E6` 3 seeds vs. 1-seed fallback | Set counts after `E0` timing; seeds `[42, 101, 202]`; prefer 3 seeds for `E6` | I3 + I4 + Mentor (PR #24) |
| **10** | **Pre-comparison memory check slot** | Bounded Day 6 synthetic check (`>= 2` steps + 2-client handoff, `<= 900 s`) + Day 8 `E0` 50-step sweep | Run both checks before freezing final multi-round budget | I3 + I4 + Mentor ([Issue #18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18)) |

---

## 9. Day 5 Deliverable Summary

- **Produced:** Two GitHub-compatible Mermaid diagrams (SAM ViT-B + LoRA local client flow; one-round federated data flow + final frozen evaluation) and explicit cross-team interface contracts covering data (`I2`), model/federation (`I3`), weighting/combining (`I1`), evaluation (`I4`), memory feasibility, equal budgets, failure handling, reproducibility, and 10 open Mentor decisions.
- **Not performed:** No GPU experiments, no data downloads, no test-set access, no edits to teammates' files or existing logs, no Day 6 implementation, and no claims of model quality or Mentor approval.
