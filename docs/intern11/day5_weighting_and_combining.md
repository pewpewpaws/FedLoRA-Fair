# Day 5 — Client Weighting Function & LoRA Combining Options (Intern 11 / I1)

- **Author / Role:** Arjun H Nair (`@pewpewpaws`) — **Intern 11 / I1 (Research & Methods, Team 1)**
- **Date:** Day 5 (`2026-12-28`)
- **Deliverable (`Team_1_FedLoRA-Fair_Your_14-Day_Guide.pdf`, p. 3):** Method note specifying the client weighting function and the `A`, `B`, and `product` LoRA combining options.
- **Related specs on `main`:** [`docs/shared/run_log_spec.md`](../shared/run_log_spec.md) · [`docs/shared/paper_comparison.md`](../shared/paper_comparison.md) · [`docs/intern11/day3_baselines.md`](day3_baselines.md) · [`docs/intern14/day4_gate1_decision_criteria.md`](../intern14/day4_gate1_decision_criteria.md)
- **Related open PRs / issues (not yet on `main`):**
  - PR [#21](https://github.com/pewpewpaws/FedLoRA-Fair/pull/21) (`docs/intern11/day4_gate1_gap_and_hypothesis.md` & `FedSA-LoRA` row 20)
  - PR [#19](https://github.com/pewpewpaws/FedLoRA-Fair/pull/19) (I3 Day 4 Gate 1 memory risk & mitigation)
  - PR [#20](https://github.com/pewpewpaws/FedLoRA-Fair/pull/20) (I2 split guards & doc sync)
  - Issues [#13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13) (small `n_test` / split scheme), [#17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17) (open 6th site), [#18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18) (8,192 MB VRAM proof)

> **Role switch notice (`2026-12-28`, Day 5):** Arjun (`@pewpewpaws`) switched from **Intern 4 (I4 — Evaluation & Experiments)** to **Intern 1 (I1 — Research & Methods)** starting on Day 5.
> - Anagha's Days 1–4 I1 files in `docs/intern11/` (and open PR [#21](https://github.com/pewpewpaws/FedLoRA-Fair/pull/21)) remain intact and attributed to Anagha.
> - Arjun's Days 1–4 I4 files in `docs/intern14/` remain intact and attributed to Arjun.
> - **Review circle update (`I1 → I2 → I3 → I4 → I1`):** `@pewpewpaws` (now I1) reviews **I2**; the incoming **I4** (or any non-author teammate) reviews **I1**.

> **Pre-Day-7 & honesty notice:** This note is **documentation only** (no GPU run, no test-set access, no tuning). Proposed hyperparameter defaults below are **candidates to lock at Day 7 Gate 2**, not frozen decisions. Numerical weighting examples in Section 1.4 are **synthetic illustrative inputs**, not experimental results. We make no claim of "novelty" or "state-of-the-art" performance.

---

## 0. Notation & Setup

- **Sites:** $k \in \{1, \dots, K\}$ (target $K = 6$; minimum fallback $K \ge 4$ per project guide).
- **Round:** $t \in \{1, \dots, T\}$.
- **Frozen backbone weight:** $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ inside SAM ViT-B (never updated directly except in the explicit residual variant `product`-Residual below).
- **LoRA adapter on site $k$ after local training in round $t$:**

$$
A_k^{(t)} \in \mathbb{R}^{r \times d_{\text{in}}}, \qquad
B_k^{(t)} \in \mathbb{R}^{d_{\text{out}} \times r}, \qquad
s = \frac{\alpha}{r}, \qquad
\Delta W_k^{(t)} = s \, B_k^{(t)} A_k^{(t)}.
$$

- **Site sample count:** $n_k$ (number of training patients or slices — must be consistent across sites; patient-level vs. slice-level to lock at Day 7).
- **Validation loss:** $\ell_k^{(\text{val}, t)} \ge 0$ computed **locally** on site $k$'s held-out **validation split** (never test data!) using the **previous global model** evaluated before round $t$'s local steps (or right after round $t-1$ aggregation). Only the scalar loss $\ell_k^{(\text{val}, t)}$ and adapter update leave the site; no patient scans are shared.
- **Aggregation weights:** $w_k^{(t)} \ge 0$ with $\sum_{k=1}^{K} w_k^{(t)} = 1$.

All `method` and `aggregation` labels below match [`docs/shared/run_log_spec.md`](../shared/run_log_spec.md):
- `method`: `"fedavg_lora"`, `"qffl_lora"`, `"ffa_lora"`, `"loss_weighted"` (plus `"smoke"`, `"centralized"`).
- `aggregation`: `"none"`, `"ab"`, `"b_only"`, `"product"`.

---

## 1. Client Weighting Functions (All 4 Methods)

### 1.1 `fedavg_lora` — Plain Averaging Baseline (Non-Fairness)

Two standard definitions exist:

$$
w_k^{\text{unif}} = \frac{1}{K} \qquad \text{vs.} \qquad w_k^{\text{size}} = \frac{n_k}{\sum_{j=1}^{K} n_j}.
$$

- **Recommended default:** **Uniform** $w_k = 1/K$, because our primary fairness metric `aDice` weights every hospital equally regardless of site size (see [`docs/intern14/day3_metric_definitions.md`](../intern14/day3_metric_definitions.md)) and our 6 candidate sites are unbalanced. Using $n_k$-weighting would systematically favor the largest site before any fairness effect is measured.
- **To lock at Day 7:** Pick **one** definition (`uniform` or `sample_weighted`) and record it in `weighting_params` (e.g., `{"scheme": "uniform"}`).

### 1.2 `qffl_lora` — q-FFL-Style Fairness Baseline

From *Fair Resource Allocation in Federated Learning* (Li et al., ICLR 2020, [`arXiv:1905.10497`](https://arxiv.org/abs/1905.10497)), the global `q-FFL` objective is:

$$
\min_{\theta} \; f_q(\theta) = \sum_{k=1}^{K} \frac{p_k}{q + 1} \, F_k(\theta)^{q + 1},
$$

where $F_k(\theta) \ge 0$ is site $k$'s loss, $p_k$ is its base weight (e.g., $1/K$ or $n_k / \sum n_j$), and $q \ge 0$ controls fairness strength ($q = 0$ recovers standard `FedAvg`).

**Exact `q-FedAvg` update (with Lipschitz estimate $L$):**

$$
\Delta_k^{(t)} = L \left( \theta^{(t)} - \theta_k^{(t+1)} \right), \qquad
g_k^{(t)} = F_k(\theta^{(t)})^{q} \, \Delta_k^{(t)}, \qquad
h_k^{(t)} = q \, F_k(\theta^{(t)})^{q - 1} \left\| \Delta_k^{(t)} \right\|_2^2 + L \, F_k(\theta^{(t)})^{q},
$$

$$
\theta^{(t+1)} = \theta^{(t)} - \frac{\sum_{k=1}^{K} g_k^{(t)}}{\sum_{k=1}^{K} h_k^{(t)}}.
$$

**Simplified LoRA-adapted option (loss-power weighting):** If applying the exact $h_k^{(t)}$ denominator to split LoRA factors $(A_k, B_k)$ proves numerically unstable or hard to compare apples-to-apples, use the normalized loss-power weights:

$$
w_k^{(t)} = \frac{p_k \cdot \max\!\left(F_k(\theta^{(t)}),\, \varepsilon\right)^{q}}{\sum_{j=1}^{K} p_j \cdot \max\!\left(F_j(\theta^{(t)}),\, \varepsilon\right)^{q}}, \qquad \varepsilon = 10^{-6}.
$$

- **Critical distinction to lock at Day 7:** Record clearly whether `qffl_lora` uses (a) **exact `q-FedAvg`** vs. **simplified loss-power weighting**, (b) **training loss** $F_k^{\text{train}}$ (original Li et al. 2020) vs. **validation loss** $\ell_k^{\text{val}}$, and (c) a **single fixed $q$** (e.g., `q = 2.0`, already illustrated in `run_log_spec.md`). If both `qffl_lora` and `loss_weighted` use normalized loss-power weights on the same loss with $q = \gamma$, they become mathematically identical — so **document the exact difference** (e.g., exact `q-FedAvg` with train loss vs. capped/smoothed val-loss weighting) before Gate 2 so the comparison is honest and meaningful.

### 1.3 `loss_weighted` — Proposed Validation-Loss Weighting

**Primary formula (power-law weighting):**

$$
\tilde{w}_k^{(t)} = \left( \max\!\left(\hat{\ell}_k^{(t)},\, \varepsilon\right) \right)^{\gamma}, \qquad
w_k^{(t)} = \frac{\tilde{w}_k^{(t)}}{\sum_{j=1}^{K} \tilde{w}_j^{(t)}},
$$

where:
- $\varepsilon = 10^{-6}$ prevents division by zero or $0^0$ issues.
- $\gamma \ge 0$ is the fairness strength exponent ($\gamma = 0$ recovers uniform `fedavg_lora` exactly). Proposed default: **$\gamma = 1.0$**; planned Day 12 sweep: $\gamma \in \{0.0, 0.5, 1.0, 2.0\}$.
- **Optional EMA smoothing** to damp round-to-round noise from tiny site validation splits (see Issue [#13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13)):

$$
\hat{\ell}_k^{(t)} = (1 - \lambda)\,\hat{\ell}_k^{(t-1)} + \lambda\,\ell_k^{(\text{val}, t)}, \qquad \lambda \in (0, 1],
$$

with $\hat{\ell}_k^{(1)} = \ell_k^{(\text{val}, 1)}$. Setting $\lambda = 1.0$ disables smoothing (raw current-round validation loss). Proposed default: $\lambda = 1.0$ (or `0.5` if val-split variance is high — decide at Day 7, **no tuning on test data**).

- **Weight cap (water-filling renormalization):** To prevent one noisy or corrupted site from dominating an aggregation round, enforce $w_k^{(t)} \le w_{\max}$ (proposed default: $w_{\max} = 0.50$; for $K = 6$, any valid cap must satisfy $w_{\max} \ge 1/K \approx 0.167$). Algorithm:
  1. Compute raw unclipped weights $w_k = \tilde{w}_k / \sum_j \tilde{w}_j$.
  2. While any unlocked site has $w_k > w_{\max}$: lock those sites at $w_{\max}$, subtract locked mass from remaining mass ($1 - \sum_{i \in \text{locked}} w_{\max}$), and redistribute the remaining mass proportionally to $\tilde{w}_k$ across unlocked sites.
  3. Stop when all sites satisfy $w_k \le w_{\max}$ and $\sum_k w_k = 1$.

- **Optional alternative (`softmax` temperature weighting, documented for completeness only — do NOT run unless swapped at Day 7):**

$$
w_k^{(t)} = \frac{\exp\!\left(\beta \, \hat{\ell}_k^{(t)}\right)}{\sum_{j=1}^{K} \exp\!\left(\beta \, \hat{\ell}_j^{(t)}\right)}, \qquad \beta \ge 0.
$$

Note: use log-sum-exp shifting ($\beta \hat{\ell}_k - \max_j \beta \hat{\ell}_j$) to avoid overflow. Unlike power-law weighting, softmax is shift-invariant (adding $+0.1$ to every site's loss leaves weights unchanged) and depends on the absolute scale of the loss (e.g., Dice loss in $[0, 1]$ vs. BCE+Dice).

**Edge-case rules (required for I3 implementation & Day 9 tests):**

| Condition | Required Behavior |
| :--- | :--- |
| Any $\ell_k^{(\text{val}, t)}$ is `NaN` or `Inf` | **Raise error / fail the round** and log `"status": "failed"` with the offending `site_id`. Never silently drop a site or replace with `0`. |
| All $\ell_k^{(\text{val}, t)} = 0$ (or all `< ε`) | Fall back to uniform weights $w_k = 1/K$ and emit a warning in the run log. |
| Single site has $\ell_k \gg$ others | Water-filling cap enforces $w_k \le w_{\max}$ and keeps $\sum w_k = 1$. |
| Negative loss value (e.g., signed objective bug) | Reject with `ValueError` (segmentation Dice / BCE+Dice loss must be $\ge 0$). |
| Very small validation split (e.g., $n_{\text{val}} \le 3$ patients) | Flag high variance in `notes`; record the exact validation loss vector per round alongside `w_k` for post-hoc diagnostics. |

### 1.4 Synthetic Illustrative Worked Example (NOT Experimental Data)

Suppose 6 sites produce **hypothetical** validation losses $\ell^{(\text{val})} = [0.18,\; 0.21,\; 0.34,\; 0.26,\; 0.42,\; 0.39]$ (no smoothing, $\lambda = 1.0$, $\varepsilon = 10^{-6}$). Computed in Python:

| Weighting Formula | Site 1 (`0.18`) | Site 2 (`0.21`) | Site 3 (`0.34`) | Site 4 (`0.26`) | Site 5 (`0.42`) | Site 6 (`0.39`) | Sum |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Power-law, $\gamma = 0.0$ (= uniform `fedavg_lora`) | `0.167` | `0.167` | `0.167` | `0.167` | `0.167` | `0.167` | `1.000` |
| Power-law, $\gamma = 0.5$ | `0.131` | `0.141` | `0.180` | `0.157` | `0.200` | `0.192` | `1.000` |
| Power-law, $\gamma = 1.0$ *(proposed default)* | `0.100` | `0.117` | `0.189` | `0.144` | `0.233` | `0.217` | `1.000` |
| Power-law, $\gamma = 2.0$ *(no cap / `w_max=0.30`)* | `0.055` | `0.075` | `0.197` | `0.115` | `0.300` | `0.259` | `1.000` |
| Power-law, $\gamma = 2.0$ + `w_max = 0.25` *(cap active)* | `0.062` | `0.085` | `0.223` | `0.130` | `0.250` | `0.250` | `1.000` |
| Softmax, $\beta = 5.0$ *(reference option)* | `0.083` | `0.096` | `0.185` | `0.124` | `0.275` | `0.237` | `1.000` |

### 1.5 `ffa_lora` — Adapter-Aggregation Control (C3, NOT a Fairness Method)

Uses **uniform weights** $w_k = 1/K$ with **no loss reweighting**, paired with `aggregation = "b_only"` (see Section 2.2). This is the **C3 control** from Sun et al. (ICLR 2024, [`arXiv:2403.12313`](https://arxiv.org/abs/2403.12313)) — it tests whether any gain comes from fixing LoRA's `A`/`B` cross-term averaging error rather than from fairness reweighting. (Correction carried forward from [`docs/intern11/day3_baselines.md`](day3_baselines.md).)

---

## 2. LoRA Combining Options (`aggregation` in `run_log_spec.md`)

All options take the same weights $\{w_k^{(t)}\}_{k=1}^{K}$ from Section 1 so weighting and combining remain cleanly decoupled in code.

### 2.1 Option `ab` — Independent Averaging of `A` and `B`

$$
\bar{A}^{(t)} = \sum_{k=1}^{K} w_k^{(t)} A_k^{(t)}, \qquad
\bar{B}^{(t)} = \sum_{k=1}^{K} w_k^{(t)} B_k^{(t)}, \qquad
\Delta W_{\text{ab}}^{(t)} = s \, \bar{B}^{(t)} \bar{A}^{(t)}.
$$

**Cross-term error (exact algebra):** The true weighted average of local weight updates is $\overline{\Delta W}^{(t)} = s \sum_{k=1}^{K} w_k^{(t)} B_k^{(t)} A_k^{(t)}$. Subtracting $\Delta W_{\text{ab}}^{(t)}$ gives:

$$
E_{\text{cross}}^{(t)} = \overline{\Delta W}^{(t)} - \Delta W_{\text{ab}}^{(t)}
= s \left[ \sum_{k=1}^{K} w_k^{(t)} B_k^{(t)} A_k^{(t)}
- \left( \sum_{k=1}^{K} w_k^{(t)} B_k^{(t)} \right) \left( \sum_{j=1}^{K} w_j^{(t)} A_j^{(t)} \right) \right]
= s \sum_{k=1}^{K} \sum_{j \ne k} w_k^{(t)} w_j^{(t)} \left( B_k^{(t)} A_k^{(t)} - B_k^{(t)} A_j^{(t)} \right).
$$

- **Why this matters:** In general $E_{\text{cross}}^{(t)} \ne 0$ whenever sites diverge in both $A_k$ and $B_k$ (non-IID hospitals). That is why `ab` must be checked against `b_only` and/or `product`.
- **Server cost:** Low — operates only on the low-rank factors $A_k, B_k$.
- **Exact size on SAM ViT-B fused `attn.qkv`** ($d_{\text{in}} = 768$, $d_{\text{out}} = 2304$, $r = 4$, `fp32`):
  - Per block: $r(d_{\text{in}} + d_{\text{out}}) = 4(768 + 2304) = \mathbf{12{,}288}$ params (**`48.0 KB`** `fp32`).
  - Across all 12 ViT-B blocks: `147,456` params (**`576.0 KB`** `fp32`).

### 2.2 Option `b_only` — Freeze `A`, Average `B` Only (`FFA-LoRA`)

Based on **FFA-LoRA** (Sun et al., ICLR 2024, [`arXiv:2403.12313`](https://arxiv.org/abs/2403.12313)): initialize a **single shared** matrix $A^{(0)} \in \mathbb{R}^{r \times d_{\text{in}}}$ identically on all sites, freeze $A_k^{(t)} \equiv A^{(0)}$ for every site $k$ and round $t$, and train + aggregate **only** $B_k^{(t)}$ (initialized to `0`):

$$
\bar{B}^{(t)} = \sum_{k=1}^{K} w_k^{(t)} B_k^{(t)}, \qquad
\Delta W_{\text{b\_only}}^{(t)} = s \, \bar{B}^{(t)} A^{(0)}.
$$

**Zero cross-term proof:** Because $A_k^{(t)} = A^{(0)}$ is constant across all $k$, linearity gives:

$$
s \sum_{k=1}^{K} w_k^{(t)} B_k^{(t)} A^{(0)}
= s \left( \sum_{k=1}^{K} w_k^{(t)} B_k^{(t)} \right) A^{(0)}
= s \, \bar{B}^{(t)} A^{(0)}
\quad \Longrightarrow \quad
E_{\text{cross}}^{(t)} = 0.
$$

- **Exact communication/parameter savings clarification (corrects informal wording in [`day3_baselines.md`](day3_baselines.md)):**
  - `b_only` saves $d_{\text{in}} / (d_{\text{in}} + d_{\text{out}})$ of adapter parameters. This equals **`50.0%` only when $d_{\text{in}} = d_{\text{out}}$** (for example, separate `q` and `v` projections of size `768×768`: `12,288 → 6,144` params, `48.0 → 24.0 KB` `fp32`).
  - For SAM ViT-B **fused `attn.qkv`** ($d_{\text{in}} = 768$, $d_{\text{out}} = 2304$, $r = 4$): `b_only` has $r \cdot d_{\text{out}} = \mathbf{9{,}216}$ params (**`36.0 KB`** `fp32`) vs. `12,288` params (`48.0 KB`) for `ab` — a **`25.0%` reduction** (not 50%). Across 12 blocks: `110,592` params (`432.0 KB` `fp32`).
- **Memory caveat:** Freezing `A` reduces adapter parameters, optimizer state, and upload bytes, **not** early ViT activation memory — per `PEFT-SAM` ([`arXiv:2502.00418`](https://arxiv.org/abs/2502.00418)), ViT-B training under 8,192 MB is activation-gradient bound (tracked by I3 in Issue [#18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18) and PR [#19](https://github.com/pewpewpaws/FedLoRA-Fair/pull/19)).

### 2.3 Option `product` — Average Full Products $\Delta W_k = s B_k A_k$

The server reconstructs each site's dense update and forms the exact weighted average:

$$
\overline{\Delta W}^{(t)} = s \sum_{k=1}^{K} w_k^{(t)} B_k^{(t)} A_k^{(t)} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}.
$$

Because $\overline{\Delta W}^{(t)}$ generally has rank up to $\min(K r, d_{\text{in}}, d_{\text{out}}) > r$, the server needs a rule to send an update back to sites. Two literature-backed variants exist:

- **Variant `3a` — `FLAP-SAM` truncated SVD re-factorization** (Asokan et al., 2024, [`arXiv:2407.21739`](https://arxiv.org/abs/2407.21739)):
  1. Compute truncated SVD: $\overline{\Delta W}^{(t)} \approx U_r \Sigma_r V_r^\top$ keeping the top $r$ singular components.
  2. Re-factorize into rank-$r$ matrices sent back to clients (e.g., $B^{(t+1)} = U_r \Sigma_r^{1/2} / \sqrt{s}$, $A^{(t+1)} = \Sigma_r^{1/2} V_r^\top / \sqrt{s}$, so $s B^{(t+1)} A^{(t+1)} = U_r \Sigma_r V_r^\top$).
  - **Pro:** Keeps $W_0$ untouched and keeps client download size at rank $r$.
  - **Con:** Introduces **rank-$r$ SVD truncation error** $\|\overline{\Delta W}^{(t)} - U_r \Sigma_r V_r^\top\|_F$ whenever the sum has rank $> r$, plus server SVD cost.

- **Variant `3b` — `FedEx-LoRA` residual addition** (Singhal et al., ACL 2025, [`arXiv:2410.09432`](https://arxiv.org/abs/2410.09432)):
  1. Compute $\bar{A}^{(t)}, \bar{B}^{(t)}$ (as in `ab`) and the exact residual:

  $$
  R^{(t)} = \overline{\Delta W}^{(t)} - s \, \bar{B}^{(t)} \bar{A}^{(t)}.
  $$

  2. Add the residual into the base weight: $W_0^{(t+1)} = W_0^{(t)} + R^{(t)}$, and distribute $(\bar{A}^{(t)}, \bar{B}^{(t)})$ (plus $R^{(t)}$ or updated $W_0^{(t+1)}$) so the effective update equals $\overline{\Delta W}^{(t)}$ **exactly**.
  - **Pro:** Zero cross-term error **and** zero SVD truncation error.
  - **Con:** **Mutates the frozen backbone weight $W_0$** (every site must receive $R^{(t)}$ or the updated $W_0^{(t+1)}$ each round, expanding download size to dense $d_{\text{out}} \times d_{\text{in}}$ unless compressed, and complicating direct comparison against strictly frozen-backbone runs).

- **Server dense-matrix size on SAM ViT-B fused `attn.qkv`** ($768 \times 2304$, `fp32`):
  - Per block: `1,769,472` params (**`6.75 MB`** `fp32`, which is **`144.0×` larger** than `ab` at `r=4`).
  - Across all 12 blocks: `21,233,664` params (**`81.00 MB`** `fp32`). This fits comfortably in CPU/RAM on the server, though SVD + residual broadcasts add compute and bandwidth cost.

### 2.4 Side-by-Side Combining Matrix

| Option (`aggregation` key) | Cross-Term Error | Truncation Error | Mutates Frozen `W₀`? | `attn.qkv` (`768×2304, r=4`) Upload / Block (`fp32`) | Separate `q+v` (`2×768×768, r=4`) Upload / Block (`fp32`) | Role in FedLoRA-Fair |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`ab`** (`B̄ Ā`) | **Non-zero** ($E_{\text{cross}}$) | None | No | `12,288` params (`48.0 KB`) | `12,288` params (`48.0 KB`) | Default baseline option (matches standard LoRA FL) |
| **`b_only`** (`FFA-LoRA`) | **Zero** (exact) | None | No | `9,216` params (`36.0 KB`, **`-25.0%`**) | `6,144` params (`24.0 KB`, **`-50.0%`**) | **C3 control** & Day 12 `A+B` vs. `B-only` ablation |
| **`product`-SVD** (`FLAP-SAM`) | Zero | **Yes** (if rank $> r$) | No | `12,288` params (`48.0 KB`) client; `6.75 MB` server | `12,288` params (`48.0 KB`) client; `4.50 MB` server | Optional follow-up / stretch check |
| **`product`-Residual** (`FedEx-LoRA`) | Zero | **Zero** (exact) | **Yes** | `12,288` params upload; `6.75 MB` dense `R` broadcast | `12,288` params upload; `4.50 MB` dense `R` broadcast | Optional exactness check (unit-test & ablation reference) |
| *`FedSA-LoRA` (context only)* | N/A (personalized) | N/A | No | Shares `A` only; keeps `B` local | Shares `A` only; keeps `B` local | **Literature contrast only** (PR [#21](https://github.com/pewpewpaws/FedLoRA-Fair/pull/21) row 20) — **not** an aggregation key because local `B` produces personalized, not single global, models |

---

## 3. Non-LoRA Trainable Layers (Decoder / Output Heads)

If any non-LoRA modules (for example, mask decoder parameters or selective `θ_UP` / `θ_HYP` layers as in `FLAP-SAM`) are unfrozen and trained:
- Aggregate each trainable dense tensor $\phi_k^{(t)}$ with plain weighted averaging using the **exact same weights** $w_k^{(t)}$ from Section 1:

$$
\bar{\phi}^{(t)} = \sum_{k=1}^{K} w_k^{(t)} \phi_k^{(t)}.
$$

- Keep the exact set of unfrozen non-LoRA layers **identical across all compared methods** (`fedavg_lora`, `qffl_lora`, `ffa_lora`, `loss_weighted`) so architectural differences cannot confound the fairness comparison.

---

## 4. Proposed Day 7 Freeze Table & Day 12 Ablation Mapping

Candidate configuration to confirm at **Day 7 Gate 2** (maps directly to `method`, `aggregation`, and `weighting_params` in [`docs/shared/run_log_spec.md`](../shared/run_log_spec.md)):

| Run Group | `method` | `aggregation` | Proposed `weighting_params` | Seeds | Purpose |
| :--- | :--- | :--- | :--- | :---: | :--- |
| Main baseline | `"fedavg_lora"` | `"ab"` *(or `"b_only"` if chosen globally)* | `{"scheme": "uniform"}` | `>= 3` | Plain averaging baseline |
| Fairness baseline | `"qffl_lora"` | same as above | `{"variant": "<exact|power>", "loss_src": "<train|val>", "q": 2.0}` | `>= 3` | Literature fairness baseline |
| Proposed method | `"loss_weighted"` | same as above | `{"scheme": "power", "gamma": 1.0, "eps": 1e-6, "w_max": 0.5, "ema_lambda": 1.0}` | `>= 3` | Primary hypothesis test |
| Control (C3) | `"ffa_lora"` | `"b_only"` | `{"scheme": "uniform"}` | `>= 3` *(confirm budget at Day 7)* | Separates aggregation-math gain from fairness weighting |
| Day 12 ablation — strength | `"loss_weighted"` | primary | `gamma` $\in \{0.0, 0.5, 1.0, 2.0\}$ (`0.0` checks `fedavg_lora` equivalence) | per frozen plan | Weight-strength sensitivity |
| Day 12 ablation — combining | `"fedavg_lora"` & `"loss_weighted"` | `"ab"` vs. `"b_only"` *(+ optional `"product"`)* | matched to main runs | per frozen plan | Tests cross-term effect under both uniform and loss weighting |

---

## 5. Day 9 Combining & Weighting Unit-Test Checklist (for I1 + I3)

When the federation code lands in Week 2 (Day 9 per 14-day guide — **not** implemented on Day 5), write unit tests covering:

1. **Normalization:** $\sum_{k=1}^{K} w_k = 1$ (within `1e-6`) and $w_k \ge 0$ for every weighting mode (`uniform`, `size`, `power`, `softmax`).
2. **Equivalence at $\gamma = 0$:** `loss_weighted(losses, gamma=0.0)` equals uniform `[1/K, ..., 1/K]` within `1e-6`.
3. **Cap enforcement:** When one site has extreme loss (e.g., `[0.01, 0.01, 0.01, 0.01, 0.01, 10.0]`, `gamma=2.0`, `w_max=0.50`), verify $\max_k w_k \le 0.50 + 10^{-12}$ and $\sum_k w_k = 1.0$.
4. **Edge-case rejection:** `NaN`, `Inf`, and negative losses raise `ValueError`; all-zero losses trigger uniform fallback with warning.
5. **`b_only` zero cross-term:** With shared random $A^{(0)}$ and distinct random $B_k$, assert $\| s \bar{B} A^{(0)} - s \sum w_k B_k A^{(0)} \|_{\infty} < 10^{-6}$.
6. **`ab` non-zero cross-term:** With distinct random $(A_k, B_k)$, assert $\| s \bar{B} \bar{A} - s \sum w_k B_k A_k \|_F > 0$ and verify it equals the analytical residual $E_{\text{cross}}$.
7. **`product`-Residual exactness:** Assert $\| (W_0 + R + s \bar{B}\bar{A}) - (W_0 + s \sum w_k B_k A_k) \|_{\infty} < 10^{-6}$.
8. **Determinism:** Identical inputs and seeds yield bit-identical aggregated tensors on CPU.
9. **Non-LoRA layers:** Unfrozen decoder tensors aggregate identically across `ab`, `b_only`, and `product` when weights $w_k$ match.

---

## 6. Open Decisions to Lock Before Day 7 Gate 2

| # | Decision Needed | Options | Owner / Input Needed |
| :---: | :--- | :--- | :--- |
| 1 | `fedavg_lora` base weight | Uniform `1/K` *(recommended)* vs. sample-count `n_k / Σ n_j` | I1 + I4 + Mentor |
| 2 | `qffl_lora` exact variant & loss source | Exact `q-FedAvg` on train loss vs. normalized loss-power on val loss; fixed `q` value | I1 + I3 + Mentor |
| 3 | `loss_weighted` defaults | Confirm `gamma = 1.0`, `w_max = 0.50`, `ema_lambda = 1.0` (no post-Day-7 tuning on test) | I1 + I4 + Mentor |
| 4 | Primary `aggregation` mode & `product` scope | `ab` vs. `b_only` as primary; whether `product`-SVD or `product`-Residual fits in Day 11–12 GPU hours | I1 + I3 (with memory numbers from Issue [#18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18) / PR [#19](https://github.com/pewpewpaws/FedLoRA-Fair/pull/19)) |
| 5 | `ffa_lora` (C3) seed count | Full `>= 3` seeds vs. 1–3 seed ablation check if 8,192 MB runtime is tight | I1 + I4 + Mentor |
| 6 | LoRA target modules & encoder block range | Fused `attn.qkv` vs. separate `q`/`v`, rank `r`, Late LoRA block cutoff (from I3 Day 6–8 memory profile) | I3 + Mentor |
| 7 | Dataset & split resolution | Final 6 open sites & split scheme (Issues [#13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13) and [#17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17)) | I2 + Mentor |
