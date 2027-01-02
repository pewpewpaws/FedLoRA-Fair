# Days 7–9 — Gate 2 Lock, Cross-Team Reviews & Day 9 Federation Code + Unit Tests (Intern 11 / I1)

- **Author / Role:** Arjun H Nair (`@pewpewpaws`) — **Intern 11 / I1 (Research & Methods, Team 1)**
- **Date:** Days 7–9 (`2026-12-30` – `2027-01-02`)
- **Related specs:** [`day5_weighting_and_combining.md`](day5_weighting_and_combining.md) · [`day6_proposal_research_methods.md`](day6_proposal_research_methods.md) · [`../shared/run_log_spec.md`](../shared/run_log_spec.md)

---

## 1. Day 7 (Gate 2) — Plan Freeze & Mentor Sign-Off

- **Data & Splits Lock (Issues [#13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13) & [#17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17)):** Mentor approved switching from the legacy `116`-case manifest to **`zenodo.7013610` (`Inst 2–7`, `268` patients, `CC BY 4.0`)** with **`60/20/20`** patient-level splits (`--seed 42`). Staged in [PR #28](https://github.com/pewpewpaws/FedLoRA-Fair/pull/28) (`data/metadata/site_manifest.csv` updated, Krakow citation fixed).
- **8 GB Memory Gate (Issue [#18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18)):** Remains gated on I3's Day 8 `E0` 50-step sweep (`blocks.11.attn.qkv`, `fp32` vs. `int8`, `bs=1` vs. `bs=2`).

---

## 2. Day 8 — Cross-Team Review & Open PR Audit (`I1 → I2` Review Ring)

Audited all open PRs (`#29`, `#30`, `#31`, `#35`, `#36`, `#37`, `#38`):
- **I2 ([PR #29](https://github.com/pewpewpaws/FedLoRA-Fair/pull/29) & [PR #36](https://github.com/pewpewpaws/FedLoRA-Fair/pull/36)):** Verified `0` broken links (`15/15` in #29, `7/7` in #36), frozen `Inst 2–7` splits (`159 / 54 / 55`, `min_n_test = 4`), `0` disallowed binaries, and `0` cross-site duplicates.
- **I3 ([PR #30](https://github.com/pewpewpaws/FedLoRA-Fair/pull/30), [PR #31](https://github.com/pewpewpaws/FedLoRA-Fair/pull/31), [PR #35](https://github.com/pewpewpaws/FedLoRA-Fair/pull/35)):** Verified `35/35` links in #35 and `python3 scripts/validate_logs.py` passed all `10` smoke-test logs (`9 ok`, `1 failed` preserved) with `0` warnings.
- **I4 ([PR #37](https://github.com/pewpewpaws/FedLoRA-Fair/pull/37) & [PR #38](https://github.com/pewpewpaws/FedLoRA-Fair/pull/38)):** Verified `5/5` links in #37 and checked `experiment_queue.csv` / `run_log_sheet.csv` in #38 strictly match `10` real smoke-test logs with zero invented numbers.

---

## 3. Day 9 — Federation Weighting & LoRA Combining Implementation

Implemented the pre-specified federation module in [`src/federation/`](../../src/federation/__init__.py) and all **9 unit tests** (plus EMA / `q-FedAvg` checks) in [`tests/test_federation.py`](../../tests/test_federation.py):

| Module / File | Implemented Functionality |
| :--- | :--- |
| [`src/federation/weighting.py`](../../src/federation/weighting.py) | `fedavg_lora` (`uniform`, `size`), `qffl_lora` (`compute_qffl_power_weights` + exact `qfedavg_step`), `loss_weighted` (`power` & `softmax`, EMA `update_ema_losses`, water-filling `apply_water_filling_cap`), `ffa_lora`, and strict `NaN`/`Inf`/negative loss rejection + all-zero uniform fallback. |
| [`src/federation/combining.py`](../../src/federation/combining.py) | `combine_lora_ab`, `combine_lora_b_only`, `combine_lora_product_residual` (`FedEx-LoRA`), `combine_lora_product_svd` (`FLAP-SAM`), `aggregate_non_lora_state`, and `aggregate_adapters` dispatcher supporting both pure Python matrices and `torch.Tensor` state dicts. |
| [`tests/test_federation.py`](../../tests/test_federation.py) | Verifies all 9 checklist items from `day5_weighting_and_combining.md` §5: normalization, `gamma=0.0` uniform equivalence, `w_max` water-filling cap, `NaN`/`Inf`/negative rejection + zero fallback, `b_only` zero cross-term, `ab` analytical cross-term residual (`< 1e-12`), `product`-Residual exactness, CPU determinism, and identical non-LoRA layer aggregation. |

### Verification
- `python3 -m unittest discover -s tests -v` → **10/10 tests passed** (`0` failures, `0` errors).
- `python3 scripts/validate_logs.py --check-template` and `--runs-dir experiments/smoke_tests` → **0 warnings**.
