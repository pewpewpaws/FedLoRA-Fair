# Day 6 daily report | Intern 13 · Model & Federation

**Hidayath · Team 1 · Proposal Draft v1 · Prepared 30 December 2026**

## Work submitted for review

- Wrote [section 7 on architecture and memory](day6_proposal_architecture_memory.md) for `D6-I13-01`. It defines the SAM ViT-B and LoRA training path, the data interface for I2, the order of client operations and the FP32 versus INT8 memory check.
- Incorporated the lead's decisions on [patient splits](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13) and [dataset access](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17). The plan covers six institutions, 268 patients and the 160/54/54 split. The [dataset and leakage draft](https://github.com/pewpewpaws/FedLoRA-Fair/pull/29) describes the outstanding audit.
- Matched the proposed client weighting and factor-combination rules to [I1's methods](../intern11/day6_proposal_research_methods.md) and linked the comparisons to [I4's metrics and risk plan](../intern14/day6_proposal_eval_risks.md).

## Evidence and limits

| Check | Finding |
| --- | --- |
| [Day 1](../../experiments/smoke_tests/d01-smoke-none-s0-20261224-183833.json) and [Day 3](../../experiments/smoke_tests/d03-smoke-none-s0-20261226-162511.json) | Peak allocated memory rose from 2,771.21 MiB for inference to 3,537.25 MiB for one synthetic FP32 LoRA step. Both original logs remain unchanged. |
| CPU model inspection | Loaded the verified SAM ViT-B checkpoint outside the repository. Counted 48 encoder linear weight matrices with 84,934,656 elements. The last-block rank-4 adapter exposes 12,288 trainable values. |
| [8-bit proposal in PR #28](https://github.com/pewpewpaws/FedLoRA-Fair/pull/28) | Storing the 48 matrices as one-byte values would reduce raw weight payload by 243 MiB before overhead. Actual GPU savings remain unknown. |
| [Run log validation](../../scripts/validate_logs.py) | Both original smoke logs and the template passed with zero warnings. The regular runs folder contained no run logs. |
| Day 6 GPU evidence | Pending. No paired FP32/INT8 GPU measurement, real MRI training, tuning or held-out test evaluation is reported in this submission. |

## Handoff

- **I2** can review the proposed image geometry, clipping, validity mask and prompt policy in section 7.1. These settings still need agreement before implementation.
- **I3 and I4** should record the GPU slot before running the paired check. Keep each raw JSON, including failures, and validate it against the [run log specification](../shared/run_log_spec.md). Review the adapter gradients for both clients and check memory after cleanup.
- **Open risk** remains [#18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18). The [mentor's 8-bit recommendation](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18#issuecomment-8221585815) guides the comparison. The Day 8 E0 sweep must establish whether the shared configuration fits the 8,192 MiB target.
- **Cross-team review** remains a separate team task. The proposed task board in [PR #28](https://github.com/pewpewpaws/FedLoRA-Fair/pull/28) assigns coordination to I1 and I4. No external review comments are claimed here.
