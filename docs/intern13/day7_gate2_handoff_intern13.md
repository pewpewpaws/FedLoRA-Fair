# Gate 2 handoff | Proposal coverage, analysis decisions and GPU request

**Team 1 · Day 7 · I3 contribution for review**

The [memory section](day7_gate2_memory_intern13.md) is ready for integration. This handoff maps the team's available work. The repository records dataset and split approvals. Other model and analysis decisions below remain candidates until the team supplies the decision record. [PR #27](https://github.com/pewpewpaws/FedLoRA-Fair/pull/27) was closed without merging. This handoff does not rely on its files or replace the shared board.

## Proposal coverage

| Section | Owner and source | Integration point |
| --- | --- | --- |
| 1. Problem | [I1, `2](../intern11/day6_proposal_research_methods.md) | Uneven segmentation performance across sites |
| 2. Abstract | [I1, `1](../intern11/day6_proposal_research_methods.md) | Describe planned comparisons without claiming results |
| 3. Literature | [I1, `3](../intern11/day6_proposal_research_methods.md) | Federated fairness, adapters and segmentation |
| 4. Gap | [I1, `4](../intern11/day6_proposal_research_methods.md) | Separate weighting effects from adapter-combination effects |
| 5. Hypothesis | [I1, `5](../intern11/day6_proposal_research_methods.md) | Improve the weakest site while protecting the mean |
| 6. Method | [I1, `6](../intern11/day6_proposal_research_methods.md) | Confirm q-FFL variant and validation timing |
| 7. Architecture | [I3, final memory section](day7_gate2_memory_intern13.md) | Last-block reference, FP32 and INT8 check, client isolation |
| 8. Datasets and licences | [I2, PR #29](https://github.com/pewpewpaws/FedLoRA-Fair/pull/29) | Use the decisions on [#13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13) and [#17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17) where older drafts differ |
| 9. Baselines | [I1, baseline definitions](../intern11/day3_baselines.md) | FedAvg-LoRA, q-FFL-style LoRA and fixed-A control |
| 10. Metrics | [I4, `1](../intern14/day6_proposal_eval_risks.md) | Per-patient 3D Dice, site means and paired uncertainty |
| 11. Experiment plan | [I4, ``2–3](../intern14/day6_proposal_eval_risks.md) | Shared seeds, ablations and measured GPU budget |
| 12. Limitations | [I4, ``4–5](../intern14/day6_proposal_eval_risks.md) | Small sites, single-GPU simulation and memory uncertainty |
| 13. References | [I1, `8](../intern11/day6_proposal_research_methods.md) | Reconcile citations after integrating the dataset decision |

## Analysis plan for confirmation

Adopt the [decision table](../intern14/day4_gate1_decision_criteria.md) and [analysis plan](../intern14/day5_analysis_plan_v1.md) as the proposed basis. Record any conflicting meeting decision before implementation.

- **Primary outcomes.** Average patient-level 3D Dice within each site. Take the minimum site mean for worst-site Dice and the unweighted average of site means for average Dice. Report the individual site counts. A site with four test patients can have a wide interval.
- **Contrasts.** Compute loss-weighted minus FedAvg-LoRA (C1) and loss-weighted minus q-FFL-style LoRA (C2). Keep the same trainable factors for both comparisons. Use the fixed-A, B-only control (C3) to check whether combining factors could explain the result.
- **Pairing.** Proposed training seeds are 42, 101 and 202. Retain each seed result and report mean and standard deviation. Use the same sampled patient IDs within each site across methods, recompute the minimum and mean in each bootstrap replicate, and form paired 95% intervals for the differences. Proposed settings are 5,000 replicates and bootstrap seed 2026. Confirm the interval method before observing outcomes.
- **Interpretation.** Support requires the lower confidence bound for worst-site improvement to exceed 0.03 and the lower bound for average change to be at least −0.02 against both baselines, with C3 unable to explain the gain. Harm applies if either baseline comparison has an average upper bound below −0.02 or a worst-site upper bound below −0.03. Otherwise report an inconclusive result.
- **Decisions to record.** Confirm the exact q-FFL loss source and exponent, FedAvg weighting, the proposed loss-weight cap, A+B versus B-only control budget, preprocessing, prompt, precision and training limits. A future approval should link the team decision, date and scope.

## GPU allocation request for Days 8–13

**Draft for coordination. No reservation has been made.** Request a Colab T4 for the first bounded E0 check. Target 15 minutes (0.25 GPU-hour) initially. If the full sweep cannot finish, preserve the partial evidence and request a follow-up slot. Record actual timing through the [booking template](../../.github/ISSUE_TEMPLATE/gpu_run_request.md) before every run. Use the [team runner proposal](https://github.com/pewpewpaws/FedLoRA-Fair/pull/28) only after checking its reviewed version.

| Day | Work and compute request | Decision or output |
| --- | --- | --- |
| 8 | E0, synthetic memory and throughput. Include pending short paired checks only if booked. | Measure steady-state seconds per step, peaks and cleanup. Record the batch, block set and actual step count for each configuration. |
| 9 | E1, centralized reference plus one reproducibility rerun | Request twice the measured central-run time |
| 10 | E2, three federated rounds plus fresh E1 reproduction | Request the three-round time plus one central run |
| 11 | E3–E5, three methods × three seeds. E6, three proposed control runs | Budget nine primary runs and three controls separately |
| 12 | A1–A2, four to eight optional trials if the budget allows | Prioritize primary comparisons. No new GPU runs after 15:00 on Day 12. |
| 13 | V1, independent regeneration from saved logs and five-number trace | CPU only, zero new GPU hours |

For one full-participation run without dropped final batches, let each site have `S_k` training slices and batch size `B`. Count batches separately because different sites cannot fill each other's incomplete batches. Use the actual executed step cap if one applies.

```text
steps per round = local epochs × sum over sites of ceil(S_k / B)
GPU hours per run = (rounds × steps per round × seconds per step
                     + validation, handoff and setup seconds per run) / 3600
```

For partial participation, compute the sum separately for each round. Multiply each run type by its planned count, then add the proposed 25–30% contingency once. Do not extrapolate from the 11.916-second Day 3 process, which included setup. Exact hours require the audited slice counts and E0 timing. Preserve at least three matched seeds for each primary method. Escalate budget cuts for review before changing the agreed plan.

## Week 2 secretary transition

The [shared task board](../shared/task_board.md) assigns I2 to Week 1 and I3 to Week 2. Handover confirmation is pending. Ask I2 for the current board and summary links, unresolved review comments, booking records and meeting decisions. Reconcile competing board edits in PRs #28 and #29 before changing shared files. Keep one owner, evidence link, blocker and next action per task. Include the 09:30 stand-up notes and linked reports due by 17:30. Keep [#18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18) open pending measurements.
