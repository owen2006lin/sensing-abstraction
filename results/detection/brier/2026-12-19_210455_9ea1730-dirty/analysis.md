---
run_id: 2026-12-19_210455_9ea1730-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-19T21:07:20
reviewed: 2026-12-19T21:16:22
---

# Analysis

## Summary

Both learned models beat the constant baseline by a wide margin on every branch: BSS 0.42–0.68, AUROC 0.91–0.98. On per-target Brier, however, the full classifier and the MLP are indistinguishable (BSS differences ≤ 0.014 with heavily overlapping CIs), and the MLP has the higher AUROC on the mutual and pooled branches. The full classifier's only edge is on the 4-class pair joint (joint Brier 0.2148 vs 0.2240). Its probabilities also depart from their own noise floor in opposite directions on the two branches, while the MLP's match theirs almost exactly.

## Against expectation

Table I values (point estimate [95% scene-bootstrap CI]) from `tables/table_1.csv`:

| model | branch | Brier | BSS | AUROC |
|---|---|---|---|---|
| constant | non-mutual | 0.06491 [0.05884, 0.07102] | 0 | 0.5 |
| constant | mutual | 0.1080 [0.1015, 0.1146] | 0 | 0.5 |
| constant | pooled | 0.08997 [0.08530, 0.09440] | 0 | 0.5 |
| mlp | non-mutual | 0.02186 [0.01828, 0.02507] | 0.6632 [0.6164, 0.7084] | 0.9757 [0.9672, 0.9837] |
| mlp | mutual | 0.06246 [0.05791, 0.06703] | 0.4215 [0.3915, 0.4511] | 0.9162 [0.9060, 0.9259] |
| mlp | pooled | 0.04548 [0.04245, 0.04846] | 0.4945 [0.4680, 0.5210] | 0.9436 [0.9368, 0.9499] |
| ours | non-mutual | 0.02096 [0.01774, 0.02403] | 0.6771 [0.6339, 0.7207] | 0.9838 [0.9793, 0.9882] |
| ours | mutual | 0.06294 [0.05744, 0.06826] | 0.4172 [0.3737, 0.4587] | 0.9061 [0.8921, 0.9192] |
| ours | pooled | 0.04538 [0.04197, 0.04890] | 0.4956 [0.4627, 0.5272] | 0.9287 [0.9174, 0.9393] |

**Ours lower Brier than both baselines on every branch.** Met against the constant baseline. Not met against the MLP:

| branch | Ours | MLP | lower |
|---|---|---|---|
| non-mutual | 0.02096 | 0.02186 | Ours |
| mutual | 0.06294 | 0.06246 | MLP |
| pooled | 0.04538 | 0.04548 | about equal |

**BSS clearly positive with a CI excluding 0.** Met on every branch for both learned models. The lowest lower bound is Ours on mutual, 0.3737. This is the case the context warned about: with thousands of targets, a CI excluding 0 says little on its own. The size, around 0.42–0.68, is what matters, and it is large.

**AUROC well above 0.5.** Met: Ours scores 0.9838, 0.9061 and 0.9287. But the MLP is higher on mutual (0.9162 vs 0.9061) and pooled (0.9436 vs 0.9287). Ours is higher only on non-mutual (0.9838 vs 0.9757). The context named "the MLP matching or beating Ours on a branch" as a sign of a bad model. That sign is present on the mutual branch and pooled.

**A branch where Ours is much worse.** Both models score much lower BSS on mutual than on non-mutual: 0.4172 vs 0.6771 for Ours, 0.4215 vs 0.6632 for the MLP. The MLP shows the same drop, so it reflects the mutual branch being harder to predict, not a defect of the pair model.

**Constant baseline.** BSS is 0 with CI [0, 0], and AUROC is 0.5 on every branch, both as expected by construction (computed notes). The context worried that a single pooled rate would let the learned models earn BSS just for knowing the branch rate. The data show this effect is small:
- B1 predicts 0.9013; the test rates are 0.9313 (non-mutual) and 0.8776 (mutual).
- That miscalibration is exactly B1's reliability term: 0.000895 on non-mutual (1.4% of its Brier 0.06491) and 0.000563 on mutual (0.5% of 0.1080).
- So at most about 0.01 of a learned model's BSS on any branch comes from knowing the branch rate.

**Brier against noise floor (calibration of sharpness).** Brier minus noise floor, computed from `tables/scores.csv`:

| model | non-mutual | mutual | mutual joint |
|---|---|---|---|
| MLP | −0.000165 | −0.000405 | +0.00307 |
| Ours | −0.01129 | +0.01318 | +0.04957 |

The MLP's Brier sits on its own noise floor on every branch. Ours does not, in two opposite ways:

- **Non-mutual: Brier below the noise floor.** The Brier is 0.02096 against a floor of 0.03225. Outcomes are more predictable than the independent classifier's probabilities claim, which is the pattern of an underconfident model.
- **Mutual: Brier above the noise floor.** Per target, 0.06294 against 0.04976. For the joint, 0.2148 against 0.1652. The pair model claims more certainty than the outcomes bear out, i.e. it is overconfident, most strongly in its joint.

The Murphy reliability terms for Ours are small: 0.000457 on non-mutual and 0.000360 on mutual. But see Concerns: the 15-bin decomposition is coarse at a 0.90 base rate.

**Mutual joint (where coupling should show).** Ours has joint Brier 0.2148 [0.1969, 0.2338] and bss_joint 0.4587 [0.4173, 0.4993]. The MLP, which treats pairs as independent, has 0.2240 [0.2087, 0.2401] and 0.4356 [0.4069, 0.4633]. The direction matches the context's expectation, but the gap is small: 0.0092 in joint Brier, about 4%. Ours' joint is also the most overconfident quantity in the table (+0.0496 above its noise floor).

## Effect size vs significance

This test computes no p-value. Which p-value to add is still to be decided. All inference here is through percentile scene-bootstrap CIs.

- **Learned models vs constant.** The effect is large and unambiguous. The BSS lower bounds are at least 0.37 on every branch, and AUROC rises from 0.5 to 0.91–0.98. This would hold up under any reasonable test.
- **Ours vs MLP, per target.** The Brier differences are 0.0009 (non-mutual, in Ours' favour), 0.0005 (mutual, in the MLP's favour) and 0.0001 (pooled). For scale, the gain from constant to either learned model is about 0.044 on pooled Brier. These differences are far too small to change a decision, whatever their significance.
  - Caution: the CIs above are each model's own, not CIs of the paired difference. Every model saw the same resampled drops, so a paired difference CI could be narrower than the overlap of the two marginal CIs suggests. This run doesn't compute one.
- **Ours vs MLP, AUROC.** The gaps are 0.010 on mutual and 0.015 on pooled, both in the MLP's favour. Their marginal CIs barely overlap: on pooled, Ours' upper bound is 0.9393 and the MLP's lower bound is 0.9368. These are the largest Ours-vs-MLP differences in the table, and they go against Ours.
- **Ours vs MLP, joint Brier.** The difference is 0.0092. This is the only comparison where Ours leads by more than rounding, and the marginal CIs overlap substantially.
- **Where the CIs come from.** The bootstrap resamples 4,567 test drops drawn from only 5 scenarios. The CIs capture drop-to-drop noise within those scenarios, not variation between scenarios.

## Change since last run

None. This is the first run of this test.

## Concerns and anomalies

- **The baseline matches or beats the model.** The MLP matches Ours on per-target Brier and beats it on mutual and pooled AUROC. The MLP uses only `IndepFeature` columns and assumes pairs are independent. On per-target metrics, the pair model and the richer full-classifier features show no benefit in this run.
- **Ours' two submodels are miscalibrated in opposite directions:** underconfident on non-mutual, overconfident on mutual (see the noise-floor table). One likely consequence is visible in pooled AUROC. Ours is better on non-mutual by 0.008 and worse on mutual by 0.010, yet worse pooled by 0.015 (0.9287 vs 0.9436). Pooled AUROC also depends on how targets from the two branches are ranked against each other. If the two submodels' probabilities sit on different scales, that cross-branch ranking suffers. This is an interpretation, not something this test isolates.
- **Possible cause on non-mutual (hypothesis).** The independent classifier stopped at best_iteration 75 at learning rate 0.03 (`spec.json`). Its early stopping watches both `auc` and `average_precision` with `first_metric_only = false`, so it stops when either metric stalls. Few trees at a small learning rate leave probabilities shrunk toward the base rate, which fits the underconfidence seen here.
- **The Murphy decomposition is noticeably approximate.** rel − res + unc exceeds the Brier score by up to 0.00404 (Ours, non-mutual, 19% of its Brier 0.02096), and by 0.00336 for the MLP on non-mutual. Reliability and resolution should be read as rough indications only. Most equal-mass bins sit near p ≈ 1 at these base rates, which hides miscalibration that the noise-floor gap shows.
  - The script was meant to add a computed note reporting this gap, but it read a `reconstructed_brier` column that `branch_metrics` does not produce, so the note never appeared. That is fixed in the working tree for future runs; this record is unchanged.
- **Uncommitted working tree.** This run came from a working tree with uncommitted changes. It can be reproduced only from the `changed_sha256` state, not from commit `9ea1730` alone.

## Next steps

1. **Paired difference CI, Ours − MLP.** Add a paired bootstrap CI for the Brier difference, per branch and for the joint, using the resamples `score_models` already draws (`return_boots`). This settles whether the 0.0092 joint gap and the AUROC gaps exceed resampling noise. It is also the "Ours vs MLP" p-value option.
2. **Write the context for `detection/ece_mc_null` and run it.** The noise-floor gaps predict that it will reject calibration for Ours on both branches but not for the MLP. Seeing that outcome would confirm the miscalibration reading above.
3. **Add a reliability diagram per branch** for Ours and the MLP as a record figure, with more bins or adaptive bins near p ≈ 1, to see where Ours' non-mutual probabilities are too timid and its mutual ones too sharp.
4. **Retrain the independent classifier with `first_metric_only = True` or a logloss early-stopping metric** and check whether best_iteration rises and the non-mutual Brier − noise floor gap (−0.0113) closes. That would be a new model and a new run of this test.
5. **Recalibrate each branch separately** (Platt or isotonic, fit on the early-stopping split) and rerun, to see whether pooled AUROC recovers towards the MLP's 0.9436 once the branches share a scale.
6. **Rerun the bootstrap grouped by `scenario_id`,** or do leave-one-scenario-out. With 5 scenarios that shows how much wider the CIs become when scenario-to-scenario variation counts.
