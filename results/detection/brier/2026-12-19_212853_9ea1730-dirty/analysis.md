---
run_id: 2026-12-19_212853_9ea1730-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-19T21:33:12
reviewed: 2026-12-19T22:34:07
---

# Analysis

## Summary

The Brier, BSS and AUROC results are identical to the previous run. Both learned models beat the constant baseline by a wide margin. The full classifier and the MLP are tied on per-target Brier, and the MLP has the higher AUROC on mutual and pooled. The new MC null shows that the MLP's probabilities are fully consistent with the outcomes on every branch, including the pair joint (p 0.63–0.99, |z| ≤ 0.50). The full classifier is rejected at the p floor on non-mutual (underconfident, z −5.22), mutual (overconfident, z +7.01) and the pair joint (overconfident, z +7.86).

## Against expectation

Table I (`tables/table_1.csv`; Brier, BSS and AUROC as in the previous run):

| model | branch | Brier [95% CI] | BSS [95% CI] | AUROC | Brier null p |
|---|---|---|---|---|---|
| constant | non-mutual | 0.06491 [0.05884, 0.07102] | 0 | 0.5 | 0.0020 |
| constant | mutual | 0.1080 [0.1015, 0.1146] | 0 | 0.5 | 0.0020 |
| constant | pooled | 0.08997 [0.08530, 0.09440] | 0 | 0.5 | 0.6553 |
| mlp | non-mutual | 0.02186 [0.01828, 0.02507] | 0.6632 [0.6164, 0.7084] | 0.9757 | 0.9930 |
| mlp | mutual | 0.06246 [0.05791, 0.06703] | 0.4215 [0.3915, 0.4511] | 0.9162 | 0.8951 |
| mlp | pooled | 0.04548 [0.04245, 0.04846] | 0.4945 [0.4680, 0.5210] | 0.9436 | 0.8651 |
| ours | non-mutual | 0.02096 [0.01774, 0.02403] | 0.6771 [0.6339, 0.7207] | 0.9838 | 0.0020 |
| ours | mutual | 0.06294 [0.05744, 0.06826] | 0.4172 [0.3737, 0.4587] | 0.9061 | 0.0020 |
| ours | pooled | 0.04538 [0.04197, 0.04890] | 0.4956 [0.4627, 0.5272] | 0.9287 | 0.0400 |

**Ours lower Brier than both baselines on every branch.** Met against the constant baseline. Not met against the MLP:

| branch | Ours | MLP | lower |
|---|---|---|---|
| non-mutual | 0.02096 | 0.02186 | Ours |
| mutual | 0.06294 | 0.06246 | MLP |
| pooled | 0.04538 | 0.04548 | about equal |

**BSS clearly positive, CI excluding 0.** Met on every branch for both learned models. The lowest lower bound is 0.3737 (Ours, mutual). As the context warns, the size (0.42–0.68) is what matters, and it is large.

**AUROC well above 0.5.** Met: Ours scores 0.9838, 0.9061 and 0.9287. But the MLP is higher on mutual (0.9162) and pooled (0.9436). The context named "the MLP matching or beating Ours on a branch" as a sign of a bad model; that sign is present.

**A branch where Ours is much worse.** BSS on mutual is lower than on non-mutual for both models: Ours 0.4172 vs 0.6771, MLP 0.4215 vs 0.6632. The MLP shares the drop, so the mutual branch is harder for any model, not just a weakness of the pair model.

**Constant baseline.** BSS is 0 with CI [0, 0], and AUROC is 0.5 on every branch, both by construction. Its single rate is 0.9013 against branch rates of 0.9313 (non-mutual) and 0.8776 (mutual). The MC null rejects it on both branches:
- non-mutual: excess −0.02407, z −6.35
- mutual: excess +0.01914, z +6.28
- pooled: not rejected, p 0.6553, z 0.45, because the pooled test rate 0.9000 almost equals B1's rate. This matches the context's expectation.

**MC null: a well-calibrated model has excess near 0 and a p that is not small.** Excess is observed Brier − null mean, from `tables/mc_null.csv`:

| model | branch | excess | null sd | z | p |
|---|---|---|---|---|---|
| mlp | non-mutual | −0.0000383 | 0.00169 | −0.02 | 0.9930 |
| mlp | mutual | −0.000362 | 0.00192 | −0.19 | 0.8951 |
| mlp | pooled | −0.000227 | 0.00133 | −0.17 | 0.8651 |
| mlp | joint | +0.00328 | 0.00653 | +0.50 | 0.6274 |
| ours | non-mutual | −0.01129 | 0.00216 | −5.22 | 0.0020 (floor) |
| ours | mutual | +0.01322 | 0.00189 | +7.01 | 0.0020 (floor) |
| ours | pooled | +0.00297 | 0.00139 | +2.13 | 0.0400 |
| ours | joint | +0.04975 | 0.00633 | +7.86 | 0.0020 (floor) |

The MLP meets the expectation on every row. Ours fails it, in the direction the noise-floor gaps in the previous run suggested:
- **Underconfident on non-mutual.** The observed Brier is below anything the null produced: 0.02096 against a null 2.5–97.5% range of [0.02817, 0.03665].
- **Overconfident on mutual,** and most strongly in the pair joint: 0.2148 against [0.1536, 0.1778].
- **Pooled hides it.** The two errors partly cancel there, to z 2.13. This matches the context's warning that pooled numbers can hide branch-level problems.

**Mutual joint (where coupling should show).** Ours has joint Brier 0.2148 against the MLP's 0.2240, a 0.0092 advantage. But the MLP's joint, which assumes independence, is *not* rejected by the null (p 0.6274, z 0.50). For the baselines, the context notes that the joint null tests calibration and independence together. So at this sample size, the observed pair outcomes are consistent with two independent targets at the MLP's marginals. Meanwhile, the full classifier's joint is strongly overconfident.

## Effect size vs significance

Six cells are at the two-sided floor 2/1001 = 0.0020 (computed notes): Constant non-mutual, mutual and joint, and Ours non-mutual, mutual and joint. For cells at the floor, compare z and the excess instead of p.

- **Ours.** The excess is about 0.011–0.013 Brier per target on each branch, i.e. 5–7 null sds. That is more than ten times the per-target Brier gap between Ours and the MLP (under 0.001). Read against the constant → learned gain of about 0.044 (pooled), Ours' branch-level miscalibration is roughly a quarter to a third of that gain. That is large enough to matter for a simulator that samples from these probabilities. On the joint, the excess of 0.0497 is 23% of the observed 0.2148.
- **MLP.** No cell is anywhere near significant: the smallest p is 0.6274, and the largest |excess| is 0.00328 on the joint, within one null sd.
- **Constant.** It rejects only where its rate differs from the branch rate, as expected. This says nothing new about the learned models.
- **Why so many rejections.** These p-values are driven by a real, branch-specific miscalibration of Ours, not just sample size. The MLP, on the same targets and sample size, passes every cell. For the learned models, the null sd is 0.0013–0.0022 per branch. A miscalibration of roughly 0.004–0.007 Brier per target, beyond essentially all 1000 null draws, would reach the floor. Ours' is about two to three times that.
- **Pooled, Ours: p 0.0400, z 2.13.** It would not survive a correction across the 12 cells (e.g. Bonferroni at 0.05/12 ≈ 0.0042). It is the cancelling of the two branch errors, not a separate finding.
- **The bootstrap CIs are unchanged** and keep their earlier reading. The Ours-vs-MLP per-target Brier gaps (≤ 0.0009) are far too small to matter, and the AUROC gaps (0.010 mutual, 0.015 pooled) favour the MLP.

## Change since last run

The previous run is `2026-12-19_210455_9ea1730-dirty`. This is not an exact rerun, because the settings gained the MC null.

- **Carried-over numbers:** all 216 numbers carried over (Brier, Murphy terms, AUROC, noise floors, BSS, with their CIs) are identical, change 0 in the brief's change table. The models, data, split and bootstrap seed are unchanged, so this shows the bootstrap is deterministic. The code change between the runs did not move any existing number.
- **The 48 null numbers are new** (null mean, excess, z, p for 12 cells), with nothing to compare against.

## Concerns and anomalies

- **The baseline matches or beats the model** on per-target Brier (mutual) and AUROC (mutual, pooled). Now it also beats the model on calibration: the MLP passes every null cell, and Ours fails three at the floor.
- **The pair model's joint is the worst-calibrated quantity in the table** (z +7.86). An independent product at the MLP's marginals is consistent with the data. This is a direct challenge to the case for the pair model, at least as currently fitted.
  - Caveat: the null assumes targets are independent given their probabilities. If drops carry correlation that the pair model does not capture, every null would be too narrow. But the MLP's joint null was not too narrow for the MLP itself.
- **Murphy decomposition:** the computed note now reports the reconstruction gap, at most 4.04e-03. That matches the gap I worked out by hand in the previous analysis, so the decomposition terms remain rough guides only.
- **This run came from a working tree with uncommitted changes.** `spec.json` lists the changed files and `changed_sha256`.

## Next steps

1. **Check whether the pair model is worth keeping.** Its joint is overconfident, while the independent MLP passes the joint null. Score one more candidate, the full classifier's own marginals combined as an independent product (no coupling), with this same test. If it matches or beats the pair model's joint Brier, the coupling isn't earning its place.
2. **Recalibrate each branch separately** (e.g. temperature or Platt scaling fit on the early-stopping split) and rerun this test. Success would be the non-mutual excess (−0.0113) and mutual excess (+0.0132) moving inside the null range, and the joint z falling from 7.86.
3. **Revisit the independent classifier's early stopping** (best_iteration 75 at learning rate 0.03, stopping on either of `auc` / `average_precision`). This is a likely cause of the non-mutual underconfidence. Retrain with a logloss stopping metric and check the non-mutual z.
4. **Add a paired Ours − MLP bootstrap CI** for the Brier difference (per branch and joint), from the resamples `score_models` already draws, to settle the 0.0092 joint gap and the AUROC gaps.
5. **Check whether the pair model's overconfidence comes from particular drops.** Look at the 4-class joint by class (neither / only a / only b / both), comparing predicted class frequencies with observed ones on the test pairs. That shows which outcomes the pair model is overconfident about.
