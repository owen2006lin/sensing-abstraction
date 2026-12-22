---
run_id: 2026-12-21_201347_42134dc-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-21T20:19:45
reviewed: 2026-12-21T22:40:04
---

# Analysis

## Summary

On the 2,884 mutual test pairs, Ours has a joint Brier of 0.2148 [0.1969, 0.2338]. Removing its pair coupling raises that to 0.2242 [0.2056, 0.2425]: a penalty of 0.0094 [0.0072, 0.0115], which is 0.279 of Ours' 0.0336 [0.0155, 0.0505] advantage over the MLP (0.2484 [0.2322, 0.2660]). All of the penalty sits in the closest quarter of pairs by `nn_norm_range_sep`. There, the penalty is 0.0391 [0.0311, 0.0467] and the real detection correlation is −0.2545 [−0.3026, −0.2055]. In the other three quartiles the penalty is within ±0.0015 and ρ is close to 0. Ours' simulated detections reproduce the real correlation in every slice. One thing the text doesn't mention: outside the closest quarter, the MLP's joint Brier is as good as Ours' or better, so Ours' whole advantage over the MLP on mutual pairs comes from the closest quarter.

After retraining every model with `scripts.train`, this run reproduces the previous run (`2026-12-20_000538_9ea1730-dirty`) exactly: every number below is unchanged.

## Against expectation

**Overall ordering.** As expected, Ours (0.2148) < independent pairs (0.2242) < MLP (0.2484) < constant (0.3930) (`joint_brier`). The independent variant sits between Ours and the MLP. Its marginals are Ours', so the 0.0242 between it and the MLP is the gain from better marginals, and the 0.0094 between it and Ours is the coupling.

**The paper's numbers.** Table IV's joint Brier column says Proposed 0.215 and Independent MNN 0.224; the record has 0.2148 and 0.2242, which round to those. The text's closest-quarter figures, ρ −0.22 for Ours against −0.25 real and a joint Brier of 0.357 for Ours against 0.531 for the MLP, match `rho_sim_full_classifier` −0.2227, `rho_real` −0.2545 and the q1 joint Briers 0.3570 and 0.5314 (`tables/pair_dependence.csv`). The text's "below 0.002 elsewhere" also holds: the q2–q4 penalties are −0.0004, 0.0002 and −0.0014. `penalty_share` is 0.279, with no CI in the record, and its denominator, the reference gap, has a wide CI [0.0155, 0.0505]. So the share should be quoted loosely if at all.

**Concentration by separation (`nn_norm_range_sep`, the headline split).** Confirmed.

| quartile | separation | penalty [95% CI] | rho_real [95% CI] |
|---|---|---|---|
| q1 | [0, 13.13] | 0.0391 [0.0311, 0.0467] | −0.2545 [−0.3026, −0.2055] |
| q2 | [13.13, 42.31] | −0.0004 [−0.0020, 0.0011] | −0.0124 [−0.0715, 0.0639] |
| q3 | [42.31, 81.76] | 0.0002 [−0.0021, 0.0026] | −0.0141 [−0.0749, 0.0616] |
| q4 | [81.76, 517.6] | −0.0014 [−0.0029, −0.0000] | −0.0439 [−0.0765, 0.0100] |

The quartiles have equal size, so the overall penalty is their mean. q1 contributes 0.0391 / 4 ≈ 0.0098, more than the overall 0.0094, because q2–q4 net out slightly negative. ρ ≈ −0.25 in q1, and every other quartile's ρ CI includes 0. Both match the text.

**With `nn_norm_ang_sep` instead.** Same picture, slightly less sharp:
- q1: penalty 0.0348 [0.0268, 0.0424], ρ −0.2218 [−0.2729, −0.1683]
- q2: a small but non-zero penalty, 0.0024 [0.0003, 0.0046], with ρ −0.0690 [−0.0985, −0.0247]
- q3, q4: penalty CIs include 0

So the claim doesn't depend on which separation is used. With angular separation, a little coupling reaches into the second quartile.

**Does Ours capture the coupling?** Yes, in every slice. `rho_sim_full_classifier` falls inside `rho_real`'s CI in all 9 slices: −0.2227 against −0.2545 in range q1, −0.2128 against −0.2218 in angle q1, and −0.0735 against −0.0709 overall. The independent variant simulates a *positive* pooled correlation: +0.1014 in range q1 and +0.0826 overall. So the heterogeneity between pairs alone pushes pooled ρ up, and the real within-pair coupling is stronger than the pooled −0.25 suggests. The mean per-pair implied correlation in range q1 is −0.3083.

**Reference gap per quartile.** The context said it need not be positive everywhere. In fact it is clearly positive only in q1.
- Range sep:
  - q1: 0.1744 [0.1409, 0.2103]
  - q2: −0.0305 [−0.0663, 0.0004]
  - q3: −0.0072 [−0.0409, 0.0218]
  - q4: −0.0022 [−0.0271, 0.0219]
- Angle sep: q4 is −0.0394 [−0.0697, −0.0116], a CI that excludes 0 in the MLP's favour.

The penalty is about 0 in those quartiles, so the coupling doesn't explain this. It comes from the marginals: for pairs that aren't close, the pair model's per-target probabilities score worse than the MLP's.

## Effect size vs significance

The test has no p-values. Everything below is an effect size with a scene-bootstrap CI, with resamples paired across models.

- **Overall penalty:** 0.0094 is 4.4% of Ours' joint Brier, and its CI [0.0072, 0.0115] is well clear of 0. It is real but small next to the marginal gain over the MLP (0.0242). Modelling the coupling matters less overall than getting the marginals right.
- **In q1:** the penalty of 0.0391 is 11% of Ours' q1 joint Brier (0.3570). The ρ difference from 0, about −0.25 with a CI half-width of about 0.05, is large. For close pairs, the coupling is a material part of the model.
- **q4 (range sep):** the penalty CI [−0.0029, −0.0000] just excludes 0 on the negative side, so Ours' coupling slightly *hurts* in the farthest quartile. At 0.0014, about 1% of q4's joint Brier, it wouldn't change a decision, but it suggests the pair model invents a little coupling where there is none.
- **Reference gaps per quartile:** wide CIs (±0.03), because 721 pairs and their scenes are a small sample for a 4-class Brier. Only q1, and the negative angle-sep q4, clearly exclude 0.

## Change since last run

This is a rerun after retraining every model with `scripts.train`, against the previous run `2026-12-20_000538_9ea1730-dirty`. The context expected every number to match, exactly or to within about 1e-4 of fit noise.

- **Every headline number is unchanged** (change 0 on all 130 rows of the brief's change table), and `results.json` is identical to the previous run's at full precision (compared outside this record).
- **Why the hashes changed but the numbers didn't.** The MLP and constant files are byte-identical to the previous ones. The full classifier's file has a new sha256 (`3f6b34ab…` against `42dae818…`), but both of its boosters are identical tree for tree; the new pickle only adds a `drop_features` attribute (see `data.md`).
- **So this run measures no nondeterminism** in the retrain or the test: the same code, data and seeds gave the same models and the same scores. The fit noise the context allowed for (column order from a `set` in `load_class`) did not show up this time.

The text of Against expectation and Effect size vs significance above is carried over from the previous run's signed-off analysis, with record references updated. Because this run's `results.json` and tables are identical to that run's, every number quoted there is also this run's number.

## Concerns and anomalies

- **The MLP beats Ours on mutual pairs outside the closest quarter.** This is the main thing to resolve before the paper claims the pair model as an improvement in general: the range-sep q2 gap of −0.0305 has a CI just touching 0, and the angle-sep q4 gap of −0.0394 has a CI that excludes 0. One hypothesis: the pair model is trained only on mutual pairs, about a quarter of the training targets, while the MLP learns from all targets. So for far pairs, where the partner barely matters, the pair model's marginals rest on less data. This hasn't been tested.
- **No CI on `penalty_share`.** It is a ratio, computed only from the point estimates, so a share of Ours' advantage can't be given an interval from this record.
- **What ρ means in the paper.** `rho_real` here is the pooled phi over pairs, and it reproduces the text's −0.25. The within-pair coupling is stronger: the implied mean is −0.31, and the independent baseline's pooled ρ is +0.10. The text should say which quantity it reports.
- **Pairs at zero separation.** Both quartile tables start at exactly 0. In a check outside this record, on the same test pairs, 36 pairs have `nn_norm_range_sep` = 0 and 31 have `nn_norm_ang_sep` = 0. They fall in q1 and may be co-located targets. This is worth checking in the feature building, but it is too few to drive the q1 result alone (36 of 721).
- No warnings in the computed notes other than the uncommitted-changes note.
- **Run from a working tree with uncommitted changes,** but only retrained model files, manifests and record pointers (`spec.json` environment.git). The code is commit `42134dc`.
- **The manifests don't record model-file hashes**, so the context's check of spec hashes against the manifests couldn't be done as written. `data.md` checks them against the files on disk instead; all match.

## Next steps

1. **Explain the q2–q4 reference gap.** Score the per-target Brier of mutual targets per range-sep quartile for three models: the pair model's marginals, the MLP, and Ours' *independent* classifier applied to mutual targets. If the independent classifier matches the MLP there, the pair model's marginals for far pairs are the problem.
2. **If step 1 confirms it, test routing by separation.** Pairs above the q1 edge (`nn_norm_range_sep` > 13.13, from this run) would go through the independent classifier as a product of marginals, and only close pairs through the pair model. This test harness can score that as another model in `pair_dependence` without retraining.
3. **Add a bootstrap CI for `penalty_share`** by computing the ratio inside each resample in `pair_dependence`, so the share can be quoted with an interval.
4. **For the paper:** state that ρ is the pooled correlation over pairs, and report `rho_sim` alongside, so readers can see that Ours reproduces it.

## Review notes

_Reviewer notes go here._
