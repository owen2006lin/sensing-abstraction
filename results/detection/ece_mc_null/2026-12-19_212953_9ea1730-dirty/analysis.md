---
run_id: 2026-12-19_212953_9ea1730-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-19T21:33:13
reviewed: 2026-12-19T22:34:10
---

# Analysis

## Summary

The MLP is the best-calibrated model on every branch: ECE 0.0078 (non-mutual), 0.0119 (mutual) and 0.0055 (pooled), i.e. about 1 percentage point or less. Its p-values sit just under 0.05 on the two branches and are not small pooled (0.357). The full classifier's ECE is about 1.6 percentage points on both branches (0.0159 and 0.0156), with p at the floor of 0.0010. That is about twice the MLP's ECE on non-mutual and 1.3 times on mutual. The constant baseline's ECE (0.038–0.049) is rejected everywhere. On pooled, though, its ECE is driven by the order of the test rows, not by its predictions (see Concerns).

## Against expectation

From `tables/ece_null.csv`:

| model | branch | ECE | null 95th pct | p |
|---|---|---|---|---|
| constant | non-mutual | 0.03785 | 0.01947 | 0.0010 (floor) |
| constant | mutual | 0.04921 | 0.01650 | 0.0010 (floor) |
| constant | pooled | 0.03989 | 0.01220 | 0.0010 (floor) |
| mlp | non-mutual | 0.007823 | 0.007780 | 0.0450 |
| mlp | mutual | 0.01195 | 0.01166 | 0.0370 |
| mlp | pooled | 0.005471 | 0.007490 | 0.3566 |
| ours | non-mutual | 0.01585 | 0.01036 | 0.0010 (floor) |
| ours | mutual | 0.01558 | 0.009893 | 0.0010 (floor) |
| ours | pooled | 0.007512 | 0.007193 | 0.0310 |

**A good model has a small ECE on every branch and a p-value that is not small.**
- The MLP comes closest. Its branch ECEs are at the edge of the null's range: each is within about 0.0003 of the 95th percentile. Its p-values are 0.0450 and 0.0370, and its pooled ECE is well inside the null.
- The full classifier's ECEs on both branches lie well beyond the null's 95th percentile: 0.01585 against 0.01036, and 0.01558 against 0.009893.

**Mutual not much worse than non-mutual.**
- Ours: met (0.01558 vs 0.01585).
- MLP: mutual is higher (0.01195 vs 0.007823). The MLP's mutual ECE is still lower than Ours' mutual ECE.

The context's worry was that the pair model's marginals would be biased. They are, by about 1.6 percentage points on average across bins, which is more than the MLP's bias on the same targets.

**Constant (B1): ECE ≥ |B1's rate − branch rate|.** B1 predicts 0.9013. The test branch rates are 0.9313 (non-mutual), 0.8776 (mutual) and 0.9000 (pooled), from `spec.json` data.test.detection_rate.

| branch | bound | ECE | |
|---|---|---|---|
| non-mutual | 0.0300 | 0.03785 | holds |
| mutual | 0.0237 | 0.04921 | holds |
| pooled | 0.0013 | 0.03989 | 30 times the bound |

The context expected the pooled ECE "may be close to the null". It isn't. The pooled ECE is an artifact of how tied predictions are binned; see Concerns.

**Ours vs MLP: Ours' ECE no larger than the MLP's on each branch.** Not met on any branch:

| branch | Ours | MLP |
|---|---|---|
| non-mutual | 0.01585 | 0.007823 |
| mutual | 0.01558 | 0.01195 |
| pooled | 0.007512 | 0.005471 |

The context asked for most attention to the mutual branch. There the MLP's marginals are better calibrated than the pair model's, so the pair model's marginals are a weak point. The non-mutual gap is larger still, though: about double, from the independent classifier.

**Pooled can hide errors.** For Ours, the pooled ECE (0.007512) is less than half of either branch ECE. This is consistent with the opposite-direction errors found by the Brier MC null in `detection/brier` run `2026-12-19_212853_9ea1730-dirty` (non-mutual underconfident, mutual overconfident) partly cancelling within pooled bins. Part of the drop is also the smaller finite-sample noise on 9,914 targets vs 4,146 / 5,768 (context caveat). This test cannot separate the two causes.

**Relation to the Brier MC null.** Both runs use the same 1000 simulated label sets.
- **Ours:** rejected by both tests on both branches. Its probabilities are off in average bias within bins (ECE) and in sharpness (Brier null z −5.22 non-mutual, +7.01 mutual).
- **MLP:** the Brier null does not reject it anywhere (p ≥ 0.86 on the per-target branches), but ECE is borderline on the two branches (p 0.0450, 0.0370). The MLP's probabilities have the right overall sharpness, with a small bias in some bins of about 1 percentage point or less. That is the "rejects one and not the other" case the context describes: mild bin-level bias without a sharpness problem.

## Effect size vs significance

The effect size is the ECE in probability units, as the context specifies.

**Cells at the one-sided floor 1/1001 ≈ 0.0010:** all three Constant cells, and Ours non-mutual and mutual (computed notes). For these, the p-value only says "beyond every null draw". The ECE decides whether the miscalibration matters:
- **Ours, about 1.6 percentage points on each branch.** A simulator sampling from these probabilities would be off by that much in detection rate, on average over bins. That is twice the MLP's error on non-mutual and 1.3 times on mutual. For a quantity whose base rate is about 0.90, an error of about 1.6 points is a sizeable fraction of the 10% miss rate the simulator has to reproduce.
- **Constant, 3.8–4.9 points:** an order of magnitude above the learned models. Not informative about them.

**Cells not at the floor:**
- MLP non-mutual (0.0450), MLP mutual (0.0370), Ours pooled (0.0310).
- None of these survives a correction for the 9 cells tested (e.g. Bonferroni 0.05/9 ≈ 0.0056).
- The MLP's ECEs exceed the null's 95th percentile by only 0.00004 (non-mutual) and 0.00029 (mutual). Those excesses are far too small to matter for the simulator.

**Sample size alone does not explain the rejections.** The MLP, on the same targets, is not rejected after correction anywhere, while Ours is rejected at the floor on both branches. The rejections reflect Ours' larger ECE.

## Change since last run

None. This is the first run of this test.

## Concerns and anomalies

- **Constant's ECE comes from row order.**
  - `ece()` sorts with `np.argsort`, which leaves tied values in their original row order. The test rows are ordered by scenario.
  - So the constant baseline's 15 equal-mass bins are contiguous blocks of scenarios, and its ECE measures how much the scenarios' detection rates differ from one another. It is not a property of the constant's predictions.
  - I checked this outside the record (not part of this run's files): argsort returns the identity order for the constant's predictions, the test rows are sorted by `scenario_id`, and one scenario has a much lower detection rate than the other four.
  - That is why the pooled ECE is 30 times the bound.
  - The null draws labels independently of row order, so its p-value is valid for the question "are the outcomes consistent with B1?" (they aren't: detection rates differ by scenario). But the ECE number for Constant should not be quoted as a measure of its calibration.
  - The learned models have far fewer ties, so this does not affect them materially.
- **Scenario-level variation is large and unmodelled by Constant.** The same check shows a scenario with a clearly lower detection rate. Neither this test nor `detection/brier` breaks results down by scenario. With only 5 scenarios, a model could be well calibrated overall and miscalibrated within a scenario.
- **No CI on any ECE.** Differences between models (e.g. 0.01195 vs 0.01558 on mutual) have no uncertainty attached beyond the null for each model.
- **This run came from a working tree with uncommitted changes.** `spec.json` lists the changed files and `changed_sha256`.

## Next steps

1. **Fix the tie handling in `ece()` so the constant baseline's ECE means something.** Either merge tied predictions into one bin, as `murphy_decomp` already does, or break ties randomly with a fixed seed. Then Constant's ECE becomes |rate − branch rate| plus noise. This is a code change, followed by a new run.
2. **Add a per-scenario ECE breakdown** for the learned models, with one row per `scenario_id` and branch. The constant's artifact shows that detection rates differ strongly between scenarios. This checks whether Ours' 1.6-point ECE is spread evenly or concentrated in one scenario.
3. **Add reliability diagrams per branch** (mean p vs observed rate in each of the 15 bins) for Ours and the MLP as record figures. They show where Ours' bias sits: high-p bins on non-mutual (underconfidence would show as observed > predicted) or overconfident bins on mutual.
4. **Recalibrate Ours branch by branch** (temperature or Platt scaling on the early-stopping split) and rerun both this test and `detection/brier`. Success would be branch ECEs at or below the MLP's (0.0078 / 0.0119) and p-values off the floor.
5. **Bootstrap the ECE by drop** for each model to give model-vs-model ECE differences a CI. This would reuse the drop grouping from `detection/brier`.
