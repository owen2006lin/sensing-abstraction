---
run_id: 2026-12-21_192859_42134dc-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-21T20:19:45
reviewed: 2026-12-21T22:40:03
---

# Analysis

## Summary

On the agreed nearest-neighbour encoding, the MLP has the lowest ECE on non-mutual (0.004983, p 0.63) and mutual (0.01258, p 0.021). Ours and the MLP are level on pooled (0.007083 vs 0.007052). The full classifier's non-mutual ECE (0.008651) is now inside its null range (p 0.080). Its mutual ECE (0.01558) is unchanged and is the only learned-model cell at the floor (0.0010): the pair model's marginals are about 1.6 percentage points off on average across bins. The constant is rejected on every branch, but its ECE mostly reflects how its tied predictions are chunked, not its rates. After retraining every model with `scripts.train`, this run reproduces the previous run (`2026-12-19_232758_9ea1730-dirty`) exactly.

## Against expectation

From `tables/ece_null.csv`:

| model | branch | ECE | null mean | null 95th pct | p |
|---|---|---|---|---|---|
| constant | non-mutual | 0.02690 | 0.01271 | 0.01721 | 0.0010 (floor) |
| constant | mutual | 0.05414 | 0.01252 | 0.01682 | 0.0010 (floor) |
| constant | pooled | 0.03495 | 0.008928 | 0.01197 | 0.0010 (floor) |
| mlp | non-mutual | 0.004983 | 0.005605 | 0.008383 | 0.6304 |
| mlp | mutual | 0.01258 | 0.008186 | 0.01152 | 0.0210 |
| mlp | pooled | 0.007052 | 0.005165 | 0.007532 | 0.0809 |
| ours | non-mutual | 0.008651 | 0.006411 | 0.009073 | 0.0799 |
| ours | mutual | 0.01558 | 0.006858 | 0.009893 | 0.0010 (floor) |
| ours | pooled | 0.007083 | 0.004821 | 0.006909 | 0.0380 |

**A good model has a small ECE on every branch and a p that is not small.**
- **MLP:** non-mutual meets it (ECE below its null mean). Mutual is just above its null's 95th percentile (0.01258 vs 0.01152, p 0.021). Pooled is inside (p 0.081).
- **Ours:** non-mutual meets it, just inside the 95th percentile (0.008651 vs 0.009073). Mutual does not: 0.01558 against a 95th percentile of 0.009893, beyond all 1000 draws. Pooled is just above (0.007083 vs 0.006909, p 0.038).

**Mutual not much worse than non-mutual.** Not met for either learned model. Ours' mutual ECE is 1.8 times its non-mutual ECE, and the MLP's is 2.5 times. The context warns that branch sizes differ (non-mutual 4,146, mutual 5,768), but the larger mutual branch should have the smaller noise term, so this is a real difference. The context's worry, that the pair model's marginals are biased, holds: by about 1.6 percentage points on average, against the MLP's 1.3.

**Ours vs MLP: Ours no larger than the MLP on each branch.** Not met on non-mutual (0.008651 vs 0.004983) or mutual (0.01558 vs 0.01258). Level on pooled. The context says to pay most attention to mutual, and there the MLP is better calibrated by 0.0030, so the pair model's marginals are the weak point.

**Pooled can hide errors.** Both learned models have pooled ECEs (about 0.0071) below either of their branch ECEs. As the context warns, that is not a sign of a good model: the two branches' errors partly cancel inside pooled bins.

**Constant.** Its rate gaps are small: |0.9245 − 0.9313| = 0.0068 on non-mutual and |0.8833 − 0.8776| = 0.0057 on mutual (computed notes and `spec.json` data.test). The triangle-inequality bound is therefore met with plenty of room (0.02690 and 0.05414). Most of its ECE comes from the tie problem the context describes. Its 15 bins are fixed chunks of identical predictions in argsort order, and the real labels' detection rate varies between those chunks far more than labels simulated at one rate do. The rejection says the real outcomes vary systematically with row order, i.e. with the features, which a constant can't follow. It says little about whether its rates are right; the Brier null in `detection/brier` 2026-12-21_192803 does not reject it on any branch.

**Relation to the Brier MC null.** The two nulls use the same simulated label sets (`detection/brier` 2026-12-21_192803):
- **Ours, non-mutual:** ECE inside its null (p 0.080), Brier null rejected, underconfident (z −3.21). So the error is in sharpness, which cancels inside bins, not in bin-average bias.
- **Ours, mutual:** both reject (ECE at the floor, Brier z +7.01). The pair model's marginals are biased within bins and overconfident.
- **MLP, mutual:** both reject (ECE p 0.021, Brier z +4.05), the Brier null much more strongly. So the MLP's mutual error is mostly overconfidence, with a smaller bin-average bias.
- **MLP, non-mutual:** neither rejects (ECE p 0.63, Brier p 0.21).

## Effect size vs significance

Four cells are at the floor 1/1001 ≈ 0.0010 (computed notes): the constant on every branch, and Ours on mutual.

- **Ours, mutual.** 0.01558 is 1.6 percentage points of average binned bias, and 0.0057 above the null's 95th percentile. Read against what matters for the simulator, a 1–2 point bias on every mutual pair it samples is modest but systematic. It is 0.0030 larger than the MLP's on the same targets.
- **Ours, non-mutual.** 0.008651, under 1 percentage point and inside the null range. The 0.0037 gap to the MLP is about the size of the null's spread (null mean 0.0064 to 95th percentile 0.0091), so it is a small difference.
- **MLP, mutual: p 0.021.** It would not survive a Bonferroni correction over the 9 cells (0.05 / 9 ≈ 0.0056). Its ECE is 0.0011 above its 95th percentile, so the miscalibration it flags is small, about 1.3 percentage points in total of which most is noise (null mean 0.0082).
- **Ours, pooled: p 0.038.** Also would not survive the correction, and 0.0002 above its 95th percentile. It follows from the mutual cell.
- **Constant.** All three at the floor with ECEs 1.6–3.2 times their 95th percentiles, but mostly from the tie chunking (see above), so the size is not a measure of its rate error.

## Change since last run

This is a rerun after retraining every model with `scripts.train`, against the previous run `2026-12-19_232758_9ea1730-dirty`. The context expected every number to match, exactly or to within about 1e-4 of fit noise.

- **Every headline number is unchanged** (change 0 on all 27 rows of the brief's change table), and `results.json` is identical to the previous run's at full precision (compared outside this record).
- **Why the hashes changed but the numbers didn't.** The MLP and constant files are byte-identical to the previous ones. The full classifier's file has a new sha256 (`3f6b34ab…` against `42dae818…`), but both of its boosters are identical tree for tree; the new pickle only adds a `drop_features` attribute (see `data.md`).
- **So this run measures no nondeterminism** in the retrain or the test: the same code, data and seeds gave the same models and the same scores. The fit noise the context allowed for (column order from a `set` in `load_class`) did not show up this time.

The text of Against expectation and Effect size vs significance above is carried over from the previous run's signed-off analysis, with record references updated. Because this run's `results.json` and tables are identical to that run's, every number quoted there is also this run's number.

## Concerns and anomalies

- **Nearest-neighbour encoding (for the run details and appendix only, not the current write-up).**
  - **The agreed design** fills a missing nearest neighbour with extreme values, so isolated targets (single-target drops) are treated as the most separated.
  - **The original tests used mean values, which was incorrect.** `load_raw()` turned NaN into null before that fill ran, so the old cache stored nulls. The MLP filled them with the training mean plus a missing-value flag; the full classifier learned its own handling of missing values.
  - **The MLP performed better with the mean and flags** on other metrics (`detection/brier`: mutual Brier 0.06246 vs 0.06791 here; joint 0.2240 vs 0.2484). On ECE the picture is mixed: the previous run's MLP had lower mutual (0.01195) and pooled (0.005471) ECE, and higher non-mutual (0.007823). But mean imputation with a flag is not the agreed design and isn't physically consistent.
  - **The agreed encoding settles it.** These are the numbers to report. Exploring the other direction is future work, not now.
- **The constant's ECE is not a clean baseline.** Ties are not merged, so its ECE measures between-chunk label variation in row order rather than its rate error. It should not be quoted as "the constant is miscalibrated by 3–5 points".
- **The pair model's marginal bias** is the only learned-model ECE at the floor, and it agrees with the Brier null's overconfidence on mutual. Calibrating the pair model is the next step for both tests.
- **Run from a working tree with uncommitted changes,** but only retrained model files, manifests and record pointers (`spec.json` environment.git). The code is commit `42134dc`.
- **The manifests don't record model-file hashes**, so the context's check of spec hashes against the manifests couldn't be done as written. `data.md` checks them against the files on disk instead; all match.

## Next steps

1. **Calibrate the pair model** (e.g. a temperature fit on the full classifier's early-stopping pairs) and rerun this test with `detection/brier`. Success would be the mutual ECE inside its null range (below about 0.0099) without losing the joint Brier lead.
2. **Merge ties in `ece`** (bin by value for tied predictions), or report the constant's ECE as its rate gap, so the constant's row reads as a baseline. This needs a context change and your sign-off.
3. **Future work, not now:** MLP encodings or input transforms, and several MLP seeds.

## Review notes

_Reviewer notes go here._
