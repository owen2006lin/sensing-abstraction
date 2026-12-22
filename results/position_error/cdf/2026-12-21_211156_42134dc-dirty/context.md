---
suite: position_error
test: cdf
script: scripts/cdf.py
status: verified
author: claude-opus-5-5
written: 2026-12-21T19:23:15
reviewed: 2026-12-21T19:24:14
source: src/evaluation/contexts/position_error/cdf.md
source_sha256: a0ad69e5735391b4ff213729cb43f0c6c6edf59c3b9b1ec701b6412d243f32ac
---

# position_error / cdf

## What

This test draws one figure: the empirical CDF of ISAC's 3D position error on the held-out targets, with the pooled CDFs of the position model (Ours), climatology and the quantile regressor (B2) overlaid on it. The figure is the paper's visual summary of how well each model reproduces the distribution of position error. It is purely visual. The test computes no percentiles, distances, test statistics or p-values.

The figure compares only the pooled error distribution. It cannot tell a model that gets each target right from one that only gets the overall mix right. That is the job of `position_error/w1_crps` (CRPS) and `position_error/c2st`.

## How

`scripts/cdf.py` runs on its own, with its own draws.

1. **Data and split.**
   - `load_pos()` reads `data/feature_cache_extreme/pos_features.csv` (`CACHE_PATH`). One row is one detected target. Isolated targets' neighbour separations are 1000 there, not null.
   - `group_split(..., test_size = 0.2, random_state = 42)` is grouped by scene (`scenario_id`, `drop_id`). It is the split the position model and B2 were trained with.
   - The ISAC curve is `position_error_3d_m` on the held-out targets (9,011 in the current cache).
2. **Model draws** (`build_curves` → `cached_models`).
   - **N_DRAWS = 50** 3D errors per test target, from one `default_rng(42)` shared by the three models in the order climatology, direct (B2), position model.
   - These are the same three models as in `position_error/w1_crps`. `cached_models` labels B2 "direct (B2)", and the script relabels it "quantile regressor".
   - Each model's curve pools all its draws: 50 per target, 450,550 for 9,011 targets.
3. **Figure** (`plot_cdf`). One matplotlib figure, `cdf_3d_error`, with four ECDF lines:
   - ISAC (truth): black, solid
   - position model: blue, solid
   - quantile regressor: orange, dashed
   - climatology: green, dotted

   The x axis is linear, from 0 m to the largest 99.9th percentile across the four curves, so the far tail is off the plot. The subtitle gives the number of test targets, drops and scenarios, and the draw count.
4. **What is stored.**
   - in the record: the figure as PNG, plus the data, split and model facts (feature-file hash, split settings, per-split counts, model files and hashes)
   - as a loose file: the paper's PDF copy, `results/position_error/cdf_3d_error.pdf`

   The record has no tables and no headline numbers.

## Expectation

The figure is read by eye. The thing to look at is the horizontal gap between a model's curve and ISAC's at a given CDF level, in metres, set against ISAC's own scale (a median of about 3 m).

**Climatology** resamples the training-side errors, so its curve lies on ISAC's up to the shift between training and test, by construction. That is expected, and it is not evidence that climatology is a good model. It shows how close "matching the marginal" can get.

**Ours** should lie on or very close to ISAC's curve through the bulk and up to about the 95% level. Above that, the range model's far regimes and the angle slips set the tail. A visible gap there points to the tail regimes, such as far+ or far−, or to slip sizes.

**B2** should be close in the middle. Its quantiles are clamped at 0.5% and 99.5% for each target, which can pull in the pooled upper tail. Its curve is the most likely to reach 1 before ISAC's does.

**A bad model** has a curve visibly off ISAC's in the bulk, between roughly the 50% and 90% levels, or a tail that separates by a metre or more.

**Against the previous run.** The previous run (`2026-12-20_233651_9ea1730-dirty`) is the paper's Fig. 3. It used the earlier models and sampled far+ with the pre-fix rule. With the same draw count and rng order, the ISAC and climatology curves should be identical, and the Ours and B2 curves should be indistinguishable by eye from the previous figure: per-target changes from the retrain are small next to the 3–6 m scale of the plot. A visible shift in Ours' or B2's curve would point at the retrain and should show up in `w1_crps` as well.

## Caveats

- **No numbers, no CI, no test.** Any gap has to be judged by eye. ISAC's curve comes from about 9,000 targets that are correlated within scenes, so its upper tail (above about 99%) rests on fewer than 100 targets and is noisy. The model curves rest on about 450,000 draws and are much smoother. A small wiggle between them in the far tail is not evidence of a mismatch.
- **Marginal only.** A model can match the curve while putting large errors on the wrong targets. Climatology does this by construction. Read this figure alongside `w1_crps` (CRPS) and `c2st`.
- **The draws differ from the other position tests.** This test uses 50 draws, while `w1_crps`, `slices` and `c2st` use 199 (at `--n-null 99`), so the model curves are not built from the same samples as those tests.
- **The x axis is clipped** at the largest 99.9th percentile, so the most extreme errors are not shown.
- **Shared model caveats.** These are as in `position_error/w1_crps` and `c2st`:
  - B2's tails are clamped, and it is probably capped rather than converged.
  - Climatology resamples all training-side rows.
- **Model provenance (retrained).** `models/position_model.joblib` and B2 (`src/evaluation/baselines/models/quantile.joblib`) are retrained by `uv run python -m scripts.train` (its `position` and `baselines` groups, on the `retrain-extreme` branch) from `data/feature_cache_extreme/pos_features.csv`. Both use the same two drop-grouped splits as before: train / test, then fit / early stopping, `test_size = 0.2`, seed 42, giving 28,866 fit rows and 7,176 early-stopping rows. `models/train_manifest.json` and `src/evaluation/baselines/models/train_manifest.json` record the commit, environment, split and feature-file sha256. Check both files' sha256 in `spec.json` against them. Fitted values quoted here come from a check fit with the same code and recipe on 2026-12-21 (the fits are seeded and run on CPU); `spec.json` must confirm them.
- **What the retrain changes.** Two things change at once, so this run alone can't pin a difference on one of them:
  - **Encoding.** Isolated targets (no neighbour in the drop; 1,927 of the 9,011 test rows) now carry `nn_norm_range_sep` = `nn_norm_ang_sep` = 1000 instead of null. The range regime classifier and B2 see a large separation instead of a missing value. The slip model's closeness feature, exp(−separation / 5), is about 0 either way.
  - **The far+ fix.** The retrained range model stores its far+ quintile breaks at fit time (`far_plus_breaks`), and isolated targets fall in the most-separated quintile. The previous model sampled with the pre-fix rule (`legacy_far_plus_quintile` in `src/components/range/distributions.py`), which put isolated targets in quintile 1, the closest-neighbour pool. Isolated targets are rarely sampled into far+ (about 0.8 per pass over the test rows with the previous model), so this part should barely move pooled scores.
  - The test rows, the split and ISAC's errors are unchanged, and climatology resamples the same training errors.
- **This split is not the detection split.** The test set here is a separate group split of the detected targets. It is not the detected subset of the detection test set.
- **Change from the earlier version of this test.** Earlier runs (latest `2026-12-20_192812`) also stored a percentile table, a figure with only ISAC and Ours, computed notes, and loose CSVs of the ECDF points. None of these is produced now, so runs from this version have no headline numbers to compare with those runs.

## Review notes

_Reviewer notes go here._
