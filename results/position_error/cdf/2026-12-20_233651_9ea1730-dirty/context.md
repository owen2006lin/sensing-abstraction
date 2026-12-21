---
suite: position_error
test: cdf
script: scripts/cdf.py
status: verified
author: claude-opus-5-5
written: 2026-12-20T23:29:32
reviewed: 2026-12-20T23:35:05
source: src/evaluation/contexts/position_error/cdf.md
source_sha256: 5ca96601333a5678dd6250c4c9a1ffca817cb2fc3d4186e7c553db4b20f0a556
---

# position_error / cdf

## What

This test draws one figure: the empirical CDF of ISAC's 3D position error on the held-out targets, with the pooled CDFs of the position model (Ours), climatology and the quantile regressor (B2) overlaid on it. The figure is the paper's visual summary of how well each model reproduces the distribution of position error. It is purely visual. The test computes no percentiles, distances, test statistics or p-values.

The figure compares only the pooled error distribution. It cannot tell a model that gets each target right from one that only gets the overall mix right. That is the job of `position_error/w1_crps` (CRPS) and `position_error/c2st`.

## How

`scripts/cdf.py` runs on its own, with its own draws.

1. **Data and split.**
   - `load_pos()` reads `data/feature_cache/pos_features.csv`. One row is one detected target.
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

## Caveats

- **No numbers, no CI, no test.** Any gap has to be judged by eye. ISAC's curve comes from about 9,000 targets that are correlated within scenes, so its upper tail (above about 99%) rests on fewer than 100 targets and is noisy. The model curves rest on about 450,000 draws and are much smoother. A small wiggle between them in the far tail is not evidence of a mismatch.
- **Marginal only.** A model can match the curve while putting large errors on the wrong targets. Climatology does this by construction. Read this figure alongside `w1_crps` (CRPS) and `c2st`.
- **The draws differ from the other position tests.** This test uses 50 draws, while `w1_crps`, `slices` and `c2st` use 41, so the model curves are not built from the same samples as those tests.
- **The x axis is clipped** at the largest 99.9th percentile, so the most extreme errors are not shown.
- **Shared model caveats.** These are as in `position_error/w1_crps` and `c2st`:
  - B2's tails are clamped, and it is probably capped rather than converged.
  - Ours' isolated far+ targets draw from the closest-neighbour pool.
  - Climatology resamples all training-side rows.
- **This split is not the detection split.** The test set here is a separate group split of the detected targets. It is not the detected subset of the detection test set.
- **Change from the earlier version of this test.** Earlier runs (latest `2026-12-20_192812`) also stored a percentile table, a figure with only ISAC and Ours, computed notes, and loose CSVs of the ECDF points. None of these is produced now, so runs from this version have no headline numbers to compare with those runs.

## Review notes

_Reviewer notes go here._
