---
suite: position_error
test: cdf
script: scripts/cdf.py
status: verified
author: claude-opus-5-5
written: 2026-12-21T23:08:52
reviewed: 2026-12-21T23:09:05
source: src/evaluation/contexts/position_error/cdf.md
source_sha256: b8b0f9669cfe9ff059f32a0814261c364dd6b86c7d7ef382b746c0ae2403abf6
---

# position_error / cdf

## What

This test draws one figure, the paper's Fig. 3: the empirical CDF of ISAC's 3D position error on the held-out targets, with the pooled CDFs of the position model (Ours), climatology and the quantile regressor (B2) overlaid on it. It is the paper's visual summary of how well each model reproduces the distribution of position error.

It also stores the numbers behind the figure: each curve's ECDF on a fixed 0.05 m grid, and a percentile table. These let a reader quote the curves without measuring the plot. The test computes no distances, test statistics, intervals or p-values.

The figure and tables compare only the pooled error distribution. They cannot tell a model that gets each target right from one that only gets the overall mix right. That is the job of `position_error/w1_crps` (CRPS) and `position_error/c2st`.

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

   The x axis is linear, from 0 m to the largest 99.9th percentile across the four curves (`x_axis_max`), so the far tail is off the plot. The subtitle gives the number of test targets, drops and scenarios, and the draw count.
4. **Tables.** Both are built from the same pooled values the figure plots.
   - **`ecdf_grid`** (`ecdf_grid_table`): one row per x = 0, 0.05, 0.10, … m, up to the figure's clip rounded up to the next 0.05 m (about 380 rows). Column `error_m` is x. Each curve's column is the share of its values that are ≤ x.
   - **`percentiles`** (`percentile_table`): one row per curve and level, at the 50th, 67th, 90th, 95th, 99th and 99.9th percentiles (`numpy.percentile`, linear interpolation). Columns: `curve`, `n_values` (9,011 for ISAC, 450,550 per model), `percentile`, `error_m`, and `minus_isac_m`, the curve's value minus ISAC's at the same level (0 for ISAC).
5. **What is stored.**
   - in the record: the figure as PNG, the two tables, and the data, split and model facts (feature-file hash, split settings, per-split counts, model files and hashes)
   - headline numbers: `error_m` and `minus_isac_m` from the percentile table, keyed by curve and percentile, so `history` can compare runs from this version on
   - as a loose file: the paper's PDF copy, `results/position_error/cdf_3d_error.pdf`

## Expectation

The figure is read by eye, and the tables give the same reading in numbers. The thing to look at is the horizontal gap between a model's curve and ISAC's at a given CDF level (`minus_isac_m`), in metres, set against ISAC's own scale (a median of about 3 m).

**Climatology** resamples the training-side errors, so its curve lies on ISAC's up to the shift between training and test, by construction. That is expected, and it is not evidence that climatology is a good model. It shows how close "matching the marginal" can get.

**Ours** should lie on or very close to ISAC's curve through the bulk and up to the 95th percentile: `minus_isac_m` within a few centimetres there. Above that, the range model's far regimes and the angle slips set the tail. A gap there that is larger than climatology's points to the tail regimes, such as far+ or far−, or to slip sizes. A gap about the same as climatology's points to the difference between the training and test tails instead.

**B2** should be close in the middle. Its quantiles are clamped at 0.5% and 99.5% for each target, which can pull in the pooled upper tail. Its curve is the most likely to reach 1 before ISAC's does, with the most negative `minus_isac_m` at the 99th and 99.9th percentiles.

**A bad model** has a curve visibly off ISAC's in the bulk, between roughly the 50th and 90th percentiles (`minus_isac_m` of a tenth of a metre or more there), or a tail that separates by a metre or more.

**Against the previous run.** The previous run (`2026-12-21_211156_42134dc-dirty`) used the same model files (position model sha256 `9ab734ef…`, B2 `ecf8e8ac…`), data, split, seed, draw count and draw order, and the code that makes the draws is unchanged. So the figure should be identical to that run's, and the percentiles should match the ones its analysis quoted from a recomputation outside the record:

| percentile | ISAC (m) | climatology − ISAC | B2 − ISAC | Ours − ISAC |
|---|---|---|---|---|
| 50th | 2.964 | −0.0075 | +0.0103 | +0.0017 |
| 67th | 3.693 | +0.0316 | +0.0002 | +0.0030 |
| 90th | 5.279 | −0.0048 | −0.0968 | +0.0034 |
| 95th | 6.159 | −0.0450 | −0.2457 | +0.0117 |
| 99th | 10.597 | −0.6472 | −2.367 | −0.7021 |

The 99.9th percentile was not computed before, so it has no previous value. Any difference from this table beyond rounding means the draws changed, and that has to be explained before the run is used.

## Caveats

- **No CI, no test.** The tables are descriptive. Gaps have to be judged against ISAC's own noise:
  - ISAC's curve comes from 9,011 targets that are correlated within scenes. Its 99th percentile rests on about 90 targets above it, and its 99.9th on about 9, so both are noisy.
  - The model curves rest on 450,550 draws each and are much smoother. But the 50 draws for one target are not independent of each other, so the effective sample size is closer to the number of targets than to the number of draws.
  - A difference between two curves above the 99th percentile is not evidence of a mismatch by itself.
- **Marginal only.** A model can match the curve while putting large errors on the wrong targets. Climatology does this by construction. Read this test alongside `w1_crps` (CRPS) and `c2st`.
- **The draws differ from the other position tests.** This test uses 50 draws, while `w1_crps`, `slices` and `c2st` use 199 (at `--n-null 99`), so the model curves are not built from the same samples as those tests.
- **The x axis is clipped** at the largest 99.9th percentile, so the most extreme errors are not shown, and the ECDF grid stops at the same point. Everything above the 95% level is squeezed into the top of a linear y axis, so the percentile table is the place to read the tail.
- **Grid resolution.** The ECDF grid steps 0.05 m. A gap between curves that is smaller than one step does not show up as a horizontal offset in that table; use the percentile table for it.
- **Shared model caveats.** These are as in `position_error/w1_crps` and `c2st`:
  - B2's tails are clamped, and it is probably capped rather than converged.
  - Climatology resamples all training-side rows.
- **Model provenance.** `models/position_model.joblib` and B2 (`src/evaluation/baselines/models/quantile.joblib`) were retrained by `uv run python -m scripts.train` (commit `42134dc`, merged to main as `7495044`) from `data/feature_cache_extreme/pos_features.csv`. `models/train_manifest.json` and `src/evaluation/baselines/models/train_manifest.json` record the commit, environment, split and feature-file sha256. Check both files' sha256 in `spec.json` against the hashes above.
- **This split is not the detection split.** The test set here is a separate group split of the detected targets (4,478 drops). It is not the detected subset of the detection test set (4,567 drops): only 914 drops are in both.
- **Change from the previous version of this test.** The previous version stored only the figure, with no tables or headline numbers. This version adds the `ecdf_grid` and `percentiles` tables and makes the percentiles the headline numbers. The figure and the draws are unchanged. An earlier version still (run `2026-12-20_192812`) stored a percentile table too, at the same levels apart from the 99.9th and with relative differences as well. It used the pre-retrain models, so it is not compared here.

## Review notes

_Reviewer notes go here._
