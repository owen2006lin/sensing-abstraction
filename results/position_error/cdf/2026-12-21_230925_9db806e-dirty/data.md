---
run_id: 2026-12-21_230925_9db806e-dirty
status: draft
author: claude-opus-5-5
written: 2026-12-21T23:10:19
reviewed: 
---

# Data and split

## Dataset

- **Loader:** `load_pos()` from `src/data/load.py`, reading `CACHE_PATH` = `data/feature_cache_extreme/`.
- **File:** `data/feature_cache_extreme/pos_features.csv`, sha256 `875c159485473d1680eacd20e956a44be1d2f3bc409fd5e05e1c8df126c24176` (`spec.json` extra.feature_file). This is the extreme-fill cache, in which isolated targets have `nn_norm_range_sep` = 1000. The sha256 is the same as the previous run's and matches the data sha256 in both training manifests.
- **One row is one detected target.** The ISAC curve is its `position_error_3d_m`.
- **Model inputs:** the models draw for each test row from its 24 `PosFeature` columns (`spec.json` models.quantile regressor.settings.features).

## Split

- **Method:** `group_split(..., return_tags = True)`, a single `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42` (`spec.json` extra.split). It is the split the position model and B2 were trained with.
- **Training side (36,042 rows):** used in this run only by climatology, which resamples its `position_error_3d_m` values. B2 and the position model were fit on this side by `scripts.train` on 2026-12-21 (28,866 fit rows, 7,176 early-stopping rows) and are loaded from file.
- **Test side (9,011 rows):** gives the ISAC curve, and every model draws for these rows.
- **Inside the test side:** no folds and no resampling. Each model draws 50 times per test row, and its curve pools all 450,550 draws. Both tables are computed from these same pooled values.

## Groups and seeds

- **Split groups:** a polars hash of (`scenario_id`, `drop_id`). This run used polars 1.44.1 (`spec.json` environment.packages), the same as the previous run.
- **Split seed:** `random_state = 42`.
- **Draw seed:** one `default_rng(42)`, shared by the three models in the order climatology, direct (B2), position model (`spec.json` settings.draw_order). Each model draws 50 times per row (`settings.n_draws`).
- There are no other seeds: the figure and tables involve no bootstrap, null or discriminator.

## Scenario breakdown

From `spec.json` data:

| split | rows | scenarios | drops | drops with 1 / 2 / 3 / 4 / 5 targets |
|---|---|---|---|---|
| train | 36,042 | 5 | 17,910 | 9,248 / 3,076 / 2,683 / 1,922 / 981 |
| test | 9,011 | 5 | 4,478 | 2,295 / 792 / 679 / 465 / 247 |

All 5 scenarios appear on both sides, so the split holds out drops, not scenarios. This is a separate split of the detected targets, not the detected subset of the detection tests' 9,914-target test set (4,567 drops).

## Models

I checked each sha256 below against the file on disk after the run (all match), and against the previous run's `spec.json` (both identical).

- **climatology:** no file. Each draw resamples, with replacement, one of the 36,042 training-side `position_error_3d_m` values, ignoring the features.
- **quantile regressor (B2):** `QuantileErrorModel` from `src/evaluation/baselines/models/quantile.joblib`.
  - sha256 `ecf8e8ac3126…`, modified 2026-12-21T21:34:26.
  - 25 LightGBM quantile regressors on log error, at τ = 0.005 … 0.995, each capped at 1000 rounds. Best iterations range from 540 to 1000.
- **position model (Ours):** `FullPositionModel` from `models/position_model.joblib`.
  - sha256 `9ab734efd311…`, modified 2026-12-21T21:34:25.
  - Range model: a regime classifier with 5 cross-fitted models (best iterations 111, 96, 91, 75, 108). The non-bulk pools have sideband+ 182, sideband− 188, far+ 673, far− 19 and near 119 rows. far+ is sampled through the stored breaks (0.2593, 1.647, 25.76, 78.39; `far_plus_fill` 1000).
  - Angle model: grid quantization (ngrid 32) plus sampled slips.

## Notes

- **The model files' modified times moved, not their contents.** The previous run's `spec.json` gives 19:25 for both files; this run's gives 21:34. That is when git rewrote them while merging `retrain-extreme` into main. The sha256s are unchanged.
- **The run came from a working tree with uncommitted changes:** `scripts/cdf.py` (the two new tables) and the context (`spec.json` environment.git.changed_files), on top of commit `9db806e`. Neither change touches the data, split, models or draws.
- **The loose PDF** `results/position_error/cdf_3d_error.pdf` was rewritten by this run. Git shows it as changed; the plotted curves are the same as the previous run's.
- **`data`, the split, the models and the settings that make the draws are identical to the previous run's** (`2026-12-21_211156_42134dc-dirty`). The settings only add `grid_step_m`, `grid_end`, `percentiles` and `percentile_method`.
