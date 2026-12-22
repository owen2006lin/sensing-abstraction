---
run_id: 2026-12-21_211156_42134dc-dirty
status: draft
author: claude-opus-5-5
written: 2026-12-21T21:15:11
reviewed: 
---

# Data and split

## Dataset

- **Loader:** `load_pos()` from `src/data/load.py`, which now reads `CACHE_PATH` = `data/feature_cache_extreme/`.
- **File:** `data/feature_cache_extreme/pos_features.csv`, sha256 `875c159485473d1680eacd20e956a44be1d2f3bc409fd5e05e1c8df126c24176` (`spec.json` extra.feature_file). This is the extreme-fill cache, in which isolated targets have `nn_norm_range_sep` = 1000. It matches the data sha256 in both training manifests.
- **One row is one detected target.** The ISAC curve is its `position_error_3d_m`.
- **Model inputs:** the models draw for each test row from its 24 `PosFeature` columns (`spec.json` models.quantile regressor.settings.features).

## Split

- **Method:** `group_split(..., return_tags = True)`, a single `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42` (`spec.json` extra.split). It is the split the position model and B2 were trained with.
- **Training side (36,042 rows):** used in this run only by climatology, which resamples its `position_error_3d_m` values. B2 and the position model were refit on this side by `scripts.train` on 2026-12-21 (28,866 fit rows, 7,176 early-stopping rows) and are loaded from file.
- **Test side (9,011 rows):** gives the ISAC curve, and every model draws for these rows.
- **Inside the test side:** no folds and no resampling. Each model draws 50 times per test row, and its curve pools all 450,550 draws.

## Groups and seeds

- **Split groups:** a polars hash of (`scenario_id`, `drop_id`). This run used polars 1.44.1 (`spec.json` environment.packages).
- **Split seed:** `random_state = 42`.
- **Draw seed:** one `default_rng(42)`, shared by the three models in the order climatology, direct (B2), position model (`spec.json` settings.draw_order). Each model draws 50 times per row (`settings.n_draws`).
- There are no other seeds: the figure involves no bootstrap, null or discriminator.

## Scenario breakdown

From `spec.json` data:

| split | rows | scenarios | drops | drops with 1 / 2 / 3 / 4 / 5 targets |
|---|---|---|---|---|
| train | 36,042 | 5 | 17,910 | 9,248 / 3,076 / 2,683 / 1,922 / 981 |
| test | 9,011 | 5 | 4,478 | 2,295 / 792 / 679 / 465 / 247 |

All 5 scenarios appear on both sides, so the split holds out drops, not scenarios. This is a separate split of the detected targets, not the detected subset of the detection tests' 9,914-target test set.

## Models

I checked each sha256 below against the file on disk after the run (all match). The manifests record the feature file's sha256 but not the model files' own.

- **climatology:** no file. Each draw resamples, with replacement, one of the 36,042 training-side `position_error_3d_m` values, ignoring the features.
- **quantile regressor (B2):** `QuantileErrorModel` from `src/evaluation/baselines/models/quantile.joblib`.
  - sha256 `ecf8e8ac3126…`, modified 2026-12-21T19:25:55.
  - 25 LightGBM quantile regressors on log error, at τ = 0.005 … 0.995, each capped at 1000 rounds. Best iterations range from 540 (τ = 0.995) to 1000.
  - Refit by `scripts.train`'s `baselines` group on the extreme cache; the test side was held out.
- **position model (Ours):** `FullPositionModel` from `models/position_model.joblib`.
  - sha256 `9ab734efd311…`, modified 2026-12-21T19:25:20.
  - Range model: a regime classifier with 5 cross-fitted models (best iterations 111, 96, 91, 75, 108). The bulk regression has 27,513 residuals. The non-bulk pools have sideband+ 182, sideband− 188, far+ 673, far− 19 and near 119 rows. far+ is sampled through the stored breaks (0.2593, 1.647, 25.76, 78.39; `far_plus_fill` 1000), so isolated targets draw from the most-separated quintile.
  - Angle model: grid quantization (ngrid 32) plus sampled slips, identical to the previous model (`position_error/angle_w1`).
  - Retrained by `scripts.train`'s `position` group; the test side was held out.

## Notes

- **The far+ path is the fixed one.** The previous run (`2026-12-20_233651_9ea1730-dirty`) used the committed pre-fix sampling code. This run uses the retrained model, which stores its far+ breaks, so the context's old caveat no longer applies.
- **`data` and the split are identical to the previous run's;** the models and the feature file changed with the retrain.
- **The loose PDF** `results/position_error/cdf_3d_error.pdf` was rewritten by this run. The older `cdf_3d_error_all.pdf` and `cdf_3d_error_model.pdf` in the same folder come from an earlier version of the test.
- **The run came from a working tree with uncommitted changes**, but only retrained model files, manifests, record pointers and `README.md`. The code is commit `42134dc`.
