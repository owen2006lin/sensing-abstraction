---
run_id: 2026-12-21_211124_42134dc-dirty
status: draft
author: claude-opus-5-5
written: 2026-12-21T21:14:05
reviewed: 
---

# Data and split

## Dataset

- **Loader:** `load_pos()` from `src/data/load.py`, which now reads `CACHE_PATH` = `data/feature_cache_extreme/`.
- **File:** `data/feature_cache_extreme/pos_features.csv`, sha256 `875c159485473d1680eacd20e956a44be1d2f3bc409fd5e05e1c8df126c24176` (`spec.json` extra.feature_file). This is the same hash as the position entry in `models/train_manifest.json`.
- **One row is one detected target**, with:
  - the 24 `PosFeature` columns as inputs
  - the labels `rx_azimuth_error_deg` and `rx_elevation_error_deg`, which the test compares against
  - `slip_u` and `slip_v`, used only to count slipped rows and for the computed notes
- This is the extreme-fill cache. Targets with no neighbour have `nn_norm_range_sep` = 1000 instead of null.

## Split

- **Method:** `group_split(tags, labels, features, return_tags = True)`, a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42` (`spec.json` extra.split).
- **Training side (36,042 rows):**
  - Climatology resamples its errors.
  - `scripts.train` (its `position` group, 2026-12-21) split this same side again, into 28,866 fit rows and 7,176 early-stopping rows (`models/train_manifest.json`; 28,866 + 7,176 = 36,042). The slip model was fit on the 28,866 fit rows.
- **Test side (9,011 rows):** every W1, CI, null p and slice is computed on these rows. No model was fit on them.
- **No folds inside the test.** The scene bootstrap resamples the test side only.

## Groups and seeds

- **Groups:** the split and the bootstrap both group by (`scenario_id`, `drop_id`). The split uses a polars hash of the pair (polars 1.44.1, the same version as in the training manifest). The bootstrap uses `scene_ids`, the same hash.
- **Split seed:** `random_state = 42`.
- **Draw seed:** `default_rng(42)`, shared by the three models in the order climatology, no slip, angle model (`spec.json` settings.draw_order). 199 draws per model (`spec.json` settings.n_draws).
- **Bootstrap seed:** 42 inside `scene_bootstrap`, with 1000 resamples. Each model and axis restarts the seed, so they all use the same scene resamples.
- **MC null:** no seed of its own. It reuses the 199 draw columns.

## Scenario breakdown

| split | rows | scenarios | drops | drops with 1 / 2 / 3 / 4 / 5 targets | rows with u slip | rows with v slip | rows with any slip |
|---|---|---|---|---|---|---|---|
| train | 36,042 | 5 | 17,910 | 9,248 / 3,076 / 2,683 / 1,922 / 981 | 529 (1.47%) | 461 (1.28%) | 949 (2.63%) |
| test | 9,011 | 5 | 4,478 | 2,295 / 792 / 679 / 465 / 247 | 150 (1.66%) | 123 (1.37%) | 261 (2.90%) |

- The test-side counts match the "test (held out, unused)" entry in `models/train_manifest.json`.
- 1,927 test rows are isolated (`nn_norm_range_sep` at its fill value, computed notes), so the separation slices cover 7,084 rows.
- 8,750 test rows have no slip in either axis.

## Models

- **angle model:** `FullPositionModel.angle_model` from `models/position_model.joblib`.
  - sha256 `9ab734efd311…`, modified 2026-12-21T19:25:20. I checked the sha256 against the file on disk after the run (it matches); the manifest records the feature file's sha256, not the model's.
  - An `AngleModel` (32-cell grid) with a `SlipModel`. The slip model is a logistic regression with C = 10 on edge, closeness and rss: coefficients −1.223, 2.450 and −0.0868, intercept −16.99.
  - Its `SlipMagModel` is a scaled logistic regression on `log_R` and `rss_max` over slip sizes 1–4, and slips go toward the nearest edge with probability 0.935.
  - Retrained by `scripts.train` on the 28,866 fit rows. Every fitted value in `spec.json` (coefficients, intercepts, magnitude model) is identical to the previous run's. The test side was held out.
- **no slip:** the same file and object, sampled with `p_u = p_v = 0`. Nothing is fitted beyond the grid.
- **climatology:** no file. It resamples each axis's errors from the 36,042 training-side rows, with replacement. Nothing on the test side is used.

## Notes

- **The data, split and settings are identical to the previous run** (`2026-12-21_002646_9ea1730-dirty`): `spec.json` data and settings match exactly. The feature file changed (null → 1000 for isolated separations), and the model file was rewritten by the retrain.
- **The angle model came out of the retrain unchanged.** Its full description in `spec.json` (all fitted values) is identical to the previous run's, apart from path metadata and sha256. The slip closeness exp(−separation / 5) is about 0 for isolated targets either way, so the new encoding couldn't move the fit.
- **The run came from a working tree with uncommitted changes**, but only retrained model files, manifests, record pointers and `README.md`. The code is commit `42134dc`.
