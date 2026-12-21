---
run_id: 2026-12-21_002646_9ea1730-dirty
status: draft
author: claude-opus-5-5
written: 2026-12-21T00:28:10
reviewed: 
---

# Data and split

## Dataset

- **Loader:** `load_pos()` from `src/data/load.py`.
- **File:** the default position cache `data/feature_cache/pos_features.csv`, sha256 `0d44443503fc7f0cc3e1ea511211457b8cbe37381b107628d112b5176b006cfb`. This is the same hash as the position entry in `models/train_manifest.json`.
- **One row is one detected target**, with:
  - the 24 `PosFeature` columns as inputs
  - the labels `rx_azimuth_error_deg` and `rx_elevation_error_deg`, which the test compares against
  - `slip_u` and `slip_v`, used only to count slipped rows and for the computed notes
- This is not the extreme-fill cache. Targets with no neighbour have a null `nn_norm_range_sep`.

## Split

- **Method:** `group_split(tags, labels, features, return_tags = True)`, a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42` (`spec.json` extra.split).
- **Training side (36,042 rows):**
  - Climatology resamples its errors.
  - `scripts/train.py` split this same side again, into 28,866 fit rows and 7,176 early-stopping rows (`models/train_manifest.json`; 28,866 + 7,176 = 36,042). The slip model was fit on the 28,866 fit rows.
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
- 1,927 test rows have a null `nn_norm_range_sep` (computed notes), so the separation slices cover 7,084 rows.
- 8,750 test rows have no slip in either axis.

## Models

- **angle model:** `FullPositionModel.angle_model` from `models/position_model.joblib`.
  - sha256 `b732d71b22d5279efc133ec6e10059a9892677cd709a3c21e669cbc2b1922415`, modified 2026-12-19T20:34:18. Both match the manifest.
  - An `AngleModel` (32-cell grid) with a `SlipModel`. The slip model is a logistic regression with C = 10 on edge, closeness and rss: coefficients −1.223, 2.450 and −0.0868, intercept −16.99.
  - Its `SlipMagModel` is a scaled logistic regression on `log_R` and `rss_max` over slip sizes 1–4, and slips go toward the nearest edge with probability 0.935.
  - Trained by `scripts/train.py` on the 28,866 fit rows. The test side was held out.
- **no slip:** the same file and object, sampled with `p_u = p_v = 0`. Nothing is fitted beyond the grid.
- **climatology:** no file. It resamples each axis's errors from the 36,042 training-side rows, with replacement. Nothing on the test side is used.

## Notes

- **The data, split and model are identical to the previous run** (`2026-12-20_180202`). `spec.json` data, models and extra match that run's exactly: the same cache hash, the same per-split counts and slip counts, and the same `models/position_model.joblib` (sha256 `b732d71b…`). The only differences are in settings: `n_draws` 199 (was 30) and `null_p_floor` 0.005 (was 0.0323).
- **The far+ fix in the working tree does not affect this run.** The angle model does not use the range model, and the saved model file is unchanged. `src/components/range/distributions.py` is among the changed files in `spec.json` environment.git, but this test never calls it.
- Every count and hash above was checked against `spec.json` and `models/train_manifest.json`.
- The run used a working tree with uncommitted changes (`spec.json` environment.git: dirty, commit `9ea1730`), including `N_DRAWS = 199` in `src/evaluation/angle_tests.py`.
