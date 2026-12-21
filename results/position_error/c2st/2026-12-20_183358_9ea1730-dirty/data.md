---
run_id: 2026-12-20_183358_9ea1730-dirty
status: draft
author: claude-opus-5-5
written: 2026-12-20T18:37:40
reviewed: 
---

# Data and split

## Dataset

- **Loader:** `load_pos()` from `src/data/load.py`.
- **File:** `data/feature_cache/pos_features.csv`, sha256 `0d44443503fc7f0cc3e1ea511211457b8cbe37381b107628d112b5176b006cfb`. This is the same hash as the position entry in `models/train_manifest.json`.
- **One row is one detected target.**
  - The discriminator's inputs are the 24 `PosFeature` columns plus `err_3d`, 25 columns in all (`spec.json` settings.features).
  - The real `err_3d` is ISAC's `position_error_3d_m`.
- The cache is the default one, so `nn_norm_range_sep` is null for targets with no neighbour: 1,927 test rows (`spec.json` data.test.n_null_nn_norm_range_sep).

## Split

- **Method:** `group_split(..., return_tags = True)`, a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42` (`spec.json` extra.split).
- **Training side (36,042 rows):** used only by climatology, which resamples its `position_error_3d_m`. B2 and the position model were fit earlier on the inner fit split of this side and are loaded from file.
- **Test side (9,011 rows):** every C2ST uses these rows. Each discriminator is trained on 18,022 rows: the 9,011 real rows plus 9,011 synthetic rows with the same features.
- **Folds inside the test:** `GroupKFold(n_splits = 5)` over scenes. A target's real and synthetic copies always share a fold. Every AUC is out of fold. The same folds are used for the observed C2ST and all 20 null C2STs of each model.

## Groups and seeds

- **Groups:** the split, and the C2ST folds through `scene_ids`, both group by a polars hash of (`scenario_id`, `drop_id`). The polars version is 1.44.1, the same as the training manifest.
- **Split seed:** `random_state = 42`.
- **Draw seed:** `default_rng(42)`, shared by climatology, direct (B2) and the position model, in that order (`spec.json` settings.draw_order). Each model gets 41 draws.
- **Discriminator seed:** LightGBM `seed = 42` in `C2ST_PARAMS`, with 6 threads and no `deterministic` flag. `GroupKFold` has no seed: it assigns folds deterministically from group sizes.
- **Null:** no seed of its own. It reuses draw columns 1–40 in pairs (1, 2) … (39, 40).

## Scenario breakdown

| split | rows | scenarios | drops | drops with 1 / 2 / 3 / 4 / 5 targets |
|---|---|---|---|---|
| train | 36,042 | 5 | 17,910 | 9,248 / 3,076 / 2,683 / 1,922 / 981 |
| test | 9,011 | 5 | 4,478 | 2,295 / 792 / 679 / 465 / 247 |

The test-side counts match the "test (held out, unused)" entry in `models/train_manifest.json`. On the test side, 1,927 rows have no neighbour separation.

## Models

- **climatology:** no file. It resamples each test target's draws from the 36,042 training-side `position_error_3d_m` values, with replacement, independently of the features.
- **direct (B2):** `QuantileErrorModel` from `src/evaluation/baselines/models/quantile.joblib`.
  - sha256 `fffb238685bd2c5f7887397fe8603bde9d0a161fbc3b845129716a23cbba1b00`, modified 2026-12-19T18:35:11.
  - 25 LightGBM quantile regressors on log error, using the 24 `PosFeature` columns. The levels are τ = 0.005, 0.01, 0.025, 0.05, 0.10, …, 0.95, 0.975, 0.99 and 0.995.
  - Each has at most 1000 rounds, with early stopping after 50 rounds. Best iterations range from 602 (τ = 0.995) to 1000, and 21 of the 25 levels are between 997 and 1000.
  - It was fit by `positional_tests.py`'s `__main__` on the inner group split of the training side. The test side was held out. It is not in `models/train_manifest.json`, so its exact fit row count is not recorded.
- **position model:** `FullPositionModel` from `models/position_model.joblib`.
  - sha256 `b732d71b22d5279efc133ec6e10059a9892677cd709a3c21e669cbc2b1922415`, modified 2026-12-19T20:34:18. Both match the manifest.
  - Range model: a regime classifier with 5 cross-fitted models (best iterations 100, 92, 98, 99, 118), bias [0, 0.0497, 0.0659, 0.0283, 0.4718, 0.1081]. The bulk regression has 27,513 residuals. The non-bulk pools have sideband+ 182, sideband− 188, far+ 673, far− 19 and near 119 rows.
  - Angle model: the same as in `position_error/angle_w1`.
  - It was trained by `scripts/train.py` on the 28,866 fit rows, with early stopping on 7,176 rows. The test side was held out.

## Notes

- **The context gives the wrong number of quantile levels for B2.** It says "23 LightGBM quantile regressors". `spec.json` (models.direct (B2).settings.taus) lists 25, because `TAUS` adds 0.005, 0.01 and 0.025 below, and 0.975, 0.99 and 0.995 above, the 19 levels from 0.05 to 0.95. The tail clamp of [0.005, 0.995] that the context gives is correct.
- B2 is fit about two hours before the position model, but on the same feature cache: `spec.json` records only the current cache's hash, which matches the manifest. Nothing records which cache B2 itself was fit on. If the cache had changed in between, B2's file would not show it.
- The run used a working tree with uncommitted changes (commit `9ea1730`, dirty). `scripts/position_testing.py` was converted for this run: it sets `N_NULL = 20` and `N_DRAWS = 41` and saves this record, as the context requires.
- An earlier attempt at this run, with the same code and seeds, computed the same three AUCs but failed while saving, on a figure name with an upper-case letter. Nothing was stored, and this run is the first saved one.
