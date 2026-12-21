---
run_id: 2026-12-20_233651_9ea1730-dirty
status: draft
author: claude-opus-5-5
written: 2026-12-20T23:37:47
reviewed: 
---

# Data and split

## Dataset

- **Loader:** `load_pos()` from `src/data/load.py`.
- **File:** `data/feature_cache/pos_features.csv`, sha256 `0d44443503fc7f0cc3e1ea511211457b8cbe37381b107628d112b5176b006cfb` (`spec.json` extra.feature_file). This is the default cache, in which isolated targets have a null `nn_norm_range_sep`.
- **One row is one detected target.** The ISAC curve is its `position_error_3d_m`.
- **Model inputs:** the models draw for each test row from its 24 `PosFeature` columns (`spec.json` models.quantile regressor.settings.features).

## Split

- **Method:** `group_split(..., return_tags = True)`, a single `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42` (`spec.json` extra.split). It is the split the position model and B2 were trained with.
- **Training side (36,042 rows):** used in this run only by climatology, which resamples its `position_error_3d_m` values. B2 and the position model were fit on this side earlier and are loaded from file.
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

- **climatology:** no file. Each draw resamples, with replacement, one of the 36,042 training-side `position_error_3d_m` values, ignoring the features.
- **quantile regressor (B2):** `QuantileErrorModel` from `src/evaluation/baselines/models/quantile.joblib`.
  - sha256 `fffb238685bd2c5f7887397fe8603bde9d0a161fbc3b845129716a23cbba1b00`, modified 2026-12-19T18:35:11.
  - 25 LightGBM quantile regressors on log error, at τ = 0.005 … 0.995, each capped at 1000 rounds. Best iterations range from 602 (τ = 0.995) to 1000.
  - Fit on the training side; the test side was held out.
- **position model (Ours):** `FullPositionModel` from `models/position_model.joblib`.
  - sha256 `b732d71b22d5279efc133ec6e10059a9892677cd709a3c21e669cbc2b1922415`, modified 2026-12-19T20:34:18.
  - Range model: a regime classifier with 5 cross-fitted models (best iterations 100, 92, 98, 99, 118). The bulk regression has 27,513 residuals. The non-bulk pools have sideband+ 182, sideband− 188, far+ 673, far− 19 and near 119 rows.
  - Angle model: grid quantization (ngrid 32) plus sampled slips.
  - Trained by `scripts/train.py` on the training side; the test side was held out.

## Notes

- **The run used the committed far+ sampling code, not the far+ fix in the working tree.** After the context was written, the far+ null-separation fix was added to `src/components/range/distributions.py`. The saved position model predates that fix and can't sample with it. For this run, `distributions.py` was restored to the committed version, and the fix was reapplied afterwards. `spec.json` environment.git.changed_files does not list `distributions.py`, which confirms the run used the committed version. As a result, isolated test targets assigned to far+ draw from the closest-neighbour quintile, as the context's caveat says.
- **`data`, `models` and `extra` in `spec.json` are identical to the previous run's** (`2026-12-20_192812`). The figure `cdf_3d_error.png` is byte-identical to that run's `cdf_3d_error_all.png`, so the two runs drew the same values.
- **The loose PDF** `results/position_error/cdf_3d_error.pdf` was written by this run. The older `cdf_3d_error_all.pdf` and `cdf_3d_error_model.pdf` in the same folder come from the previous version of the test, with the same timestamp as run `2026-12-20_192812`.
- **The working tree had uncommitted changes** (commit `9ea1730`, dirty), including the rewrite of `scripts/cdf.py`.
- Every count, hash and setting above was checked against `spec.json`.
