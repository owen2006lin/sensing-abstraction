---
run_id: 2026-12-20_192812_9ea1730-dirty
status: draft
author: claude-opus-5-5
written: 2026-12-20T19:32:08
reviewed: 
---

# Data and split

## Dataset

- **Loader:** `load_pos()` reads `data/feature_cache/pos_features.csv`, sha256 `0d44443503fc7f0cc3e1ea511211457b8cbe37381b107628d112b5176b006cfb`. This matches `models/train_manifest.json`.
- **One row is one detected target.** The ISAC curve is `position_error_3d_m` on the 9,011 test targets. Each model curve pools 50 draws per test target, 450,550 values.

## Split

- **Method:** `group_split(..., return_tags = True)`, a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42`.
- **Training side (36,042 rows):** used only by climatology, which resamples its errors.
- **Test side (9,011 rows):** used for the ISAC curve, and as the features each model draws for.
- **No folds and no resampling.**

## Groups and seeds

- **Groups:** the split groups by a polars hash of (`scenario_id`, `drop_id`), with polars 1.44.1, the same as the manifest.
- **Split seed:** `random_state = 42`.
- **Draw seed:** `default_rng(42)`, used in the order climatology, direct (B2), position model, with **50 draws** each (`spec.json` settings.n_draws). Because the draw count differs (50 against 41), these draws are not the ones used by `position_error/w1_crps`, `slices` or `c2st`.

## Scenario breakdown

| split | rows | scenarios | drops | drops with 1 / 2 / 3 / 4 / 5 targets |
|---|---|---|---|---|
| train | 36,042 | 5 | 17,910 | 9,248 / 3,076 / 2,683 / 1,922 / 981 |
| test | 9,011 | 5 | 4,478 | 2,295 / 792 / 679 / 465 / 247 |

The figure subtitle states 9,011 elements, 4,478 drops and 5 scenarios, which agrees with the table.

## Models

- **climatology:** no file. It resamples the training-side 3D errors.
- **quantile regressor (B2):** `src/evaluation/baselines/models/quantile.joblib`, sha256 `fffb238685bd2c5f7887397fe8603bde9d0a161fbc3b845129716a23cbba1b00`.
- **position model:** `models/position_model.joblib`, sha256 `b732d71b22d5279efc133ec6e10059a9892677cd709a3c21e669cbc2b1922415`, which matches the manifest.

All were fit on the training side only.

## Notes

- Every count, hash and setting checked against `spec.json` and the manifest matches.
- The loose outputs of this run are in `results/position_error/`: `cdf_3d_error_model.pdf`, `cdf_3d_error_all.pdf` and the matching ECDF-point CSVs. They are not in the record. Before conversion, `scripts/cdf.py` wrote these to `results/position/`, and those older files are not from this run.
- The working tree had uncommitted changes (commit `9ea1730`, dirty), including the conversion of `scripts/cdf.py`.
