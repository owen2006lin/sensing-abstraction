---
run_id: 2026-12-20_193040_9ea1730-dirty
status: draft
author: claude-opus-5-5
written: 2026-12-20T19:32:08
reviewed: 
---

# Data and split

## Dataset

- **Loader:** `load_pos()` reads `data/feature_cache/pos_features.csv`, sha256 `0d44443503fc7f0cc3e1ea511211457b8cbe37381b107628d112b5176b006cfb`. This matches `models/train_manifest.json`.
- **One row is one detected target.** The real value is `range_error_m`, ISAC's range error in metres. The range model draws from the 24 `PosFeature` columns.
- 1,927 test targets have a null `nn_norm_range_sep`. They are in the pooled scores, and are dropped only from that feature's slices.

## Split

- **Method:** `group_split(..., return_tags = True)`, a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42`.
- **Training side (36,042 rows):** climatology resamples its range errors, and the Gaussian is fit to them.
- **Test side (9,011 rows):** every W1, CRPS, null, bootstrap and slice is computed on these rows.
- **No folds.** The scene bootstrap resamples the test side only.

## Groups and seeds

- **Groups:** the split and the bootstrap both group by a polars hash of (`scenario_id`, `drop_id`), with polars 1.44.1, the same as the manifest.
- **Split seed:** `random_state = 42`.
- **Draw seed:** `default_rng(42)`, used in the order climatology, gaussian, range model, with **30 draws** each (`spec.json` settings).
- **Bootstrap:** 1000 whole-scene resamples, seed 42, the same for every model.
- **W1 null:** reuses the 30 draw columns. p floor 1/31 ≈ 0.0323.

## Scenario breakdown

| split | rows | scenarios | drops | drops with 1 / 2 / 3 / 4 / 5 targets |
|---|---|---|---|---|
| train | 36,042 | 5 | 17,910 | 9,248 / 3,076 / 2,683 / 1,922 / 981 |
| test | 9,011 | 5 | 4,478 | 2,295 / 792 / 679 / 465 / 247 |

**ISAC rows per range regime** (`label_regime` borders, `spec.json` data.*.regime_counts):

| split | bulk | far+ | sideband+ | sideband− | near | far− |
|---|---|---|---|---|---|---|
| train | 34,561 (95.9%) | 845 (2.34%) | 230 (0.64%) | 230 (0.64%) | 152 (0.42%) | 24 (0.07%) |
| test | 8,646 (95.9%) | 226 (2.51%) | 58 (0.64%) | 40 (0.44%) | 37 (0.41%) | 4 (0.04%) |

## Models

- **climatology:** no file. It resamples the 36,042 training-side range errors, ignoring the features. It is the CRPSS reference.
- **gaussian:** no file. It is N(0.3212, 1.3317) m, the mean and the numpy std (ddof 0) of the same 36,042 errors (`spec.json` models.gaussian).
- **range model:** `FullPositionModel.range_model` from `models/position_model.joblib`, sha256 `b732d71b22d5279efc133ec6e10059a9892677cd709a3c21e669cbc2b1922415`, which matches the manifest.
  - A 6-regime classifier (5 cross-fitted LightGBM models) with a bulk regression and regime pools.
  - It was trained on the 28,866 fit rows, with early stopping on 7,176 rows. The test side was held out.

## Notes

- Every count, hash and setting checked against `spec.json` and the manifest matches. The training regime counts equal those in the context.
- The working tree had uncommitted changes (commit `9ea1730`, dirty), including the conversion of `src/evaluation/range_tests.py`.
