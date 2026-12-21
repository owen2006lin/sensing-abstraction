---
run_id: 2026-12-20_192745_9ea1730-dirty
status: draft
author: claude-opus-5-5
written: 2026-12-20T19:32:08
reviewed: 
---

# Data and split

## Dataset

- **Loader:** `load_pos()` reads `data/feature_cache/pos_features.csv`, sha256 `0d44443503fc7f0cc3e1ea511211457b8cbe37381b107628d112b5176b006cfb`. This matches `models/train_manifest.json`.
- **One row is one detected target.** The real value is `position_error_3d_m`.
- **Slice features:** `bistatic_range_m`, `rx_elevation_deg`, `az_off_boresight` and `nn_norm_range_sep` (`spec.json` settings.slice_features).
- 1,927 test targets have a null `nn_norm_range_sep` and are dropped from that feature's bins only.

## Split

- **Method:** `group_split(..., return_tags = True)`, a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42`.
- **Training side (36,042 rows):** used only by climatology.
- **Test side (9,011 rows):** each feature splits it into 8 equal-count bins (`np.array_split` on the sorted feature).
  - 1,127 or 1,126 rows per bin for the three geometry features.
  - 886 or 885 rows per bin for `nn_norm_range_sep`, over 7,084 rows.
- **No folds and no resampling.**

## Groups and seeds

- **Groups:** the split groups by a polars hash of (`scenario_id`, `drop_id`), with polars 1.44.1, the same as the manifest. Bins are not grouped.
- **Split seed:** `random_state = 42`.
- **Draw seed:** `default_rng(42)`, used in the order climatology, direct (B2), position model, with **41 draws** each (from n_null = 20). These are the same draws as `position_error/w1_crps` run `2026-12-20_192741_9ea1730-dirty` from the same command, and as the B = 20 `position_error/c2st` run.

## Scenario breakdown

| split | rows | scenarios | drops | drops with 1 / 2 / 3 / 4 / 5 targets |
|---|---|---|---|---|
| train | 36,042 | 5 | 17,910 | 9,248 / 3,076 / 2,683 / 1,922 / 981 |
| test | 9,011 | 5 | 4,478 | 2,295 / 792 / 679 / 465 / 247 |

## Models

These are the same three files as `position_error/w1_crps`:
- **climatology:** no file. It resamples the training-side 3D errors.
- **direct (B2):** `quantile.joblib`, sha256 `fffb238685bd2c5f7887397fe8603bde9d0a161fbc3b845129716a23cbba1b00`.
- **position model:** `models/position_model.joblib`, sha256 `b732d71b22d5279efc133ec6e10059a9892677cd709a3c21e669cbc2b1922415`, which matches the manifest.

All were fit on the training side only.

## Notes

- Every count, hash and setting checked against `spec.json` and the manifest matches.
- The working tree had uncommitted changes (commit `9ea1730`, dirty), including the conversion of `scripts/position_testing.py`.
