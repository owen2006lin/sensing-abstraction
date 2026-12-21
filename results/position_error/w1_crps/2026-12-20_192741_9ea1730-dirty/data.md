---
run_id: 2026-12-20_192741_9ea1730-dirty
status: draft
author: claude-opus-5-5
written: 2026-12-20T19:32:07
reviewed: 
---

# Data and split

## Dataset

- **Loader:** `load_pos()` reads `data/feature_cache/pos_features.csv`, sha256 `0d44443503fc7f0cc3e1ea511211457b8cbe37381b107628d112b5176b006cfb`. This matches `models/train_manifest.json`.
- **One row is one detected target.** The real value is `position_error_3d_m`, ISAC's 3D position error in metres. The models draw from the 24 `PosFeature` columns.
- The cache is the default one: 1,927 test targets have a null `nn_norm_range_sep` (`spec.json` data.test).

## Split

- **Method:** `group_split(..., return_tags = True)`, a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42` (`spec.json` extra.split).
- **Training side (36,042 rows):** used only by climatology, which resamples its errors. B2 and the position model are loaded from file. Both were fit on the training side only.
- **Test side (9,011 rows):** every W1, CRPS, null and bootstrap is computed on these rows.
- **No folds.** The scene bootstrap resamples the test side only.

## Groups and seeds

- **Groups:** the split and the bootstrap both group by a polars hash of (`scenario_id`, `drop_id`), with polars 1.44.1, the same as the manifest.
- **Split seed:** `random_state = 42`.
- **Draw seed:** `default_rng(42)`, shared by climatology, direct (B2) and the position model, in that order. Each gets **41 draws** (`spec.json` settings.n_draws, from n_null = 20).
  - These are the same draws as the B = 20 run of `position_error/c2st` (`2026-12-20_183358_9ea1730-dirty`). Same seed, order and size.
  - They are also the same draws as this run's companion `position_error/slices` record (`2026-12-20_192745_9ea1730-dirty`).
- **Bootstrap:** 1000 whole-scene resamples, seed 42, the same for every model.
- **W1 null:** no seed of its own. It reuses the 41 draw columns. p floor 1/42 ≈ 0.0238.

## Scenario breakdown

| split | rows | scenarios | drops | drops with 1 / 2 / 3 / 4 / 5 targets |
|---|---|---|---|---|
| train | 36,042 | 5 | 17,910 | 9,248 / 3,076 / 2,683 / 1,922 / 981 |
| test | 9,011 | 5 | 4,478 | 2,295 / 792 / 679 / 465 / 247 |

The test-side counts match the manifest's held-out entry.

## Models

- **climatology:** no file. It resamples the 36,042 training-side 3D errors, ignoring the features. It is the CRPSS reference.
- **direct (B2):** `src/evaluation/baselines/models/quantile.joblib`, sha256 `fffb238685bd2c5f7887397fe8603bde9d0a161fbc3b845129716a23cbba1b00`.
  - 25 quantile regressors on log error, with tails clamped to [0.005, 0.995].
  - It was fit on the inner group split of the training side, with the test side held out.
- **position model:** `models/position_model.joblib`, sha256 `b732d71b22d5279efc133ec6e10059a9892677cd709a3c21e669cbc2b1922415`, which matches the manifest. It was trained on the 28,866 fit rows, with the test side held out.

## Notes

- Every count, hash and setting checked against `spec.json` and the manifest matches.
- The working tree had uncommitted changes (commit `9ea1730`, dirty), including the conversion of `scripts/position_testing.py` that added this record (`--tests w1_crps slices`).
- An earlier, unrecorded run of the same code path with the same seeds wrote `results/position_error/scores.csv` during the B = 20 c2st run. It has the same values as this record.
