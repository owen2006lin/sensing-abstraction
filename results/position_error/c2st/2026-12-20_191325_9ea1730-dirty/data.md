---
run_id: 2026-12-20_191325_9ea1730-dirty
status: draft
author: claude-opus-5-5
written: 2026-12-20T19:14:06
reviewed: 
---

# Data and split

## Dataset

- **Loader:** `load_pos()` from `src/data/load.py`.
- **File:** `data/feature_cache/pos_features.csv`, sha256 `0d44443503fc7f0cc3e1ea511211457b8cbe37381b107628d112b5176b006cfb`. This matches `models/train_manifest.json` and the previous run, `2026-12-20_183358_9ea1730-dirty`.
- **One row is one detected target.**
  - The discriminator's inputs are the 24 `PosFeature` columns plus `err_3d`, 25 columns in all (`spec.json` settings.features).
  - The real `err_3d` is ISAC's `position_error_3d_m`.
- The cache is the default one, so `nn_norm_range_sep` is null for 1,927 test targets with no neighbour (`spec.json` data.test.n_null_nn_norm_range_sep).

## Split

- **Method:** `group_split(..., return_tags = True)`, a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42` (`spec.json` extra.split).
- **Training side (36,042 rows):** used only by climatology, which resamples its `position_error_3d_m`. B2 and the position model are loaded from file and were fit earlier on the training side only.
- **Test side (9,011 rows):** every C2ST uses these rows. Each discriminator is trained on 18,022 rows: the 9,011 real rows plus 9,011 synthetic rows.
- **Folds inside the test:** `GroupKFold(n_splits = 5)` over scenes, so a target's real and synthetic copies always share a fold. Every AUC is out of fold. The same folds are used for the observed C2ST and all 99 null C2STs of each model.

## Groups and seeds

- **Groups:** the split and the C2ST folds both group by a polars hash of (`scenario_id`, `drop_id`), with polars 1.44.1, the same as the training manifest.
- **Split seed:** `random_state = 42`.
- **Draw seed:** `default_rng(42)`, shared by climatology, direct (B2) and the position model, in that order.
  - Each model gets **199 draws** (`spec.json` settings.n_draws), for **B = 99** null pairs (settings.n_null).
  - Because the rng fills a 9,011 × 199 matrix, every draw column differs from the B = 20 run's, including column 0, which the observed AUC uses.
- **Discriminator seed:** LightGBM `seed = 42` in `C2ST_PARAMS`, with 6 threads and no `deterministic` flag. `GroupKFold` has no seed.
- **Null:** draw columns 1–198 in pairs (1, 2) … (197, 198). p floor 1/100 = 0.01 (`spec.json` settings.null_p_floor).

## Scenario breakdown

| split | rows | scenarios | drops | drops with 1 / 2 / 3 / 4 / 5 targets |
|---|---|---|---|---|
| train | 36,042 | 5 | 17,910 | 9,248 / 3,076 / 2,683 / 1,922 / 981 |
| test | 9,011 | 5 | 4,478 | 2,295 / 792 / 679 / 465 / 247 |

These are identical to the previous run's data facts and to the manifest's held-out test entry. On the test side, 1,927 rows have no neighbour separation.

## Models

- **climatology:** no file. It resamples each test target's 199 draws from the 36,042 training-side `position_error_3d_m` values, independently of the features.
- **direct (B2):** `QuantileErrorModel` from `src/evaluation/baselines/models/quantile.joblib`, sha256 `fffb238685bd2c5f7887397fe8603bde9d0a161fbc3b845129716a23cbba1b00`. This is the same file as the previous run.
  - 25 quantile regressors on log error, τ from 0.005 to 0.995. 21 of the 25 reached between 997 and 1000 of their 1000-round cap.
  - It was fit on the inner group split of the training side, with the test side held out.
- **position model:** `FullPositionModel` from `models/position_model.joblib`, sha256 `b732d71b22d5279efc133ec6e10059a9892677cd709a3c21e669cbc2b1922415`. It is the same file as the previous run, and it matches the manifest.
  - It was trained by `scripts/train.py` on the 28,866 fit rows, with early stopping on 7,176 rows. The test side was held out.

## Notes

- **Only the settings and the script changed.** Compared with the previous run, only the settings (n_null 20 → 99, n_draws 41 → 199) and the working-tree hash changed. The changed hash comes from `scripts/position_testing.py` and the context template: the script was given `--n-null` and `--c2st-only`, and the context was revised to treat B as a run setting. It was signed off again before this run. The list of changed files is the same as before.
- The run was started with `--n-null 99 --c2st-only`, so no loose W1/CRPS or slice output was written. `results/position_error/scores.csv` and the `slices_*.csv` files are still from the B = 20 run.
