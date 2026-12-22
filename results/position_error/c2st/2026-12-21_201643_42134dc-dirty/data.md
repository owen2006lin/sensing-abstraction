---
run_id: 2026-12-21_201643_42134dc-dirty
status: draft
author: claude-opus-5-5
written: 2026-12-21T20:21:10
reviewed: 
---

# Data and split

## Dataset

- **Loader:** `load_pos()` from `src/data/load.py`, which now reads `CACHE_PATH` = `data/feature_cache_extreme/`.
- **File:** `data/feature_cache_extreme/pos_features.csv`, sha256 `875c15948547…` (`spec.json` extra.feature_file). This matches the data sha256 in both `models/train_manifest.json` (position) and `src/evaluation/baselines/models/train_manifest.json` (quantile), so all three models here were trained on this file.
- **One row is one detected target.**
  - The discriminator's inputs are the 24 `PosFeature` columns plus `err_3d`, 25 columns in all (`spec.json` settings.features).
  - The real `err_3d` is ISAC's `position_error_3d_m`.
- **Isolated targets.** 1,927 test targets have no neighbour (`spec.json` data.test.n_isolated). In this cache their `nn_norm_range_sep` and `nn_norm_ang_sep` are 1000, not null as in the previous run's cache (`data/feature_cache/`). The rows, keys and every other column are the same.

## Split

- **Method:** `group_split(..., return_tags = True)`, a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42` (`spec.json` extra.split).
- **Training side (36,042 rows):** used only by climatology, which resamples its `position_error_3d_m`. B2 and the position model are loaded from file. `scripts.train` fit them on a second group split of this side: 28,866 fit rows and 7,176 early-stopping rows (both manifests). The test side was held out.
- **Test side (9,011 rows):** every C2ST uses these rows. Each discriminator is trained on 18,022 rows: the 9,011 real rows plus 9,011 synthetic rows.
- **Folds inside the test:** `GroupKFold(n_splits = 5)` over scenes, so a target's real and synthetic copies always share a fold. Every AUC is out of fold. The same folds are used for the observed C2ST and all 99 null C2STs of each model.

## Groups and seeds

- **Groups:** the split and the C2ST folds both group by a polars hash of (`scenario_id`, `drop_id`), with polars 1.44.1, the same as both training manifests.
- **Split seed:** `random_state = 42`.
- **Draw seed:** `default_rng(42)`, shared by climatology, direct (B2) and the position model, in that order.
  - Each model gets **199 draws** (`spec.json` settings.n_draws), for **B = 99** null pairs (settings.n_null), the same settings as the previous run.
  - Column 0 is the observed synthetic sample; columns 1–198 form the 99 null pairs.
- **Discriminator seed:** LightGBM `seed = 42` in `C2ST_PARAMS`, 6 threads, no `deterministic` flag. `GroupKFold` has no seed.
- **Null:** p = (1 + #{null AUC ≥ observed}) / 100, floor 0.01.

## Scenario breakdown

| split | rows | scenarios | drops | drops with 1 / 2 / 3 / 4 / 5 targets |
|---|---|---|---|---|
| train | 36,042 | 5 | 17,910 | 9,248 / 3,076 / 2,683 / 1,922 / 981 |
| test | 9,011 | 5 | 4,478 | 2,295 / 792 / 679 / 465 / 247 |

These are identical to the previous run's data facts and to the manifests' held-out test entry. 1,927 test rows are isolated, the same count as the previous run's null separations.

## Models

I checked each sha256 below against the file on disk after the run (all match). The manifests record the feature file's sha256 but not the model files' own.

- **climatology:** no file. It resamples each test target's 199 draws from the 36,042 training-side `position_error_3d_m` values, independently of the features.
- **direct (B2):** `QuantileErrorModel` from `src/evaluation/baselines/models/quantile.joblib`, sha256 `ecf8e8ac3126…`, modified 2026-12-21T19:25:55. Refit by `scripts.train`'s `baselines` group on the extreme cache.
  - 25 quantile regressors on log error, τ from 0.005 to 0.995. Best iterations (`spec.json`): 24 of 25 at 995–1000 of their 1000-round cap, the 0.995 quantile at 540.
- **position model:** `FullPositionModel` from `models/position_model.joblib`, sha256 `9ab734efd311…`, modified 2026-12-21T19:25:20. Refit by `scripts.train`'s `position` group.
  - Regime classifier best iterations 111, 96, 91, 75, 108; bias [0, 0.0434, 0.0578, 0.0170, 0.4829, 0.1087]; far+ breaks 0.2593, 1.647, 25.76, 78.39 with `far_plus_fill` 1000. These are the check-fit values the context quotes: outside this record I compared the retrained model's full `describe()` with the check fit's, and they are identical.

## Notes

- **The run came from a working tree with uncommitted changes**, but only retrained model files, manifests and record pointers. The code is commit `42134dc`.
- **The manifests don't record model-file sha256.** The context asked for the spec hashes to be checked against the manifests. I checked them against the files on disk instead (see Models).
- **Invocation.** The run was started as `uv run python -m scripts.position_testing --n-null 99` (no `--c2st-only`), so the `w1_crps` and `slices` records come from the same invocation and the same draws.
