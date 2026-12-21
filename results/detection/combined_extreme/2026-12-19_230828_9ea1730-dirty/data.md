---
run_id: 2026-12-19_230828_9ea1730-dirty
status: draft
author: claude-opus-5-5
written: 2026-12-19T23:09:48
reviewed: 
---

# Data and split

## Dataset

The loader is `load_class(path = "data/feature_cache_extreme/")` in `src/data/load.py`. It reads `data/feature_cache_extreme/full_class_features.csv`, sha256 `311fca8c…1fbbe` (`spec.json` extra.feature_file). This is the same file hash `models/extreme/train_manifest.json` records for training this run's full classifier.

**The cache.** It was built by `uv run python -m scripts.build_dataset --cache-dir data/feature_cache_extreme/` from `data/raw`, using the corrected `build_nn_features`, which now fills nulls as well as NaN. Isolated targets (no neighbour in the drop) get `nn_norm_range_sep` = `nn_norm_ang_sep` = 1000.0 (`spec.json` settings.isolated_target_fill). Before writing the context, I compared it cell by cell with `data/feature_cache/full_class_features.csv` (sha256 `89d2f253…8fd5`):
- same 49,999 rows in the same order, same columns
- exactly 20,000 cells differ: those two columns for the 10,000 targets with `n_targets = 1`, null → 1000.0
- no nulls remain

That comparison was a check before the run, not part of this record.

One row is one target in one drop. The keys are `scenario_id`, `drop_id`, `target_id`, and the label is `detected` (0/1). A target is **mutual** if its group over (`scenario_id`, `drop_id`, `nn_norm_range_sep`) has exactly 2 rows. Otherwise it is **non-mutual**. An isolated target is alone in its drop, so it stays non-mutual with the fill. Mutual targets are also scored and simulated as pairs.

**C2ST rows.** Each test target gives one real and one simulated row with 23 inputs (`settings.c2st.features`): the 21 `IndepFeature` columns (with the fill), `detected`, and `nn_detected` (the partner's outcome, null for non-mutual targets). That makes 19,828 rows per discriminator fit.

## Split

`group_split(tags, labels, features, return_tags = True)` is a single `GroupShuffleSplit` with `test_size = 0.2`, `random_state = 42` (`spec.json` extra.split), on the new cache. The keys and row order are unchanged from the current cache, so the split is the same as in the earlier detection runs.

- **Train side (40,085 rows).** Used only to train the models, before this run.
  - The full classifier was trained by `scripts/train.py --cache-dir data/feature_cache_extreme/` on a second group split of this side: 32,198 fit rows and 7,887 early-stopping rows (`models/extreme/train_manifest.json`).
  - The MLP and the constant were fit by `fit_detection_baselines` on the first part of the inner group split.
- **Test side (9,914 rows).** Every metric, bootstrap resample, simulated label set and C2ST row comes from these rows only.

**Resampling and folds inside the test:**
- **Brier:** 1000 scene-bootstrap resamples, whole scenes with replacement.
- **Brier and ECE nulls:** 1000 simulated label sets each.
- **C2ST:** `GroupKFold(n_splits = 5)` by scene for every discriminator, with a target's real and simulated rows always in the same fold. 50 null fits per model.

## Groups and seeds

- **Split groups:** a polars hash of the struct (`scenario_id`, `drop_id`). This run used polars 1.44.1, the same version as `models/extreme/train_manifest.json`.
- **Split seed:** `random_state = 42`, for both the test split and the inner split.
- **Model training seeds:**
  - LightGBM `seed = 42` for both full-classifier parts, `deterministic = true`, CPU.
  - MLP `random_state = 42`.
  - The constant has no randomness.
- **Scene bootstrap:** `default_rng(42)`, with the same resamples for every model. Groups are (`scenario_id`, `drop_id`).
- **MC nulls:** `default_rng(42)`, with the same sampler calls for the Brier and ECE nulls.
- **C2ST:**
  - `default_rng(42)` restarts for each model.
  - LightGBM `seed = 42`, 200 rounds, 6 threads, CPU, without `deterministic = true`.
  - `GroupKFold` has no seed.

## Scenario breakdown

From `spec.json` data:

| | train | test |
|---|---|---|
| rows (targets) | 40,085 | 9,914 |
| scenarios | 5 | 5 |
| drops | 18,266 | 4,567 |
| drops with 1 / 2 / 3 / 4 / 5 targets | 7,965 / 3,984 / 2,705 / 2,023 / 1,589 | 2,035 / 1,016 / 628 / 477 / 411 |

All 5 scenarios appear on both sides, so the split holds out drops, not scenarios. The 2,035 single-target test drops hold the 2,035 isolated test targets that carry the fill: 49% of the 4,146 non-mutual targets and 21% of all 9,914. On the train side, 7,965 targets carry it.

Test branches (`spec.json` data.test):

| | targets | pairs | detection rate |
|---|---|---|---|
| non-mutual | 4,146 | – | 0.9313 |
| mutual | 5,768 | 2,884 | 0.8776 |
| pooled | 9,914 | – | 0.9000 |

These match the earlier detection runs and the paper's stated counts.

## Models

All three were fit on 2026-12-19 from the extreme-fill cache. The test side is held out from each of them.

- **constant:** `BranchRateClassifier` from `src/evaluation/baselines/models/extreme/branch_rate.joblib`, sha256 `d3edfe10…2f3f`, modified 2026-12-19T23:00:20.
  - This sha256 is identical to `branch_rate.joblib` in the earlier runs, since the fit uses only labels and branches.
  - Non-mutual rate 0.9245; pair-outcome frequencies [0.0070, 0.1097, 0.1097, 0.7737], so the marginal is 0.8833.
- **mlp (B4):** `MLP` from `src/evaluation/baselines/models/extreme/MLP.joblib`, sha256 `b52018fe…5d5799`, modified 2026-12-19T23:00:20.
  - sklearn `MLPClassifier` (64, 64), tanh, adam, behind a mean imputer and a standard scaler.
  - There are no nulls, so the imputer does nothing and adds no flags: 21 inputs (`n_features_in_` 21). No `max_fill_cols`; the fill is in the data.
  - sklearn's early stopping uses a random, ungrouped 10% of the fit rows.
  - Pairs are simulated from the product of the two marginals.
- **full classifier (ours):** `FullClassifier` from `models/extreme/full_classifier.joblib`, sha256 `42dae818…78abba`, modified 2026-12-19T23:00:00.
  - Independent LightGBM model for non-mutual targets: best_iteration 99, 99 trees. The clean retrain on the null cache had 75.
  - 4-class LightGBM pair model: best_iteration 174, 696 trees, the same as before. Mutual targets always have a neighbour, so its inputs didn't change.
  - Trained by `scripts/train.py` with early stopping on the training side's second group split.

## Notes

- **Nothing in this run's files shows the cache differs from the old one only in the fill.** The record stores only the new cache's sha256. The cell-by-cell comparison was run beforehand and is described in the context.
- **The MLP's inner split size and epoch count aren't recorded.** The fit printed 32,198 fit rows and 42 epochs (console output, not this run's files).
- **No scene-level resampling outside the Brier bootstrap.** The test side holds only 5 scenarios.
- **The run came from a working tree with uncommitted changes.** `spec.json` environment.git lists `scripts/build_dataset.py`, `scripts/train.py`, `src/feature_building/nn.py`, `scripts/detection_testing.py`, `scripts/pd_vs_distance.py`, `detection_classes.py`, `detection_tests.py`, `registry.py` and the `MDN.joblib` deletion. The new cache, `models/extreme/` and `baselines/models/extreme/` are untracked.

## Review notes

_Reviewer notes go here._
