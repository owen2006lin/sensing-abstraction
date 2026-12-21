---
run_id: 2026-12-19_222815_9ea1730-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-19T22:29:19
reviewed: 2026-12-19T22:34:17
---

# Data and split

## Dataset

The loader is `load_class()` in `src/data/load.py`. It reads `data/feature_cache/full_class_features.csv`, sha256 `89d2f253…8fd5` (`spec.json` extra.feature_file). This is the same file hash `models/train_manifest.json` records for training the full classifier.

One row is one target in one drop. The keys are `scenario_id`, `drop_id`, `target_id`. The label is `detected` (0/1), which comes from whether the ISAC error row has a position error.

Each target is assigned to a branch at evaluation time. It is **mutual** if its group over (`scenario_id`, `drop_id`, `nn_norm_range_sep`) has exactly 2 rows, i.e. it and its nearest neighbour are each other's nearest neighbour. Otherwise it is **non-mutual**. Mutual pairs are simulated jointly, one 4-class outcome per pair.

**What the discriminator sees** (`spec.json` settings.features). Each test target gives one real row and one simulated row, each with 23 inputs:
- the 21 `IndepFeature` columns
- `detected`, real (ISAC) or simulated
- `nn_detected`: the partner's `detected` from the same frame, null for non-mutual targets

So each discriminator fit uses 19,828 rows: 9,914 real and 9,914 simulated. Each mutual target appears once, and its partner's outcome appears as `nn_detected`.

## Split

`group_split(tags, labels, features, return_tags = True)` is a single `GroupShuffleSplit` with `test_size = 0.2`, `random_state = 42` (`spec.json` extra.split). These are the defaults `TEST_SIZE` / `SPLIT_SEED` that the saved models were trained with.

- **Train side (40,085 rows).** Used only to train the models, before this run. Nothing from it is read at evaluation time.
  - The full classifier was trained on a second group split of this side: fit part plus early-stopping part (`scripts/train.py`).
  - The MLP and the constant were both fit on the first part of the same inner group split.
- **Test side (9,914 rows).** Every real and simulated row in this run comes from these rows only.

**Folds inside the test.** Each discriminator, both real-vs-simulated and every null fit, uses `GroupKFold(n_splits = 5)` over the test rows, grouped by scene (`settings.n_folds`, `settings.fold_groups`). A target's real and simulated rows share a group, so they always fall in the same fold. The AUC is computed from the out-of-fold predictions on all 19,828 rows. `GroupKFold` is not shuffled, so the fold assignment is the same for every fit and every model.

## Groups and seeds

- **Split groups:** a polars hash of the struct (`scenario_id`, `drop_id`), so whole drops go to one side. This run used polars 1.44.1, the same version recorded in `models/train_manifest.json` for training. So the hash and the split are the ones the models were trained against.
- **Split seed:** `random_state = 42`.
- **Model training seeds** (recorded in the model params): LightGBM `seed = 42` for both full-classifier parts, `deterministic = true`, on CPU. The MLP's `random_state = 42`. The constant has no randomness.
- **Simulation seed:** `default_rng(42)` restarts for each model (`settings.seed`). The first draw goes to the real-vs-simulated fit, then two draws to each of the 50 null fits (`settings.n_null`).
- **C2ST folds:** the same scene hash as the split; `GroupKFold` has no seed.
- **Discriminator seed:** LightGBM `seed = 42`, 200 rounds, 6 threads, CPU, without `deterministic = true` (`settings.discriminator_params`, `settings.num_boost_round`).

## Scenario breakdown

From `spec.json` data:

| | train | test |
|---|---|---|
| rows (targets) | 40,085 | 9,914 |
| scenarios | 5 | 5 |
| drops | 18,266 | 4,567 |
| drops with 1 / 2 / 3 / 4 / 5 targets | 7,965 / 3,984 / 2,705 / 2,023 / 1,589 | 2,035 / 1,016 / 628 / 477 / 411 |

The test side holds 4,567 of 22,833 drops, which is 20.0%. All 5 scenarios appear on both sides, so the split holds out drops, not scenarios.

Test branches (`spec.json` data.test):

| | targets | pairs | detection rate |
|---|---|---|---|
| non-mutual | 4,146 | – | 0.9313 |
| mutual | 5,768 | 2,884 | 0.8776 |
| pooled | 9,914 | – | 0.9000 |

These match the paper's stated 9,914 test targets, 4,146 non-mutual targets and 2,884 mutual pairs.

## Models

- **constant:** `BranchRateClassifier` from `src/evaluation/baselines/models/branch_rate.joblib`, sha256 `d3edfe10…2f3f`, modified 2026-12-19T22:18:19.
  - It predicts the fitted non-mutual rate of 0.9245 for every non-mutual test target.
  - Every mutual pair gets the fitted pair-outcome frequencies [0.0070, 0.1097, 0.1097, 0.7737] (neither, only b, only a, both), so each target's marginal is 0.8833.
  - It was fit on the first part of the inner group split of the train side, the same rows as the MLP. The test side is held out.
- **mlp (B4):** `MLP` from `src/evaluation/baselines/models/MLP.joblib`, sha256 `3aded44c…ec31`, modified 2026-12-19T21:01:01.
  - sklearn `MLPClassifier` (64, 64), tanh, adam, with a mean imputer (with missing-value indicator) and a standard scaler in front.
  - 21 `IndepFeature` inputs, which become 23 after the missing-value indicators.
  - It is the same file as in the 2026-12-19 brier and ECE runs. sklearn's early stopping uses a random, ungrouped 10% of the inner fit rows.
  - Pairs are simulated from the product of the two marginals, i.e. independently.
  - The test side is held out.
- **full classifier (ours):** `FullClassifier` from `models/full_classifier.joblib`, sha256 `fae93567…80e2`, modified 2026-12-19T20:34:14.
  - Independent LightGBM binary model for non-mutual targets (best_iteration 75).
  - LightGBM 4-class pair model for mutual pairs (best_iteration 174; 696 trees = 174 × 4 classes). Pairs are simulated from its joint.
  - Trained by `scripts/train.py` on the fit part of the train side, with early stopping on the rest of the train side.
  - The test side is held out.

## Notes

- **The frozen `context.md` describes two columns the run doesn't have.** It lists `auc_excess` (AUC − null mean) and `auc_minus_half` in the `c2st` table and names `auc_excess` as the effect size. After signing off the context, the user asked for the AUC itself to be reported instead, so the code no longer writes those columns. The table has `auc`, `acc`, `null_mean`, `null_95`, `p_value`, and the headline scalars are `c2st_auc`, `c2st_acc`, `c2st_null_95`, `c2st_p_value`. The source context should be updated to match before the next run.
- **Inner split sizes aren't recorded.** `spec.json` doesn't record the inner-split sizes for the MLP and the constant, or for the full classifier's fit / early-stopping parts. When the MLP and constant were fit, they printed 32,198 fit rows, but that comes from console output, not from this run's files. The full classifier's split counts are in `models/train_manifest.json`.
- **No scene-level resampling.** This test has no bootstrap. The test side holds only 5 scenarios, all of which also appear on the train side.
- **The run came from a working tree with uncommitted changes.** These are this session's edits to `scripts/detection_testing.py`, `scripts/pd_vs_distance.py`, `detection_classes.py` and `detection_tests.py`, plus the `MDN.joblib` → `MLP.joblib` replacement. `spec.json` lists them and records `changed_sha256`. `branch_rate.joblib` and `MLP.joblib` are untracked files.

## Review notes

_Reviewer notes go here._
