---
run_id: 2026-12-19_224802_9ea1730-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-19T22:49:30
reviewed: 2026-12-19T23:19:40
---

# Data and split

## Dataset

The loader is `load_class()` in `src/data/load.py`. It reads `data/feature_cache/full_class_features.csv`, sha256 `89d2f253…8fd5` (`spec.json` extra.feature_file). This is the same file hash `models/train_manifest.json` records for training the full classifier.

One row is one target in one drop. The keys are `scenario_id`, `drop_id`, `target_id`. The label is `detected` (0/1), which comes from whether the ISAC error row has a position error.

Each target is assigned to a branch at evaluation time. It is **mutual** if its group over (`scenario_id`, `drop_id`, `nn_norm_range_sep`) has exactly 2 rows. Otherwise it is **non-mutual**. Mutual targets are also scored and simulated as pairs, one 4-class outcome per pair.

**The rows this run changes.** `nn_norm_range_sep` and `nn_norm_ang_sep` are null for targets with no neighbour, which are the single-target drops. Each part reads them as follows:
- **The MLP** fills these nulls with its stored `fill_values` (below) before scaling.
- **The full classifier and the C2ST discriminator** (both LightGBM) read the nulls as they are.
- **The constant** reads no features.

Every test target with a null separation is alone in its drop, so all of them are on the non-mutual branch.

**C2ST rows.** Each test target gives one real and one simulated row, with 23 inputs (`settings.c2st.features`): the 21 `IndepFeature` columns, `detected`, and `nn_detected` (the partner's outcome, null for non-mutual). That makes 19,828 rows per discriminator fit.

## Split

`group_split(tags, labels, features, return_tags = True)` is a single `GroupShuffleSplit` with `test_size = 0.2`, `random_state = 42` (`spec.json` extra.split). These are the defaults `TEST_SIZE` / `SPLIT_SEED` that the saved models were trained with.

- **Train side (40,085 rows).** Used only to train the models, before this run.
  - The full classifier was trained on a second group split of this side: fit part plus early-stopping part (`scripts/train.py`).
  - The MLP and the constant were fit on the first part of the same inner group split. The MLP's fill values are maxima over those rows.
- **Test side (9,914 rows).** Every metric, bootstrap resample, simulated label set and C2ST row in this run comes from these rows only.

**Resampling and folds inside the test:**
- **Brier:** 1000 scene-bootstrap resamples (`settings.brier.n_boot`), whole scenes with replacement.
- **Brier and ECE nulls:** 1000 simulated label sets each (`settings.brier.n_null_sims`, `settings.ece.n_null_sims`).
- **C2ST:** every discriminator uses `GroupKFold(n_splits = 5)` over the test rows, grouped by scene (`settings.c2st.n_folds`, `settings.c2st.fold_groups`). A target's real and simulated rows always share a fold. 50 null fits per model (`settings.c2st.n_null`).

## Groups and seeds

- **Split groups:** a polars hash of the struct (`scenario_id`, `drop_id`), so whole drops go to one side. This run used polars 1.44.1, the same version recorded in `models/train_manifest.json` for training.
- **Split seed:** `random_state = 42`.
- **Model training seeds:**
  - LightGBM `seed = 42` for both full-classifier parts, `deterministic = true`, CPU.
  - MLP `random_state = 42`.
  - The constant has no randomness.
- **Scene bootstrap:** `default_rng(42)` (`settings.brier.bootstrap_seed`), with the same resamples for every model. Groups are (`scenario_id`, `drop_id`).
- **MC nulls:** `default_rng(42)` (`settings.brier.null_seed`, `settings.ece.null_seed`), with the same sampler calls for both, so the Brier and ECE nulls use identical simulated label sets.
- **C2ST:**
  - `default_rng(42)` restarts for each model (`settings.c2st.seed`). The first draw goes to the real-vs-simulated fit, then two draws to each null fit.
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

The test side holds 4,567 of 22,833 drops, which is 20.0%. All 5 scenarios appear on both sides, so the split holds out drops, not scenarios. The 2,035 single-target test drops hold the 2,035 test targets with null separations: 49% of the 4,146 non-mutual targets and 21% of all 9,914.

Test branches (`spec.json` data.test):

| | targets | pairs | detection rate |
|---|---|---|---|
| non-mutual | 4,146 | – | 0.9313 |
| mutual | 5,768 | 2,884 | 0.8776 |
| pooled | 9,914 | – | 0.9000 |

These match the paper's stated 9,914 test targets, 4,146 non-mutual targets and 2,884 mutual pairs.

## Models

- **constant:** `BranchRateClassifier` from `src/evaluation/baselines/models/branch_rate.joblib`, sha256 `d3edfe10…2f3f`, modified 2026-12-19T22:18:19.
  - It predicts the fitted non-mutual rate of 0.9245 for every non-mutual target.
  - Every mutual pair gets the pair-outcome frequencies [0.0070, 0.1097, 0.1097, 0.7737], so each target's marginal is 0.8833.
  - It was fit on the inner split of the train side. The test side is held out.
  - It is the same file as in `detection/c2st` run 2026-12-19_222815.
- **mlp:** `MLP` from `src/evaluation/baselines/models/MLP_maxfill.joblib`, sha256 `151211fb…7551671`, modified 2026-12-19T22:38:34.
  - `settings.max_fill_cols` = [`nn_norm_range_sep`, `nn_norm_ang_sep`], with `fitted.fill_values` 534.78 and 10.21, the maxima over its fit rows.
  - sklearn `MLPClassifier` (64, 64), tanh, adam, behind a mean imputer, which finds no nulls left and adds no flags, and a standard scaler. 21 inputs (`n_features_in_` 21).
  - Fit on 2026-12-19 on the inner split of the train side, with sklearn's early stopping on a random, ungrouped 10% of those rows.
  - Pairs are simulated from the product of the two marginals.
  - The test side is held out.
  - It replaces `MLP.joblib` (sha256 `3aded44c…ec31`, 23 inputs), which the separate tests used.
- **full classifier (ours):** `FullClassifier` from `models/full_classifier.joblib`, sha256 `fae93567…80e2`, modified 2026-12-19T20:34:14.
  - Independent LightGBM binary model for non-mutual targets (best_iteration 75).
  - LightGBM 4-class pair model for mutual pairs (best_iteration 174; 696 trees).
  - Trained by `scripts/train.py` on the fit part of the train side, with early stopping on the rest of the train side.
  - The test side is held out.
  - It is the same file as in all three separate tests' latest runs.

## Notes

- **Inner split sizes aren't recorded.** `spec.json` doesn't record the inner-split sizes for the MLP and the constant. When they were fit, they printed 32,198 fit rows, but that comes from console output, not this run's files. The full classifier's split counts are in `models/train_manifest.json`.
- **The MLP's epoch count isn't recorded.** `spec.json` doesn't record the number of epochs or the early-stopping score for the MLP. The fit printed 33 epochs (console output, not this run's files).
- **No scene-level resampling outside the Brier bootstrap.** ECE and C2ST have no CI. The test side holds only 5 scenarios, all of which also appear on the train side.
- **The run came from a working tree with uncommitted changes.** These are this session's edits to `scripts/detection_testing.py`, `scripts/pd_vs_distance.py`, `detection_classes.py`, `detection_tests.py` and `registry.py`, plus the `MDN.joblib` → `MLP.joblib` replacement. `spec.json` lists them and records `changed_sha256`. `branch_rate.joblib`, `MLP.joblib` and `MLP_maxfill.joblib` are untracked files.

## Review notes

_Reviewer notes go here._
