---
run_id: 2026-12-19_212853_9ea1730-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-19T21:33:12
reviewed: 2026-12-19T22:34:15
---

# Data and split

## Dataset

The loader is `load_class()` in `src/data/load.py`. It reads `data/feature_cache/full_class_features.csv`, sha256 `89d2f253…8fd5` (`spec.json` extra.feature_file). This is the same file hash `models/train_manifest.json` records for training the full classifier.

One row is one target in one drop. The keys are `scenario_id`, `drop_id`, `target_id`. The label is `detected` (0/1), which comes from whether the ISAC error row has a position error. The features are the union of the `IndepFeature` and `PairFeature` columns.

Each target is assigned to a branch at evaluation time. It is **mutual** if its group over (`scenario_id`, `drop_id`, `nn_norm_range_sep`) has exactly 2 rows, i.e. it and its nearest neighbour are each other's nearest neighbour. Otherwise it is **non-mutual**. Mutual targets are also scored as pairs (one row per pair, a 4-class outcome).

## Split

`group_split(tags, labels, features, return_tags = True)` is a single `GroupShuffleSplit` with `test_size = 0.2`, `random_state = 42` (`spec.json` extra.split). These are the defaults `TEST_SIZE` / `SPLIT_SEED` that the saved models were trained with.

- **Train side (40,085 rows).** Used only to train the models, before this run. Nothing from it is read at evaluation time.
  - The full classifier was trained on a second group split of this side: fit part plus early-stopping part (`scripts/train.py`).
  - The MLP was trained on the first part of a similar inner group split.
  - B1's rate is the mean over the whole train side.
- **Test side (9,914 rows).** Every metric and every null simulation in this run uses these rows only.

There are no folds inside the test. The resampling is the scene bootstrap (CIs) and the MC null simulation (p-values).

## Groups and seeds

- **Split groups:** a polars hash of the struct (`scenario_id`, `drop_id`), so whole drops go to one side. This run used polars 1.44.1, the same version recorded in `models/train_manifest.json` for training. So the hash and the split are the ones the models were trained against.
- **Split seed:** `random_state = 42`.
- **Bootstrap:** 1000 resamples of whole drops, with the same hashed (`scenario_id`, `drop_id`) groups. `default_rng(42)` (`settings.bootstrap_seed`). The same seed is used for every model, so resample i picks the same drops for each, which is what makes the BSS CIs paired. CIs are the 2.5% / 97.5% percentiles (`alpha = 0.05`).
- **Model training seeds** (recorded in the model params): LightGBM `seed = 42` for both full-classifier parts, `deterministic = true`, on CPU. The MLP's `random_state = 42`.
- **MC null Brier:** 1000 simulated label sets drawn from each model's own samplers, `default_rng(42)` (`settings.null_seed`). The draws are not grouped; each target is drawn independently given its probability, and each pair from its 4-class joint.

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

- **constant (B1):** `ConstantClassifier` from `src/evaluation/baselines/models/constant.joblib`, sha256 `f3c7a5b1…698c`, modified 2026-12-19T18:35:11.
  - Fitted rate 0.9013 (mean of `detected` over the train side), predicted for every test target.
  - Pairs are the product of the two marginals.
  - Its Gaussian error model is stored but unused here.
  - Trained on the train side only, so the test side is held out.
- **mlp (B4):** `MLP` from `src/evaluation/baselines/models/MLP.joblib`, sha256 `3aded44c…ec31`, modified 2026-12-19T21:01:01.
  - sklearn `MLPClassifier` (64, 64), tanh, adam, with a mean imputer (with missing-value indicator) and a standard scaler in front.
  - 21 `IndepFeature` inputs, which become 23 after the missing-value indicators.
  - Refit earlier on 2026-12-19 (the same file as the previous brier run, sha256 unchanged) on the first part of an inner group split of the train side. sklearn's early stopping uses a random, ungrouped 10% of those rows.
  - Pairs are the product of the two marginals.
  - The test side is held out.
- **full classifier (ours):** `FullClassifier` from `models/full_classifier.joblib`, sha256 `fae93567…80e2`, modified 2026-12-19T20:34:14.
  - Independent LightGBM binary model for non-mutual targets (best_iteration 75).
  - LightGBM 4-class pair model for mutual pairs (best_iteration 174; 696 trees = 174 × 4 classes).
  - Trained by `scripts/train.py` on the fit part of the train side, with early stopping on the rest of the train side.
  - The test side is held out.

## Notes

- **Inner split sizes aren't recorded.** `spec.json` doesn't record the inner-split sizes for the MLP or for the full classifier's fit / early-stopping parts. When the MLP was refit, it printed 32,198 fit rows and 7,887 inner-validation rows that `MLP.fit` ignores. Those numbers come from the refit's console output, not from this run's files. The full classifier's split counts are in `models/train_manifest.json`.
- **The bootstrap resamples drops, not scenarios.** There are only 5 scenarios, all present on both sides, so the CIs describe drop-to-drop variation within these five scenarios.
- **The run came from a working tree with uncommitted changes.** The changes are this session's edits to `scripts/detection_testing.py`, `scripts/pd_vs_distance.py`, `detection_classes.py` and `detection_tests.py`, plus the `MDN.joblib` → `MLP.joblib` replacement. `spec.json` lists them and records `changed_sha256`.
- **B1 predates both other models.** `constant.joblib` is older than the full classifier and the MLP. As a single training mean, its value doesn't depend on when it was fit.

## Review notes

_Reviewer notes go here._
