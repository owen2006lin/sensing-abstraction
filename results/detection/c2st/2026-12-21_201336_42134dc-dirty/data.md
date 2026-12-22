---
run_id: 2026-12-21_201336_42134dc-dirty
status: draft
author: claude-opus-5-5
written: 2026-12-21T20:18:41
reviewed: 
---

# Data and split

## Dataset

The loader is `load_class(path = DETECTION_CACHE_PATH)` in `src/data/load.py`, which now resolves to `data/feature_cache_extreme/`. It reads `data/feature_cache_extreme/full_class_features.csv`, sha256 `311fca8c…1fbbe` (`spec.json` extra.feature_file). This is the same file hash `models/extreme/train_manifest.json` records for training this run's full classifier, and the same file the other detection records of this retrain used.

**The cache.** It is the agreed encoding of the nearest-neighbour features. Isolated targets (no neighbour in the drop) get `nn_norm_range_sep` = `nn_norm_ang_sep` = 1000.0, i.e. "infinitely far", with no nulls and no missing-value flag. The cache comparison with the earlier null cache (same rows, same order, exactly 20,000 cells null → 1000.0) is recorded in `detection/combined_extreme`, not in this run.

One row is one target in one drop. The keys are `scenario_id`, `drop_id`, `target_id`, and the label is `detected` (0/1). A target is **mutual** if its group over (`scenario_id`, `drop_id`, `nn_norm_range_sep`) has exactly 2 rows; otherwise it is **non-mutual**. An isolated target is alone in its drop, so it stays non-mutual with the fill. Mutual targets are simulated as pairs.

**C2ST rows.** Each test target gives one real and one simulated row with 23 inputs (`spec.json` settings.features): the 21 `IndepFeature` columns (with the fill), `detected`, and `nn_detected` (the partner's outcome, null for non-mutual targets). That makes 19,828 rows per discriminator fit. Each target appears once: pairs are not duplicated.

## Split

`group_split(tags, labels, features, return_tags = True)` is a single `GroupShuffleSplit` with `test_size = 0.2`, `random_state = 42` (`spec.json` extra.split). The keys and row order are the same as in the old cache, so this is the same split as every earlier detection run.

- **Train side (40,085 rows).** Used only to fit the models, before this run.
  - The full classifier was trained by `uv run python -m scripts.train` (its `detection` group, 2026-12-21 at commit `42134dc`) on a second group split of this side: 32,198 fit rows and 7,887 early-stopping rows (`models/extreme/train_manifest.json`).
  - The MLP and the constant were fit by the same command's `baselines` group (`fit_detection_baselines` in `src/evaluation/baselines/training.py`) on the 32,198-row part of the inner group split (`src/evaluation/baselines/models/extreme/train_manifest.json`).
- **Test side (9,914 rows).** Every simulated draw and discriminator row comes from these rows only.

**Inside the test side:** `GroupKFold(n_splits = 5)` by (`scenario_id`, `drop_id`) for every discriminator, with a target's real and simulated rows always in the same fold. 50 null fits per model. There is no bootstrap.

## Groups and seeds

- **Split groups:** a polars hash of the struct (`scenario_id`, `drop_id`). This run used polars 1.44.1, the same version as `models/extreme/train_manifest.json`.
- **Split seed:** `random_state = 42`, for both the test split and the inner split.
- **Model training seeds:** LightGBM `seed = 42` for both full-classifier parts, `deterministic = true`, CPU. MLP `random_state = 42`. The constant has no randomness.
- **C2ST:** `default_rng(42)` restarts for each model. LightGBM `seed = 42`, 200 rounds, 6 threads, CPU, without `deterministic = true`. `GroupKFold` has no seed. One-sided p over 50 null fits, floor 1/51.

## Scenario breakdown

From `spec.json` data:

| | train | test |
|---|---|---|
| rows (targets) | 40,085 | 9,914 |
| scenarios | 5 | 5 |
| drops | 18,266 | 4,567 |
| drops with 1 / 2 / 3 / 4 / 5 targets | 7,965 / 3,984 / 2,705 / 2,023 / 1,589 | 2,035 / 1,016 / 628 / 477 / 411 |

All 5 scenarios appear on both sides, so the split holds out drops, not scenarios. The 2,035 single-target test drops hold the 2,035 isolated test targets that carry the fill: 49% of the 4,146 non-mutual targets.

Test branches (`spec.json` data.test):

| | targets | pairs | detection rate |
|---|---|---|---|
| non-mutual | 4,146 | – | 0.9313 |
| mutual | 5,768 | 2,884 | 0.8776 |
| pooled | 9,914 | – | 0.9000 |

## Models

All three were refit on 2026-12-21 by `uv run python -m scripts.train` from the extreme-fill cache, with the test side held out. The manifests record the feature file's sha256 (`311fca8c…1fbbe`, matching this run), the commit and the split, but not the model files' own sha256. So I checked each sha256 below against the file on disk after the run (all match) and its modification time against the manifest's training time (2026-12-21T19:26:14).

- **constant:** `BranchRateClassifier` from `src/evaluation/baselines/models/extreme/branch_rate.joblib`, sha256 `d3edfe10…2f3f`, modified 2026-12-21T19:25:55. The refit wrote a byte-identical file: the sha256 is the same as the previous run's and git shows no change. The paper's Constant: it predicts the non-mutual training rate 0.9245 for every non-mutual target and the pair-outcome frequencies [0.0070, 0.1097, 0.1097, 0.7737] for every mutual pair (marginal 0.8833).
- **mlp (B4):** `MLP` from `src/evaluation/baselines/models/extreme/MLP.joblib`, sha256 `b52018fe…5d5799`, modified 2026-12-21T19:25:55, also byte-identical to the previous file. sklearn `MLPClassifier` (64, 64), tanh, adam, behind a mean imputer and a standard scaler. The cache has no nulls, so the imputer adds no flags: `n_features_in_` 21 at every step. sklearn's early stopping uses a random, ungrouped 10% of the fit rows. Pairs are simulated from the product of the two marginals.
- **full classifier (ours):** `FullClassifier` from `models/extreme/full_classifier.joblib`, sha256 `3f6b34ab…c04f`, modified 2026-12-21T19:25:16. Independent LightGBM part: best_iteration 99. 4-class pair part: best_iteration 174, 696 trees. The sha256 differs from the previous file (`42dae818…78abba`), but both boosters' model strings are identical to the previous file's, tree for tree (checked outside this record). The only difference is a `drop_features` attribute that the current `FullClassifier` code stores in the pickle.

## Notes

- **This run reproduces the previous run (`2026-12-19_233047_9ea1730-dirty`) exactly.** Its `results.json` is identical to that run's at full precision (compared after the run, outside this record). The split, data hash and seeds are the same, and the retrained models make the same predictions.
- **The spec matches `detection/brier` 2026-12-21_192803_42134dc-dirty and `detection/ece_mc_null` 2026-12-21_192859_42134dc-dirty:** the same feature-file sha256, the same three model files and hashes, and the same split counts.
- **The run came from a working tree with uncommitted changes**, but only in model files and records. The code is commit `42134dc`. `spec.json` environment.git lists the retrained model files and manifests (`models/extreme/…`, `models/position_model.joblib`, `src/evaluation/baselines/models/quantile.joblib`) and the `LATEST` pointers of records saved earlier in the same session. No source file is listed.
- **The manifests don't record the model files' sha256.** The context asked for the spec hashes to be checked against the manifests. That isn't possible as written, so I checked them against the files on disk and the training time instead (see Models).
