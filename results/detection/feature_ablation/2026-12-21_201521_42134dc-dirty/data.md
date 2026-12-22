---
run_id: 2026-12-21_201521_42134dc-dirty
status: draft
author: claude-opus-5-5
written: 2026-12-21T20:18:42
reviewed: 
---

# Data and split

## Dataset

The loader is `load_class(path = "data/feature_cache_extreme/")`, called by `load_test_split` in `scripts/detection_testing.py`. It reads `data/feature_cache_extreme/full_class_features.csv`, sha256 `311fca8c…1fbbe` (`spec.json` extra.feature_file). This is the extreme-fill cache: isolated targets have `nn_norm_range_sep` = `nn_norm_ang_sep` = 1000.0. Every model in this run was trained on it.

One row is one target in one drop. The keys are `scenario_id`, `drop_id`, `target_id`, and the label is `detected` (0/1). A target is mutual if its group over (`scenario_id`, `drop_id`, `nn_norm_range_sep`) has exactly 2 rows (`indep_mutual_split`). Mutual targets are scored per target and also as pairs (joint Brier). Branch matching reads `nn_norm_range_sep` from the data, not from the model inputs, so every model sees the same branches, including those trained without that feature.

## Split

`group_split(tags, labels, features, return_tags = True)` is a single `GroupShuffleSplit` with `test_size = 0.2`, `random_state = 42` (`spec.json` extra.split).

- **Train side (40,085 rows).** Used only for training, before this run. Each `FullClassifier`, the full one and the three ablations, was refit on 2026-12-21 by `uv run python -m scripts.train` (its `detection` and `ablations` groups; the ablations replay the recipes in `src/model_paths.py`). That script splits the train side again by group into fit and early-stopping parts, with the same seeds for every model. Each model folder has a `train_manifest.json`. The constant was fit by the same command's `baselines` group on the first part of the inner group split.
- **Test side (9,914 rows).** Every metric and bootstrap resample comes from these rows.

**Inside the test:** 1000 scene-bootstrap resamples, the same resamples for every model. The CIs on scores and BSS, and the paired deltas against the full classifier, are all computed on these resamples.

## Groups and seeds

- **Split groups:** a polars hash of the struct (`scenario_id`, `drop_id`). This run used polars 1.44.1, the same version as `models/extreme/train_manifest.json`.
- **Split seed:** `random_state = 42`, for the test split and the inner fit / early-stopping split.
- **Model training:**
  - LightGBM `seed = 42`, `deterministic = true`, CPU, for both parts of every `FullClassifier`.
  - The constant has no randomness.
- **Scene bootstrap:** `default_rng(42)` (`settings.bootstrap_seed`), groups (`scenario_id`, `drop_id`). `score_models` and `paired_deltas` each restart it, so resample i picks the same scenes for every model.

## Scenario breakdown

From `spec.json` data:

| | train | test |
|---|---|---|
| rows (targets) | 40,085 | 9,914 |
| scenarios | 5 | 5 |
| drops | 18,266 | 4,567 |
| drops with 1 target | 7,965 | 2,035 |
| drops with 2 targets | 3,984 | 1,016 |
| drops with 3 targets | 2,705 | 628 |
| drops with 4 targets | 2,023 | 477 |
| drops with 5 targets | 1,589 | 411 |

On the test side:
- **Targets by branch:** 4,146 non-mutual and 5,768 mutual, which form 2,884 mutual pairs.
- **Detection rate:** 0.9313 non-mutual, 0.8776 mutual, 0.9000 pooled.

These are the same counts as `detection/pair_dependence` 2026-12-21_201347_42134dc-dirty and the context.

## Models

All five were refit on 2026-12-21 on the train side only, so the test rows are held out from every model. The sha256 values and best iterations below are from `spec.json`. I checked each sha256 against the file on disk after the run (all match).

| model | file | sha256 | independent / pair inputs | early-stopping metric (independent) | best iteration (independent / pair) |
|---|---|---|---|---|---|
| constant | `src/evaluation/baselines/models/extreme/branch_rate.joblib` | `d3edfe10…2f3f` | none (per-branch training rates) | n/a | n/a |
| full classifier | `models/extreme/full_classifier.joblib` | `3f6b34ab…c04f` | 21 / 39 | auc, average_precision | 99 / 174 |
| no snr channel | `models/extreme/no_snr_channel/full_classifier.joblib` | `b246e144…f66e` | 12 / 21 | auc, average_precision | 255 / 317 |
| no nn distance | `models/extreme/no_nn_distance/full_classifier.joblib` | `159b487a…5997` | 19 / 37 | auc, average_precision | 86 / 279 |
| snr channel only | `models/extreme/snr_channel_only/full_classifier.joblib` | `a0bf103f…da27` | 9 / 18 | binary_logloss | 149 / 134 |

- The best iterations are the same as the previous run's for every model. The constant's file is byte-identical to the previous one. The four `FullClassifier` files have new sha256 values (previously `42dae818…`, `c812b7d0…`, `d42cac7e…`, `fead35a9…`).
- The ablations' input counts come from the computed notes. Their recipes are in `spec.json` settings.recipes, and each model's dropped features are in its `settings.drop_features`.
- All pair models stop on `multi_logloss`.
- The constant is the BSS reference. The full classifier is the reference for the deltas.

## Notes

- **This run reproduces the previous run (`2026-12-20_000721_9ea1730-dirty`) exactly.** Its `results.json` is identical to that run's at full precision (compared after the run, outside this record). The split, data hash and seeds are the same, and the retrained models make the same predictions. The context had expected agreement only to about 1e-4, because `load_class` builds its column list from a `set`; this time all five models came out the same.
- **The run came from a working tree with uncommitted changes**, but only in model files and records. The code is commit `42134dc`. `spec.json` environment.git lists the retrained model files and manifests (`models/extreme/…`, `models/position_model.joblib`, `src/evaluation/baselines/models/quantile.joblib`) and the `LATEST` pointers of records saved earlier in the same session. No source file is listed.
- **The manifests don't record the model files' sha256.** The context asked for the spec hashes to be checked against the manifests. That isn't possible as written, so I checked them against the files on disk and the training time instead (see Models).
