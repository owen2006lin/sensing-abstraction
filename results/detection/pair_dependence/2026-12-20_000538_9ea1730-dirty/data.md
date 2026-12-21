---
run_id: 2026-12-20_000538_9ea1730-dirty
status: draft
author: claude-opus-5-5
written: 2026-12-20T00:09:35
reviewed: 
---

# Data and split

## Dataset

The loader is `load_class(path = "data/feature_cache_extreme/")`, called by `load_test_split` in `scripts/detection_testing.py`. It reads `data/feature_cache_extreme/full_class_features.csv`, sha256 `311fca8c…1fbbe` (`spec.json` extra.feature_file). This is the extreme-fill cache: isolated targets have `nn_norm_range_sep` = `nn_norm_ang_sep` = 1000.0. It is the same file hash that `models/extreme/train_manifest.json` records for training the full classifier.

One row of the file is one target in one drop. The keys are `scenario_id`, `drop_id`, `target_id`, and the label is `detected` (0/1). **This test scores mutual pairs only.** A target is mutual if its group over (`scenario_id`, `drop_id`, `nn_norm_range_sep`) has exactly 2 rows (`indep_mutual_split`). So the unit of every metric is one pair, with a 4-class outcome (neither, only b, only a, both), and target a is the one with the smaller `target_id`. `build_eval` maps each target row onto its pair and slot through `branch_codes`. Non-mutual targets enter only through the split and the scene ids.

Each pair's separation (`nn_norm_range_sep`, `nn_norm_ang_sep`) is read from its target a's row (`pair_covariate`).

## Split

`group_split(tags, labels, features, return_tags = True)` is a single `GroupShuffleSplit` with `test_size = 0.2`, `random_state = 42` (`spec.json` extra.split).

- **Train side (40,085 rows).** Used only to train the models, before this run:
  - The full classifier was trained on a second group split of this side, into fit and early-stopping parts (`models/extreme/train_manifest.json`).
  - The MLP and the constant were fit by `fit_detection_baselines` on the first part of the inner group split.
- **Test side (9,914 rows, 2,884 mutual pairs).** Every metric, bootstrap resample and simulated label set comes from these rows.

**Inside the test:**
- **Scene bootstrap:** 1000 resamples of whole scenes with replacement, the same resamples for every model and every slice.
- **Quartiles:** pairs are split into quartiles of each separation column. The edges come from the 2,884 test pairs (`np.quantile`) and stay fixed across resamples. The edges are in the computed notes. Every quartile has 721 pairs.
- **Simulated correlation:** 200 outcome draws per pair, from the Ours joint and from the independent-pairs joint.

## Groups and seeds

- **Split groups:** a polars hash of the struct (`scenario_id`, `drop_id`). This run used polars 1.44.1, the same version as `models/extreme/train_manifest.json`.
- **Split seed:** `random_state = 42`, for the test split and the inner split used in training.
- **Model training seeds:**
  - LightGBM `seed = 42`, `deterministic = true`, CPU, for both full-classifier parts.
  - MLP `random_state = 42`.
  - The constant has no randomness.
- **Scene bootstrap:** `default_rng(42)` (`settings.bootstrap_seed`), groups (`scenario_id`, `drop_id`).
- **Simulated correlation:** `default_rng(43)` (`settings.rho_sim_seed`), 200 draws per joint (`settings.n_rho_sims`). The Ours draws come first, then the independent-pairs draws, from the same generator.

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
- **Targets by branch:** 4,146 non-mutual and 5,768 mutual, which form 2,884 mutual pairs. The pair count matches the context and the earlier detection runs.
- **Detection rate:** 0.9313 non-mutual, 0.8776 mutual, 0.9000 pooled.

## Models

Each model is scored by its 4-class joint on the 2,884 test pairs. Every model file was fit on the train side only, so the test pairs are held out from all of them.

- **constant:** `BranchRateClassifier`, `src/evaluation/baselines/models/extreme/branch_rate.joblib`, sha256 `d3edfe10…2f3f`. It gives every pair the training outcome frequencies [0.0070, 0.1097, 0.1097, 0.7737].
- **mlp** (B4): `src/evaluation/baselines/models/extreme/MLP.joblib`, sha256 `b52018fe…5799`. Its joint is the product of its per-target marginals (`to_branch_preds`).
- **full classifier** (Ours): `models/extreme/full_classifier.joblib`, sha256 `42dae818…78abba`. Best iteration 99 for the independent part and 174 for the pair part. The pair model gives the joint directly.
- **full classifier (independent pairs):** no file. It is derived in the run from Ours' pair joint as p_a · p_b of its own marginals (`independent_pairs`, `spec.json` extra.derived_models). Its per-target probabilities equal Ours'.

All three sha256 values match the ones in the context.

## Notes

Nothing in `spec.json` disagrees with the code or the context.

The run is from a working tree with uncommitted changes (`spec.json` environment.git). These include `src/components/detection.py`, the `FullClassifier.indep_feature_names` / `pair_feature_names` change made with this test. The full classifier pickle predates that change. With no `drop_features` it selects the same columns in the same order, so its predictions are unaffected.
