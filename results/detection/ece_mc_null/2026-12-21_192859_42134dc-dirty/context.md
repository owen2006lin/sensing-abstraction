---
suite: detection
test: ece_mc_null
script: scripts/detection_testing.py
status: verified
author: claude-opus-5-5
written: 2026-12-21T19:23:13
reviewed: 2026-12-21T19:24:12
source: src/evaluation/contexts/detection/ece_mc_null.md
source_sha256: 083ffa6509092278e7ec84042438279c40f3f7f67674e43d4487f55d159cdc25
---

# detection / ece_mc_null

## What

This test measures how well calibrated each model's per-target detection probabilities P(detected) are on held-out scenes. The measure is the expected calibration error (ECE): the average gap, over bins of predictions, between the mean predicted probability and the observed detection rate. It compares three models: the constant baseline (the paper's per-branch training rates), the MLP baseline B4, and the production `FullClassifier` ("Ours"). Each is scored on three branches:
- **non-mutual:** targets predicted by the independent classifier
- **mutual:** pair targets, using marginals of the 4-class pair model
- **pooled:** both together

A Monte Carlo null gives each ECE a p-value. The null asks whether an ECE this large could arise from finite-sample noise if the model's probabilities were exactly right.

Calibration matters for the simulator because the abstraction samples detections from these probabilities. A model that says 0.95 where targets are detected 90% of the time will simulate too many detections in that regime, even if it ranks targets well (AUROC) and scores a decent Brier.

## How

`scripts/detection_testing.py --tests ece` calls `run_ece`, which calls `ece_models(full_classifier, inf_df, y_val, models, n_bins = 15, n_sims = N_NULL_SIMS, seed = NULL_SEED)` from `src/evaluation/suites/detection_tests.py` (`N_NULL_SIMS = 1000`, `NULL_SEED = 42`). It saves the record and writes the loose `ece_null.csv`. When the Brier test runs in the same call, it also writes `detection_table.csv`, which joins the two.

1. **Data and split.**
   - `load_class(path = DETECTION_CACHE_PATH)` reads `data/feature_cache_extreme/full_class_features.csv`, with one row per target. This is the cache with the agreed encoding of isolated targets (no neighbour in the drop): their `nn_norm_range_sep` and `nn_norm_ang_sep` are 1000.0, "infinitely far", with no nulls and no missing-value flag (see `detection/combined_extreme`).
   - `group_split(..., test_size = 0.2, random_state = 42)` is a `GroupShuffleSplit` grouped by a polars hash of (`scenario_id`, `drop_id`).
   - Every model was trained on the 80% side. All metrics use the 20% side (`inf_df`, `y_val`).
   - The paper states 9,914 test targets: 4,146 non-mutual and 2,884 mutual pairs (5,768 mutual targets). `spec.json` must confirm these counts.
2. **Models** (`cached_models`). These are the same three as in `detection/brier`, each in `(indep_preds, pair_preds)` form:
   - **constant**: a `BranchRateClassifier` loaded from `src/evaluation/baselines/models/extreme/branch_rate.joblib`, the paper's Table III "Constant". It ignores every feature. It predicts the training detection rate of non-mutual targets for every non-mutual target, and the training frequencies of the 4 pair outcomes for every mutual pair (`branch_preds`). Its pair joint therefore keeps the training correlation between the two targets. Both were fit on the inner group split of the training side, the same 32,198 rows the MLP was fit on.
   - **mlp** (B4): `MLP` from `src/evaluation/baselines/models/extreme/MLP.joblib`, using the 21 `IndepFeature` columns only, with no missing-value flags.
   - The MLP is mapped onto branches by `to_branch_preds`, with its pair joint the product of the marginals.
   - **full classifier**: `models/extreme/full_classifier.joblib`, an independent LightGBM model for non-mutual targets and a 4-class LightGBM pair model for mutual pairs.
3. **Per-target probabilities and branches.** `build_eval` gives each target row its marginal P(detected), `p_point` (for pairs: P(a) = p₂ + p₃, P(b) = p₁ + p₃), and the mutual mask. A target is mutual if its group over (`scenario_id`, `drop_id`, `nn_norm_range_sep`) has size 2 (`indep_mutual_split`).
4. **ECE** (`ece(preds, labels, n_bins = 15)`), computed separately on each branch:
   - sort the predictions, cut them into 15 equal-mass bins by position (`np.linspace(0, n, 16)`, rounded)
   - sum over bins of (bin size / n) × |mean p − mean y|
   - tied predictions are not merged, so ties can fall into different bins
5. **MC null** (`mc_null_ece_branches`).
   - The null hypothesis is that the model is the true data-generating process.
   - For each of the 1000 simulations, `sample_detected` draws a full label set from the model's own samplers (`FullClassifier.sample` + `reassemble`, `default_rng(42)`): Bernoulli draws for non-mutual targets and 4-class categorical draws for pairs. For the MLP, the pair draws come from its independent product; for the constant, from its training pair-outcome frequencies.
   - Each simulation scores the ECE of the model's fixed probabilities against the simulated labels, on every branch, using the same label set for all branches.
   - The p-value is one-sided: p = (1 + #{null ECE ≥ observed ECE}) / (1 + 1000), with floor 1/1001 ≈ 0.0010.
   - `detection/brier` runs its MC null with the same number of simulations, seed and sampler calls, so the two nulls are computed on the same simulated label sets.
6. **What is stored.** For each model and branch:
   - the table `ece_null` with the ECE, the null mean, the null 95th percentile and p
   - headline numbers `ece`, `ece_null_95` and `ece_p_value`
   - one figure per model and branch (`ece_null_<model>_<branch>`): the null histogram, with the observed ECE marked

   There is no bootstrap and no CI on the ECE. There is no ECE for the pair joint.

## Expectation

**Effect size is the ECE itself, in probability units.** For example, an ECE of 0.01 means predictions are off from the observed rate by about 1 percentage point on average over bins. Read it against what matters for the simulator, and compare it across models on the same branch.

**A good model** has a small ECE on every branch, and its p-value is not small. That is, its ECE is within the range the null produces. Its ECE on mutual should not be much worse than on non-mutual. A large mutual ECE would mean the pair model's marginals are biased, which the simulator would carry into every pair it samples.

**A bad model** has an ECE on some branch well beyond the null's range. The histogram shows how far beyond.

**Constant.** By the triangle inequality, its ECE on a branch is at least |its training rate for that branch − the branch's test detection rate|. On pooled it has two values, so the bound is set by both gaps. Expect a rejection on any branch whose test rate differs from its training rate. The tie problem below can make its ECE much larger than this bound.

**Ours vs MLP.** The full classifier should have an ECE no larger than the MLP's on each branch. Pay most attention to the mutual branch, where the two models differ in structure. If the MLP is better calibrated there, the pair model's marginals are the weak point.

**Pooled can hide errors.** If one branch is over-predicted and the other under-predicted, the errors can partly cancel inside pooled bins. A small pooled ECE with larger branch ECEs is not a sign of a good model.

**Significance.** With 4,146–9,914 targets per branch, the null's spread is narrow. Even a modest, practically harmless miscalibration can push p to its floor of 0.0010. A p-value at the floor on several cells is likely and is not by itself a verdict. The ECE value decides whether the miscalibration matters.

**Relation to the Brier MC null.** ECE measures average bias within bins. It cannot see over- or underconfidence that cancels inside a bin. The Brier null in `detection/brier` is sensitive to sharpness but averages over all targets. If a model rejects one test and not the other, that says which kind of miscalibration it has.

**Against the previous run.** The retrain uses the same code paths, feature cache, splits and seeds as the previous run (`2026-12-19_232758_9ea1730-dirty`), and the check refit reproduced the detection model and both baselines exactly. So every number should match that run, exactly or to within fit noise (about 1e-4: `load_class` builds its column list from a `set`, so column order, and with it a LightGBM fit, can differ between processes). A larger difference means the retrained files differ from the checked refit, or the cache or split changed. Trace it before reading anything else.

## Caveats

- **Finite-sample ECE is positive even for a calibrated model,** and the noise part is larger on smaller branches. Raw ECE values therefore partly reflect branch size: 4,146 non-mutual targets, 5,768 mutual, 9,914 pooled. The p-value accounts for this; the ECE value does not. Comparing models on the same branch is fair, but comparing branches with each other is only rough.
- **Ties are not merged in `ece`.** The constant baseline gives every target on a branch the same probability, so its 15 bins are arbitrary but fixed chunks of identical predictions (in the argsort order of the ties). Its ECE then also contains label variation between those chunks, not just the gap between its rate and the branch rate. The null uses the same chunks in every draw, so its p-value is still valid. The learned models produce far fewer ties.
- **The mutual branch uses marginals only.** ECE on mutual cannot see whether the pair joint, i.e. the coupling between the two targets, is right. A model that treats pairs as independent can have a perfect marginal ECE.
- **No CI, no scene-to-scene variation.** The ECE is a single value on the test set. The p-value tests label noise under the model, not variation across scenes or scenarios. The test side spans only 5 scenarios.
- **Null assumptions.** The null assumes targets are independent given their probabilities, which is the simulator's own assumption. Correlation within a drop beyond what the pair model captures would make the null too narrow and the p-values too small. For the MLP, the null draws pairs from its independent product; for the constant, from its training pair-outcome frequencies.
- **p floor** is 1/1001 ≈ 0.0010.
- **Split reproducibility.** The held-out set is rebuilt at evaluation time from a polars hash of (`scenario_id`, `drop_id`). A different polars version or feature cache from training time could change the split and leak training scenes into the test side. `models/extreme/train_manifest.json` records both. `data.md` should confirm the run matches.
- **Model provenance (retrained).** Every model here is retrained by `uv run python -m scripts.train` (all model groups, on the `retrain-extreme` branch). It writes each file to its path in `src/model_paths.py`, with a `train_manifest.json` next to it recording the commit, environment, split settings and feature-file sha256.
  - `models/extreme/full_classifier.joblib` comes from its `detection` group: CPU, deterministic, early stopping on a group split inside the training side.
  - `src/evaluation/baselines/models/extreme/MLP.joblib` and `branch_rate.joblib` come from its `baselines` group, `fit_detection_baselines` in `src/evaluation/baselines/training.py`: `baseline_labels`, then the inner group split of the training side (32,198 of 40,085 rows). The MLP uses sklearn's ungrouped 10% early stopping and ignores the 7,887 inner-split rows passed in as `X_val`. The constant is fit on the same 32,198 rows. The cache has no nulls, so the MLP's imputer adds no flags and it has 21 inputs.
  - These are the recipes that produced the earlier files, moved out of `detection_tests.py`. On 2026-12-21, before the retrain, the new code refit all three into a scratch folder, and their predictions matched the earlier files exactly (largest difference 0.0 on every row).
  - Check every file's sha256 in `spec.json` against its manifest.

- **Nearest-neighbour encoding (for the run details and appendix only, not the current write-up).** The idea originally settled on fills a missing nearest neighbour with extreme values, so isolated targets are treated as the most separated. The original tests of 2026-12-19 used a cache where these values were null, and the MLP filled them with the mean plus a flag, which was incorrect. The MLP performed better that way, but that is not the agreed design and isn't physically consistent. This test uses the agreed encoding, which settles the question. Exploring the other direction is future work, not now.

## Review notes

_Reviewer notes go here._
