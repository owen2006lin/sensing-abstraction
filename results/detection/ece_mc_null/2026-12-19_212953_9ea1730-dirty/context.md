---
suite: detection
test: ece_mc_null
script: scripts/detection_testing.py
status: verified
author: claude-opus-5-5
written: 2026-12-19T21:26:12
reviewed: 2026-12-19T21:27:11
source: src/evaluation/contexts/detection/ece_mc_null.md
source_sha256: b84ca0d04455c5c5145263f6dc5e09c221821cba01059cdfa04284bf43ba54bd
---

# detection / ece_mc_null

## What

This test measures how well calibrated each model's per-target detection probabilities P(detected) are on held-out scenes. The measure is the expected calibration error (ECE): the average gap, over bins of predictions, between the mean predicted probability and the observed detection rate. It compares three models: the constant baseline B1, the MLP baseline B4, and the production `FullClassifier` ("Ours"). Each is scored on three branches:
- **non-mutual:** targets predicted by the independent classifier
- **mutual:** pair targets, using marginals of the 4-class pair model
- **pooled:** both together

A Monte Carlo null gives each ECE a p-value. The null asks whether an ECE this large could arise from finite-sample noise if the model's probabilities were exactly right.

Calibration matters for the simulator because the abstraction samples detections from these probabilities. A model that says 0.95 where targets are detected 90% of the time will simulate too many detections in that regime, even if it ranks targets well (AUROC) and scores a decent Brier.

## How

`scripts/detection_testing.py --tests ece` calls `run_ece`, which calls `ece_models(full_classifier, inf_df, y_val, models, n_bins = 15, n_sims = N_NULL_SIMS, seed = NULL_SEED)` from `src/evaluation/suites/detection_tests.py` (`N_NULL_SIMS = 1000`, `NULL_SEED = 42`). It saves the record and writes the loose `ece_null.csv`. When the Brier test runs in the same call, it also writes `detection_table.csv`, which joins the two.

1. **Data and split.**
   - `load_class()` reads `data/feature_cache/full_class_features.csv`, with one row per target.
   - `group_split(..., test_size = 0.2, random_state = 42)` is a `GroupShuffleSplit` grouped by a polars hash of (`scenario_id`, `drop_id`).
   - Every model was trained on the 80% side. All metrics use the 20% side (`inf_df`, `y_val`).
   - The paper states 9,914 test targets: 4,146 non-mutual and 2,884 mutual pairs (5,768 mutual targets). `spec.json` must confirm these counts.
2. **Models** (`cached_models`). These are the same three as in `detection/brier`, each in `(indep_preds, pair_preds)` form:
   - **constant** (B1): `ConstantClassifier` from `constant.joblib`, one pooled training rate for every target.
   - **mlp** (B4): `MLP` from `MLP.joblib`, using `IndepFeature` columns only.
   - Both baselines are mapped onto branches by `to_branch_preds`, with their pair joint the product of the marginals.
   - **full classifier**: `models/full_classifier.joblib`, an independent LightGBM model for non-mutual targets and a 4-class LightGBM pair model for mutual pairs.
3. **Per-target probabilities and branches.** `build_eval` gives each target row its marginal P(detected), `p_point` (for pairs: P(a) = p₂ + p₃, P(b) = p₁ + p₃), and the mutual mask. A target is mutual if its group over (`scenario_id`, `drop_id`, `nn_norm_range_sep`) has size 2 (`indep_mutual_split`).
4. **ECE** (`ece(preds, labels, n_bins = 15)`), computed separately on each branch:
   - sort the predictions, cut them into 15 equal-mass bins by position (`np.linspace(0, n, 16)`, rounded)
   - sum over bins of (bin size / n) × |mean p − mean y|
   - tied predictions are not merged, so ties can fall into different bins
5. **MC null** (`mc_null_ece_branches`).
   - The null hypothesis is that the model is the true data-generating process.
   - For each of the 1000 simulations, `sample_detected` draws a full label set from the model's own samplers (`FullClassifier.sample` + `reassemble`, `default_rng(42)`): Bernoulli draws for non-mutual targets and 4-class categorical draws for pairs. For the baselines, the pair draws come from their independent product.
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

**Constant (B1).** By the triangle inequality, its ECE on a branch is at least |B1's rate − that branch's detection rate|. So expect a clear rejection on any branch whose rate differs from B1's pooled training rate. On the pooled branch the rates match more closely, so its ECE there may be close to the null.

**Ours vs MLP.** The full classifier should have an ECE no larger than the MLP's on each branch. Pay most attention to the mutual branch, where the two models differ in structure. If the MLP is better calibrated there, the pair model's marginals are the weak point.

**Pooled can hide errors.** If one branch is over-predicted and the other under-predicted, the errors can partly cancel inside pooled bins. A small pooled ECE with larger branch ECEs is not a sign of a good model.

**Significance.** With 4,146–9,914 targets per branch, the null's spread is narrow. Even a modest, practically harmless miscalibration can push p to its floor of 0.0010. A p-value at the floor on several cells is likely and is not by itself a verdict. The ECE value decides whether the miscalibration matters.

**Relation to the Brier MC null.** ECE measures average bias within bins. It cannot see over- or underconfidence that cancels inside a bin. The Brier null in `detection/brier` is sensitive to sharpness but averages over all targets. If a model rejects one test and not the other, that says which kind of miscalibration it has.

## Caveats

- **Finite-sample ECE is positive even for a calibrated model,** and the noise part is larger on smaller branches. Raw ECE values therefore partly reflect branch size: 4,146 non-mutual targets, 5,768 mutual, 9,914 pooled. The p-value accounts for this; the ECE value does not. Comparing models on the same branch is fair, but comparing branches with each other is only rough.
- **Ties are not merged in `ece`.** The constant baseline gives every target the same probability, so its 15 bins are arbitrary but fixed chunks of identical predictions (in the argsort order of the ties). Its ECE then also contains label variation between those chunks, not just the gap between its rate and the branch rate. The null uses the same chunks in every draw, so its p-value is still valid. The learned models produce far fewer ties.
- **The mutual branch uses marginals only.** ECE on mutual cannot see whether the pair joint, i.e. the coupling between the two targets, is right. A model that treats pairs as independent can have a perfect marginal ECE.
- **No CI, no scene-to-scene variation.** The ECE is a single value on the test set. The p-value tests label noise under the model, not variation across scenes or scenarios. The test side spans only 5 scenarios.
- **Null assumptions.** The null assumes targets are independent given their probabilities, which is the simulator's own assumption. Correlation within a drop beyond what the pair model captures would make the null too narrow and the p-values too small. For the baselines, the null draws pairs from their independent product.
- **p floor** is 1/1001 ≈ 0.0010.
- **Split reproducibility.** The held-out set is rebuilt at evaluation time from a polars hash of (`scenario_id`, `drop_id`). A different polars version or feature cache from training time could change the split and leak training scenes into the test side. `models/train_manifest.json` records both. `data.md` should confirm the run matches.
- **Model provenance.** The models are the same files and caveats as in `detection/brier`.
  - `MLP.joblib` was refit on 2026-12-19 on an inner group split of the training side, with sklearn's ungrouped 10% early stopping.
  - `constant.joblib` predates the current classifier but is a single training mean.
  - Check the sha256 of all three in `spec.json`.

## Review notes

_Reviewer notes go here._
