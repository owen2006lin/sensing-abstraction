---
suite: detection
test: c2st
script: scripts/detection_testing.py
status: verified
author: claude-opus-5-5
written: 2026-12-19T22:20:41
reviewed: 2026-12-19T22:24:53
source: src/evaluation/contexts/detection/c2st.md
source_sha256: d61560d797755d0a9c28402f3ee201da8ccc8e2b6b70b77ff72b15384373d50a
---

# detection / c2st

## What

This test asks whether a classifier can tell real detection outcomes from detection outcomes simulated by a model, on held-out scenes. A real row is a test target's features with its ISAC `detected` label. A simulated row is the same features with `detected` drawn from the model. Both kinds of row also carry the mutual partner's outcome. A LightGBM discriminator is trained to separate the two, and its out-of-fold AUC measures how far apart they are. AUC near the null means the model's simulated detections look like the real ones. It compares three models:
- **constant:** the paper's per-branch training rates
- **mlp:** the MLP baseline B4
- **full classifier:** the production model ("Ours")

Brier and ECE look at the probabilities. This test looks at the samples the simulator actually produces. Unlike those tests, it is not limited to bins or to a single average. It can pick up any feature region where the model's detection rate is wrong, and any wrong coupling between the two targets of a mutual pair, as long as the discriminator can learn it from the features it sees.

## How

`scripts/detection_testing.py --tests c2st` calls `run_c2st`, which calls `c2st_models(full_classifier, inf_df, y_val, models, n_null = 50, n_folds = 5, seed = 42)` from `src/evaluation/suites/detection_tests.py` (`N_C2ST_NULL = 50`, `C2ST_FOLDS = 5`, `C2ST_SEED = 42`). For each model it calls `run_c2st` in the suite. It saves the record and writes the loose `c2st.csv`.

1. **Data and split.**
   - `load_class()` reads `data/feature_cache/full_class_features.csv`, with one row per target.
   - `group_split(..., test_size = 0.2, random_state = 42)` is a `GroupShuffleSplit` grouped by a polars hash of (`scenario_id`, `drop_id`).
   - Every model was trained on the 80% side. The C2ST uses only the 20% side (`inf_df`, `y_val`): 9,914 targets, which `spec.json` must confirm, along with 4,146 non-mutual targets and 2,884 mutual pairs.
2. **Models** (`cached_models`), each as `(indep_preds, pair_preds)`:
   - **constant:** `BranchRateClassifier` from `src/evaluation/baselines/models/branch_rate.joblib`. It predicts the training detection rate of non-mutual targets for every non-mutual target, and the training frequencies of the 4 pair outcomes for every mutual pair. Both were fit on the inner group split of the training side: the same 32,198 rows B4 was fit on. This is the paper's Table I "Constant". It ignores every feature, but its pair joint keeps the training correlation between the two targets.
   - **mlp (B4):** `MLP` from `MLP.joblib`, a sklearn MLP on the 21 `IndepFeature` columns. `to_branch_preds` maps it onto branches, with each pair's joint the product of its two marginals, so the pair is independent.
   - **full classifier:** `models/full_classifier.joblib`, an independent LightGBM model for non-mutual targets and a 4-class LightGBM pair model for mutual pairs.
3. **Rows the discriminator sees** (`c2st_frame`). For each target:
   - the 21 `IndepFeature` columns (`C2ST_FEATURES`), which include `n_targets`, `nn_norm_range_sep` and `nn_norm_ang_sep`
   - `detected`
   - `nn_detected`: the partner's `detected` from the same frame (real for real rows, simulated for simulated rows), null for non-mutual targets. `partner_index` finds the partner through the same branch lookup as `build_eval`.

   The partner's own features and the pair-only feature columns are not included.
4. **Simulated labels** (`sample_detected`). `FullClassifier.sample` followed by `reassemble` draws:
   - Bernoulli outcomes for non-mutual targets
   - one categorical outcome per mutual pair from the model's 4-class joint, giving both targets' `detected` together

   So the constant's pairs follow its training frequencies, B4's pairs are independent, and Ours' pairs come from its pair model.
5. **Discriminator** (`C2ST.fit` in `src/evaluation/suites/c2st_classes.py`).
   - Real rows are labelled 1 and simulated rows 0, then stacked.
   - `GroupKFold(5)` by scene puts a target's real and simulated copies in the same fold, so a fold never tests on a target it trained on.
   - LightGBM binary with `C2ST_PARAMS` (31 leaves, learning rate 0.05, feature and bagging fraction 0.8, `seed = 42`, CPU, 6 threads) and 200 boosting rounds, no early stopping.
   - The out-of-fold predictions give the AUC, the accuracy at 0.5, and the mean gain per feature over the 5 fold models.
6. **Null and p-value** (`run_c2st`).
   - `default_rng(42)` restarts for each model. One simulated draw is made for the real-vs-simulated fit.
   - The null hypothesis is that the model is the true data-generating process. For each of the 50 null replications, the same discriminator is trained on two fresh, independent simulated draws from the model, and its out-of-fold AUC is recorded.
   - p = (1 + #{null AUC ≥ observed AUC}) / (1 + 50). This is one-sided, with floor 1/51 ≈ 0.0196.
7. **What is stored.**
   - the table `c2st` (per model: auc, acc, null_mean, null_95, p_value, plus `auc_excess` = auc − null_mean and `auc_minus_half` = auc − 0.5), with headline numbers `c2st_<column>` for each model
   - the table `c2st_null_aucs`, with all 50 null AUCs per model
   - the table `c2st_importance_<model>`, with gain for all 23 discriminator inputs
   - two figures per model: `c2st_null_<model>`, the null histogram with the observed AUC marked, and `c2st_importance_<model>`, the top 15 features by gain
   - computed notes: models at the p floor, where `detected` and `nn_detected` rank by gain, and the range of the null AUCs

## Expectation

**Effect size is `auc_excess`, the observed AUC minus the null mean, read together with AUC − 0.5.** Detection rates are around 0.9, so even a clearly wrong model changes only a small fraction of labels. Real-vs-simulated AUCs will therefore sit close to 0.5. An excess of a few hundredths is a large effect here, and one in the third decimal place is small. The null histogram shows how much of the excess finite-sample noise could explain.

**A good model** has an AUC inside the null's range, a p-value well above the floor, and no feature where gain stands out. **A bad model** has an AUC above every null draw. Its importance plot says where the difference is:
- high gain on `detected` with a geometry or channel feature: the detection rate is wrong in some feature region
- high gain on `nn_detected`: the coupling between the two targets of a pair is wrong

**Constant.** Its simulated detections ignore every feature, while real detections depend strongly on range, SNR and geometry. Expect it to be the most clearly separated model, with an excess well above both learned models and p at the floor. If it is not, the discriminator is too weak to judge the other two.

**Ours vs MLP.** The two differ in two ways that the discriminator can see:
- B4 gives each target its own probability and treats pairs as independent. Ours models each pair's joint, and `nn_detected` lets the discriminator see that joint.
- `detection/brier` and `detection/ece_mc_null` (runs of 2026-12-19, awaiting review) found Ours less well calibrated than B4 on both branches, overconfident on the pair joint, and B4's independent joint consistent with its null.

If the C2ST ranks Ours worse than B4 (larger excess, lower p), it agrees with those results: Ours' samples, not just its probabilities, are further from the real ones. If Ours ranks better, the pair model's coupling is doing something that the Brier and ECE averages missed, and the importance plots should show it on `nn_detected` for B4. Similar excesses with overlapping null ranges mean the test cannot tell the two apart.

**Significance.** The discriminator is trained on 19,828 rows (9,914 real and 9,914 simulated), so the null AUCs are tightly clustered, and a small but real difference will put p at its floor of 0.0196. With only 50 null replications, p can't go lower than that, and the null's 95th percentile is a rough estimate. A p at the floor means "outside all 50 draws", not "very large effect". The excess decides how large.

## Caveats

- **p floor and resolution.** With 50 null replications the floor is 1/51 ≈ 0.0196, and p moves in steps of about 0.02. Two models both at the floor can't be ranked by p. Compare their excess instead.
- **The discriminator limits what can be detected.** It sees 21 per-target features, `detected` and `nn_detected`, through a fixed LightGBM with 200 rounds. Errors that depend on the partner's own features, or on the pair-only feature columns, are visible only indirectly. An AUC near the null means this discriminator found no difference, not that none exists.
- **One real-vs-simulated draw.** The observed AUC comes from a single simulated draw per model, so it carries draw-to-draw noise of about the null's spread. The null captures this, but the observed AUC is not a mean.
- **No scene-to-scene variation.** Out-of-fold AUC pools all 5 folds. There is no bootstrap over scenes and no CI, and the test side spans only 5 scenarios.
- **Fold balance.** `GroupKFold` without shuffling assigns scenes to folds by size, so the assignment is deterministic but not random. The null uses the same groups, so its p-value is still valid.
- **Determinism.** LightGBM uses `seed = 42` and 6 threads without `deterministic = True`. Reruns on the same machine and thread count should match. Elsewhere small differences are possible.
- **Same seed for each model.** Each model's simulated draws start from `default_rng(42)`, so the null draws are not independent across models. The models' probabilities differ, so their draws differ too. This matters only for comparing p-values across models, not for each model's own test.
- **Detection only.** Measurement errors (range, angle) are not part of this test.
- **Split reproducibility.** The held-out set is rebuilt from a polars hash of (`scenario_id`, `drop_id`). A different polars version or feature cache from training time could change the split and leak training scenes into the test side. `models/train_manifest.json` records both. `data.md` should confirm the run matches.
- **Model provenance.**
  - `MLP.joblib` was refit on 2026-12-19 on an inner group split of the training side (32,198 rows), with sklearn's ungrouped 10% early stopping.
  - `branch_rate.joblib` was fit on 2026-12-19 on the same 32,198 rows and reproduces the paper's Constant column.
  - `full_classifier.joblib` is the clean retrain of commit 9ea1730, with early stopping on a group split inside the training side.
  - Check the sha256 of all three in `spec.json`.
- **B4 is not the paper's MLP.** The paper's Table I MLP column came from B5, a split MLP with a separate 4-class pair network. The record compares against B4.

## Review notes

_Reviewer notes go here._
