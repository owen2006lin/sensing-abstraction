---
suite: detection
test: c2st
script: scripts/detection_testing.py
status: verified
author: claude-opus-5-5
written: 2026-12-21T19:23:13
reviewed: 2026-12-21T19:24:12
source: src/evaluation/contexts/detection/c2st.md
source_sha256: d2aefdcbaceeaf8fd25d186cba275bdfeccb464da7b6c34bda359c49dfa0a2fc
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
   - `load_class(path = DETECTION_CACHE_PATH)` reads `data/feature_cache_extreme/full_class_features.csv`, with one row per target. This is the cache with the agreed encoding of isolated targets (no neighbour in the drop): their `nn_norm_range_sep` and `nn_norm_ang_sep` are 1000.0, "infinitely far", with no nulls and no missing-value flag (see `detection/combined_extreme`).
   - `group_split(..., test_size = 0.2, random_state = 42)` is a `GroupShuffleSplit` grouped by a polars hash of (`scenario_id`, `drop_id`).
   - Every model was trained on the 80% side. The C2ST uses only the 20% side (`inf_df`, `y_val`): 9,914 targets, which `spec.json` must confirm, along with 4,146 non-mutual targets and 2,884 mutual pairs.
2. **Models** (`cached_models`), each as `(indep_preds, pair_preds)`:
   - **constant:** `BranchRateClassifier` from `src/evaluation/baselines/models/extreme/branch_rate.joblib`. It predicts the training detection rate of non-mutual targets for every non-mutual target, and the training frequencies of the 4 pair outcomes for every mutual pair. Both were fit on the inner group split of the training side: the same 32,198 rows B4 was fit on. This is the paper's Table III "Constant". It ignores every feature, but its pair joint keeps the training correlation between the two targets.
   - **mlp (B4):** `MLP` from `src/evaluation/baselines/models/extreme/MLP.joblib`, a sklearn MLP on the 21 `IndepFeature` columns, with no missing-value flags. `to_branch_preds` maps it onto branches, with each pair's joint the product of its two marginals, so the pair is independent.
   - **full classifier:** `models/extreme/full_classifier.joblib`, an independent LightGBM model for non-mutual targets and a 4-class LightGBM pair model for mutual pairs.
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
   - the table `c2st` (per model: auc, acc, null_mean, null_95, p_value), with headline numbers `c2st_auc`, `c2st_acc`, `c2st_null_95` and `c2st_p_value` for each model
   - the table `c2st_null_aucs`, with all 50 null AUCs per model
   - the table `c2st_importance_<model>`, with gain for all 23 discriminator inputs
   - two figures per model: `c2st_null_<model>`, the null histogram with the observed AUC marked, and `c2st_importance_<model>`, the top 15 features by gain
   - computed notes: models at the p floor, where `detected` and `nn_detected` rank by gain, and the range of the null AUCs

## Expectation

**Effect size is the out-of-fold AUC itself, read against the null's range.** The null mean and 95th percentile stay in the table only to describe the null. Detection rates are around 0.9, so even a clearly wrong model changes only a small fraction of labels. Real-vs-simulated AUCs will therefore sit close to 0.5. An AUC a few hundredths above the null's range is a large effect here, and one in the third decimal place is small. The null histogram shows how much of it finite-sample noise could explain.

**A good model** has an AUC inside the null's range, a p-value well above the floor, and no feature where gain stands out. **A bad model** has an AUC above every null draw. Its importance plot says where the difference is:
- high gain on `detected` with a geometry or channel feature: the detection rate is wrong in some feature region
- high gain on `nn_detected`: the coupling between the two targets of a pair is wrong

**Constant.** Its simulated detections ignore every feature, while real detections depend strongly on range, SNR and geometry. Expect it to be the most clearly separated model, with an AUC well above both learned models and p at the floor. If it is not, the discriminator is too weak to judge the other two.

**Ours vs MLP.** The two differ in two ways that the discriminator can see:
- B4 gives each target its own probability and treats pairs as independent. Ours models each pair's joint, and `nn_detected` lets the discriminator see that joint.
- The previous run (`2026-12-19_233047_9ea1730-dirty`), on this cache with the earlier copies of these models, found Ours hardest to tell apart (AUC 0.5079), against 0.5434 for B4 and 0.6174 for the constant, all at the p floor.

If the C2ST ranks Ours better than B4 (lower AUC), the importance plots say where B4's simulated detections differ, for example `nn_detected` for the missing pair coupling. If it ranks Ours worse, Ours' samples are further from the real ones despite its Brier. Similar AUCs with overlapping null ranges mean the test cannot tell the two apart.

**Significance.** The discriminator is trained on 19,828 rows (9,914 real and 9,914 simulated), so the null AUCs are tightly clustered, and a small but real difference will put p at its floor of 0.0196. With only 50 null replications, p can't go lower than that, and the null's 95th percentile is a rough estimate. A p at the floor means "outside all 50 draws", not "very large effect". The AUC decides how large.

**Against the previous run.** The retrain uses the same code paths, feature cache, splits and seeds as the previous run (`2026-12-19_233047_9ea1730-dirty`), and the check refit reproduced the detection model and both baselines exactly. So every number should match that run, exactly or to within fit noise (about 1e-4: `load_class` builds its column list from a `set`, so column order, and with it a LightGBM fit, can differ between processes). A larger difference means the retrained files differ from the checked refit, or the cache or split changed. Trace it before reading anything else. The C2ST discriminator and its null are seeded (`C2ST_PARAMS`, seed 42), so with identical models the AUCs and nulls should match too.

## Caveats

- **p floor and resolution.** With 50 null replications the floor is 1/51 ≈ 0.0196, and p moves in steps of about 0.02. Two models both at the floor can't be ranked by p. Compare their AUCs instead.
- **The discriminator limits what can be detected.** It sees 21 per-target features, `detected` and `nn_detected`, through a fixed LightGBM with 200 rounds. Errors that depend on the partner's own features, or on the pair-only feature columns, are visible only indirectly. An AUC near the null means this discriminator found no difference, not that none exists.
- **One real-vs-simulated draw.** The observed AUC comes from a single simulated draw per model, so it carries draw-to-draw noise of about the null's spread. The null captures this, but the observed AUC is not a mean.
- **No scene-to-scene variation.** Out-of-fold AUC pools all 5 folds. There is no bootstrap over scenes and no CI, and the test side spans only 5 scenarios.
- **Fold balance.** `GroupKFold` without shuffling assigns scenes to folds by size, so the assignment is deterministic but not random. The null uses the same groups, so its p-value is still valid.
- **Determinism.** LightGBM uses `seed = 42` and 6 threads without `deterministic = True`. Reruns on the same machine and thread count should match. Elsewhere small differences are possible.
- **Same seed for each model.** Each model's simulated draws start from `default_rng(42)`, so the null draws are not independent across models. The models' probabilities differ, so their draws differ too. This matters only for comparing p-values across models, not for each model's own test.
- **Detection only.** Measurement errors (range, angle) are not part of this test.
- **Split reproducibility.** The held-out set is rebuilt from a polars hash of (`scenario_id`, `drop_id`). A different polars version or feature cache from training time could change the split and leak training scenes into the test side. `models/extreme/train_manifest.json` records both. `data.md` should confirm the run matches.
- **Model provenance (retrained).** Every model here is retrained by `uv run python -m scripts.train` (all model groups, on the `retrain-extreme` branch). It writes each file to its path in `src/model_paths.py`, with a `train_manifest.json` next to it recording the commit, environment, split settings and feature-file sha256.
  - `models/extreme/full_classifier.joblib` comes from its `detection` group: CPU, deterministic, early stopping on a group split inside the training side.
  - `src/evaluation/baselines/models/extreme/MLP.joblib` and `branch_rate.joblib` come from its `baselines` group, `fit_detection_baselines` in `src/evaluation/baselines/training.py`: `baseline_labels`, then the inner group split of the training side (32,198 of 40,085 rows). The MLP uses sklearn's ungrouped 10% early stopping and ignores the 7,887 inner-split rows passed in as `X_val`. The constant is fit on the same 32,198 rows. The cache has no nulls, so the MLP's imputer adds no flags and it has 21 inputs.
  - These are the recipes that produced the earlier files, moved out of `detection_tests.py`. On 2026-12-21, before the retrain, the new code refit all three into a scratch folder, and their predictions matched the earlier files exactly (largest difference 0.0 on every row).
  - Check every file's sha256 in `spec.json` against its manifest.
- **B4 is the paper's MLP.** The paper's Table III MLP rows match B4 on this cache (`detection/brier` `2026-12-19_232658`). The paper's MLP C2ST AUC (0.515) does not match any recorded run (0.5320, 0.5420, 0.5434), so the analysis should give the value this run records for the paper.
- **Nearest-neighbour encoding (for the run details and appendix only, not the current write-up).** The idea originally settled on fills a missing nearest neighbour with extreme values, so isolated targets are treated as the most separated. The original tests of 2026-12-19 used a cache where these values were null, and the MLP filled them with the mean plus a flag, which was incorrect. The MLP performed better that way, but that is not the agreed design and isn't physically consistent. This test uses the agreed encoding, which settles the question. Exploring the other direction is future work, not now.

## Review notes

_Reviewer notes go here._
