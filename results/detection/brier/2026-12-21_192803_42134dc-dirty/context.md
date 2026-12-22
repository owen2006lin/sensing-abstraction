---
suite: detection
test: brier
script: scripts/detection_testing.py
status: verified
author: claude-opus-5-5
written: 2026-12-21T19:23:13
reviewed: 2026-12-21T19:24:06
source: src/evaluation/contexts/detection/brier.md
source_sha256: 9d56d56e047a46f4ced045d5d59d491af97a3f951f93969dee972e67cf42fa48
---

# detection / brier

## What

This test scores how good the detection model's per-target probabilities P(detected) are on held-out scenes, using proper scoring rules. It compares three models: the constant baseline (the paper's per-branch training rates), the MLP baseline B4, and the production `FullClassifier` ("Ours"). The models are scored separately on each branch of the abstraction. **Non-mutual** targets are predicted by the independent LightGBM classifier. **Mutual** nearest-neighbour pairs are predicted by the 4-class pair classifier, whose joint is collapsed to per-target marginals. **Pooled** combines both. The test reports:

- the Brier score with a scene-bootstrap 95% CI
- the Brier skill score (BSS) against the constant baseline
- AUROC
- a two-sided Monte Carlo null p-value for each Brier score, testing whether the model's probabilities are consistent with the outcomes if the model were the truth
- a Murphy decomposition (reliability / resolution / uncertainty) and a noise floor, kept as extra columns

This is the paper's Table III, top half. It matters for the simulator because the detection probabilities are what the abstraction samples from. A model with low Brier and high AUROC on held-out scenes produces detect/miss patterns that follow the real link-level (ISAC) outcomes target by target. A model that does well only on pooled numbers could still be wrong on one branch.

## How

`scripts/detection_testing.py` sets things up and calls `score_models(full_classifier, inf_df, y_val, models, n_bins = 15, n_boot = 1000, ref = "constant")` from `src/evaluation/suites/detection_tests.py`. `run_brier` in the script also runs the MC null below, then saves everything as one record, and the script writes the loose `brier_scores.csv`. ECE has its own record, `detection/ece_mc_null` (`--tests ece`), and so does C2ST, `detection/c2st` (`--tests c2st`). Neither is part of this record.

1. **Data and split.** `load_class(path = DETECTION_CACHE_PATH)` reads `data/feature_cache_extreme/full_class_features.csv`, with one row per target. This is the cache with the agreed encoding of isolated targets (no neighbour in the drop): their `nn_norm_range_sep` and `nn_norm_ang_sep` are 1000.0, "infinitely far", with no nulls and no missing-value flag (see `detection/combined_extreme`). `group_split(..., test_size = 0.2, random_state = 42)` is a `GroupShuffleSplit` grouped by scene, i.e. a polars hash of the struct (`scenario_id`, `drop_id`). The 80% side is where every model was trained; none of it is used at evaluation time. Every metric is computed on the 20% side (`inf_df`, `y_val`). The paper states 9,914 test targets: 4,146 non-mutual targets and 2,884 mutual pairs (5,768 mutual targets). The run's `spec.json` must confirm these counts.
2. **Models** (`cached_models`). Each model is put in `(indep_preds, pair_preds)` form:
   - **constant**: a `BranchRateClassifier` loaded from `src/evaluation/baselines/models/extreme/branch_rate.joblib`, the paper's Table III "Constant". It ignores every feature. It predicts the training detection rate of non-mutual targets for every non-mutual target, and the training frequencies of the 4 pair outcomes for every mutual pair (`branch_preds`). Its pair joint therefore keeps the training correlation between the two targets. Both were fit on the inner group split of the training side, the same 32,198 rows the MLP was fit on.
   - **mlp** (B4): an `MLP` loaded from `src/evaluation/baselines/models/extreme/MLP.joblib`. It wraps a sklearn `MLPClassifier`: (64, 64), tanh, standard scaling, `IndepFeature` columns only (21 inputs; the imputer finds no nulls and adds no flags). Its per-target P(detected) is mapped onto branches by `to_branch_preds`. Its pair joint is the product of the two marginals, i.e. pairs are assumed independent.
   - **full classifier**: `FullClassifier.load("models/extreme/full_classifier.joblib").predict_proba(inf_df)`. This gives independent-classifier probabilities for non-mutual targets and a 4-class joint for mutual pairs.
3. **Branch assignment.** Mutual targets are those whose group over (`scenario_id`, `drop_id`, `nn_norm_range_sep`) has size 2 (`indep_mutual_split`). `branch_codes` pushes integer codes through `FullClassifier.reassemble` so that each target row maps to either the non-mutual branch or a (pair index, slot a/b). `build_eval` uses this mapping to get the per-target marginal `p_point` (`marginal_preds`), the labels, the mutual mask, the per-target scene id and the per-pair one-hot of the 4-class outcome.
4. **Metrics per branch** (`branch_metrics`, on the per-target marginals):
   - Brier = mean (p − y)².
   - `murphy_decomp` uses 15 equal-mass bins on sorted p, with tied predictions forced into one bin, and reports reliability, resolution and uncertainty o(1 − o). rel − res + unc only approximates Brier because within-bin variance is dropped.
   - `auroc` uses `roc_auc_score` and returns NaN if only one class is present.
   - noise floor = mean p(1 − p), the expected Brier if the model were the true data-generating process.
   - On the mutual branch only, it also computes the 4-class joint Brier (`brier_multiclass`, summed over outcomes and averaged over pairs) and its noise floor 1 − Σp².
5. **Scene bootstrap** (`scene_bootstrap`). There are 1000 resamples of whole scenes with replacement, `default_rng(42)`. All rows and pairs of a chosen scene are included, so within-scene correlation is respected. The CI is the 2.5% / 97.5% `nanquantile` of the resampled metric. Every model uses the same seed, so resample i picks the same scenes for every model.
6. **BSS** = 1 − BS_model / BS_constant, computed per branch and for the pair joint (`SKILL_KEYS`). Its CI comes from the paired resamples: each resample's ratio uses the same scenes for model and reference. So the CI reflects the model-vs-reference difference, not each model's own scene noise.

7. **MC null Brier** (`brier_null_models` → `mc_null_brier_branches`, run inside `run_brier` in the script).
   - The null hypothesis is that the model is the true data-generating process. Each of the `N_NULL_SIMS = 1000` simulations draws a full label set from the model's own samplers (`FullClassifier.sample` + `reassemble`, `default_rng(42)`): Bernoulli draws for non-mutual targets and 4-class categorical draws for pairs. For the MLP, the pair draws come from its independent product; for the constant, from its training pair-outcome frequencies.
   - Each simulation scores the model's *fixed* probabilities against the simulated labels. This gives a null distribution of the per-target Brier on each branch and of the joint Brier on mutual pairs. The null mean is the noise floor: mean p(1 − p), or 1 − Σp² for the joint.
   - The p-value is two-sided: p = min(1, 2 · min(p_upper, p_lower)), where p_upper = (1 + #{null ≥ observed}) / (1 + N) and p_lower is the same with ≤. Its floor is 2/(N + 1) = 2/1001 ≈ 0.0020.
   - Observed above the null means the model is sharper than the outcomes allow (overconfident). Below the null means the outcomes are more predictable than the model claims (underconfident).
   - For each cell, the record stores the observed Brier, the null mean, sd and 2.5–97.5% range, the excess (observed − null mean), z = excess / null sd, and p.
   - The `detection/ece_mc_null` test uses the same `N_NULL_SIMS`, seed and sampler calls, so its ECE null is computed on the same simulated label sets as this Brier null.
   - `table_1` adds each cell's per-target Brier null p next to the Brier / BSS / AUROC columns.

Simulations are not grouped by scene: the null treats targets as independent given their probabilities, which is what the simulator assumes.

## Expectation

**Ours vs baselines.** A good full classifier has a lower Brier than both baselines on every branch. Its BSS is clearly positive and its paired CI excludes 0, and its AUROC is well above 0.5. It should also beat the MLP. Signs of a bad model:
- a BSS whose CI straddles 0
- the MLP matching or beating Ours on a branch
- a branch where Ours is much worse than on the others, e.g. strong on non-mutual but weak on mutual

**Constant baseline.** It is the reference, so its BSS is exactly 0 with CI [0, 0] by construction. Within a branch it gives every target the same probability, so its AUROC is exactly 0.5 on non-mutual and on mutual. On pooled it has two values, one per branch, so its pooled AUROC can be above 0.5: it separates the branches and nothing else. Its Brier on a branch equals that branch's uncertainty term only if the test detection rate on that branch equals its training rate. Any gap shows up as miscalibration.

**Comparing branches.** Raw Brier is not comparable across branches, because it depends on each branch's base rate through the uncertainty term. Compare branches with BSS, and look at the Murphy reliability (calibration) and resolution (sharpness) terms. A well-calibrated model has Brier close to its noise floor and a small reliability term. If Brier sits well away from the noise floor while the model's resolution is decent, look at calibration, which the MC null (step 7) and the `detection/ece_mc_null` test examine directly.

**Mutual branch.** The per-target marginal Brier on the mutual branch cannot see whether the joint is modelled correctly. The MLP's independence assumption can only be penalised by the joint Brier / `bss_joint`. So on the per-target columns, expect the MLP-vs-Ours gap on the mutual branch to understate the benefit of the pair model. The joint columns are where coupling should show.

**Significance.** With thousands of targets, bootstrap CIs on BSS will likely exclude 0 for any model with real skill, so a CI excluding 0 is not by itself impressive. The reader should look at the size of the BSS (and the AUROC gap between Ours and the MLP) and judge whether it is large enough to matter for the simulator.

**MC null p-values.** The null asks a different question from BSS: not "is the model better than the constant?" but "could these outcomes have come from the model itself?"
- A well-calibrated model gives a p-value that is not small, and an excess near 0 on every branch. A miscalibrated model gives a small p-value.
- The sign of the excess says which way the miscalibration goes: positive means overconfident, negative means underconfident.
- **Constant:** expect a small p wherever a branch's test detection rate differs from its training rate, even though a constant cannot be over- or underconfident in the usual sense.
- **Sample size:** with 4–6 thousand targets per branch, the null sd is small. Even a modest miscalibration will push p to its floor of 0.0020, so a p at the floor on several cells is expected and not alarming in itself.
- **Effect size to read:** the excess, in Brier units, compared against the gaps between models (e.g. Ours vs MLP) and against the constant → learned gain. Use z to compare cells, not p, once p is at its floor.

**Against the previous run.** The retrain uses the same code paths, feature cache, splits and seeds as the previous run (`2026-12-19_232658_9ea1730-dirty`), and the check refit reproduced the detection model and both baselines exactly. So every number should match that run, exactly or to within fit noise (about 1e-4: `load_class` builds its column list from a `set`, so column order, and with it a LightGBM fit, can differ between processes). A larger difference means the retrained files differ from the checked refit, or the cache or split changed. Trace it before reading anything else.

## Caveats

- **Split reproducibility and leakage.** The held-out set is rebuilt at evaluation time by hashing (`scenario_id`, `drop_id`) with polars and running `GroupShuffleSplit`. Polars does not guarantee the same hash values across versions. If the polars version or the feature cache differs from training time, the "test" scenes can change and overlap the scenes the model was trained on. `models/extreme/train_manifest.json` records the polars version and the feature-file sha256 used for training. `data.md` should confirm the run matches both.
- **Model provenance (retrained).** Every model here is retrained by `uv run python -m scripts.train` (all model groups, on the `retrain-extreme` branch). It writes each file to its path in `src/model_paths.py`, with a `train_manifest.json` next to it recording the commit, environment, split settings and feature-file sha256.
  - `models/extreme/full_classifier.joblib` comes from its `detection` group: CPU, deterministic, early stopping on a group split inside the training side.
  - `src/evaluation/baselines/models/extreme/MLP.joblib` and `branch_rate.joblib` come from its `baselines` group, `fit_detection_baselines` in `src/evaluation/baselines/training.py`: `baseline_labels`, then the inner group split of the training side (32,198 of 40,085 rows). The MLP uses sklearn's ungrouped 10% early stopping and ignores the 7,887 inner-split rows passed in as `X_val`. The constant is fit on the same 32,198 rows. The cache has no nulls, so the MLP's imputer adds no flags and it has 21 inputs.
  - These are the recipes that produced the earlier files, moved out of `detection_tests.py`. On 2026-12-21, before the retrain, the new code refit all three into a scratch folder, and their predictions matched the earlier files exactly (largest difference 0.0 on every row).
  - Check every file's sha256 in `spec.json` against its manifest.
- **Nearest-neighbour encoding (for the run details and appendix only, not the current write-up).** The idea originally settled on fills a missing nearest neighbour with extreme values, so isolated targets are treated as the most separated. The original tests of 2026-12-19 used a cache where these values were null, and the MLP filled them with the mean plus a flag, which was incorrect. The MLP performed better that way, but that is not the agreed design and isn't physically consistent. This test uses the agreed encoding, which settles the question. Exploring the other direction is future work, not now.
- **The constant reference knows the branch.** It has a separate rate per branch and the training pair-outcome frequencies, so BSS gives the learned models no credit for knowing which branch a target is on or how often pair outcomes occur. BSS is credit for using features only. The joint BSS compares against frequencies that already contain the average coupling, so a model whose pair joint is an independent product (the MLP) can lose joint skill to it even with good marginals.
- **The constant was fit on the MLP's inner split** (32,198 rows), not on the full classifier's fit part. Both are group splits of the training side only, so the test side stays held out, but the two fit sets are not the same rows. This makes no practical difference to a rate estimate.
- **Murphy decomposition is approximate.** It uses 15 equal-mass bins and drops within-bin variance, so rel − res + unc ≈ Brier, not equal to it.
- **MC null assumptions.** The null assumes targets are independent given their probabilities (pairs independent of each other). Real outcomes may be correlated within a drop beyond what the pair model captures, which would make the null too narrow and the p-values too small. The p floor is 2/1001 ≈ 0.0020, and the observed value is a single number, not resampled, so the p-value says nothing about scene-to-scene variation. For the MLP, the joint null samples from its independent product, so its joint p-value tests calibration *and* independence together. For the constant, it samples from the training pair-outcome frequencies.
- **Bootstrap.** These are percentile CIs from 1000 resamples. Their width depends on the number of test scenes, not the number of targets. A resample in which a branch has only one class gives an AUROC of NaN, and `nanquantile` silently skips it. BSS is a ratio and would be unstable only if the constant baseline's Brier were near 0, i.e. a branch with a base rate near 0 or 1.
- **The per-target mutual metrics ignore the joint** (see Expectation). The 4-class joint columns are computed but Table III's top half does not show them.

## Review notes

_Reviewer notes go here._
