---
suite: detection
test: brier
script: scripts/detection_testing.py
status: verified
author: claude-opus-5-5
written: 2026-12-19T21:01:10
reviewed: 2026-12-19T21:03:00
source: src/evaluation/contexts/detection/brier.md
source_sha256: 3e0d18e5389b8bf53ab76c18310f81df9022a974ef3c8afc25d7a19327177ff3
---

# detection / brier

## What

This test scores how good the detection model's per-target probabilities P(detected) are on held-out scenes, using proper scoring rules. It compares three models: the constant baseline B1, the MLP baseline B4, and the production `FullClassifier` ("Ours"). The models are scored separately on each branch of the abstraction. **Non-mutual** targets are predicted by the independent LightGBM classifier. **Mutual** nearest-neighbour pairs are predicted by the 4-class pair classifier, whose joint is collapsed to per-target marginals. **Pooled** combines both. The test reports:

- the Brier score with a scene-bootstrap 95% CI
- the Brier skill score (BSS) against the constant baseline
- AUROC
- a Murphy decomposition (reliability / resolution / uncertainty) and a noise floor, kept as extra columns

This is Table I, top half. It matters for the simulator because the detection probabilities are what the abstraction samples from. A model with low Brier and high AUROC on held-out scenes produces detect/miss patterns that follow the real link-level (ISAC) outcomes target by target. A model that does well only on pooled numbers could still be wrong on one branch.

## How

`scripts/detection_testing.py` sets things up and calls `score_models(full_classifier, inf_df, y_val, models, n_bins = 15, n_boot = 1000, ref = "constant")` from `src/evaluation/suites/detection_tests.py`. The script then prints the tables with `print_tables` and writes `brier_scores.csv` and `detection_table.csv`. The same script also runs the ECE MC-null and C2ST tests.

1. **Data and split.** `load_class()` reads `data/feature_cache/full_class_features.csv`, with one row per target. `group_split(..., test_size = 0.2, random_state = 42)` is a `GroupShuffleSplit` grouped by scene, i.e. a polars hash of the struct (`scenario_id`, `drop_id`). The 80% side is where every model was trained; none of it is used at evaluation time. Every metric is computed on the 20% side (`inf_df`, `y_val`). The paper states 9,914 test targets: 4,146 non-mutual targets and 2,884 mutual pairs (5,768 mutual targets). The run's `spec.json` must confirm these counts.
2. **Models** (`cached_models`). Each model is put in `(indep_preds, pair_preds)` form:
   - **constant** (B1): a `ConstantClassifier` loaded from `src/evaluation/baselines/models/constant.joblib`. It predicts one detection rate, the mean of `detected` over all training targets (both branches pooled), for every target. Its Gaussian error model is not used by this test. `to_branch_preds` maps the rate onto branches. The pair joint is the product of the two marginals, i.e. pairs are assumed independent.
   - **mlp** (B4): an `MLP` loaded from `src/evaluation/baselines/models/MLP.joblib`. It wraps a sklearn `MLPClassifier`: (64, 64), tanh, impute + scale, `IndepFeature` columns only. Its per-target P(detected) is mapped onto branches by `to_branch_preds`. The pair joint is again the product of the two marginals.
   - **full classifier**: `FullClassifier.load("models/full_classifier.joblib").predict_proba(inf_df)`. This gives independent-classifier probabilities for non-mutual targets and a 4-class joint for mutual pairs.
3. **Branch assignment.** Mutual targets are those whose group over (`scenario_id`, `drop_id`, `nn_norm_range_sep`) has size 2 (`indep_mutual_split`). `branch_codes` pushes integer codes through `FullClassifier.reassemble` so that each target row maps to either the non-mutual branch or a (pair index, slot a/b). `build_eval` uses this mapping to get the per-target marginal `p_point` (`marginal_preds`), the labels, the mutual mask, the per-target scene id and the per-pair one-hot of the 4-class outcome.
4. **Metrics per branch** (`branch_metrics`, on the per-target marginals):
   - Brier = mean (p − y)².
   - `murphy_decomp` uses 15 equal-mass bins on sorted p, with tied predictions forced into one bin, and reports reliability, resolution and uncertainty o(1 − o). rel − res + unc only approximates Brier because within-bin variance is dropped.
   - `auroc` uses `roc_auc_score` and returns NaN if only one class is present.
   - noise floor = mean p(1 − p), the expected Brier if the model were the true data-generating process.
   - On the mutual branch only, it also computes the 4-class joint Brier (`brier_multiclass`, summed over outcomes and averaged over pairs) and its noise floor 1 − Σp².
5. **Scene bootstrap** (`scene_bootstrap`). There are 1000 resamples of whole scenes with replacement, `default_rng(42)`. All rows and pairs of a chosen scene are included, so within-scene correlation is respected. The CI is the 2.5% / 97.5% `nanquantile` of the resampled metric. Every model uses the same seed, so resample i picks the same scenes for every model.
6. **BSS** = 1 − BS_model / BS_B1, computed per branch and for the pair joint (`SKILL_KEYS`). Its CI comes from the paired resamples: each resample's ratio uses the same scenes for model and reference. So the CI reflects the model-vs-reference difference, not each model's own scene noise.

No hypothesis test or p-value is computed yet. All inference is through the percentile bootstrap CIs.

## Expectation

**Ours vs baselines.** A good full classifier has a lower Brier than both baselines on every branch. Its BSS is clearly positive and its paired CI excludes 0, and its AUROC is well above 0.5. It should also beat the MLP. Signs of a bad model:
- a BSS whose CI straddles 0
- the MLP matching or beating Ours on a branch
- a branch where Ours is much worse than on the others, e.g. strong on non-mutual but weak on mutual

**Constant baseline.** It is the reference, so its BSS is exactly 0 with CI [0, 0] by construction. It gives every target the same probability, so its AUROC is exactly 0.5 on every branch. Its Brier on a branch equals that branch's uncertainty term only if the branch's detection rate happens to equal B1's pooled training rate. If the branches have different rates, B1 is miscalibrated on each of them by the gap.

**Comparing branches.** Raw Brier is not comparable across branches, because it depends on each branch's base rate through the uncertainty term. Compare branches with BSS, and look at the Murphy reliability (calibration) and resolution (sharpness) terms. A well-calibrated model has Brier close to its noise floor and a small reliability term. If Brier sits well above the noise floor while the model's resolution is decent, look at calibration; the ECE MC-null test examines it directly.

**Mutual branch.** The per-target marginal Brier on the mutual branch cannot see whether the joint is modelled correctly. The MLP's independence assumption can only be penalised by the joint Brier / `bss_joint`. So on the per-target columns, expect the MLP-vs-Ours gap on the mutual branch to understate the benefit of the pair model. The joint columns are where coupling should show.

**Significance.** There are no p-values here. With thousands of targets, though, bootstrap CIs on BSS will likely exclude 0 for any model with real skill, so a CI excluding 0 is not by itself impressive. The reader should look at the size of the BSS (and the AUROC gap between Ours and the MLP) and judge whether it is large enough to matter for the simulator.

## Caveats

- **Split reproducibility and leakage.** The held-out set is rebuilt at evaluation time by hashing (`scenario_id`, `drop_id`) with polars and running `GroupShuffleSplit`. Polars does not guarantee the same hash values across versions. If the polars version or the feature cache differs from training time, the "test" scenes can change and overlap the scenes the model was trained on. `models/train_manifest.json` records the polars version and the feature-file sha256 used for training. `data.md` should confirm the run matches both.
- **MLP provenance.** `MLP.joblib` was refit on 2026-12-19, after the current `full_classifier.joblib`, with the recipe in the `__main__` block of `detection_tests.py`. Labels come from `baseline_labels(y, t)`. An inner group split of the training side (same `test_size = 0.2`, `random_state = 42`) leaves 32,198 of the 40,085 training rows for the fit. The other 7,887 are passed in as `X_val` but not used, because `MLP.fit` ignores them. sklearn's early stopping uses its own random, ungrouped 10% of the fit rows. That only affects when training stops, not the evaluation data. Check the file's sha256 in `spec.json` against this refit.
- **BSS against a single pooled rate is a weak reference.** B1 does not know which branch a target is on. If the non-mutual and mutual detection rates differ, part of Ours' (and the MLP's) BSS is credit for knowing the branch rate, before any features help. Likewise the joint BSS is measured against an independent product at B1's rate, so it mixes up "knows the pair outcome frequencies" with "models the coupling". Comparing Ours with the MLP, which shares B1's independence assumption for pairs, isolates the coupling better than BSS alone. The unused `constant_preds` (per-branch rates and pair-class frequencies) would be the stricter reference.
- **B1 was fit on all training drops** (fit + early-stopping parts). The full classifier fits only on the fit part. This makes no practical difference to a rate estimate, but it is not perfectly symmetric. `constant.joblib` predates the current `full_classifier.joblib`; check its sha256 in `spec.json`.
- **Murphy decomposition is approximate.** It uses 15 equal-mass bins and drops within-bin variance, so rel − res + unc ≈ Brier, not equal to it.
- **Bootstrap.** These are percentile CIs from 1000 resamples. Their width depends on the number of test scenes, not the number of targets. A resample in which a branch has only one class gives an AUROC of NaN, and `nanquantile` silently skips it. BSS is a ratio and would be unstable only if the constant baseline's Brier were near 0, i.e. a branch with a base rate near 0 or 1.
- **The per-target mutual metrics ignore the joint** (see Expectation). The 4-class joint columns are computed but Table I's top half may not show them.
- **The script runs three tests at once** (Brier, ECE MC-null, C2ST) with plots via `.show()`. Converting it to a `TestRecord` for this test means separating out the Brier part.

## Review notes

_Reviewer notes go here._
