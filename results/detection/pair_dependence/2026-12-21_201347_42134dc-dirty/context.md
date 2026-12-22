---
suite: detection
test: pair_dependence
script: scripts/detection_testing.py
status: verified
author: claude-opus-5-5
written: 2026-12-21T19:23:14
reviewed: 2026-12-21T19:24:13
source: src/evaluation/contexts/detection/pair_dependence.md
source_sha256: e4c34345248eb3ac3ec6178db5b247e29bd34fa392a06be3d4b25079bc64834c
---

# detection / pair_dependence

## What

This test measures how much of the full classifier's ("Ours") advantage on mutual nearest-neighbour pairs comes from modelling the **correlation** between the two targets' detections, as opposed to getting each target's own P(detected) right.

The pair model outputs a 4-class joint over (neither, only b, only a, both). This test rebuilds that joint as p_a · p_b from the pair model's own marginals, which keeps every per-target probability and removes the coupling. The difference in joint Brier between this independent variant and Ours is the **penalty for ignoring pair dependence**. The test also reports the MLP's joint Brier, so the penalty can be read as a share of Ours' advantage over the MLP. It then splits mutual pairs into quartiles of neighbour separation and gives, per quartile, the penalty and the real detection correlation. That checks whether the coupling matters everywhere or only for the closest pairs.

This backs the paper's Table IV joint Brier column (Proposed 0.215 against Independent MNN 0.224) and four claims in its text: the penalty sits in the closest quarter of pairs, where ρ ≈ −0.25, and is below 0.002 elsewhere, where ρ ≈ 0; Ours reproduces the closest quarter's correlation (−0.22 against −0.25); and the closest quarter is where Ours gains most over the MLP (joint Brier 0.357 against 0.531). For the simulator, this decides whether the pair branch of the abstraction is worth having. If the penalty is small everywhere, an independent per-target model would do just as well.

## How

`uv run python -m scripts.detection_testing --tests pairs` calls `run_pair_dependence` in `scripts/detection_testing.py`. It uses the same data, split and models as `detection/brier`, and computes everything with `pair_dependence` in `src/evaluation/suites/detection_tests.py`.

1. **Data and split.** `load_test_split()` reads `data/feature_cache_extreme/full_class_features.csv` (the extreme-fill cache, one row per target) and rebuilds the held-out side with `group_split(..., test_size = 0.2, random_state = 42)`, a `GroupShuffleSplit` grouped by a polars hash of (`scenario_id`, `drop_id`). Only mutual pairs are scored. A target is mutual if its group over (`scenario_id`, `drop_id`, `nn_norm_range_sep`) has size 2 (`indep_mutual_split`). The earlier runs on this split had 2,884 mutual pairs. `spec.json` must confirm the count (`n_mutual_pairs`).
2. **Models**, each as a 4-class joint per pair, in `pair_preds` order:
   - **full classifier** (Ours): `FullClassifier.load("models/extreme/full_classifier.joblib").predict_proba(inf_df)`, the pair model's joint.
   - **full classifier (independent pairs)**: `independent_pairs(pair_preds)`. Takes p_a = p₂ + p₃ and p_b = p₁ + p₃ from Ours' joint and rebuilds it with `product_of_marginals`, the same helper `to_branch_preds` uses for the MLP. The per-target probabilities equal Ours' exactly, so per-target Brier, AUROC and ECE are identical. Only the joint differs. No file is behind it; it is recorded under the `derived_models` fact.
   - **mlp** (B4): `src/evaluation/baselines/models/extreme/MLP.joblib`. Its per-target probabilities go through `to_branch_preds`, so its joint is the product of its own marginals.
   - **constant**: `src/evaluation/baselines/models/extreme/branch_rate.joblib`, the training frequencies of the 4 outcomes for every pair. It carries the training set's average coupling and nothing else.
3. **Joint Brier** per pair = Σₖ (pₖ − yₖ)² over the 4 outcomes (the summand of `brier_multiclass`). The labels come from `build_eval`, which maps each target row onto its (pair, slot a/b) through `branch_codes`. A slice's joint Brier is the mean over its pairs.
4. **Derived quantities** (`slice_summary`), per slice:
   - `penalty` = joint Brier(independent pairs) − joint Brier(Ours)
   - `reference_gap` = joint Brier(mlp) − joint Brier(Ours)
   - `penalty_share` = penalty / reference gap, overall only (the "third" in the text)
   - `rho_real`: Pearson correlation of the two targets' real detections over the slice's pairs (phi coefficient, `detection_correlation`)
   - `rho_implied_mean`: the mean over pairs of the correlation Ours' joint implies for each pair, (p₁₁ − p_a p_b) / √(p_a(1 − p_a) p_b(1 − p_b)) (`implied_correlation`)
   - `rho_sim_full_classifier` and `rho_sim_full_classifier_independent_pairs`: the same pooled phi as `rho_real`, on labels drawn from each joint (`sample_pair_outcomes`), averaged over 200 draws, `default_rng(43)`
5. **Slices.** "all", plus quartiles of each separation column (`SEPARATION_COLUMNS`):
   - `nn_norm_range_sep` (headline): the branch-matching key, identical for both targets of a mutual pair
   - `nn_norm_ang_sep` (secondary)

   `pair_covariate` takes each pair's value from its target a, as `process_pair_features` does for the pair model's shared features. `quantile_bins` sets the edges from the test pairs with `np.quantile`. q1 is the closest quarter. The edges and pair counts are written to the computed notes.
6. **Scene bootstrap.** 1000 resamples of whole scenes with replacement, `default_rng(42)`, as in `scene_bootstrap`. Every slice and every model is computed on the same resampled pairs, so the CIs on the penalty and the reference gap are paired. The quartile edges stay fixed, and each pair keeps its quartile across resamples. CIs are the 2.5% / 97.5% `nanquantile`.
7. **Record.**
   - Tables: `pair_dependence` (one row per slice: per-model joint Brier, penalty, reference gap and ρ, each with CI, plus the implied and simulated ρ) and `joint_brier` (overall joint Brier per model with CI).
   - Scalars for each of these, plus `penalty_share`.
   - Notes: the share, the quartile edges with the largest-penalty quartile, and any penalty CI that crosses 0.

There is no hypothesis test and no p-value. Every quantity is an effect size with a bootstrap CI.

## Expectation

**Overall.** If the pair model has learned real coupling, Ours has a lower joint Brier than the independent variant (positive penalty, CI above 0), and both beat the MLP. The independent variant should sit between Ours and the MLP: below the MLP because its marginals are Ours', above Ours because it drops the coupling. Read `penalty_share` with the penalty and gap CIs, not as an exact figure. A penalty near 0 would mean the pair branch's gain over the MLP comes almost entirely from better marginals. A negative penalty would mean Ours' coupling is worse than none.

**By separation.** The text's claim: the penalty is concentrated in the closest quarter of pairs (q1 of `nn_norm_range_sep`), where ρ is clearly negative (about −0.25), and close to 0 in q2–q4 with ρ ≈ 0. That pattern fits closely spaced targets competing for one detection cell, where detecting one masks the other. Things that would contradict it:
- a penalty spread evenly across quartiles
- a negative `rho_real` in quartiles where the penalty is near 0, meaning Ours misses coupling that exists
- a q1 penalty CI that overlaps the other quartiles'

**Does Ours capture the coupling?** Compare `rho_real` with `rho_sim_full_classifier` in each quartile, the like-for-like pair. If Ours' joint is right, the two agree within `rho_real`'s CI. `rho_sim_full_classifier_independent_pairs` shows how much pooled correlation arises from heterogeneity of the marginals alone. The distance between it and `rho_real` is the coupling the independent model misses.

**Constant and MLP per quartile.** The reference gap need not be positive in every quartile. The MLP's marginals could match or beat Ours on some slices. This test doesn't explain such a slice, but the analysis should report it.

**Significance.** There are no p-values. With 2,884 pairs and roughly 720 per quartile, read the penalty CIs. In quartiles where the penalty is near 0, CIs crossing 0 are expected. The effect sizes are the penalty and the reference gap in joint-Brier units, and ρ.

**Against the previous run.** The retrain uses the same code paths, feature cache, splits and seeds as the previous run (`2026-12-20_000538_9ea1730-dirty`), and the check refit reproduced the detection model and both baselines exactly. So every number should match that run, exactly or to within fit noise (about 1e-4: `load_class` builds its column list from a `set`, so column order, and with it a LightGBM fit, can differ between processes). A larger difference means the retrained files differ from the checked refit, or the cache or split changed. Trace it before reading anything else. The previous run also found the MLP's joint Brier as good as Ours' or better in q2–q4; the rerun should show the same.

## Caveats

- **What `rho_real` measures.** It pools pairs with different marginals. Even pairs that are independent given their features show a nonzero pooled correlation if both targets' marginals move together across pairs (both near the radar, both in good channel conditions). So `rho_real` is not the within-pair dependence the joint models, and it can't be compared directly with `rho_implied_mean`, which is a mean of per-pair conditional correlations. `rho_sim_*` exists to make the comparison like for like. The paper's ρ values are most likely this pooled statistic, but the text doesn't say. Raise this when the numbers go into the paper.
- **Which separation.** The text says "by separation" without naming the column. `nn_norm_range_sep` is the headline because it defines the pairing. `nn_norm_ang_sep` is reported as well so the analysis can say whether the claim depends on the choice.
- **Quartile edges are estimated on the test pairs.** They are fixed across bootstrap resamples, so the CIs don't include uncertainty in the edges. Ties at an edge go to the upper bin.
- **The penalty is in-sample for the pair model's marginals.** The independent variant reuses Ours' marginals, so it isn't a separately trained independent model. The penalty isolates the coupling, given Ours' marginals. A model trained to be independent could have learned different marginals.
- **ρ per quartile is noisy.** With roughly 720 pairs, phi has a standard error of about 1/√720 ≈ 0.04, so ρ differences between quartiles smaller than about 0.1 should be read with the CIs.
- **Model provenance (retrained).** Every model here is retrained by `uv run python -m scripts.train` (all model groups, on the `retrain-extreme` branch). It writes each file to its path in `src/model_paths.py`, with a `train_manifest.json` next to it recording the commit, environment, split settings and feature-file sha256.
  - `models/extreme/full_classifier.joblib` comes from its `detection` group: CPU, deterministic, early stopping on a group split inside the training side.
  - `src/evaluation/baselines/models/extreme/MLP.joblib` and `branch_rate.joblib` come from its `baselines` group, `fit_detection_baselines` in `src/evaluation/baselines/training.py`: `baseline_labels`, then the inner group split of the training side (32,198 of 40,085 rows). The MLP uses sklearn's ungrouped 10% early stopping and ignores the 7,887 inner-split rows passed in as `X_val`. The constant is fit on the same 32,198 rows. The cache has no nulls, so the MLP's imputer adds no flags and it has 21 inputs.
  - These are the recipes that produced the earlier files, moved out of `detection_tests.py`. On 2026-12-21, before the retrain, the new code refit all three into a scratch folder, and their predictions matched the earlier files exactly (largest difference 0.0 on every row).
  - Check every file's sha256 in `spec.json` against its manifest.
- **Inherited caveats:**
  - The split is rebuilt from a polars hash. `data.md` should confirm the polars version and cache sha256 against `models/extreme/train_manifest.json`.
  - Model files must match their sha256 in `spec.json` and in their `train_manifest.json`.
  - Training pairs appear in both orders. The test pairs appear once (target_id a < b), and the joint Brier and ρ don't depend on the order.
- **Run time** is under a minute.

## Review notes

_Reviewer notes go here._
