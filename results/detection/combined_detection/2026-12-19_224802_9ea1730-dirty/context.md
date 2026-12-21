---
suite: detection
test: combined_detection
script: scripts/detection_testing.py
status: verified
author: claude-opus-5-5
written: 2026-12-19T22:40:41
reviewed: 2026-12-19T22:41:15
source: src/evaluation/contexts/detection/combined_detection.md
source_sha256: df52f5739545cd7d96bda7803d84fb7e206d2ffd34fb6d9689753171699e2495
---

# detection / combined_detection

## What

This test runs the three detection tests in one record: `brier`, `ece_mc_null` and `c2st`. All three use the same models and the same settings as the separate tests, with one change. The MLP baseline's neighbour-separation features are **max filled** instead of mean imputed.

`nn_norm_range_sep` and `nn_norm_ang_sep` are null when a target has no neighbour. That happens only for targets in single-target drops: 7,965 training rows and 2,035 test rows. The separate tests' MLP (`MLP.joblib`) fills these nulls with the column mean and adds a missing-value flag for each. The MLP here (`MLP_maxfill.joblib`) fills them with each column's maximum over its fit rows, so an isolated target looks like one whose neighbour is as far away as any in training. That is how the network sees an isolated target. No flags are added, so it has 21 inputs instead of 23.

The question is whether this change alters the MLP's standing against the full classifier ("Ours") on:
- the proper scoring rules (Brier, BSS, AUROC, with an MC null on the Brier)
- calibration (ECE with an MC null)
- how distinguishable its simulated detections are from the real ones (C2ST)

The constant baseline and the full classifier are the same files as before.

## How

`uv run python -m scripts.detection_testing --tests combined` calls `run_combined` in `scripts/detection_testing.py`. It loads the models with `cached_models(full_classifier, inf_df, mlp_path = MLP_MAXFILL_PATH)` and records the data and model facts (`record_spec`). Then it runs `add_brier`, `add_ece` and `add_c2st` into one `TestRecord("detection", "combined_detection")`. These are the same functions the separate records use, with the same settings (`BRIER_SETTINGS`, `ECE_SETTINGS`, `C2ST_SETTINGS`, stored under `settings.brier`, `settings.ece` and `settings.c2st`). It writes no loose CSVs, so the separate tests' CSVs in `results/detection/` are not overwritten.

### Shared setup

1. **Data and split.**
   - `load_class()` reads `data/feature_cache/full_class_features.csv`, with one row per target.
   - `group_split(..., test_size = 0.2, random_state = 42)` is a `GroupShuffleSplit` grouped by a polars hash of (`scenario_id`, `drop_id`).
   - Every model was trained on the 80% side. Everything below uses only the 20% side (`inf_df`, `y_val`): 9,914 targets, which `spec.json` must confirm, with 4,146 non-mutual targets and 2,884 mutual pairs.
2. **Models**, each as `(indep_preds, pair_preds)`:
   - **constant:** `BranchRateClassifier` from `src/evaluation/baselines/models/branch_rate.joblib`, the paper's Table I "Constant". It ignores every feature. Non-mutual targets get the training non-mutual detection rate, and mutual pairs get the training frequencies of the 4 pair outcomes. It was fit on the inner group split of the training side (32,198 rows).
   - **mlp:** `MLP` from `src/evaluation/baselines/models/MLP_maxfill.joblib`, built with `MLP(max_fill_cols = MAX_FILL_COLS)`, where `MAX_FILL_COLS = ["nn_norm_range_sep", "nn_norm_ang_sep"]`.
     - `fit` records each column's max over its fit rows as `fill_values`. `_matrix` then fills that column's nulls with it, both in training and at prediction.
     - The rest of the pipeline is unchanged: `SimpleImputer(add_indicator = True)`, which now finds no nulls and adds no flags, then `StandardScaler`, then sklearn `MLPClassifier` with `MLP_PARAMS`: (64, 64), tanh, adam, batch 512, early stopping on a random 10%, patience 20, `random_state = 42`.
     - It was fit on 2026-12-19 with the same recipe and rows as `MLP.joblib`: `baseline_labels`, then the inner group split of the training side, 32,198 fit rows. The recipe is in the `__main__` block of `detection_tests.py`.
     - `to_branch_preds` maps it onto branches, with each pair's joint the product of its two marginals.
   - **full classifier:** `models/full_classifier.joblib`, an independent LightGBM model for non-mutual targets and a 4-class LightGBM pair model for mutual pairs. LightGBM handles nulls itself, so the fill question does not apply to it.
3. **Branches.** A target is mutual if its group over (`scenario_id`, `drop_id`, `nn_norm_range_sep`) has size 2 (`indep_mutual_split`). Every target with a null separation is alone in its drop, so all 2,035 of them are on the **non-mutual** branch. `build_eval` gives each target its marginal P(detected), `p_point` (for pairs: P(a) = p₂ + p₃, P(b) = p₁ + p₃), and the per-pair one-hot 4-class outcome.

### Part A: Brier (as in `detection/brier`)

`add_brier` → `score_models(..., n_bins = 15, n_boot = 1000, seed = 42, ref = "constant", alpha = 0.05)` and `brier_null_models(..., n_sims = 1000, seed = 42)`.
- **Per branch** (`branch_metrics`):
  - Brier on the per-target marginals
  - Murphy reliability, resolution and uncertainty with 15 equal-mass bins and ties merged
  - AUROC
  - noise floor, mean p(1 − p)
  - on mutual only, the 4-class joint Brier and its noise floor 1 − Σp²
- **Scene bootstrap** (`scene_bootstrap`): 1000 resamples of whole scenes, `default_rng(42)`. Every model gets the same resamples, so the BSS CIs are paired. BSS = 1 − BS_model / BS_constant, per branch and for the joint.
- **MC null Brier** (`mc_null_brier_branches`):
  - 1000 label sets simulated from each model's own samplers (`FullClassifier.sample` + `reassemble`, `default_rng(42)`)
  - each set is scored against the model's fixed probabilities
  - two-sided p = min(1, 2 · min(p_upper, p_lower)), floor 2/1001 ≈ 0.0020
  - stored per cell: null mean, sd and 2.5–97.5% range, excess (observed − null mean), z and p
- **Tables:** `scores`, `mc_null`, and `table_1` (Brier / BSS / AUROC with CIs, plus the Brier null p).

### Part B: ECE MC null (as in `detection/ece_mc_null`)

`add_ece` → `ece_models(..., n_bins = 15, n_sims = 1000, seed = 42)` → `mc_null_ece_branches`.
- ECE per branch: 15 equal-mass bins by position on sorted p, ties not merged.
- One-sided p = (1 + #{null ECE ≥ observed}) / 1001, floor 1/1001 ≈ 0.0010.
- The Brier null uses the same seed and sampler calls, so both nulls are scored on the same simulated label sets.
- **Stored:** the table `ece_null` (ECE, null mean, null 95th percentile, p), headline numbers `ece`, `ece_null_95` and `ece_p_value`, and one histogram figure per model and branch.

### Part C: C2ST (as in `detection/c2st`)

`add_c2st` → `c2st_models(..., n_null = 50, n_folds = 5, seed = 42)` → `run_c2st`.
- **Rows:** each test target gives one real row and one simulated row. Each row has the 21 `IndepFeature` columns, `detected` (ISAC or simulated), and `nn_detected`, the partner's outcome from the same frame (null for non-mutual targets). The discriminator sees the raw separations with their nulls, not the MLP's filled values.
- **Discriminator:** LightGBM (`C2ST_PARAMS`, 200 rounds, `seed = 42`, 6 threads) with `GroupKFold(5)` by scene. Its out-of-fold AUC is the statistic.
- **Null:** 50 fits of the same discriminator on two independent simulated draws. One-sided p = (1 + #{null AUC ≥ observed}) / 51, floor ≈ 0.0196. `default_rng(42)` restarts for each model.
- **Stored:** the table `c2st` (auc, acc, null_mean, null_95, p_value), all null AUCs (`c2st_null_aucs`), the gain of every input per model (`c2st_importance_<model>`), and a null histogram and importance plot per model.

## Expectation

**Effect sizes.** For each part, read the statistic itself:
- **Brier:** the Brier and BSS, and for the null, the excess in Brier units (z to compare cells once p is at its floor).
- **ECE:** the ECE in probability units.
- **C2ST:** the out-of-fold AUC, against the null's range.

With 4,146–9,914 targets per branch and 19,828 discriminator rows, p-values will often sit at their floors. They can't rank models that are both at the floor.

**What the max fill should change.** The old MLP already had two ways to recognise an isolated target: the missing-value flags, and `n_targets = 1`, which marks exactly the same rows. So the max fill gives the network little new information. What it changes is where isolated targets sit on the separation scale. They move from the middle (the mean) to the far end (the max), so any learned trend of "farther neighbour, more detectable" now carries over to them smoothly.
- **Non-mutual and pooled branches.** All affected test targets are non-mutual, so any real effect should show on these two branches.
- **Mutual branch.** Mutual targets always have a neighbour, so their inputs are unchanged. Their predictions still move a little, because the network is refit with shared weights.
- **Expected size.** Expect a small change. A large one, such as the MLP's non-mutual Brier or ECE moving by more than the gap between the MLP and Ours, would mean the mean imputation was hurting the old MLP despite the flags.

**Against the separate runs.** For the MLP and Ours rows, compare with:
- `detection/brier` 2026-12-19_212853 and `detection/ece_mc_null` 2026-12-19_212953. Their Ours rows should match this run exactly, since it's the same file and seeds.
- `detection/c2st` 2026-12-19_222815, which used this run's constant and Ours, so only the MLP differs.

The earlier brier and ECE runs used the one-rate `ConstantClassifier`. Their constant rows and all BSS values are not comparable with this run.

**Per part, as in the separate contexts:**
- **Brier.** A good model has a lower Brier than the constant on every branch, a clearly positive BSS, a high AUROC, and an MC null excess near 0. A positive excess means overconfident, negative means underconfident. The mutual per-target columns can't see the pair joint; only the joint Brier can.
- **ECE.** A good model has a small ECE on every branch, inside its null's range. The constant's ECE on a branch is at least the gap between its training rate and the branch's test rate.
- **C2ST.** A good model has an AUC inside its null's range. The constant should be the most separated, and if it isn't, the discriminator is too weak. If the max-filled MLP's AUC moves toward Ours', the old MLP's C2ST gap came partly from isolated targets, and the importance of `nn_norm_*` and `n_targets` should drop.

## Caveats

- **One refit can't separate the fill effect from refit noise.** `MLP_maxfill.joblib` is a new training run: same seed and rows, but 21 inputs instead of 23, so its weights start from a different random draw and follow a different optimisation path. Part of any difference from `MLP.joblib` is ordinary refit variation, not the fill. Several seeds per variant would be needed to separate the two.
- **The fill value comes from the MLP's fit rows.** It is the max over the 32,198 inner-split rows, recorded in `spec.json` under the MLP's `fitted.fill_values`, not over the whole training side. No test rows are used.
- **The C2ST discriminator doesn't see the fill.** It reads the raw features with their nulls. Only the MLP's predictions, and so its simulated detections, change.
- **The constant ignores features, and Ours uses LightGBM's own null handling.** Neither is affected by the fill.
- **The ECE run's caveats apply.** Ties are not merged in `ece`, so the constant's ECE also measures label variation between chunks of tied predictions. The finite-sample ECE depends on branch size, so compare models on the same branch, not branches with each other.
- **The Brier run's caveats apply.** The constant reference knows the branch, so BSS credits feature use only. The Murphy decomposition is approximate. Bootstrap CI width depends on the number of test scenes. The MLP's joint null tests calibration and independence together.
- **The C2ST run's caveats apply.** p floor 1/51 and step size of about 0.02. One observed draw per model. No scene-level CI. Training pairs are included in both orders (intended).
- **MC null assumptions.** Targets are simulated as independent given their probabilities, and pairs from each model's joint. Correlation within a drop beyond that would make the nulls too narrow.
- **Split reproducibility.** The held-out set is rebuilt from a polars hash of (`scenario_id`, `drop_id`). A different polars version or feature cache from training time could change the split. `models/train_manifest.json` records both, and `data.md` should confirm the run matches.
- **Model provenance.** Check the sha256 of `branch_rate.joblib`, `MLP_maxfill.joblib` and `full_classifier.joblib` in `spec.json`. `MLP_maxfill.joblib` was fit on 2026-12-19, and `full_classifier.joblib` is the clean retrain of commit 9ea1730.
- **Run time.** For each model, the record simulates 1,000 label sets for each of the two MC nulls and 101 draws for the C2ST, and fits 51 discriminators (153 in all). Expect about 6 minutes.

## Review notes

_Reviewer notes go here._
