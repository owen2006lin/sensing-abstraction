---
suite: detection
test: combined_extreme
script: scripts/detection_testing.py
status: verified
author: claude-opus-5-5
written: 2026-12-19T23:02:08
reviewed: 2026-12-19T23:02:42
source: src/evaluation/contexts/detection/combined_extreme.md
source_sha256: 0a1b36ef814acf5089e98d3c74bf2623117ca4f73ac025d401a4d06e53e719e4
---

# detection / combined_extreme

## What

This test runs the three detection tests (`brier`, `ece_mc_null` and `c2st`) in one record on a feature cache rebuilt so that **isolated targets get extreme neighbour features**. All three models are retrained on that cache.

**Motivation.** A design choice from July, before this repo: isolated targets should be treated as having the most separation. A target with no neighbour should look to a model like one whose neighbour is as far away as possible, so isolation is the limit of large separation, not a separate category. `src/feature_building/nn.py` was written to do this. It fills a missing neighbour with "infinitely far" values: 1e3 for `nn_norm_range_sep` and `nn_norm_ang_sep`, 1e4 m for distances, 180° for angles.

**What went wrong.** The fill never reached the data. `scripts/build_dataset.py` calls `load_raw()`, which turns every NaN into null, before `build_nn_features` runs. That function used `fill_nan`, which leaves nulls alone. So the cache every model has used so far stores null for all isolated targets, and each model has handled the nulls its own way:
- the LightGBM models learn which branch missing values go to at each split
- every MLP used mean imputation plus a missing-value flag

`nn.py` now fills nulls as well. The fill is applied directly, with no missing-value flag.

**The question.** With isolation encoded as maximum separation, as designed, how do Ours, the MLP and the constant compare on:
- the proper scoring rules (Brier, BSS, AUROC, MC null on the Brier)
- calibration (ECE, MC null)
- how distinguishable their simulated detections are from the real ones (C2ST)

## How

`uv run python -m scripts.detection_testing --tests extreme` calls `run_extreme` in `scripts/detection_testing.py`.
- It rebuilds the test split from the new cache (`load_test_split(EXTREME_CACHE_PATH)`) and loads the three models from their new files (`cached_models(..., constant_path = EXTREME_BRANCH_RATE_PATH, mlp_path = EXTREME_MLP_PATH)`).
- It records the data and model facts (`record_spec`, including the cache's sha256).
- Then it runs `add_brier`, `add_ece` and `add_c2st` into one `TestRecord("detection", "combined_extreme")`. These are the same functions and settings as the separate records (`settings.brier`, `settings.ece`, `settings.c2st`). The fill values are stored under `settings.isolated_target_fill` and the cache path under `settings.feature_cache`.
- It writes no loose CSVs.

### Data

1. **Feature cache.** `uv run python -m scripts.build_dataset --cache-dir data/feature_cache_extreme/` rebuilt every cache from `data/raw` with the corrected `build_nn_features`. The models read `data/feature_cache_extreme/full_class_features.csv`, sha256 `311fca8c…1fbbe`.
   - Compared cell by cell with the current `data/feature_cache/full_class_features.csv` (sha256 `89d2f253…8fd5`), it has the same 49,999 rows in the same order and the same columns.
   - Exactly 20,000 cells differ: `nn_norm_range_sep` and `nn_norm_ang_sep` of the 10,000 targets with `n_targets = 1`, which go from null to 1000.0. No nulls remain.
   - The current cache and models are untouched.
2. **Split.** `group_split(..., test_size = 0.2, random_state = 42)`, grouped by a polars hash of (`scenario_id`, `drop_id`). The keys are unchanged, so the split is the same: 9,914 test targets (4,146 non-mutual, 2,884 mutual pairs), identical rows to the earlier runs. Of the non-mutual test targets, 2,035 are isolated and now carry the fill.
3. **Branches.** A target is mutual if its group over (`scenario_id`, `drop_id`, `nn_norm_range_sep`) has size 2. An isolated target is alone in its drop, so the branch of every target is unchanged.

### Models, all trained on the new cache

- **full classifier:** `models/extreme/full_classifier.joblib`, trained by `uv run python -m scripts.train --only detection --cache-dir data/feature_cache_extreme/ --out models/extreme`.
  - Same recipe as the clean retrain: CPU, deterministic, fit part and early-stopping part from a group split of the training side. The training record is `models/extreme/train_manifest.json`.
  - The independent model sees 1000.0 instead of null for isolated targets, and its best iteration changes from 75 to 99.
  - The pair model's inputs are unchanged, since mutual targets always have a neighbour. Its best iteration stays 174.
- **mlp (B4):** `src/evaluation/baselines/models/extreme/MLP.joblib`, fit by `fit_detection_baselines` in `detection_tests.py` with the same recipe as `MLP.joblib`: `baseline_labels`, inner group split of the training side, 32,198 fit rows, `MLP_PARAMS`, sklearn early stopping on a random 10%.
  - With no nulls, the imputer does nothing and adds no flags: 21 inputs.
  - Isolated targets enter the scaler at 1000.0.
  - Pairs are simulated from the product of the two marginals.
- **constant:** `src/evaluation/baselines/models/extreme/branch_rate.joblib`, fit the same way. It uses only labels and branches, so it comes out byte-identical to `branch_rate.joblib` (sha256 `d3edfe10…2f3f`).

### The three parts (as in the separate contexts)

- **Brier** (`add_brier`):
  - per branch: Brier, Murphy terms, AUROC and noise floor
  - mutual joint Brier
  - scene bootstrap with 1000 resamples, `default_rng(42)`, paired across models; BSS against the constant
  - MC null Brier: 1000 sets simulated from each model, two-sided p, floor 2/1001
  - tables `scores`, `mc_null`, `table_1`
- **ECE** (`add_ece`):
  - 15 equal-mass bins, ties not merged
  - MC null with 1000 sets on the same simulated label sets as the Brier null, one-sided p, floor 1/1001
  - table `ece_null`, one figure per model and branch
- **C2ST** (`add_c2st`):
  - real vs simulated rows of the 21 `IndepFeature` columns + `detected` + `nn_detected`
  - LightGBM with `GroupKFold(5)` by scene; out-of-fold AUC
  - 50 null fits on pairs of simulated draws, one-sided p, floor 1/51
  - tables `c2st`, `c2st_null_aucs`, `c2st_importance_<model>`, and figures
  - The discriminator now also sees 1000.0, not null, for isolated targets. It is a tree model, so for it the two are interchangeable.

## Expectation

**Effect sizes.** Read the statistic itself:
- **Brier:** the Brier and BSS, and for the null, the excess with z.
- **ECE:** the ECE in probability units.
- **C2ST:** the AUC against its null range.

Many p-values will sit at their floors, so they can't rank models that are both at the floor.

**Ours.** For a tree, a fill above every observed value means "missing always goes with the largest separations" at every split. Before, the model learned the direction split by split. So the fill constrains Ours, and only on non-mutual isolated targets.
- If isolation really behaves like maximum separation, Ours should change little, or improve on non-mutual.
- If its learned missing directions were capturing something else, it will get worse on non-mutual.
- Mutual should be essentially unchanged, since the pair model's inputs didn't change.

**MLP.** In `combined_detection`, filling with the training max (534.78 / 10.21) without flags cost the MLP resolution, most on mutual. A likely cause is that the fill inflates the standard deviation the scaler divides by, squeezing real separations together.
- 1000.0 is further out than that max, so expect the same effect, possibly stronger: higher Brier and lower AUROC than the mean-imputed, flagged MLP, mostly on mutual.
- If instead the MLP comes out close to the flagged version, the squeezing explanation is wrong or minor.

**Constant.** Identical file, so its rows should match `combined_detection` exactly. That also serves as a check that the data and split are unchanged.

**Comparisons.**
- **Against `combined_detection` 2026-12-19_224802** (same constant, max-filled MLP, Ours on nulls): the MLP rows compare two fill values without flags, and the Ours rows compare learned missing handling with the designed fill.
- **Against the separate runs** (`detection/brier` 2026-12-19_212853, `detection/ece_mc_null` 2026-12-19_212953, `detection/c2st` 2026-12-19_222815): the MLP rows compare against the mean-imputed, flagged MLP.

The earlier brier and ECE runs used the one-rate constant, so their constant rows and BSS values are not comparable.

**Per part:**
- **Brier.** A good model has a lower Brier than the constant on every branch, a clearly positive BSS, a high AUROC, and an MC null excess near 0. A positive excess means overconfident, negative means underconfident. Only the joint Brier sees the pair coupling.
- **ECE.** A good model has a small ECE on every branch, inside its null's range.
- **C2ST.** A good model has an AUC inside its null's range. The constant should be the most separated.

## Caveats

- **Two things change at once for Ours and the MLP.** Each is both retrained and given new inputs. The data change is confined to the isolated targets' two columns, but a retrain also brings ordinary fit-to-fit variation, which one fit per model can't separate from the effect of the fill.
  - For Ours, the training is deterministic on CPU, but the order of feature columns varies between processes. `process_classifier_features` and `load_class` build the column list from a Python `set`, so retrains aren't byte-identical even on the same data. Earlier retrains on the same data gave identical scores to 4–5 decimal places.
- **The MLP's scaling.** At 1000.0, the fill is roughly twice the largest observed `nn_norm_range_sep` and about 100 times the largest `nn_norm_ang_sep`. A `StandardScaler` therefore puts the isolated targets far from everything else and squeezes the real separations together. This is a property of the designed encoding combined with this MLP architecture, not a bug in the run.
- **Only this cache and these models change.** The current `data/feature_cache/`, `models/full_classifier.joblib` and baseline files are unchanged. The position pipeline is not part of this test, although its caches in `data/feature_cache_extreme/` were rebuilt too. `scripts/train.py --rebuild-features` still rebuilds into `data/feature_cache/`, so running it would overwrite the current cache with the fill applied.
- **Inherited caveats.**
  - ECE ties are not merged, so the constant's ECE also contains label variation between tied chunks.
  - The constant reference knows the branch, so BSS credits feature use only.
  - The Murphy decomposition is approximate.
  - Bootstrap CI width depends on the number of test scenes.
  - The MLP's joint null tests calibration and independence together.
  - The C2ST p floor is 1/51, with one observed draw per model and no scene-level CI.
  - Training pairs appear in both orders (intended).
  - The MC nulls assume targets are independent given their probabilities.
- **Split reproducibility.** The split is rebuilt from a polars hash of (`scenario_id`, `drop_id`). `models/extreme/train_manifest.json` records the polars version and cache sha256 used in training, and `data.md` should confirm the run matches.
- **Model provenance.** Check the sha256 of all three model files in `spec.json`:
  - `models/extreme/full_classifier.joblib`: `42dae818…78abba`
  - `extreme/MLP.joblib`: `b52018fe…5799`
  - `extreme/branch_rate.joblib`: `d3edfe10…2f3f`

  All were fit on 2026-12-19 from uncommitted code.
- **Run time** is about 6 minutes.

## Review notes

_Reviewer notes go here._
