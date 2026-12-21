# detection / combined_extreme : 2026-12-19_230828_9ea1730-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-19T23:02:08 | 2026-12-19T23:02:42 |
| Data and split | written | claude-opus-5-5 | 2026-12-19T23:09:48 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-19T23:18:45 | 2026-12-19T23:19:17 |

| key | value |
|---|---|
| created | 2026-12-19T23:08:28 |
| previous run | – |
| exact rerun of | – |

**Computed notes**

- MC null Brier p value at its floor 2/(1000 + 1) = 0.0020 for: mlp mutual brier, mlp mutual brier_joint, full classifier non_mutual brier, full classifier mutual brier, full classifier pooled brier, full classifier mutual brier_joint.
- 'constant' is the BSS reference, so its bss is 0 with CI [0, 0] by construction.
- constant predicts 0.9245 for every non mutual target and the pair outcome frequencies [0.0070, 0.1097, 0.1097, 0.7737] for every mutual pair (marginal 0.8833), so its AUROC is 0.5 within each branch; pooled it separates the two branches only. Test detection rate: non_mutual 0.9313, mutual 0.8776, pooled 0.9000.
- Murphy rel - res + unc differs from the Brier score by at most 4.03e-03 (within bin variance dropped, 15 equal mass bins).
- MC null ECE p value at its floor 1/(1000 + 1) = 0.0010 for: constant non_mutual, constant mutual, constant pooled, full classifier mutual.
- constant predicts 0.9245 for every non mutual target and the pair outcome frequencies [0.0070, 0.1097, 0.1097, 0.7737] for every mutual pair (marginal 0.8833). ece() does not merge tied predictions, so within a branch its 15 bins are arbitrary but fixed chunks of one value (argsort order of ties, the same in every null draw).
- C2ST p value at its floor 1/(50 + 1) = 0.0196 for: constant, mlp, full classifier.
- constant: detected rank 5 of 23, nn_detected rank 6 of 23 by gain; null AUC range [0.4948, 0.5063].
- mlp: detected rank 11 of 23, nn_detected rank 12 of 23 by gain; null AUC range [0.4950, 0.5065].
- full classifier: detected rank 14 of 23, nn_detected rank 16 of 23 by gain; null AUC range [0.4930, 0.5053].
- constant predicts 0.9245 for every non mutual target and the pair outcome frequencies [0.0070, 0.1097, 0.1097, 0.7737] for every mutual pair (marginal 0.8833), so its simulated detections ignore every feature.
- Run from a working tree with uncommitted changes (spec.json environment.git lists the changed files).

## 1. Context

### What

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

### How

`uv run python -m scripts.detection_testing --tests extreme` calls `run_extreme` in `scripts/detection_testing.py`.
- It rebuilds the test split from the new cache (`load_test_split(EXTREME_CACHE_PATH)`) and loads the three models from their new files (`cached_models(..., constant_path = EXTREME_BRANCH_RATE_PATH, mlp_path = EXTREME_MLP_PATH)`).
- It records the data and model facts (`record_spec`, including the cache's sha256).
- Then it runs `add_brier`, `add_ece` and `add_c2st` into one `TestRecord("detection", "combined_extreme")`. These are the same functions and settings as the separate records (`settings.brier`, `settings.ece`, `settings.c2st`). The fill values are stored under `settings.isolated_target_fill` and the cache path under `settings.feature_cache`.
- It writes no loose CSVs.

#### Data

1. **Feature cache.** `uv run python -m scripts.build_dataset --cache-dir data/feature_cache_extreme/` rebuilt every cache from `data/raw` with the corrected `build_nn_features`. The models read `data/feature_cache_extreme/full_class_features.csv`, sha256 `311fca8c…1fbbe`.
   - Compared cell by cell with the current `data/feature_cache/full_class_features.csv` (sha256 `89d2f253…8fd5`), it has the same 49,999 rows in the same order and the same columns.
   - Exactly 20,000 cells differ: `nn_norm_range_sep` and `nn_norm_ang_sep` of the 10,000 targets with `n_targets = 1`, which go from null to 1000.0. No nulls remain.
   - The current cache and models are untouched.
2. **Split.** `group_split(..., test_size = 0.2, random_state = 42)`, grouped by a polars hash of (`scenario_id`, `drop_id`). The keys are unchanged, so the split is the same: 9,914 test targets (4,146 non-mutual, 2,884 mutual pairs), identical rows to the earlier runs. Of the non-mutual test targets, 2,035 are isolated and now carry the fill.
3. **Branches.** A target is mutual if its group over (`scenario_id`, `drop_id`, `nn_norm_range_sep`) has size 2. An isolated target is alone in its drop, so the branch of every target is unchanged.

#### Models, all trained on the new cache

- **full classifier:** `models/extreme/full_classifier.joblib`, trained by `uv run python -m scripts.train --only detection --cache-dir data/feature_cache_extreme/ --out models/extreme`.
  - Same recipe as the clean retrain: CPU, deterministic, fit part and early-stopping part from a group split of the training side. The training record is `models/extreme/train_manifest.json`.
  - The independent model sees 1000.0 instead of null for isolated targets, and its best iteration changes from 75 to 99.
  - The pair model's inputs are unchanged, since mutual targets always have a neighbour. Its best iteration stays 174.
- **mlp (B4):** `src/evaluation/baselines/models/extreme/MLP.joblib`, fit by `fit_detection_baselines` in `detection_tests.py` with the same recipe as `MLP.joblib`: `baseline_labels`, inner group split of the training side, 32,198 fit rows, `MLP_PARAMS`, sklearn early stopping on a random 10%.
  - With no nulls, the imputer does nothing and adds no flags: 21 inputs.
  - Isolated targets enter the scaler at 1000.0.
  - Pairs are simulated from the product of the two marginals.
- **constant:** `src/evaluation/baselines/models/extreme/branch_rate.joblib`, fit the same way. It uses only labels and branches, so it comes out byte-identical to `branch_rate.joblib` (sha256 `d3edfe10…2f3f`).

#### The three parts (as in the separate contexts)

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

### Expectation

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

### Caveats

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

### Review notes

_Reviewer notes go here._

## 2. Spec

### Settings

| setting | value |
|---|---|
| brier | n_bins: 15, n_boot: 1000, bootstrap_seed: 42, alpha: 0.05, reference: constant, branches: non_mutual, mutual, pooled, bootstrap_groups: (scenario_id, drop_id), n_null_sims: 1000, null_seed: 42, null_p: two sided |
| ece | n_bins: 15, binning: equal mass on sorted p, branches: non_mutual, mutual, pooled, n_null_sims: 1000, null_seed: 42, null_p: one sided (null >= observed) |
| c2st | n_null: 50, n_folds: 5, fold_groups: (scenario_id, drop_id), seed: 42, num_boost_round: 200, discriminator_params: objective: binary, metric: auc, learning_rate: 0.05, num_leaves: 31, min_data_in_leaf: 50, feature_fraction: 0.8, bagging_fraction: 0.8, bagging_freq: 1, lambda_l2: 1, verbosity: -1, seed: 42, device: cpu, num_threads: 6, features: bistatic_range_m, log_R, az_off_boresight, rx_elevation_deg, radial_velocity, abs_bistatic_doppler_hz, speed, abs_frac_u, abs_frac_v, n_mpc, rss_max, rss_total_db, k_factor_db, dom_excess_delay, rms_delay_spread, aoa_spread_w, zoa_spread_w, first_rss_minus_dom, n_targets, nn_norm_range_sep, nn_norm_ang_sep, detected, nn_detected, null_p: one sided (null >= observed) |
| feature_cache | data/feature_cache_extreme/ |
| isolated_target_fill | nn_norm_range_sep: 1000, nn_norm_ang_sep: 1000 |

### Data facts

| split | rows | n_scenarios | n_drops | targets_per_drop | n_non_mutual_targets | n_mutual_targets | n_mutual_pairs | detection_rate |
|---|---|---|---|---|---|---|---|---|
| train | 40085 | 5 | 18266 | 1: 7965, 2: 3984, 3: 2705, 4: 2023, 5: 1589 | – | – | – | – |
| test | 9914 | 5 | 4567 | 1: 2035, 2: 1016, 3: 628, 4: 477, 5: 411 | 4146 | 5768 | 2884 | non_mutual: 0.9313, mutual: 0.8776, pooled: 0.9 |

### Models

| model | class | file | sha256 | modified |
|---|---|---|---|---|
| constant | BranchRateClassifier | src/evaluation/baselines/models/extreme/branch_rate.joblib | d3edfe1048c1 | 2026-12-19T23:00:20 |
| mlp | MLP | src/evaluation/baselines/models/extreme/MLP.joblib | b52018fe3745 | 2026-12-19T23:00:20 |
| full classifier | FullClassifier | models/extreme/full_classifier.joblib | 42dae818a692 | 2026-12-19T23:00:00 |

<details><summary>model settings</summary>

```json
{
  "constant": {
    "class": "src.evaluation.baselines.detection_classes.BranchRateClassifier",
    "settings": {
      "match_cols": [
        "scenario_id",
        "drop_id",
        "nn_norm_range_sep"
      ]
    },
    "fitted": {
      "non_mutual_rate": 0.9245001492091913,
      "pair_freqs": [
        0.007023518144088539,
        0.1096626582952006,
        0.1096626582952006,
        0.7736511652655103
      ]
    },
    "role": "paper Constant, BSS reference: non mutual training rate, pairs from training outcome frequencies"
  },
  "mlp": {
    "class": "src.evaluation.baselines.detection_classes.MLP",
    "params": {
      "hidden_layer_sizes": [
        64,
        64
      ],
      "activation": "tanh",
      "learning_rate_init": 0.001,
      "batch_size": 512,
      "max_iter": 200,
      "early_stopping": true,
      "validation_fraction": 0.1,
      "n_iter_no_change": 20,
      "random_state": 42
    },
    "settings": {
      "features": [
        "bistatic_range_m",
        "log_R",
        "az_off_boresight",
        "rx_elevation_deg",
        "radial_velocity",
        "abs_bistatic_doppler_hz",
        "speed",
        "abs_frac_u",
        "abs_frac_v",
        "n_mpc",
        "rss_max",
        "rss_total_db",
        "k_factor_db",
        "dom_excess_delay",
        "rms_delay_spread",
        "aoa_spread_w",
        "zoa_spread_w",
        "first_rss_minus_dom",
        "n_targets",
        "nn_norm_range_sep",
        "nn_norm_ang_sep"
      ]
    },
    "fitted": {
      "pipeline": {
        "class": "sklearn.pipeline.Pipeline",
        "steps": {
          "simpleimputer": {
            "class": "sklearn.impute._base.SimpleImputer",
            "params": {
              "add_indicator": true,
              "copy": true,
              "fill_value": null,
              "keep_empty_features": false,
              "missing_values": null,
              "strategy": "mean"
            },
            "fitted": {
              "n_features_in_": 21
            }
          },
          "standardscaler": {
            "class": "sklearn.preprocessing._data.StandardScaler",
            "params": {
              "copy": true,
              "with_mean": true,
              "with_std": true
            },
            "fitted": {
              "n_features_in_": 21
            }
          },
          "mlpclassifier": {
            "class": "sklearn.neural_network._multilayer_perceptron.MLPClassifier",
            "params": {
              "activation": "tanh",
              "alpha": 0.0001,
              "batch_size": 512,
              "beta_1": 0.9,
              "beta_2": 0.999,
              "early_stopping": true,
              "epsilon": 1e-08,
              "hidden_layer_sizes": [
                64,
                64
              ],
              "learning_rate": "constant",
              "learning_rate_init": 0.001,
              "max_fun": 15000,
              "max_iter": 200,
              "momentum": 0.9,
              "n_iter_no_change": 20,
              "nesterovs_momentum": true,
              "power_t": 0.5,
              "random_state": 42,
              "shuffle": true,
              "solver": "adam",
              "tol": 0.0001,
              "validation_fraction": 0.1,
              "verbose": false,
              "warm_start": false
            },
            "fitted": {
              "classes_": [
                0,
                1
              ],
              "n_features_in_": 21
            }
          }
        }
      }
    },
    "role": "B4 trained on the extreme fill cache (no nulls, so no imputation or flags), pairs as product of marginals"
  },
  "full classifier": {
    "class": "src.components.detection.FullClassifier",
    "settings": {
      "match_cols": [
        "scenario_id",
        "drop_id",
        "nn_norm_range_sep"
      ],
      "indep_callbacks": [
        {
          "type": "EarlyStoppingCallback",
          "stopping_rounds": 200,
          "first_metric_only": false,
          "min_delta": 0.0
        },
        {
          "type": "LogEvaluationCallback",
          "period": 20
        }
      ],
      "pair_callbacks": [
        {
          "type": "EarlyStoppingCallback",
          "stopping_rounds": 200,
          "first_metric_only": false,
          "min_delta": 0.0
        },
        {
          "type": "LogEvaluationCallback",
          "period": 20
        }
      ]
    },
    "parts": {
      "indep_model": {
        "class": "src.components.detection.IndepClassifier",
        "params": {
          "objective": "binary",
          "metric": [
            "auc",
            "average_precision"
          ],
          "learning_rate": 0.03,
          "num_leaves": 63,
          "min_data_in_leaf": 50,
          "feature_fraction": 0.65,
          "bagging_fraction": 0.8,
          "bagging_freq": 1,
          "lambda_l2": 1.0,
          "verbosity": -1,
          "seed": 42,
          "num_boost_round": 5000,
          "device": "cpu",
          "deterministic": true,
          "force_row_wise": true
        },
        "fitted": {
          "best_iteration": 99,
          "num_trees": 99,
          "features": [
            "bistatic_range_m",
            "log_R",
            "az_off_boresight",
            "rx_elevation_deg",
            "radial_velocity",
            "abs_bistatic_doppler_hz",
            "speed",
            "abs_frac_u",
            "abs_frac_v",
            "n_mpc",
            "rss_max",
            "rss_total_db",
            "k_factor_db",
            "dom_excess_delay",
            "rms_delay_spread",
            "aoa_spread_w",
            "zoa_spread_w",
            "first_rss_minus_dom",
            "n_targets",
            "nn_norm_range_sep",
            "nn_norm_ang_sep"
          ]
        }
      },
      "pair_model": {
        "class": "src.components.detection.PairClassifier",
        "params": {
          "objective": "multiclass",
          "num_class": 4,
          "metric": "multi_logloss",
          "learning_rate": 0.03,
          "num_leaves": 63,
          "min_data_in_leaf": 50,
          "feature_fraction": 0.65,
          "bagging_fraction": 0.8,
          "bagging_freq": 1,
          "lambda_l2": 1.0,
          "verbosity": -1,
          "seed": 42,
          "num_boost_round": 5000,
          "device": "cpu",
          "deterministic": true,
          "force_row_wise": true
        },
        "fitted": {
          "best_iteration": 174,
          "num_trees": 696,
          "features": [
            "bistatic_range_m_a",
            "bistatic_range_m_b",
            "rx_elevation_deg_a",
            "rx_elevation_deg_b",
            "log_R_a",
            "log_R_b",
            "az_off_boresight_a",
            "az_off_boresight_b",
            "radial_velocity_a",
            "radial_velocity_b",
            "abs_bistatic_doppler_hz_a",
            "abs_bistatic_doppler_hz_b",
            "speed_a",
            "speed_b",
            "abs_frac_u_a",
            "abs_frac_u_b",
            "abs_frac_v_a",
            "abs_frac_v_b",
            "n_mpc_a",
            "n_mpc_b",
            "rss_max_a",
            "rss_max_b",
            "rss_total_db_a",
            "rss_total_db_b",
            "k_factor_db_a",
            "k_factor_db_b",
            "dom_excess_delay_a",
            "dom_excess_delay_b",
            "rms_delay_spread_a",
            "rms_delay_spread_b",
            "aoa_spread_w_a",
            "aoa_spread_w_b",
            "zoa_spread_w_a",
            "zoa_spread_w_b",
            "first_rss_minus_dom_a",
            "first_rss_minus_dom_b",
            "n_targets",
            "nn_norm_range_sep",
            "nn_norm_ang_sep"
          ]
        }
      }
    },
    "role": "ours"
  }
}
```

</details>

### Other facts

| fact | value |
|---|---|
| feature_file | path: data/feature_cache_extreme/full_class_features.csv, sha256: 311fca8c2f0139a56695caa681c5cbaf601ccbbb6dad6a2e8a4595af54a1fbbe |
| split | method: GroupShuffleSplit by (scenario_id, drop_id) via group_split, test_size: 0.2, random_state: 42 |

### Environment

| key | value |
|---|---|
| commit | 9ea1730 (main) |
| uncommitted changes | yes, 9 files, sha256 e94747e1312c |
| untracked files | 7 |
| python | 3.12.3 |
| packages | numpy 2.5.2, polars 1.44.1, scikit-learn 1.9.0, lightgbm 4.7.0.99, plotly 7.0.0, kaleido 1.5.2, scipy 1.18.1, shap 0.52.0 |
| platform | Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| timestamp | 2026-12-19T23:08:28 |

### Data and split (agent)

#### Dataset

The loader is `load_class(path = "data/feature_cache_extreme/")` in `src/data/load.py`. It reads `data/feature_cache_extreme/full_class_features.csv`, sha256 `311fca8c…1fbbe` (`spec.json` extra.feature_file). This is the same file hash `models/extreme/train_manifest.json` records for training this run's full classifier.

**The cache.** It was built by `uv run python -m scripts.build_dataset --cache-dir data/feature_cache_extreme/` from `data/raw`, using the corrected `build_nn_features`, which now fills nulls as well as NaN. Isolated targets (no neighbour in the drop) get `nn_norm_range_sep` = `nn_norm_ang_sep` = 1000.0 (`spec.json` settings.isolated_target_fill). Before writing the context, I compared it cell by cell with `data/feature_cache/full_class_features.csv` (sha256 `89d2f253…8fd5`):
- same 49,999 rows in the same order, same columns
- exactly 20,000 cells differ: those two columns for the 10,000 targets with `n_targets = 1`, null → 1000.0
- no nulls remain

That comparison was a check before the run, not part of this record.

One row is one target in one drop. The keys are `scenario_id`, `drop_id`, `target_id`, and the label is `detected` (0/1). A target is **mutual** if its group over (`scenario_id`, `drop_id`, `nn_norm_range_sep`) has exactly 2 rows. Otherwise it is **non-mutual**. An isolated target is alone in its drop, so it stays non-mutual with the fill. Mutual targets are also scored and simulated as pairs.

**C2ST rows.** Each test target gives one real and one simulated row with 23 inputs (`settings.c2st.features`): the 21 `IndepFeature` columns (with the fill), `detected`, and `nn_detected` (the partner's outcome, null for non-mutual targets). That makes 19,828 rows per discriminator fit.

#### Split

`group_split(tags, labels, features, return_tags = True)` is a single `GroupShuffleSplit` with `test_size = 0.2`, `random_state = 42` (`spec.json` extra.split), on the new cache. The keys and row order are unchanged from the current cache, so the split is the same as in the earlier detection runs.

- **Train side (40,085 rows).** Used only to train the models, before this run.
  - The full classifier was trained by `scripts/train.py --cache-dir data/feature_cache_extreme/` on a second group split of this side: 32,198 fit rows and 7,887 early-stopping rows (`models/extreme/train_manifest.json`).
  - The MLP and the constant were fit by `fit_detection_baselines` on the first part of the inner group split.
- **Test side (9,914 rows).** Every metric, bootstrap resample, simulated label set and C2ST row comes from these rows only.

**Resampling and folds inside the test:**
- **Brier:** 1000 scene-bootstrap resamples, whole scenes with replacement.
- **Brier and ECE nulls:** 1000 simulated label sets each.
- **C2ST:** `GroupKFold(n_splits = 5)` by scene for every discriminator, with a target's real and simulated rows always in the same fold. 50 null fits per model.

#### Groups and seeds

- **Split groups:** a polars hash of the struct (`scenario_id`, `drop_id`). This run used polars 1.44.1, the same version as `models/extreme/train_manifest.json`.
- **Split seed:** `random_state = 42`, for both the test split and the inner split.
- **Model training seeds:**
  - LightGBM `seed = 42` for both full-classifier parts, `deterministic = true`, CPU.
  - MLP `random_state = 42`.
  - The constant has no randomness.
- **Scene bootstrap:** `default_rng(42)`, with the same resamples for every model. Groups are (`scenario_id`, `drop_id`).
- **MC nulls:** `default_rng(42)`, with the same sampler calls for the Brier and ECE nulls.
- **C2ST:**
  - `default_rng(42)` restarts for each model.
  - LightGBM `seed = 42`, 200 rounds, 6 threads, CPU, without `deterministic = true`.
  - `GroupKFold` has no seed.

#### Scenario breakdown

From `spec.json` data:

| | train | test |
|---|---|---|
| rows (targets) | 40,085 | 9,914 |
| scenarios | 5 | 5 |
| drops | 18,266 | 4,567 |
| drops with 1 / 2 / 3 / 4 / 5 targets | 7,965 / 3,984 / 2,705 / 2,023 / 1,589 | 2,035 / 1,016 / 628 / 477 / 411 |

All 5 scenarios appear on both sides, so the split holds out drops, not scenarios. The 2,035 single-target test drops hold the 2,035 isolated test targets that carry the fill: 49% of the 4,146 non-mutual targets and 21% of all 9,914. On the train side, 7,965 targets carry it.

Test branches (`spec.json` data.test):

| | targets | pairs | detection rate |
|---|---|---|---|
| non-mutual | 4,146 | – | 0.9313 |
| mutual | 5,768 | 2,884 | 0.8776 |
| pooled | 9,914 | – | 0.9000 |

These match the earlier detection runs and the paper's stated counts.

#### Models

All three were fit on 2026-12-19 from the extreme-fill cache. The test side is held out from each of them.

- **constant:** `BranchRateClassifier` from `src/evaluation/baselines/models/extreme/branch_rate.joblib`, sha256 `d3edfe10…2f3f`, modified 2026-12-19T23:00:20.
  - This sha256 is identical to `branch_rate.joblib` in the earlier runs, since the fit uses only labels and branches.
  - Non-mutual rate 0.9245; pair-outcome frequencies [0.0070, 0.1097, 0.1097, 0.7737], so the marginal is 0.8833.
- **mlp (B4):** `MLP` from `src/evaluation/baselines/models/extreme/MLP.joblib`, sha256 `b52018fe…5d5799`, modified 2026-12-19T23:00:20.
  - sklearn `MLPClassifier` (64, 64), tanh, adam, behind a mean imputer and a standard scaler.
  - There are no nulls, so the imputer does nothing and adds no flags: 21 inputs (`n_features_in_` 21). No `max_fill_cols`; the fill is in the data.
  - sklearn's early stopping uses a random, ungrouped 10% of the fit rows.
  - Pairs are simulated from the product of the two marginals.
- **full classifier (ours):** `FullClassifier` from `models/extreme/full_classifier.joblib`, sha256 `42dae818…78abba`, modified 2026-12-19T23:00:00.
  - Independent LightGBM model for non-mutual targets: best_iteration 99, 99 trees. The clean retrain on the null cache had 75.
  - 4-class LightGBM pair model: best_iteration 174, 696 trees, the same as before. Mutual targets always have a neighbour, so its inputs didn't change.
  - Trained by `scripts/train.py` with early stopping on the training side's second group split.

#### Notes

- **Nothing in this run's files shows the cache differs from the old one only in the fill.** The record stores only the new cache's sha256. The cell-by-cell comparison was run beforehand and is described in the context.
- **The MLP's inner split size and epoch count aren't recorded.** The fit printed 32,198 fit rows and 42 epochs (console output, not this run's files).
- **No scene-level resampling outside the Brier bootstrap.** The test side holds only 5 scenarios.
- **The run came from a working tree with uncommitted changes.** `spec.json` environment.git lists `scripts/build_dataset.py`, `scripts/train.py`, `src/feature_building/nn.py`, `scripts/detection_testing.py`, `scripts/pd_vs_distance.py`, `detection_classes.py`, `detection_tests.py`, `registry.py` and the `MDN.joblib` deletion. The new cache, `models/extreme/` and `baselines/models/extreme/` are untracked.

#### Review notes

_Reviewer notes go here._

## 3. Results

### Headline numbers

| model | branch | brier | brier_lo | brier_hi | reliability | reliability_lo | reliability_hi | resolution | resolution_lo | resolution_hi | uncertainty | uncertainty_lo | uncertainty_hi | auroc | auroc_lo | auroc_hi | noise_floor | noise_floor_lo | noise_floor_hi | brier_joint | brier_joint_lo | brier_joint_hi | noise_floor_joint | noise_floor_joint_lo | noise_floor_joint_hi | bss | bss_lo | bss_hi | bss_joint | bss_joint_lo | bss_joint_hi | brier_null_mean | brier_excess | brier_z | brier_p_value | brier_joint_null_mean | brier_joint_excess | brier_joint_z | brier_joint_p_value | ece | ece_null_95 | ece_p_value | c2st_auc | c2st_acc | c2st_null_95 | c2st_p_value |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| constant | non_mutual | 0.06406 | 0.05764 | 0.07052 | 4.568e-05 | 4.224e-07 | 0.000205 | 0 | 0 | 0 | 0.06402 | 0.05744 | 0.07052 | 0.5 | 0.5 | 0.5 | 0.0698 | 0.0698 | 0.0698 | – | – | – | – | – | – | 0 | 0 | 0 | – | – | – | 0.06983 | -0.005765 | -1.688 | 0.08392 | – | – | – | – | 0.0269 | 0.01721 | 0.000999 | – | – | – | – |
| constant | mutual | 0.1075 | 0.1012 | 0.1137 | 3.264e-05 | 1.148e-07 | 0.0001934 | 0 | 0 | 0 | 0.1074 | 0.1012 | 0.1135 | 0.5 | 0.5 | 0.5 | 0.1031 | 0.1031 | 0.1031 | 0.393 | 0.3725 | 0.4133 | 0.3774 | 0.3774 | 0.3774 | 0 | 0 | 0 | 0 | 0 | 0 | 0.1031 | 0.004393 | 1.47 | 0.1459 | 0.3773 | 0.0157 | 1.596 | 0.1139 | 0.05414 | 0.01682 | 0.000999 | – | – | – | – |
| constant | pooled | 0.08931 | 0.08466 | 0.09375 | 3.81e-05 | 4.264e-06 | 0.0001556 | 0.0007005 | 0.000431 | 0.001022 | 0.08997 | 0.08528 | 0.09435 | 0.5726 | 0.5575 | 0.5881 | 0.08916 | 0.08885 | 0.08943 | – | – | – | – | – | – | 0 | 0 | 0 | – | – | – | 0.08916 | 0.0001448 | 0.06465 | 0.983 | – | – | – | – | 0.03495 | 0.01197 | 0.000999 | – | – | – | – |
| mlp | non_mutual | 0.02178 | 0.01844 | 0.02509 | 7.854e-05 | 2.809e-05 | 0.0003409 | 0.03962 | 0.0325 | 0.04632 | 0.06402 | 0.05744 | 0.07052 | 0.9729 | 0.9634 | 0.9816 | 0.024 | 0.02255 | 0.02544 | – | – | – | – | – | – | 0.6601 | 0.6107 | 0.7058 | – | – | – | 0.02396 | -0.002184 | -1.26 | 0.2118 | – | – | – | – | 0.004983 | 0.008383 | 0.6304 | – | – | – | – |
| mlp | mutual | 0.06791 | 0.06315 | 0.07286 | 0.0003129 | 0.0001717 | 0.001023 | 0.03692 | 0.03261 | 0.04164 | 0.1074 | 0.1012 | 0.1135 | 0.8931 | 0.8806 | 0.9054 | 0.05991 | 0.05758 | 0.06223 | 0.2484 | 0.2322 | 0.266 | 0.2148 | 0.2073 | 0.2227 | 0.3679 | 0.338 | 0.3985 | 0.368 | 0.3378 | 0.3988 | 0.05982 | 0.008095 | 4.052 | 0.001998 | 0.2145 | 0.0339 | 5.019 | 0.001998 | 0.01258 | 0.01152 | 0.02098 | – | – | – | – |
| mlp | pooled | 0.04862 | 0.04555 | 0.05188 | 0.0001192 | 4.57e-05 | 0.0004083 | 0.0381 | 0.03452 | 0.04205 | 0.08997 | 0.08528 | 0.09435 | 0.93 | 0.9216 | 0.9378 | 0.04489 | 0.04332 | 0.04638 | – | – | – | – | – | – | 0.4556 | 0.4276 | 0.4837 | – | – | – | 0.04482 | 0.003796 | 2.72 | 0.007992 | – | – | – | – | 0.007052 | 0.007532 | 0.08092 | – | – | – | – |
| full classifier | non_mutual | 0.02042 | 0.01718 | 0.02357 | 0.0001115 | 5.925e-05 | 0.0004398 | 0.03968 | 0.03228 | 0.04795 | 0.06402 | 0.05744 | 0.07052 | 0.9832 | 0.9783 | 0.9876 | 0.02659 | 0.02519 | 0.02792 | – | – | – | – | – | – | 0.6812 | 0.6354 | 0.7253 | – | – | – | 0.02657 | -0.006147 | -3.208 | 0.001998 | – | – | – | – | 0.008651 | 0.009073 | 0.07992 | – | – | – | – |
| full classifier | mutual | 0.06294 | 0.05744 | 0.06826 | 0.0003598 | 0.0001861 | 0.0009949 | 0.0441 | 0.03918 | 0.04982 | 0.1074 | 0.1012 | 0.1135 | 0.9061 | 0.8921 | 0.9192 | 0.04976 | 0.04748 | 0.05217 | 0.2148 | 0.1969 | 0.2338 | 0.1652 | 0.1582 | 0.1725 | 0.4143 | 0.3708 | 0.4559 | 0.4535 | 0.4127 | 0.4939 | 0.04972 | 0.01322 | 7.009 | 0.001998 | 0.165 | 0.04975 | 7.861 | 0.001998 | 0.01558 | 0.009893 | 0.000999 | – | – | – | – |
| full classifier | pooled | 0.04516 | 0.04177 | 0.04867 | 9.683e-05 | 5.197e-05 | 0.0003947 | 0.04312 | 0.03919 | 0.04712 | 0.08997 | 0.08528 | 0.09435 | 0.9336 | 0.9233 | 0.9433 | 0.04007 | 0.03852 | 0.04158 | – | – | – | – | – | – | 0.4944 | 0.4611 | 0.5264 | – | – | – | 0.04004 | 0.005121 | 3.881 | 0.001998 | – | – | – | – | 0.007083 | 0.006909 | 0.03796 | – | – | – | – |
| constant | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | 0.6174 | 0.5771 | 0.5053 | 0.01961 |
| mlp | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | 0.5434 | 0.5233 | 0.5041 | 0.01961 |
| full classifier | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | 0.5079 | 0.5041 | 0.5033 | 0.01961 |

### Tables

CSV files are kept locally and not committed.

- [scores](tables/scores.csv) : 72 rows
- [mc_null](tables/mc_null.csv) : 12 rows
- [table_1](tables/table_1.csv) : 9 rows
- [ece_null](tables/ece_null.csv) : 9 rows
- [c2st](tables/c2st.csv) : 3 rows
- [c2st_null_aucs](tables/c2st_null_aucs.csv) : 150 rows
- [c2st_importance_constant](tables/c2st_importance_constant.csv) : 23 rows
- [c2st_importance_mlp](tables/c2st_importance_mlp.csv) : 23 rows
- [c2st_importance_full_classifier](tables/c2st_importance_full_classifier.csv) : 23 rows

### Figures

![ECE of constant on non_mutual (15 equal mass bins) against 1000 label sets simulated from constant itself](figures/ece_null_constant_non_mutual.png)

![ECE of constant on mutual (15 equal mass bins) against 1000 label sets simulated from constant itself](figures/ece_null_constant_mutual.png)

![ECE of constant on pooled (15 equal mass bins) against 1000 label sets simulated from constant itself](figures/ece_null_constant_pooled.png)

![ECE of mlp on non_mutual (15 equal mass bins) against 1000 label sets simulated from mlp itself](figures/ece_null_mlp_non_mutual.png)

![ECE of mlp on mutual (15 equal mass bins) against 1000 label sets simulated from mlp itself](figures/ece_null_mlp_mutual.png)

![ECE of mlp on pooled (15 equal mass bins) against 1000 label sets simulated from mlp itself](figures/ece_null_mlp_pooled.png)

![ECE of full classifier on non_mutual (15 equal mass bins) against 1000 label sets simulated from full classifier itself](figures/ece_null_full_classifier_non_mutual.png)

![ECE of full classifier on mutual (15 equal mass bins) against 1000 label sets simulated from full classifier itself](figures/ece_null_full_classifier_mutual.png)

![ECE of full classifier on pooled (15 equal mass bins) against 1000 label sets simulated from full classifier itself](figures/ece_null_full_classifier_pooled.png)

![Out of fold AUC of real vs constant against 50 AUCs of two independent constant draws against each other](figures/c2st_null_constant.png)

![Mean gain per feature over the 5 fold discriminators, real vs constant](figures/c2st_importance_constant.png)

![Out of fold AUC of real vs mlp against 50 AUCs of two independent mlp draws against each other](figures/c2st_null_mlp.png)

![Mean gain per feature over the 5 fold discriminators, real vs mlp](figures/c2st_importance_mlp.png)

![Out of fold AUC of real vs full classifier against 50 AUCs of two independent full classifier draws against each other](figures/c2st_null_full_classifier.png)

![Mean gain per feature over the 5 fold discriminators, real vs full classifier](figures/c2st_importance_full_classifier.png)

## 4. Analysis (agent)

### Summary

With isolated targets encoded as maximum separation, as designed in July, the full classifier improves on non-mutual targets:
- its ECE there falls from 0.01585 to 0.008651, now inside its null range (p 0.080)
- its underconfidence there halves (Brier null z from −5.22 to −3.21)
- its non-mutual Brier falls to 0.02042, and its C2ST AUC to 0.5079

Its mutual branch is unchanged, and still overconfident (z 7.01). The MLP trained on the same cache is worse on mutual than the mean-imputed, flagged MLP, so Ours now leads it on Brier, AUROC and C2ST on every branch. The MLP keeps the better ECE on non-mutual and mutual, and is level with Ours pooled.

### Against expectation

**Effect sizes.** As the context sets out, this reads the Brier and BSS (with the Brier null's excess and z), the ECE, and the C2ST AUC.

**Ours.** The context expected little change, or an improvement, on non-mutual if isolation really behaves like maximum separation, and essentially no change on mutual. That is what happened. The comparison is with the same model trained on the null cache (`combined_detection` 2026-12-19_224802, identical to the separate runs):

| full classifier | null cache (learned missing handling) | extreme fill |
|---|---|---|
| non-mutual Brier | 0.02096 | 0.02042 [0.01718, 0.02357] |
| non-mutual AUROC | 0.9838 | 0.9832 |
| non-mutual reliability / resolution | 0.000457 / 0.03947 | 0.000112 / 0.03968 |
| non-mutual ECE (p) | 0.01585 (0.0010, floor) | 0.008651 (0.080) |
| non-mutual Brier null excess (z) | −0.01129 (−5.22) | −0.006147 (−3.21) |
| mutual Brier / ECE / null z | 0.06294 / 0.01558 / 7.01 | 0.06294 / 0.01558 / 7.01 |
| pooled Brier / AUROC | 0.04538 / 0.9287 | 0.04516 / 0.9336 |
| pooled ECE (p) | 0.007512 (0.031) | 0.007083 (0.038) |
| pooled Brier null excess (z, p) | +0.002969 (2.13, 0.040) | +0.005121 (3.88, 0.0020) |
| joint Brier | 0.2148 | 0.2148 |
| C2ST AUC | 0.5096 | 0.5079 |

- **The gain is calibration, not discrimination.** Non-mutual reliability falls by about three quarters while resolution and AUROC barely move. The model now predicts isolated targets' detection rates more accurately, without ranking them any differently.
- **Mutual is identical to four significant figures on every metric,** as expected: the pair model's inputs didn't change and its best iteration stayed 174.
- **Pooled discrimination improves.** AUROC rises from 0.9287 to 0.9336, because the non-mutual probabilities now sit better relative to the mutual ones.
- **The pooled Brier null now rejects more strongly** (z 3.88, at the floor, against 2.13). Before, non-mutual underconfidence partly cancelled mutual overconfidence on the pooled branch. With the non-mutual error halved, less of the mutual overconfidence is cancelled.
- **The C2ST no longer singles out neighbour geometry for Ours.** In `combined_detection`, `nn_norm_ang_sep` and `nn_norm_range_sep` were its discriminator's top two features by gain (919 and 916). Here they rank 7th (735) and 10th (677), behind `abs_frac_v` (896), `abs_frac_u`, `bistatic_range_m`, `az_off_boresight` and `rx_elevation_deg`.

**MLP.** The context expected the 1000.0 fill to squeeze the real separations in the MLP's scaler at least as much as the max fill did, costing it mutual resolution. It did. The three MLP variants (mean imputed with flags in the separate runs, max filled in `combined_detection`, extreme fill here):

| MLP | mean + flag | max fill | extreme fill |
|---|---|---|---|
| non-mutual Brier | 0.02186 | 0.02236 | 0.02178 [0.01844, 0.02509] |
| mutual Brier | 0.06246 | 0.06759 | 0.06791 [0.06315, 0.07286] |
| pooled Brier | 0.04548 | 0.04868 | 0.04862 [0.04555, 0.05188] |
| joint Brier | 0.2240 | 0.2468 | 0.2484 |
| AUROC non-mutual / mutual / pooled | 0.9757 / 0.9162 / 0.9436 | 0.9712 / 0.8981 / 0.9329 | 0.9729 / 0.8931 / 0.9300 |
| mutual resolution | 0.04374 | 0.03717 | 0.03692 |
| ECE non-mutual / mutual / pooled | 0.007823 / 0.01195 / 0.005471 | 0.006309 / 0.01218 / 0.008318 | 0.004983 / 0.01258 / 0.007052 |
| C2ST AUC | 0.5320 | 0.5420 | 0.5434 |

- **Mutual** is the worst of the three: Brier 0.06791, resolution 0.03692, AUROC 0.8931. That is consistent with the squeezing explanation, which this run supports but does not measure directly.
- **Non-mutual** is the MLP's best of the three: Brier 0.02178, ECE 0.004983 (p 0.63, inside its null range).
- **The Brier null** now rejects the MLP on mutual (excess +0.008095, z 4.05), pooled (+0.003796, z 2.72, p 0.0080) and joint (+0.0339, z 5.02). It is consistent with its null on non-mutual (z −1.26, p 0.21).

**Constant.** Brier, BSS and ECE are identical to `combined_detection`, as expected for a byte-identical file on the same split. That also confirms the data and split are unchanged for everything the constant sees. Its C2ST AUC differs slightly: 0.6174 here, 0.6176 there. The context said that for the tree discriminator, 1000.0 and null are interchangeable. That is not exactly true: LightGBM puts nulls in a separate bin, and with the fill the isolated targets share a value bin instead. So the discriminator's fits change a little even though the constant's simulated labels don't. The size of that change (0.0003) is far below the gaps between models.

**Ours vs MLP:**
- Ours has the lower Brier on every branch (0.02042 vs 0.02178, 0.06294 vs 0.06791, 0.04516 vs 0.04862, joint 0.2148 vs 0.2484).
- Ours has the higher AUROC on every branch (0.9832 vs 0.9729, 0.9061 vs 0.8931, 0.9336 vs 0.9300) and the lower C2ST AUC (0.5079 vs 0.5434).
- BSS: Ours 0.6812 / 0.4143 / 0.4944 / joint 0.4535; MLP 0.6601 / 0.3679 / 0.4556 / 0.3680. The CIs overlap on non-mutual, mutual and pooled, and are separate on the joint (MLP [0.3378, 0.3988], Ours [0.4127, 0.4939]).
- On ECE the MLP is better on non-mutual (0.004983 vs 0.008651) and mutual (0.01258 vs 0.01558), and the two are level pooled (0.007052 vs 0.007083).

**Significance.** Many p-values are at their floors, so the effect sizes above carry the comparison. Two of Ours' cells left the floor in this run: non-mutual ECE (p 0.080) and non-mutual Brier null (z −3.21 is still at the floor 0.0020, but with a smaller excess).

### Effect size vs significance

- **Ours, non-mutual.**
  - ECE fell by 0.0072, about 0.7 percentage points of average binned bias. That takes it from the floor to inside its null range, which is the change that matters for a simulator sampling these probabilities.
  - The Brier null excess fell from −0.01129 to −0.006147. Ours is still underconfident on non-mutual, at about half the earlier size.
  - The non-mutual Brier change (−0.00054) is small next to its CI width (about 0.006), so on Brier alone this would read as noise. The calibration terms show it isn't.
- **Ours, mutual.** Unchanged: excess +0.01322 (z 7.01) and ECE 0.01558 at the floor. The pair model's overconfidence is now Ours' largest single error.
- **MLP, mutual.** Compared with the mean-imputed, flagged MLP, mutual Brier rose by 0.0055 and joint Brier by 0.0244. Its mutual Brier CI [0.06315, 0.07286] lies entirely above the flagged MLP's 0.06246.
- **Ours vs MLP.** Brier gaps: 0.0014 non-mutual, 0.0050 mutual, 0.0035 pooled, 0.0336 joint. C2ST AUC gap: 0.0355. With null spreads around 0.0025, that is far beyond draw noise.
  - Against the mean-imputed, flagged MLP, Ours would still trail on mutual Brier (0.06294 vs 0.06246) and pooled AUROC (0.9336 vs 0.9436), on numbers from different runs.
  - So the ranking depends on which MLP is the baseline. Under the designed encoding, the matched MLP is the one in this run.

### Change since last run

This is the first run of `combined_extreme`. Against the earlier records:
- **Real changes:**
  - Ours' non-mutual and pooled rows, from the new cache and the retrained independent model.
  - Every MLP row, from the new model fit on the new cache.
- **Unchanged:**
  - Ours' mutual and joint rows: the pair model's predictions are the same to four significant figures.
  - The constant's Brier and ECE rows: the same file on the same split.
- **Run-to-run variation:** the constant's C2ST AUC (0.6174 vs 0.6176) is the only change without a model change. It comes from the discriminator seeing 1000.0 where it saw null, and gives a scale (about 0.0003) for how much the C2ST moves when only its inputs' encoding changes.

### Concerns and anomalies

- **Nearest-neighbour encoding (for the run details and appendix only, not the current write-up).**
  - **The agreed design.** The idea originally settled on, in July before this repo, fills a missing nearest neighbour with extreme values. Isolated targets, i.e. single-target drops, get "infinitely far" separations, so isolation is treated as the most separation (`src/feature_building/nn.py`).
  - **The original tests used mean values, which was incorrect.** `load_raw()` turned NaN into null before that fill ran, so the feature cache stored nulls. The MLP baselines then filled them with the training mean plus a missing-value flag, and the full classifier learned its own handling of missing values. Neither is the agreed design.
  - **The MLP did better with the mean and flags than with the agreed encoding:**

    | MLP | mean + flag | agreed (extreme) fill |
    |---|---|---|
    | mutual Brier | 0.06246 | 0.06791 |
    | pooled Brier | 0.04548 | 0.04862 |
    | joint Brier | 0.2240 | 0.2484 |
    | C2ST AUC | 0.5320 | 0.5434 |

    The mean-and-flag numbers come from `detection/brier` 2026-12-19_212853 and `detection/c2st` 2026-12-19_222815, the extreme-fill numbers from `detection/combined_extreme` 2026-12-19_230828. But mean imputation with a flag is not the agreed design, and it is not physically consistent. It places an isolated target at an average neighbour separation, and it makes isolation a separate category instead of the limit of large separation.
  - **The agreed encoding settles it.** This run uses the agreed encoding for every model, so its numbers are the ones to report. Exploring the other direction (flags, mean imputation, or input transforms that help the MLP) is future work, not part of the current results.
- **Retraining and the new fill are confounded.** Each of Ours and the MLP is a single new fit, so its change mixes the effect of the fill with ordinary refit variation. For Ours the retrain is deterministic, and the pair model's unchanged results suggest refit noise is small. For the MLP, one seed can't separate the two.
- **The context's claim about the tree discriminator was slightly wrong.** It said 1000.0 and null are interchangeable for it. The constant's C2ST AUC moved by 0.0003 with an identical model, so they are not exactly interchangeable. The effect is negligible next to the gaps between models.
- **Ours' pair model is now its weakest point.** Mutual overconfidence (Brier null z 7.01, joint z 7.86, ECE 0.01558) is unchanged and now drives the pooled rejection (z 3.88).
- **The MLP baseline gets worse under the designed encoding.** As a baseline it now favours Ours more than the mean-imputed, flagged MLP did. That is the fair matched comparison under the July design, but the paper should say which encoding the MLP used.
- **Old and new are side by side.** The current cache, `models/full_classifier.joblib` and the baselines that the separate tests read are still the null versions. The separate tests' records and this one describe different data.
- **Run from a working tree with uncommitted changes** (`spec.json` environment.git).

### Next steps

- **Promote the extreme-fill cache and models (agreed by the user).** Point `CACHE_PATH`, `MODEL_PATH`, `BRANCH_RATE_PATH` and `MLP_PATH` at them (or rebuild `data/feature_cache/` with the fixed `nn.py`), then rerun the separate brier, ECE and C2ST tests so their records match. `scripts/train.py --rebuild-features` will rebuild into `data/feature_cache/` with the fill applied.
- **Address the pair model's mutual overconfidence next.** For example, compare its early-stopping set and best iteration (174) with the independent model's. Or test a temperature scaled on the early-stopping pairs, scored with the same Brier null and ECE on mutual.
- **Future work, not now: give the MLP an input transform suited to the encoding,** for example `log1p` on the two separations before scaling, which keeps 1000.0 as "farthest" without squeezing the real range. Then check whether its mutual resolution returns to the flagged version's 0.04374.
- **Future work, not now: fit 5 seeds of the MLP** on this cache to put a spread on its mutual Brier.

### Review notes

_Reviewer notes go here._
