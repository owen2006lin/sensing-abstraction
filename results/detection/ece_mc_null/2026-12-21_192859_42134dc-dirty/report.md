# detection / ece_mc_null : 2026-12-21_192859_42134dc-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-21T19:23:13 | 2026-12-21T19:24:12 |
| Data and split | written | claude-opus-5-5 | 2026-12-21T20:18:42 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-21T20:19:45 | 2026-12-21T22:40:03 |

| key | value |
|---|---|
| created | 2026-12-21T19:28:59 |
| previous run | 2026-12-19_232758_9ea1730-dirty |
| exact rerun of | – |

**Computed notes**

- MC null ECE p value at its floor 1/(1000 + 1) = 0.0010 for: constant non_mutual, constant mutual, constant pooled, full classifier mutual.
- constant predicts 0.9245 for every non mutual target and the pair outcome frequencies [0.0070, 0.1097, 0.1097, 0.7737] for every mutual pair (marginal 0.8833). ece() does not merge tied predictions, so within a branch its 15 bins are arbitrary but fixed chunks of one value (argsort order of ties, the same in every null draw).
- Run from a working tree with uncommitted changes (spec.json environment.git lists the changed files).

## 1. Context

### What

This test measures how well calibrated each model's per-target detection probabilities P(detected) are on held-out scenes. The measure is the expected calibration error (ECE): the average gap, over bins of predictions, between the mean predicted probability and the observed detection rate. It compares three models: the constant baseline (the paper's per-branch training rates), the MLP baseline B4, and the production `FullClassifier` ("Ours"). Each is scored on three branches:
- **non-mutual:** targets predicted by the independent classifier
- **mutual:** pair targets, using marginals of the 4-class pair model
- **pooled:** both together

A Monte Carlo null gives each ECE a p-value. The null asks whether an ECE this large could arise from finite-sample noise if the model's probabilities were exactly right.

Calibration matters for the simulator because the abstraction samples detections from these probabilities. A model that says 0.95 where targets are detected 90% of the time will simulate too many detections in that regime, even if it ranks targets well (AUROC) and scores a decent Brier.

### How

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

### Expectation

**Effect size is the ECE itself, in probability units.** For example, an ECE of 0.01 means predictions are off from the observed rate by about 1 percentage point on average over bins. Read it against what matters for the simulator, and compare it across models on the same branch.

**A good model** has a small ECE on every branch, and its p-value is not small. That is, its ECE is within the range the null produces. Its ECE on mutual should not be much worse than on non-mutual. A large mutual ECE would mean the pair model's marginals are biased, which the simulator would carry into every pair it samples.

**A bad model** has an ECE on some branch well beyond the null's range. The histogram shows how far beyond.

**Constant.** By the triangle inequality, its ECE on a branch is at least |its training rate for that branch − the branch's test detection rate|. On pooled it has two values, so the bound is set by both gaps. Expect a rejection on any branch whose test rate differs from its training rate. The tie problem below can make its ECE much larger than this bound.

**Ours vs MLP.** The full classifier should have an ECE no larger than the MLP's on each branch. Pay most attention to the mutual branch, where the two models differ in structure. If the MLP is better calibrated there, the pair model's marginals are the weak point.

**Pooled can hide errors.** If one branch is over-predicted and the other under-predicted, the errors can partly cancel inside pooled bins. A small pooled ECE with larger branch ECEs is not a sign of a good model.

**Significance.** With 4,146–9,914 targets per branch, the null's spread is narrow. Even a modest, practically harmless miscalibration can push p to its floor of 0.0010. A p-value at the floor on several cells is likely and is not by itself a verdict. The ECE value decides whether the miscalibration matters.

**Relation to the Brier MC null.** ECE measures average bias within bins. It cannot see over- or underconfidence that cancels inside a bin. The Brier null in `detection/brier` is sensitive to sharpness but averages over all targets. If a model rejects one test and not the other, that says which kind of miscalibration it has.

**Against the previous run.** The retrain uses the same code paths, feature cache, splits and seeds as the previous run (`2026-12-19_232758_9ea1730-dirty`), and the check refit reproduced the detection model and both baselines exactly. So every number should match that run, exactly or to within fit noise (about 1e-4: `load_class` builds its column list from a `set`, so column order, and with it a LightGBM fit, can differ between processes). A larger difference means the retrained files differ from the checked refit, or the cache or split changed. Trace it before reading anything else.

### Caveats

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

### Review notes

_Reviewer notes go here._

## 2. Spec

### Settings

| setting | value |
|---|---|
| n_bins | 15 |
| binning | equal mass on sorted p |
| branches | non_mutual, mutual, pooled |
| n_null_sims | 1000 |
| null_seed | 42 |
| null_p | one sided (null >= observed) |

### Data facts

| split | rows | n_scenarios | n_drops | targets_per_drop | n_non_mutual_targets | n_mutual_targets | n_mutual_pairs | detection_rate |
|---|---|---|---|---|---|---|---|---|
| train | 40085 | 5 | 18266 | 1: 7965, 2: 3984, 3: 2705, 4: 2023, 5: 1589 | – | – | – | – |
| test | 9914 | 5 | 4567 | 1: 2035, 2: 1016, 3: 628, 4: 477, 5: 411 | 4146 | 5768 | 2884 | non_mutual: 0.9313, mutual: 0.8776, pooled: 0.9 |

### Models

| model | class | file | sha256 | modified |
|---|---|---|---|---|
| constant | BranchRateClassifier | src/evaluation/baselines/models/extreme/branch_rate.joblib | d3edfe1048c1 | 2026-12-21T19:25:55 |
| mlp | MLP | src/evaluation/baselines/models/extreme/MLP.joblib | b52018fe3745 | 2026-12-21T19:25:55 |
| full classifier | FullClassifier | models/extreme/full_classifier.joblib | 3f6b34abfb50 | 2026-12-21T19:25:16 |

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
| commit | 42134dc (retrain-extreme) |
| uncommitted changes | yes, 12 files, sha256 2597c54b87a1 |
| untracked files | 3 |
| python | 3.12.3 |
| packages | numpy 2.5.2, polars 1.44.1, scikit-learn 1.9.0, lightgbm 4.7.0.99, plotly 7.0.0, kaleido 1.5.2, scipy 1.18.1, shap 0.52.0 |
| platform | Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| timestamp | 2026-12-21T19:28:59 |

### Data and split (agent)

#### Dataset

The loader is `load_class(path = DETECTION_CACHE_PATH)` in `src/data/load.py`, which now resolves to `data/feature_cache_extreme/`. It reads `data/feature_cache_extreme/full_class_features.csv`, sha256 `311fca8c…1fbbe` (`spec.json` extra.feature_file). This is the same file hash `models/extreme/train_manifest.json` records for training this run's full classifier, and the same file the other detection records of this retrain used.

**The cache.** It is the agreed encoding of the nearest-neighbour features. Isolated targets (no neighbour in the drop) get `nn_norm_range_sep` = `nn_norm_ang_sep` = 1000.0, i.e. "infinitely far", with no nulls and no missing-value flag. The cache comparison with the earlier null cache (same rows, same order, exactly 20,000 cells null → 1000.0) is recorded in `detection/combined_extreme`, not in this run.

One row is one target in one drop. The keys are `scenario_id`, `drop_id`, `target_id`, and the label is `detected` (0/1). A target is **mutual** if its group over (`scenario_id`, `drop_id`, `nn_norm_range_sep`) has exactly 2 rows; otherwise it is **non-mutual**. An isolated target is alone in its drop, so it stays non-mutual with the fill. Mutual targets are scored per target, using each pair's marginals; there is no ECE for the pair joint.

#### Split

`group_split(tags, labels, features, return_tags = True)` is a single `GroupShuffleSplit` with `test_size = 0.2`, `random_state = 42` (`spec.json` extra.split). The keys and row order are the same as in the old cache, so this is the same split as every earlier detection run.

- **Train side (40,085 rows).** Used only to fit the models, before this run.
  - The full classifier was trained by `uv run python -m scripts.train` (its `detection` group, 2026-12-21 at commit `42134dc`) on a second group split of this side: 32,198 fit rows and 7,887 early-stopping rows (`models/extreme/train_manifest.json`).
  - The MLP and the constant were fit by the same command's `baselines` group (`fit_detection_baselines` in `src/evaluation/baselines/training.py`) on the 32,198-row part of the inner group split (`src/evaluation/baselines/models/extreme/train_manifest.json`).
- **Test side (9,914 rows).** Every ECE and simulated label set comes from these rows only.

**Inside the test side:** 1000 simulated label sets for the MC null. There is no bootstrap.

#### Groups and seeds

- **Split groups:** a polars hash of the struct (`scenario_id`, `drop_id`). This run used polars 1.44.1, the same version as `models/extreme/train_manifest.json`.
- **Split seed:** `random_state = 42`, for both the test split and the inner split.
- **Model training seeds:** LightGBM `seed = 42` for both full-classifier parts, `deterministic = true`, CPU. MLP `random_state = 42`. The constant has no randomness.
- **MC null:** `null_seed = 42`, 1000 simulations, one-sided p (null ≥ observed). These are the same seed and sampler calls as the Brier null in `detection/brier` 2026-12-21_192803_42134dc-dirty, so the two nulls use the same simulated label sets.

#### Scenario breakdown

From `spec.json` data:

| | train | test |
|---|---|---|
| rows (targets) | 40,085 | 9,914 |
| scenarios | 5 | 5 |
| drops | 18,266 | 4,567 |
| drops with 1 / 2 / 3 / 4 / 5 targets | 7,965 / 3,984 / 2,705 / 2,023 / 1,589 | 2,035 / 1,016 / 628 / 477 / 411 |

All 5 scenarios appear on both sides, so the split holds out drops, not scenarios. The 2,035 single-target test drops hold the 2,035 isolated test targets that carry the fill: 49% of the 4,146 non-mutual targets.

Test branches (`spec.json` data.test):

| | targets | pairs | detection rate |
|---|---|---|---|
| non-mutual | 4,146 | – | 0.9313 |
| mutual | 5,768 | 2,884 | 0.8776 |
| pooled | 9,914 | – | 0.9000 |

#### Models

All three were refit on 2026-12-21 by `uv run python -m scripts.train` from the extreme-fill cache, with the test side held out. The manifests record the feature file's sha256 (`311fca8c…1fbbe`, matching this run), the commit and the split, but not the model files' own sha256. So I checked each sha256 below against the file on disk after the run (all match) and its modification time against the manifest's training time (2026-12-21T19:26:14).

- **constant:** `BranchRateClassifier` from `src/evaluation/baselines/models/extreme/branch_rate.joblib`, sha256 `d3edfe10…2f3f`, modified 2026-12-21T19:25:55. The refit wrote a byte-identical file: the sha256 is the same as the previous run's and git shows no change. The paper's Constant: it predicts the non-mutual training rate 0.9245 for every non-mutual target and the pair-outcome frequencies [0.0070, 0.1097, 0.1097, 0.7737] for every mutual pair (marginal 0.8833).
- **mlp (B4):** `MLP` from `src/evaluation/baselines/models/extreme/MLP.joblib`, sha256 `b52018fe…5d5799`, modified 2026-12-21T19:25:55, also byte-identical to the previous file. sklearn `MLPClassifier` (64, 64), tanh, adam, behind a mean imputer and a standard scaler. The cache has no nulls, so the imputer adds no flags: `n_features_in_` 21 at every step. sklearn's early stopping uses a random, ungrouped 10% of the fit rows. For pairs, the null draws from the product of the two marginals.
- **full classifier (ours):** `FullClassifier` from `models/extreme/full_classifier.joblib`, sha256 `3f6b34ab…c04f`, modified 2026-12-21T19:25:16. Independent LightGBM part: best_iteration 99. 4-class pair part: best_iteration 174, 696 trees. The sha256 differs from the previous file (`42dae818…78abba`), but both boosters' model strings are identical to the previous file's, tree for tree (checked outside this record). The only difference is a `drop_features` attribute that the current `FullClassifier` code stores in the pickle.

#### Notes

- **This run reproduces the previous run (`2026-12-19_232758_9ea1730-dirty`) exactly.** Its `results.json` is identical to that run's at full precision (compared after the run, outside this record). The split, data hash and seeds are the same, and the retrained models make the same predictions.
- **The spec matches `detection/brier` 2026-12-21_192803_42134dc-dirty:** the same feature-file sha256, the same three model files and hashes, and the same split counts.
- **The run came from a working tree with uncommitted changes**, but only in model files and records. The code is commit `42134dc`. `spec.json` environment.git lists the retrained model files and manifests (`models/extreme/…`, `models/position_model.joblib`, `src/evaluation/baselines/models/quantile.joblib`) and the `LATEST` pointers of records saved earlier in the same session. No source file is listed.
- **The manifests don't record the model files' sha256.** The context asked for the spec hashes to be checked against the manifests. That isn't possible as written, so I checked them against the files on disk and the training time instead (see Models).

## 3. Results

### Headline numbers

| model | branch | ece | ece_null_95 | ece_p_value |
|---|---|---|---|---|
| constant | non_mutual | 0.0269 | 0.01721 | 0.000999 |
| constant | mutual | 0.05414 | 0.01682 | 0.000999 |
| constant | pooled | 0.03495 | 0.01197 | 0.000999 |
| mlp | non_mutual | 0.004983 | 0.008383 | 0.6304 |
| mlp | mutual | 0.01258 | 0.01152 | 0.02098 |
| mlp | pooled | 0.007052 | 0.007532 | 0.08092 |
| full classifier | non_mutual | 0.008651 | 0.009073 | 0.07992 |
| full classifier | mutual | 0.01558 | 0.009893 | 0.000999 |
| full classifier | pooled | 0.007083 | 0.006909 | 0.03796 |

### Tables

CSV files are kept locally and not committed.

- [ece_null](tables/ece_null.csv) : 9 rows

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

## 4. Analysis (agent)

### Summary

On the agreed nearest-neighbour encoding, the MLP has the lowest ECE on non-mutual (0.004983, p 0.63) and mutual (0.01258, p 0.021). Ours and the MLP are level on pooled (0.007083 vs 0.007052). The full classifier's non-mutual ECE (0.008651) is now inside its null range (p 0.080). Its mutual ECE (0.01558) is unchanged and is the only learned-model cell at the floor (0.0010): the pair model's marginals are about 1.6 percentage points off on average across bins. The constant is rejected on every branch, but its ECE mostly reflects how its tied predictions are chunked, not its rates. After retraining every model with `scripts.train`, this run reproduces the previous run (`2026-12-19_232758_9ea1730-dirty`) exactly.

### Against expectation

From `tables/ece_null.csv`:

| model | branch | ECE | null mean | null 95th pct | p |
|---|---|---|---|---|---|
| constant | non-mutual | 0.02690 | 0.01271 | 0.01721 | 0.0010 (floor) |
| constant | mutual | 0.05414 | 0.01252 | 0.01682 | 0.0010 (floor) |
| constant | pooled | 0.03495 | 0.008928 | 0.01197 | 0.0010 (floor) |
| mlp | non-mutual | 0.004983 | 0.005605 | 0.008383 | 0.6304 |
| mlp | mutual | 0.01258 | 0.008186 | 0.01152 | 0.0210 |
| mlp | pooled | 0.007052 | 0.005165 | 0.007532 | 0.0809 |
| ours | non-mutual | 0.008651 | 0.006411 | 0.009073 | 0.0799 |
| ours | mutual | 0.01558 | 0.006858 | 0.009893 | 0.0010 (floor) |
| ours | pooled | 0.007083 | 0.004821 | 0.006909 | 0.0380 |

**A good model has a small ECE on every branch and a p that is not small.**
- **MLP:** non-mutual meets it (ECE below its null mean). Mutual is just above its null's 95th percentile (0.01258 vs 0.01152, p 0.021). Pooled is inside (p 0.081).
- **Ours:** non-mutual meets it, just inside the 95th percentile (0.008651 vs 0.009073). Mutual does not: 0.01558 against a 95th percentile of 0.009893, beyond all 1000 draws. Pooled is just above (0.007083 vs 0.006909, p 0.038).

**Mutual not much worse than non-mutual.** Not met for either learned model. Ours' mutual ECE is 1.8 times its non-mutual ECE, and the MLP's is 2.5 times. The context warns that branch sizes differ (non-mutual 4,146, mutual 5,768), but the larger mutual branch should have the smaller noise term, so this is a real difference. The context's worry, that the pair model's marginals are biased, holds: by about 1.6 percentage points on average, against the MLP's 1.3.

**Ours vs MLP: Ours no larger than the MLP on each branch.** Not met on non-mutual (0.008651 vs 0.004983) or mutual (0.01558 vs 0.01258). Level on pooled. The context says to pay most attention to mutual, and there the MLP is better calibrated by 0.0030, so the pair model's marginals are the weak point.

**Pooled can hide errors.** Both learned models have pooled ECEs (about 0.0071) below either of their branch ECEs. As the context warns, that is not a sign of a good model: the two branches' errors partly cancel inside pooled bins.

**Constant.** Its rate gaps are small: |0.9245 − 0.9313| = 0.0068 on non-mutual and |0.8833 − 0.8776| = 0.0057 on mutual (computed notes and `spec.json` data.test). The triangle-inequality bound is therefore met with plenty of room (0.02690 and 0.05414). Most of its ECE comes from the tie problem the context describes. Its 15 bins are fixed chunks of identical predictions in argsort order, and the real labels' detection rate varies between those chunks far more than labels simulated at one rate do. The rejection says the real outcomes vary systematically with row order, i.e. with the features, which a constant can't follow. It says little about whether its rates are right; the Brier null in `detection/brier` 2026-12-21_192803 does not reject it on any branch.

**Relation to the Brier MC null.** The two nulls use the same simulated label sets (`detection/brier` 2026-12-21_192803):
- **Ours, non-mutual:** ECE inside its null (p 0.080), Brier null rejected, underconfident (z −3.21). So the error is in sharpness, which cancels inside bins, not in bin-average bias.
- **Ours, mutual:** both reject (ECE at the floor, Brier z +7.01). The pair model's marginals are biased within bins and overconfident.
- **MLP, mutual:** both reject (ECE p 0.021, Brier z +4.05), the Brier null much more strongly. So the MLP's mutual error is mostly overconfidence, with a smaller bin-average bias.
- **MLP, non-mutual:** neither rejects (ECE p 0.63, Brier p 0.21).

### Effect size vs significance

Four cells are at the floor 1/1001 ≈ 0.0010 (computed notes): the constant on every branch, and Ours on mutual.

- **Ours, mutual.** 0.01558 is 1.6 percentage points of average binned bias, and 0.0057 above the null's 95th percentile. Read against what matters for the simulator, a 1–2 point bias on every mutual pair it samples is modest but systematic. It is 0.0030 larger than the MLP's on the same targets.
- **Ours, non-mutual.** 0.008651, under 1 percentage point and inside the null range. The 0.0037 gap to the MLP is about the size of the null's spread (null mean 0.0064 to 95th percentile 0.0091), so it is a small difference.
- **MLP, mutual: p 0.021.** It would not survive a Bonferroni correction over the 9 cells (0.05 / 9 ≈ 0.0056). Its ECE is 0.0011 above its 95th percentile, so the miscalibration it flags is small, about 1.3 percentage points in total of which most is noise (null mean 0.0082).
- **Ours, pooled: p 0.038.** Also would not survive the correction, and 0.0002 above its 95th percentile. It follows from the mutual cell.
- **Constant.** All three at the floor with ECEs 1.6–3.2 times their 95th percentiles, but mostly from the tie chunking (see above), so the size is not a measure of its rate error.

### Change since last run

This is a rerun after retraining every model with `scripts.train`, against the previous run `2026-12-19_232758_9ea1730-dirty`. The context expected every number to match, exactly or to within about 1e-4 of fit noise.

- **Every headline number is unchanged** (change 0 on all 27 rows of the brief's change table), and `results.json` is identical to the previous run's at full precision (compared outside this record).
- **Why the hashes changed but the numbers didn't.** The MLP and constant files are byte-identical to the previous ones. The full classifier's file has a new sha256 (`3f6b34ab…` against `42dae818…`), but both of its boosters are identical tree for tree; the new pickle only adds a `drop_features` attribute (see `data.md`).
- **So this run measures no nondeterminism** in the retrain or the test: the same code, data and seeds gave the same models and the same scores. The fit noise the context allowed for (column order from a `set` in `load_class`) did not show up this time.

The text of Against expectation and Effect size vs significance above is carried over from the previous run's signed-off analysis, with record references updated. Because this run's `results.json` and tables are identical to that run's, every number quoted there is also this run's number.

### Concerns and anomalies

- **Nearest-neighbour encoding (for the run details and appendix only, not the current write-up).**
  - **The agreed design** fills a missing nearest neighbour with extreme values, so isolated targets (single-target drops) are treated as the most separated.
  - **The original tests used mean values, which was incorrect.** `load_raw()` turned NaN into null before that fill ran, so the old cache stored nulls. The MLP filled them with the training mean plus a missing-value flag; the full classifier learned its own handling of missing values.
  - **The MLP performed better with the mean and flags** on other metrics (`detection/brier`: mutual Brier 0.06246 vs 0.06791 here; joint 0.2240 vs 0.2484). On ECE the picture is mixed: the previous run's MLP had lower mutual (0.01195) and pooled (0.005471) ECE, and higher non-mutual (0.007823). But mean imputation with a flag is not the agreed design and isn't physically consistent.
  - **The agreed encoding settles it.** These are the numbers to report. Exploring the other direction is future work, not now.
- **The constant's ECE is not a clean baseline.** Ties are not merged, so its ECE measures between-chunk label variation in row order rather than its rate error. It should not be quoted as "the constant is miscalibrated by 3–5 points".
- **The pair model's marginal bias** is the only learned-model ECE at the floor, and it agrees with the Brier null's overconfidence on mutual. Calibrating the pair model is the next step for both tests.
- **Run from a working tree with uncommitted changes,** but only retrained model files, manifests and record pointers (`spec.json` environment.git). The code is commit `42134dc`.
- **The manifests don't record model-file hashes**, so the context's check of spec hashes against the manifests couldn't be done as written. `data.md` checks them against the files on disk instead; all match.

### Next steps

1. **Calibrate the pair model** (e.g. a temperature fit on the full classifier's early-stopping pairs) and rerun this test with `detection/brier`. Success would be the mutual ECE inside its null range (below about 0.0099) without losing the joint Brier lead.
2. **Merge ties in `ece`** (bin by value for tied predictions), or report the constant's ECE as its rate gap, so the constant's row reads as a baseline. This needs a context change and your sign-off.
3. **Future work, not now:** MLP encodings or input transforms, and several MLP seeds.

### Review notes

_Reviewer notes go here._
