# detection / ece_mc_null : 2026-12-19_212953_9ea1730-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-19T21:26:12 | 2026-12-19T21:27:11 |
| Data and split | written | claude-opus-5-5 | 2026-12-19T21:33:13 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-19T21:33:13 | 2026-12-19T22:34:10 |

| key | value |
|---|---|
| created | 2026-12-19T21:29:53 |
| previous run | – |
| exact rerun of | – |

**Computed notes**

- MC null ECE p value at its floor 1/(1000 + 1) = 0.0010 for: constant non_mutual, constant mutual, constant pooled, full classifier non_mutual, full classifier mutual.
- constant predicts 0.9013 for every target. ece() does not merge tied predictions, so its 15 bins are arbitrary but fixed chunks of one value (argsort order of ties, the same in every null draw).
- Run from a working tree with uncommitted changes (spec.json environment.git lists the changed files).

## 1. Context

### What

This test measures how well calibrated each model's per-target detection probabilities P(detected) are on held-out scenes. The measure is the expected calibration error (ECE): the average gap, over bins of predictions, between the mean predicted probability and the observed detection rate. It compares three models: the constant baseline B1, the MLP baseline B4, and the production `FullClassifier` ("Ours"). Each is scored on three branches:
- **non-mutual:** targets predicted by the independent classifier
- **mutual:** pair targets, using marginals of the 4-class pair model
- **pooled:** both together

A Monte Carlo null gives each ECE a p-value. The null asks whether an ECE this large could arise from finite-sample noise if the model's probabilities were exactly right.

Calibration matters for the simulator because the abstraction samples detections from these probabilities. A model that says 0.95 where targets are detected 90% of the time will simulate too many detections in that regime, even if it ranks targets well (AUROC) and scores a decent Brier.

### How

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

### Expectation

**Effect size is the ECE itself, in probability units.** For example, an ECE of 0.01 means predictions are off from the observed rate by about 1 percentage point on average over bins. Read it against what matters for the simulator, and compare it across models on the same branch.

**A good model** has a small ECE on every branch, and its p-value is not small. That is, its ECE is within the range the null produces. Its ECE on mutual should not be much worse than on non-mutual. A large mutual ECE would mean the pair model's marginals are biased, which the simulator would carry into every pair it samples.

**A bad model** has an ECE on some branch well beyond the null's range. The histogram shows how far beyond.

**Constant (B1).** By the triangle inequality, its ECE on a branch is at least |B1's rate − that branch's detection rate|. So expect a clear rejection on any branch whose rate differs from B1's pooled training rate. On the pooled branch the rates match more closely, so its ECE there may be close to the null.

**Ours vs MLP.** The full classifier should have an ECE no larger than the MLP's on each branch. Pay most attention to the mutual branch, where the two models differ in structure. If the MLP is better calibrated there, the pair model's marginals are the weak point.

**Pooled can hide errors.** If one branch is over-predicted and the other under-predicted, the errors can partly cancel inside pooled bins. A small pooled ECE with larger branch ECEs is not a sign of a good model.

**Significance.** With 4,146–9,914 targets per branch, the null's spread is narrow. Even a modest, practically harmless miscalibration can push p to its floor of 0.0010. A p-value at the floor on several cells is likely and is not by itself a verdict. The ECE value decides whether the miscalibration matters.

**Relation to the Brier MC null.** ECE measures average bias within bins. It cannot see over- or underconfidence that cancels inside a bin. The Brier null in `detection/brier` is sensitive to sharpness but averages over all targets. If a model rejects one test and not the other, that says which kind of miscalibration it has.

### Caveats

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
| constant | ConstantClassifier | src/evaluation/baselines/models/constant.joblib | f3c7a5b1763e | 2026-12-19T18:35:11 |
| mlp | MLP | src/evaluation/baselines/models/MLP.joblib | 3aded44c31b6 | 2026-12-19T21:01:01 |
| full classifier | FullClassifier | models/full_classifier.joblib | fae935674260 | 2026-12-19T20:34:14 |

<details><summary>model settings</summary>

```json
{
  "constant": {
    "class": "src.evaluation.baselines.detection_classes.ConstantClassifier",
    "settings": {
      "error_cols": [
        "range_error_m",
        "rx_azimuth_error_deg",
        "rx_elevation_error_deg"
      ],
      "sampling": "Bernoulli(rate), errors ~ multivariate normal(mean, cov) of detected rows"
    },
    "fitted": {
      "rate": 0.9013346638393414,
      "mean": [
        0.32192798952031787,
        -0.0025425609094397034,
        0.007385504042528231
      ]
    },
    "role": "B1, BSS reference, pairs as product of marginals"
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
              "n_features_in_": 23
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
              "n_features_in_": 23
            }
          }
        }
      }
    },
    "role": "B4, pairs as product of marginals"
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
          "best_iteration": 75,
          "num_trees": 75,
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
| feature_file | path: data/feature_cache/full_class_features.csv, sha256: 89d2f25364bd9d34d5daef5175236f8d6b07c17d109ea1761fa5732cc5778fd5 |
| split | method: GroupShuffleSplit by (scenario_id, drop_id) via group_split, test_size: 0.2, random_state: 42 |

### Environment

| key | value |
|---|---|
| commit | 9ea1730 (main) |
| uncommitted changes | yes, 5 files, sha256 3158afdb98db |
| untracked files | 3 |
| python | 3.12.3 |
| packages | numpy 2.5.2, polars 1.44.1, scikit-learn 1.9.0, lightgbm 4.7.0.99, plotly 7.0.0, kaleido 1.5.2, scipy 1.18.1, shap 0.52.0 |
| platform | Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| timestamp | 2026-12-19T21:29:53 |

### Data and split (agent)

#### Dataset

The loader is `load_class()` in `src/data/load.py`. It reads `data/feature_cache/full_class_features.csv`, sha256 `89d2f253…8fd5` (`spec.json` extra.feature_file). This is the same file hash `models/train_manifest.json` records for training the full classifier.

One row is one target in one drop. The keys are `scenario_id`, `drop_id`, `target_id`. The label is `detected` (0/1), which comes from whether the ISAC error row has a position error. The features are the union of the `IndepFeature` and `PairFeature` columns.

Each target is assigned to a branch at evaluation time. It is **mutual** if its group over (`scenario_id`, `drop_id`, `nn_norm_range_sep`) has exactly 2 rows, i.e. it and its nearest neighbour are each other's nearest neighbour. Otherwise it is **non-mutual**. Mutual targets are also scored as pairs (one row per pair, a 4-class outcome).

#### Split

`group_split(tags, labels, features, return_tags = True)` is a single `GroupShuffleSplit` with `test_size = 0.2`, `random_state = 42` (`spec.json` extra.split). These are the defaults `TEST_SIZE` / `SPLIT_SEED` that the saved models were trained with.

- **Train side (40,085 rows).** Used only to train the models, before this run. Nothing from it is read at evaluation time.
  - The full classifier was trained on a second group split of this side: fit part plus early-stopping part (`scripts/train.py`).
  - The MLP was trained on the first part of a similar inner group split.
  - B1's rate is the mean over the whole train side.
- **Test side (9,914 rows).** Every metric and every null simulation in this run uses these rows only.

There are no folds inside the test and no bootstrap. The only resampling is the MC null simulation (p-values).

#### Groups and seeds

- **Split groups:** a polars hash of the struct (`scenario_id`, `drop_id`), so whole drops go to one side. This run used polars 1.44.1, the same version recorded in `models/train_manifest.json` for training. So the hash and the split are the ones the models were trained against.
- **Split seed:** `random_state = 42`.
- **Model training seeds** (recorded in the model params): LightGBM `seed = 42` for both full-classifier parts, `deterministic = true`, on CPU. The MLP's `random_state = 42`.
- **MC null ECE:** 1000 simulated label sets drawn from each model's own samplers, `default_rng(42)` (`settings.null_seed`). The draws are not grouped; each target is drawn independently given its probability, and each pair from its 4-class joint. Same seed and sampler calls as the Brier null in `detection/brier` run `2026-12-19_212853_9ea1730-dirty`, so both are scored on identical simulated label sets.

#### Scenario breakdown

From `spec.json` data:

| | train | test |
|---|---|---|
| rows (targets) | 40,085 | 9,914 |
| scenarios | 5 | 5 |
| drops | 18,266 | 4,567 |
| drops with 1 / 2 / 3 / 4 / 5 targets | 7,965 / 3,984 / 2,705 / 2,023 / 1,589 | 2,035 / 1,016 / 628 / 477 / 411 |

The test side holds 4,567 of 22,833 drops, which is 20.0%. All 5 scenarios appear on both sides, so the split holds out drops, not scenarios.

Test branches (`spec.json` data.test):

| | targets | pairs | detection rate |
|---|---|---|---|
| non-mutual | 4,146 | – | 0.9313 |
| mutual | 5,768 | 2,884 | 0.8776 |
| pooled | 9,914 | – | 0.9000 |

These match the paper's stated 9,914 test targets, 4,146 non-mutual targets and 2,884 mutual pairs.

#### Models

- **constant (B1):** `ConstantClassifier` from `src/evaluation/baselines/models/constant.joblib`, sha256 `f3c7a5b1…698c`, modified 2026-12-19T18:35:11.
  - Fitted rate 0.9013 (mean of `detected` over the train side), predicted for every test target.
  - Pairs are the product of the two marginals.
  - Its Gaussian error model is stored but unused here.
  - Trained on the train side only, so the test side is held out.
- **mlp (B4):** `MLP` from `src/evaluation/baselines/models/MLP.joblib`, sha256 `3aded44c…ec31`, modified 2026-12-19T21:01:01.
  - sklearn `MLPClassifier` (64, 64), tanh, adam, with a mean imputer (with missing-value indicator) and a standard scaler in front.
  - 21 `IndepFeature` inputs, which become 23 after the missing-value indicators.
  - Refit earlier on 2026-12-19 (the same file as the previous brier run, sha256 unchanged) on the first part of an inner group split of the train side. sklearn's early stopping uses a random, ungrouped 10% of those rows.
  - Pairs are the product of the two marginals.
  - The test side is held out.
- **full classifier (ours):** `FullClassifier` from `models/full_classifier.joblib`, sha256 `fae93567…80e2`, modified 2026-12-19T20:34:14.
  - Independent LightGBM binary model for non-mutual targets (best_iteration 75).
  - LightGBM 4-class pair model for mutual pairs (best_iteration 174; 696 trees = 174 × 4 classes).
  - Trained by `scripts/train.py` on the fit part of the train side, with early stopping on the rest of the train side.
  - The test side is held out.

#### Notes

- **Inner split sizes aren't recorded.** `spec.json` doesn't record the inner-split sizes for the MLP or for the full classifier's fit / early-stopping parts. When the MLP was refit, it printed 32,198 fit rows and 7,887 inner-validation rows that `MLP.fit` ignores. Those numbers come from the refit's console output, not from this run's files. The full classifier's split counts are in `models/train_manifest.json`.
- **No scene-level resampling.** This test has no bootstrap. The test side holds only 5 scenarios, all of which also appear on the train side.
- **The run came from a working tree with uncommitted changes.** The changes are this session's edits to `scripts/detection_testing.py`, `scripts/pd_vs_distance.py`, `detection_classes.py` and `detection_tests.py`, plus the `MDN.joblib` → `MLP.joblib` replacement. `spec.json` lists them and records `changed_sha256`.
- **B1 predates both other models.** `constant.joblib` is older than the full classifier and the MLP. As a single training mean, its value doesn't depend on when it was fit.

#### Review notes

_Reviewer notes go here._

## 3. Results

### Headline numbers

| model | branch | ece | ece_null_95 | ece_p_value |
|---|---|---|---|---|
| constant | non_mutual | 0.03785 | 0.01947 | 0.000999 |
| constant | mutual | 0.04921 | 0.0165 | 0.000999 |
| constant | pooled | 0.03989 | 0.0122 | 0.000999 |
| mlp | non_mutual | 0.007823 | 0.00778 | 0.04496 |
| mlp | mutual | 0.01195 | 0.01166 | 0.03696 |
| mlp | pooled | 0.005471 | 0.00749 | 0.3566 |
| full classifier | non_mutual | 0.01585 | 0.01036 | 0.000999 |
| full classifier | mutual | 0.01558 | 0.009893 | 0.000999 |
| full classifier | pooled | 0.007512 | 0.007193 | 0.03097 |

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

The MLP is the best-calibrated model on every branch: ECE 0.0078 (non-mutual), 0.0119 (mutual) and 0.0055 (pooled), i.e. about 1 percentage point or less. Its p-values sit just under 0.05 on the two branches and are not small pooled (0.357). The full classifier's ECE is about 1.6 percentage points on both branches (0.0159 and 0.0156), with p at the floor of 0.0010. That is about twice the MLP's ECE on non-mutual and 1.3 times on mutual. The constant baseline's ECE (0.038–0.049) is rejected everywhere. On pooled, though, its ECE is driven by the order of the test rows, not by its predictions (see Concerns).

### Against expectation

From `tables/ece_null.csv`:

| model | branch | ECE | null 95th pct | p |
|---|---|---|---|---|
| constant | non-mutual | 0.03785 | 0.01947 | 0.0010 (floor) |
| constant | mutual | 0.04921 | 0.01650 | 0.0010 (floor) |
| constant | pooled | 0.03989 | 0.01220 | 0.0010 (floor) |
| mlp | non-mutual | 0.007823 | 0.007780 | 0.0450 |
| mlp | mutual | 0.01195 | 0.01166 | 0.0370 |
| mlp | pooled | 0.005471 | 0.007490 | 0.3566 |
| ours | non-mutual | 0.01585 | 0.01036 | 0.0010 (floor) |
| ours | mutual | 0.01558 | 0.009893 | 0.0010 (floor) |
| ours | pooled | 0.007512 | 0.007193 | 0.0310 |

**A good model has a small ECE on every branch and a p-value that is not small.**
- The MLP comes closest. Its branch ECEs are at the edge of the null's range: each is within about 0.0003 of the 95th percentile. Its p-values are 0.0450 and 0.0370, and its pooled ECE is well inside the null.
- The full classifier's ECEs on both branches lie well beyond the null's 95th percentile: 0.01585 against 0.01036, and 0.01558 against 0.009893.

**Mutual not much worse than non-mutual.**
- Ours: met (0.01558 vs 0.01585).
- MLP: mutual is higher (0.01195 vs 0.007823). The MLP's mutual ECE is still lower than Ours' mutual ECE.

The context's worry was that the pair model's marginals would be biased. They are, by about 1.6 percentage points on average across bins, which is more than the MLP's bias on the same targets.

**Constant (B1): ECE ≥ |B1's rate − branch rate|.** B1 predicts 0.9013. The test branch rates are 0.9313 (non-mutual), 0.8776 (mutual) and 0.9000 (pooled), from `spec.json` data.test.detection_rate.

| branch | bound | ECE | |
|---|---|---|---|
| non-mutual | 0.0300 | 0.03785 | holds |
| mutual | 0.0237 | 0.04921 | holds |
| pooled | 0.0013 | 0.03989 | 30 times the bound |

The context expected the pooled ECE "may be close to the null". It isn't. The pooled ECE is an artifact of how tied predictions are binned; see Concerns.

**Ours vs MLP: Ours' ECE no larger than the MLP's on each branch.** Not met on any branch:

| branch | Ours | MLP |
|---|---|---|
| non-mutual | 0.01585 | 0.007823 |
| mutual | 0.01558 | 0.01195 |
| pooled | 0.007512 | 0.005471 |

The context asked for most attention to the mutual branch. There the MLP's marginals are better calibrated than the pair model's, so the pair model's marginals are a weak point. The non-mutual gap is larger still, though: about double, from the independent classifier.

**Pooled can hide errors.** For Ours, the pooled ECE (0.007512) is less than half of either branch ECE. This is consistent with the opposite-direction errors found by the Brier MC null in `detection/brier` run `2026-12-19_212853_9ea1730-dirty` (non-mutual underconfident, mutual overconfident) partly cancelling within pooled bins. Part of the drop is also the smaller finite-sample noise on 9,914 targets vs 4,146 / 5,768 (context caveat). This test cannot separate the two causes.

**Relation to the Brier MC null.** Both runs use the same 1000 simulated label sets.
- **Ours:** rejected by both tests on both branches. Its probabilities are off in average bias within bins (ECE) and in sharpness (Brier null z −5.22 non-mutual, +7.01 mutual).
- **MLP:** the Brier null does not reject it anywhere (p ≥ 0.86 on the per-target branches), but ECE is borderline on the two branches (p 0.0450, 0.0370). The MLP's probabilities have the right overall sharpness, with a small bias in some bins of about 1 percentage point or less. That is the "rejects one and not the other" case the context describes: mild bin-level bias without a sharpness problem.

### Effect size vs significance

The effect size is the ECE in probability units, as the context specifies.

**Cells at the one-sided floor 1/1001 ≈ 0.0010:** all three Constant cells, and Ours non-mutual and mutual (computed notes). For these, the p-value only says "beyond every null draw". The ECE decides whether the miscalibration matters:
- **Ours, about 1.6 percentage points on each branch.** A simulator sampling from these probabilities would be off by that much in detection rate, on average over bins. That is twice the MLP's error on non-mutual and 1.3 times on mutual. For a quantity whose base rate is about 0.90, an error of about 1.6 points is a sizeable fraction of the 10% miss rate the simulator has to reproduce.
- **Constant, 3.8–4.9 points:** an order of magnitude above the learned models. Not informative about them.

**Cells not at the floor:**
- MLP non-mutual (0.0450), MLP mutual (0.0370), Ours pooled (0.0310).
- None of these survives a correction for the 9 cells tested (e.g. Bonferroni 0.05/9 ≈ 0.0056).
- The MLP's ECEs exceed the null's 95th percentile by only 0.00004 (non-mutual) and 0.00029 (mutual). Those excesses are far too small to matter for the simulator.

**Sample size alone does not explain the rejections.** The MLP, on the same targets, is not rejected after correction anywhere, while Ours is rejected at the floor on both branches. The rejections reflect Ours' larger ECE.

### Change since last run

None. This is the first run of this test.

### Concerns and anomalies

- **Constant's ECE comes from row order.**
  - `ece()` sorts with `np.argsort`, which leaves tied values in their original row order. The test rows are ordered by scenario.
  - So the constant baseline's 15 equal-mass bins are contiguous blocks of scenarios, and its ECE measures how much the scenarios' detection rates differ from one another. It is not a property of the constant's predictions.
  - I checked this outside the record (not part of this run's files): argsort returns the identity order for the constant's predictions, the test rows are sorted by `scenario_id`, and one scenario has a much lower detection rate than the other four.
  - That is why the pooled ECE is 30 times the bound.
  - The null draws labels independently of row order, so its p-value is valid for the question "are the outcomes consistent with B1?" (they aren't: detection rates differ by scenario). But the ECE number for Constant should not be quoted as a measure of its calibration.
  - The learned models have far fewer ties, so this does not affect them materially.
- **Scenario-level variation is large and unmodelled by Constant.** The same check shows a scenario with a clearly lower detection rate. Neither this test nor `detection/brier` breaks results down by scenario. With only 5 scenarios, a model could be well calibrated overall and miscalibrated within a scenario.
- **No CI on any ECE.** Differences between models (e.g. 0.01195 vs 0.01558 on mutual) have no uncertainty attached beyond the null for each model.
- **This run came from a working tree with uncommitted changes.** `spec.json` lists the changed files and `changed_sha256`.

### Next steps

1. **Fix the tie handling in `ece()` so the constant baseline's ECE means something.** Either merge tied predictions into one bin, as `murphy_decomp` already does, or break ties randomly with a fixed seed. Then Constant's ECE becomes |rate − branch rate| plus noise. This is a code change, followed by a new run.
2. **Add a per-scenario ECE breakdown** for the learned models, with one row per `scenario_id` and branch. The constant's artifact shows that detection rates differ strongly between scenarios. This checks whether Ours' 1.6-point ECE is spread evenly or concentrated in one scenario.
3. **Add reliability diagrams per branch** (mean p vs observed rate in each of the 15 bins) for Ours and the MLP as record figures. They show where Ours' bias sits: high-p bins on non-mutual (underconfidence would show as observed > predicted) or overconfident bins on mutual.
4. **Recalibrate Ours branch by branch** (temperature or Platt scaling on the early-stopping split) and rerun both this test and `detection/brier`. Success would be branch ECEs at or below the MLP's (0.0078 / 0.0119) and p-values off the floor.
5. **Bootstrap the ECE by drop** for each model to give model-vs-model ECE differences a CI. This would reuse the drop grouping from `detection/brier`.
