# detection / c2st : 2026-12-19_222815_9ea1730-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-19T22:20:41 | 2026-12-19T22:24:53 |
| Data and split | written | claude-opus-5-5 | 2026-12-19T22:29:19 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-19T22:29:58 | 2026-12-19T22:34:13 |

| key | value |
|---|---|
| created | 2026-12-19T22:28:15 |
| previous run | – |
| exact rerun of | – |

**Computed notes**

- C2ST p value at its floor 1/(50 + 1) = 0.0196 for: constant, mlp, full classifier.
- constant: detected rank 5 of 23, nn_detected rank 6 of 23 by gain; null AUC range [0.4949, 0.5075].
- mlp: detected rank 10 of 23, nn_detected rank 11 of 23 by gain; null AUC range [0.4956, 0.5081].
- full classifier: detected rank 14 of 23, nn_detected rank 16 of 23 by gain; null AUC range [0.4936, 0.5059].
- constant predicts 0.9245 for every non mutual target and the pair outcome frequencies [0.0070, 0.1097, 0.1097, 0.7737] for every mutual pair (marginal 0.8833), so its simulated detections ignore every feature.
- Run from a working tree with uncommitted changes (spec.json environment.git lists the changed files).

## 1. Context

### What

This test asks whether a classifier can tell real detection outcomes from detection outcomes simulated by a model, on held-out scenes. A real row is a test target's features with its ISAC `detected` label. A simulated row is the same features with `detected` drawn from the model. Both kinds of row also carry the mutual partner's outcome. A LightGBM discriminator is trained to separate the two, and its out-of-fold AUC measures how far apart they are. AUC near the null means the model's simulated detections look like the real ones. It compares three models:
- **constant:** the paper's per-branch training rates
- **mlp:** the MLP baseline B4
- **full classifier:** the production model ("Ours")

Brier and ECE look at the probabilities. This test looks at the samples the simulator actually produces. Unlike those tests, it is not limited to bins or to a single average. It can pick up any feature region where the model's detection rate is wrong, and any wrong coupling between the two targets of a mutual pair, as long as the discriminator can learn it from the features it sees.

### How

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

### Expectation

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

### Caveats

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

### Review notes

_Reviewer notes go here._

## 2. Spec

### Settings

| setting | value |
|---|---|
| n_null | 50 |
| n_folds | 5 |
| fold_groups | (scenario_id, drop_id) |
| seed | 42 |
| num_boost_round | 200 |
| discriminator_params | objective: binary, metric: auc, learning_rate: 0.05, num_leaves: 31, min_data_in_leaf: 50, feature_fraction: 0.8, bagging_fraction: 0.8, bagging_freq: 1, lambda_l2: 1, verbosity: -1, seed: 42, device: cpu, num_threads: 6 |
| features | bistatic_range_m, log_R, az_off_boresight, rx_elevation_deg, radial_velocity, abs_bistatic_doppler_hz, speed, abs_frac_u, abs_frac_v, n_mpc, rss_max, rss_total_db, k_factor_db, dom_excess_delay, rms_delay_spread, aoa_spread_w, zoa_spread_w, first_rss_minus_dom, n_targets, nn_norm_range_sep, nn_norm_ang_sep, detected, nn_detected |
| null_p | one sided (null >= observed) |

### Data facts

| split | rows | n_scenarios | n_drops | targets_per_drop | n_non_mutual_targets | n_mutual_targets | n_mutual_pairs | detection_rate |
|---|---|---|---|---|---|---|---|---|
| train | 40085 | 5 | 18266 | 1: 7965, 2: 3984, 3: 2705, 4: 2023, 5: 1589 | – | – | – | – |
| test | 9914 | 5 | 4567 | 1: 2035, 2: 1016, 3: 628, 4: 477, 5: 411 | 4146 | 5768 | 2884 | non_mutual: 0.9313, mutual: 0.8776, pooled: 0.9 |

### Models

| model | class | file | sha256 | modified |
|---|---|---|---|---|
| constant | BranchRateClassifier | src/evaluation/baselines/models/branch_rate.joblib | d3edfe1048c1 | 2026-12-19T22:18:19 |
| mlp | MLP | src/evaluation/baselines/models/MLP.joblib | 3aded44c31b6 | 2026-12-19T21:01:01 |
| full classifier | FullClassifier | models/full_classifier.joblib | fae935674260 | 2026-12-19T20:34:14 |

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
| uncommitted changes | yes, 5 files, sha256 6a7ce560813d |
| untracked files | 4 |
| python | 3.12.3 |
| packages | numpy 2.5.2, polars 1.44.1, scikit-learn 1.9.0, lightgbm 4.7.0.99, plotly 7.0.0, kaleido 1.5.2, scipy 1.18.1, shap 0.52.0 |
| platform | Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| timestamp | 2026-12-19T22:28:15 |

### Data and split (agent)

#### Dataset

The loader is `load_class()` in `src/data/load.py`. It reads `data/feature_cache/full_class_features.csv`, sha256 `89d2f253…8fd5` (`spec.json` extra.feature_file). This is the same file hash `models/train_manifest.json` records for training the full classifier.

One row is one target in one drop. The keys are `scenario_id`, `drop_id`, `target_id`. The label is `detected` (0/1), which comes from whether the ISAC error row has a position error.

Each target is assigned to a branch at evaluation time. It is **mutual** if its group over (`scenario_id`, `drop_id`, `nn_norm_range_sep`) has exactly 2 rows, i.e. it and its nearest neighbour are each other's nearest neighbour. Otherwise it is **non-mutual**. Mutual pairs are simulated jointly, one 4-class outcome per pair.

**What the discriminator sees** (`spec.json` settings.features). Each test target gives one real row and one simulated row, each with 23 inputs:
- the 21 `IndepFeature` columns
- `detected`, real (ISAC) or simulated
- `nn_detected`: the partner's `detected` from the same frame, null for non-mutual targets

So each discriminator fit uses 19,828 rows: 9,914 real and 9,914 simulated. Each mutual target appears once, and its partner's outcome appears as `nn_detected`.

#### Split

`group_split(tags, labels, features, return_tags = True)` is a single `GroupShuffleSplit` with `test_size = 0.2`, `random_state = 42` (`spec.json` extra.split). These are the defaults `TEST_SIZE` / `SPLIT_SEED` that the saved models were trained with.

- **Train side (40,085 rows).** Used only to train the models, before this run. Nothing from it is read at evaluation time.
  - The full classifier was trained on a second group split of this side: fit part plus early-stopping part (`scripts/train.py`).
  - The MLP and the constant were both fit on the first part of the same inner group split.
- **Test side (9,914 rows).** Every real and simulated row in this run comes from these rows only.

**Folds inside the test.** Each discriminator, both real-vs-simulated and every null fit, uses `GroupKFold(n_splits = 5)` over the test rows, grouped by scene (`settings.n_folds`, `settings.fold_groups`). A target's real and simulated rows share a group, so they always fall in the same fold. The AUC is computed from the out-of-fold predictions on all 19,828 rows. `GroupKFold` is not shuffled, so the fold assignment is the same for every fit and every model.

#### Groups and seeds

- **Split groups:** a polars hash of the struct (`scenario_id`, `drop_id`), so whole drops go to one side. This run used polars 1.44.1, the same version recorded in `models/train_manifest.json` for training. So the hash and the split are the ones the models were trained against.
- **Split seed:** `random_state = 42`.
- **Model training seeds** (recorded in the model params): LightGBM `seed = 42` for both full-classifier parts, `deterministic = true`, on CPU. The MLP's `random_state = 42`. The constant has no randomness.
- **Simulation seed:** `default_rng(42)` restarts for each model (`settings.seed`). The first draw goes to the real-vs-simulated fit, then two draws to each of the 50 null fits (`settings.n_null`).
- **C2ST folds:** the same scene hash as the split; `GroupKFold` has no seed.
- **Discriminator seed:** LightGBM `seed = 42`, 200 rounds, 6 threads, CPU, without `deterministic = true` (`settings.discriminator_params`, `settings.num_boost_round`).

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

- **constant:** `BranchRateClassifier` from `src/evaluation/baselines/models/branch_rate.joblib`, sha256 `d3edfe10…2f3f`, modified 2026-12-19T22:18:19.
  - It predicts the fitted non-mutual rate of 0.9245 for every non-mutual test target.
  - Every mutual pair gets the fitted pair-outcome frequencies [0.0070, 0.1097, 0.1097, 0.7737] (neither, only b, only a, both), so each target's marginal is 0.8833.
  - It was fit on the first part of the inner group split of the train side, the same rows as the MLP. The test side is held out.
- **mlp (B4):** `MLP` from `src/evaluation/baselines/models/MLP.joblib`, sha256 `3aded44c…ec31`, modified 2026-12-19T21:01:01.
  - sklearn `MLPClassifier` (64, 64), tanh, adam, with a mean imputer (with missing-value indicator) and a standard scaler in front.
  - 21 `IndepFeature` inputs, which become 23 after the missing-value indicators.
  - It is the same file as in the 2026-12-19 brier and ECE runs. sklearn's early stopping uses a random, ungrouped 10% of the inner fit rows.
  - Pairs are simulated from the product of the two marginals, i.e. independently.
  - The test side is held out.
- **full classifier (ours):** `FullClassifier` from `models/full_classifier.joblib`, sha256 `fae93567…80e2`, modified 2026-12-19T20:34:14.
  - Independent LightGBM binary model for non-mutual targets (best_iteration 75).
  - LightGBM 4-class pair model for mutual pairs (best_iteration 174; 696 trees = 174 × 4 classes). Pairs are simulated from its joint.
  - Trained by `scripts/train.py` on the fit part of the train side, with early stopping on the rest of the train side.
  - The test side is held out.

#### Notes

- **The frozen `context.md` describes two columns the run doesn't have.** It lists `auc_excess` (AUC − null mean) and `auc_minus_half` in the `c2st` table and names `auc_excess` as the effect size. After signing off the context, the user asked for the AUC itself to be reported instead, so the code no longer writes those columns. The table has `auc`, `acc`, `null_mean`, `null_95`, `p_value`, and the headline scalars are `c2st_auc`, `c2st_acc`, `c2st_null_95`, `c2st_p_value`. The source context should be updated to match before the next run.
- **Inner split sizes aren't recorded.** `spec.json` doesn't record the inner-split sizes for the MLP and the constant, or for the full classifier's fit / early-stopping parts. When the MLP and constant were fit, they printed 32,198 fit rows, but that comes from console output, not from this run's files. The full classifier's split counts are in `models/train_manifest.json`.
- **No scene-level resampling.** This test has no bootstrap. The test side holds only 5 scenarios, all of which also appear on the train side.
- **The run came from a working tree with uncommitted changes.** These are this session's edits to `scripts/detection_testing.py`, `scripts/pd_vs_distance.py`, `detection_classes.py` and `detection_tests.py`, plus the `MDN.joblib` → `MLP.joblib` replacement. `spec.json` lists them and records `changed_sha256`. `branch_rate.joblib` and `MLP.joblib` are untracked files.

#### Review notes

_Reviewer notes go here._

## 3. Results

### Headline numbers

| model | c2st_auc | c2st_acc | c2st_null_95 | c2st_p_value |
|---|---|---|---|---|
| constant | 0.6176 | 0.5771 | 0.5052 | 0.01961 |
| mlp | 0.532 | 0.5169 | 0.5055 | 0.01961 |
| full classifier | 0.5096 | 0.5051 | 0.5033 | 0.01961 |

### Tables

CSV files are kept locally and not committed.

- [c2st](tables/c2st.csv) : 3 rows
- [c2st_null_aucs](tables/c2st_null_aucs.csv) : 150 rows
- [c2st_importance_constant](tables/c2st_importance_constant.csv) : 23 rows
- [c2st_importance_mlp](tables/c2st_importance_mlp.csv) : 23 rows
- [c2st_importance_full_classifier](tables/c2st_importance_full_classifier.csv) : 23 rows

### Figures

![Out of fold AUC of real vs constant against 50 AUCs of two independent constant draws against each other](figures/c2st_null_constant.png)

![Mean gain per feature over the 5 fold discriminators, real vs constant](figures/c2st_importance_constant.png)

![Out of fold AUC of real vs mlp against 50 AUCs of two independent mlp draws against each other](figures/c2st_null_mlp.png)

![Mean gain per feature over the 5 fold discriminators, real vs mlp](figures/c2st_importance_mlp.png)

![Out of fold AUC of real vs full classifier against 50 AUCs of two independent full classifier draws against each other](figures/c2st_null_full_classifier.png)

![Mean gain per feature over the 5 fold discriminators, real vs full classifier](figures/c2st_importance_full_classifier.png)

## 4. Analysis (agent)

### Summary

All three models can be told apart from the real detections: each observed AUC is above all 50 of its null AUCs, so every p sits at the floor 0.0196. The full classifier is by far the hardest to tell apart, with AUC 0.5096, compared with 0.5320 for the MLP and 0.6176 for the constant. On this test, Ours' simulated detections are closer to the real ones than the MLP's. That is the opposite of the ECE ranking from the 2026-12-19 runs, where the MLP was better calibrated.

### Against expectation

**Effect size.** Following the user's instruction after sign-off, this analysis reads the AUC itself, not `auc_excess` as the context says (see Concerns). The null AUCs give the scale: their means are 0.4999 (constant), 0.5004 (mlp) and 0.5004 (full classifier), and their standard deviations over the 50 draws, computed from `c2st_null_aucs.csv`, are 0.0030, 0.0028 and 0.0023.

**A good model vs a bad model.** No model has an AUC inside its null range:

| model | AUC | accuracy | null range (50 draws) | null 95th pct | p |
|---|---|---|---|---|---|
| constant | 0.6176 | 0.5771 | [0.4949, 0.5075] | 0.5052 | 0.0196 |
| mlp | 0.5320 | 0.5169 | [0.4956, 0.5081] | 0.5055 | 0.0196 |
| full classifier | 0.5096 | 0.5051 | [0.4936, 0.5059] | 0.5033 | 0.0196 |

Ours is 0.0037 above its largest null AUC and the MLP 0.0239 above its own. So Ours is detectably different from the real data, but only just. The MLP is clearly different.

**Constant.** As expected it is the most separated, at AUC 0.6176. That confirms the discriminator is strong enough to judge the learned models. Its gain is highest on `rss_max` (4,886), `nn_norm_range_sep` (2,979), `nn_norm_ang_sep` (2,436) and `rss_total_db` (1,937), followed by `detected` (rank 5 of 23) and `nn_detected` (rank 6). This is the expected pattern for a model that ignores features: real detections depend on signal strength and neighbour separation, and simulated ones don't.

**Ours vs MLP.** The context set out what each outcome would mean. The C2ST ranks Ours better: its AUC is 0.0224 lower than the MLP's, which is about 8–10 null standard deviations. That is far more than one real-vs-simulated draw could produce by chance (see Effect size). By the context's reading, this is a difference the Brier and ECE averages did not show.
- The ECE run (`ece_mc_null` 2026-12-19_212953) has the MLP better calibrated on non-mutual (ECE 0.007823 vs 0.01585) and mutual (0.01195 vs 0.01558).
- The brier run (2026-12-19_212853) has Ours ahead on the pair joint (joint Brier 0.2148 vs 0.2240), and the MLP's independent joint consistent with its own null (p 0.6274).

**Where the MLP's difference lies.** The importance plots don't point at one place.
- **`nn_detected`** was the context's marker for a coupling error. It ranks 11 of 23 for the MLP and 16 of 23 for Ours. `detected` ranks 10 and 14. Both rank somewhat higher for the MLP, which fits a coupling or rate error, but neither stands out.
- **Top features.** For both learned models the two neighbour-separation features lead: the MLP has `nn_norm_ang_sep` 1,270 and `nn_norm_range_sep` 1,190; Ours has 919 and 916. Then come `abs_frac_v`, `abs_frac_u` and `rss_max`, at similar levels for both.
- **Reading gain in a C2ST.** Real and simulated copies share identical features, so gain on a feature can only come from splits that combine it with `detected` or `nn_detected`. High gain on the neighbour-separation features therefore says the MLP's errors sit in particular neighbour geometries. Whether that comes from the missing pair coupling or from its marginal rates there, gain alone can't say.

**Significance.** As the context predicted, all three p-values are at the floor 1/51 ≈ 0.0196, so p can't rank the models. The AUC does.

### Effect size vs significance

- **Every p is at the floor 0.0196.** This is because each observed AUC is above all 50 null AUCs, and 50 replications can't give a smaller p. A larger `n_null` would lower the floor but not change the ranking, since even Ours is outside its null range.
- **How large are the effects?** For a sense of scale, the accuracy at 0.5 shows how often the discriminator labels a row correctly: 57.7% for the constant, 51.7% for the MLP, 50.5% for Ours, against 50% by chance.
  - **The MLP's** AUC of 0.5320 is a small effect in absolute terms. But with detection rates around 0.9, few labels differ between a good and a bad simulation, so it is 0.0239 beyond anything its null produced.
  - **Ours'** 0.5096 is 0.0037 beyond its null maximum, about 1.6 null standard deviations above the null's upper edge. It is a real but small difference.
- **Would it change a decision?** Yes, for the Ours-vs-MLP comparison. The ranking is the reverse of ECE, and the gap of 0.0224 is far larger than the draw-to-draw noise of about 0.002–0.003 that one observed draw carries. For whether Ours "passes", it would not: Ours is detectably different, but by a margin a different simulated draw could shrink.

### Change since last run

None. This is the first run of this test.

### Concerns and anomalies

- **The frozen `context.md` names a different effect size from the one reported here.** It lists `auc_excess` and `auc_minus_half` in the `c2st` table and calls `auc_excess` the effect size. The user signed off the context, then asked for the AUC to be reported instead, so the code no longer writes those two columns. This analysis follows the user's instruction. The source context `src/evaluation/contexts/detection/c2st.md` should be updated to match before the next run.
- **One observed draw per model.** Each observed AUC comes from a single simulated draw. The null standard deviations of 0.0023–0.0030 measure that draw-to-draw noise. Ours' margin over its null maximum (0.0037) is only slightly larger than that, so another draw could put Ours inside its null range. The MLP's margin (0.0239) and the Ours-vs-MLP gap (0.0224) are not at risk from draw noise.
- **The rankings disagree across tests, and this run alone can't explain why.** C2ST sees the joint of a target and its partner and local regions of feature space. ECE sees binned marginal averages, which can cancel within a bin. Both results can hold at once: Ours has the larger average bias per bin, while the MLP is further off in some feature regions or in the pair coupling. The importance plots hint at neighbour geometry but don't separate these two explanations.
- **Gain isn't comparable across models.** Total gain grows with how separable the two samples are: the constant's top feature has 4,886, the learned models' about 900–1,300. Compare ranks within a model, not gain values across models.
- **The ECE and brier runs cited here used a different constant.** They used the one-rate `ConstantClassifier`, not this run's per-branch constant, and are still awaiting review. Their MLP and full classifier files (sha256 `3aded44c…`, `fae93567…`) are the same as in this run, so the Ours-vs-MLP comparison is like for like.
- **Run from a working tree with uncommitted changes** (`spec.json` environment.git).

### Next steps

- **Break the C2ST AUC down by branch.** Compute the AUC of the stored out-of-fold discriminator scores separately for non-mutual and mutual rows (the `C2ST.oof` the suite already computes, masked with `partner >= 0`). If the MLP's excess is concentrated on mutual rows, the missing pair coupling is the cause. If not, its marginal rates in some feature regions are.
- **Rerun without `nn_detected` as an ablation.** Drop it from `c2st_frame` and rerun all three models. If the MLP's AUC falls to about Ours' level, the gap is the pair coupling.
- **Average several observed draws.** Repeat the real-vs-simulated fit for, say, 10 draws per model and report their mean AUC. That would settle whether Ours' AUC is really above its null range, since its margin is currently about 1.6 null standard deviations.
- **Update the context.** Make `src/evaluation/contexts/detection/c2st.md` describe the AUC as the effect size and the table's actual columns, then mark it drafted again for sign-off.

### Review notes

_Reviewer notes go here._
