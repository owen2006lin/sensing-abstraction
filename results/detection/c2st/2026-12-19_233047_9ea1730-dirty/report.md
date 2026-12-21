# detection / c2st : 2026-12-19_233047_9ea1730-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-19T23:24:08 | 2026-12-19T23:24:35 |
| Data and split | written | claude-opus-5-5 | 2026-12-19T23:32:56 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-19T23:33:01 | 2026-12-19T23:34:48 |

| key | value |
|---|---|
| created | 2026-12-19T23:30:47 |
| previous run | 2026-12-19_222815_9ea1730-dirty |
| exact rerun of | – |

**Computed notes**

- C2ST p value at its floor 1/(50 + 1) = 0.0196 for: constant, mlp, full classifier.
- constant: detected rank 5 of 23, nn_detected rank 6 of 23 by gain; null AUC range [0.4948, 0.5063].
- mlp: detected rank 11 of 23, nn_detected rank 12 of 23 by gain; null AUC range [0.4950, 0.5065].
- full classifier: detected rank 14 of 23, nn_detected rank 16 of 23 by gain; null AUC range [0.4930, 0.5053].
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
   - `load_class(path = DETECTION_CACHE_PATH)` reads `data/feature_cache_extreme/full_class_features.csv`, with one row per target. This is the cache with the agreed encoding of isolated targets (no neighbour in the drop): their `nn_norm_range_sep` and `nn_norm_ang_sep` are 1000.0, "infinitely far", with no nulls and no missing-value flag (see `detection/combined_extreme`).
   - `group_split(..., test_size = 0.2, random_state = 42)` is a `GroupShuffleSplit` grouped by a polars hash of (`scenario_id`, `drop_id`).
   - Every model was trained on the 80% side. The C2ST uses only the 20% side (`inf_df`, `y_val`): 9,914 targets, which `spec.json` must confirm, along with 4,146 non-mutual targets and 2,884 mutual pairs.
2. **Models** (`cached_models`), each as `(indep_preds, pair_preds)`:
   - **constant:** `BranchRateClassifier` from `src/evaluation/baselines/models/extreme/branch_rate.joblib`. It predicts the training detection rate of non-mutual targets for every non-mutual target, and the training frequencies of the 4 pair outcomes for every mutual pair. Both were fit on the inner group split of the training side: the same 32,198 rows B4 was fit on. This is the paper's Table I "Constant". It ignores every feature, but its pair joint keeps the training correlation between the two targets.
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

### Expectation

**Effect size is the out-of-fold AUC itself, read against the null's range.** The null mean and 95th percentile stay in the table only to describe the null. Detection rates are around 0.9, so even a clearly wrong model changes only a small fraction of labels. Real-vs-simulated AUCs will therefore sit close to 0.5. An AUC a few hundredths above the null's range is a large effect here, and one in the third decimal place is small. The null histogram shows how much of it finite-sample noise could explain.

**A good model** has an AUC inside the null's range, a p-value well above the floor, and no feature where gain stands out. **A bad model** has an AUC above every null draw. Its importance plot says where the difference is:
- high gain on `detected` with a geometry or channel feature: the detection rate is wrong in some feature region
- high gain on `nn_detected`: the coupling between the two targets of a pair is wrong

**Constant.** Its simulated detections ignore every feature, while real detections depend strongly on range, SNR and geometry. Expect it to be the most clearly separated model, with an AUC well above both learned models and p at the floor. If it is not, the discriminator is too weak to judge the other two.

**Ours vs MLP.** The two differ in two ways that the discriminator can see:
- B4 gives each target its own probability and treats pairs as independent. Ours models each pair's joint, and `nn_detected` lets the discriminator see that joint.
- `detection/combined_extreme` (2026-12-19), on this cache with these models, found Ours ahead of B4 on Brier, AUROC and C2ST on every branch, B4 better calibrated by ECE on non-mutual and mutual, and Ours overconfident on mutual pairs. This run should reproduce its C2ST numbers, since the files, data and seeds are the same.

If the C2ST ranks Ours better than B4 (lower AUC), the importance plots say where B4's simulated detections differ, for example `nn_detected` for the missing pair coupling. If it ranks Ours worse, Ours' samples are further from the real ones despite its Brier. Similar AUCs with overlapping null ranges mean the test cannot tell the two apart.

**Significance.** The discriminator is trained on 19,828 rows (9,914 real and 9,914 simulated), so the null AUCs are tightly clustered, and a small but real difference will put p at its floor of 0.0196. With only 50 null replications, p can't go lower than that, and the null's 95th percentile is a rough estimate. A p at the floor means "outside all 50 draws", not "very large effect". The AUC decides how large.

### Caveats

- **p floor and resolution.** With 50 null replications the floor is 1/51 ≈ 0.0196, and p moves in steps of about 0.02. Two models both at the floor can't be ranked by p. Compare their AUCs instead.
- **The discriminator limits what can be detected.** It sees 21 per-target features, `detected` and `nn_detected`, through a fixed LightGBM with 200 rounds. Errors that depend on the partner's own features, or on the pair-only feature columns, are visible only indirectly. An AUC near the null means this discriminator found no difference, not that none exists.
- **One real-vs-simulated draw.** The observed AUC comes from a single simulated draw per model, so it carries draw-to-draw noise of about the null's spread. The null captures this, but the observed AUC is not a mean.
- **No scene-to-scene variation.** Out-of-fold AUC pools all 5 folds. There is no bootstrap over scenes and no CI, and the test side spans only 5 scenarios.
- **Fold balance.** `GroupKFold` without shuffling assigns scenes to folds by size, so the assignment is deterministic but not random. The null uses the same groups, so its p-value is still valid.
- **Determinism.** LightGBM uses `seed = 42` and 6 threads without `deterministic = True`. Reruns on the same machine and thread count should match. Elsewhere small differences are possible.
- **Same seed for each model.** Each model's simulated draws start from `default_rng(42)`, so the null draws are not independent across models. The models' probabilities differ, so their draws differ too. This matters only for comparing p-values across models, not for each model's own test.
- **Detection only.** Measurement errors (range, angle) are not part of this test.
- **Split reproducibility.** The held-out set is rebuilt from a polars hash of (`scenario_id`, `drop_id`). A different polars version or feature cache from training time could change the split and leak training scenes into the test side. `models/extreme/train_manifest.json` records both. `data.md` should confirm the run matches.
- **Model provenance.**
  - `src/evaluation/baselines/models/extreme/MLP.joblib` was fit on 2026-12-19 by `fit_detection_baselines` in `detection_tests.py` on the extreme-fill cache: `baseline_labels`, then the inner group split of the training side (32,198 of 40,085 rows), with sklearn's ungrouped 10% early stopping. The cache has no nulls, so its imputer adds no flags and it has 21 inputs.
  - `src/evaluation/baselines/models/extreme/branch_rate.joblib` was fit on 2026-12-19 on the same 32,198 rows and reproduces the paper's Constant column. It is byte-identical to the earlier `branch_rate.joblib`, since it uses only labels.
  - `models/extreme/full_classifier.joblib` was trained on 2026-12-19 by `scripts/train.py --only detection --cache-dir data/feature_cache_extreme/ --out models/extreme`: CPU, deterministic, early stopping on a group split inside the training side (`models/extreme/train_manifest.json`).
  - Check the sha256 of all three in `spec.json`.
- **B4 is not the paper's MLP.** The paper's Table I MLP column came from B5, a split MLP with a separate 4-class pair network. The record compares against B4.
- **Nearest-neighbour encoding (for the run details and appendix only, not the current write-up).** The idea originally settled on fills a missing nearest neighbour with extreme values, so isolated targets are treated as the most separated. The original tests of 2026-12-19 used a cache where these values were null, and the MLP filled them with the mean plus a flag, which was incorrect. The MLP performed better that way, but that is not the agreed design and isn't physically consistent. This test uses the agreed encoding, which settles the question. Exploring the other direction is future work, not now.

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
| uncommitted changes | yes, 9 files, sha256 82f02e7c1fad |
| untracked files | 7 |
| python | 3.12.3 |
| packages | numpy 2.5.2, polars 1.44.1, scikit-learn 1.9.0, lightgbm 4.7.0.99, plotly 7.0.0, kaleido 1.5.2, scipy 1.18.1, shap 0.52.0 |
| platform | Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| timestamp | 2026-12-19T23:30:47 |

### Data and split (agent)

#### Dataset

The loader is `load_class(path = DETECTION_CACHE_PATH)` in `src/data/load.py`, which now resolves to `data/feature_cache_extreme/`. It reads `data/feature_cache_extreme/full_class_features.csv`, sha256 `311fca8c…1fbbe` (`spec.json` extra.feature_file). This is the same file hash `models/extreme/train_manifest.json` records for training this run's full classifier, and the same file `detection/combined_extreme` 2026-12-19_230828, `detection/brier` 2026-12-19_232658 and `detection/ece_mc_null` 2026-12-19_232758 used.

**The cache.** It is the agreed encoding of the nearest-neighbour features. Isolated targets (no neighbour in the drop) get `nn_norm_range_sep` = `nn_norm_ang_sep` = 1000.0, i.e. "infinitely far", with no nulls and no missing-value flag. The previous C2ST run (2026-12-19_222815) read `data/feature_cache/full_class_features.csv`, where these cells were null. The cache comparison (same rows, same order, exactly 20,000 cells null → 1000.0) is recorded in `detection/combined_extreme`, not in this run.

One row is one target in one drop. The keys are `scenario_id`, `drop_id`, `target_id`, and the label is `detected` (0/1). A target is **mutual** if its group over (`scenario_id`, `drop_id`, `nn_norm_range_sep`) has exactly 2 rows; otherwise it is **non-mutual**. An isolated target is alone in its drop, so it stays non-mutual with the fill. Mutual targets are simulated as pairs.

**C2ST rows.** Each test target gives one real and one simulated row with 23 inputs (`spec.json` settings.features): the 21 `IndepFeature` columns (with the fill), `detected`, and `nn_detected` (the partner's outcome, null for non-mutual targets). That makes 19,828 rows per discriminator fit. Each target appears once: pairs are not duplicated.

#### Split

`group_split(tags, labels, features, return_tags = True)` is a single `GroupShuffleSplit` with `test_size = 0.2`, `random_state = 42` (`spec.json` extra.split). The keys and row order are the same as in the old cache, so this is the same split as every earlier detection run.

- **Train side (40,085 rows).** Used only to fit the models, before this run.
  - The full classifier was trained by `scripts/train.py --only detection --cache-dir data/feature_cache_extreme/ --out models/extreme` on a second group split of this side: 32,198 fit rows and 7,887 early-stopping rows (`models/extreme/train_manifest.json`).
  - The MLP and the constant were fit by `fit_detection_baselines` on the 32,198-row part of the inner group split.
- **Test side (9,914 rows).** Every simulated draw and discriminator row comes from these rows only.

**Inside the test side:** `GroupKFold(n_splits = 5)` by (`scenario_id`, `drop_id`) for every discriminator, with a target's real and simulated rows always in the same fold. 50 null fits per model. There is no bootstrap.

#### Groups and seeds

- **Split groups:** a polars hash of the struct (`scenario_id`, `drop_id`). This run used polars 1.44.1, the same version as `models/extreme/train_manifest.json`.
- **Split seed:** `random_state = 42`, for both the test split and the inner split.
- **Model training seeds:** LightGBM `seed = 42` for both full-classifier parts, `deterministic = true`, CPU. MLP `random_state = 42`. The constant has no randomness.
- **C2ST:** `default_rng(42)` restarts for each model. LightGBM `seed = 42`, 200 rounds, 6 threads, CPU, without `deterministic = true`. `GroupKFold` has no seed. One-sided p over 50 null fits, floor 1/51.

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

All three were fit on 2026-12-19 from the extreme-fill cache, with the test side held out.

- **constant:** `BranchRateClassifier` from `src/evaluation/baselines/models/extreme/branch_rate.joblib`, sha256 `d3edfe10…2f3f`, modified 2026-12-19T23:00:20. The paper's Constant: it predicts the non-mutual training rate 0.9245 for every non-mutual target and the pair-outcome frequencies [0.0070, 0.1097, 0.1097, 0.7737] for every mutual pair (marginal 0.8833). The previous C2ST run used `src/evaluation/baselines/models/branch_rate.joblib`, which has the same sha256.
- **mlp (B4):** `MLP` from `src/evaluation/baselines/models/extreme/MLP.joblib`, sha256 `b52018fe…5d5799`, modified 2026-12-19T23:00:20. sklearn `MLPClassifier` (64, 64), tanh, adam, behind a mean imputer and a standard scaler. The cache has no nulls, so the imputer adds no flags: `n_features_in_` 21 at every step. sklearn's early stopping uses a random, ungrouped 10% of the fit rows. Pairs are simulated from the product of the two marginals.
- **full classifier (ours):** `FullClassifier` from `models/extreme/full_classifier.joblib`, sha256 `42dae818…78abba`, modified 2026-12-19T23:00:00. Independent LightGBM part: best_iteration 99. 4-class pair part: best_iteration 174, 696 trees.

#### Notes

- **This run reproduces `detection/combined_extreme` 2026-12-19_230828.** Its five tables (`c2st.csv`, `c2st_null_aucs.csv` and the three importance tables) are byte-identical to that run's, even though the discriminator runs without `deterministic = true`. I compared the files after the run; the comparison is not part of this record.
- **The spec matches `detection/brier` 2026-12-19_232658 and `detection/ece_mc_null` 2026-12-19_232758:** the same feature-file sha256, the same three model files and hashes, and the same split counts.
- **The MLP's inner split size and epoch count aren't recorded here.** The baseline fit printed 32,198 fit rows and 42 epochs (console output when the models were fit, not this run's files).
- **The run came from a working tree with uncommitted changes.** `spec.json` environment.git lists the changed files, including `src/feature_building/nn.py`, `scripts/build_dataset.py`, `scripts/train.py` and `detection_tests.py`; the extreme cache and model folders are untracked.

#### Review notes

_Reviewer notes go here._

## 3. Results

### Headline numbers

| model | c2st_auc | c2st_acc | c2st_null_95 | c2st_p_value |
|---|---|---|---|---|
| constant | 0.6174 | 0.5771 | 0.5053 | 0.01961 |
| mlp | 0.5434 | 0.5233 | 0.5041 | 0.01961 |
| full classifier | 0.5079 | 0.5041 | 0.5033 | 0.01961 |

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

All three models can still be told apart from the real detections: each observed AUC is above all 50 of its null AUCs, so every p is at the floor 0.0196. On the agreed nearest-neighbour encoding, the full classifier is the hardest to tell apart, at AUC 0.5079, against 0.5434 for the MLP and 0.6174 for the constant. Ours is only 0.0026 above its largest null AUC; the MLP is 0.0369 above its own. This run reproduces `detection/combined_extreme` 2026-12-19_230828 exactly.

### Against expectation

**Effect size** is the AUC itself, read against the null's range (context). The null standard deviations over the 50 draws, computed from `tables/c2st_null_aucs.csv`, are 0.0029 (constant), 0.0027 (mlp) and 0.0024 (full classifier).

From `tables/c2st.csv` and the computed notes:

| model | AUC | accuracy | null range (50 draws) | null 95th pct | p |
|---|---|---|---|---|---|
| constant | 0.6174 | 0.5771 | [0.4948, 0.5063] | 0.5053 | 0.0196 |
| mlp | 0.5434 | 0.5233 | [0.4950, 0.5065] | 0.5041 | 0.0196 |
| full classifier | 0.5079 | 0.5041 | [0.4930, 0.5053] | 0.5033 | 0.0196 |

**A good model vs a bad model.** No model is inside its null range, so none meets the context's "good model" description. Ours comes closest: 0.0026 above its largest null draw, about one null sd. By the context's scale, that is a difference in the third decimal place, i.e. small. The MLP is 0.0369 above its largest draw, a few hundredths, which the context calls large.

**Constant.** As expected it is the most separated, at 0.6174, well above both learned models, which confirms the discriminator is strong enough to judge them. Its top features by gain are `rss_max` (4,883), `nn_norm_range_sep` (2,811), `nn_norm_ang_sep` (2,236) and `rss_total_db` (1,937), then `detected` (rank 5 of 23) and `nn_detected` (rank 6). That is the pattern expected from a model whose detections ignore signal strength and neighbour geometry.

**Ours vs MLP.** The context set out what each outcome would mean. The C2ST ranks Ours better: its AUC is 0.0355 lower than the MLP's, about 13–15 null sds. This agrees with `detection/brier` 2026-12-19_232658, where Ours has the lower Brier and higher AUROC on every branch and the joint. It does not follow the ECE ranking in `detection/ece_mc_null` 2026-12-19_232758, where the MLP is better calibrated on non-mutual and mutual.

**Where the MLP's simulated detections differ.**
- **Neighbour geometry.** The MLP discriminator's top two features are `nn_norm_ang_sep` (1,324) and `nn_norm_range_sep` (1,117), well ahead of the next (`abs_bistatic_doppler_hz`, 848). In a C2ST, real and simulated rows share identical features, so gain on a feature comes only from splits that combine it with `detected` or `nn_detected`. The MLP's errors therefore sit in particular neighbour geometries.
- **`nn_detected`,** the context's marker for a coupling error, ranks 12 of 23 for the MLP and 16 for Ours; `detected` ranks 11 and 14. Both rank higher for the MLP, but neither stands out.
- **Ours** has no feature where gain stands out: its top eight range from 896 (`abs_frac_v`) to 725 (`rss_max`), with `nn_norm_range_sep` 7th (735).
- Gain alone can't say whether the MLP's geometry-dependent error comes from its independent pairs or from its marginal rates in those regions. The Brier null in `detection/brier` rejects the MLP on mutual and the joint (overconfident, z 4.05 and 5.02), which fits both.

**Significance.** As the context predicted, all three p-values are at the floor 1/51 ≈ 0.0196, so p cannot rank the models. The AUC does.

### Effect size vs significance

- **Ours.** AUC 0.5079 against a null mean of 0.5002: a discriminator can tell its samples from real ones only marginally better than chance. That p is at the floor says the difference is real at 19,828 rows, not that it is large. With 50 draws, "above all 50" is the most the test can say.
- **MLP.** AUC 0.5434, about 0.04 above its null mean. The context's scale makes that a large effect, and it is far beyond one draw's noise.
- **Ours vs MLP.** A gap of 0.0355, with each model's own draw noise around 0.0025, is far beyond what a single real-vs-simulated draw could produce by chance.
- **Constant.** 0.1176 above its null mean, about 15 times Ours' 0.0077 over its null mean and 2.7 times the MLP's 0.0435.

### Change since last run

The previous C2ST run is `2026-12-19_222815_9ea1730-dirty`, on the null cache with the mean-imputed, flagged MLP and the previous full classifier. This is not an exact rerun.

| model | AUC previous | AUC now | change |
|---|---|---|---|
| constant | 0.6176 | 0.6174 | −0.0003 |
| mlp | 0.5320 | 0.5434 | +0.0114 |
| full classifier | 0.5096 | 0.5079 | −0.0017 |

- **Constant:** byte-identical model, so the −0.0003 is the effect of the discriminator seeing 1000.0 instead of null in the two neighbour features. It gives a scale for how much the C2ST moves when only the input encoding changes, far below the other changes.
- **Full classifier:** −0.0017, from the retrained independent model on the new cache. Its discriminator no longer leads with the neighbour features: before, `nn_norm_ang_sep` (919) and `nn_norm_range_sep` (916) were its top two; now `nn_norm_range_sep` is 7th (735).
- **MLP:** +0.0114, from the retrained model without flags. The neighbour features still lead its discriminator (previously 1,270 and 1,190, now 1,324 and 1,117).
- **Reproduction:** all five tables are byte-identical to `detection/combined_extreme` 2026-12-19_230828. So on this machine and thread count the discriminator was reproducible without `deterministic = true`, as the context expected.
- **Documentation:** the previous run's context named `auc_excess` as the effect size, while its analysis read the raw AUC on your instruction. This run's context and table match: raw AUC, no excess columns.

### Concerns and anomalies

- **Nearest-neighbour encoding (for the run details and appendix only, not the current write-up).**
  - **The agreed design** fills a missing nearest neighbour with extreme values, so isolated targets (single-target drops) are treated as the most separated.
  - **The original tests used mean values, which was incorrect.** `load_raw()` turned NaN into null before that fill ran, so the old cache stored nulls. The MLP filled them with the training mean plus a missing-value flag; the full classifier learned its own handling of missing values.
  - **The MLP performed better with the mean and flags** (previous run: C2ST AUC 0.5320, against 0.5434 here). But mean imputation with a flag is not the agreed design and isn't physically consistent: it places an isolated target at an average neighbour separation and makes isolation a separate category instead of the limit of large separation.
  - **The agreed encoding settles it.** These are the numbers to report. Exploring the other direction is future work, not now.
- **B4 is not the paper's MLP.** The paper's Table I MLP column came from B5, a split MLP with a separate 4-class pair network; this record compares against B4.
- **One simulated draw per model.** The observed AUCs carry draw noise of about one null sd (0.0024–0.0029). That matters for Ours, whose margin over its largest null draw (0.0026) is the same size, but not for the ranking.
- **Run from a working tree with uncommitted changes** (`spec.json` environment.git).

### Next steps

1. **Repeat the observed draw a few times for Ours** (e.g. 10 seeds), to see whether its AUC stays above the null range or sometimes falls inside it. Its margin over the largest null draw is one null sd.
2. **Check the MLP's geometry-dependent error.** Bin its real vs simulated detection rate by `nn_norm_ang_sep` and `nn_norm_range_sep` on mutual targets, separately for marginal and pair outcomes, to see whether the error is its rates or its missing coupling.
3. **After calibrating the pair model** (next step in `detection/brier` and `detection/ece_mc_null`), rerun this test to check that the C2ST does not get worse.

### Review notes

_Reviewer notes go here._
