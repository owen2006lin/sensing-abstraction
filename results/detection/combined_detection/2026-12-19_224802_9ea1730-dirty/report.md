# detection / combined_detection : 2026-12-19_224802_9ea1730-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-19T22:40:41 | 2026-12-19T22:41:15 |
| Data and split | written | claude-opus-5-5 | 2026-12-19T22:49:30 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-19T23:18:44 | 2026-12-19T23:19:22 |

| key | value |
|---|---|
| created | 2026-12-19T22:48:02 |
| previous run | – |
| exact rerun of | – |

**Computed notes**

- MC null Brier p value at its floor 2/(1000 + 1) = 0.0020 for: full classifier non_mutual brier, full classifier mutual brier, full classifier mutual brier_joint.
- 'constant' is the BSS reference, so its bss is 0 with CI [0, 0] by construction.
- constant predicts 0.9245 for every non mutual target and the pair outcome frequencies [0.0070, 0.1097, 0.1097, 0.7737] for every mutual pair (marginal 0.8833), so its AUROC is 0.5 within each branch; pooled it separates the two branches only. Test detection rate: non_mutual 0.9313, mutual 0.8776, pooled 0.9000.
- Murphy rel - res + unc differs from the Brier score by at most 4.04e-03 (within bin variance dropped, 15 equal mass bins).
- MC null ECE p value at its floor 1/(1000 + 1) = 0.0010 for: constant non_mutual, constant mutual, constant pooled, full classifier non_mutual, full classifier mutual.
- constant predicts 0.9245 for every non mutual target and the pair outcome frequencies [0.0070, 0.1097, 0.1097, 0.7737] for every mutual pair (marginal 0.8833). ece() does not merge tied predictions, so within a branch its 15 bins are arbitrary but fixed chunks of one value (argsort order of ties, the same in every null draw).
- C2ST p value at its floor 1/(50 + 1) = 0.0196 for: constant, mlp, full classifier.
- constant: detected rank 5 of 23, nn_detected rank 6 of 23 by gain; null AUC range [0.4949, 0.5075].
- mlp: detected rank 12 of 23, nn_detected rank 10 of 23 by gain; null AUC range [0.4946, 0.5054].
- full classifier: detected rank 14 of 23, nn_detected rank 16 of 23 by gain; null AUC range [0.4936, 0.5059].
- constant predicts 0.9245 for every non mutual target and the pair outcome frequencies [0.0070, 0.1097, 0.1097, 0.7737] for every mutual pair (marginal 0.8833), so its simulated detections ignore every feature.
- Run from a working tree with uncommitted changes (spec.json environment.git lists the changed files).

## 1. Context

### What

This test runs the three detection tests in one record: `brier`, `ece_mc_null` and `c2st`. All three use the same models and the same settings as the separate tests, with one change. The MLP baseline's neighbour-separation features are **max filled** instead of mean imputed.

`nn_norm_range_sep` and `nn_norm_ang_sep` are null when a target has no neighbour. That happens only for targets in single-target drops: 7,965 training rows and 2,035 test rows. The separate tests' MLP (`MLP.joblib`) fills these nulls with the column mean and adds a missing-value flag for each. The MLP here (`MLP_maxfill.joblib`) fills them with each column's maximum over its fit rows, so an isolated target looks like one whose neighbour is as far away as any in training. That is how the network sees an isolated target. No flags are added, so it has 21 inputs instead of 23.

The question is whether this change alters the MLP's standing against the full classifier ("Ours") on:
- the proper scoring rules (Brier, BSS, AUROC, with an MC null on the Brier)
- calibration (ECE with an MC null)
- how distinguishable its simulated detections are from the real ones (C2ST)

The constant baseline and the full classifier are the same files as before.

### How

`uv run python -m scripts.detection_testing --tests combined` calls `run_combined` in `scripts/detection_testing.py`. It loads the models with `cached_models(full_classifier, inf_df, mlp_path = MLP_MAXFILL_PATH)` and records the data and model facts (`record_spec`). Then it runs `add_brier`, `add_ece` and `add_c2st` into one `TestRecord("detection", "combined_detection")`. These are the same functions the separate records use, with the same settings (`BRIER_SETTINGS`, `ECE_SETTINGS`, `C2ST_SETTINGS`, stored under `settings.brier`, `settings.ece` and `settings.c2st`). It writes no loose CSVs, so the separate tests' CSVs in `results/detection/` are not overwritten.

#### Shared setup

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

#### Part A: Brier (as in `detection/brier`)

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

#### Part B: ECE MC null (as in `detection/ece_mc_null`)

`add_ece` → `ece_models(..., n_bins = 15, n_sims = 1000, seed = 42)` → `mc_null_ece_branches`.
- ECE per branch: 15 equal-mass bins by position on sorted p, ties not merged.
- One-sided p = (1 + #{null ECE ≥ observed}) / 1001, floor 1/1001 ≈ 0.0010.
- The Brier null uses the same seed and sampler calls, so both nulls are scored on the same simulated label sets.
- **Stored:** the table `ece_null` (ECE, null mean, null 95th percentile, p), headline numbers `ece`, `ece_null_95` and `ece_p_value`, and one histogram figure per model and branch.

#### Part C: C2ST (as in `detection/c2st`)

`add_c2st` → `c2st_models(..., n_null = 50, n_folds = 5, seed = 42)` → `run_c2st`.
- **Rows:** each test target gives one real row and one simulated row. Each row has the 21 `IndepFeature` columns, `detected` (ISAC or simulated), and `nn_detected`, the partner's outcome from the same frame (null for non-mutual targets). The discriminator sees the raw separations with their nulls, not the MLP's filled values.
- **Discriminator:** LightGBM (`C2ST_PARAMS`, 200 rounds, `seed = 42`, 6 threads) with `GroupKFold(5)` by scene. Its out-of-fold AUC is the statistic.
- **Null:** 50 fits of the same discriminator on two independent simulated draws. One-sided p = (1 + #{null AUC ≥ observed}) / 51, floor ≈ 0.0196. `default_rng(42)` restarts for each model.
- **Stored:** the table `c2st` (auc, acc, null_mean, null_95, p_value), all null AUCs (`c2st_null_aucs`), the gain of every input per model (`c2st_importance_<model>`), and a null histogram and importance plot per model.

### Expectation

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

### Caveats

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

### Review notes

_Reviewer notes go here._

## 2. Spec

### Settings

| setting | value |
|---|---|
| brier | n_bins: 15, n_boot: 1000, bootstrap_seed: 42, alpha: 0.05, reference: constant, branches: non_mutual, mutual, pooled, bootstrap_groups: (scenario_id, drop_id), n_null_sims: 1000, null_seed: 42, null_p: two sided |
| ece | n_bins: 15, binning: equal mass on sorted p, branches: non_mutual, mutual, pooled, n_null_sims: 1000, null_seed: 42, null_p: one sided (null >= observed) |
| c2st | n_null: 50, n_folds: 5, fold_groups: (scenario_id, drop_id), seed: 42, num_boost_round: 200, discriminator_params: objective: binary, metric: auc, learning_rate: 0.05, num_leaves: 31, min_data_in_leaf: 50, feature_fraction: 0.8, bagging_fraction: 0.8, bagging_freq: 1, lambda_l2: 1, verbosity: -1, seed: 42, device: cpu, num_threads: 6, features: bistatic_range_m, log_R, az_off_boresight, rx_elevation_deg, radial_velocity, abs_bistatic_doppler_hz, speed, abs_frac_u, abs_frac_v, n_mpc, rss_max, rss_total_db, k_factor_db, dom_excess_delay, rms_delay_spread, aoa_spread_w, zoa_spread_w, first_rss_minus_dom, n_targets, nn_norm_range_sep, nn_norm_ang_sep, detected, nn_detected, null_p: one sided (null >= observed) |
| mlp_imputation | nn_norm_range_sep / nn_norm_ang_sep nulls filled with their max over the MLP's fit rows |

### Data facts

| split | rows | n_scenarios | n_drops | targets_per_drop | n_non_mutual_targets | n_mutual_targets | n_mutual_pairs | detection_rate |
|---|---|---|---|---|---|---|---|---|
| train | 40085 | 5 | 18266 | 1: 7965, 2: 3984, 3: 2705, 4: 2023, 5: 1589 | – | – | – | – |
| test | 9914 | 5 | 4567 | 1: 2035, 2: 1016, 3: 628, 4: 477, 5: 411 | 4146 | 5768 | 2884 | non_mutual: 0.9313, mutual: 0.8776, pooled: 0.9 |

### Models

| model | class | file | sha256 | modified |
|---|---|---|---|---|
| constant | BranchRateClassifier | src/evaluation/baselines/models/branch_rate.joblib | d3edfe1048c1 | 2026-12-19T22:18:19 |
| mlp | MLP | src/evaluation/baselines/models/MLP_maxfill.joblib | 151211fbb1d1 | 2026-12-19T22:38:34 |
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
      ],
      "max_fill_cols": [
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
      },
      "fill_values": {
        "nn_norm_range_sep": 534.779567733385,
        "nn_norm_ang_sep": 10.2096658555279
      }
    },
    "role": "B4 with nn_norm_range_sep / nn_norm_ang_sep nulls filled with their training max, pairs as product of marginals"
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
| uncommitted changes | yes, 6 files, sha256 7912c0cd5a51 |
| untracked files | 5 |
| python | 3.12.3 |
| packages | numpy 2.5.2, polars 1.44.1, scikit-learn 1.9.0, lightgbm 4.7.0.99, plotly 7.0.0, kaleido 1.5.2, scipy 1.18.1, shap 0.52.0 |
| platform | Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| timestamp | 2026-12-19T22:48:02 |

### Data and split (agent)

#### Dataset

The loader is `load_class()` in `src/data/load.py`. It reads `data/feature_cache/full_class_features.csv`, sha256 `89d2f253…8fd5` (`spec.json` extra.feature_file). This is the same file hash `models/train_manifest.json` records for training the full classifier.

One row is one target in one drop. The keys are `scenario_id`, `drop_id`, `target_id`. The label is `detected` (0/1), which comes from whether the ISAC error row has a position error.

Each target is assigned to a branch at evaluation time. It is **mutual** if its group over (`scenario_id`, `drop_id`, `nn_norm_range_sep`) has exactly 2 rows. Otherwise it is **non-mutual**. Mutual targets are also scored and simulated as pairs, one 4-class outcome per pair.

**The rows this run changes.** `nn_norm_range_sep` and `nn_norm_ang_sep` are null for targets with no neighbour, which are the single-target drops. Each part reads them as follows:
- **The MLP** fills these nulls with its stored `fill_values` (below) before scaling.
- **The full classifier and the C2ST discriminator** (both LightGBM) read the nulls as they are.
- **The constant** reads no features.

Every test target with a null separation is alone in its drop, so all of them are on the non-mutual branch.

**C2ST rows.** Each test target gives one real and one simulated row, with 23 inputs (`settings.c2st.features`): the 21 `IndepFeature` columns, `detected`, and `nn_detected` (the partner's outcome, null for non-mutual). That makes 19,828 rows per discriminator fit.

#### Split

`group_split(tags, labels, features, return_tags = True)` is a single `GroupShuffleSplit` with `test_size = 0.2`, `random_state = 42` (`spec.json` extra.split). These are the defaults `TEST_SIZE` / `SPLIT_SEED` that the saved models were trained with.

- **Train side (40,085 rows).** Used only to train the models, before this run.
  - The full classifier was trained on a second group split of this side: fit part plus early-stopping part (`scripts/train.py`).
  - The MLP and the constant were fit on the first part of the same inner group split. The MLP's fill values are maxima over those rows.
- **Test side (9,914 rows).** Every metric, bootstrap resample, simulated label set and C2ST row in this run comes from these rows only.

**Resampling and folds inside the test:**
- **Brier:** 1000 scene-bootstrap resamples (`settings.brier.n_boot`), whole scenes with replacement.
- **Brier and ECE nulls:** 1000 simulated label sets each (`settings.brier.n_null_sims`, `settings.ece.n_null_sims`).
- **C2ST:** every discriminator uses `GroupKFold(n_splits = 5)` over the test rows, grouped by scene (`settings.c2st.n_folds`, `settings.c2st.fold_groups`). A target's real and simulated rows always share a fold. 50 null fits per model (`settings.c2st.n_null`).

#### Groups and seeds

- **Split groups:** a polars hash of the struct (`scenario_id`, `drop_id`), so whole drops go to one side. This run used polars 1.44.1, the same version recorded in `models/train_manifest.json` for training.
- **Split seed:** `random_state = 42`.
- **Model training seeds:**
  - LightGBM `seed = 42` for both full-classifier parts, `deterministic = true`, CPU.
  - MLP `random_state = 42`.
  - The constant has no randomness.
- **Scene bootstrap:** `default_rng(42)` (`settings.brier.bootstrap_seed`), with the same resamples for every model. Groups are (`scenario_id`, `drop_id`).
- **MC nulls:** `default_rng(42)` (`settings.brier.null_seed`, `settings.ece.null_seed`), with the same sampler calls for both, so the Brier and ECE nulls use identical simulated label sets.
- **C2ST:**
  - `default_rng(42)` restarts for each model (`settings.c2st.seed`). The first draw goes to the real-vs-simulated fit, then two draws to each null fit.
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

The test side holds 4,567 of 22,833 drops, which is 20.0%. All 5 scenarios appear on both sides, so the split holds out drops, not scenarios. The 2,035 single-target test drops hold the 2,035 test targets with null separations: 49% of the 4,146 non-mutual targets and 21% of all 9,914.

Test branches (`spec.json` data.test):

| | targets | pairs | detection rate |
|---|---|---|---|
| non-mutual | 4,146 | – | 0.9313 |
| mutual | 5,768 | 2,884 | 0.8776 |
| pooled | 9,914 | – | 0.9000 |

These match the paper's stated 9,914 test targets, 4,146 non-mutual targets and 2,884 mutual pairs.

#### Models

- **constant:** `BranchRateClassifier` from `src/evaluation/baselines/models/branch_rate.joblib`, sha256 `d3edfe10…2f3f`, modified 2026-12-19T22:18:19.
  - It predicts the fitted non-mutual rate of 0.9245 for every non-mutual target.
  - Every mutual pair gets the pair-outcome frequencies [0.0070, 0.1097, 0.1097, 0.7737], so each target's marginal is 0.8833.
  - It was fit on the inner split of the train side. The test side is held out.
  - It is the same file as in `detection/c2st` run 2026-12-19_222815.
- **mlp:** `MLP` from `src/evaluation/baselines/models/MLP_maxfill.joblib`, sha256 `151211fb…7551671`, modified 2026-12-19T22:38:34.
  - `settings.max_fill_cols` = [`nn_norm_range_sep`, `nn_norm_ang_sep`], with `fitted.fill_values` 534.78 and 10.21, the maxima over its fit rows.
  - sklearn `MLPClassifier` (64, 64), tanh, adam, behind a mean imputer, which finds no nulls left and adds no flags, and a standard scaler. 21 inputs (`n_features_in_` 21).
  - Fit on 2026-12-19 on the inner split of the train side, with sklearn's early stopping on a random, ungrouped 10% of those rows.
  - Pairs are simulated from the product of the two marginals.
  - The test side is held out.
  - It replaces `MLP.joblib` (sha256 `3aded44c…ec31`, 23 inputs), which the separate tests used.
- **full classifier (ours):** `FullClassifier` from `models/full_classifier.joblib`, sha256 `fae93567…80e2`, modified 2026-12-19T20:34:14.
  - Independent LightGBM binary model for non-mutual targets (best_iteration 75).
  - LightGBM 4-class pair model for mutual pairs (best_iteration 174; 696 trees).
  - Trained by `scripts/train.py` on the fit part of the train side, with early stopping on the rest of the train side.
  - The test side is held out.
  - It is the same file as in all three separate tests' latest runs.

#### Notes

- **Inner split sizes aren't recorded.** `spec.json` doesn't record the inner-split sizes for the MLP and the constant. When they were fit, they printed 32,198 fit rows, but that comes from console output, not this run's files. The full classifier's split counts are in `models/train_manifest.json`.
- **The MLP's epoch count isn't recorded.** `spec.json` doesn't record the number of epochs or the early-stopping score for the MLP. The fit printed 33 epochs (console output, not this run's files).
- **No scene-level resampling outside the Brier bootstrap.** ECE and C2ST have no CI. The test side holds only 5 scenarios, all of which also appear on the train side.
- **The run came from a working tree with uncommitted changes.** These are this session's edits to `scripts/detection_testing.py`, `scripts/pd_vs_distance.py`, `detection_classes.py`, `detection_tests.py` and `registry.py`, plus the `MDN.joblib` → `MLP.joblib` replacement. `spec.json` lists them and records `changed_sha256`. `branch_rate.joblib`, `MLP.joblib` and `MLP_maxfill.joblib` are untracked files.

#### Review notes

_Reviewer notes go here._

## 3. Results

### Headline numbers

| model | branch | brier | brier_lo | brier_hi | reliability | reliability_lo | reliability_hi | resolution | resolution_lo | resolution_hi | uncertainty | uncertainty_lo | uncertainty_hi | auroc | auroc_lo | auroc_hi | noise_floor | noise_floor_lo | noise_floor_hi | brier_joint | brier_joint_lo | brier_joint_hi | noise_floor_joint | noise_floor_joint_lo | noise_floor_joint_hi | bss | bss_lo | bss_hi | bss_joint | bss_joint_lo | bss_joint_hi | brier_null_mean | brier_excess | brier_z | brier_p_value | brier_joint_null_mean | brier_joint_excess | brier_joint_z | brier_joint_p_value | ece | ece_null_95 | ece_p_value | c2st_auc | c2st_acc | c2st_null_95 | c2st_p_value |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| constant | non_mutual | 0.06406 | 0.05764 | 0.07052 | 4.568e-05 | 4.224e-07 | 0.000205 | 0 | 0 | 0 | 0.06402 | 0.05744 | 0.07052 | 0.5 | 0.5 | 0.5 | 0.0698 | 0.0698 | 0.0698 | – | – | – | – | – | – | 0 | 0 | 0 | – | – | – | 0.06983 | -0.005765 | -1.688 | 0.08392 | – | – | – | – | 0.0269 | 0.01721 | 0.000999 | – | – | – | – |
| constant | mutual | 0.1075 | 0.1012 | 0.1137 | 3.264e-05 | 1.148e-07 | 0.0001934 | 0 | 0 | 0 | 0.1074 | 0.1012 | 0.1135 | 0.5 | 0.5 | 0.5 | 0.1031 | 0.1031 | 0.1031 | 0.393 | 0.3725 | 0.4133 | 0.3774 | 0.3774 | 0.3774 | 0 | 0 | 0 | 0 | 0 | 0 | 0.1031 | 0.004393 | 1.47 | 0.1459 | 0.3773 | 0.0157 | 1.596 | 0.1139 | 0.05414 | 0.01682 | 0.000999 | – | – | – | – |
| constant | pooled | 0.08931 | 0.08466 | 0.09375 | 3.81e-05 | 4.264e-06 | 0.0001556 | 0.0007005 | 0.000431 | 0.001022 | 0.08997 | 0.08528 | 0.09435 | 0.5726 | 0.5575 | 0.5881 | 0.08916 | 0.08885 | 0.08943 | – | – | – | – | – | – | 0 | 0 | 0 | – | – | – | 0.08916 | 0.0001448 | 0.06465 | 0.983 | – | – | – | – | 0.03495 | 0.01197 | 0.000999 | – | – | – | – |
| mlp | non_mutual | 0.02236 | 0.01902 | 0.02547 | 9.857e-05 | 4.113e-05 | 0.0004379 | 0.03871 | 0.03128 | 0.04556 | 0.06402 | 0.05744 | 0.07052 | 0.9712 | 0.9607 | 0.9805 | 0.02458 | 0.02311 | 0.02621 | – | – | – | – | – | – | 0.6509 | 0.6055 | 0.6949 | – | – | – | 0.02457 | -0.002204 | -1.313 | 0.1998 | – | – | – | – | 0.006309 | 0.008203 | 0.2687 | – | – | – | – |
| mlp | mutual | 0.06759 | 0.06303 | 0.07248 | 0.0003706 | 0.0002259 | 0.001133 | 0.03717 | 0.03299 | 0.04226 | 0.1074 | 0.1012 | 0.1135 | 0.8981 | 0.8866 | 0.9092 | 0.06273 | 0.06052 | 0.06499 | 0.2468 | 0.2307 | 0.2643 | 0.225 | 0.2177 | 0.2324 | 0.371 | 0.3424 | 0.4005 | 0.3721 | 0.3434 | 0.4001 | 0.06258 | 0.005007 | 2.452 | 0.01199 | 0.2245 | 0.02232 | 3.19 | 0.003996 | 0.01218 | 0.01198 | 0.04595 | – | – | – | – |
| mlp | pooled | 0.04868 | 0.04558 | 0.05189 | 0.0002138 | 0.0001018 | 0.000565 | 0.03871 | 0.03533 | 0.0423 | 0.08997 | 0.08528 | 0.09435 | 0.9329 | 0.9249 | 0.9403 | 0.04678 | 0.04523 | 0.04834 | – | – | – | – | – | – | 0.4549 | 0.4288 | 0.4816 | – | – | – | 0.04668 | 0.001991 | 1.423 | 0.1499 | – | – | – | – | 0.008318 | 0.007758 | 0.02897 | – | – | – | – |
| full classifier | non_mutual | 0.02096 | 0.01774 | 0.02403 | 0.0004566 | 0.000243 | 0.001012 | 0.03947 | 0.03211 | 0.04777 | 0.06402 | 0.05744 | 0.07052 | 0.9838 | 0.9793 | 0.9882 | 0.03225 | 0.03087 | 0.03366 | – | – | – | – | – | – | 0.6728 | 0.6279 | 0.7166 | – | – | – | 0.03226 | -0.01129 | -5.218 | 0.001998 | – | – | – | – | 0.01585 | 0.01036 | 0.000999 | – | – | – | – |
| full classifier | mutual | 0.06294 | 0.05744 | 0.06826 | 0.0003598 | 0.0001861 | 0.0009949 | 0.0441 | 0.03918 | 0.04982 | 0.1074 | 0.1012 | 0.1135 | 0.9061 | 0.8921 | 0.9192 | 0.04976 | 0.04748 | 0.05217 | 0.2148 | 0.1969 | 0.2338 | 0.1652 | 0.1582 | 0.1725 | 0.4143 | 0.3708 | 0.4559 | 0.4535 | 0.4127 | 0.4939 | 0.04972 | 0.01322 | 7.009 | 0.001998 | 0.165 | 0.04975 | 7.861 | 0.001998 | 0.01558 | 0.009893 | 0.000999 | – | – | – | – |
| full classifier | pooled | 0.04538 | 0.04197 | 0.0489 | 8.136e-05 | 6.393e-05 | 0.0003289 | 0.04329 | 0.03935 | 0.04717 | 0.08997 | 0.08528 | 0.09435 | 0.9287 | 0.9174 | 0.9393 | 0.04244 | 0.04094 | 0.04396 | – | – | – | – | – | – | 0.4918 | 0.4592 | 0.5237 | – | – | – | 0.04241 | 0.002969 | 2.128 | 0.03996 | – | – | – | – | 0.007512 | 0.007193 | 0.03097 | – | – | – | – |
| constant | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | 0.6176 | 0.5771 | 0.5052 | 0.01961 |
| mlp | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | 0.542 | 0.5236 | 0.5042 | 0.01961 |
| full classifier | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | 0.5096 | 0.5051 | 0.5033 | 0.01961 |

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

Max filling the MLP's neighbour separations made it worse, not better. Its Brier rose on every branch: pooled 0.04868, against 0.04548 for the mean-imputed MLP. Its AUROC fell, it now fails the Brier MC null on mutual and on the pair joint, and its C2ST AUC rose from 0.5320 to 0.5420. With this MLP, Ours has the lower Brier, the higher BSS and the lower C2ST AUC on every comparison. The MLP is still better calibrated by ECE on the non-mutual and mutual branches. The constant and the full classifier reproduce their earlier runs exactly.

### Against expectation

**Effect sizes.** As the context sets out, this reads the Brier and BSS (with the Brier null's excess and z), the ECE, and the C2ST AUC.

**What the max fill was expected to change.** The context expected a small change, mostly on non-mutual and pooled, because only non-mutual targets have null separations. The result goes the other way: the largest change is on **mutual**, where no input changed. The MLP before and after (the earlier rows are from `detection/brier` 2026-12-19_212853, `detection/ece_mc_null` 2026-12-19_212953 and `detection/c2st` 2026-12-19_222815, which used the mean-imputed `MLP.joblib`):

| MLP | non-mutual | mutual | pooled | joint |
|---|---|---|---|---|
| Brier, mean imputed | 0.02186 | 0.06246 | 0.04548 | 0.2240 |
| Brier, max filled | 0.02236 [0.01902, 0.02547] | 0.06759 [0.06303, 0.07248] | 0.04868 [0.04558, 0.05189] | 0.2468 [0.2307, 0.2643] |
| AUROC, mean imputed | 0.9757 | 0.9162 | 0.9436 | – |
| AUROC, max filled | 0.9712 | 0.8981 | 0.9329 | – |
| Murphy resolution, mean imputed | 0.03902 | 0.04374 | 0.04258 | – |
| Murphy resolution, max filled | 0.03871 | 0.03717 | 0.03871 | – |
| ECE, mean imputed | 0.007823 | 0.01195 | 0.005471 | – |
| ECE, max filled | 0.006309 | 0.01218 | 0.008318 | – |

- **Mutual.** The mutual Brier rose by 0.0051. The max-filled mutual CI [0.06303, 0.07248] lies entirely above the mean-imputed point estimate 0.06246. Mutual resolution fell from 0.04374 to 0.03717, so the MLP lost discrimination on mutual targets, which matches its mutual AUROC falling from 0.9162 to 0.8981.
- **Non-mutual.** Calibration improved slightly: reliability fell from 0.000225 to 0.0000986, and ECE from 0.007823 to 0.006309. But resolution and AUROC dropped a little, so the Brier still rose, by 0.0005.

The context said a change larger than the MLP–Ours gap would mean the mean imputation had been hurting the old MLP. A change that large did happen, but in the opposite direction: the max fill hurts this MLP.

**A likely mechanism.** This is an interpretation, not something the record measured. The fill values (534.78 and 10.21, `spec.json` MLP `fitted.fill_values`) sit at the very top of each column, and about a fifth of the training rows get them (7,965 single-target train rows out of 40,085). The `StandardScaler` that follows divides by the column's standard deviation, which these rows inflate. So the real separations of targets that do have a neighbour, including every mutual target, get squeezed into a narrow band of the network's input. The flags in the mean-imputed version separated "no neighbour" without changing how real separations were scaled. That fits resolution dropping most on mutual, the branch whose predictions depend most on separation.

**Brier against the constant.** BSS against the paper's Constant:

| | non-mutual | mutual | pooled | joint |
|---|---|---|---|---|
| mlp | 0.6509 [0.6055, 0.6949] | 0.3710 [0.3424, 0.4005] | 0.4549 [0.4288, 0.4816] | 0.3721 [0.3434, 0.4001] |
| full classifier | 0.6728 [0.6279, 0.7166] | 0.4143 [0.3708, 0.4559] | 0.4918 [0.4592, 0.5237] | 0.4535 [0.4127, 0.4939] |

- Ours has the higher BSS on every branch, and its AUROC is higher on non-mutual (0.9838 vs 0.9712) and mutual (0.9061 vs 0.8981).
- On pooled, the AUROCs are close: Ours 0.9287 [0.9174, 0.9393], MLP 0.9329 [0.9249, 0.9403].
- The two models' CIs overlap on every branch except the joint. The record has no paired Ours-minus-MLP CI.

**Brier MC null:**
- **The max-filled MLP** is now overconfident on mutual and on the pair joint:
  - mutual: excess +0.005007, z 2.45, p 0.012
  - joint: excess +0.02232, z 3.19, p 0.0040
  - non-mutual (z −1.31, p 0.20) and pooled (z 1.42, p 0.15) are consistent with its null
  - The mean-imputed MLP passed on every cell, with p from 0.627 to 0.993.
- **Ours** is unchanged:
  - non-mutual: underconfident, excess −0.01129, z −5.22
  - mutual: overconfident, excess +0.01322, z 7.01
  - joint: excess +0.04975, z 7.86
  - all three at the floor 0.0020; pooled p 0.040
- **The constant** is consistent with its null on every cell, with p from 0.084 to 0.983. Its per-branch rates are close to the test branches' rates.

**ECE:**
- **Non-mutual:** the max-filled MLP is the best calibrated model, at 0.006309. That is inside its null range (p 0.27, null 95th percentile 0.008203).
- **Mutual:** 0.01218, borderline (p 0.046, null 95th percentile 0.01198).
- **Pooled:** 0.008318, now above its null's 95th percentile (p 0.029). The mean-imputed MLP had 0.005471 with p 0.357.
- **Ours** is unchanged: 0.01585 and 0.01558 on non-mutual and mutual, both at the floor 0.0010, and 0.007512 pooled (p 0.031). So the MLP is still better calibrated than Ours on both branches, while Ours is now slightly better pooled (0.007512 vs 0.008318).
- **The constant** has ECE 0.0269 / 0.05414 / 0.03495, all at the floor.

**C2ST:**
- **Constant** 0.6176, **max-filled MLP** 0.5420, **Ours** 0.5096. All three are above their full null ranges and at the floor 0.0196.
- The MLP's AUC rose from 0.5320 to 0.5420, which is 0.0366 above its null maximum of 0.5054. Ours is still 0.0037 above its own null maximum.
- The context expected that if isolated targets explained the old MLP's C2ST gap, the max fill would move the MLP toward Ours and lower the gain of `nn_norm_*` and `n_targets`. Neither happened. The top two features gained weight (`nn_norm_ang_sep` 1,446, `nn_norm_range_sep` 1,315, against 1,270 and 1,190 in the C2ST run). `n_targets` rose from 129 to 166 but stays rank 21 of 23. `nn_detected` ranks 10 and `detected` 12.
- The discriminator therefore separates the max-filled MLP mainly along neighbour separation, which fits the squeezed-scale mechanism above.

**Significance.** As expected, many p-values are at their floors (Ours on four cells, the constant's ECE, every C2ST). The effect sizes above carry the comparison.

### Effect size vs significance

- **Brier.**
  - The MLP's changes are 0.0005 on non-mutual, 0.0051 on mutual, 0.0032 pooled and 0.0228 on the joint.
  - For scale, Ours' lead over the max-filled MLP is 0.0014, 0.0047, 0.0033 and 0.0320.
  - So the fill moved the MLP by about as much as the whole Ours-vs-MLP gap. That decides which model ranks first, though both remain far better than the constant (BSS 0.37–0.67).
- **Brier null.** The max-filled MLP's new rejections, mutual p 0.012 and joint p 0.0040, are not at the floor. Their excesses (+0.0050 and +0.0223) are less than half of Ours' on the same cells (+0.0132 and +0.0498). So the max-filled MLP is overconfident on pairs too, but less so than Ours.
- **ECE.**
  - The differences are a few thousandths: the MLP's non-mutual ECE fell by 0.0015 and its pooled ECE rose by 0.0028.
  - The MLP's mutual p of 0.046 is right at the threshold. Across 9 ECE cells it would not survive a multiple-comparison correction.
  - Ours' ECE gap to the MLP is still about a percentage point on non-mutual (0.0159 vs 0.0063), which matters more than these shifts.
- **C2ST.** All three are at the floor, so p can't rank them. The AUCs can: 0.5420 for the MLP against 0.5096 for Ours is a gap of 0.0324, about 12 null standard deviations given null spreads of about 0.0025. This is not draw-to-draw noise.

### Change since last run

This is the first run of `combined_detection`. Against the separate tests' latest runs:
- **Full classifier:** identical on every number compared: Brier, BSS inputs, AUROC, Brier null, ECE and C2ST AUC 0.5096. The pipeline is deterministic for this model.
- **Constant:**
  - Its C2ST AUC 0.6176 is identical to `detection/c2st` 2026-12-19_222815, which used the same file.
  - Its Brier and ECE rows differ from the earlier brier and ECE runs only because those used the one-rate `ConstantClassifier`. This run's values (Brier 0.06406 / 0.1075 / 0.08931, pooled AUROC 0.5726, pooled ECE 0.03495) match the paper's Table I Constant column.
- **MLP:** every change is listed under Against expectation. Each is a real model change (a different file), not run-to-run noise. Part of it may be refit variation, not the fill itself (see Concerns).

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
  - **The agreed encoding settles it.** This run's MLP used the training max without flags, which is neither the agreed encoding nor the original mean imputation. `detection/combined_extreme` 2026-12-19_230828 uses the agreed encoding for every model and supersedes this run for reporting. Exploring the other direction (flags, mean imputation, or input transforms that help the MLP) is future work, not part of the current results.
- **One refit can't separate the fill from refit noise.** `MLP_maxfill.joblib` is a single new fit with 21 inputs instead of 23, so its optimisation path differs from the old MLP's. The 33 epochs it ran (console output) also differ from the old fit's. Some of the change could come from refitting rather than the fill. But the mutual Brier CI excludes the old value, and the drop is concentrated where the scaling mechanism predicts, which points to the fill.
- **The mechanism is inferred, not measured.** The record doesn't store the scaler's statistics, so the squeezed-scale explanation is an interpretation based on the fill values and the share of single-target rows.
- **The MLP now improves on non-mutual calibration but worsens pooled calibration.** Non-mutual ECE got better while pooled got worse, which means the two branches' errors now combine differently in the pooled bins. Pooled ECE alone shouldn't be read as the MLP's calibration.
- **Ours still fails its own nulls hardest.** Brier null z −5.22 / +7.01 / +7.86, and ECE at the floor on both branches. Its lead on Brier and C2ST over this MLP doesn't change that its probabilities are miscalibrated in opposite directions on the two branches.
- **Run from a working tree with uncommitted changes** (`spec.json` environment.git).

### Next steps

- **Future work, not now: test the scaling explanation directly.** Fit a third MLP variant that fills with the max and keeps the missing-value flags, or that fills with the max of the *standardized* column (i.e. after scaling). Compare its mutual Brier and resolution with both runs here. If the mutual loss disappears, the squeezed scale was the cause.
- **Future work, not now: separate the fill from refit noise.** Fit each MLP variant with 5 seeds (`random_state` 0–4) and compare the spread of mutual Brier within each variant to the gap between them.
- **Superseded: use the MLP trained on the extreme-fill cache as B4.** `MLP.joblib` (mean imputed, flagged) is the stronger baseline on every Brier and AUROC cell here, but it does not use the agreed encoding (see Concerns). `detection/combined_extreme` 2026-12-19_230828 replaces this run for reporting.
- **Add a paired Ours-minus-MLP bootstrap CI** to the Brier part (same resamples, difference per resample). That would show whether Ours' lead holds per branch rather than relying on overlapping single-model CIs.

### Review notes

_Reviewer notes go here._
