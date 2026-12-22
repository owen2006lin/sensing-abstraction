# detection / pair_dependence : 2026-12-21_201347_42134dc-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-21T19:23:14 | 2026-12-21T19:24:13 |
| Data and split | written | claude-opus-5-5 | 2026-12-21T20:18:42 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-21T20:19:45 | 2026-12-21T22:40:04 |

| key | value |
|---|---|
| created | 2026-12-21T20:13:47 |
| previous run | 2026-12-20_000538_9ea1730-dirty |
| exact rerun of | – |

**Computed notes**

- 'full classifier (independent pairs)' has the same per target probabilities as 'full classifier' by construction, so only their joint Brier differs. Penalty = joint Brier(full classifier (independent pairs)) - joint Brier(full classifier) = 0.0094; reference gap = joint Brier(mlp) - joint Brier(full classifier) = 0.0336; share = 0.279.
- nn_norm_range_sep quartiles (q1 = closest): q1 [0, 13.13] n=721, q2 [13.13, 42.31] n=721, q3 [42.31, 81.76] n=721, q4 [81.76, 517.6] n=721. Largest penalty in q1 (0.0391, rho_real -0.254).
- nn_norm_ang_sep quartiles (q1 = closest): q1 [0, 0.6528] n=721, q2 [0.6528, 1.334] n=721, q3 [1.334, 2.07] n=721, q4 [2.07, 9.162] n=721. Largest penalty in q1 (0.0348, rho_real -0.222).
- Penalty CI crosses 0 for nn_norm_range_sep q2: [-0.0020, 0.0011].
- Penalty CI crosses 0 for nn_norm_range_sep q3: [-0.0021, 0.0026].
- Penalty CI crosses 0 for nn_norm_ang_sep q3: [-0.0003, 0.0028].
- Penalty CI crosses 0 for nn_norm_ang_sep q4: [-0.0021, 0.0002].
- Run from a working tree with uncommitted changes (spec.json environment.git lists the changed files).

## 1. Context

### What

This test measures how much of the full classifier's ("Ours") advantage on mutual nearest-neighbour pairs comes from modelling the **correlation** between the two targets' detections, as opposed to getting each target's own P(detected) right.

The pair model outputs a 4-class joint over (neither, only b, only a, both). This test rebuilds that joint as p_a · p_b from the pair model's own marginals, which keeps every per-target probability and removes the coupling. The difference in joint Brier between this independent variant and Ours is the **penalty for ignoring pair dependence**. The test also reports the MLP's joint Brier, so the penalty can be read as a share of Ours' advantage over the MLP. It then splits mutual pairs into quartiles of neighbour separation and gives, per quartile, the penalty and the real detection correlation. That checks whether the coupling matters everywhere or only for the closest pairs.

This backs the paper's Table IV joint Brier column (Proposed 0.215 against Independent MNN 0.224) and four claims in its text: the penalty sits in the closest quarter of pairs, where ρ ≈ −0.25, and is below 0.002 elsewhere, where ρ ≈ 0; Ours reproduces the closest quarter's correlation (−0.22 against −0.25); and the closest quarter is where Ours gains most over the MLP (joint Brier 0.357 against 0.531). For the simulator, this decides whether the pair branch of the abstraction is worth having. If the penalty is small everywhere, an independent per-target model would do just as well.

### How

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

### Expectation

**Overall.** If the pair model has learned real coupling, Ours has a lower joint Brier than the independent variant (positive penalty, CI above 0), and both beat the MLP. The independent variant should sit between Ours and the MLP: below the MLP because its marginals are Ours', above Ours because it drops the coupling. Read `penalty_share` with the penalty and gap CIs, not as an exact figure. A penalty near 0 would mean the pair branch's gain over the MLP comes almost entirely from better marginals. A negative penalty would mean Ours' coupling is worse than none.

**By separation.** The text's claim: the penalty is concentrated in the closest quarter of pairs (q1 of `nn_norm_range_sep`), where ρ is clearly negative (about −0.25), and close to 0 in q2–q4 with ρ ≈ 0. That pattern fits closely spaced targets competing for one detection cell, where detecting one masks the other. Things that would contradict it:
- a penalty spread evenly across quartiles
- a negative `rho_real` in quartiles where the penalty is near 0, meaning Ours misses coupling that exists
- a q1 penalty CI that overlaps the other quartiles'

**Does Ours capture the coupling?** Compare `rho_real` with `rho_sim_full_classifier` in each quartile, the like-for-like pair. If Ours' joint is right, the two agree within `rho_real`'s CI. `rho_sim_full_classifier_independent_pairs` shows how much pooled correlation arises from heterogeneity of the marginals alone. The distance between it and `rho_real` is the coupling the independent model misses.

**Constant and MLP per quartile.** The reference gap need not be positive in every quartile. The MLP's marginals could match or beat Ours on some slices. This test doesn't explain such a slice, but the analysis should report it.

**Significance.** There are no p-values. With 2,884 pairs and roughly 720 per quartile, read the penalty CIs. In quartiles where the penalty is near 0, CIs crossing 0 are expected. The effect sizes are the penalty and the reference gap in joint-Brier units, and ρ.

**Against the previous run.** The retrain uses the same code paths, feature cache, splits and seeds as the previous run (`2026-12-20_000538_9ea1730-dirty`), and the check refit reproduced the detection model and both baselines exactly. So every number should match that run, exactly or to within fit noise (about 1e-4: `load_class` builds its column list from a `set`, so column order, and with it a LightGBM fit, can differ between processes). A larger difference means the retrained files differ from the checked refit, or the cache or split changed. Trace it before reading anything else. The previous run also found the MLP's joint Brier as good as Ours' or better in q2–q4; the rerun should show the same.

### Caveats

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

### Review notes

_Reviewer notes go here._

## 2. Spec

### Settings

| setting | value |
|---|---|
| n_boot | 1000 |
| bootstrap_seed | 42 |
| alpha | 0.05 |
| bootstrap_groups | (scenario_id, drop_id) |
| ours | full classifier |
| independent | full classifier (independent pairs) |
| reference | mlp |
| separation_columns | nn_norm_range_sep, nn_norm_ang_sep |
| n_quantiles | 4 |
| quantile_edges | from the test pairs, fixed across bootstrap resamples |
| n_rho_sims | 200 |
| rho_sim_seed | 43 |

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
| derived_models | full classifier (independent pairs): pair joint of 'full classifier' rebuilt as p_a * p_b from its own marginals (independent_pairs), non mutual predictions unchanged |

### Environment

| key | value |
|---|---|
| commit | 42134dc (retrain-extreme) |
| uncommitted changes | yes, 14 files, sha256 9590b6e43af1 |
| untracked files | 5 |
| python | 3.12.3 |
| packages | numpy 2.5.2, polars 1.44.1, scikit-learn 1.9.0, lightgbm 4.7.0.99, plotly 7.0.0, kaleido 1.5.2, scipy 1.18.1, shap 0.52.0 |
| platform | Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| timestamp | 2026-12-21T20:13:47 |

### Data and split (agent)

#### Dataset

The loader is `load_class(path = "data/feature_cache_extreme/")`, called by `load_test_split` in `scripts/detection_testing.py`. It reads `data/feature_cache_extreme/full_class_features.csv`, sha256 `311fca8c…1fbbe` (`spec.json` extra.feature_file). This is the extreme-fill cache: isolated targets have `nn_norm_range_sep` = `nn_norm_ang_sep` = 1000.0. It is the same file hash that `models/extreme/train_manifest.json` records for training the full classifier.

One row of the file is one target in one drop. The keys are `scenario_id`, `drop_id`, `target_id`, and the label is `detected` (0/1). **This test scores mutual pairs only.** A target is mutual if its group over (`scenario_id`, `drop_id`, `nn_norm_range_sep`) has exactly 2 rows (`indep_mutual_split`). So the unit of every metric is one pair, with a 4-class outcome (neither, only b, only a, both), and target a is the one with the smaller `target_id`. `build_eval` maps each target row onto its pair and slot through `branch_codes`. Non-mutual targets enter only through the split and the scene ids.

Each pair's separation (`nn_norm_range_sep`, `nn_norm_ang_sep`) is read from its target a's row (`pair_covariate`).

#### Split

`group_split(tags, labels, features, return_tags = True)` is a single `GroupShuffleSplit` with `test_size = 0.2`, `random_state = 42` (`spec.json` extra.split).

- **Train side (40,085 rows).** Used only to train the models, before this run:
  - The full classifier was trained by `uv run python -m scripts.train` (its `detection` group, 2026-12-21 at commit `42134dc`) on a second group split of this side: 32,198 fit rows and 7,887 early-stopping rows (`models/extreme/train_manifest.json`).
  - The MLP and the constant were fit by the same command's `baselines` group (`fit_detection_baselines` in `src/evaluation/baselines/training.py`) on the 32,198-row part of the inner group split (`src/evaluation/baselines/models/extreme/train_manifest.json`).
- **Test side (9,914 rows, 2,884 mutual pairs).** Every metric, bootstrap resample and simulated label set comes from these rows.

**Inside the test:**
- **Scene bootstrap:** 1000 resamples of whole scenes with replacement, the same resamples for every model and every slice.
- **Quartiles:** pairs are split into quartiles of each separation column. The edges come from the 2,884 test pairs (`np.quantile`) and stay fixed across resamples. The edges are in the computed notes. Every quartile has 721 pairs.
- **Simulated correlation:** 200 outcome draws per pair, from the Ours joint and from the independent-pairs joint.

#### Groups and seeds

- **Split groups:** a polars hash of the struct (`scenario_id`, `drop_id`). This run used polars 1.44.1, the same version as `models/extreme/train_manifest.json`.
- **Split seed:** `random_state = 42`, for the test split and the inner split used in training.
- **Model training seeds:**
  - LightGBM `seed = 42`, `deterministic = true`, CPU, for both full-classifier parts.
  - MLP `random_state = 42`.
  - The constant has no randomness.
- **Scene bootstrap:** `default_rng(42)` (`settings.bootstrap_seed`), groups (`scenario_id`, `drop_id`).
- **Simulated correlation:** `default_rng(43)` (`settings.rho_sim_seed`), 200 draws per joint (`settings.n_rho_sims`). The Ours draws come first, then the independent-pairs draws, from the same generator.

#### Scenario breakdown

From `spec.json` data:

| | train | test |
|---|---|---|
| rows (targets) | 40,085 | 9,914 |
| scenarios | 5 | 5 |
| drops | 18,266 | 4,567 |
| drops with 1 target | 7,965 | 2,035 |
| drops with 2 targets | 3,984 | 1,016 |
| drops with 3 targets | 2,705 | 628 |
| drops with 4 targets | 2,023 | 477 |
| drops with 5 targets | 1,589 | 411 |

On the test side:
- **Targets by branch:** 4,146 non-mutual and 5,768 mutual, which form 2,884 mutual pairs. The pair count matches the context and the earlier detection runs.
- **Detection rate:** 0.9313 non-mutual, 0.8776 mutual, 0.9000 pooled.

#### Models

Each model is scored by its 4-class joint on the 2,884 test pairs. Every model file was refit on 2026-12-21 by `uv run python -m scripts.train` on the train side only, so the test pairs are held out from all of them. I checked each sha256 against the file on disk after the run (all match).

- **constant:** `BranchRateClassifier`, `src/evaluation/baselines/models/extreme/branch_rate.joblib`, sha256 `d3edfe10…2f3f`, byte-identical to the previous file. It gives every pair the training outcome frequencies [0.0070, 0.1097, 0.1097, 0.7737].
- **mlp** (B4): `src/evaluation/baselines/models/extreme/MLP.joblib`, sha256 `b52018fe…5799`, byte-identical to the previous file. Its joint is the product of its per-target marginals (`to_branch_preds`).
- **full classifier** (Ours): `models/extreme/full_classifier.joblib`, sha256 `3f6b34ab…c04f`. Best iteration 99 for the independent part and 174 for the pair part. The pair model gives the joint directly. The sha256 differs from the previous file (`42dae818…78abba`) only because the pickle now stores a `drop_features` attribute; both boosters are identical tree for tree.
- **full classifier (independent pairs):** no file. It is derived in the run from Ours' pair joint as p_a · p_b of its own marginals (`independent_pairs`, `spec.json` extra.derived_models). Its per-target probabilities equal Ours'.

#### Notes

- **This run reproduces the previous run (`2026-12-20_000538_9ea1730-dirty`) exactly.** Its `results.json` is identical to that run's at full precision (compared after the run, outside this record). The split, data hash and seeds are the same, and the retrained models make the same predictions.
- **The run came from a working tree with uncommitted changes**, but only in model files and records. The code is commit `42134dc`. `spec.json` environment.git lists the retrained model files and manifests (`models/extreme/…`, `models/position_model.joblib`, `src/evaluation/baselines/models/quantile.joblib`) and the `LATEST` pointers of records saved earlier in the same session. No source file is listed.
- **The manifests don't record the model files' sha256.** The context asked for the spec hashes to be checked against the manifests. That isn't possible as written, so I checked them against the files on disk and the training time instead (see Models).

## 3. Results

### Headline numbers

| model | covariate | slice | brier_joint | brier_joint_lo | brier_joint_hi | penalty | penalty_lo | penalty_hi | reference_gap | reference_gap_lo | reference_gap_hi | rho_real | rho_real_lo | rho_real_hi | rho_implied_mean | rho_sim_full_classifier | rho_sim_full_classifier_independent_pairs | n_pairs | penalty_share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| constant | – | – | 0.393 | 0.3725 | 0.4133 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| mlp | – | – | 0.2484 | 0.2322 | 0.266 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| full classifier | – | – | 0.2148 | 0.1969 | 0.2338 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| full classifier (independent pairs) | – | – | 0.2242 | 0.2056 | 0.2425 | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| – | all | all | – | – | – | 0.009386 | 0.0072 | 0.01147 | 0.03362 | 0.01548 | 0.05049 | -0.07085 | -0.09811 | -0.0432 | -0.09534 | -0.07353 | 0.0826 | 2884 | – |
| – | nn_norm_range_sep | q1 | – | – | – | 0.03911 | 0.03112 | 0.04675 | 0.1744 | 0.1409 | 0.2103 | -0.2545 | -0.3026 | -0.2055 | -0.3083 | -0.2227 | 0.1014 | 721 | – |
| – | nn_norm_range_sep | q2 | – | – | – | -0.0003877 | -0.001986 | 0.001074 | -0.03051 | -0.06626 | 0.0004174 | -0.01245 | -0.07153 | 0.06385 | -0.02189 | -0.03593 | -0.004897 | 721 | – |
| – | nn_norm_range_sep | q3 | – | – | – | 0.0001726 | -0.00215 | 0.00255 | -0.007212 | -0.04087 | 0.02185 | -0.01413 | -0.07492 | 0.06156 | -0.03158 | -0.0285 | 0.01911 | 721 | – |
| – | nn_norm_range_sep | q4 | – | – | – | -0.001356 | -0.002914 | -1.716e-05 | -0.002197 | -0.02714 | 0.02192 | -0.04389 | -0.07653 | 0.01002 | -0.01962 | -0.03079 | 0.0003938 | 721 | – |
| – | nn_norm_ang_sep | q1 | – | – | – | 0.03477 | 0.02677 | 0.04244 | 0.1504 | 0.1093 | 0.1902 | -0.2218 | -0.2729 | -0.1683 | -0.2995 | -0.2128 | 0.1019 | 721 | – |
| – | nn_norm_ang_sep | q2 | – | – | – | 0.002403 | 0.0003484 | 0.004574 | 0.02084 | -0.005599 | 0.04535 | -0.06898 | -0.09846 | -0.02471 | -0.03955 | -0.04861 | 0.02254 | 721 | – |
| – | nn_norm_ang_sep | q3 | – | – | – | 0.001178 | -0.000337 | 0.002827 | 0.002561 | -0.02552 | 0.02613 | 0.03497 | -0.04834 | 0.122 | -0.01677 | -0.007151 | 0.04077 | 721 | – |
| – | nn_norm_ang_sep | q4 | – | – | – | -0.0008095 | -0.002103 | 0.0001876 | -0.03937 | -0.06971 | -0.01159 | -0.03873 | -0.09272 | 0.02565 | -0.02554 | -0.055 | -0.03998 | 721 | – |
| – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | 0.2792 |

### Tables

CSV files are kept locally and not committed.

- [pair_dependence](tables/pair_dependence.csv) : 9 rows
- [joint_brier](tables/joint_brier.csv) : 4 rows

## 4. Analysis (agent)

### Summary

On the 2,884 mutual test pairs, Ours has a joint Brier of 0.2148 [0.1969, 0.2338]. Removing its pair coupling raises that to 0.2242 [0.2056, 0.2425]: a penalty of 0.0094 [0.0072, 0.0115], which is 0.279 of Ours' 0.0336 [0.0155, 0.0505] advantage over the MLP (0.2484 [0.2322, 0.2660]). All of the penalty sits in the closest quarter of pairs by `nn_norm_range_sep`. There, the penalty is 0.0391 [0.0311, 0.0467] and the real detection correlation is −0.2545 [−0.3026, −0.2055]. In the other three quartiles the penalty is within ±0.0015 and ρ is close to 0. Ours' simulated detections reproduce the real correlation in every slice. One thing the text doesn't mention: outside the closest quarter, the MLP's joint Brier is as good as Ours' or better, so Ours' whole advantage over the MLP on mutual pairs comes from the closest quarter.

After retraining every model with `scripts.train`, this run reproduces the previous run (`2026-12-20_000538_9ea1730-dirty`) exactly: every number below is unchanged.

### Against expectation

**Overall ordering.** As expected, Ours (0.2148) < independent pairs (0.2242) < MLP (0.2484) < constant (0.3930) (`joint_brier`). The independent variant sits between Ours and the MLP. Its marginals are Ours', so the 0.0242 between it and the MLP is the gain from better marginals, and the 0.0094 between it and Ours is the coupling.

**The paper's numbers.** Table IV's joint Brier column says Proposed 0.215 and Independent MNN 0.224; the record has 0.2148 and 0.2242, which round to those. The text's closest-quarter figures, ρ −0.22 for Ours against −0.25 real and a joint Brier of 0.357 for Ours against 0.531 for the MLP, match `rho_sim_full_classifier` −0.2227, `rho_real` −0.2545 and the q1 joint Briers 0.3570 and 0.5314 (`tables/pair_dependence.csv`). The text's "below 0.002 elsewhere" also holds: the q2–q4 penalties are −0.0004, 0.0002 and −0.0014. `penalty_share` is 0.279, with no CI in the record, and its denominator, the reference gap, has a wide CI [0.0155, 0.0505]. So the share should be quoted loosely if at all.

**Concentration by separation (`nn_norm_range_sep`, the headline split).** Confirmed.

| quartile | separation | penalty [95% CI] | rho_real [95% CI] |
|---|---|---|---|
| q1 | [0, 13.13] | 0.0391 [0.0311, 0.0467] | −0.2545 [−0.3026, −0.2055] |
| q2 | [13.13, 42.31] | −0.0004 [−0.0020, 0.0011] | −0.0124 [−0.0715, 0.0639] |
| q3 | [42.31, 81.76] | 0.0002 [−0.0021, 0.0026] | −0.0141 [−0.0749, 0.0616] |
| q4 | [81.76, 517.6] | −0.0014 [−0.0029, −0.0000] | −0.0439 [−0.0765, 0.0100] |

The quartiles have equal size, so the overall penalty is their mean. q1 contributes 0.0391 / 4 ≈ 0.0098, more than the overall 0.0094, because q2–q4 net out slightly negative. ρ ≈ −0.25 in q1, and every other quartile's ρ CI includes 0. Both match the text.

**With `nn_norm_ang_sep` instead.** Same picture, slightly less sharp:
- q1: penalty 0.0348 [0.0268, 0.0424], ρ −0.2218 [−0.2729, −0.1683]
- q2: a small but non-zero penalty, 0.0024 [0.0003, 0.0046], with ρ −0.0690 [−0.0985, −0.0247]
- q3, q4: penalty CIs include 0

So the claim doesn't depend on which separation is used. With angular separation, a little coupling reaches into the second quartile.

**Does Ours capture the coupling?** Yes, in every slice. `rho_sim_full_classifier` falls inside `rho_real`'s CI in all 9 slices: −0.2227 against −0.2545 in range q1, −0.2128 against −0.2218 in angle q1, and −0.0735 against −0.0709 overall. The independent variant simulates a *positive* pooled correlation: +0.1014 in range q1 and +0.0826 overall. So the heterogeneity between pairs alone pushes pooled ρ up, and the real within-pair coupling is stronger than the pooled −0.25 suggests. The mean per-pair implied correlation in range q1 is −0.3083.

**Reference gap per quartile.** The context said it need not be positive everywhere. In fact it is clearly positive only in q1.
- Range sep:
  - q1: 0.1744 [0.1409, 0.2103]
  - q2: −0.0305 [−0.0663, 0.0004]
  - q3: −0.0072 [−0.0409, 0.0218]
  - q4: −0.0022 [−0.0271, 0.0219]
- Angle sep: q4 is −0.0394 [−0.0697, −0.0116], a CI that excludes 0 in the MLP's favour.

The penalty is about 0 in those quartiles, so the coupling doesn't explain this. It comes from the marginals: for pairs that aren't close, the pair model's per-target probabilities score worse than the MLP's.

### Effect size vs significance

The test has no p-values. Everything below is an effect size with a scene-bootstrap CI, with resamples paired across models.

- **Overall penalty:** 0.0094 is 4.4% of Ours' joint Brier, and its CI [0.0072, 0.0115] is well clear of 0. It is real but small next to the marginal gain over the MLP (0.0242). Modelling the coupling matters less overall than getting the marginals right.
- **In q1:** the penalty of 0.0391 is 11% of Ours' q1 joint Brier (0.3570). The ρ difference from 0, about −0.25 with a CI half-width of about 0.05, is large. For close pairs, the coupling is a material part of the model.
- **q4 (range sep):** the penalty CI [−0.0029, −0.0000] just excludes 0 on the negative side, so Ours' coupling slightly *hurts* in the farthest quartile. At 0.0014, about 1% of q4's joint Brier, it wouldn't change a decision, but it suggests the pair model invents a little coupling where there is none.
- **Reference gaps per quartile:** wide CIs (±0.03), because 721 pairs and their scenes are a small sample for a 4-class Brier. Only q1, and the negative angle-sep q4, clearly exclude 0.

### Change since last run

This is a rerun after retraining every model with `scripts.train`, against the previous run `2026-12-20_000538_9ea1730-dirty`. The context expected every number to match, exactly or to within about 1e-4 of fit noise.

- **Every headline number is unchanged** (change 0 on all 130 rows of the brief's change table), and `results.json` is identical to the previous run's at full precision (compared outside this record).
- **Why the hashes changed but the numbers didn't.** The MLP and constant files are byte-identical to the previous ones. The full classifier's file has a new sha256 (`3f6b34ab…` against `42dae818…`), but both of its boosters are identical tree for tree; the new pickle only adds a `drop_features` attribute (see `data.md`).
- **So this run measures no nondeterminism** in the retrain or the test: the same code, data and seeds gave the same models and the same scores. The fit noise the context allowed for (column order from a `set` in `load_class`) did not show up this time.

The text of Against expectation and Effect size vs significance above is carried over from the previous run's signed-off analysis, with record references updated. Because this run's `results.json` and tables are identical to that run's, every number quoted there is also this run's number.

### Concerns and anomalies

- **The MLP beats Ours on mutual pairs outside the closest quarter.** This is the main thing to resolve before the paper claims the pair model as an improvement in general: the range-sep q2 gap of −0.0305 has a CI just touching 0, and the angle-sep q4 gap of −0.0394 has a CI that excludes 0. One hypothesis: the pair model is trained only on mutual pairs, about a quarter of the training targets, while the MLP learns from all targets. So for far pairs, where the partner barely matters, the pair model's marginals rest on less data. This hasn't been tested.
- **No CI on `penalty_share`.** It is a ratio, computed only from the point estimates, so a share of Ours' advantage can't be given an interval from this record.
- **What ρ means in the paper.** `rho_real` here is the pooled phi over pairs, and it reproduces the text's −0.25. The within-pair coupling is stronger: the implied mean is −0.31, and the independent baseline's pooled ρ is +0.10. The text should say which quantity it reports.
- **Pairs at zero separation.** Both quartile tables start at exactly 0. In a check outside this record, on the same test pairs, 36 pairs have `nn_norm_range_sep` = 0 and 31 have `nn_norm_ang_sep` = 0. They fall in q1 and may be co-located targets. This is worth checking in the feature building, but it is too few to drive the q1 result alone (36 of 721).
- No warnings in the computed notes other than the uncommitted-changes note.
- **Run from a working tree with uncommitted changes,** but only retrained model files, manifests and record pointers (`spec.json` environment.git). The code is commit `42134dc`.
- **The manifests don't record model-file hashes**, so the context's check of spec hashes against the manifests couldn't be done as written. `data.md` checks them against the files on disk instead; all match.

### Next steps

1. **Explain the q2–q4 reference gap.** Score the per-target Brier of mutual targets per range-sep quartile for three models: the pair model's marginals, the MLP, and Ours' *independent* classifier applied to mutual targets. If the independent classifier matches the MLP there, the pair model's marginals for far pairs are the problem.
2. **If step 1 confirms it, test routing by separation.** Pairs above the q1 edge (`nn_norm_range_sep` > 13.13, from this run) would go through the independent classifier as a product of marginals, and only close pairs through the pair model. This test harness can score that as another model in `pair_dependence` without retraining.
3. **Add a bootstrap CI for `penalty_share`** by computing the ratio inside each resample in `pair_dependence`, so the share can be quoted with an interval.
4. **For the paper:** state that ρ is the pooled correlation over pairs, and report `rho_sim` alongside, so readers can see that Ours reproduces it.

### Review notes

_Reviewer notes go here._
