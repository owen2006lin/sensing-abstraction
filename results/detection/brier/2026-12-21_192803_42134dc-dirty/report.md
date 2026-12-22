# detection / brier : 2026-12-21_192803_42134dc-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-21T19:23:13 | 2026-12-21T19:24:06 |
| Data and split | written | claude-opus-5-5 | 2026-12-21T20:18:41 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-21T20:19:44 | 2026-12-21T22:40:03 |

| key | value |
|---|---|
| created | 2026-12-21T19:28:03 |
| previous run | 2026-12-19_232658_9ea1730-dirty |
| exact rerun of | – |

**Computed notes**

- MC null Brier p value at its floor 2/(1000 + 1) = 0.0020 for: mlp mutual brier, mlp mutual brier_joint, full classifier non_mutual brier, full classifier mutual brier, full classifier pooled brier, full classifier mutual brier_joint.
- 'constant' is the BSS reference, so its bss is 0 with CI [0, 0] by construction.
- constant predicts 0.9245 for every non mutual target and the pair outcome frequencies [0.0070, 0.1097, 0.1097, 0.7737] for every mutual pair (marginal 0.8833), so its AUROC is 0.5 within each branch; pooled it separates the two branches only. Test detection rate: non_mutual 0.9313, mutual 0.8776, pooled 0.9000.
- Murphy rel - res + unc differs from the Brier score by at most 4.03e-03 (within bin variance dropped, 15 equal mass bins).
- Run from a working tree with uncommitted changes (spec.json environment.git lists the changed files).

## 1. Context

### What

This test scores how good the detection model's per-target probabilities P(detected) are on held-out scenes, using proper scoring rules. It compares three models: the constant baseline (the paper's per-branch training rates), the MLP baseline B4, and the production `FullClassifier` ("Ours"). The models are scored separately on each branch of the abstraction. **Non-mutual** targets are predicted by the independent LightGBM classifier. **Mutual** nearest-neighbour pairs are predicted by the 4-class pair classifier, whose joint is collapsed to per-target marginals. **Pooled** combines both. The test reports:

- the Brier score with a scene-bootstrap 95% CI
- the Brier skill score (BSS) against the constant baseline
- AUROC
- a two-sided Monte Carlo null p-value for each Brier score, testing whether the model's probabilities are consistent with the outcomes if the model were the truth
- a Murphy decomposition (reliability / resolution / uncertainty) and a noise floor, kept as extra columns

This is the paper's Table III, top half. It matters for the simulator because the detection probabilities are what the abstraction samples from. A model with low Brier and high AUROC on held-out scenes produces detect/miss patterns that follow the real link-level (ISAC) outcomes target by target. A model that does well only on pooled numbers could still be wrong on one branch.

### How

`scripts/detection_testing.py` sets things up and calls `score_models(full_classifier, inf_df, y_val, models, n_bins = 15, n_boot = 1000, ref = "constant")` from `src/evaluation/suites/detection_tests.py`. `run_brier` in the script also runs the MC null below, then saves everything as one record, and the script writes the loose `brier_scores.csv`. ECE has its own record, `detection/ece_mc_null` (`--tests ece`), and so does C2ST, `detection/c2st` (`--tests c2st`). Neither is part of this record.

1. **Data and split.** `load_class(path = DETECTION_CACHE_PATH)` reads `data/feature_cache_extreme/full_class_features.csv`, with one row per target. This is the cache with the agreed encoding of isolated targets (no neighbour in the drop): their `nn_norm_range_sep` and `nn_norm_ang_sep` are 1000.0, "infinitely far", with no nulls and no missing-value flag (see `detection/combined_extreme`). `group_split(..., test_size = 0.2, random_state = 42)` is a `GroupShuffleSplit` grouped by scene, i.e. a polars hash of the struct (`scenario_id`, `drop_id`). The 80% side is where every model was trained; none of it is used at evaluation time. Every metric is computed on the 20% side (`inf_df`, `y_val`). The paper states 9,914 test targets: 4,146 non-mutual targets and 2,884 mutual pairs (5,768 mutual targets). The run's `spec.json` must confirm these counts.
2. **Models** (`cached_models`). Each model is put in `(indep_preds, pair_preds)` form:
   - **constant**: a `BranchRateClassifier` loaded from `src/evaluation/baselines/models/extreme/branch_rate.joblib`, the paper's Table III "Constant". It ignores every feature. It predicts the training detection rate of non-mutual targets for every non-mutual target, and the training frequencies of the 4 pair outcomes for every mutual pair (`branch_preds`). Its pair joint therefore keeps the training correlation between the two targets. Both were fit on the inner group split of the training side, the same 32,198 rows the MLP was fit on.
   - **mlp** (B4): an `MLP` loaded from `src/evaluation/baselines/models/extreme/MLP.joblib`. It wraps a sklearn `MLPClassifier`: (64, 64), tanh, standard scaling, `IndepFeature` columns only (21 inputs; the imputer finds no nulls and adds no flags). Its per-target P(detected) is mapped onto branches by `to_branch_preds`. Its pair joint is the product of the two marginals, i.e. pairs are assumed independent.
   - **full classifier**: `FullClassifier.load("models/extreme/full_classifier.joblib").predict_proba(inf_df)`. This gives independent-classifier probabilities for non-mutual targets and a 4-class joint for mutual pairs.
3. **Branch assignment.** Mutual targets are those whose group over (`scenario_id`, `drop_id`, `nn_norm_range_sep`) has size 2 (`indep_mutual_split`). `branch_codes` pushes integer codes through `FullClassifier.reassemble` so that each target row maps to either the non-mutual branch or a (pair index, slot a/b). `build_eval` uses this mapping to get the per-target marginal `p_point` (`marginal_preds`), the labels, the mutual mask, the per-target scene id and the per-pair one-hot of the 4-class outcome.
4. **Metrics per branch** (`branch_metrics`, on the per-target marginals):
   - Brier = mean (p − y)².
   - `murphy_decomp` uses 15 equal-mass bins on sorted p, with tied predictions forced into one bin, and reports reliability, resolution and uncertainty o(1 − o). rel − res + unc only approximates Brier because within-bin variance is dropped.
   - `auroc` uses `roc_auc_score` and returns NaN if only one class is present.
   - noise floor = mean p(1 − p), the expected Brier if the model were the true data-generating process.
   - On the mutual branch only, it also computes the 4-class joint Brier (`brier_multiclass`, summed over outcomes and averaged over pairs) and its noise floor 1 − Σp².
5. **Scene bootstrap** (`scene_bootstrap`). There are 1000 resamples of whole scenes with replacement, `default_rng(42)`. All rows and pairs of a chosen scene are included, so within-scene correlation is respected. The CI is the 2.5% / 97.5% `nanquantile` of the resampled metric. Every model uses the same seed, so resample i picks the same scenes for every model.
6. **BSS** = 1 − BS_model / BS_constant, computed per branch and for the pair joint (`SKILL_KEYS`). Its CI comes from the paired resamples: each resample's ratio uses the same scenes for model and reference. So the CI reflects the model-vs-reference difference, not each model's own scene noise.

7. **MC null Brier** (`brier_null_models` → `mc_null_brier_branches`, run inside `run_brier` in the script).
   - The null hypothesis is that the model is the true data-generating process. Each of the `N_NULL_SIMS = 1000` simulations draws a full label set from the model's own samplers (`FullClassifier.sample` + `reassemble`, `default_rng(42)`): Bernoulli draws for non-mutual targets and 4-class categorical draws for pairs. For the MLP, the pair draws come from its independent product; for the constant, from its training pair-outcome frequencies.
   - Each simulation scores the model's *fixed* probabilities against the simulated labels. This gives a null distribution of the per-target Brier on each branch and of the joint Brier on mutual pairs. The null mean is the noise floor: mean p(1 − p), or 1 − Σp² for the joint.
   - The p-value is two-sided: p = min(1, 2 · min(p_upper, p_lower)), where p_upper = (1 + #{null ≥ observed}) / (1 + N) and p_lower is the same with ≤. Its floor is 2/(N + 1) = 2/1001 ≈ 0.0020.
   - Observed above the null means the model is sharper than the outcomes allow (overconfident). Below the null means the outcomes are more predictable than the model claims (underconfident).
   - For each cell, the record stores the observed Brier, the null mean, sd and 2.5–97.5% range, the excess (observed − null mean), z = excess / null sd, and p.
   - The `detection/ece_mc_null` test uses the same `N_NULL_SIMS`, seed and sampler calls, so its ECE null is computed on the same simulated label sets as this Brier null.
   - `table_1` adds each cell's per-target Brier null p next to the Brier / BSS / AUROC columns.

Simulations are not grouped by scene: the null treats targets as independent given their probabilities, which is what the simulator assumes.

### Expectation

**Ours vs baselines.** A good full classifier has a lower Brier than both baselines on every branch. Its BSS is clearly positive and its paired CI excludes 0, and its AUROC is well above 0.5. It should also beat the MLP. Signs of a bad model:
- a BSS whose CI straddles 0
- the MLP matching or beating Ours on a branch
- a branch where Ours is much worse than on the others, e.g. strong on non-mutual but weak on mutual

**Constant baseline.** It is the reference, so its BSS is exactly 0 with CI [0, 0] by construction. Within a branch it gives every target the same probability, so its AUROC is exactly 0.5 on non-mutual and on mutual. On pooled it has two values, one per branch, so its pooled AUROC can be above 0.5: it separates the branches and nothing else. Its Brier on a branch equals that branch's uncertainty term only if the test detection rate on that branch equals its training rate. Any gap shows up as miscalibration.

**Comparing branches.** Raw Brier is not comparable across branches, because it depends on each branch's base rate through the uncertainty term. Compare branches with BSS, and look at the Murphy reliability (calibration) and resolution (sharpness) terms. A well-calibrated model has Brier close to its noise floor and a small reliability term. If Brier sits well away from the noise floor while the model's resolution is decent, look at calibration, which the MC null (step 7) and the `detection/ece_mc_null` test examine directly.

**Mutual branch.** The per-target marginal Brier on the mutual branch cannot see whether the joint is modelled correctly. The MLP's independence assumption can only be penalised by the joint Brier / `bss_joint`. So on the per-target columns, expect the MLP-vs-Ours gap on the mutual branch to understate the benefit of the pair model. The joint columns are where coupling should show.

**Significance.** With thousands of targets, bootstrap CIs on BSS will likely exclude 0 for any model with real skill, so a CI excluding 0 is not by itself impressive. The reader should look at the size of the BSS (and the AUROC gap between Ours and the MLP) and judge whether it is large enough to matter for the simulator.

**MC null p-values.** The null asks a different question from BSS: not "is the model better than the constant?" but "could these outcomes have come from the model itself?"
- A well-calibrated model gives a p-value that is not small, and an excess near 0 on every branch. A miscalibrated model gives a small p-value.
- The sign of the excess says which way the miscalibration goes: positive means overconfident, negative means underconfident.
- **Constant:** expect a small p wherever a branch's test detection rate differs from its training rate, even though a constant cannot be over- or underconfident in the usual sense.
- **Sample size:** with 4–6 thousand targets per branch, the null sd is small. Even a modest miscalibration will push p to its floor of 0.0020, so a p at the floor on several cells is expected and not alarming in itself.
- **Effect size to read:** the excess, in Brier units, compared against the gaps between models (e.g. Ours vs MLP) and against the constant → learned gain. Use z to compare cells, not p, once p is at its floor.

**Against the previous run.** The retrain uses the same code paths, feature cache, splits and seeds as the previous run (`2026-12-19_232658_9ea1730-dirty`), and the check refit reproduced the detection model and both baselines exactly. So every number should match that run, exactly or to within fit noise (about 1e-4: `load_class` builds its column list from a `set`, so column order, and with it a LightGBM fit, can differ between processes). A larger difference means the retrained files differ from the checked refit, or the cache or split changed. Trace it before reading anything else.

### Caveats

- **Split reproducibility and leakage.** The held-out set is rebuilt at evaluation time by hashing (`scenario_id`, `drop_id`) with polars and running `GroupShuffleSplit`. Polars does not guarantee the same hash values across versions. If the polars version or the feature cache differs from training time, the "test" scenes can change and overlap the scenes the model was trained on. `models/extreme/train_manifest.json` records the polars version and the feature-file sha256 used for training. `data.md` should confirm the run matches both.
- **Model provenance (retrained).** Every model here is retrained by `uv run python -m scripts.train` (all model groups, on the `retrain-extreme` branch). It writes each file to its path in `src/model_paths.py`, with a `train_manifest.json` next to it recording the commit, environment, split settings and feature-file sha256.
  - `models/extreme/full_classifier.joblib` comes from its `detection` group: CPU, deterministic, early stopping on a group split inside the training side.
  - `src/evaluation/baselines/models/extreme/MLP.joblib` and `branch_rate.joblib` come from its `baselines` group, `fit_detection_baselines` in `src/evaluation/baselines/training.py`: `baseline_labels`, then the inner group split of the training side (32,198 of 40,085 rows). The MLP uses sklearn's ungrouped 10% early stopping and ignores the 7,887 inner-split rows passed in as `X_val`. The constant is fit on the same 32,198 rows. The cache has no nulls, so the MLP's imputer adds no flags and it has 21 inputs.
  - These are the recipes that produced the earlier files, moved out of `detection_tests.py`. On 2026-12-21, before the retrain, the new code refit all three into a scratch folder, and their predictions matched the earlier files exactly (largest difference 0.0 on every row).
  - Check every file's sha256 in `spec.json` against its manifest.
- **Nearest-neighbour encoding (for the run details and appendix only, not the current write-up).** The idea originally settled on fills a missing nearest neighbour with extreme values, so isolated targets are treated as the most separated. The original tests of 2026-12-19 used a cache where these values were null, and the MLP filled them with the mean plus a flag, which was incorrect. The MLP performed better that way, but that is not the agreed design and isn't physically consistent. This test uses the agreed encoding, which settles the question. Exploring the other direction is future work, not now.
- **The constant reference knows the branch.** It has a separate rate per branch and the training pair-outcome frequencies, so BSS gives the learned models no credit for knowing which branch a target is on or how often pair outcomes occur. BSS is credit for using features only. The joint BSS compares against frequencies that already contain the average coupling, so a model whose pair joint is an independent product (the MLP) can lose joint skill to it even with good marginals.
- **The constant was fit on the MLP's inner split** (32,198 rows), not on the full classifier's fit part. Both are group splits of the training side only, so the test side stays held out, but the two fit sets are not the same rows. This makes no practical difference to a rate estimate.
- **Murphy decomposition is approximate.** It uses 15 equal-mass bins and drops within-bin variance, so rel − res + unc ≈ Brier, not equal to it.
- **MC null assumptions.** The null assumes targets are independent given their probabilities (pairs independent of each other). Real outcomes may be correlated within a drop beyond what the pair model captures, which would make the null too narrow and the p-values too small. The p floor is 2/1001 ≈ 0.0020, and the observed value is a single number, not resampled, so the p-value says nothing about scene-to-scene variation. For the MLP, the joint null samples from its independent product, so its joint p-value tests calibration *and* independence together. For the constant, it samples from the training pair-outcome frequencies.
- **Bootstrap.** These are percentile CIs from 1000 resamples. Their width depends on the number of test scenes, not the number of targets. A resample in which a branch has only one class gives an AUROC of NaN, and `nanquantile` silently skips it. BSS is a ratio and would be unstable only if the constant baseline's Brier were near 0, i.e. a branch with a base rate near 0 or 1.
- **The per-target mutual metrics ignore the joint** (see Expectation). The 4-class joint columns are computed but Table III's top half does not show them.

### Review notes

_Reviewer notes go here._

## 2. Spec

### Settings

| setting | value |
|---|---|
| n_bins | 15 |
| n_boot | 1000 |
| bootstrap_seed | 42 |
| alpha | 0.05 |
| reference | constant |
| branches | non_mutual, mutual, pooled |
| bootstrap_groups | (scenario_id, drop_id) |
| n_null_sims | 1000 |
| null_seed | 42 |
| null_p | two sided |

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
| uncommitted changes | yes, 11 files, sha256 44c2441fee44 |
| untracked files | 2 |
| python | 3.12.3 |
| packages | numpy 2.5.2, polars 1.44.1, scikit-learn 1.9.0, lightgbm 4.7.0.99, plotly 7.0.0, kaleido 1.5.2, scipy 1.18.1, shap 0.52.0 |
| platform | Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| timestamp | 2026-12-21T19:28:03 |

### Data and split (agent)

#### Dataset

The loader is `load_class(path = DETECTION_CACHE_PATH)` in `src/data/load.py`, which now resolves to `data/feature_cache_extreme/`. It reads `data/feature_cache_extreme/full_class_features.csv`, sha256 `311fca8c…1fbbe` (`spec.json` extra.feature_file). This is the same file hash `models/extreme/train_manifest.json` records for training this run's full classifier.

**The cache.** It is the agreed encoding of the nearest-neighbour features. Isolated targets (no neighbour in the drop) get `nn_norm_range_sep` = `nn_norm_ang_sep` = 1000.0, i.e. "infinitely far", with no nulls and no missing-value flag. The cache comparison with the earlier null cache (same rows, same order, exactly 20,000 cells null → 1000.0) is recorded in `detection/combined_extreme`, not in this run.

One row is one target in one drop. The keys are `scenario_id`, `drop_id`, `target_id`, and the label is `detected` (0/1). A target is **mutual** if its group over (`scenario_id`, `drop_id`, `nn_norm_range_sep`) has exactly 2 rows; otherwise it is **non-mutual**. An isolated target is alone in its drop, so it stays non-mutual with the fill. Mutual targets are scored per target and, for the joint, per pair (pair score 2a + b).

#### Split

`group_split(tags, labels, features, return_tags = True)` is a single `GroupShuffleSplit` with `test_size = 0.2`, `random_state = 42` (`spec.json` extra.split). The keys and row order are the same as in the old cache, so this is the same split as every earlier detection run.

- **Train side (40,085 rows).** Used only to fit the models, before this run.
  - The full classifier was trained by `uv run python -m scripts.train` (its `detection` group, 2026-12-21 at commit `42134dc`) on a second group split of this side: 32,198 fit rows and 7,887 early-stopping rows (`models/extreme/train_manifest.json`).
  - The MLP and the constant were fit by the same command's `baselines` group (`fit_detection_baselines` in `src/evaluation/baselines/training.py`) on the 32,198-row part of the inner group split (`src/evaluation/baselines/models/extreme/train_manifest.json`).
- **Test side (9,914 rows).** Every score, bootstrap resample and simulated label set comes from these rows only.

**Inside the test side:** 1000 scene-bootstrap resamples, and 1000 simulated label sets for the MC null.

#### Groups and seeds

- **Split groups:** a polars hash of the struct (`scenario_id`, `drop_id`). This run used polars 1.44.1, the same version as `models/extreme/train_manifest.json`.
- **Split seed:** `random_state = 42`, for both the test split and the inner split.
- **Model training seeds:** LightGBM `seed = 42` for both full-classifier parts, `deterministic = true`, CPU. MLP `random_state = 42`. The constant has no randomness.
- **Scene bootstrap:** `bootstrap_seed = 42`, groups (`scenario_id`, `drop_id`), the same resamples for every model.
- **MC null:** `null_seed = 42`, 1000 simulations, two-sided p.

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
- **mlp (B4):** `MLP` from `src/evaluation/baselines/models/extreme/MLP.joblib`, sha256 `b52018fe…5d5799`, modified 2026-12-21T19:25:55, also byte-identical to the previous file. sklearn `MLPClassifier` (64, 64), tanh, adam, behind a mean imputer and a standard scaler. The cache has no nulls, so the imputer adds no flags: `n_features_in_` 21 at every step. sklearn's early stopping uses a random, ungrouped 10% of the fit rows. Pairs are scored as the product of the two marginals.
- **full classifier (ours):** `FullClassifier` from `models/extreme/full_classifier.joblib`, sha256 `3f6b34ab…c04f`, modified 2026-12-21T19:25:16. Independent LightGBM part: best_iteration 99. 4-class pair part: best_iteration 174, 696 trees. The sha256 differs from the previous file (`42dae818…78abba`), but both boosters' model strings are identical to the previous file's, tree for tree (checked outside this record). The only difference is a `drop_features` attribute that the current `FullClassifier` code stores in the pickle.

#### Notes

- **This run reproduces the previous run (`2026-12-19_232658_9ea1730-dirty`) exactly.** Its `results.json` is identical to that run's at full precision (compared after the run, outside this record). The split, data hash and seeds are the same, and the retrained models make the same predictions.
- **The run came from a working tree with uncommitted changes**, but only in model files and records. The code is commit `42134dc`. `spec.json` environment.git lists the retrained model files and manifests (`models/extreme/…`, `models/position_model.joblib`, `src/evaluation/baselines/models/quantile.joblib`) and the `LATEST` pointers of records saved earlier in the same session. No source file is listed.
- **The manifests don't record the model files' sha256.** The context asked for the spec hashes to be checked against the manifests. That isn't possible as written, so I checked them against the files on disk and the training time instead (see Models).

## 3. Results

### Headline numbers

| model | branch | brier | brier_lo | brier_hi | reliability | reliability_lo | reliability_hi | resolution | resolution_lo | resolution_hi | uncertainty | uncertainty_lo | uncertainty_hi | auroc | auroc_lo | auroc_hi | noise_floor | noise_floor_lo | noise_floor_hi | brier_joint | brier_joint_lo | brier_joint_hi | noise_floor_joint | noise_floor_joint_lo | noise_floor_joint_hi | bss | bss_lo | bss_hi | bss_joint | bss_joint_lo | bss_joint_hi | brier_null_mean | brier_excess | brier_z | brier_p_value | brier_joint_null_mean | brier_joint_excess | brier_joint_z | brier_joint_p_value |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| constant | non_mutual | 0.06406 | 0.05764 | 0.07052 | 4.568e-05 | 4.224e-07 | 0.000205 | 0 | 0 | 0 | 0.06402 | 0.05744 | 0.07052 | 0.5 | 0.5 | 0.5 | 0.0698 | 0.0698 | 0.0698 | – | – | – | – | – | – | 0 | 0 | 0 | – | – | – | 0.06983 | -0.005765 | -1.688 | 0.08392 | – | – | – | – |
| constant | mutual | 0.1075 | 0.1012 | 0.1137 | 3.264e-05 | 1.148e-07 | 0.0001934 | 0 | 0 | 0 | 0.1074 | 0.1012 | 0.1135 | 0.5 | 0.5 | 0.5 | 0.1031 | 0.1031 | 0.1031 | 0.393 | 0.3725 | 0.4133 | 0.3774 | 0.3774 | 0.3774 | 0 | 0 | 0 | 0 | 0 | 0 | 0.1031 | 0.004393 | 1.47 | 0.1459 | 0.3773 | 0.0157 | 1.596 | 0.1139 |
| constant | pooled | 0.08931 | 0.08466 | 0.09375 | 3.81e-05 | 4.264e-06 | 0.0001556 | 0.0007005 | 0.000431 | 0.001022 | 0.08997 | 0.08528 | 0.09435 | 0.5726 | 0.5575 | 0.5881 | 0.08916 | 0.08885 | 0.08943 | – | – | – | – | – | – | 0 | 0 | 0 | – | – | – | 0.08916 | 0.0001448 | 0.06465 | 0.983 | – | – | – | – |
| mlp | non_mutual | 0.02178 | 0.01844 | 0.02509 | 7.854e-05 | 2.809e-05 | 0.0003409 | 0.03962 | 0.0325 | 0.04632 | 0.06402 | 0.05744 | 0.07052 | 0.9729 | 0.9634 | 0.9816 | 0.024 | 0.02255 | 0.02544 | – | – | – | – | – | – | 0.6601 | 0.6107 | 0.7058 | – | – | – | 0.02396 | -0.002184 | -1.26 | 0.2118 | – | – | – | – |
| mlp | mutual | 0.06791 | 0.06315 | 0.07286 | 0.0003129 | 0.0001717 | 0.001023 | 0.03692 | 0.03261 | 0.04164 | 0.1074 | 0.1012 | 0.1135 | 0.8931 | 0.8806 | 0.9054 | 0.05991 | 0.05758 | 0.06223 | 0.2484 | 0.2322 | 0.266 | 0.2148 | 0.2073 | 0.2227 | 0.3679 | 0.338 | 0.3985 | 0.368 | 0.3378 | 0.3988 | 0.05982 | 0.008095 | 4.052 | 0.001998 | 0.2145 | 0.0339 | 5.019 | 0.001998 |
| mlp | pooled | 0.04862 | 0.04555 | 0.05188 | 0.0001192 | 4.57e-05 | 0.0004083 | 0.0381 | 0.03452 | 0.04205 | 0.08997 | 0.08528 | 0.09435 | 0.93 | 0.9216 | 0.9378 | 0.04489 | 0.04332 | 0.04638 | – | – | – | – | – | – | 0.4556 | 0.4276 | 0.4837 | – | – | – | 0.04482 | 0.003796 | 2.72 | 0.007992 | – | – | – | – |
| full classifier | non_mutual | 0.02042 | 0.01718 | 0.02357 | 0.0001115 | 5.925e-05 | 0.0004398 | 0.03968 | 0.03228 | 0.04795 | 0.06402 | 0.05744 | 0.07052 | 0.9832 | 0.9783 | 0.9876 | 0.02659 | 0.02519 | 0.02792 | – | – | – | – | – | – | 0.6812 | 0.6354 | 0.7253 | – | – | – | 0.02657 | -0.006147 | -3.208 | 0.001998 | – | – | – | – |
| full classifier | mutual | 0.06294 | 0.05744 | 0.06826 | 0.0003598 | 0.0001861 | 0.0009949 | 0.0441 | 0.03918 | 0.04982 | 0.1074 | 0.1012 | 0.1135 | 0.9061 | 0.8921 | 0.9192 | 0.04976 | 0.04748 | 0.05217 | 0.2148 | 0.1969 | 0.2338 | 0.1652 | 0.1582 | 0.1725 | 0.4143 | 0.3708 | 0.4559 | 0.4535 | 0.4127 | 0.4939 | 0.04972 | 0.01322 | 7.009 | 0.001998 | 0.165 | 0.04975 | 7.861 | 0.001998 |
| full classifier | pooled | 0.04516 | 0.04177 | 0.04867 | 9.683e-05 | 5.197e-05 | 0.0003947 | 0.04312 | 0.03919 | 0.04712 | 0.08997 | 0.08528 | 0.09435 | 0.9336 | 0.9233 | 0.9433 | 0.04007 | 0.03852 | 0.04158 | – | – | – | – | – | – | 0.4944 | 0.4611 | 0.5264 | – | – | – | 0.04004 | 0.005121 | 3.881 | 0.001998 | – | – | – | – |

### Tables

CSV files are kept locally and not committed.

- [scores](tables/scores.csv) : 72 rows
- [mc_null](tables/mc_null.csv) : 12 rows
- [table_1](tables/table_1.csv) : 9 rows

## 4. Analysis (agent)

### Summary

On the agreed nearest-neighbour encoding, the full classifier has the lowest Brier and the highest BSS of the three models on every branch and on the pair joint (BSS 0.6812 / 0.4143 / 0.4944, joint 0.4535). The MLP trained on the same cache is weaker on mutual (BSS 0.3679, joint 0.3680), and its AUROC is below Ours' on every branch. The MC null rejects the MLP on mutual (z 4.05) and the joint (z 5.02), and rejects Ours on every branch: non-mutual underconfident (z −3.21), mutual overconfident (z 7.01), joint overconfident (z 7.86). After retraining every model with `scripts.train`, this run reproduces the previous run (`2026-12-19_232658_9ea1730-dirty`) exactly.

### Against expectation

Table III, top half (`tables/table_1.csv`, joint from `tables/scores.csv`):

| model | branch | Brier [95% CI] | BSS [95% CI] | AUROC | Brier null p |
|---|---|---|---|---|---|
| constant | non-mutual | 0.06406 [0.05764, 0.07052] | 0 | 0.5 | 0.0839 |
| constant | mutual | 0.1075 [0.1012, 0.1137] | 0 | 0.5 | 0.1459 |
| constant | pooled | 0.08931 [0.08466, 0.09375] | 0 | 0.5726 | 0.9830 |
| constant | joint | 0.3930 [0.3725, 0.4133] | 0 | – | 0.1139 |
| mlp | non-mutual | 0.02178 [0.01844, 0.02509] | 0.6601 [0.6107, 0.7058] | 0.9729 | 0.2118 |
| mlp | mutual | 0.06791 [0.06315, 0.07286] | 0.3679 [0.3380, 0.3985] | 0.8931 | 0.0020 |
| mlp | pooled | 0.04862 [0.04555, 0.05188] | 0.4556 [0.4276, 0.4837] | 0.9300 | 0.0080 |
| mlp | joint | 0.2484 [0.2322, 0.2660] | 0.3680 [0.3378, 0.3988] | – | 0.0020 |
| ours | non-mutual | 0.02042 [0.01718, 0.02357] | 0.6812 [0.6354, 0.7253] | 0.9832 | 0.0020 |
| ours | mutual | 0.06294 [0.05744, 0.06826] | 0.4143 [0.3708, 0.4559] | 0.9061 | 0.0020 |
| ours | pooled | 0.04516 [0.04177, 0.04867] | 0.4944 [0.4611, 0.5264] | 0.9336 | 0.0020 |
| ours | joint | 0.2148 [0.1969, 0.2338] | 0.4535 [0.4127, 0.4939] | – | 0.0020 |

**Ours lower Brier than both baselines on every branch, and beating the MLP.** Met on every branch and on the joint. The gaps to the MLP are 0.0014 (non-mutual), 0.0050 (mutual), 0.0035 (pooled) and 0.0336 (joint).

**BSS clearly positive, CI excluding 0.** Met for both learned models everywhere; the lowest lower bound is 0.3380 (MLP, mutual). As the context says, the size matters more than the CI: 0.41–0.68 for Ours is large.

**AUROC well above 0.5, and above the MLP.** Met: Ours 0.9832 / 0.9061 / 0.9336 against the MLP's 0.9729 / 0.8931 / 0.9300.

**Signs of a bad model.**
- No BSS CI straddles 0.
- The MLP does not match or beat Ours on any branch on Brier, BSS or AUROC. Its BSS CIs overlap Ours' on non-mutual, mutual and pooled, though, and are separate only on the joint (MLP upper 0.3988, Ours lower 0.4127).
- Both models are weaker on mutual than non-mutual (Ours BSS 0.4143 vs 0.6812, MLP 0.3679 vs 0.6601). The MLP has the same drop, so the mutual branch is harder for any model, not just a weakness of the pair model.

**Constant baseline.** BSS is 0 with CI [0, 0] and AUROC 0.5 within each branch, both by construction. Pooled AUROC is 0.5726: as the context says, it only separates the two branches. Its training rates (0.9245 non-mutual, marginal 0.8833 mutual) are close to the test rates (0.9313, 0.8776), so its reliability terms are tiny (4.6e-05 and 3.3e-05) and the MC null does not reject it on any cell (smallest p 0.0839, non-mutual, z −1.69). The context expected a small p wherever the rates differ; the differences here are too small for this sample size to detect.

**Mutual branch and the joint.** The context expected the per-target mutual columns to understate the pair model's benefit, and the joint to show it. They do: the Ours − MLP gap is 0.0050 per target on mutual and 0.0336 on the joint, and the joint is the only place the BSS CIs separate. The constant's joint BSS reference is the training pair-outcome frequencies, which already contain the average coupling. The MLP's joint BSS (0.3680) is almost exactly its per-target mutual BSS (0.3679), so its independent product gains nothing on the joint against that reference.

**MC null.** From `tables/mc_null.csv`:

| model | branch | excess | null sd | z | p |
|---|---|---|---|---|---|
| constant | non-mutual | −0.005765 | 0.00341 | −1.69 | 0.0839 |
| constant | mutual | +0.004393 | 0.00299 | +1.47 | 0.1459 |
| constant | pooled | +0.000145 | 0.00224 | +0.06 | 0.9830 |
| constant | joint | +0.01570 | 0.00984 | +1.60 | 0.1139 |
| mlp | non-mutual | −0.002184 | 0.00173 | −1.26 | 0.2118 |
| mlp | mutual | +0.008095 | 0.00200 | +4.05 | 0.0020 (floor) |
| mlp | pooled | +0.003796 | 0.00140 | +2.72 | 0.0080 |
| mlp | joint | +0.03390 | 0.00675 | +5.02 | 0.0020 (floor) |
| ours | non-mutual | −0.006147 | 0.00192 | −3.21 | 0.0020 (floor) |
| ours | mutual | +0.01322 | 0.00189 | +7.01 | 0.0020 (floor) |
| ours | pooled | +0.005121 | 0.00132 | +3.88 | 0.0020 (floor) |
| ours | joint | +0.04975 | 0.00633 | +7.86 | 0.0020 (floor) |

- **Ours** is underconfident on non-mutual and overconfident on mutual and the joint. The two branch errors no longer cancel on pooled (z 3.88), because the non-mutual error is about half the mutual one.
- **The MLP** passes on non-mutual (p 0.2118) and fails on mutual and the joint, both overconfident. Its joint null tests calibration and independence together, so this rejects "two independent targets at the MLP's marginals" as the source of the pair outcomes.

### Effect size vs significance

Six cells are at the two-sided floor 2/1001 = 0.0020 (computed notes): MLP mutual and joint, and Ours non-mutual, mutual, pooled and joint. For those, z and the excess carry the comparison.

- **Ours, mutual and joint.** Excess +0.01322 per target (7 null sds) and +0.04975 on the joint (23% of the observed 0.2148). The mutual excess is about 2.6 times the Ours − MLP Brier gap on mutual (0.0050), and about 30% of the constant → Ours gain on mutual (0.1075 − 0.0629 = 0.0445). That is large enough to matter for a simulator that samples from these probabilities.
- **Ours, non-mutual.** Excess −0.006147 (z −3.21): about 14% of the constant → Ours gain there (0.0436). Real, but half the size of the mutual error.
- **MLP, mutual.** Excess +0.008095 (z 4.05), smaller than Ours' +0.01322. So on mutual the MLP is less miscalibrated but has less resolution (Murphy resolution 0.03692 vs 0.0441), which is why its Brier is still higher.
- **MLP, pooled: p 0.0080, z 2.72.** It would not survive a Bonferroni correction over the 12 cells (0.05 / 12 ≈ 0.0042). It follows from the mutual rejection.
- **Constant.** Nothing is rejected, and its largest |z| is 1.69. Its rates are close enough to the test rates that its Brier is essentially its uncertainty term on every branch.
- **Brier CIs.** The per-target Ours − MLP gaps on non-mutual (0.0014) and pooled (0.0035) are smaller than the CI widths (about 0.006–0.007), so on Brier alone they would not settle the ranking. The joint gap (0.0336) is larger than either CI's half-width.

### Change since last run

This is a rerun after retraining every model with `scripts.train`, against the previous run `2026-12-19_232658_9ea1730-dirty`. The context expected every number to match, exactly or to within about 1e-4 of fit noise.

- **Every headline number is unchanged** (change 0 on all 264 rows of the brief's change table), and `results.json` is identical to the previous run's at full precision (compared outside this record).
- **Why the hashes changed but the numbers didn't.** The MLP and constant files are byte-identical to the previous ones. The full classifier's file has a new sha256 (`3f6b34ab…` against `42dae818…`), but both of its boosters are identical tree for tree; the new pickle only adds a `drop_features` attribute (see `data.md`).
- **So this run measures no nondeterminism** in the retrain or the test: the same code, data and seeds gave the same models and the same scores. The fit noise the context allowed for (column order from a `set` in `load_class`) did not show up this time.

The text of Against expectation and Effect size vs significance above is carried over from the previous run's signed-off analysis, with record references updated. Because this run's `results.json` and tables are identical to that run's, every number quoted there is also this run's number.

### Concerns and anomalies

- **Nearest-neighbour encoding (for the run details and appendix only, not the current write-up).**
  - **The agreed design** fills a missing nearest neighbour with extreme values, so isolated targets (single-target drops) are treated as the most separated.
  - **The original tests used mean values, which was incorrect.** `load_raw()` turned NaN into null before that fill ran, so the old cache stored nulls. The MLP filled them with the training mean plus a missing-value flag; the full classifier learned its own handling of missing values.
  - **The MLP performed better with the mean and flags** (previous run: mutual Brier 0.06246, joint 0.2240, MC null passing everywhere) than with the agreed encoding here (0.06791, 0.2484, rejected on mutual and joint). But mean imputation with a flag is not the agreed design and isn't physically consistent: it places an isolated target at an average neighbour separation and makes isolation a separate category instead of the limit of large separation.
  - **The agreed encoding settles it.** These are the numbers to report. Exploring the other direction is future work, not now.
- **Ours' pair model is its largest error.** Mutual overconfidence (z 7.01) and joint overconfidence (z 7.86) are unchanged from every earlier run and now drive the pooled rejection.
- **The MLP's ranking depends on the encoding.** Under the agreed encoding it trails Ours everywhere. The paper should say which encoding the MLP used.
- **Murphy decomposition:** the reconstruction gap is at most 4.03e-03 (computed notes), so the reliability and resolution terms are rough guides.
- **Run from a working tree with uncommitted changes,** but only retrained model files, manifests and record pointers (`spec.json` environment.git). The code is commit `42134dc`.
- **The manifests don't record model-file hashes**, so the context's check of spec hashes against the manifests couldn't be done as written. `data.md` checks them against the files on disk instead; all match.

### Next steps

1. **Address the pair model's mutual overconfidence.** For example, fit a temperature on the full classifier's early-stopping pairs and rerun this test. Success would be the mutual excess (+0.01322) and joint excess (+0.04975) moving inside their null ranges without losing the joint BSS lead.
2. **Add a paired Ours − MLP bootstrap CI** for the Brier difference on each branch and the joint, from the resamples `score_models` already draws, to settle the non-mutual and pooled gaps that sit inside the individual CIs.
3. **Future work, not now:** encodings or input transforms that suit the MLP (e.g. `log1p` on the separations), and several MLP seeds to put a spread on its mutual Brier.

### Review notes

_Reviewer notes go here._
