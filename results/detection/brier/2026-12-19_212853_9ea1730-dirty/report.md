# detection / brier : 2026-12-19_212853_9ea1730-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-19T21:25:27 | 2026-12-19T21:27:10 |
| Data and split | written | claude-opus-5-5 | 2026-12-19T21:33:12 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-19T21:33:12 | 2026-12-19T22:34:07 |

| key | value |
|---|---|
| created | 2026-12-19T21:28:53 |
| previous run | 2026-12-19_210455_9ea1730-dirty |
| exact rerun of | – |

**Computed notes**

- MC null Brier p value at its floor 2/(1000 + 1) = 0.0020 for: constant non_mutual brier, constant mutual brier, constant mutual brier_joint, full classifier non_mutual brier, full classifier mutual brier, full classifier mutual brier_joint.
- 'constant' is the BSS reference, so its bss is 0 with CI [0, 0] by construction.
- constant predicts 0.9013 for every target, so its AUROC is 0.5 on every branch. Test detection rate: non_mutual 0.9313, mutual 0.8776, pooled 0.9000.
- Murphy rel - res + unc differs from the Brier score by at most 4.04e-03 (within bin variance dropped, 15 equal mass bins).
- Run from a working tree with uncommitted changes (spec.json environment.git lists the changed files).

## 1. Context

### What

This test scores how good the detection model's per-target probabilities P(detected) are on held-out scenes, using proper scoring rules. It compares three models: the constant baseline B1, the MLP baseline B4, and the production `FullClassifier` ("Ours"). The models are scored separately on each branch of the abstraction. **Non-mutual** targets are predicted by the independent LightGBM classifier. **Mutual** nearest-neighbour pairs are predicted by the 4-class pair classifier, whose joint is collapsed to per-target marginals. **Pooled** combines both. The test reports:

- the Brier score with a scene-bootstrap 95% CI
- the Brier skill score (BSS) against the constant baseline
- AUROC
- a two-sided Monte Carlo null p-value for each Brier score, testing whether the model's probabilities are consistent with the outcomes if the model were the truth
- a Murphy decomposition (reliability / resolution / uncertainty) and a noise floor, kept as extra columns

This is Table I, top half. It matters for the simulator because the detection probabilities are what the abstraction samples from. A model with low Brier and high AUROC on held-out scenes produces detect/miss patterns that follow the real link-level (ISAC) outcomes target by target. A model that does well only on pooled numbers could still be wrong on one branch.

### How

`scripts/detection_testing.py` sets things up and calls `score_models(full_classifier, inf_df, y_val, models, n_bins = 15, n_boot = 1000, ref = "constant")` from `src/evaluation/suites/detection_tests.py`. `run_brier` in the script also runs the MC null below, then saves everything as one record, and the script writes the loose `brier_scores.csv`. ECE has its own record, `detection/ece_mc_null` (`--tests ece`), and so does C2ST (`--tests c2st`, not yet recorded). Neither is part of this record.

1. **Data and split.** `load_class()` reads `data/feature_cache/full_class_features.csv`, with one row per target. `group_split(..., test_size = 0.2, random_state = 42)` is a `GroupShuffleSplit` grouped by scene, i.e. a polars hash of the struct (`scenario_id`, `drop_id`). The 80% side is where every model was trained; none of it is used at evaluation time. Every metric is computed on the 20% side (`inf_df`, `y_val`). The paper states 9,914 test targets: 4,146 non-mutual targets and 2,884 mutual pairs (5,768 mutual targets). The run's `spec.json` must confirm these counts.
2. **Models** (`cached_models`). Each model is put in `(indep_preds, pair_preds)` form:
   - **constant** (B1): a `ConstantClassifier` loaded from `src/evaluation/baselines/models/constant.joblib`. It predicts one detection rate, the mean of `detected` over all training targets (both branches pooled), for every target. Its Gaussian error model is not used by this test. `to_branch_preds` maps the rate onto branches. The pair joint is the product of the two marginals, i.e. pairs are assumed independent.
   - **mlp** (B4): an `MLP` loaded from `src/evaluation/baselines/models/MLP.joblib`. It wraps a sklearn `MLPClassifier`: (64, 64), tanh, impute + scale, `IndepFeature` columns only. Its per-target P(detected) is mapped onto branches by `to_branch_preds`. The pair joint is again the product of the two marginals.
   - **full classifier**: `FullClassifier.load("models/full_classifier.joblib").predict_proba(inf_df)`. This gives independent-classifier probabilities for non-mutual targets and a 4-class joint for mutual pairs.
3. **Branch assignment.** Mutual targets are those whose group over (`scenario_id`, `drop_id`, `nn_norm_range_sep`) has size 2 (`indep_mutual_split`). `branch_codes` pushes integer codes through `FullClassifier.reassemble` so that each target row maps to either the non-mutual branch or a (pair index, slot a/b). `build_eval` uses this mapping to get the per-target marginal `p_point` (`marginal_preds`), the labels, the mutual mask, the per-target scene id and the per-pair one-hot of the 4-class outcome.
4. **Metrics per branch** (`branch_metrics`, on the per-target marginals):
   - Brier = mean (p − y)².
   - `murphy_decomp` uses 15 equal-mass bins on sorted p, with tied predictions forced into one bin, and reports reliability, resolution and uncertainty o(1 − o). rel − res + unc only approximates Brier because within-bin variance is dropped.
   - `auroc` uses `roc_auc_score` and returns NaN if only one class is present.
   - noise floor = mean p(1 − p), the expected Brier if the model were the true data-generating process.
   - On the mutual branch only, it also computes the 4-class joint Brier (`brier_multiclass`, summed over outcomes and averaged over pairs) and its noise floor 1 − Σp².
5. **Scene bootstrap** (`scene_bootstrap`). There are 1000 resamples of whole scenes with replacement, `default_rng(42)`. All rows and pairs of a chosen scene are included, so within-scene correlation is respected. The CI is the 2.5% / 97.5% `nanquantile` of the resampled metric. Every model uses the same seed, so resample i picks the same scenes for every model.
6. **BSS** = 1 − BS_model / BS_B1, computed per branch and for the pair joint (`SKILL_KEYS`). Its CI comes from the paired resamples: each resample's ratio uses the same scenes for model and reference. So the CI reflects the model-vs-reference difference, not each model's own scene noise.

7. **MC null Brier** (`brier_null_models` → `mc_null_brier_branches`, run inside `run_brier` in the script).
   - The null hypothesis is that the model is the true data-generating process. Each of the `N_NULL_SIMS = 1000` simulations draws a full label set from the model's own samplers (`FullClassifier.sample` + `reassemble`, `default_rng(42)`): Bernoulli draws for non-mutual targets and 4-class categorical draws for pairs. For the two baselines, the pair draws come from their independent product.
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

**Constant baseline.** It is the reference, so its BSS is exactly 0 with CI [0, 0] by construction. It gives every target the same probability, so its AUROC is exactly 0.5 on every branch. Its Brier on a branch equals that branch's uncertainty term only if the branch's detection rate happens to equal B1's pooled training rate. If the branches have different rates, B1 is miscalibrated on each of them by the gap.

**Comparing branches.** Raw Brier is not comparable across branches, because it depends on each branch's base rate through the uncertainty term. Compare branches with BSS, and look at the Murphy reliability (calibration) and resolution (sharpness) terms. A well-calibrated model has Brier close to its noise floor and a small reliability term. If Brier sits well away from the noise floor while the model's resolution is decent, look at calibration, which the MC null (step 7) and the `detection/ece_mc_null` test examine directly.

**Mutual branch.** The per-target marginal Brier on the mutual branch cannot see whether the joint is modelled correctly. The MLP's independence assumption can only be penalised by the joint Brier / `bss_joint`. So on the per-target columns, expect the MLP-vs-Ours gap on the mutual branch to understate the benefit of the pair model. The joint columns are where coupling should show.

**Significance.** With thousands of targets, bootstrap CIs on BSS will likely exclude 0 for any model with real skill, so a CI excluding 0 is not by itself impressive. The reader should look at the size of the BSS (and the AUROC gap between Ours and the MLP) and judge whether it is large enough to matter for the simulator.

**MC null p-values.** The null asks a different question from BSS: not "is the model better than the constant?" but "could these outcomes have come from the model itself?"
- A well-calibrated model gives a p-value that is not small, and an excess near 0 on every branch. A miscalibrated model gives a small p-value.
- The sign of the excess says which way the miscalibration goes: positive means overconfident, negative means underconfident.
- **Constant:** expect a small p wherever a branch's detection rate differs from B1's pooled rate, even though a constant cannot be over- or underconfident in the usual sense.
- **Sample size:** with 4–6 thousand targets per branch, the null sd is small. Even a modest miscalibration will push p to its floor of 0.0020, so a p at the floor on several cells is expected and not alarming in itself.
- **Effect size to read:** the excess, in Brier units, compared against the gaps between models (e.g. Ours vs MLP) and against the constant → learned gain. Use z to compare cells, not p, once p is at its floor.

### Caveats

- **Split reproducibility and leakage.** The held-out set is rebuilt at evaluation time by hashing (`scenario_id`, `drop_id`) with polars and running `GroupShuffleSplit`. Polars does not guarantee the same hash values across versions. If the polars version or the feature cache differs from training time, the "test" scenes can change and overlap the scenes the model was trained on. `models/train_manifest.json` records the polars version and the feature-file sha256 used for training. `data.md` should confirm the run matches both.
- **MLP provenance.** `MLP.joblib` was refit on 2026-12-19, after the current `full_classifier.joblib`, with the recipe in the `__main__` block of `detection_tests.py`. Labels come from `baseline_labels(y, t)`. An inner group split of the training side (same `test_size = 0.2`, `random_state = 42`) leaves 32,198 of the 40,085 training rows for the fit. The other 7,887 are passed in as `X_val` but not used, because `MLP.fit` ignores them. sklearn's early stopping uses its own random, ungrouped 10% of the fit rows. That only affects when training stops, not the evaluation data. Check the file's sha256 in `spec.json` against this refit.
- **BSS against a single pooled rate is a weak reference.** B1 does not know which branch a target is on. If the non-mutual and mutual detection rates differ, part of Ours' (and the MLP's) BSS is credit for knowing the branch rate, before any features help. Likewise the joint BSS is measured against an independent product at B1's rate, so it mixes up "knows the pair outcome frequencies" with "models the coupling". Comparing Ours with the MLP, which shares B1's independence assumption for pairs, isolates the coupling better than BSS alone. The unused `constant_preds` (per-branch rates and pair-class frequencies) would be the stricter reference.
- **B1 was fit on all training drops** (fit + early-stopping parts). The full classifier fits only on the fit part. This makes no practical difference to a rate estimate, but it is not perfectly symmetric. `constant.joblib` predates the current `full_classifier.joblib`; check its sha256 in `spec.json`.
- **Murphy decomposition is approximate.** It uses 15 equal-mass bins and drops within-bin variance, so rel − res + unc ≈ Brier, not equal to it.
- **MC null assumptions.** The null assumes targets are independent given their probabilities (pairs independent of each other). Real outcomes may be correlated within a drop beyond what the pair model captures, which would make the null too narrow and the p-values too small. The p floor is 2/1001 ≈ 0.0020, and the observed value is a single number, not resampled, so the p-value says nothing about scene-to-scene variation. For the baselines, the joint null samples from their independent product, so their joint p-value tests calibration *and* independence together.
- **Bootstrap.** These are percentile CIs from 1000 resamples. Their width depends on the number of test scenes, not the number of targets. A resample in which a branch has only one class gives an AUROC of NaN, and `nanquantile` silently skips it. BSS is a ratio and would be unstable only if the constant baseline's Brier were near 0, i.e. a branch with a base rate near 0 or 1.
- **The per-target mutual metrics ignore the joint** (see Expectation). The 4-class joint columns are computed but Table I's top half may not show them.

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
| timestamp | 2026-12-19T21:28:53 |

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

There are no folds inside the test. The resampling is the scene bootstrap (CIs) and the MC null simulation (p-values).

#### Groups and seeds

- **Split groups:** a polars hash of the struct (`scenario_id`, `drop_id`), so whole drops go to one side. This run used polars 1.44.1, the same version recorded in `models/train_manifest.json` for training. So the hash and the split are the ones the models were trained against.
- **Split seed:** `random_state = 42`.
- **Bootstrap:** 1000 resamples of whole drops, with the same hashed (`scenario_id`, `drop_id`) groups. `default_rng(42)` (`settings.bootstrap_seed`). The same seed is used for every model, so resample i picks the same drops for each, which is what makes the BSS CIs paired. CIs are the 2.5% / 97.5% percentiles (`alpha = 0.05`).
- **Model training seeds** (recorded in the model params): LightGBM `seed = 42` for both full-classifier parts, `deterministic = true`, on CPU. The MLP's `random_state = 42`.
- **MC null Brier:** 1000 simulated label sets drawn from each model's own samplers, `default_rng(42)` (`settings.null_seed`). The draws are not grouped; each target is drawn independently given its probability, and each pair from its 4-class joint.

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
- **The bootstrap resamples drops, not scenarios.** There are only 5 scenarios, all present on both sides, so the CIs describe drop-to-drop variation within these five scenarios.
- **The run came from a working tree with uncommitted changes.** The changes are this session's edits to `scripts/detection_testing.py`, `scripts/pd_vs_distance.py`, `detection_classes.py` and `detection_tests.py`, plus the `MDN.joblib` → `MLP.joblib` replacement. `spec.json` lists them and records `changed_sha256`.
- **B1 predates both other models.** `constant.joblib` is older than the full classifier and the MLP. As a single training mean, its value doesn't depend on when it was fit.

#### Review notes

_Reviewer notes go here._

## 3. Results

### Headline numbers

| model | branch | brier | brier_lo | brier_hi | reliability | reliability_lo | reliability_hi | resolution | resolution_lo | resolution_hi | uncertainty | uncertainty_lo | uncertainty_hi | auroc | auroc_lo | auroc_hi | noise_floor | noise_floor_lo | noise_floor_hi | brier_joint | brier_joint_lo | brier_joint_hi | noise_floor_joint | noise_floor_joint_lo | noise_floor_joint_hi | bss | bss_lo | bss_hi | bss_joint | bss_joint_lo | bss_joint_hi | brier_null_mean | brier_excess | brier_z | brier_p_value | brier_joint_null_mean | brier_joint_excess | brier_joint_z | brier_joint_p_value |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| constant | non_mutual | 0.06491 | 0.05884 | 0.07102 | 0.0008955 | 0.0004978 | 0.001405 | 0 | 0 | 0 | 0.06402 | 0.05744 | 0.07052 | 0.5 | 0.5 | 0.5 | 0.08893 | 0.08893 | 0.08893 | – | – | – | – | – | – | 0 | 0 | 0 | – | – | – | 0.08898 | -0.02407 | -6.348 | 0.001998 | – | – | – | – |
| constant | mutual | 0.108 | 0.1015 | 0.1146 | 0.0005633 | 0.000244 | 0.001019 | 0 | 0 | 0 | 0.1074 | 0.1012 | 0.1135 | 0.5 | 0.5 | 0.5 | 0.08893 | 0.08893 | 0.08893 | 0.3968 | 0.3746 | 0.4188 | 0.3241 | 0.3241 | 0.3241 | 0 | 0 | 0 | 0 | 0 | 0 | 0.08884 | 0.01914 | 6.275 | 0.001998 | 0.3238 | 0.07305 | 7.159 | 0.001998 |
| constant | pooled | 0.08997 | 0.0853 | 0.0944 | 1.675e-06 | 9.905e-09 | 4.761e-05 | 0 | 0 | 0 | 0.08997 | 0.08528 | 0.09435 | 0.5 | 0.5 | 0.5 | 0.08893 | 0.08893 | 0.08893 | – | – | – | – | – | – | 0 | 0 | 0 | – | – | – | 0.0889 | 0.001067 | 0.4541 | 0.6553 | – | – | – | – |
| mlp | non_mutual | 0.02186 | 0.01828 | 0.02507 | 0.000225 | 7.625e-05 | 0.0006938 | 0.03902 | 0.03194 | 0.04586 | 0.06402 | 0.05744 | 0.07052 | 0.9757 | 0.9672 | 0.9837 | 0.02203 | 0.02067 | 0.02348 | – | – | – | – | – | – | 0.6632 | 0.6164 | 0.7084 | – | – | – | 0.0219 | -3.831e-05 | -0.0227 | 0.993 | – | – | – | – |
| mlp | mutual | 0.06246 | 0.05791 | 0.06703 | 0.0002832 | 0.0001551 | 0.0008968 | 0.04374 | 0.03949 | 0.04805 | 0.1074 | 0.1012 | 0.1135 | 0.9162 | 0.906 | 0.9259 | 0.06287 | 0.06021 | 0.06553 | 0.224 | 0.2087 | 0.2401 | 0.2209 | 0.2123 | 0.2297 | 0.4215 | 0.3915 | 0.4511 | 0.4356 | 0.4069 | 0.4633 | 0.06282 | -0.0003623 | -0.1884 | 0.8951 | 0.2207 | 0.003281 | 0.5026 | 0.6274 |
| mlp | pooled | 0.04548 | 0.04245 | 0.04846 | 8.092e-05 | 4.248e-05 | 0.0003351 | 0.04258 | 0.03874 | 0.04686 | 0.08997 | 0.08528 | 0.09435 | 0.9436 | 0.9368 | 0.9499 | 0.04579 | 0.04401 | 0.04753 | – | – | – | – | – | – | 0.4945 | 0.468 | 0.521 | – | – | – | 0.04571 | -0.0002268 | -0.1701 | 0.8651 | – | – | – | – |
| full classifier | non_mutual | 0.02096 | 0.01774 | 0.02403 | 0.0004566 | 0.000243 | 0.001012 | 0.03947 | 0.03211 | 0.04777 | 0.06402 | 0.05744 | 0.07052 | 0.9838 | 0.9793 | 0.9882 | 0.03225 | 0.03087 | 0.03366 | – | – | – | – | – | – | 0.6771 | 0.6339 | 0.7207 | – | – | – | 0.03226 | -0.01129 | -5.218 | 0.001998 | – | – | – | – |
| full classifier | mutual | 0.06294 | 0.05744 | 0.06826 | 0.0003598 | 0.0001861 | 0.0009949 | 0.0441 | 0.03918 | 0.04982 | 0.1074 | 0.1012 | 0.1135 | 0.9061 | 0.8921 | 0.9192 | 0.04976 | 0.04748 | 0.05217 | 0.2148 | 0.1969 | 0.2338 | 0.1652 | 0.1582 | 0.1725 | 0.4172 | 0.3737 | 0.4587 | 0.4587 | 0.4173 | 0.4993 | 0.04972 | 0.01322 | 7.009 | 0.001998 | 0.165 | 0.04975 | 7.861 | 0.001998 |
| full classifier | pooled | 0.04538 | 0.04197 | 0.0489 | 8.136e-05 | 6.393e-05 | 0.0003289 | 0.04329 | 0.03935 | 0.04717 | 0.08997 | 0.08528 | 0.09435 | 0.9287 | 0.9174 | 0.9393 | 0.04244 | 0.04094 | 0.04396 | – | – | – | – | – | – | 0.4956 | 0.4627 | 0.5272 | – | – | – | 0.04241 | 0.002969 | 2.128 | 0.03996 | – | – | – | – |

### Tables

CSV files are kept locally and not committed.

- [scores](tables/scores.csv) : 72 rows
- [mc_null](tables/mc_null.csv) : 12 rows
- [table_1](tables/table_1.csv) : 9 rows

## 4. Analysis (agent)

### Summary

The Brier, BSS and AUROC results are identical to the previous run. Both learned models beat the constant baseline by a wide margin. The full classifier and the MLP are tied on per-target Brier, and the MLP has the higher AUROC on mutual and pooled. The new MC null shows that the MLP's probabilities are fully consistent with the outcomes on every branch, including the pair joint (p 0.63–0.99, |z| ≤ 0.50). The full classifier is rejected at the p floor on non-mutual (underconfident, z −5.22), mutual (overconfident, z +7.01) and the pair joint (overconfident, z +7.86).

### Against expectation

Table I (`tables/table_1.csv`; Brier, BSS and AUROC as in the previous run):

| model | branch | Brier [95% CI] | BSS [95% CI] | AUROC | Brier null p |
|---|---|---|---|---|---|
| constant | non-mutual | 0.06491 [0.05884, 0.07102] | 0 | 0.5 | 0.0020 |
| constant | mutual | 0.1080 [0.1015, 0.1146] | 0 | 0.5 | 0.0020 |
| constant | pooled | 0.08997 [0.08530, 0.09440] | 0 | 0.5 | 0.6553 |
| mlp | non-mutual | 0.02186 [0.01828, 0.02507] | 0.6632 [0.6164, 0.7084] | 0.9757 | 0.9930 |
| mlp | mutual | 0.06246 [0.05791, 0.06703] | 0.4215 [0.3915, 0.4511] | 0.9162 | 0.8951 |
| mlp | pooled | 0.04548 [0.04245, 0.04846] | 0.4945 [0.4680, 0.5210] | 0.9436 | 0.8651 |
| ours | non-mutual | 0.02096 [0.01774, 0.02403] | 0.6771 [0.6339, 0.7207] | 0.9838 | 0.0020 |
| ours | mutual | 0.06294 [0.05744, 0.06826] | 0.4172 [0.3737, 0.4587] | 0.9061 | 0.0020 |
| ours | pooled | 0.04538 [0.04197, 0.04890] | 0.4956 [0.4627, 0.5272] | 0.9287 | 0.0400 |

**Ours lower Brier than both baselines on every branch.** Met against the constant baseline. Not met against the MLP:

| branch | Ours | MLP | lower |
|---|---|---|---|
| non-mutual | 0.02096 | 0.02186 | Ours |
| mutual | 0.06294 | 0.06246 | MLP |
| pooled | 0.04538 | 0.04548 | about equal |

**BSS clearly positive, CI excluding 0.** Met on every branch for both learned models. The lowest lower bound is 0.3737 (Ours, mutual). As the context warns, the size (0.42–0.68) is what matters, and it is large.

**AUROC well above 0.5.** Met: Ours scores 0.9838, 0.9061 and 0.9287. But the MLP is higher on mutual (0.9162) and pooled (0.9436). The context named "the MLP matching or beating Ours on a branch" as a sign of a bad model; that sign is present.

**A branch where Ours is much worse.** BSS on mutual is lower than on non-mutual for both models: Ours 0.4172 vs 0.6771, MLP 0.4215 vs 0.6632. The MLP shares the drop, so the mutual branch is harder for any model, not just a weakness of the pair model.

**Constant baseline.** BSS is 0 with CI [0, 0], and AUROC is 0.5 on every branch, both by construction. Its single rate is 0.9013 against branch rates of 0.9313 (non-mutual) and 0.8776 (mutual). The MC null rejects it on both branches:
- non-mutual: excess −0.02407, z −6.35
- mutual: excess +0.01914, z +6.28
- pooled: not rejected, p 0.6553, z 0.45, because the pooled test rate 0.9000 almost equals B1's rate. This matches the context's expectation.

**MC null: a well-calibrated model has excess near 0 and a p that is not small.** Excess is observed Brier − null mean, from `tables/mc_null.csv`:

| model | branch | excess | null sd | z | p |
|---|---|---|---|---|---|
| mlp | non-mutual | −0.0000383 | 0.00169 | −0.02 | 0.9930 |
| mlp | mutual | −0.000362 | 0.00192 | −0.19 | 0.8951 |
| mlp | pooled | −0.000227 | 0.00133 | −0.17 | 0.8651 |
| mlp | joint | +0.00328 | 0.00653 | +0.50 | 0.6274 |
| ours | non-mutual | −0.01129 | 0.00216 | −5.22 | 0.0020 (floor) |
| ours | mutual | +0.01322 | 0.00189 | +7.01 | 0.0020 (floor) |
| ours | pooled | +0.00297 | 0.00139 | +2.13 | 0.0400 |
| ours | joint | +0.04975 | 0.00633 | +7.86 | 0.0020 (floor) |

The MLP meets the expectation on every row. Ours fails it, in the direction the noise-floor gaps in the previous run suggested:
- **Underconfident on non-mutual.** The observed Brier is below anything the null produced: 0.02096 against a null 2.5–97.5% range of [0.02817, 0.03665].
- **Overconfident on mutual,** and most strongly in the pair joint: 0.2148 against [0.1536, 0.1778].
- **Pooled hides it.** The two errors partly cancel there, to z 2.13. This matches the context's warning that pooled numbers can hide branch-level problems.

**Mutual joint (where coupling should show).** Ours has joint Brier 0.2148 against the MLP's 0.2240, a 0.0092 advantage. But the MLP's joint, which assumes independence, is *not* rejected by the null (p 0.6274, z 0.50). For the baselines, the context notes that the joint null tests calibration and independence together. So at this sample size, the observed pair outcomes are consistent with two independent targets at the MLP's marginals. Meanwhile, the full classifier's joint is strongly overconfident.

### Effect size vs significance

Six cells are at the two-sided floor 2/1001 = 0.0020 (computed notes): Constant non-mutual, mutual and joint, and Ours non-mutual, mutual and joint. For cells at the floor, compare z and the excess instead of p.

- **Ours.** The excess is about 0.011–0.013 Brier per target on each branch, i.e. 5–7 null sds. That is more than ten times the per-target Brier gap between Ours and the MLP (under 0.001). Read against the constant → learned gain of about 0.044 (pooled), Ours' branch-level miscalibration is roughly a quarter to a third of that gain. That is large enough to matter for a simulator that samples from these probabilities. On the joint, the excess of 0.0497 is 23% of the observed 0.2148.
- **MLP.** No cell is anywhere near significant: the smallest p is 0.6274, and the largest |excess| is 0.00328 on the joint, within one null sd.
- **Constant.** It rejects only where its rate differs from the branch rate, as expected. This says nothing new about the learned models.
- **Why so many rejections.** These p-values are driven by a real, branch-specific miscalibration of Ours, not just sample size. The MLP, on the same targets and sample size, passes every cell. For the learned models, the null sd is 0.0013–0.0022 per branch. A miscalibration of roughly 0.004–0.007 Brier per target, beyond essentially all 1000 null draws, would reach the floor. Ours' is about two to three times that.
- **Pooled, Ours: p 0.0400, z 2.13.** It would not survive a correction across the 12 cells (e.g. Bonferroni at 0.05/12 ≈ 0.0042). It is the cancelling of the two branch errors, not a separate finding.
- **The bootstrap CIs are unchanged** and keep their earlier reading. The Ours-vs-MLP per-target Brier gaps (≤ 0.0009) are far too small to matter, and the AUROC gaps (0.010 mutual, 0.015 pooled) favour the MLP.

### Change since last run

The previous run is `2026-12-19_210455_9ea1730-dirty`. This is not an exact rerun, because the settings gained the MC null.

- **Carried-over numbers:** all 216 numbers carried over (Brier, Murphy terms, AUROC, noise floors, BSS, with their CIs) are identical, change 0 in the brief's change table. The models, data, split and bootstrap seed are unchanged, so this shows the bootstrap is deterministic. The code change between the runs did not move any existing number.
- **The 48 null numbers are new** (null mean, excess, z, p for 12 cells), with nothing to compare against.

### Concerns and anomalies

- **The baseline matches or beats the model** on per-target Brier (mutual) and AUROC (mutual, pooled). Now it also beats the model on calibration: the MLP passes every null cell, and Ours fails three at the floor.
- **The pair model's joint is the worst-calibrated quantity in the table** (z +7.86). An independent product at the MLP's marginals is consistent with the data. This is a direct challenge to the case for the pair model, at least as currently fitted.
  - Caveat: the null assumes targets are independent given their probabilities. If drops carry correlation that the pair model does not capture, every null would be too narrow. But the MLP's joint null was not too narrow for the MLP itself.
- **Murphy decomposition:** the computed note now reports the reconstruction gap, at most 4.04e-03. That matches the gap I worked out by hand in the previous analysis, so the decomposition terms remain rough guides only.
- **This run came from a working tree with uncommitted changes.** `spec.json` lists the changed files and `changed_sha256`.

### Next steps

1. **Check whether the pair model is worth keeping.** Its joint is overconfident, while the independent MLP passes the joint null. Score one more candidate, the full classifier's own marginals combined as an independent product (no coupling), with this same test. If it matches or beats the pair model's joint Brier, the coupling isn't earning its place.
2. **Recalibrate each branch separately** (e.g. temperature or Platt scaling fit on the early-stopping split) and rerun this test. Success would be the non-mutual excess (−0.0113) and mutual excess (+0.0132) moving inside the null range, and the joint z falling from 7.86.
3. **Revisit the independent classifier's early stopping** (best_iteration 75 at learning rate 0.03, stopping on either of `auc` / `average_precision`). This is a likely cause of the non-mutual underconfidence. Retrain with a logloss stopping metric and check the non-mutual z.
4. **Add a paired Ours − MLP bootstrap CI** for the Brier difference (per branch and joint), from the resamples `score_models` already draws, to settle the 0.0092 joint gap and the AUROC gaps.
5. **Check whether the pair model's overconfidence comes from particular drops.** Look at the 4-class joint by class (neither / only a / only b / both), comparing predicted class frequencies with observed ones on the test pairs. That shows which outcomes the pair model is overconfident about.
