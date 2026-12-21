# detection / brier : 2026-12-19_210455_9ea1730-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-19T21:01:10 | 2026-12-19T21:03:00 |
| Data and split | written | claude-opus-5-5 | 2026-12-19T21:07:20 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-19T21:07:20 | 2026-12-19T21:16:22 |

| key | value |
|---|---|
| created | 2026-12-19T21:04:55 |
| previous run | – |
| exact rerun of | – |

**Computed notes**

- 'constant' is the BSS reference, so its bss is 0 with CI [0, 0] by construction.
- constant predicts 0.9013 for every target, so its AUROC is 0.5 on every branch. Test detection rate: non_mutual 0.9313, mutual 0.8776, pooled 0.9000.
- Run from a working tree with uncommitted changes (spec.json environment.git lists the changed files).

## 1. Context

### What

This test scores how good the detection model's per-target probabilities P(detected) are on held-out scenes, using proper scoring rules. It compares three models: the constant baseline B1, the MLP baseline B4, and the production `FullClassifier` ("Ours"). The models are scored separately on each branch of the abstraction. **Non-mutual** targets are predicted by the independent LightGBM classifier. **Mutual** nearest-neighbour pairs are predicted by the 4-class pair classifier, whose joint is collapsed to per-target marginals. **Pooled** combines both. The test reports:

- the Brier score with a scene-bootstrap 95% CI
- the Brier skill score (BSS) against the constant baseline
- AUROC
- a Murphy decomposition (reliability / resolution / uncertainty) and a noise floor, kept as extra columns

This is Table I, top half. It matters for the simulator because the detection probabilities are what the abstraction samples from. A model with low Brier and high AUROC on held-out scenes produces detect/miss patterns that follow the real link-level (ISAC) outcomes target by target. A model that does well only on pooled numbers could still be wrong on one branch.

### How

`scripts/detection_testing.py` sets things up and calls `score_models(full_classifier, inf_df, y_val, models, n_bins = 15, n_boot = 1000, ref = "constant")` from `src/evaluation/suites/detection_tests.py`. The script then prints the tables with `print_tables` and writes `brier_scores.csv` and `detection_table.csv`. The same script also runs the ECE MC-null and C2ST tests.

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

No hypothesis test or p-value is computed yet. All inference is through the percentile bootstrap CIs.

### Expectation

**Ours vs baselines.** A good full classifier has a lower Brier than both baselines on every branch. Its BSS is clearly positive and its paired CI excludes 0, and its AUROC is well above 0.5. It should also beat the MLP. Signs of a bad model:
- a BSS whose CI straddles 0
- the MLP matching or beating Ours on a branch
- a branch where Ours is much worse than on the others, e.g. strong on non-mutual but weak on mutual

**Constant baseline.** It is the reference, so its BSS is exactly 0 with CI [0, 0] by construction. It gives every target the same probability, so its AUROC is exactly 0.5 on every branch. Its Brier on a branch equals that branch's uncertainty term only if the branch's detection rate happens to equal B1's pooled training rate. If the branches have different rates, B1 is miscalibrated on each of them by the gap.

**Comparing branches.** Raw Brier is not comparable across branches, because it depends on each branch's base rate through the uncertainty term. Compare branches with BSS, and look at the Murphy reliability (calibration) and resolution (sharpness) terms. A well-calibrated model has Brier close to its noise floor and a small reliability term. If Brier sits well above the noise floor while the model's resolution is decent, look at calibration; the ECE MC-null test examines it directly.

**Mutual branch.** The per-target marginal Brier on the mutual branch cannot see whether the joint is modelled correctly. The MLP's independence assumption can only be penalised by the joint Brier / `bss_joint`. So on the per-target columns, expect the MLP-vs-Ours gap on the mutual branch to understate the benefit of the pair model. The joint columns are where coupling should show.

**Significance.** There are no p-values here. With thousands of targets, though, bootstrap CIs on BSS will likely exclude 0 for any model with real skill, so a CI excluding 0 is not by itself impressive. The reader should look at the size of the BSS (and the AUROC gap between Ours and the MLP) and judge whether it is large enough to matter for the simulator.

### Caveats

- **Split reproducibility and leakage.** The held-out set is rebuilt at evaluation time by hashing (`scenario_id`, `drop_id`) with polars and running `GroupShuffleSplit`. Polars does not guarantee the same hash values across versions. If the polars version or the feature cache differs from training time, the "test" scenes can change and overlap the scenes the model was trained on. `models/train_manifest.json` records the polars version and the feature-file sha256 used for training. `data.md` should confirm the run matches both.
- **MLP provenance.** `MLP.joblib` was refit on 2026-12-19, after the current `full_classifier.joblib`, with the recipe in the `__main__` block of `detection_tests.py`. Labels come from `baseline_labels(y, t)`. An inner group split of the training side (same `test_size = 0.2`, `random_state = 42`) leaves 32,198 of the 40,085 training rows for the fit. The other 7,887 are passed in as `X_val` but not used, because `MLP.fit` ignores them. sklearn's early stopping uses its own random, ungrouped 10% of the fit rows. That only affects when training stops, not the evaluation data. Check the file's sha256 in `spec.json` against this refit.
- **BSS against a single pooled rate is a weak reference.** B1 does not know which branch a target is on. If the non-mutual and mutual detection rates differ, part of Ours' (and the MLP's) BSS is credit for knowing the branch rate, before any features help. Likewise the joint BSS is measured against an independent product at B1's rate, so it mixes up "knows the pair outcome frequencies" with "models the coupling". Comparing Ours with the MLP, which shares B1's independence assumption for pairs, isolates the coupling better than BSS alone. The unused `constant_preds` (per-branch rates and pair-class frequencies) would be the stricter reference.
- **B1 was fit on all training drops** (fit + early-stopping parts). The full classifier fits only on the fit part. This makes no practical difference to a rate estimate, but it is not perfectly symmetric. `constant.joblib` predates the current `full_classifier.joblib`; check its sha256 in `spec.json`.
- **Murphy decomposition is approximate.** It uses 15 equal-mass bins and drops within-bin variance, so rel − res + unc ≈ Brier, not equal to it.
- **Bootstrap.** These are percentile CIs from 1000 resamples. Their width depends on the number of test scenes, not the number of targets. A resample in which a branch has only one class gives an AUROC of NaN, and `nanquantile` silently skips it. BSS is a ratio and would be unstable only if the constant baseline's Brier were near 0, i.e. a branch with a base rate near 0 or 1.
- **The per-target mutual metrics ignore the joint** (see Expectation). The 4-class joint columns are computed but Table I's top half may not show them.
- **The script runs three tests at once** (Brier, ECE MC-null, C2ST) with plots via `.show()`. Converting it to a `TestRecord` for this test means separating out the Brier part.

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
| uncommitted changes | yes, 5 files, sha256 acc1222154d9 |
| untracked files | 2 |
| python | 3.12.3 |
| packages | numpy 2.5.2, polars 1.44.1, scikit-learn 1.9.0, lightgbm 4.7.0.99, plotly 7.0.0, kaleido 1.5.2, scipy 1.18.1, shap 0.52.0 |
| platform | Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| timestamp | 2026-12-19T21:04:55 |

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
- **Test side (9,914 rows).** Every metric in this run is computed on these rows.

There are no folds inside the test. The only resampling is the scene bootstrap.

#### Groups and seeds

- **Split groups:** a polars hash of the struct (`scenario_id`, `drop_id`), so whole drops go to one side. This run used polars 1.44.1, the same version recorded in `models/train_manifest.json` for training. So the hash and the split are the ones the models were trained against.
- **Split seed:** `random_state = 42`.
- **Bootstrap:** 1000 resamples of whole drops, with the same hashed (`scenario_id`, `drop_id`) groups. `default_rng(42)` (`settings.bootstrap_seed`). The same seed is used for every model, so resample i picks the same drops for each, which is what makes the BSS CIs paired. CIs are the 2.5% / 97.5% percentiles (`alpha = 0.05`).
- **Model training seeds** (recorded in the model params): LightGBM `seed = 42` for both full-classifier parts, `deterministic = true`, on CPU. The MLP's `random_state = 42`.
- No simulation draws are made in this test.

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
  - Refit for this run on the first part of an inner group split of the train side. sklearn's early stopping uses a random, ungrouped 10% of those rows.
  - Pairs are the product of the two marginals.
  - The test side is held out.
- **full classifier (ours):** `FullClassifier` from `models/full_classifier.joblib`, sha256 `fae93567…80e2`, modified 2026-12-19T20:34:14.
  - Independent LightGBM binary model for non-mutual targets (best_iteration 75).
  - LightGBM 4-class pair model for mutual pairs (best_iteration 174; 696 trees = 174 × 4 classes).
  - Trained by `scripts/train.py` on the fit part of the train side, with early stopping on the rest of the train side.
  - The test side is held out.

#### Notes

- **Inner split sizes aren't recorded.** `spec.json` doesn't record the inner-split sizes for the MLP or for the full classifier's fit / early-stopping parts. The MLP refit printed 32,198 fit rows and 7,887 inner-validation rows that `MLP.fit` ignores. That number comes from the refit's console output, not from this run's files. The full classifier's split counts are in `models/train_manifest.json`.
- **The bootstrap resamples drops, not scenarios.** There are only 5 scenarios, all present on both sides, so the CIs describe drop-to-drop variation within these five scenarios.
- **The run came from a working tree with uncommitted changes.** The changes are this session's edits to `scripts/detection_testing.py`, `scripts/pd_vs_distance.py`, `detection_classes.py` and `detection_tests.py`, plus the `MDN.joblib` → `MLP.joblib` replacement. `spec.json` lists them and records `changed_sha256`.
- **B1 predates both other models.** `constant.joblib` is older than the full classifier and the MLP. As a single training mean, its value doesn't depend on when it was fit.

## 3. Results

### Headline numbers

| model | branch | brier | brier_lo | brier_hi | reliability | reliability_lo | reliability_hi | resolution | resolution_lo | resolution_hi | uncertainty | uncertainty_lo | uncertainty_hi | auroc | auroc_lo | auroc_hi | noise_floor | noise_floor_lo | noise_floor_hi | brier_joint | brier_joint_lo | brier_joint_hi | noise_floor_joint | noise_floor_joint_lo | noise_floor_joint_hi | bss | bss_lo | bss_hi | bss_joint | bss_joint_lo | bss_joint_hi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| constant | non_mutual | 0.06491 | 0.05884 | 0.07102 | 0.0008955 | 0.0004978 | 0.001405 | 0 | 0 | 0 | 0.06402 | 0.05744 | 0.07052 | 0.5 | 0.5 | 0.5 | 0.08893 | 0.08893 | 0.08893 | – | – | – | – | – | – | 0 | 0 | 0 | – | – | – |
| constant | mutual | 0.108 | 0.1015 | 0.1146 | 0.0005633 | 0.000244 | 0.001019 | 0 | 0 | 0 | 0.1074 | 0.1012 | 0.1135 | 0.5 | 0.5 | 0.5 | 0.08893 | 0.08893 | 0.08893 | 0.3968 | 0.3746 | 0.4188 | 0.3241 | 0.3241 | 0.3241 | 0 | 0 | 0 | 0 | 0 | 0 |
| constant | pooled | 0.08997 | 0.0853 | 0.0944 | 1.675e-06 | 9.905e-09 | 4.761e-05 | 0 | 0 | 0 | 0.08997 | 0.08528 | 0.09435 | 0.5 | 0.5 | 0.5 | 0.08893 | 0.08893 | 0.08893 | – | – | – | – | – | – | 0 | 0 | 0 | – | – | – |
| mlp | non_mutual | 0.02186 | 0.01828 | 0.02507 | 0.000225 | 7.625e-05 | 0.0006938 | 0.03902 | 0.03194 | 0.04586 | 0.06402 | 0.05744 | 0.07052 | 0.9757 | 0.9672 | 0.9837 | 0.02203 | 0.02067 | 0.02348 | – | – | – | – | – | – | 0.6632 | 0.6164 | 0.7084 | – | – | – |
| mlp | mutual | 0.06246 | 0.05791 | 0.06703 | 0.0002832 | 0.0001551 | 0.0008968 | 0.04374 | 0.03949 | 0.04805 | 0.1074 | 0.1012 | 0.1135 | 0.9162 | 0.906 | 0.9259 | 0.06287 | 0.06021 | 0.06553 | 0.224 | 0.2087 | 0.2401 | 0.2209 | 0.2123 | 0.2297 | 0.4215 | 0.3915 | 0.4511 | 0.4356 | 0.4069 | 0.4633 |
| mlp | pooled | 0.04548 | 0.04245 | 0.04846 | 8.092e-05 | 4.248e-05 | 0.0003351 | 0.04258 | 0.03874 | 0.04686 | 0.08997 | 0.08528 | 0.09435 | 0.9436 | 0.9368 | 0.9499 | 0.04579 | 0.04401 | 0.04753 | – | – | – | – | – | – | 0.4945 | 0.468 | 0.521 | – | – | – |
| full classifier | non_mutual | 0.02096 | 0.01774 | 0.02403 | 0.0004566 | 0.000243 | 0.001012 | 0.03947 | 0.03211 | 0.04777 | 0.06402 | 0.05744 | 0.07052 | 0.9838 | 0.9793 | 0.9882 | 0.03225 | 0.03087 | 0.03366 | – | – | – | – | – | – | 0.6771 | 0.6339 | 0.7207 | – | – | – |
| full classifier | mutual | 0.06294 | 0.05744 | 0.06826 | 0.0003598 | 0.0001861 | 0.0009949 | 0.0441 | 0.03918 | 0.04982 | 0.1074 | 0.1012 | 0.1135 | 0.9061 | 0.8921 | 0.9192 | 0.04976 | 0.04748 | 0.05217 | 0.2148 | 0.1969 | 0.2338 | 0.1652 | 0.1582 | 0.1725 | 0.4172 | 0.3737 | 0.4587 | 0.4587 | 0.4173 | 0.4993 |
| full classifier | pooled | 0.04538 | 0.04197 | 0.0489 | 8.136e-05 | 6.393e-05 | 0.0003289 | 0.04329 | 0.03935 | 0.04717 | 0.08997 | 0.08528 | 0.09435 | 0.9287 | 0.9174 | 0.9393 | 0.04244 | 0.04094 | 0.04396 | – | – | – | – | – | – | 0.4956 | 0.4627 | 0.5272 | – | – | – |

### Tables

CSV files are kept locally and not committed.

- [scores](tables/scores.csv) : 72 rows
- [table_1](tables/table_1.csv) : 9 rows

## 4. Analysis (agent)

### Summary

Both learned models beat the constant baseline by a wide margin on every branch: BSS 0.42–0.68, AUROC 0.91–0.98. On per-target Brier, however, the full classifier and the MLP are indistinguishable (BSS differences ≤ 0.014 with heavily overlapping CIs), and the MLP has the higher AUROC on the mutual and pooled branches. The full classifier's only edge is on the 4-class pair joint (joint Brier 0.2148 vs 0.2240). Its probabilities also depart from their own noise floor in opposite directions on the two branches, while the MLP's match theirs almost exactly.

### Against expectation

Table I values (point estimate [95% scene-bootstrap CI]) from `tables/table_1.csv`:

| model | branch | Brier | BSS | AUROC |
|---|---|---|---|---|
| constant | non-mutual | 0.06491 [0.05884, 0.07102] | 0 | 0.5 |
| constant | mutual | 0.1080 [0.1015, 0.1146] | 0 | 0.5 |
| constant | pooled | 0.08997 [0.08530, 0.09440] | 0 | 0.5 |
| mlp | non-mutual | 0.02186 [0.01828, 0.02507] | 0.6632 [0.6164, 0.7084] | 0.9757 [0.9672, 0.9837] |
| mlp | mutual | 0.06246 [0.05791, 0.06703] | 0.4215 [0.3915, 0.4511] | 0.9162 [0.9060, 0.9259] |
| mlp | pooled | 0.04548 [0.04245, 0.04846] | 0.4945 [0.4680, 0.5210] | 0.9436 [0.9368, 0.9499] |
| ours | non-mutual | 0.02096 [0.01774, 0.02403] | 0.6771 [0.6339, 0.7207] | 0.9838 [0.9793, 0.9882] |
| ours | mutual | 0.06294 [0.05744, 0.06826] | 0.4172 [0.3737, 0.4587] | 0.9061 [0.8921, 0.9192] |
| ours | pooled | 0.04538 [0.04197, 0.04890] | 0.4956 [0.4627, 0.5272] | 0.9287 [0.9174, 0.9393] |

**Ours lower Brier than both baselines on every branch.** Met against the constant baseline. Not met against the MLP:

| branch | Ours | MLP | lower |
|---|---|---|---|
| non-mutual | 0.02096 | 0.02186 | Ours |
| mutual | 0.06294 | 0.06246 | MLP |
| pooled | 0.04538 | 0.04548 | about equal |

**BSS clearly positive with a CI excluding 0.** Met on every branch for both learned models. The lowest lower bound is Ours on mutual, 0.3737. This is the case the context warned about: with thousands of targets, a CI excluding 0 says little on its own. The size, around 0.42–0.68, is what matters, and it is large.

**AUROC well above 0.5.** Met: Ours scores 0.9838, 0.9061 and 0.9287. But the MLP is higher on mutual (0.9162 vs 0.9061) and pooled (0.9436 vs 0.9287). Ours is higher only on non-mutual (0.9838 vs 0.9757). The context named "the MLP matching or beating Ours on a branch" as a sign of a bad model. That sign is present on the mutual branch and pooled.

**A branch where Ours is much worse.** Both models score much lower BSS on mutual than on non-mutual: 0.4172 vs 0.6771 for Ours, 0.4215 vs 0.6632 for the MLP. The MLP shows the same drop, so it reflects the mutual branch being harder to predict, not a defect of the pair model.

**Constant baseline.** BSS is 0 with CI [0, 0], and AUROC is 0.5 on every branch, both as expected by construction (computed notes). The context worried that a single pooled rate would let the learned models earn BSS just for knowing the branch rate. The data show this effect is small:
- B1 predicts 0.9013; the test rates are 0.9313 (non-mutual) and 0.8776 (mutual).
- That miscalibration is exactly B1's reliability term: 0.000895 on non-mutual (1.4% of its Brier 0.06491) and 0.000563 on mutual (0.5% of 0.1080).
- So at most about 0.01 of a learned model's BSS on any branch comes from knowing the branch rate.

**Brier against noise floor (calibration of sharpness).** Brier minus noise floor, computed from `tables/scores.csv`:

| model | non-mutual | mutual | mutual joint |
|---|---|---|---|
| MLP | −0.000165 | −0.000405 | +0.00307 |
| Ours | −0.01129 | +0.01318 | +0.04957 |

The MLP's Brier sits on its own noise floor on every branch. Ours does not, in two opposite ways:

- **Non-mutual: Brier below the noise floor.** The Brier is 0.02096 against a floor of 0.03225. Outcomes are more predictable than the independent classifier's probabilities claim, which is the pattern of an underconfident model.
- **Mutual: Brier above the noise floor.** Per target, 0.06294 against 0.04976. For the joint, 0.2148 against 0.1652. The pair model claims more certainty than the outcomes bear out, i.e. it is overconfident, most strongly in its joint.

The Murphy reliability terms for Ours are small: 0.000457 on non-mutual and 0.000360 on mutual. But see Concerns: the 15-bin decomposition is coarse at a 0.90 base rate.

**Mutual joint (where coupling should show).** Ours has joint Brier 0.2148 [0.1969, 0.2338] and bss_joint 0.4587 [0.4173, 0.4993]. The MLP, which treats pairs as independent, has 0.2240 [0.2087, 0.2401] and 0.4356 [0.4069, 0.4633]. The direction matches the context's expectation, but the gap is small: 0.0092 in joint Brier, about 4%. Ours' joint is also the most overconfident quantity in the table (+0.0496 above its noise floor).

### Effect size vs significance

This test computes no p-value. Which p-value to add is still to be decided. All inference here is through percentile scene-bootstrap CIs.

- **Learned models vs constant.** The effect is large and unambiguous. The BSS lower bounds are at least 0.37 on every branch, and AUROC rises from 0.5 to 0.91–0.98. This would hold up under any reasonable test.
- **Ours vs MLP, per target.** The Brier differences are 0.0009 (non-mutual, in Ours' favour), 0.0005 (mutual, in the MLP's favour) and 0.0001 (pooled). For scale, the gain from constant to either learned model is about 0.044 on pooled Brier. These differences are far too small to change a decision, whatever their significance.
  - Caution: the CIs above are each model's own, not CIs of the paired difference. Every model saw the same resampled drops, so a paired difference CI could be narrower than the overlap of the two marginal CIs suggests. This run doesn't compute one.
- **Ours vs MLP, AUROC.** The gaps are 0.010 on mutual and 0.015 on pooled, both in the MLP's favour. Their marginal CIs barely overlap: on pooled, Ours' upper bound is 0.9393 and the MLP's lower bound is 0.9368. These are the largest Ours-vs-MLP differences in the table, and they go against Ours.
- **Ours vs MLP, joint Brier.** The difference is 0.0092. This is the only comparison where Ours leads by more than rounding, and the marginal CIs overlap substantially.
- **Where the CIs come from.** The bootstrap resamples 4,567 test drops drawn from only 5 scenarios. The CIs capture drop-to-drop noise within those scenarios, not variation between scenarios.

### Change since last run

None. This is the first run of this test.

### Concerns and anomalies

- **The baseline matches or beats the model.** The MLP matches Ours on per-target Brier and beats it on mutual and pooled AUROC. The MLP uses only `IndepFeature` columns and assumes pairs are independent. On per-target metrics, the pair model and the richer full-classifier features show no benefit in this run.
- **Ours' two submodels are miscalibrated in opposite directions:** underconfident on non-mutual, overconfident on mutual (see the noise-floor table). One likely consequence is visible in pooled AUROC. Ours is better on non-mutual by 0.008 and worse on mutual by 0.010, yet worse pooled by 0.015 (0.9287 vs 0.9436). Pooled AUROC also depends on how targets from the two branches are ranked against each other. If the two submodels' probabilities sit on different scales, that cross-branch ranking suffers. This is an interpretation, not something this test isolates.
- **Possible cause on non-mutual (hypothesis).** The independent classifier stopped at best_iteration 75 at learning rate 0.03 (`spec.json`). Its early stopping watches both `auc` and `average_precision` with `first_metric_only = false`, so it stops when either metric stalls. Few trees at a small learning rate leave probabilities shrunk toward the base rate, which fits the underconfidence seen here.
- **The Murphy decomposition is noticeably approximate.** rel − res + unc exceeds the Brier score by up to 0.00404 (Ours, non-mutual, 19% of its Brier 0.02096), and by 0.00336 for the MLP on non-mutual. Reliability and resolution should be read as rough indications only. Most equal-mass bins sit near p ≈ 1 at these base rates, which hides miscalibration that the noise-floor gap shows.
  - The script was meant to add a computed note reporting this gap, but it read a `reconstructed_brier` column that `branch_metrics` does not produce, so the note never appeared. That is fixed in the working tree for future runs; this record is unchanged.
- **Uncommitted working tree.** This run came from a working tree with uncommitted changes. It can be reproduced only from the `changed_sha256` state, not from commit `9ea1730` alone.

### Next steps

1. **Paired difference CI, Ours − MLP.** Add a paired bootstrap CI for the Brier difference, per branch and for the joint, using the resamples `score_models` already draws (`return_boots`). This settles whether the 0.0092 joint gap and the AUROC gaps exceed resampling noise. It is also the "Ours vs MLP" p-value option.
2. **Write the context for `detection/ece_mc_null` and run it.** The noise-floor gaps predict that it will reject calibration for Ours on both branches but not for the MLP. Seeing that outcome would confirm the miscalibration reading above.
3. **Add a reliability diagram per branch** for Ours and the MLP as a record figure, with more bins or adaptive bins near p ≈ 1, to see where Ours' non-mutual probabilities are too timid and its mutual ones too sharp.
4. **Retrain the independent classifier with `first_metric_only = True` or a logloss early-stopping metric** and check whether best_iteration rises and the non-mutual Brier − noise floor gap (−0.0113) closes. That would be a new model and a new run of this test.
5. **Recalibrate each branch separately** (Platt or isotonic, fit on the early-stopping split) and rerun, to see whether pooled AUROC recovers towards the MLP's 0.9436 once the branches share a scale.
6. **Rerun the bootstrap grouped by `scenario_id`,** or do leave-one-scenario-out. With 5 scenarios that shows how much wider the CIs become when scenario-to-scenario variation counts.
