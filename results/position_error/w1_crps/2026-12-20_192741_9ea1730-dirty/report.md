# position_error / w1_crps : 2026-12-20_192741_9ea1730-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-20T19:20:38 | 2026-12-20T19:24:31 |
| Data and split | written | claude-opus-5-5 | 2026-12-20T19:32:07 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-20T19:33:37 | 2026-12-20T20:01:14 |

| key | value |
|---|---|
| created | 2026-12-20T19:27:41 |
| previous run | – |
| exact rerun of | – |

**Computed notes**

- W1 null p value at its floor 1/(41 + 1) = 0.0238 for: direct (B2).
- climatology: point w1 0.02218 lies outside its percentile CI [0.02285, 0.05749].
- 'climatology' is the CRPSS reference, so its crpss is 0 with CI [0, 0] by construction.
- Run from a working tree with uncommitted changes (spec.json environment.git lists the changed files).

## 1. Context

### What

This test scores how well each model's 3D position error matches ISAC's on held-out scenes, using two measures:
- **Pooled W1:** the 1D Wasserstein distance, in metres, between the 9,011 real errors and all of the model's draws pooled. It compares the marginal error distribution. A Monte Carlo null p-value says whether the mismatch is larger than the model's own sampling noise.
- **CRPS:** the continuous ranked probability score, in metres, averaged over targets. It scores each target's predictive distribution against that target's real error, so it rewards a model that puts the right error on the right target. **CRPSS** is 1 − CRPS / CRPS(climatology), the fractional improvement over climatology.

The test compares climatology, the quantile regressor (B2) and Ours (`FullPositionModel`). This is the paper's Table V. The two measures complement each other. W1 can be small for a model that ignores the features (climatology), while CRPS cannot. `position_error/c2st` tests the conditional distribution as a whole, and `position_error/slices` breaks W1 and CRPS down by geometry.

### How

`scripts/position_testing.py --tests w1_crps` uses the same draws as `position_error/c2st`. `--n-null B` sets the number of draws per target, 2B + 1. The default is B = 20, so **41 draws**. The score is `score_models(y_true, scene, models, crps = True, ref = "climatology", n_boot = 1000)` from `src/evaluation/suites/error_metrics.py`.

1. **Data and split.**
   - `load_pos()` reads `data/feature_cache/pos_features.csv`, with one row per detected target.
   - `group_split(..., test_size = 0.2, random_state = 42)` is a `GroupShuffleSplit` grouped by a polars hash of (`scenario_id`, `drop_id`). This is the split `scripts/train.py` used.
   - Scores use the 9,011 held-out rows. The real value is `position_error_3d_m`. On the training side, ISAC's 3D error has median 2.958 m, 90th percentile 5.274 m and 99th percentile 9.850 m.
2. **Models** (`cached_models`). Each is a (9,011, 41) matrix of 3D-error draws. All three share one `default_rng(42)`, used in this order: climatology, direct (B2), position model. They are the same three models as in `position_error/c2st`. That context also describes the range model in full: regime borders, conditioning intervals, perturbation and the handling of invalid range estimates.
   - **climatology:** resamples the 36,042 training-side `position_error_3d_m` values with replacement, ignoring the features. It is the CRPSS reference.
   - **direct (B2):** `QuantileErrorModel`, `src/evaluation/baselines/models/quantile.joblib`.
     - 25 LightGBM quantile regressors on log error (τ = 0.005 … 0.995), using the 24 `PosFeature` columns.
     - Draws interpolate linearly in log space between the predicted quantiles, with u clamped to [0.005, 0.995]. The outer 1% of each target's distribution is therefore cut off.
   - **position model (Ours):** `models/position_model.joblib`.
     - The range error comes from the 6-regime range model, and the az/el errors from the angle model. The two are drawn independently given the features.
     - They are combined by `add_3d_position_error`, at range `bistatic_range_m / 2`. On all 36,042 training rows, this formula reproduces `position_error_3d_m` exactly from ISAC's own component errors.
3. **Pooled W1** (`w1`): `scipy.stats.wasserstein_distance` between the 9,011 real errors and all 369,451 draws pooled.
4. **W1 null p** (`w1_null`).
   - Under the null hypothesis that the model is the true data-generating process, the real column is exchangeable with the 41 draw columns.
   - The 42 columns are pooled, and each is scored by its mean W1 to the other 41, computed as the mean absolute difference of sorted columns.
   - The p-value is one-sided: p = (1 + #{draw scores ≥ real score}) / 42, with floor 1/42 ≈ 0.024.
5. **CRPS** (`crps_ensemble`): the fair ensemble estimator per target:

   CRPS = mean_j |x_j − y| − Σ_{j,k} |x_j − x_k| / (2m(m − 1)), with m = 41.

   It is unbiased for a finite ensemble, and it is averaged over the 9,011 targets.
6. **CRPSS:** 1 − mean CRPS / mean CRPS(climatology). Climatology's CRPSS is 0 by construction.
7. **Scene bootstrap CI** (`scene_bootstrap`, seed 42).
   - 1000 resamples of whole scenes (`scenario_id`, `drop_id`), with replacement. W1, mean CRPS and CRPSS are recomputed on each resample.
   - CRPS and CRPSS share resamples, and the reference CRPS is taken on the same resample, so CRPSS is paired.
   - The CI is the 2.5% and 97.5% percentiles.
   - Every model uses seed 42, so all models see the same resamples.
8. **What is stored.**
   - the long `scores` table (model, metric, value, lo, hi)
   - a Table V layout: one row per model with W1 [CI], W1 null p, CRPS [CI] and CRPSS [CI]
   - headline numbers
   - per model, the W1 null histogram
   - one figure of the real against pooled marginals (0.1% to 99.9% of ISAC)
   - computed notes: models at the p floor, point estimates outside their CI, CRPSS CIs that cross 0

### Expectation

**Effect sizes are in metres.** Read W1 against ISAC's median 3D error of about 3 m. Read CRPS against climatology's CRPS, which is what CRPSS does. A CRPSS of 0.8 means an average per-target error score 80% below what you get by ignoring the features.

**Climatology** has a small pooled W1, since it resamples the training marginal. It may even have the smallest W1. Its W1 null p should not be small, and its CRPSS is 0 by definition. This combination is the reason both measures are reported: a model that ignores the features can match the marginal.

**Ours vs B2.**
- **CRPS:** both use the features and should have a CRPSS well above 0. Ours should have the lower CRPS. It reproduces the angle quantization error exactly for the roughly 97% of targets that don't slip (`position_error/angle_w1`), while B2 is a smooth conditional distribution, so Ours' per-target distributions should be sharper and better centred.
- **W1:** Ours should be close to climatology's. B2's W1 can be larger, because its interpolated, tail-clamped quantiles distort the pooled marginal, particularly in the upper tail.

**A bad model** has a CRPSS near or below 0, or a W1 well above climatology's with p at the floor.

**Significance.** The W1 null floor is 1/42 ≈ 0.024. A p at the floor means "above all 41 draw scores". It does not by itself mean a large mismatch. With 9,011 targets, a W1 of a few centimetres can sit at the floor. Read the W1 in metres against the 3 m scale. CRPS and CRPSS have no p-value. Their CIs decide whether two models differ. Each model's CI is computed on its own, but on the same resamples, so models whose CIs overlap can still be reliably ordered. The paired comparison is not computed.

### Caveats

- **The point estimate can sit outside its own CI.** W1 is never negative, and resampling whole scenes adds mismatch. So when the true W1 is small, the bootstrapped W1 values sit above the full-sample value, and the percentile CI can lie entirely above the point estimate. The B = 20 run's loose output showed this for climatology: 0.0222 with CI [0.0228, 0.0575]. It is a property of the percentile method, not a code bug. CRPS is a mean and is not affected.
- **W1 null p floor** is 1/42 ≈ 0.024, with steps of the same size. The number of draws is set by the c2st B (2B + 1), so a B = 99 run would give a floor of 0.005. Results from runs with different draws counts are not exact reruns: every draw changes.
- **CRPS with 41 draws.** The fair estimator removes the finite-ensemble bias in expectation. The per-target CRPS is still noisy with 41 draws, but averaging over 9,011 targets makes that small next to the CI.
- **B2's cut-off tails.** Clamping u to [0.005, 0.995] removes the extreme 1% of each target's distribution. This biases B2's pooled upper tail low and raises its CRPS for real outliers. Part of any W1 gap between B2 and Ours comes from this design choice, not only from B2's conditional fit. B2 is also probably capped rather than converged: 21 of 25 regressors reached between 997 and 1000 of 1000 rounds.
- **Climatology resamples more rows than Ours was fit on.** Climatology uses all 36,042 training-side rows. Ours was fit on the 28,866 fit rows. No held-out row is used by either.
- **Ours draws range and angle errors independently given the features.** W1 and CRPS of the 3D error see them only combined.
- **Shared code paths.** The isolated far+ issue described in `position_error/c2st` (targets with no neighbour sample far+ errors from the closest-neighbour pool) applies here too. It affects the upper tail of Ours' 3D error for isolated targets.
- **Split reproducibility.** The held-out set is rebuilt from a polars hash. `data.md` should confirm the 9,011 rows, the cache hash and the polars version against `models/train_manifest.json`.

### Review notes

_Reviewer notes go here._

## 2. Spec

### Settings

| setting | value |
|---|---|
| n_draws | 41 |
| draws_from | 2 * n_null + 1 with n_null = 20 |
| draw_seed | 42 |
| draw_order | climatology, direct (B2), position model |
| n_boot | 1000 |
| bootstrap_seed | 42 |
| alpha | 0.05 |
| bootstrap_groups | (scenario_id, drop_id) |
| ci | percentile |
| crps | fair ensemble estimator |
| reference | climatology |
| null_p | one sided (draw score >= real score) |
| null_p_floor | 0.02381 |

### Data facts

| split | rows | n_scenarios | n_drops | targets_per_drop | role | n_null_nn_norm_range_sep |
|---|---|---|---|---|---|---|
| train | 36042 | 5 | 17910 | 1: 9248, 2: 3076, 3: 2683, 4: 1922, 5: 981 | climatology resamples its errors | – |
| test | 9011 | 5 | 4478 | 1: 2295, 2: 792, 3: 679, 4: 465, 5: 247 | every W1, CRPS and CI is computed on these rows | 1927 |

### Models

| model | class | file | sha256 | modified |
|---|---|---|---|---|
| climatology | – | – | – | – |
| direct (B2) | QuantileErrorModel | src/evaluation/baselines/models/quantile.joblib | fffb238685bd | 2026-12-19T18:35:11 |
| position model | FullPositionModel | models/position_model.joblib | b732d71b22d5 | 2026-12-19T20:34:18 |

<details><summary>model settings</summary>

```json
{
  "climatology": {
    "role": "training side 3D errors resampled with replacement, no features"
  },
  "direct (B2)": {
    "class": "src.evaluation.baselines.position_classes.QuantileErrorModel",
    "params": {
      "objective": "quantile",
      "metric": "quantile",
      "learning_rate": 0.05,
      "num_leaves": 31,
      "min_data_in_leaf": 100,
      "feature_fraction": 0.8,
      "bagging_fraction": 0.8,
      "bagging_freq": 1,
      "lambda_l2": 1.0,
      "verbosity": -1,
      "seed": 42,
      "device": "cpu",
      "num_threads": 6
    },
    "settings": {
      "taus": [
        0.005,
        0.01,
        0.025,
        0.05,
        0.1,
        0.15,
        0.2,
        0.25,
        0.3,
        0.35,
        0.4,
        0.45,
        0.5,
        0.55,
        0.6,
        0.65,
        0.7,
        0.75,
        0.8,
        0.85,
        0.9,
        0.95,
        0.975,
        0.99,
        0.995
      ],
      "num_boost_round": 1000,
      "early_stopping": 50,
      "features": [
        "bistatic_range_m",
        "abs_bistatic_doppler_hz",
        "log_R",
        "rx_elevation_deg",
        "rx_azimuth_deg",
        "az_off_boresight",
        "frac_u",
        "frac_v",
        "abs_frac_u",
        "abs_frac_v",
        "u_true",
        "v_true",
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
      "target": "log(position_error_3d_m)"
    },
    "fitted": {
      "best_iteration": [
        1000,
        999,
        999,
        999,
        999,
        1000,
        997,
        1000,
        1000,
        1000,
        1000,
        1000,
        1000,
        999,
        1000,
        1000,
        1000,
        999,
        999,
        1000,
        999,
        994,
        999,
        953,
        602
      ]
    },
    "role": "quantile GBM straight from features to 3D error, tails clamped to [0.005, 0.995]"
  },
  "position model": {
    "class": "src.components.position.FullPositionModel",
    "parts": {
      "range_model": {
        "class": "src.components.range.range.RangeModel",
        "settings": {
          "regions": "label_regime in src/components/range/distributions.py",
          "bulk_features": [
            "bistatic_range_m",
            "nn_norm_range_sep"
          ]
        },
        "parts": {
          "class_model": {
            "class": "src.components.range.regime.RegimeClassifier",
            "params": {
              "objective": "multiclass",
              "num_class": 6,
              "metric": "multi_logloss",
              "n_estimators": 500,
              "learning_rate": 0.05,
              "num_leaves": 31,
              "max_depth": 4,
              "min_data_in_leaf": 200,
              "feature_fraction": 1.0,
              "bagging_fraction": 1.0,
              "bagging_freq": 0,
              "lambda_l2": 1.0,
              "max_bin": 255,
              "verbosity": -1,
              "seed": 42,
              "device": "cpu",
              "deterministic": true,
              "force_row_wise": true
            },
            "settings": {
              "n_models": 5,
              "fold_seed": 0,
              "group_cols": [
                "scenario_id",
                "drop_id"
              ],
              "regions": [
                "bulk",
                "sideband+",
                "sideband-",
                "far+",
                "far-",
                "near"
              ],
              "features": [
                "bistatic_range_m",
                "abs_bistatic_doppler_hz",
                "log_R",
                "rx_elevation_deg",
                "rx_azimuth_deg",
                "az_off_boresight",
                "frac_u",
                "frac_v",
                "abs_frac_u",
                "abs_frac_v",
                "u_true",
                "v_true",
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
              "early_stopping_rounds": 100,
              "bias": "cross fit on out of fold raw scores (fit_bias)"
            },
            "fitted": {
              "best_iteration": [
                100,
                92,
                98,
                99,
                118
              ],
              "bias": [
                0.0,
                0.049711536869046904,
                0.06586102748428427,
                0.028287388808380214,
                0.4717936840023404,
                0.10809125455289406
              ]
            }
          },
          "bulk_model": {
            "class": "src.components.range.distributions.BulkModel",
            "settings": {
              "regression": {
                "class": "sklearn.linear_model._base.LinearRegression",
                "params": {
                  "copy_X": true,
                  "fit_intercept": true,
                  "n_jobs": null,
                  "positive": false,
                  "tol": 1e-06
                },
                "fitted": {
                  "coef_": [
                    -0.00014249819804866597
                  ],
                  "intercept_": 0.22829360757736758,
                  "n_features_in_": 1
                }
              },
              "feature": "bistatic_range_m",
              "train_mask": {
                "drop_below_range_m": 110,
                "and_abs_error_below_m": 0.03
              },
              "sampling": "linear prediction + resampled residual"
            },
            "fitted": {
              "n_residuals": 27513
            }
          },
          "non_bulk_model": {
            "class": "src.components.range.distributions.NonBulkModel",
            "settings": {
              "regions": [
                "sideband+",
                "sideband-",
                "far+",
                "far-",
                "near"
              ],
              "sampling": "empirical resampling per region + jitter (src/components/range/jitter.py), far+ resampled within nn_norm_range_sep quintiles"
            },
            "fitted": {
              "rows_per_region": {
                "sideband+": 182,
                "sideband-": 188,
                "far+": 673,
                "far-": 19,
                "near": 119
              }
            }
          }
        }
      },
      "angle_model": {
        "class": "src.components.angular.quantization.AngleModel",
        "settings": {
          "ngrid": 32.0
        },
        "parts": {
          "slip_model": {
            "class": "src.components.angular.slip.SlipModel",
            "settings": {
              "model": {
                "class": "sklearn.linear_model._logistic.LogisticRegression",
                "params": {
                  "C": 10,
                  "class_weight": null,
                  "dual": false,
                  "fit_intercept": true,
                  "intercept_scaling": 1,
                  "l1_ratio": 0.0,
                  "max_iter": 1000,
                  "n_jobs": null,
                  "penalty": "deprecated",
                  "random_state": null,
                  "solver": "lbfgs",
                  "tol": 0.0001,
                  "verbose": 0,
                  "warm_start": false
                },
                "fitted": {
                  "coef_": [
                    [
                      -1.222995839506298,
                      2.449992456219267,
                      -0.08677202528796167
                    ]
                  ],
                  "intercept_": [
                    -16.987952577592456
                  ],
                  "classes_": [
                    false,
                    true
                  ],
                  "n_features_in_": 3
                }
              },
              "ngrid": 32.0,
              "edge_min": 0.001,
              "close_scale": 5.0,
              "p_towards_edge": 0.935
            },
            "parts": {
              "mag_model": {
                "class": "src.components.angular.slip.SlipMagModel",
                "settings": {
                  "features": [
                    "log_R",
                    "rss_max"
                  ],
                  "values": [
                    1,
                    2,
                    3,
                    4
                  ],
                  "model": {
                    "class": "sklearn.pipeline.Pipeline",
                    "steps": {
                      "standardscaler": {
                        "class": "sklearn.preprocessing._data.StandardScaler",
                        "params": {
                          "copy": true,
                          "with_mean": true,
                          "with_std": true
                        },
                        "fitted": {
                          "n_features_in_": 2
                        }
                      },
                      "logisticregression": {
                        "class": "sklearn.linear_model._logistic.LogisticRegression",
                        "params": {
                          "C": 1.0,
                          "class_weight": null,
                          "dual": false,
                          "fit_intercept": true,
                          "intercept_scaling": 1,
                          "l1_ratio": 0.0,
                          "max_iter": 1000,
                          "n_jobs": null,
                          "penalty": "deprecated",
                          "random_state": null,
                          "solver": "lbfgs",
                          "tol": 0.0001,
                          "verbose": 0,
                          "warm_start": false
                        },
                        "fitted": {
                          "coef_": [
                            [
                              0.36190287206884036,
                              -0.5300357026542272
                            ],
                            [
                              0.11545386666438966,
                              -0.008755801588378225
                            ],
                            [
                              0.056960864118958,
                              0.22495880489891873
                            ],
                            [
                              -0.5343176028521867,
                              0.31383269934368946
                            ]
                          ],
                          "intercept_": [
                            3.733273896670222,
                            0.38541701977239257,
                            -1.252696511310934,
                            -2.865994405131566
                          ],
                          "classes_": [
                            1,
                            2,
                            3,
                            4
                          ],
                          "n_features_in_": 2
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    },
    "role": "ours: range model + angle model, combined by add_3d_position_error"
  }
}
```

</details>

### Other facts

| fact | value |
|---|---|
| feature_file | path: data/feature_cache/pos_features.csv, sha256: 0d44443503fc7f0cc3e1ea511211457b8cbe37381b107628d112b5176b006cfb |
| split | method: GroupShuffleSplit by (scenario_id, drop_id) via group_split, test_size: 0.2, random_state: 42 |

### Environment

| key | value |
|---|---|
| commit | 9ea1730 (main) |
| uncommitted changes | yes, 21 files, sha256 d30b49344fb1 |
| untracked files | 8 |
| python | 3.12.3 |
| packages | numpy 2.5.2, polars 1.44.1, scikit-learn 1.9.0, lightgbm 4.7.0.99, plotly 7.0.0, kaleido 1.5.2, scipy 1.18.1, shap 0.52.0 |
| platform | Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| timestamp | 2026-12-20T19:27:41 |

### Data and split (agent)

#### Dataset

- **Loader:** `load_pos()` reads `data/feature_cache/pos_features.csv`, sha256 `0d44443503fc7f0cc3e1ea511211457b8cbe37381b107628d112b5176b006cfb`. This matches `models/train_manifest.json`.
- **One row is one detected target.** The real value is `position_error_3d_m`, ISAC's 3D position error in metres. The models draw from the 24 `PosFeature` columns.
- The cache is the default one: 1,927 test targets have a null `nn_norm_range_sep` (`spec.json` data.test).

#### Split

- **Method:** `group_split(..., return_tags = True)`, a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42` (`spec.json` extra.split).
- **Training side (36,042 rows):** used only by climatology, which resamples its errors. B2 and the position model are loaded from file. Both were fit on the training side only.
- **Test side (9,011 rows):** every W1, CRPS, null and bootstrap is computed on these rows.
- **No folds.** The scene bootstrap resamples the test side only.

#### Groups and seeds

- **Groups:** the split and the bootstrap both group by a polars hash of (`scenario_id`, `drop_id`), with polars 1.44.1, the same as the manifest.
- **Split seed:** `random_state = 42`.
- **Draw seed:** `default_rng(42)`, shared by climatology, direct (B2) and the position model, in that order. Each gets **41 draws** (`spec.json` settings.n_draws, from n_null = 20).
  - These are the same draws as the B = 20 run of `position_error/c2st` (`2026-12-20_183358_9ea1730-dirty`). Same seed, order and size.
  - They are also the same draws as this run's companion `position_error/slices` record (`2026-12-20_192745_9ea1730-dirty`).
- **Bootstrap:** 1000 whole-scene resamples, seed 42, the same for every model.
- **W1 null:** no seed of its own. It reuses the 41 draw columns. p floor 1/42 ≈ 0.0238.

#### Scenario breakdown

| split | rows | scenarios | drops | drops with 1 / 2 / 3 / 4 / 5 targets |
|---|---|---|---|---|
| train | 36,042 | 5 | 17,910 | 9,248 / 3,076 / 2,683 / 1,922 / 981 |
| test | 9,011 | 5 | 4,478 | 2,295 / 792 / 679 / 465 / 247 |

The test-side counts match the manifest's held-out entry.

#### Models

- **climatology:** no file. It resamples the 36,042 training-side 3D errors, ignoring the features. It is the CRPSS reference.
- **direct (B2):** `src/evaluation/baselines/models/quantile.joblib`, sha256 `fffb238685bd2c5f7887397fe8603bde9d0a161fbc3b845129716a23cbba1b00`.
  - 25 quantile regressors on log error, with tails clamped to [0.005, 0.995].
  - It was fit on the inner group split of the training side, with the test side held out.
- **position model:** `models/position_model.joblib`, sha256 `b732d71b22d5279efc133ec6e10059a9892677cd709a3c21e669cbc2b1922415`, which matches the manifest. It was trained on the 28,866 fit rows, with the test side held out.

#### Notes

- Every count, hash and setting checked against `spec.json` and the manifest matches.
- The working tree had uncommitted changes (commit `9ea1730`, dirty), including the conversion of `scripts/position_testing.py` that added this record (`--tests w1_crps slices`).
- An earlier, unrecorded run of the same code path with the same seeds wrote `results/position_error/scores.csv` during the B = 20 c2st run. It has the same values as this record.

## 3. Results

### Headline numbers

| model | w1 | w1_lo | w1_hi | crps | crps_lo | crps_hi | crpss | crpss_lo | crpss_hi | w1_null_p |
|---|---|---|---|---|---|---|---|---|---|---|
| climatology | 0.02218 | 0.02285 | 0.05749 | 0.9773 | 0.9532 | 1.004 | 0 | 0 | 0 | 0.619 |
| direct (B2) | 0.08228 | 0.06568 | 0.1011 | 0.1995 | 0.1834 | 0.2167 | 0.7958 | 0.7814 | 0.8093 | 0.02381 |
| position model | 0.01717 | 0.01527 | 0.03369 | 0.1423 | 0.1245 | 0.1602 | 0.8544 | 0.838 | 0.8699 | 0.3333 |

### Tables

CSV files are kept locally and not committed.

- [scores](tables/scores.csv) : 12 rows
- [table_v](tables/table_v.csv) : 3 rows

### Figures

![Real 3D error's mean W1 to the 41 climatology draws against each draw's mean W1 to the others](figures/w1_null_climatology.png)

![Real 3D error's mean W1 to the 41 direct (B2) draws against each draw's mean W1 to the others](figures/w1_null_direct_b2.png)

![Real 3D error's mean W1 to the 41 position model draws against each draw's mean W1 to the others](figures/w1_null_position_model.png)

![ISAC 3D error against each model's pooled draws (0.1% to 99.9% of ISAC)](figures/marginals.png)

## 4. Analysis (agent)

### Summary

Ours (the position model) is the best of the three on both measures:
- **CRPS:** 0.1423 m [0.1245, 0.1602], against 0.1995 m [0.1834, 0.2167] for B2 and 0.9773 m for climatology.
- **CRPSS:** 0.8544 [0.8380, 0.8699] against B2's 0.7958 [0.7814, 0.8093]. The two CIs do not overlap.
- **Pooled W1:** 0.01717 m, about 0.6% of ISAC's 2.96 m median, with null p = 0.3333. So its marginal is consistent with its own sampling noise.

B2's W1 (0.08228 m) is at the null floor, which fits its cut-off upper tail.

### Against expectation

- **Climatology has a small W1, a p that isn't small, and a CRPSS of 0.** Confirmed: W1 0.02218 m, p = 0.619, CRPSS 0 by construction. Its CRPS of 0.9773 m is about seven times Ours'. Matching the marginal says nothing about the per-target fit.
- **Ours has a lower CRPS than B2.** Confirmed: 0.1423 against 0.1995 m, 29% lower. The CRPSS CIs are disjoint: [0.8380, 0.8699] against [0.7814, 0.8093].
- **Ours' W1 is close to climatology's.** Confirmed, and it is in fact lower: 0.01717 against 0.02218 m. The context allowed for climatology having the smallest W1, but it doesn't here.
- **B2's W1 can be larger because of its interpolated, tail-clamped quantiles.** Confirmed. W1 is 0.08228 m [0.06568, 0.1011], with p at the floor (0.0238). `position_error/cdf` shows where the gap comes from: B2's pooled 99th percentile is 2.36 m below ISAC's.
- **A bad model has a CRPSS near 0, or a W1 well above climatology's with p at the floor.** None of the three. B2's W1 is at the floor, but its CRPSS is 0.80.

### Effect size vs significance

- **Ours, W1 p = 0.3333.** This is not small. Ours' pooled 3D error is consistent with its own sampling noise. The effect is 1.7 cm, against a 2.96 m median.
- **B2, W1 p = 0.0238 (floor).** The real score is above all 41 draw scores. The effect is 8.2 cm, about 2.8% of the median. It is small in the bulk, and concentrated in the upper tail (`position_error/cdf`).
- **Climatology, W1 p = 0.619.** It is consistent by construction, and is not evidence of a good model: its CRPS is the worst by far.
- **CRPS and CRPSS have no p-value.** Their CIs decide the ordering. Ours' and B2's CRPSS CIs are disjoint even unpaired, so Ours being better per target is solid. In metres, the gain over B2 is 0.057 m of CRPS per target.

### Change since last run

This is the first recorded run of `w1_crps`, so there is no change table. The same code path with the same seeds and 41 draws produced identical numbers in the earlier unrecorded output (`results/position_error/scores.csv`, written during the B = 20 c2st run). That points to the W1, CRPS and bootstrap being deterministic on this machine.

### Concerns and anomalies

- **Climatology's point W1 is outside its CI.** It is 0.02218 against [0.02285, 0.05749] (computed note). This is the percentile bootstrap's upward bias for a W1 near 0, as the context predicted. Ours' point estimate also sits near the bottom of its CI: 0.01717 in [0.01527, 0.03369]. The W1 CIs therefore overstate the upper uncertainty and should not be quoted as symmetric. A basic (pivotal) interval in `score_models` would fix this for all of the position tests.
- **B2 is probably capped, not converged.** 21 of its 25 regressors ran to between 997 and 1000 of 1000 rounds. Its CRPS gap to Ours may partly be a training-budget effect.
- **ISAC's test tail is heavier than its training tail.** ISAC's test 99th percentile is 10.60 m against 9.85 m on the training side (`position_error/cdf`). Climatology and Ours, both built from training data, sit about 0.65 m low there. This affects W1 slightly for both, and is a train/test shift, not a model error.
- **The working tree had uncommitted changes** (commit `9ea1730`, dirty).

### Next steps

1. **Switch the W1 CI to a basic (pivotal) interval** (2θ̂ − q_hi to 2θ̂ − q_lo) in `score_models`, or report the bootstrap mean next to the bounds. Then rerun `w1_crps`, `range_w1` and `angle_w1`, so that no point estimate falls outside its interval.
2. **Add a paired CRPS difference CI**, Ours − B2 on the same scene resamples. The CRPSS CIs are already disjoint, but a paired interval is the right number to quote for "Ours is better by X m".
3. **Refit B2 with a larger round budget** (`num_boost_round` = 3000) and rerun, to check that Ours' CRPS lead holds against a converged B2.
4. **Use this run for Table V.** It has 41 draws and a W1 null floor of 0.0238, which matches the paper's note. Report W1 with its p, and CRPS and CRPSS with their CIs.
