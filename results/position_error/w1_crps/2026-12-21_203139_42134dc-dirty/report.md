# position_error / w1_crps : 2026-12-21_203139_42134dc-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-21T19:23:14 | 2026-12-21T19:24:13 |
| Data and split | written | claude-opus-5-5 | 2026-12-21T20:35:38 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-21T20:35:38 | 2026-12-21T22:40:05 |

| key | value |
|---|---|
| created | 2026-12-21T20:31:39 |
| previous run | 2026-12-20_192741_9ea1730-dirty |
| exact rerun of | – |

**Computed notes**

- W1 null p value at its floor 1/(199 + 1) = 0.0050 for: direct (B2).
- climatology: point w1 0.02018 lies outside its percentile CI [0.02199, 0.05743].
- 'climatology' is the CRPSS reference, so its crpss is 0 with CI [0, 0] by construction.
- Run from a working tree with uncommitted changes (spec.json environment.git lists the changed files).

## 1. Context

### What

This test scores how well each model's 3D position error matches ISAC's on held-out scenes, using two measures:
- **Pooled W1:** the 1D Wasserstein distance, in metres, between the 9,011 real errors and all of the model's draws pooled. It compares the marginal error distribution. A Monte Carlo null p-value says whether the mismatch is larger than the model's own sampling noise.
- **CRPS:** the continuous ranked probability score, in metres, averaged over targets. It scores each target's predictive distribution against that target's real error, so it rewards a model that puts the right error on the right target. **CRPSS** is 1 − CRPS / CRPS(climatology), the fractional improvement over climatology.

The test compares climatology, the quantile regressor (B2) and Ours (`FullPositionModel`). This is the paper's Table V. The two measures complement each other. W1 can be small for a model that ignores the features (climatology), while CRPS cannot. `position_error/c2st` tests the conditional distribution as a whole, and `position_error/slices` breaks W1 and CRPS down by geometry.

### How

The run command is `uv run python -m scripts.position_testing --n-null 99 --tests w1_crps`. `--n-null B` sets the number of draws per target, 2B + 1. This test is run at **B = 99, so 199 draws**, the same draws as the `position_error/c2st` run at B = 99. The script's default is still B = 20 (41 draws), so `--n-null 99` must be given; `spec.json` settings.n_draws records which was used. The score is `score_models(y_true, scene, models, crps = True, ref = "climatology", n_boot = 1000)` from `src/evaluation/suites/error_metrics.py`.

1. **Data and split.**
   - `load_pos()` reads `data/feature_cache_extreme/pos_features.csv` (`CACHE_PATH`), with one row per detected target. Isolated targets' neighbour separations are 1000 there, not null.
   - `group_split(..., test_size = 0.2, random_state = 42)` is a `GroupShuffleSplit` grouped by a polars hash of (`scenario_id`, `drop_id`). This is the split `scripts/train.py` used.
   - Scores use the 9,011 held-out rows. The real value is `position_error_3d_m`. On the training side, ISAC's 3D error has median 2.958 m, 90th percentile 5.274 m and 99th percentile 9.850 m.
2. **Models** (`cached_models`). Each is a (9,011, 199) matrix of 3D-error draws. All three share one `default_rng(42)`, used in this order: climatology, direct (B2), position model. They are the same three models as in `position_error/c2st`. That context also describes the range model in full: regime borders, conditioning intervals, perturbation and the handling of invalid range estimates.
   - **climatology:** resamples the 36,042 training-side `position_error_3d_m` values with replacement, ignoring the features. It is the CRPSS reference.
   - **direct (B2):** `QuantileErrorModel`, `src/evaluation/baselines/models/quantile.joblib`.
     - 25 LightGBM quantile regressors on log error (τ = 0.005 … 0.995), using the 24 `PosFeature` columns.
     - Draws interpolate linearly in log space between the predicted quantiles, with u clamped to [0.005, 0.995]. The outer 1% of each target's distribution is therefore cut off.
   - **position model (Ours):** `models/position_model.joblib`.
     - The range error comes from the 6-regime range model, and the az/el errors from the angle model. The two are drawn independently given the features.
     - They are combined by `add_3d_position_error`, at range `bistatic_range_m / 2`. On all 36,042 training rows, this formula reproduces `position_error_3d_m` exactly from ISAC's own component errors.
3. **Pooled W1** (`w1`): `scipy.stats.wasserstein_distance` between the 9,011 real errors and all 1,793,189 draws pooled.
4. **W1 null p** (`w1_null`).
   - Under the null hypothesis that the model is the true data-generating process, the real column is exchangeable with the 199 draw columns.
   - The 200 columns are pooled, and each is scored by its mean W1 to the other 199, computed as the mean absolute difference of sorted columns.
   - The p-value is one-sided: p = (1 + #{draw scores ≥ real score}) / 200, with floor 1/200 = 0.005.
5. **CRPS** (`crps_ensemble`): the fair ensemble estimator per target:

   CRPS = mean_j |x_j − y| − Σ_{j,k} |x_j − x_k| / (2m(m − 1)), with m = 199.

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

**Significance.** The W1 null floor is 1/200 = 0.005. A p at the floor means "above all 199 draw scores". With 199 draws, p can place the real column within its null rather than only against the null's maximum, and it depends much less on the seed. It does not by itself mean a large mismatch. With 9,011 targets, a W1 of a few centimetres can sit at the floor. Read the W1 in metres against the 3 m scale. CRPS and CRPSS have no p-value. Their CIs decide whether two models differ. Each model's CI is computed on its own, but on the same resamples, so models whose CIs overlap can still be reliably ordered. The paired comparison is not computed.

**Against the previous run.** The previous run (`2026-12-20_192741_9ea1730-dirty`) used 41 draws and the earlier models: Ours CRPS 0.1423 m, CRPSS 0.8544 [0.8380, 0.8699], W1 0.01717 m (p 0.333); B2 CRPSS 0.7958, W1 0.08228 m (p at its floor). This run changes the draw count and retrains both learned models, so expect movement by draw noise plus whatever the retrain changes. Climatology changes by draw noise only. The ranking climatology < B2 < Ours in CRPSS should hold, with non-overlapping CRPSS CIs for B2 and Ours. A change in Ours' CRPS beyond its CI width would point at the retrain, and the range and angle records (`range_w1`, `angle_w1`) should then show which component moved.

### Caveats

- **The point estimate can sit outside its own CI.** W1 is never negative, and resampling whole scenes adds mismatch. So when the true W1 is small, the bootstrapped W1 values sit above the full-sample value, and the percentile CI can lie entirely above the point estimate. The B = 20 run's loose output showed this for climatology: 0.0222 with CI [0.0228, 0.0575]. It is a property of the percentile method, not a code bug. CRPS is a mean and is not affected.
- **W1 null p floor** is 1/200 = 0.005, with steps of the same size. The number of draws is set by the c2st B (2B + 1).
- **Not comparable draw for draw with the 41-draw run** (`2026-12-20_192741`). Changing B changes every model's draws through the shared rng, so W1 and CRPS move by draw noise, and p is on a different grid (steps of 0.005 against 0.024).
- **Run time.** The W1 null scales with the square of the number of columns, and each bootstrap resample recomputes W1 on about 1.8 million pooled draws, so the run takes several times longer than at 41 draws.
- **CRPS with 199 draws.** The fair estimator removes the finite-ensemble bias in expectation for any m. More draws make each target's CRPS less noisy, but at 41 draws that noise was already small next to the CI, so CRPS and CRPSS should change only by draw noise.
- **B2's cut-off tails.** Clamping u to [0.005, 0.995] removes the extreme 1% of each target's distribution. This biases B2's pooled upper tail low and raises its CRPS for real outliers. Part of any W1 gap between B2 and Ours comes from this design choice, not only from B2's conditional fit. B2 is also probably capped rather than converged: in the check fit, 24 of 25 regressors stopped at 995–1000 of 1000 rounds (the 0.995 quantile at 540).
- **Climatology resamples more rows than Ours was fit on.** Climatology uses all 36,042 training-side rows. Ours was fit on the 28,866 fit rows. No held-out row is used by either.
- **Ours draws range and angle errors independently given the features.** W1 and CRPS of the 3D error see them only combined.
- **Model provenance (retrained).** `models/position_model.joblib` and B2 (`src/evaluation/baselines/models/quantile.joblib`) are retrained by `uv run python -m scripts.train` (its `position` and `baselines` groups, on the `retrain-extreme` branch) from `data/feature_cache_extreme/pos_features.csv`. Both use the same two drop-grouped splits as before: train / test, then fit / early stopping, `test_size = 0.2`, seed 42, giving 28,866 fit rows and 7,176 early-stopping rows. `models/train_manifest.json` and `src/evaluation/baselines/models/train_manifest.json` record the commit, environment, split and feature-file sha256. Check both files' sha256 in `spec.json` against them. Fitted values quoted here come from a check fit with the same code and recipe on 2026-12-21 (the fits are seeded and run on CPU); `spec.json` must confirm them.
- **What the retrain changes.** Two things change at once, so this run alone can't pin a difference on one of them:
  - **Encoding.** Isolated targets (no neighbour in the drop; 1,927 of the 9,011 test rows) now carry `nn_norm_range_sep` = `nn_norm_ang_sep` = 1000 instead of null. The range regime classifier and B2 see a large separation instead of a missing value. The slip model's closeness feature, exp(−separation / 5), is about 0 either way.
  - **The far+ fix.** The retrained range model stores its far+ quintile breaks at fit time (`far_plus_breaks`), and isolated targets fall in the most-separated quintile. The previous model sampled with the pre-fix rule (`legacy_far_plus_quintile` in `src/components/range/distributions.py`), which put isolated targets in quintile 1, the closest-neighbour pool. Isolated targets are rarely sampled into far+ (about 0.8 per pass over the test rows with the previous model), so this part should barely move pooled scores.
  - The test rows, the split and ISAC's errors are unchanged, and climatology resamples the same training errors.
- **Split reproducibility.** The held-out set is rebuilt from a polars hash. `data.md` should confirm the 9,011 rows, the cache hash and the polars version against `models/train_manifest.json`.

### Review notes

_Reviewer notes go here._

## 2. Spec

### Settings

| setting | value |
|---|---|
| n_draws | 199 |
| draws_from | 2 * n_null + 1 with n_null = 99 |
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
| null_p_floor | 0.005 |

### Data facts

| split | rows | n_scenarios | n_drops | targets_per_drop | role | n_isolated |
|---|---|---|---|---|---|---|
| train | 36042 | 5 | 17910 | 1: 9248, 2: 3076, 3: 2683, 4: 1922, 5: 981 | climatology resamples its errors | – |
| test | 9011 | 5 | 4478 | 1: 2295, 2: 792, 3: 679, 4: 465, 5: 247 | every W1, CRPS and CI is computed on these rows | 1927 |

### Models

| model | class | file | sha256 | modified |
|---|---|---|---|---|
| climatology | – | – | – | – |
| direct (B2) | QuantileErrorModel | src/evaluation/baselines/models/quantile.joblib | ecf8e8ac3126 | 2026-12-21T19:25:55 |
| position model | FullPositionModel | models/position_model.joblib | 9ab734efd311 | 2026-12-21T19:25:20 |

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
        995,
        998,
        1000,
        1000,
        1000,
        1000,
        999,
        1000,
        1000,
        1000,
        1000,
        1000,
        1000,
        1000,
        1000,
        1000,
        1000,
        1000,
        998,
        999,
        1000,
        998,
        999,
        1000,
        540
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
                111,
                96,
                91,
                75,
                108
              ],
              "bias": [
                0.0,
                0.04337468911080096,
                0.05777030828781346,
                0.016989157124702888,
                0.4829339818359988,
                0.10874933672248288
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
              "sampling": "empirical resampling per region + jitter (src/components/range/jitter.py), far+ resampled within nn_norm_range_sep quintiles, null separation set to the far+ pool's max"
            },
            "fitted": {
              "rows_per_region": {
                "sideband+": 182,
                "sideband-": 188,
                "far+": 673,
                "far-": 19,
                "near": 119
              },
              "far_plus_fill": 1000.0,
              "far_plus_breaks": [
                0.259283055972098,
                1.64668596279781,
                25.7644236355685,
                78.3915591653607
              ]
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
| feature_file | path: data/feature_cache_extreme/pos_features.csv, sha256: 875c159485473d1680eacd20e956a44be1d2f3bc409fd5e05e1c8df126c24176 |
| split | method: GroupShuffleSplit by (scenario_id, drop_id) via group_split, test_size: 0.2, random_state: 42 |

### Environment

| key | value |
|---|---|
| commit | 42134dc (retrain-extreme) |
| uncommitted changes | yes, 17 files, sha256 c31584bd246c |
| untracked files | 8 |
| python | 3.12.3 |
| packages | numpy 2.5.2, polars 1.44.1, scikit-learn 1.9.0, lightgbm 4.7.0.99, plotly 7.0.0, kaleido 1.5.2, scipy 1.18.1, shap 0.52.0 |
| platform | Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| timestamp | 2026-12-21T20:31:39 |

### Data and split (agent)

#### Dataset

- **Loader:** `load_pos()` from `src/data/load.py`, which now reads `CACHE_PATH` = `data/feature_cache_extreme/`.
- **File:** `data/feature_cache_extreme/pos_features.csv`, sha256 `875c15948547…` (`spec.json` extra.feature_file). This matches the data sha256 in both `models/train_manifest.json` (position) and `src/evaluation/baselines/models/train_manifest.json` (quantile), so all three models here were trained on this file.
- **One row is one detected target.**
  - The real value scored is ISAC's `position_error_3d_m`. The features are used only by the models to make their draws.
- **Isolated targets.** 1,927 test targets have no neighbour (`spec.json` data.test.n_isolated). In this cache their `nn_norm_range_sep` and `nn_norm_ang_sep` are 1000, not null as in the previous run's cache (`data/feature_cache/`). The rows, keys and every other column are the same.

#### Split

- **Method:** `group_split(..., return_tags = True)`, a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42` (`spec.json` extra.split).
- **Training side (36,042 rows):** used only by climatology, which resamples its `position_error_3d_m`. B2 and the position model are loaded from file. `scripts.train` fit them on a second group split of this side: 28,866 fit rows and 7,176 early-stopping rows (both manifests). The test side was held out.
- **Test side (9,011 rows):** every W1, CRPS and CI is computed on these rows (`spec.json` data.test.role).
- **Inside the test:** 1000 scene-bootstrap resamples (`bootstrap_seed = 42`, groups (`scenario_id`, `drop_id`)), the same resamples for every model. The W1 null pools the real column with the 199 draw columns; it has no resampling.

#### Groups and seeds

- **Groups:** the split and the scene bootstrap both group by a polars hash of (`scenario_id`, `drop_id`), with polars 1.44.1, the same as both training manifests.
- **Split seed:** `random_state = 42`.
- **Draw seed:** `default_rng(42)`, shared by climatology, direct (B2) and the position model, in that order.
  - Each model gets **199 draws** per target (`spec.json` settings.n_draws, from 2 · 99 + 1). The previous run had 41.
  - These are the same draws as `position_error/c2st` and `position_error/slices` of the same invocation.
- **Bootstrap seed:** 42, percentile CIs at α = 0.05.
- **W1 null:** one-sided, p = (1 + #{draw score ≥ real score}) / 200, floor 0.005 (settings.null_p_floor).

#### Scenario breakdown

| split | rows | scenarios | drops | drops with 1 / 2 / 3 / 4 / 5 targets |
|---|---|---|---|---|
| train | 36,042 | 5 | 17,910 | 9,248 / 3,076 / 2,683 / 1,922 / 981 |
| test | 9,011 | 5 | 4,478 | 2,295 / 792 / 679 / 465 / 247 |

These are identical to the previous run's data facts and to the manifests' held-out test entry. 1,927 test rows are isolated (`spec.json` data.test.n_isolated).

#### Models

I checked each sha256 below against the file on disk after the run (all match). The manifests record the feature file's sha256 but not the model files' own.

- **climatology:** no file. It resamples each test target's 199 draws from the 36,042 training-side `position_error_3d_m` values, independently of the features. It is the CRPSS reference.
- **direct (B2):** `QuantileErrorModel` from `src/evaluation/baselines/models/quantile.joblib`, sha256 `ecf8e8ac3126…`, modified 2026-12-21T19:25:55. Refit by `scripts.train`'s `baselines` group on the extreme cache.
  - 25 quantile regressors on log error, τ from 0.005 to 0.995. Best iterations (`spec.json`): 24 of 25 at 995–1000 of their 1000-round cap, the 0.995 quantile at 540.
- **position model:** `FullPositionModel` from `models/position_model.joblib`, sha256 `9ab734efd311…`, modified 2026-12-21T19:25:20. Refit by `scripts.train`'s `position` group.
  - Regime classifier best iterations 111, 96, 91, 75, 108; bias [0, 0.0434, 0.0578, 0.0170, 0.4829, 0.1087]; far+ breaks 0.2593, 1.647, 25.76, 78.39 with `far_plus_fill` 1000. These are the check-fit values the context quotes: outside this record I compared the retrained model's full `describe()` with the check fit's, and they are identical.

#### Notes

- **The run came from a working tree with uncommitted changes**, but only retrained model files, manifests and record pointers. The code is commit `42134dc`.
- **The manifests don't record model-file sha256.** The context asked for the spec hashes to be checked against the manifests. I checked them against the files on disk instead (see Models).
- **Invocation.** The run was started as `uv run python -m scripts.position_testing --n-null 99`, together with `position_error/c2st` and `position_error/slices`. `spec.json` settings.n_draws = 199 confirms `--n-null 99` was given.

## 3. Results

### Headline numbers

| model | w1 | w1_lo | w1_hi | crps | crps_lo | crps_hi | crpss | crpss_lo | crpss_hi | w1_null_p |
|---|---|---|---|---|---|---|---|---|---|---|
| climatology | 0.02018 | 0.02199 | 0.05743 | 0.9832 | 0.9587 | 1.01 | 0 | 0 | 0 | 0.73 |
| direct (B2) | 0.08094 | 0.06438 | 0.09922 | 0.1975 | 0.1814 | 0.2151 | 0.7991 | 0.7847 | 0.8125 | 0.005 |
| position model | 0.01766 | 0.01502 | 0.0344 | 0.1421 | 0.1244 | 0.1599 | 0.8555 | 0.8397 | 0.8708 | 0.265 |

### Tables

CSV files are kept locally and not committed.

- [scores](tables/scores.csv) : 12 rows
- [table_v](tables/table_v.csv) : 3 rows

### Figures

![Real 3D error's mean W1 to the 199 climatology draws against each draw's mean W1 to the others](figures/w1_null_climatology.png)

![Real 3D error's mean W1 to the 199 direct (B2) draws against each draw's mean W1 to the others](figures/w1_null_direct_b2.png)

![Real 3D error's mean W1 to the 199 position model draws against each draw's mean W1 to the others](figures/w1_null_position_model.png)

![ISAC 3D error against each model's pooled draws (0.1% to 99.9% of ISAC)](figures/marginals.png)

## 4. Analysis (agent)

### Summary

After the retrain, with 199 draws per target, Ours (the position model) is still the best of the three on both measures:
- **CRPS:** 0.1421 m [0.1244, 0.1599], against 0.1975 m [0.1814, 0.2151] for B2 and 0.9832 m for climatology.
- **CRPSS:** 0.8555 [0.8397, 0.8708] against B2's 0.7991 [0.7847, 0.8125]. The CIs don't overlap.
- **Pooled W1:** 0.01766 m, with null p = 0.265, so Ours' marginal is consistent with its own sampling noise.

B2's W1 (0.08094 m) is at the null floor (0.005). Every number moved by less than its CI width from the previous run, so the retrain changed nothing material here.

### Against expectation

From `tables/table_v.csv`:

| model | W1 (m) [95% CI] | W1 null p | CRPS (m) [95% CI] | CRPSS [95% CI] |
|---|---|---|---|---|
| climatology | 0.02018 [0.02199, 0.05743] | 0.730 | 0.9832 [0.9587, 1.010] | 0 (ref.) |
| direct (B2) | 0.08094 [0.06438, 0.09922] | 0.005 (floor) | 0.1975 [0.1814, 0.2151] | 0.7991 [0.7847, 0.8125] |
| position model | 0.01766 [0.01502, 0.03440] | 0.265 | 0.1421 [0.1244, 0.1599] | 0.8555 [0.8397, 0.8708] |

- **Climatology: small W1, p not small, CRPSS 0.** Confirmed: W1 0.02018 m, p 0.730, CRPSS 0 by construction. Its CRPS of 0.9832 m is about seven times Ours'.
- **Ours has a lower CRPS than B2.** Confirmed: 0.1421 against 0.1975 m, 28% lower. The CRPSS CIs are disjoint: [0.8397, 0.8708] against [0.7847, 0.8125].
- **Ours' W1 is close to climatology's.** Confirmed, and lower: 0.01766 against 0.02018 m.
- **B2's W1 can be larger because of its interpolated, tail-clamped quantiles.** Confirmed: 0.08094 m, about 4.6 times Ours', with p at the floor.
- **A bad model has a CRPSS near 0, or a W1 well above climatology's with p at the floor.** None of the three. B2's W1 is at the floor, but its CRPSS is 0.80.
- **Against the previous run: ranking holds, CRPSS CIs stay disjoint, Ours' CRPS moves by less than its CI width.** Confirmed. Ours' CRPS changed by −0.0002 m against a CI width of 0.036 m (see Change since last run).

### Effect size vs significance

- **Ours, W1 p = 0.265.** Not small. The pooled 3D error of Ours is consistent with its own draws. The effect is 1.8 cm against a median of about 3 m.
- **B2, W1 p = 0.005 (floor).** The real column scores above all 199 draw columns. The effect is 8.1 cm, about 2.7% of a 3 m median, small in the bulk and concentrated in the upper tail (`position_error/cdf`). With 41 draws its p was also at the floor (0.024), so the finer floor changes the resolution, not the verdict.
- **Climatology, W1 p = 0.730.** Consistent by construction, and not evidence of a good model, given its CRPS.
- **CRPS and CRPSS have no p-value.** The CRPSS CIs of Ours and B2 are disjoint even though each is computed separately, so Ours being better per target is solid. In metres, Ours' gain over B2 is 0.055 m of CRPS per target.

### Change since last run

The previous run is `2026-12-20_192741_9ea1730-dirty`. It is not an exact rerun: the draw count went from 41 to 199, the feature cache changed (isolated separations null → 1000), and B2 and Ours were retrained.

| model | W1 (m) | W1 p | CRPS (m) | CRPSS |
|---|---|---|---|---|
| climatology | 0.02218 → 0.02018 | 0.619 → 0.730 | 0.9773 → 0.9832 | 0 → 0 |
| direct (B2) | 0.08228 → 0.08094 | 0.024 → 0.005 | 0.1995 → 0.1975 | 0.7958 → 0.7991 |
| position model | 0.01717 → 0.01766 | 0.333 → 0.265 | 0.1423 → 0.1421 | 0.8544 → 0.8555 |

- **Climatology** changes only through its draws (more of them, same training errors). Its CRPS moved by 0.0058 m, inside its CI (width 0.051 m). Its W1 p is on a different grid (steps of 0.005 against 0.024).
- **B2** improved slightly: CRPS −0.0020 m, CRPSS +0.0032, well inside their CIs. Its p moved to the new, lower floor.
- **Ours** is effectively unchanged: CRPS −0.0002 m, CRPSS +0.0011, W1 +0.0005 m. The shifts are a few percent of the CI widths.
- **So the retrain had no measurable effect on the 3D scores.** That fits the context's expectation: the new encoding changes the inputs of the regime classifier and B2 only for isolated targets, and the far+ fix touches about 0.8 draws per pass over the test rows.

### Concerns and anomalies

- **Climatology's point W1 is outside its CI.** It is 0.02018 against [0.02199, 0.05743] (computed note): the percentile bootstrap's upward bias for a W1 near 0, as the context predicted. Ours' point estimate also sits near the bottom of its CI (0.01766 in [0.01502, 0.03440]). The W1 CIs shouldn't be quoted as symmetric.
- **B2 is probably capped, not converged.** 24 of its 25 regressors stopped at 995–1000 of 1000 rounds. Its CRPS gap to Ours may partly be a training-budget effect.
- **Paper numbers in Table V (3D rows) and its text need updating** from this run. The ranking and every qualitative claim hold. See Next steps for the specific values.
- **Run from a working tree with uncommitted changes,** only retrained models, manifests and record pointers. The code is commit `42134dc`.

### Next steps

1. **Update Table V's 3D rows and caption** to this run: climatology W1 0.020, p 0.730, CRPS 0.983; quantile regressor W1 0.081, p 0.005, CRPS 0.198, CRPSS 0.799 [0.785, 0.812]; proposed W1 0.018, p 0.265, CRPS 0.142, CRPSS 0.856 [0.840, 0.871]. The caption's "41 draws" becomes 199. In the text: climatology's "W1 of 0.022 m" → 0.020 m and "CRPS 0.977 m" → 0.983 m; the gain over quantile regression "approximately 29 %" → 28 %; Ours' "lowest marginal W1 (0.019 m)" → 0.018 m; "p = 0.333" → 0.265; quantile regression's "p = 0.024" → 0.005. The "85.5 %" reduction against climatology still holds (CRPSS 0.8555).
2. **Switch the W1 CI to a basic (pivotal) interval** in `score_models`, so no point estimate falls outside its interval. Carried over from the previous run.
3. **Refit B2 with a larger round budget** (`num_boost_round` = 3000), to check Ours' CRPS lead against a converged B2.

### Review notes

_Reviewer notes go here._
