# position_error / cdf : 2026-12-20_233651_9ea1730-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-20T23:29:32 | 2026-12-20T23:35:05 |
| Data and split | written | claude-opus-5-5 | 2026-12-20T23:37:47 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-20T23:37:47 | 2026-12-21T22:40:07 |

| key | value |
|---|---|
| created | 2026-12-20T23:36:51 |
| previous run | 2026-12-20_192812_9ea1730-dirty |
| exact rerun of | – |

**Computed notes**

- Run from a working tree with uncommitted changes (spec.json environment.git lists the changed files).

## 1. Context

### What

This test draws one figure: the empirical CDF of ISAC's 3D position error on the held-out targets, with the pooled CDFs of the position model (Ours), climatology and the quantile regressor (B2) overlaid on it. The figure is the paper's visual summary of how well each model reproduces the distribution of position error. It is purely visual. The test computes no percentiles, distances, test statistics or p-values.

The figure compares only the pooled error distribution. It cannot tell a model that gets each target right from one that only gets the overall mix right. That is the job of `position_error/w1_crps` (CRPS) and `position_error/c2st`.

### How

`scripts/cdf.py` runs on its own, with its own draws.

1. **Data and split.**
   - `load_pos()` reads `data/feature_cache/pos_features.csv`. One row is one detected target.
   - `group_split(..., test_size = 0.2, random_state = 42)` is grouped by scene (`scenario_id`, `drop_id`). It is the split the position model and B2 were trained with.
   - The ISAC curve is `position_error_3d_m` on the held-out targets (9,011 in the current cache).
2. **Model draws** (`build_curves` → `cached_models`).
   - **N_DRAWS = 50** 3D errors per test target, from one `default_rng(42)` shared by the three models in the order climatology, direct (B2), position model.
   - These are the same three models as in `position_error/w1_crps`. `cached_models` labels B2 "direct (B2)", and the script relabels it "quantile regressor".
   - Each model's curve pools all its draws: 50 per target, 450,550 for 9,011 targets.
3. **Figure** (`plot_cdf`). One matplotlib figure, `cdf_3d_error`, with four ECDF lines:
   - ISAC (truth): black, solid
   - position model: blue, solid
   - quantile regressor: orange, dashed
   - climatology: green, dotted

   The x axis is linear, from 0 m to the largest 99.9th percentile across the four curves, so the far tail is off the plot. The subtitle gives the number of test targets, drops and scenarios, and the draw count.
4. **What is stored.**
   - in the record: the figure as PNG, plus the data, split and model facts (feature-file hash, split settings, per-split counts, model files and hashes)
   - as a loose file: the paper's PDF copy, `results/position_error/cdf_3d_error.pdf`

   The record has no tables and no headline numbers.

### Expectation

The figure is read by eye. The thing to look at is the horizontal gap between a model's curve and ISAC's at a given CDF level, in metres, set against ISAC's own scale (a median of about 3 m).

**Climatology** resamples the training-side errors, so its curve lies on ISAC's up to the shift between training and test, by construction. That is expected, and it is not evidence that climatology is a good model. It shows how close "matching the marginal" can get.

**Ours** should lie on or very close to ISAC's curve through the bulk and up to about the 95% level. Above that, the range model's far regimes and the angle slips set the tail. A visible gap there points to the tail regimes, such as far+ or far−, or to slip sizes.

**B2** should be close in the middle. Its quantiles are clamped at 0.5% and 99.5% for each target, which can pull in the pooled upper tail. Its curve is the most likely to reach 1 before ISAC's does.

**A bad model** has a curve visibly off ISAC's in the bulk, between roughly the 50% and 90% levels, or a tail that separates by a metre or more.

### Caveats

- **No numbers, no CI, no test.** Any gap has to be judged by eye. ISAC's curve comes from about 9,000 targets that are correlated within scenes, so its upper tail (above about 99%) rests on fewer than 100 targets and is noisy. The model curves rest on about 450,000 draws and are much smoother. A small wiggle between them in the far tail is not evidence of a mismatch.
- **Marginal only.** A model can match the curve while putting large errors on the wrong targets. Climatology does this by construction. Read this figure alongside `w1_crps` (CRPS) and `c2st`.
- **The draws differ from the other position tests.** This test uses 50 draws, while `w1_crps`, `slices` and `c2st` use 41, so the model curves are not built from the same samples as those tests.
- **The x axis is clipped** at the largest 99.9th percentile, so the most extreme errors are not shown.
- **Shared model caveats.** These are as in `position_error/w1_crps` and `c2st`:
  - B2's tails are clamped, and it is probably capped rather than converged.
  - Ours' isolated far+ targets draw from the closest-neighbour pool.
  - Climatology resamples all training-side rows.
- **This split is not the detection split.** The test set here is a separate group split of the detected targets. It is not the detected subset of the detection test set.
- **Change from the earlier version of this test.** Earlier runs (latest `2026-12-20_192812`) also stored a percentile table, a figure with only ISAC and Ours, computed notes, and loose CSVs of the ECDF points. None of these is produced now, so runs from this version have no headline numbers to compare with those runs.

### Review notes

_Reviewer notes go here._

## 2. Spec

### Settings

| setting | value |
|---|---|
| n_draws | 50 |
| draw_seed | 42 |
| draw_order | climatology, direct (B2), position model |
| curves | ISAC (truth), position model, quantile regressor, climatology |
| x_axis | linear, clipped at the largest 99.9th percentile across curves |

### Data facts

| split | rows | n_scenarios | n_drops | targets_per_drop | role |
|---|---|---|---|---|---|
| train | 36042 | 5 | 17910 | 1: 9248, 2: 3076, 3: 2683, 4: 1922, 5: 981 | climatology resamples its errors |
| test | 9011 | 5 | 4478 | 1: 2295, 2: 792, 3: 679, 4: 465, 5: 247 | ISAC curve, and the features every model draws for |

### Models

| model | class | file | sha256 | modified |
|---|---|---|---|---|
| climatology | – | – | – | – |
| quantile regressor | QuantileErrorModel | src/evaluation/baselines/models/quantile.joblib | fffb238685bd | 2026-12-19T18:35:11 |
| position model | FullPositionModel | models/position_model.joblib | b732d71b22d5 | 2026-12-19T20:34:18 |

<details><summary>model settings</summary>

```json
{
  "climatology": {
    "role": "training side 3D errors resampled with replacement, no features"
  },
  "quantile regressor": {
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
    "role": "B2, quantile GBM straight from features to 3D error, tails clamped to [0.005, 0.995]"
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
| uncommitted changes | yes, 21 files, sha256 c427b14e4e32 |
| untracked files | 8 |
| python | 3.12.3 |
| packages | numpy 2.5.2, polars 1.44.1, scikit-learn 1.9.0, lightgbm 4.7.0.99, plotly 7.0.0, kaleido 1.5.2, scipy 1.18.1, shap 0.52.0 |
| platform | Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| timestamp | 2026-12-20T23:36:51 |

### Data and split (agent)

#### Dataset

- **Loader:** `load_pos()` from `src/data/load.py`.
- **File:** `data/feature_cache/pos_features.csv`, sha256 `0d44443503fc7f0cc3e1ea511211457b8cbe37381b107628d112b5176b006cfb` (`spec.json` extra.feature_file). This is the default cache, in which isolated targets have a null `nn_norm_range_sep`.
- **One row is one detected target.** The ISAC curve is its `position_error_3d_m`.
- **Model inputs:** the models draw for each test row from its 24 `PosFeature` columns (`spec.json` models.quantile regressor.settings.features).

#### Split

- **Method:** `group_split(..., return_tags = True)`, a single `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42` (`spec.json` extra.split). It is the split the position model and B2 were trained with.
- **Training side (36,042 rows):** used in this run only by climatology, which resamples its `position_error_3d_m` values. B2 and the position model were fit on this side earlier and are loaded from file.
- **Test side (9,011 rows):** gives the ISAC curve, and every model draws for these rows.
- **Inside the test side:** no folds and no resampling. Each model draws 50 times per test row, and its curve pools all 450,550 draws.

#### Groups and seeds

- **Split groups:** a polars hash of (`scenario_id`, `drop_id`). This run used polars 1.44.1 (`spec.json` environment.packages).
- **Split seed:** `random_state = 42`.
- **Draw seed:** one `default_rng(42)`, shared by the three models in the order climatology, direct (B2), position model (`spec.json` settings.draw_order). Each model draws 50 times per row (`settings.n_draws`).
- There are no other seeds: the figure involves no bootstrap, null or discriminator.

#### Scenario breakdown

From `spec.json` data:

| split | rows | scenarios | drops | drops with 1 / 2 / 3 / 4 / 5 targets |
|---|---|---|---|---|
| train | 36,042 | 5 | 17,910 | 9,248 / 3,076 / 2,683 / 1,922 / 981 |
| test | 9,011 | 5 | 4,478 | 2,295 / 792 / 679 / 465 / 247 |

All 5 scenarios appear on both sides, so the split holds out drops, not scenarios. This is a separate split of the detected targets, not the detected subset of the detection tests' 9,914-target test set.

#### Models

- **climatology:** no file. Each draw resamples, with replacement, one of the 36,042 training-side `position_error_3d_m` values, ignoring the features.
- **quantile regressor (B2):** `QuantileErrorModel` from `src/evaluation/baselines/models/quantile.joblib`.
  - sha256 `fffb238685bd2c5f7887397fe8603bde9d0a161fbc3b845129716a23cbba1b00`, modified 2026-12-19T18:35:11.
  - 25 LightGBM quantile regressors on log error, at τ = 0.005 … 0.995, each capped at 1000 rounds. Best iterations range from 602 (τ = 0.995) to 1000.
  - Fit on the training side; the test side was held out.
- **position model (Ours):** `FullPositionModel` from `models/position_model.joblib`.
  - sha256 `b732d71b22d5279efc133ec6e10059a9892677cd709a3c21e669cbc2b1922415`, modified 2026-12-19T20:34:18.
  - Range model: a regime classifier with 5 cross-fitted models (best iterations 100, 92, 98, 99, 118). The bulk regression has 27,513 residuals. The non-bulk pools have sideband+ 182, sideband− 188, far+ 673, far− 19 and near 119 rows.
  - Angle model: grid quantization (ngrid 32) plus sampled slips.
  - Trained by `scripts/train.py` on the training side; the test side was held out.

#### Notes

- **The run used the committed far+ sampling code, not the far+ fix in the working tree.** After the context was written, the far+ null-separation fix was added to `src/components/range/distributions.py`. The saved position model predates that fix and can't sample with it. For this run, `distributions.py` was restored to the committed version, and the fix was reapplied afterwards. `spec.json` environment.git.changed_files does not list `distributions.py`, which confirms the run used the committed version. As a result, isolated test targets assigned to far+ draw from the closest-neighbour quintile, as the context's caveat says.
- **`data`, `models` and `extra` in `spec.json` are identical to the previous run's** (`2026-12-20_192812`). The figure `cdf_3d_error.png` is byte-identical to that run's `cdf_3d_error_all.png`, so the two runs drew the same values.
- **The loose PDF** `results/position_error/cdf_3d_error.pdf` was written by this run. The older `cdf_3d_error_all.pdf` and `cdf_3d_error_model.pdf` in the same folder come from the previous version of the test, with the same timestamp as run `2026-12-20_192812`.
- **The working tree had uncommitted changes** (commit `9ea1730`, dirty), including the rewrite of `scripts/cdf.py`.
- Every count, hash and setting above was checked against `spec.json`.

## 3. Results

### Headline numbers

_None._

### Figures

![ECDF of 3D error: ISAC (truth), position model, quantile regressor, climatology, x axis clipped at the largest 99.9th percentile](figures/cdf_3d_error.png)

## 4. Analysis (agent)

### Summary

All four curves lie on top of one another through the bulk of the distribution, up to about 5 m. Ours (the position model) and climatology cannot be told apart from ISAC anywhere on the plot. The quantile regressor (B2) is the only curve that visibly separates: it sits above the others between about 5 and 9 m, so it reaches 1 too early and has too short an upper tail.

### Against expectation

The figure has no numbers of its own. It is byte-identical to `cdf_3d_error_all.png` from run `2026-12-20_192812` (same data, models, seeds and code path), so where a number helps, I quote that run's `tables/percentiles.csv`, which describes exactly these curves.

- **Climatology lies on ISAC's curve.** Confirmed by eye over the whole plot. In the previous run's table it is within 0.045 m of ISAC up to the 95th percentile, and 0.647 m below at the 99th (9.950 m against 10.597 m). As the context says, this is by construction and is not evidence that climatology is a good model.
- **Ours lies on or very close to ISAC's curve up to about the 95% level.** Confirmed: the blue line is hidden under the black one everywhere on the plot. In the previous run's table, Ours is within 0.015 m of ISAC at the 50th, 67th, 90th and 95th percentiles (+0.0014, +0.0032, +0.0061, +0.0148 m). At the 99th it is 0.661 m below ISAC. Climatology is short by almost the same amount there, so the gap tracks the difference between the training and test tails, not a fault in the tail regimes.
- **B2 is the most likely to reach 1 before ISAC.** Confirmed. The dashed orange line is the one curve visibly above the rest, from about 5 m to about 9 m. In the previous run's table it is 0.098 m short at the 90th percentile, 0.245 m short at the 95th and 2.362 m short at the 99th (8.235 m against 10.597 m).
- **A bad model is off in the bulk, or its tail separates by a metre or more.** No curve is off in the bulk. B2's tail separates by more than 2 m at the 99th percentile, which meets this description.

### Effect size vs significance

There is no p-value. The effect size is the horizontal gap between curves in metres.
- **Ours and climatology:** a gap of at most about 1.5 cm below the 95% level, which can't be seen on the plot and doesn't matter for errors of 3–6 m.
- **B2:** the gap is visible between about 5 and 9 m. On this linear axis, which runs to about 19 m, the 99th-percentile gaps (about 0.65 m for Ours and climatology, 2.4 m for B2) are squeezed into the top 1% of the y axis. They are hard to read from the figure itself.

### Change since last run

The previous run (`2026-12-20_192812`) used the earlier version of this test, with a percentile table and two figures. Neither run has headline numbers, so the change table is empty. The draws are unchanged: `spec.json` data, models and extra match, and this run's figure is byte-identical to the previous run's figure with all four curves. The only differences are what is stored: one figure instead of two, and no percentile table, notes or ECDF-point CSVs.

### Concerns and anomalies

- **This run used the far+ sampling code from before the fix.** The saved position model can't sample with the fix until it's retrained, so `distributions.py` was reverted to the committed version for the run (see `data.md` Notes). Isolated test targets assigned to far+ therefore draw from the closest-neighbour quintile. Earlier we estimated this affects about 1 draw in 10,000, which can't move a pooled CDF visibly. But the figure must be regenerated after retraining so that it cites the fixed model.
- **The tail can't be read from this figure.** With a linear x axis out to the 99.9th percentile, everything above the 95% level is compressed against the top of the plot. The difference between B2 and the others shows; the shared shortfall of about 0.65 m at the 99th percentile for Ours and climatology does not.
- **Stale loose files:** `results/position_error/cdf_3d_error_all.pdf` and `cdf_3d_error_model.pdf` from the previous version of the test are still next to this run's `cdf_3d_error.pdf`. The first is the same figure under its old name.
- **The working tree had uncommitted changes** (commit `9ea1730`, dirty).

### Next steps

1. **Retrain the position model with the far+ fix** (`scripts/train.py --only position`), then rerun this test so the paper figure cites the fixed model.
2. **Make the tail readable,** if the paper needs it: add a second panel or an inset with a log-scale 1 − CDF (survival function) for the upper tail. This needs the context updated, since it changes what the test draws.
3. **Delete or archive** `results/position_error/cdf_3d_error_all.pdf` and `cdf_3d_error_model.pdf`, so only this run's `cdf_3d_error.pdf` is picked up for the paper.

### Review notes

_Reviewer notes go here._
