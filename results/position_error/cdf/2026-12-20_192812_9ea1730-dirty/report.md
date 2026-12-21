# position_error / cdf : 2026-12-20_192812_9ea1730-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-20T19:20:38 | 2026-12-20T19:24:32 |
| Data and split | written | claude-opus-5-5 | 2026-12-20T19:32:08 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-20T19:33:38 | 2026-12-20T20:01:19 |

| key | value |
|---|---|
| created | 2026-12-20T19:28:12 |
| previous run | – |
| exact rerun of | – |

**Computed notes**

- climatology: largest |percentile - ISAC| at p99: -0.647 m (-6.1% of ISAC's 10.597 m).
- quantile regressor: largest |percentile - ISAC| at p99: -2.362 m (-22.3% of ISAC's 10.597 m).
- position model: largest |percentile - ISAC| at p99: -0.660 m (-6.2% of ISAC's 10.597 m).
- Run from a working tree with uncommitted changes (spec.json environment.git lists the changed files).

## 1. Context

### What

This test compares the distribution of 3D position error that each model produces with ISAC's, as empirical CDFs and as a table of percentiles (50th, 67th, 90th, 95th and 99th). The models are climatology, the quantile regressor (B2) and Ours. It is descriptive: there is no test statistic and no p-value. The CDF figures are the paper's visual summary of the position error, and the percentiles give the error a reader can expect at each level.

The CDF compares only the pooled error distribution. It cannot tell a model that gets each target right from one that only gets the overall mix right. That is the job of `position_error/w1_crps` (CRPS) and `position_error/c2st`.

### How

`scripts/cdf.py` runs on its own, with its own draws.

1. **Data and split.**
   - `load_pos()` reads `data/feature_cache/pos_features.csv`.
   - `group_split(..., test_size = 0.2, random_state = 42)` is grouped by (`scenario_id`, `drop_id`).
   - The real curve is `position_error_3d_m` on the 9,011 held-out targets. The figure subtitle states 9,011 elements, 4,478 drops and 5 scenarios.
2. **Models** (`cached_models`). **N_DRAWS = 50** per target, from one `default_rng(42)` in the order climatology, direct (B2), position model.
   - These are the same three models as in `position_error/w1_crps`. B2 is relabelled "quantile regressor" in the figures.
   - The draw count differs from `w1_crps` (41), so the draws are not the same as that test's, even with the same seed.
   - Each model's curve pools all 450,550 draws.
3. **Percentiles.**
   - `np.percentile` with linear interpolation gives the 50th, 67th, 90th, 95th and 99th percentiles for ISAC (9,011 values) and for each model (450,550 values).
   - The converted script adds each model's difference from ISAC at each percentile, in metres and as a fraction of ISAC's value. These are computed from the same percentiles, not a new statistic.
4. **Figures.** Two ECDF figures in matplotlib:
   - `cdf_3d_error_model`: ISAC and Ours only
   - `cdf_3d_error_all`: ISAC and all three models

   Both have a linear x axis clipped at the largest 99.9th percentile across the curves, so the far tail is off the plot.
5. **What is stored.**
   - in the record: the percentile table with the differences, the two figures as PNG, and computed notes (the largest absolute difference from ISAC per model, and at which percentile)
   - as loose files in `results/position_error/` (they used to go to `results/position/`): the paper's PDF figures and the raw ECDF points behind each figure (`cdf_3d_error_*.csv`, about 1.4 million rows). These are too large for the record.

### Expectation

**Effect size is the percentile difference in metres.** Read it against ISAC's own percentiles. On the training side these are about 2.96 m (50th), 3.72 m (67th), 5.27 m (90th), 6.12 m (95th) and 9.85 m (99th). The held-out values are in the run.

**Climatology** resamples the training errors, so its percentiles match ISAC's up to the shift between training and test, by construction. Its curve lying on ISAC's is expected, and is not evidence that it is a good model. It is the reference for how close "matching the marginal" can get.

**Ours** should be within a few tenths of a metre of ISAC up to the 95th percentile. That is consistent with its pooled W1, which is small compared with the 3 m median. The 99th percentile is where the range model's far regimes and the angle slips act. A gap there points to the tail regimes, such as far+ or far−, or to slip sizes.

**B2.** Its percentiles should be close in the middle. Its interpolated quantiles, clamped at 0.5% and 99.5% per target, can lower the pooled upper tail. Expect its 99th percentile to be the most likely to fall short of ISAC's.

**A bad model** has a curve visibly off ISAC's in the bulk, between the 50th and 90th percentiles, or a 99th-percentile gap of a metre or more.

### Caveats

- **No CI and no test.** ISAC's percentiles come from 9,011 targets that are correlated within scenes. Its 99th percentile rests on about 90 targets above it, so a difference of a few tenths of a metre at the 99th percentile can be sampling noise in ISAC's value. The model percentiles come from 450,550 draws, and their Monte Carlo noise is much smaller. Nothing here quantifies ISAC's sampling noise.
- **Marginal only.** A model can match every percentile while putting large errors on the wrong targets. Climatology does this by construction. Pair this test with `w1_crps` (CRPS) and `c2st`.
- **The draws differ from the other position tests.** With 50 draws here and 41 in `w1_crps`, `slices` and `c2st` (at B = 20), the model curves are not built from the same samples. Small differences between this test's percentiles and anything derived from `w1_crps`' draws are expected.
- **The plot's x axis is clipped** at the largest 99.9th percentile, so the extreme tail (ISAC's training maximum is 22.4 m) is not shown. The percentile table stops at the 99th.
- **Shared model caveats.** These are as in `position_error/w1_crps` and `c2st`:
  - B2's tails are clamped and it is probably capped rather than converged.
  - Ours' isolated far+ targets draw from the closest-neighbour pool.
  - Climatology resamples all 36,042 training-side rows.
- **Split reproducibility.** `data.md` should confirm the 9,011 rows, the cache hash and the polars version against `models/train_manifest.json`.

### Review notes

_Reviewer notes go here._

## 2. Spec

### Settings

| setting | value |
|---|---|
| n_draws | 50 |
| draw_seed | 42 |
| draw_order | climatology, direct (B2), position model |
| percentiles | 50, 67, 90, 95, 99 |
| percentile_method | numpy linear interpolation |
| x_axis | linear, clipped at the largest 99.9th percentile across curves |
| figures | cdf_3d_error_model: ISAC (truth), position model, cdf_3d_error_all: ISAC (truth), position model, quantile regressor, climatology |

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
| uncommitted changes | yes, 21 files, sha256 d30b49344fb1 |
| untracked files | 8 |
| python | 3.12.3 |
| packages | numpy 2.5.2, polars 1.44.1, scikit-learn 1.9.0, lightgbm 4.7.0.99, plotly 7.0.0, kaleido 1.5.2, scipy 1.18.1, shap 0.52.0 |
| platform | Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| timestamp | 2026-12-20T19:28:12 |

### Data and split (agent)

#### Dataset

- **Loader:** `load_pos()` reads `data/feature_cache/pos_features.csv`, sha256 `0d44443503fc7f0cc3e1ea511211457b8cbe37381b107628d112b5176b006cfb`. This matches `models/train_manifest.json`.
- **One row is one detected target.** The ISAC curve is `position_error_3d_m` on the 9,011 test targets. Each model curve pools 50 draws per test target, 450,550 values.

#### Split

- **Method:** `group_split(..., return_tags = True)`, a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42`.
- **Training side (36,042 rows):** used only by climatology, which resamples its errors.
- **Test side (9,011 rows):** used for the ISAC curve, and as the features each model draws for.
- **No folds and no resampling.**

#### Groups and seeds

- **Groups:** the split groups by a polars hash of (`scenario_id`, `drop_id`), with polars 1.44.1, the same as the manifest.
- **Split seed:** `random_state = 42`.
- **Draw seed:** `default_rng(42)`, used in the order climatology, direct (B2), position model, with **50 draws** each (`spec.json` settings.n_draws). Because the draw count differs (50 against 41), these draws are not the ones used by `position_error/w1_crps`, `slices` or `c2st`.

#### Scenario breakdown

| split | rows | scenarios | drops | drops with 1 / 2 / 3 / 4 / 5 targets |
|---|---|---|---|---|
| train | 36,042 | 5 | 17,910 | 9,248 / 3,076 / 2,683 / 1,922 / 981 |
| test | 9,011 | 5 | 4,478 | 2,295 / 792 / 679 / 465 / 247 |

The figure subtitle states 9,011 elements, 4,478 drops and 5 scenarios, which agrees with the table.

#### Models

- **climatology:** no file. It resamples the training-side 3D errors.
- **quantile regressor (B2):** `src/evaluation/baselines/models/quantile.joblib`, sha256 `fffb238685bd2c5f7887397fe8603bde9d0a161fbc3b845129716a23cbba1b00`.
- **position model:** `models/position_model.joblib`, sha256 `b732d71b22d5279efc133ec6e10059a9892677cd709a3c21e669cbc2b1922415`, which matches the manifest.

All were fit on the training side only.

#### Notes

- Every count, hash and setting checked against `spec.json` and the manifest matches.
- The loose outputs of this run are in `results/position_error/`: `cdf_3d_error_model.pdf`, `cdf_3d_error_all.pdf` and the matching ECDF-point CSVs. They are not in the record. Before conversion, `scripts/cdf.py` wrote these to `results/position/`, and those older files are not from this run.
- The working tree had uncommitted changes (commit `9ea1730`, dirty), including the conversion of `scripts/cdf.py`.

## 3. Results

### Headline numbers

| model | p50 | p67 | p90 | p95 | p99 | p50_minus_isac | p67_minus_isac | p90_minus_isac | p95_minus_isac | p99_minus_isac |
|---|---|---|---|---|---|---|---|---|---|---|
| ISAC (truth) | 2.964 | 3.693 | 5.279 | 6.159 | 10.6 | 0 | 0 | 0 | 0 | 0 |
| climatology | 2.956 | 3.725 | 5.274 | 6.114 | 9.95 | -0.007509 | 0.03157 | -0.004795 | -0.04498 | -0.6472 |
| quantile regressor | 2.974 | 3.691 | 5.181 | 5.914 | 8.235 | 0.01038 | -0.002701 | -0.09806 | -0.2453 | -2.362 |
| position model | 2.965 | 3.697 | 5.285 | 6.174 | 9.937 | 0.001444 | 0.003229 | 0.006149 | 0.01476 | -0.6605 |

### Tables

CSV files are kept locally and not committed.

- [percentiles](tables/percentiles.csv) : 4 rows

### Figures

![ECDF of 3D error: ISAC (truth), position model, x axis clipped at the largest 99.9th percentile](figures/cdf_3d_error_model.png)

![ECDF of 3D error: ISAC (truth), position model, quantile regressor, climatology, x axis clipped at the largest 99.9th percentile](figures/cdf_3d_error_all.png)

## 4. Analysis (agent)

### Summary

Ours' (the position model's) 3D error percentiles match ISAC's within 1.5 cm from the 50th to the 95th percentile:
- ISAC: 2.964, 3.693, 5.279 and 6.159 m
- Ours: +0.0014, +0.0032, +0.0061 and +0.0148 m

At the 99th percentile, Ours is 0.66 m (6.2%) below ISAC's 10.60 m. Climatology misses by the same amount (−0.65 m), so this gap matches the difference between the training and test tails, not a failure specific to Ours. The quantile regressor's tail is clearly short: −0.245 m at the 95th percentile and −2.36 m (−22%) at the 99th.

### Against expectation

- **Climatology's percentiles match ISAC by construction.** Confirmed up to the 95th percentile: −0.0075, +0.0316, −0.0048 and −0.045 m. At the 99th it is −0.647 m. Climatology resamples training errors, so its tail follows the training side's 99th percentile (9.85 m), not the test side's (10.60 m).
- **Ours is within a few tenths of a metre up to the 95th percentile.** Confirmed, and much closer than that: at most 0.0148 m.
- **A 99th-percentile gap for Ours points to the tail regimes.** The gap exists (−0.660 m), but it is nearly identical to climatology's (−0.647 m). Ours was fit on training data, whose 99th percentile is 9.85 m, against 10.60 m on the test side. A model that matches the training tail exactly is expected to fall about 0.65 m short here. So the data do not point to a tail-regime failure in Ours. They point to the held-out set having a heavier tail.
- **B2's 99th percentile is the most likely to fall short.** Confirmed, and by a large margin: −2.362 m (−22.3%), with −0.098 m at the 90th and −0.245 m at the 95th. This is the expected result of clamping each target's quantiles at 0.5% and 99.5% and interpolating between them. It is consistent with B2's W1 being at the null floor in `position_error/w1_crps`.
- **A bad model is off in the bulk, or misses the 99th percentile by a metre or more.** B2 misses the 99th by 2.4 m. Neither Ours nor climatology is off in the bulk.

### Effect size vs significance

There is no test statistic here. Effect sizes are the percentile differences.
- Up to the 95th percentile, Ours' differences (≤ 1.5 cm) are far below anything that matters for a 3D error of 3–6 m.
- At the 99th percentile, ISAC's value rests on about 90 targets, correlated within scenes, and has no CI. The shared −0.65 m gap of Ours and climatology could be partly sampling noise in ISAC's 99th percentile. But training and test differ in the same direction (9.85 against 10.60 m), so a real shift between training and test in the tail is the more likely reading.
- B2's −2.36 m is too large to be noise.

### Change since last run

This is the first recorded run of `cdf`, so there is no change table. Before conversion, `scripts/cdf.py` wrote to `results/position/`. Those files came from an unrecorded earlier run and are not comparable as records.

### Concerns and anomalies

- **ISAC's test tail is heavier than its training tail** (99th percentile 10.60 against 9.85 m). Any model trained on the training side inherits the shorter tail. This should be stated wherever the 99th percentile is quoted, so that Ours' −0.66 m is not read as a model fault.
- **No CI on ISAC's percentiles.** Above the 95th percentile, the comparison is only as good as about 90–450 real targets allow.
- **The draws differ from the other position tests:** 50 here against 41 in `w1_crps`, `slices` and `c2st`. Small inconsistencies between this table and anything derived from those draws are expected.
- **The working tree had uncommitted changes** (commit `9ea1730`, dirty).

### Next steps

1. **Add a scene-bootstrap CI to ISAC's percentiles** in `percentile_table`, resampling whole scenes the same way as `scene_bootstrap`. This tells whether the shared −0.65 m gap at the 99th percentile is outside ISAC's own sampling noise.
2. **Check the shift in the tail between training and test** directly. Compare which scenarios supply the test side's errors above 9.85 m against the training side's (`scenario_id` counts above the training 99th percentile). The split has only 5 scenarios, so one scenario with a heavier tail can produce this.
3. **Use the PDF figures in `results/position_error/`** (`cdf_3d_error_model.pdf`, `cdf_3d_error_all.pdf`) for the paper. They are from this run. The older copies in `results/position/` are not.
