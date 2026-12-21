# position_error / slices : 2026-12-20_192745_9ea1730-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-20T19:20:38 | 2026-12-20T19:24:32 |
| Data and split | written | claude-opus-5-5 | 2026-12-20T19:32:08 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-20T19:33:38 | 2026-12-20T20:01:15 |

| key | value |
|---|---|
| created | 2026-12-20T19:27:45 |
| previous run | – |
| exact rerun of | – |

**Computed notes**

- bistatic_range_m: lowest w1 per bin (8 bins): position model 8.
- bistatic_range_m: lowest crps per bin (8 bins): position model 8.
- rx_elevation_deg: lowest w1 per bin (8 bins): position model 7, direct (B2) 1.
- rx_elevation_deg: lowest crps per bin (8 bins): position model 8.
- az_off_boresight: lowest w1 per bin (8 bins): position model 8.
- az_off_boresight: lowest crps per bin (8 bins): position model 8.
- nn_norm_range_sep: 1927 test rows with a null value are dropped before binning.
- nn_norm_range_sep: lowest w1 per bin (8 bins): position model 7, direct (B2) 1.
- nn_norm_range_sep: lowest crps per bin (8 bins): position model 8.
- Run from a working tree with uncommitted changes (spec.json environment.git lists the changed files).

## 1. Context

### What

This test breaks the 3D position error scores of `position_error/w1_crps` down by geometry and neighbour separation. For each of four features, the held-out targets are split into 8 equal-count bins. W1 and mean CRPS are computed per bin for climatology, the quantile regressor (B2) and Ours.

Pooled W1 only checks the overall error distribution. A model can match it while getting the error wrong at short or long range, at high elevation, off boresight, or for targets with a close neighbour. The slices show where each model's error matches ISAC's and where it does not. They are a diagnostic, not a pass/fail test.

### How

`scripts/position_testing.py --tests slices` uses the same draws as `position_error/w1_crps` and `position_error/c2st`: 41 draws per target at the default B = 20 (2B + 1). The models, data and split are the same as in `position_error/w1_crps`:
- the 9,011 held-out targets from `group_split(test_size = 0.2, random_state = 42)`, grouped by (`scenario_id`, `drop_id`)
- climatology, direct (B2) and the position model, drawn from one `default_rng(42)` in that order
- the real value `position_error_3d_m`

For each feature in `SLICE_FEATURES = ["bistatic_range_m", "rx_elevation_deg", "az_off_boresight", "nn_norm_range_sep"]`, the script calls `slice_metrics(X_val, y_true, models, feature, n_bins = 8, crps = True)` from `src/evaluation/suites/error_metrics.py`:
1. The feature is cast to float, and rows where it is NaN or null are dropped.
2. The remaining rows are sorted by the feature and split into 8 equal-count chunks (`np.array_split`).
3. For each model and chunk, the function records:
   - `f_mid`: the mean of the feature in the chunk
   - `n`: the number of rows
   - `w1`: pooled W1 between the chunk's real errors and all its draws
   - `crps`: the mean fair-ensemble CRPS over the chunk's targets (`crps_ensemble`, m = 41)
4. **What is stored:**
   - one table per feature: model, f_mid, n, w1, crps
   - one figure per feature and metric: the model curves against `f_mid` (`plot_slices`)
   - computed notes: rows dropped per feature, and in each bin the model with the lowest W1 and the lowest CRPS

There is no CI, null or p-value in this test.

### Expectation

**Effect sizes are in metres, and comparable only within a bin.** ISAC's 3D error grows with range, because the cross-range part is R·Δangle. Bins at long range or at high elevation therefore have larger W1 and CRPS for every model. Compare models inside a bin, not one bin with another.

**Climatology.** Its draws ignore the features, so its CRPS should be worst in every bin. It should be furthest off in the outer `bistatic_range_m` bins: too large at short range and too small at long range. Its W1 per bin should be far larger than its pooled W1, since the pooled match is an average over bins that are off in opposite directions.

**Ours.** It should have the lowest CRPS in most bins, and a W1 per bin with no strong trend against any feature.
- `rx_elevation_deg` and `az_off_boresight` test the angle part. `position_error/angle_w1` found Ours' angle error worst at high elevation, so expect the highest elevation bin to be the weakest here too.
- `nn_norm_range_sep` tests the range regimes that depend on a close neighbour. Ours should track ISAC in the closest bin, where far+ and sideband errors are most common.

**B2.** It should be close to Ours in CRPS in mid-range bins. It may fall behind where the error distribution is heavy-tailed, since its quantiles are clamped at 0.5% and 99.5%, or where the grid structure matters most.

**A trend in Ours' W1 against a feature** is the finding to look for: for example, W1 growing with `bistatic_range_m` beyond what all models share. It points to the part of the model to inspect.

### Caveats

- **No CI and no null.** About 1,126 rows per bin (885 for `nn_norm_range_sep`), and rare events such as slips or far regimes contribute only a few dozen rows per bin. Differences of a few centimetres between models in one bin can be noise. Read the slices for shape and ordering, not single values.
- **`nn_norm_range_sep` drops the 1,927 targets with no neighbour** (null separation), so its 8 bins cover about 7,084 rows. Isolated targets, including those affected by the far+ issue described in `position_error/c2st`, are not in any separation bin.
- **W1 per bin can't be compared across bins.** The error scale changes with the feature, so a larger W1 in one bin does not mean a worse fit there. Compare models within a bin, or W1 relative to the bin's ISAC median error, which is not computed.
- **Shared draws and settings.** The draws are those of `position_error/w1_crps` and `c2st` at the same B. A run at a different B changes every draw, so it is not an exact rerun.
- **Equal-count bins are not equal in feature width.** Ties in a feature can split identical values across bins.
- **Split reproducibility.** The held-out set is rebuilt from a polars hash. `data.md` should confirm the rows and the cache hash against `models/train_manifest.json`.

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
| slice_features | bistatic_range_m, rx_elevation_deg, az_off_boresight, nn_norm_range_sep |
| n_bins | 8 |
| binning | equal count on the sorted feature, null rows dropped |
| metrics | w1, crps |

### Data facts

| split | rows | n_scenarios | n_drops | targets_per_drop | role | n_null_nn_norm_range_sep |
|---|---|---|---|---|---|---|
| train | 36042 | 5 | 17910 | 1: 9248, 2: 3076, 3: 2683, 4: 1922, 5: 981 | climatology resamples its errors | – |
| test | 9011 | 5 | 4478 | 1: 2295, 2: 792, 3: 679, 4: 465, 5: 247 | binned by each slice feature, W1 and CRPS per bin | 1927 |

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
| timestamp | 2026-12-20T19:27:45 |

### Data and split (agent)

#### Dataset

- **Loader:** `load_pos()` reads `data/feature_cache/pos_features.csv`, sha256 `0d44443503fc7f0cc3e1ea511211457b8cbe37381b107628d112b5176b006cfb`. This matches `models/train_manifest.json`.
- **One row is one detected target.** The real value is `position_error_3d_m`.
- **Slice features:** `bistatic_range_m`, `rx_elevation_deg`, `az_off_boresight` and `nn_norm_range_sep` (`spec.json` settings.slice_features).
- 1,927 test targets have a null `nn_norm_range_sep` and are dropped from that feature's bins only.

#### Split

- **Method:** `group_split(..., return_tags = True)`, a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42`.
- **Training side (36,042 rows):** used only by climatology.
- **Test side (9,011 rows):** each feature splits it into 8 equal-count bins (`np.array_split` on the sorted feature).
  - 1,127 or 1,126 rows per bin for the three geometry features.
  - 886 or 885 rows per bin for `nn_norm_range_sep`, over 7,084 rows.
- **No folds and no resampling.**

#### Groups and seeds

- **Groups:** the split groups by a polars hash of (`scenario_id`, `drop_id`), with polars 1.44.1, the same as the manifest. Bins are not grouped.
- **Split seed:** `random_state = 42`.
- **Draw seed:** `default_rng(42)`, used in the order climatology, direct (B2), position model, with **41 draws** each (from n_null = 20). These are the same draws as `position_error/w1_crps` run `2026-12-20_192741_9ea1730-dirty` from the same command, and as the B = 20 `position_error/c2st` run.

#### Scenario breakdown

| split | rows | scenarios | drops | drops with 1 / 2 / 3 / 4 / 5 targets |
|---|---|---|---|---|
| train | 36,042 | 5 | 17,910 | 9,248 / 3,076 / 2,683 / 1,922 / 981 |
| test | 9,011 | 5 | 4,478 | 2,295 / 792 / 679 / 465 / 247 |

#### Models

These are the same three files as `position_error/w1_crps`:
- **climatology:** no file. It resamples the training-side 3D errors.
- **direct (B2):** `quantile.joblib`, sha256 `fffb238685bd2c5f7887397fe8603bde9d0a161fbc3b845129716a23cbba1b00`.
- **position model:** `models/position_model.joblib`, sha256 `b732d71b22d5279efc133ec6e10059a9892677cd709a3c21e669cbc2b1922415`, which matches the manifest.

All were fit on the training side only.

#### Notes

- Every count, hash and setting checked against `spec.json` and the manifest matches.
- The working tree had uncommitted changes (commit `9ea1730`, dirty), including the conversion of `scripts/position_testing.py`.

## 3. Results

### Headline numbers

_None._

### Tables

CSV files are kept locally and not committed.

- [slices_bistatic_range_m](tables/slices_bistatic_range_m.csv) : 24 rows
- [slices_rx_elevation_deg](tables/slices_rx_elevation_deg.csv) : 24 rows
- [slices_az_off_boresight](tables/slices_az_off_boresight.csv) : 24 rows
- [slices_nn_norm_range_sep](tables/slices_nn_norm_range_sep.csv) : 24 rows

### Figures

![3D error W1 / CRPS per model in 8 equal count bins of bistatic_range_m, no CI](figures/slices_bistatic_range_m_w1.png)

![3D error W1 / CRPS per model in 8 equal count bins of bistatic_range_m, no CI](figures/slices_bistatic_range_m_crps.png)

![3D error W1 / CRPS per model in 8 equal count bins of rx_elevation_deg, no CI](figures/slices_rx_elevation_deg_w1.png)

![3D error W1 / CRPS per model in 8 equal count bins of rx_elevation_deg, no CI](figures/slices_rx_elevation_deg_crps.png)

![3D error W1 / CRPS per model in 8 equal count bins of az_off_boresight, no CI](figures/slices_az_off_boresight_w1.png)

![3D error W1 / CRPS per model in 8 equal count bins of az_off_boresight, no CI](figures/slices_az_off_boresight_crps.png)

![3D error W1 / CRPS per model in 8 equal count bins of nn_norm_range_sep, no CI](figures/slices_nn_norm_range_sep_w1.png)

![3D error W1 / CRPS per model in 8 equal count bins of nn_norm_range_sep, no CI](figures/slices_nn_norm_range_sep_crps.png)

## 4. Analysis (agent)

### Summary

Across all 32 bins (4 features × 8 bins):
- **Ours has the lowest CRPS in every bin.**
- **Ours has the lowest W1 in 30 of 32.** B2 is lower in the other two, by at most 0.012 m.

Climatology is worst everywhere. Its W1 per bin is 0.067–1.46 m, against a pooled 0.022 m, which confirms that its pooled match comes from errors in opposite directions cancelling. Ours' weakest bins are:
- the lowest elevation bin (2.8°): W1 0.2042 m, CRPS 0.3422 m
- the closest-neighbour bin: W1 0.155 m, CRPS 0.6152 m

Every model is worst in both of those bins.

### Against expectation

- **Climatology's CRPS is worst in every bin.** Confirmed: 0.81–1.35 m, against at most 0.65 m for the others.
- **Climatology is furthest off in the outer `bistatic_range_m` bins.** Confirmed. Its W1 is 1.4551 m in the shortest-range bin (mean 183 m) and 1.0715 m in the longest (639 m), against 0.21–0.42 m in the middle bins. It is U-shaped, as expected for a model that ignores range.
- **Ours has the lowest CRPS in most bins.** Confirmed, in all 32 (computed notes).
- **Ours' W1 has no strong trend against any feature.** Mostly confirmed.
  - Against `bistatic_range_m`, it is 0.030–0.087 m with no monotone trend. The highest bin is around 296 m (0.0868).
  - Against `az_off_boresight`, it is 0.027–0.096 m, highest in the +27.6° bin (0.0963 m; B2 0.1543 m in the same bin).
- **The highest elevation bin is the weakest for Ours.** Not confirmed.
  - The weakest is the **lowest** elevation bin (mean 2.8°): Ours W1 0.2042 m and CRPS 0.3422 m. That is about four times its next-worst elevation bin.
  - Every model is worst there: B2 0.2313 m and climatology 0.5629 m W1.
  - The highest bin (54.1°) is second-worst for Ours (W1 0.0635 m), which fits the angle errors at high elevation found in `position_error/angle_w1`. The low-elevation problem is a separate effect that the context did not anticipate.
- **Ours tracks ISAC in the closest-separation bin.** Only partly.
  - In the closest `nn_norm_range_sep` bin (mean 2.3), Ours has W1 0.155 m and CRPS 0.6152 m. That is better than B2 (0.3026 / 0.6524) and climatology (0.4924 / 1.2579).
  - But it is about three times Ours' W1 in the other separation bins. Close-neighbour targets are where the range regimes matter most, and the gap is largest there.
- **B2 is close to Ours in the middle bins.** Partly. Its CRPS is 20–80% higher than Ours' in most bins. The two bins where B2 has the lower W1 (elevation 33.2°: 0.0459 against 0.0575 m; separation 45.3: 0.0453 against 0.0495 m) differ by about a centimetre, which is within slice noise.

### Effect size vs significance

There are no p-values in this test. Effect sizes are W1 and CRPS in metres, compared within a bin.
- Ours' CRPS lead over B2 is consistent in direction across all 32 bins, which is more convincing than any single bin.
- The two B2 W1 wins are about 1 cm and are not meaningful on their own.
- The two weak regions for Ours (low elevation and closest separation) stand out by a factor of 3–4 over its other bins. For every model, that is far beyond what bin-to-bin noise of about 1,100 rows would produce.

### Change since last run

This is the first recorded run of `slices`, so there is no change table. The earlier loose slice CSVs (`results/position_error/slices_*.csv`, written during the B = 20 c2st run) came from the same draws and code path, and were not recorded.

### Concerns and anomalies

- **Low-elevation targets are the weakest region for every model.** The 2.8° bin has W1 0.20–0.56 m for all three. Whether Ours' gap there comes from the range or the angle part is not visible here. The range slices in `position_error/range_w1` don't include elevation, and the angle slices in `angle_w1` do not show the lowest elevation bin as the worst angle bin.
- **The separation slices exclude the 1,927 targets with no neighbour.** These include those affected by the isolated far+ path, so that issue cannot show up here.
- **No CI and no null.** The single-bin comparisons are descriptive.
- **The working tree had uncommitted changes** (commit `9ea1730`, dirty).

### Next steps

1. **Separate the low-elevation gap into range and angle.** For the 1,127 targets in the lowest elevation bin, compare Ours' range-error and az/el-error draws against ISAC's components, using the same W1 per bin. Add `rx_elevation_deg` to `SLICE_FEATURES` in `range_tests.py`. This shows which part of the model fails there.
2. **Slice the closest-separation bin by regime.** In the closest-neighbour bin, compare the share of each range regime in Ours' draws with the share in ISAC's errors (`label_regime`). This shows whether the regime classifier under-predicts sideband or far errors at short separation.
3. **Add a slice for targets with no neighbour.** Add a bin for null `nn_norm_range_sep` to the separation slice. That makes the isolated far+ issue measurable.
