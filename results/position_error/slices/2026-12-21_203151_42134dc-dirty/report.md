# position_error / slices : 2026-12-21_203151_42134dc-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-21T19:23:15 | 2026-12-21T19:24:13 |
| Data and split | written | claude-opus-5-5 | 2026-12-21T20:36:51 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-21T20:36:51 | 2026-12-21T22:40:05 |

| key | value |
|---|---|
| created | 2026-12-21T20:31:51 |
| previous run | 2026-12-20_192745_9ea1730-dirty |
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

`uv run python -m scripts.position_testing --n-null 99` runs this test with `position_error/w1_crps` and `position_error/c2st` on the same draws: 199 per target at B = 99 (2B + 1). The script's default is B = 20 (41 draws), so `--n-null 99` must be given; `spec.json` settings.n_draws records which was used. The models, data and split are the same as in `position_error/w1_crps`:
- the 9,011 held-out targets from `group_split(test_size = 0.2, random_state = 42)`, grouped by (`scenario_id`, `drop_id`)
- climatology, direct (B2) and the position model, drawn from one `default_rng(42)` in that order
- the real value `position_error_3d_m`

For each feature in `SLICE_FEATURES = ["bistatic_range_m", "rx_elevation_deg", "az_off_boresight", "nn_norm_range_sep"]`, the script calls `slice_metrics(X_val, y_true, models, feature, n_bins = 8, crps = True)` from `src/evaluation/suites/error_metrics.py`:
1. The feature is cast to float, and rows where it is NaN or null are dropped. For the neighbour separations (`nn_norm_range_sep`, `nn_norm_ang_sep`), so are isolated targets (no neighbour), which carry the fill value 1000 there (`isolated_mask` in `src/feature_building/nn.py`; a null counts as isolated too).
2. The remaining rows are sorted by the feature and split into 8 equal-count chunks (`np.array_split`).
3. For each model and chunk, the function records:
   - `f_mid`: the mean of the feature in the chunk
   - `n`: the number of rows
   - `w1`: pooled W1 between the chunk's real errors and all its draws
   - `crps`: the mean fair-ensemble CRPS over the chunk's targets (`crps_ensemble`, m = 199)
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

**Against the previous run.** The previous run (`2026-12-20_192745_9ea1730-dirty`, 41 draws) found Ours lowest in CRPS in all 32 bins and in W1 in 30 of 32, with its weakest bins the lowest elevation bin (W1 0.2042 m, CRPS 0.3422 m) and the closest-neighbour bin (W1 0.155 m, CRPS 0.6152 m). The bins are the same rows as before (same split, same isolated targets dropped), so bin-by-bin comparison is meaningful. Expect the same ordering. The closest-neighbour bin is where the retrained far+ sampler could move Ours most.

### Caveats

- **No CI and no null.** About 1,126 rows per bin (885 for `nn_norm_range_sep`), and rare events such as slips or far regimes contribute only a few dozen rows per bin. Differences of a few centimetres between models in one bin can be noise. Read the slices for shape and ordering, not single values.
- **`nn_norm_range_sep` drops the 1,927 isolated targets** (no neighbour), now identified by their fill value instead of a null, so its 8 bins cover about 7,084 rows, as before. Isolated targets are not in any separation bin; they are in the pooled scores of `w1_crps`.
- **W1 per bin can't be compared across bins.** The error scale changes with the feature, so a larger W1 in one bin does not mean a worse fit there. Compare models within a bin, or W1 relative to the bin's ISAC median error, which is not computed.
- **Shared draws and settings.** The draws are those of `position_error/w1_crps` and `c2st` at the same B. A run at a different B changes every draw, so it is not an exact rerun.
- **Equal-count bins are not equal in feature width.** Ties in a feature can split identical values across bins.
- **Model provenance (retrained).** `models/position_model.joblib` and B2 (`src/evaluation/baselines/models/quantile.joblib`) are retrained by `uv run python -m scripts.train` (its `position` and `baselines` groups, on the `retrain-extreme` branch) from `data/feature_cache_extreme/pos_features.csv`. Both use the same two drop-grouped splits as before: train / test, then fit / early stopping, `test_size = 0.2`, seed 42, giving 28,866 fit rows and 7,176 early-stopping rows. `models/train_manifest.json` and `src/evaluation/baselines/models/train_manifest.json` record the commit, environment, split and feature-file sha256. Check both files' sha256 in `spec.json` against them. Fitted values quoted here come from a check fit with the same code and recipe on 2026-12-21 (the fits are seeded and run on CPU); `spec.json` must confirm them.
- **What the retrain changes.** Two things change at once, so this run alone can't pin a difference on one of them:
  - **Encoding.** Isolated targets (no neighbour in the drop; 1,927 of the 9,011 test rows) now carry `nn_norm_range_sep` = `nn_norm_ang_sep` = 1000 instead of null. The range regime classifier and B2 see a large separation instead of a missing value. The slip model's closeness feature, exp(−separation / 5), is about 0 either way.
  - **The far+ fix.** The retrained range model stores its far+ quintile breaks at fit time (`far_plus_breaks`), and isolated targets fall in the most-separated quintile. The previous model sampled with the pre-fix rule (`legacy_far_plus_quintile` in `src/components/range/distributions.py`), which put isolated targets in quintile 1, the closest-neighbour pool. Isolated targets are rarely sampled into far+ (about 0.8 per pass over the test rows with the previous model), so this part should barely move pooled scores.
  - The test rows, the split and ISAC's errors are unchanged, and climatology resamples the same training errors.
- **Split reproducibility.** The held-out set is rebuilt from a polars hash. `data.md` should confirm the rows and the cache hash against `models/train_manifest.json`.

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
| slice_features | bistatic_range_m, rx_elevation_deg, az_off_boresight, nn_norm_range_sep |
| n_bins | 8 |
| binning | equal count on the sorted feature, null rows dropped |
| metrics | w1, crps |

### Data facts

| split | rows | n_scenarios | n_drops | targets_per_drop | role | n_isolated |
|---|---|---|---|---|---|---|
| train | 36042 | 5 | 17910 | 1: 9248, 2: 3076, 3: 2683, 4: 1922, 5: 981 | climatology resamples its errors | – |
| test | 9011 | 5 | 4478 | 1: 2295, 2: 792, 3: 679, 4: 465, 5: 247 | binned by each slice feature, W1 and CRPS per bin | 1927 |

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
| uncommitted changes | yes, 18 files, sha256 75255e5a0fe5 |
| untracked files | 9 |
| python | 3.12.3 |
| packages | numpy 2.5.2, polars 1.44.1, scikit-learn 1.9.0, lightgbm 4.7.0.99, plotly 7.0.0, kaleido 1.5.2, scipy 1.18.1, shap 0.52.0 |
| platform | Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| timestamp | 2026-12-21T20:31:51 |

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
- **Test side (9,011 rows):** every slice is computed on these rows.
- **Inside the test:** each feature is cut into 8 equal-count bins on the test rows (`slice_metrics`). For `nn_norm_range_sep`, the 1,927 isolated rows (separation at its fill value 1000, `isolated_mask`) are dropped first, leaving 7,084 rows in bins of 885–886. The other three features use all 9,011 rows, in bins of 1,126–1,127. There is no bootstrap and no null.

#### Groups and seeds

- **Groups:** the split groups by a polars hash of (`scenario_id`, `drop_id`), with polars 1.44.1, the same as both training manifests.
- **Split seed:** `random_state = 42`.
- **Draw seed:** `default_rng(42)`, shared by climatology, direct (B2) and the position model, in that order.
  - Each model gets **199 draws** per target (`spec.json` settings.n_draws, from 2 · 99 + 1). The previous run had 41.
  - These are the same draws as `position_error/c2st` and `position_error/w1_crps` of the same invocation.
- **No other seeds:** the slices have no resampling.

#### Scenario breakdown

| split | rows | scenarios | drops | drops with 1 / 2 / 3 / 4 / 5 targets |
|---|---|---|---|---|
| train | 36,042 | 5 | 17,910 | 9,248 / 3,076 / 2,683 / 1,922 / 981 |
| test | 9,011 | 5 | 4,478 | 2,295 / 792 / 679 / 465 / 247 |

These are identical to the previous run's data facts and to the manifests' held-out test entry. 1,927 test rows are isolated (`spec.json` data.test.n_isolated).

#### Models

I checked each sha256 below against the file on disk after the run (all match). The manifests record the feature file's sha256 but not the model files' own.

- **climatology:** no file. It resamples each test target's 199 draws from the 36,042 training-side `position_error_3d_m` values, independently of the features. 
- **direct (B2):** `QuantileErrorModel` from `src/evaluation/baselines/models/quantile.joblib`, sha256 `ecf8e8ac3126…`, modified 2026-12-21T19:25:55. Refit by `scripts.train`'s `baselines` group on the extreme cache.
  - 25 quantile regressors on log error, τ from 0.005 to 0.995. Best iterations (`spec.json`): 24 of 25 at 995–1000 of their 1000-round cap, the 0.995 quantile at 540.
- **position model:** `FullPositionModel` from `models/position_model.joblib`, sha256 `9ab734efd311…`, modified 2026-12-21T19:25:20. Refit by `scripts.train`'s `position` group.
  - Regime classifier best iterations 111, 96, 91, 75, 108; bias [0, 0.0434, 0.0578, 0.0170, 0.4829, 0.1087]; far+ breaks 0.2593, 1.647, 25.76, 78.39 with `far_plus_fill` 1000. These are the check-fit values the context quotes: outside this record I compared the retrained model's full `describe()` with the check fit's, and they are identical.

#### Notes

- **The run came from a working tree with uncommitted changes**, but only retrained model files, manifests and record pointers. The code is commit `42134dc`.
- **A computed note's wording is out of date.** It says the 1,927 `nn_norm_range_sep` rows are dropped for "a null value". This cache has no nulls; the rows are dropped because their separation equals the fill value (`slice_metrics` uses `isolated_mask`, which matches the fill or a null). The count and the rows are right; only the wording of the note in `scripts/position_testing.py` is stale.
- **The manifests don't record model-file sha256.** The context asked for the spec hashes to be checked against the manifests. I checked them against the files on disk instead (see Models).
- **Invocation.** The run was started as `uv run python -m scripts.position_testing --n-null 99`, together with `position_error/c2st` and `position_error/w1_crps`. `spec.json` settings.n_draws = 199 confirms `--n-null 99` was given.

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

After the retrain, with 199 draws per target, Ours (the position model) still has the lowest CRPS in all 32 bins and the lowest W1 in 30 of 32, in the same two bins as before. B2 is lower in those two bins by at most 0.012 m. Ours' weakest bins are again the lowest-elevation bin (W1 0.2074 m, CRPS 0.3437 m) and the closest-neighbour bin (W1 0.1664 m, CRPS 0.6117 m). Bin by bin, every model moved by a few millimetres or less from the previous run, so the retrain changed nothing material in any slice.

### Against expectation

Per-bin values are from `tables/slices_*.csv`; best-model counts from the computed notes.

| feature | lowest CRPS (bins) | lowest W1 (bins) |
|---|---|---|
| `bistatic_range_m` | Ours 8 of 8 | Ours 8 of 8 |
| `rx_elevation_deg` | Ours 8 of 8 | Ours 7, B2 1 |
| `az_off_boresight` | Ours 8 of 8 | Ours 8 of 8 |
| `nn_norm_range_sep` | Ours 8 of 8 | Ours 7, B2 1 |

- **Compare models within a bin.** Done throughout. Every model's error grows at short and long range and at low elevation, as the context explains.
- **Climatology is worst in CRPS in every bin, and furthest off in the outer range bins.** Confirmed. Its CRPS is 0.810–1.355 m in every bin, against at most 0.654 m for either learned model. Its W1 is largest in the shortest-range bin (1.463 m, centre 183 m) and the longest (1.090 m, centre 639 m). Its per-bin W1 ranges from 0.0707 to 1.463 m, against 0.02018 m pooled (`position_error/w1_crps`), so the pooled match averages bins that are off in opposite directions.
- **Ours has the lowest CRPS in most bins.** Confirmed: in all 32.
- **No strong trend in Ours' W1.** Confirmed for `bistatic_range_m` (0.031–0.080 m with no monotone trend) and `az_off_boresight` (0.030–0.095 m, largest in the 27.6° bin). Against `rx_elevation_deg` and `nn_norm_range_sep`, each has one clear outlier bin (below).
- **The highest elevation bin should be Ours' weakest.** Not met, as in the previous run. The weakest is the lowest-elevation bin (centre 2.8°): W1 0.2074 m, CRPS 0.3437 m. The highest bin (54.1°) has W1 0.063 m and CRPS 0.165 m. Every model is worst at the lowest elevation (B2 W1 0.2241 m, climatology 0.5603 m), so that bin is hard for all of them, not a fault specific to Ours' angle model.
- **Ours should track ISAC in the closest-neighbour bin.** Partly. That bin (centre 2.3) is Ours' second-weakest in W1 (0.1664 m) and its weakest in CRPS (0.6117 m). But it is also every model's weakest CRPS bin: B2 0.6538 m, climatology 1.268 m. Ours is lowest there on both measures, and its W1 is 55% of B2's.
- **B2 close to Ours in mid-range bins, behind in heavy-tailed bins.** Not met in absolute terms. Along `bistatic_range_m`, B2's CRPS gap to Ours is 0.043–0.066 m in every bin, with no mid-range minimum. Its smallest gaps are in the hard bins: 0.020 m at the lowest elevation (0.3638 against 0.3437 m) and 0.042 m at the closest separation (0.6538 against 0.6117 m), plus 0.0093 m in the azimuth bin at −4.4°. Its largest are at high elevation and wide azimuth (0.126 m at 54.1° elevation). So B2 falls furthest behind where the angle grid matters most, not where the error is heavy-tailed. Its two lower W1 bins are mid-range: elevation 33.2° (B2 0.04540 m against Ours 0.05727 m, a 0.012 m gap) and separation 45.3 (0.04352 against 0.05430 m, a 0.011 m gap). In both bins Ours' CRPS is about half of B2's (0.0767 against 0.1499, 0.0863 against 0.1338).
- **Against the previous run: same ordering.** Confirmed, see Change since last run.

### Effect size vs significance

There are no p-values or CIs in this test. Read the bins as shape.

- **Size of Ours' lead.** In CRPS, Ours beats B2 in every bin, by 0.0093 m (azimuth bin at −4.4°) up to 0.126 m (highest elevation bin). Most gaps are 4–7 cm, against Ours' per-bin CRPS of 0.064–0.612 m.
- **The two B2 W1 wins** are about 1 cm in mid-range bins with about 1,126 and 886 rows each. With no CI, a gap that size could be bin noise. It doesn't change any conclusion: Ours' CRPS is half of B2's in the same bins.
- **The two weak bins** (lowest elevation, closest separation) are where every model does worst, so they mark hard conditions, not a model-specific failure.

### Change since last run

The previous run is `2026-12-20_192745_9ea1730-dirty`. It is not an exact rerun: 41 → 199 draws, the feature cache changed (isolated separations null → 1000), and B2 and Ours were retrained.

- **The bins are the same.** Every bin has the same centre and the same row count in both runs (compared outside this record), including the 7,084 non-isolated rows of `nn_norm_range_sep`. So the comparison is bin for bin.
- **Ours moved by at most 0.011 m in W1 and 0.0047 m in CRPS in any bin.** The largest W1 change is the closest-separation bin, 0.155 → 0.1664 m, where the context said the far+ fix could act most. Its CRPS in that bin moved the other way, 0.6152 → 0.6117 m. With no CI, and draw noise at 41 against 199 draws, these shifts can't be told from noise.
- **The weakest bins and their values are almost unchanged:** lowest elevation W1 0.2042 → 0.2074 m and CRPS 0.3422 → 0.3437 m.
- **B2 and climatology** moved by similar amounts, a few millimetres per bin.
- **The best-model counts are identical** to the previous run, in the same bins.

### Concerns and anomalies

- **A computed note's wording is stale.** It says the `nn_norm_range_sep` rows are dropped for "a null value". This cache has no nulls; `slice_metrics` drops them because their separation equals the fill value. The count (1,927) is right. The note text in `scripts/position_testing.py` should say "isolated (fill value or null)".
- **The context's expectation about high elevation was wrong in both runs.** The lowest-elevation bin is the weak one, for every model. The context should be corrected before the next run.
- **No CIs.** Bin-level differences of about 1 cm can't be called real or noise from this record.
- **Run from a working tree with uncommitted changes,** only retrained models, manifests and record pointers. The code is commit `42134dc`.

### Next steps

1. **Fix the note wording** in `record_slices_notes` (`scripts/position_testing.py`) to say isolated rows, not null rows.
2. **Correct the context's elevation expectation** to "the lowest elevation bin is hardest for every model".
3. **Add scene-bootstrap CIs to the slices**, at least for the two weak bins and the two bins where B2 wins on W1, to tell 1 cm gaps from noise.

### Review notes

_Reviewer notes go here._
