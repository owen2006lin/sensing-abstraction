# position_error / cdf : 2026-12-21_230925_9db806e-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-21T23:08:52 | 2026-12-21T23:09:05 |
| Data and split | written | claude-opus-5-5 | 2026-12-21T23:10:19 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-21T23:11:28 | 2026-12-21T23:11:43 |

| key | value |
|---|---|
| created | 2026-12-21T23:09:25 |
| previous run | 2026-12-21_211156_42134dc-dirty |
| exact rerun of | – |

**Computed notes**

- Run from a working tree with uncommitted changes (spec.json environment.git lists the changed files).

## 1. Context

### What

This test draws one figure, the paper's Fig. 3: the empirical CDF of ISAC's 3D position error on the held-out targets, with the pooled CDFs of the position model (Ours), climatology and the quantile regressor (B2) overlaid on it. It is the paper's visual summary of how well each model reproduces the distribution of position error.

It also stores the numbers behind the figure: each curve's ECDF on a fixed 0.05 m grid, and a percentile table. These let a reader quote the curves without measuring the plot. The test computes no distances, test statistics, intervals or p-values.

The figure and tables compare only the pooled error distribution. They cannot tell a model that gets each target right from one that only gets the overall mix right. That is the job of `position_error/w1_crps` (CRPS) and `position_error/c2st`.

### How

`scripts/cdf.py` runs on its own, with its own draws.

1. **Data and split.**
   - `load_pos()` reads `data/feature_cache_extreme/pos_features.csv` (`CACHE_PATH`). One row is one detected target. Isolated targets' neighbour separations are 1000 there, not null.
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

   The x axis is linear, from 0 m to the largest 99.9th percentile across the four curves (`x_axis_max`), so the far tail is off the plot. The subtitle gives the number of test targets, drops and scenarios, and the draw count.
4. **Tables.** Both are built from the same pooled values the figure plots.
   - **`ecdf_grid`** (`ecdf_grid_table`): one row per x = 0, 0.05, 0.10, … m, up to the figure's clip rounded up to the next 0.05 m (about 380 rows). Column `error_m` is x. Each curve's column is the share of its values that are ≤ x.
   - **`percentiles`** (`percentile_table`): one row per curve and level, at the 50th, 67th, 90th, 95th, 99th and 99.9th percentiles (`numpy.percentile`, linear interpolation). Columns: `curve`, `n_values` (9,011 for ISAC, 450,550 per model), `percentile`, `error_m`, and `minus_isac_m`, the curve's value minus ISAC's at the same level (0 for ISAC).
5. **What is stored.**
   - in the record: the figure as PNG, the two tables, and the data, split and model facts (feature-file hash, split settings, per-split counts, model files and hashes)
   - headline numbers: `error_m` and `minus_isac_m` from the percentile table, keyed by curve and percentile, so `history` can compare runs from this version on
   - as a loose file: the paper's PDF copy, `results/position_error/cdf_3d_error.pdf`

### Expectation

The figure is read by eye, and the tables give the same reading in numbers. The thing to look at is the horizontal gap between a model's curve and ISAC's at a given CDF level (`minus_isac_m`), in metres, set against ISAC's own scale (a median of about 3 m).

**Climatology** resamples the training-side errors, so its curve lies on ISAC's up to the shift between training and test, by construction. That is expected, and it is not evidence that climatology is a good model. It shows how close "matching the marginal" can get.

**Ours** should lie on or very close to ISAC's curve through the bulk and up to the 95th percentile: `minus_isac_m` within a few centimetres there. Above that, the range model's far regimes and the angle slips set the tail. A gap there that is larger than climatology's points to the tail regimes, such as far+ or far−, or to slip sizes. A gap about the same as climatology's points to the difference between the training and test tails instead.

**B2** should be close in the middle. Its quantiles are clamped at 0.5% and 99.5% for each target, which can pull in the pooled upper tail. Its curve is the most likely to reach 1 before ISAC's does, with the most negative `minus_isac_m` at the 99th and 99.9th percentiles.

**A bad model** has a curve visibly off ISAC's in the bulk, between roughly the 50th and 90th percentiles (`minus_isac_m` of a tenth of a metre or more there), or a tail that separates by a metre or more.

**Against the previous run.** The previous run (`2026-12-21_211156_42134dc-dirty`) used the same model files (position model sha256 `9ab734ef…`, B2 `ecf8e8ac…`), data, split, seed, draw count and draw order, and the code that makes the draws is unchanged. So the figure should be identical to that run's, and the percentiles should match the ones its analysis quoted from a recomputation outside the record:

| percentile | ISAC (m) | climatology − ISAC | B2 − ISAC | Ours − ISAC |
|---|---|---|---|---|
| 50th | 2.964 | −0.0075 | +0.0103 | +0.0017 |
| 67th | 3.693 | +0.0316 | +0.0002 | +0.0030 |
| 90th | 5.279 | −0.0048 | −0.0968 | +0.0034 |
| 95th | 6.159 | −0.0450 | −0.2457 | +0.0117 |
| 99th | 10.597 | −0.6472 | −2.367 | −0.7021 |

The 99.9th percentile was not computed before, so it has no previous value. Any difference from this table beyond rounding means the draws changed, and that has to be explained before the run is used.

### Caveats

- **No CI, no test.** The tables are descriptive. Gaps have to be judged against ISAC's own noise:
  - ISAC's curve comes from 9,011 targets that are correlated within scenes. Its 99th percentile rests on about 90 targets above it, and its 99.9th on about 9, so both are noisy.
  - The model curves rest on 450,550 draws each and are much smoother. But the 50 draws for one target are not independent of each other, so the effective sample size is closer to the number of targets than to the number of draws.
  - A difference between two curves above the 99th percentile is not evidence of a mismatch by itself.
- **Marginal only.** A model can match the curve while putting large errors on the wrong targets. Climatology does this by construction. Read this test alongside `w1_crps` (CRPS) and `c2st`.
- **The draws differ from the other position tests.** This test uses 50 draws, while `w1_crps`, `slices` and `c2st` use 199 (at `--n-null 99`), so the model curves are not built from the same samples as those tests.
- **The x axis is clipped** at the largest 99.9th percentile, so the most extreme errors are not shown, and the ECDF grid stops at the same point. Everything above the 95% level is squeezed into the top of a linear y axis, so the percentile table is the place to read the tail.
- **Grid resolution.** The ECDF grid steps 0.05 m. A gap between curves that is smaller than one step does not show up as a horizontal offset in that table; use the percentile table for it.
- **Shared model caveats.** These are as in `position_error/w1_crps` and `c2st`:
  - B2's tails are clamped, and it is probably capped rather than converged.
  - Climatology resamples all training-side rows.
- **Model provenance.** `models/position_model.joblib` and B2 (`src/evaluation/baselines/models/quantile.joblib`) were retrained by `uv run python -m scripts.train` (commit `42134dc`, merged to main as `7495044`) from `data/feature_cache_extreme/pos_features.csv`. `models/train_manifest.json` and `src/evaluation/baselines/models/train_manifest.json` record the commit, environment, split and feature-file sha256. Check both files' sha256 in `spec.json` against the hashes above.
- **This split is not the detection split.** The test set here is a separate group split of the detected targets (4,478 drops). It is not the detected subset of the detection test set (4,567 drops): only 914 drops are in both.
- **Change from the previous version of this test.** The previous version stored only the figure, with no tables or headline numbers. This version adds the `ecdf_grid` and `percentiles` tables and makes the percentiles the headline numbers. The figure and the draws are unchanged. An earlier version still (run `2026-12-20_192812`) stored a percentile table too, at the same levels apart from the 99.9th and with relative differences as well. It used the pre-retrain models, so it is not compared here.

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
| grid_step_m | 0.05 |
| grid_end | x axis clip rounded up to the grid step |
| percentiles | 50, 67, 90, 95, 99, 99.9 |
| percentile_method | numpy.percentile, linear |

### Data facts

| split | rows | n_scenarios | n_drops | targets_per_drop | role |
|---|---|---|---|---|---|
| train | 36042 | 5 | 17910 | 1: 9248, 2: 3076, 3: 2683, 4: 1922, 5: 981 | climatology resamples its errors |
| test | 9011 | 5 | 4478 | 1: 2295, 2: 792, 3: 679, 4: 465, 5: 247 | ISAC curve, and the features every model draws for |

### Models

| model | class | file | sha256 | modified |
|---|---|---|---|---|
| climatology | – | – | – | – |
| quantile regressor | QuantileErrorModel | src/evaluation/baselines/models/quantile.joblib | ecf8e8ac3126 | 2026-12-21T21:34:26 |
| position model | FullPositionModel | models/position_model.joblib | 9ab734efd311 | 2026-12-21T21:34:25 |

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
| commit | 9db806e (main) |
| uncommitted changes | yes, 2 files, sha256 834645c795c8 |
| untracked files | 0 |
| python | 3.12.3 |
| packages | numpy 2.5.2, polars 1.44.1, scikit-learn 1.9.0, lightgbm 4.7.0.99, plotly 7.0.0, kaleido 1.5.2, scipy 1.18.1, shap 0.52.0 |
| platform | Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| timestamp | 2026-12-21T23:09:25 |

### Data and split (agent)

#### Dataset

- **Loader:** `load_pos()` from `src/data/load.py`, reading `CACHE_PATH` = `data/feature_cache_extreme/`.
- **File:** `data/feature_cache_extreme/pos_features.csv`, sha256 `875c159485473d1680eacd20e956a44be1d2f3bc409fd5e05e1c8df126c24176` (`spec.json` extra.feature_file). This is the extreme-fill cache, in which isolated targets have `nn_norm_range_sep` = 1000. The sha256 is the same as the previous run's and matches the data sha256 in both training manifests.
- **One row is one detected target.** The ISAC curve is its `position_error_3d_m`.
- **Model inputs:** the models draw for each test row from its 24 `PosFeature` columns (`spec.json` models.quantile regressor.settings.features).

#### Split

- **Method:** `group_split(..., return_tags = True)`, a single `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42` (`spec.json` extra.split). It is the split the position model and B2 were trained with.
- **Training side (36,042 rows):** used in this run only by climatology, which resamples its `position_error_3d_m` values. B2 and the position model were fit on this side by `scripts.train` on 2026-12-21 (28,866 fit rows, 7,176 early-stopping rows) and are loaded from file.
- **Test side (9,011 rows):** gives the ISAC curve, and every model draws for these rows.
- **Inside the test side:** no folds and no resampling. Each model draws 50 times per test row, and its curve pools all 450,550 draws. Both tables are computed from these same pooled values.

#### Groups and seeds

- **Split groups:** a polars hash of (`scenario_id`, `drop_id`). This run used polars 1.44.1 (`spec.json` environment.packages), the same as the previous run.
- **Split seed:** `random_state = 42`.
- **Draw seed:** one `default_rng(42)`, shared by the three models in the order climatology, direct (B2), position model (`spec.json` settings.draw_order). Each model draws 50 times per row (`settings.n_draws`).
- There are no other seeds: the figure and tables involve no bootstrap, null or discriminator.

#### Scenario breakdown

From `spec.json` data:

| split | rows | scenarios | drops | drops with 1 / 2 / 3 / 4 / 5 targets |
|---|---|---|---|---|
| train | 36,042 | 5 | 17,910 | 9,248 / 3,076 / 2,683 / 1,922 / 981 |
| test | 9,011 | 5 | 4,478 | 2,295 / 792 / 679 / 465 / 247 |

All 5 scenarios appear on both sides, so the split holds out drops, not scenarios. This is a separate split of the detected targets, not the detected subset of the detection tests' 9,914-target test set (4,567 drops).

#### Models

I checked each sha256 below against the file on disk after the run (all match), and against the previous run's `spec.json` (both identical).

- **climatology:** no file. Each draw resamples, with replacement, one of the 36,042 training-side `position_error_3d_m` values, ignoring the features.
- **quantile regressor (B2):** `QuantileErrorModel` from `src/evaluation/baselines/models/quantile.joblib`.
  - sha256 `ecf8e8ac3126…`, modified 2026-12-21T21:34:26.
  - 25 LightGBM quantile regressors on log error, at τ = 0.005 … 0.995, each capped at 1000 rounds. Best iterations range from 540 to 1000.
- **position model (Ours):** `FullPositionModel` from `models/position_model.joblib`.
  - sha256 `9ab734efd311…`, modified 2026-12-21T21:34:25.
  - Range model: a regime classifier with 5 cross-fitted models (best iterations 111, 96, 91, 75, 108). The non-bulk pools have sideband+ 182, sideband− 188, far+ 673, far− 19 and near 119 rows. far+ is sampled through the stored breaks (0.2593, 1.647, 25.76, 78.39; `far_plus_fill` 1000).
  - Angle model: grid quantization (ngrid 32) plus sampled slips.

#### Notes

- **The model files' modified times moved, not their contents.** The previous run's `spec.json` gives 19:25 for both files; this run's gives 21:34. That is when git rewrote them while merging `retrain-extreme` into main. The sha256s are unchanged.
- **The run came from a working tree with uncommitted changes:** `scripts/cdf.py` (the two new tables) and the context (`spec.json` environment.git.changed_files), on top of commit `9db806e`. Neither change touches the data, split, models or draws.
- **The loose PDF** `results/position_error/cdf_3d_error.pdf` was rewritten by this run. Git shows it as changed; the plotted curves are the same as the previous run's.
- **`data`, the split, the models and the settings that make the draws are identical to the previous run's** (`2026-12-21_211156_42134dc-dirty`). The settings only add `grid_step_m`, `grid_end`, `percentiles` and `percentile_method`.

## 3. Results

### Headline numbers

| curve | percentile | error_m | minus_isac_m |
|---|---|---|---|
| ISAC (truth) | 50 | 2.964 | 0 |
| ISAC (truth) | 67 | 3.693 | 0 |
| ISAC (truth) | 90 | 5.279 | 0 |
| ISAC (truth) | 95 | 6.159 | 0 |
| ISAC (truth) | 99 | 10.6 | 0 |
| ISAC (truth) | 99.9 | 18.53 | 0 |
| position model | 50 | 2.965 | 0.001722 |
| position model | 67 | 3.696 | 0.002951 |
| position model | 90 | 5.283 | 0.003353 |
| position model | 95 | 6.17 | 0.01167 |
| position model | 99 | 9.895 | -0.7021 |
| position model | 99.9 | 18.97 | 0.4474 |
| quantile regressor | 50 | 2.974 | 0.01035 |
| quantile regressor | 67 | 3.694 | 0.0001912 |
| quantile regressor | 90 | 5.182 | -0.09679 |
| quantile regressor | 95 | 5.913 | -0.2457 |
| quantile regressor | 99 | 8.23 | -2.367 |
| quantile regressor | 99.9 | 17.03 | -1.501 |
| climatology | 50 | 2.956 | -0.007509 |
| climatology | 67 | 3.725 | 0.03157 |
| climatology | 90 | 5.274 | -0.004795 |
| climatology | 95 | 6.114 | -0.04498 |
| climatology | 99 | 9.95 | -0.6472 |
| climatology | 99.9 | 18.97 | 0.4456 |

### Tables

CSV files are kept locally and not committed.

- [ecdf_grid](tables/ecdf_grid.csv) : 381 rows
- [percentiles](tables/percentiles.csv) : 24 rows

### Figures

![ECDF of 3D error: ISAC (truth), position model, quantile regressor, climatology, x axis clipped at the largest 99.9th percentile](figures/cdf_3d_error.png)

## 4. Analysis (agent)

### Summary

This run reproduces the previous Fig. 3 exactly and adds the numbers behind it. The PNG is byte-identical to the previous run's, and every percentile matches the values the previous analysis recomputed outside the record. Up to the 95th percentile, Ours is within 0.012 m of ISAC and climatology within 0.045 m. The quantile regressor (B2) is the one curve that separates: it is 0.25 m short at the 95th percentile and 2.37 m short at the 99th. At the 99th and 99.9th percentiles, Ours and climatology are off ISAC by nearly the same amounts (−0.70 and −0.65 m; +0.447 and +0.446 m). So the tail gap follows the difference between the training and test tails, not a fault in Ours' tail regimes.

### Against expectation

From `tables/percentiles.csv` (values in metres; ISAC's own value, then each curve minus ISAC):

| percentile | ISAC | climatology − ISAC | B2 − ISAC | Ours − ISAC |
|---|---|---|---|---|
| 50th | 2.964 | −0.0075 | +0.0103 | +0.0017 |
| 67th | 3.693 | +0.0316 | +0.0002 | +0.0030 |
| 90th | 5.279 | −0.0048 | −0.0968 | +0.0034 |
| 95th | 6.159 | −0.0450 | −0.2457 | +0.0117 |
| 99th | 10.597 | −0.6472 | −2.367 | −0.7021 |
| 99.9th | 18.528 | +0.4456 | −1.501 | +0.4474 |

- **Climatology lies on ISAC's curve, by construction.** Confirmed: within 0.045 m of ISAC up to the 95th percentile. Its largest vertical gap on the 0.05 m grid (`tables/ecdf_grid.csv`) is 0.0078 in CDF, at 3.65 m. As the context says, this isn't evidence that climatology is a good model.
- **Ours lies on or very close to ISAC's curve up to the 95th percentile, within a few centimetres.** Confirmed: +0.0017 to +0.0117 m at the 50th to 95th, and its largest vertical gap on the grid is 0.0027, at 4.3 m, the smallest of the three models.
- **Above the 95th, a tail gap about the same as climatology's points to the training and test tails, not to Ours' tail regimes.** That is what this run shows. Ours and climatology are 0.70 and 0.65 m short at the 99th, and 0.447 and 0.446 m long at the 99.9th.
- **B2 reaches 1 before ISAC, with the most negative gap at the 99th and 99.9th.** Confirmed: −2.37 m and −1.50 m, the most negative of the three models at both levels. On the grid, B2 has the largest vertical gap of the three (+0.0104 at 6.3 m), and it sits above ISAC at every grid point from 3.8 m upward (for example 0.9799 against 0.9707 at 7 m).
- **A bad model is off by a tenth of a metre or more between the 50th and 90th, or separates by a metre or more in the tail.** No model is off by 0.1 m in the bulk; B2's −0.097 m at the 90th is just under that. B2's tail separates by more than a metre at both the 99th and the 99.9th, so on the context's terms B2 has a bad tail.
- **Against the previous run: the figure identical, the percentiles matching.** Confirmed exactly. See Change since last run.

### Effect size vs significance

The test computes no p-values or intervals, so every gap above is an effect size without a test.

- **Bulk (50th and 67th):** the gaps are millimetres to a few centimetres against a 2.96 m median, less than 1%. These are too small to matter for any use of the abstraction.
- **Tail:** read the horizontal gaps above the 99th percentile with care. ISAC's 99th rests on about 90 targets and its 99.9th on about 9, and its curve is nearly flat there. For example, at 10 m Ours' and ISAC's CDFs differ by only 0.0014, yet the 99th-percentile gap is 0.70 m. A small vertical difference turns into a large horizontal one where the curve is flat. The 99.9th gaps change sign from the 99th for both Ours and climatology, which also points to noise in ISAC's tail rather than a systematic shortfall.
- **B2's tail gap is different in kind:** it is negative at both levels and more than twice as large, and it matches the clamping of B2's per-target quantiles at 0.5% and 99.5%.

### Change since last run

The previous run is `2026-12-21_211156_42134dc-dirty`, with the same models (sha256s identical), data, split, seed, draw count and draw order.

- **The figure is byte-identical** (`cmp` on the two PNGs).
- **All 20 previously quoted percentile values match.** These are the 5 levels × (ISAC and three gaps) in the previous analysis's table, and they match to the digits quoted there.
- **New in this run:** the `ecdf_grid` (381 rows, 0 to 19.0 m) and `percentiles` tables, the 99.9th percentile, and the headline numbers in `results.json`. The previous run has no headline numbers, so `history` shows nothing to compare yet.

### Concerns and anomalies

- **The ECDF grid stops at 19.0 m,** the figure's clip (the largest 99.9th percentile, Ours' 18.975 m, rounded up). Beyond it lie 0.089% of ISAC's values and 0.044–0.100% of each model's draws, and the table doesn't describe them.
- **The 99.9th percentile is barely estimated for ISAC,** at about 9 targets above it. Its gaps should not be quoted as a model property.
- **Stale loose files:** `results/position_error/cdf_3d_error_all.pdf` and `cdf_3d_error_model.pdf` from an earlier version of the test are still next to `cdf_3d_error.pdf`.
- **Run from a working tree with uncommitted changes,** `scripts/cdf.py` and the context only, on top of commit `9db806e`. Neither touches the draws, which is confirmed by the identical figure.

### Next steps

1. **Use this run for Fig. 3.** The figure is unchanged, so the paper needs no change. The README's Fig. 3 link should move to this run, since it now carries the numbers.
2. **If the paper cites the tail,** quote the 95th percentile (Ours +0.012 m, B2 −0.25 m) rather than the 99th or 99.9th, which rest on too few ISAC targets.
3. **Delete or archive the two stale PDFs** next to `cdf_3d_error.pdf`, so the paper copy is unambiguous.

### Review notes

_Reviewer notes go here._
