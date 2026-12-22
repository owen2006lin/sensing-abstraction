# position_error / cdf : 2026-12-21_211156_42134dc-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-21T19:23:15 | 2026-12-21T19:24:14 |
| Data and split | written | claude-opus-5-5 | 2026-12-21T21:15:11 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-21T21:15:11 | 2026-12-21T22:40:06 |

| key | value |
|---|---|
| created | 2026-12-21T21:11:56 |
| previous run | 2026-12-20_233651_9ea1730-dirty |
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

**Against the previous run.** The previous run (`2026-12-20_233651_9ea1730-dirty`) is the paper's Fig. 3. It used the earlier models and sampled far+ with the pre-fix rule. With the same draw count and rng order, the ISAC and climatology curves should be identical, and the Ours and B2 curves should be indistinguishable by eye from the previous figure: per-target changes from the retrain are small next to the 3–6 m scale of the plot. A visible shift in Ours' or B2's curve would point at the retrain and should show up in `w1_crps` as well.

### Caveats

- **No numbers, no CI, no test.** Any gap has to be judged by eye. ISAC's curve comes from about 9,000 targets that are correlated within scenes, so its upper tail (above about 99%) rests on fewer than 100 targets and is noisy. The model curves rest on about 450,000 draws and are much smoother. A small wiggle between them in the far tail is not evidence of a mismatch.
- **Marginal only.** A model can match the curve while putting large errors on the wrong targets. Climatology does this by construction. Read this figure alongside `w1_crps` (CRPS) and `c2st`.
- **The draws differ from the other position tests.** This test uses 50 draws, while `w1_crps`, `slices` and `c2st` use 199 (at `--n-null 99`), so the model curves are not built from the same samples as those tests.
- **The x axis is clipped** at the largest 99.9th percentile, so the most extreme errors are not shown.
- **Shared model caveats.** These are as in `position_error/w1_crps` and `c2st`:
  - B2's tails are clamped, and it is probably capped rather than converged.
  - Climatology resamples all training-side rows.
- **Model provenance (retrained).** `models/position_model.joblib` and B2 (`src/evaluation/baselines/models/quantile.joblib`) are retrained by `uv run python -m scripts.train` (its `position` and `baselines` groups, on the `retrain-extreme` branch) from `data/feature_cache_extreme/pos_features.csv`. Both use the same two drop-grouped splits as before: train / test, then fit / early stopping, `test_size = 0.2`, seed 42, giving 28,866 fit rows and 7,176 early-stopping rows. `models/train_manifest.json` and `src/evaluation/baselines/models/train_manifest.json` record the commit, environment, split and feature-file sha256. Check both files' sha256 in `spec.json` against them. Fitted values quoted here come from a check fit with the same code and recipe on 2026-12-21 (the fits are seeded and run on CPU); `spec.json` must confirm them.
- **What the retrain changes.** Two things change at once, so this run alone can't pin a difference on one of them:
  - **Encoding.** Isolated targets (no neighbour in the drop; 1,927 of the 9,011 test rows) now carry `nn_norm_range_sep` = `nn_norm_ang_sep` = 1000 instead of null. The range regime classifier and B2 see a large separation instead of a missing value. The slip model's closeness feature, exp(−separation / 5), is about 0 either way.
  - **The far+ fix.** The retrained range model stores its far+ quintile breaks at fit time (`far_plus_breaks`), and isolated targets fall in the most-separated quintile. The previous model sampled with the pre-fix rule (`legacy_far_plus_quintile` in `src/components/range/distributions.py`), which put isolated targets in quintile 1, the closest-neighbour pool. Isolated targets are rarely sampled into far+ (about 0.8 per pass over the test rows with the previous model), so this part should barely move pooled scores.
  - The test rows, the split and ISAC's errors are unchanged, and climatology resamples the same training errors.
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
| quantile regressor | QuantileErrorModel | src/evaluation/baselines/models/quantile.joblib | ecf8e8ac3126 | 2026-12-21T19:25:55 |
| position model | FullPositionModel | models/position_model.joblib | 9ab734efd311 | 2026-12-21T19:25:20 |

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
| commit | 42134dc (retrain-extreme) |
| uncommitted changes | yes, 22 files, sha256 145dd42fcad8 |
| untracked files | 12 |
| python | 3.12.3 |
| packages | numpy 2.5.2, polars 1.44.1, scikit-learn 1.9.0, lightgbm 4.7.0.99, plotly 7.0.0, kaleido 1.5.2, scipy 1.18.1, shap 0.52.0 |
| platform | Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| timestamp | 2026-12-21T21:11:56 |

### Data and split (agent)

#### Dataset

- **Loader:** `load_pos()` from `src/data/load.py`, which now reads `CACHE_PATH` = `data/feature_cache_extreme/`.
- **File:** `data/feature_cache_extreme/pos_features.csv`, sha256 `875c159485473d1680eacd20e956a44be1d2f3bc409fd5e05e1c8df126c24176` (`spec.json` extra.feature_file). This is the extreme-fill cache, in which isolated targets have `nn_norm_range_sep` = 1000. It matches the data sha256 in both training manifests.
- **One row is one detected target.** The ISAC curve is its `position_error_3d_m`.
- **Model inputs:** the models draw for each test row from its 24 `PosFeature` columns (`spec.json` models.quantile regressor.settings.features).

#### Split

- **Method:** `group_split(..., return_tags = True)`, a single `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42` (`spec.json` extra.split). It is the split the position model and B2 were trained with.
- **Training side (36,042 rows):** used in this run only by climatology, which resamples its `position_error_3d_m` values. B2 and the position model were refit on this side by `scripts.train` on 2026-12-21 (28,866 fit rows, 7,176 early-stopping rows) and are loaded from file.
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

I checked each sha256 below against the file on disk after the run (all match). The manifests record the feature file's sha256 but not the model files' own.

- **climatology:** no file. Each draw resamples, with replacement, one of the 36,042 training-side `position_error_3d_m` values, ignoring the features.
- **quantile regressor (B2):** `QuantileErrorModel` from `src/evaluation/baselines/models/quantile.joblib`.
  - sha256 `ecf8e8ac3126…`, modified 2026-12-21T19:25:55.
  - 25 LightGBM quantile regressors on log error, at τ = 0.005 … 0.995, each capped at 1000 rounds. Best iterations range from 540 (τ = 0.995) to 1000.
  - Refit by `scripts.train`'s `baselines` group on the extreme cache; the test side was held out.
- **position model (Ours):** `FullPositionModel` from `models/position_model.joblib`.
  - sha256 `9ab734efd311…`, modified 2026-12-21T19:25:20.
  - Range model: a regime classifier with 5 cross-fitted models (best iterations 111, 96, 91, 75, 108). The bulk regression has 27,513 residuals. The non-bulk pools have sideband+ 182, sideband− 188, far+ 673, far− 19 and near 119 rows. far+ is sampled through the stored breaks (0.2593, 1.647, 25.76, 78.39; `far_plus_fill` 1000), so isolated targets draw from the most-separated quintile.
  - Angle model: grid quantization (ngrid 32) plus sampled slips, identical to the previous model (`position_error/angle_w1`).
  - Retrained by `scripts.train`'s `position` group; the test side was held out.

#### Notes

- **The far+ path is the fixed one.** The previous run (`2026-12-20_233651_9ea1730-dirty`) used the committed pre-fix sampling code. This run uses the retrained model, which stores its far+ breaks, so the context's old caveat no longer applies.
- **`data` and the split are identical to the previous run's;** the models and the feature file changed with the retrain.
- **The loose PDF** `results/position_error/cdf_3d_error.pdf` was rewritten by this run. The older `cdf_3d_error_all.pdf` and `cdf_3d_error_model.pdf` in the same folder come from an earlier version of the test.
- **The run came from a working tree with uncommitted changes**, but only retrained model files, manifests, record pointers and `README.md`. The code is commit `42134dc`.

## 3. Results

### Headline numbers

_None._

### Figures

![ECDF of 3D error: ISAC (truth), position model, quantile regressor, climatology, x axis clipped at the largest 99.9th percentile](figures/cdf_3d_error.png)

## 4. Analysis (agent)

### Summary

After the retrain, the figure looks the same as the paper's Fig. 3. All four curves lie on top of one another through the bulk, up to about 5 m. Ours and climatology can't be told apart from ISAC anywhere on the plot. The quantile regressor (B2) is the only curve that visibly separates: it sits above the others between about 5 and 9 m, so it reaches 1 too early. Fig. 3 can be regenerated from this run without any change to the caption or the text.

### Against expectation

The figure has no numbers of its own. Where a number helps, I quote percentiles of the same curves, recomputed outside this record with the script's own `load_test_split` and `build_curves` (same data, models, seed and 50 draws, so the same values the figure plots):

| percentile | ISAC (m) | climatology − ISAC | B2 − ISAC | Ours − ISAC |
|---|---|---|---|---|
| 50th | 2.964 | −0.0075 | +0.0103 | +0.0017 |
| 67th | 3.693 | +0.0316 | +0.0002 | +0.0030 |
| 90th | 5.279 | −0.0048 | −0.0968 | +0.0034 |
| 95th | 6.159 | −0.0450 | −0.2457 | +0.0117 |
| 99th | 10.597 | −0.6472 | −2.367 | −0.7021 |

- **Climatology lies on ISAC's curve, by construction.** Confirmed by eye over the whole plot, and within 0.045 m up to the 95th percentile. As the context says, this isn't evidence that climatology is a good model.
- **Ours lies on or very close to ISAC's curve up to about the 95% level.** Confirmed: the blue line is hidden under the black one, and it is within 0.012 m of ISAC at the 50th, 67th, 90th and 95th percentiles. At the 99th it is 0.70 m short, about the same as climatology's 0.65 m, so the gap tracks the difference between the training and test tails rather than a fault in Ours' tail regimes.
- **B2 is the most likely to reach 1 before ISAC.** Confirmed. The dashed orange line is the one curve visibly above the rest, from about 5 m to about 9 m. It is 0.10 m short at the 90th percentile, 0.25 m at the 95th and 2.37 m at the 99th.
- **A bad model is off in the bulk, or its tail separates by a metre or more.** No curve is off in the bulk. B2's tail separates by more than 2 m at the 99th percentile.
- **Against the previous run: ISAC and climatology identical, Ours and B2 indistinguishable by eye.** Confirmed. See Change since last run.

### Effect size vs significance

There is no p-value. The effect size is the horizontal gap between curves, in metres.
- **Ours and climatology:** at most about 1–5 cm below the 95% level. That can't be seen on the plot and doesn't matter for errors of 3–6 m.
- **B2:** the gap is visible between about 5 and 9 m. On this linear axis, which runs to about 19 m, the 99th-percentile gaps (0.65–0.70 m for climatology and Ours, 2.4 m for B2) are squeezed into the top 1% of the y axis, so they're hard to read from the figure itself.

### Change since last run

The previous run is `2026-12-20_233651_9ea1730-dirty`, the paper's current Fig. 3, with the same 50 draws and rng order. This run changes the models (retrained), the feature file (isolated separations null → 1000) and the far+ path (fixed).

- **The figures can't be told apart by eye.** The axis range is the same, and every curve sits in the same place. The PNG files differ byte for byte, as expected with retrained models.
- **ISAC and climatology are unchanged.** ISAC is the same data, and climatology draws first from the same rng, so its percentiles are the same as the previous run's (99th 9.950 m in both).
- **Ours** moved by a few millimetres in the bulk. Against the previous run's percentiles (quoted in its analysis), its gap to ISAC was +0.0014, +0.0032, +0.0061 and +0.0148 m at the 50th–95th, and is now +0.0017, +0.0030, +0.0034 and +0.0117 m. At the 99th it went from −0.661 to −0.702 m. That is draw noise in the top 1% of 450,550 draws.
- **B2** is essentially unchanged: 99th percentile 8.235 → 8.230 m.

### Concerns and anomalies

- **The tail can't be read from this figure.** With a linear x axis out to the 99.9th percentile, everything above the 95% level is compressed against the top of the plot. B2's tail shortfall shows; the shared shortfall of about 0.7 m at the 99th percentile for Ours and climatology doesn't.
- **The percentiles quoted here are not part of the record.** The current version of the test stores only the figure. They come from the same code path and seed, so they describe exactly these curves, but they are not in `results.json`.
- **Stale loose files:** `results/position_error/cdf_3d_error_all.pdf` and `cdf_3d_error_model.pdf` from an earlier version of the test are still next to this run's `cdf_3d_error.pdf`.
- **Run from a working tree with uncommitted changes,** only retrained models, manifests, record pointers and `README.md`. The code is commit `42134dc`.

### Next steps

1. **Use this run's figure for Fig. 3.** No caption or text change is needed; the figure's subtitle (9,011 elements, 4,478 drops, 5 scenarios, 50 draws) is unchanged. `results/position_error/cdf_3d_error.pdf` is the paper copy.
2. **Store the percentile table in the record again** (as `tables/percentiles.csv`), so the tail gaps can be cited without recomputing them. This needs a small change to `scripts/cdf.py` and its context.
3. **Delete or archive the two stale PDFs** next to `cdf_3d_error.pdf`, so the paper copy is unambiguous.

### Review notes

_Reviewer notes go here._
