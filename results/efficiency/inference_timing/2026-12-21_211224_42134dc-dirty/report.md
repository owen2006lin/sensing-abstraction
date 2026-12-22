# efficiency / inference_timing : 2026-12-21_211224_42134dc-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-21T19:23:16 | 2026-12-21T19:24:15 |
| Data and split | written | claude-opus-5-5 | 2026-12-21T21:16:50 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-21T21:16:50 | 2026-12-21T22:40:06 |

| key | value |
|---|---|
| created | 2026-12-21T21:12:24 |
| previous run | – |
| exact rerun of | – |

**Computed notes**

- error generation is 72.0% to 73.0% of the mean total across invocations.
- Model loading (load_seconds) is excluded from every stage and from seconds_per_drop.
- The reference sensing processor's per drop runtime is not measured here; a speedup needs it from elsewhere (5GNRad).
- Run from a working tree with uncommitted changes (spec.json environment.git lists the changed files).

## 1. Context

### What

This test measures how long the trained abstraction takes to replace the sensing processor in a system-level simulator. It takes what the simulator would hand over for a drop: target geometry (`target.csv`) and the channel's multipath components (`snr.csv`). It times everything from there to sampled detections and position errors. This is the paper's Table VII. The paper uses it for the per-drop runtime and the speedup over the reference sensing processor (5GNRad), which appear in the abstract, Section IV-C and the conclusions.

It is a measurement, not a hypothesis test. There is no null, no p-value and no CI. The result is wall-clock seconds per stage on this machine, with the spread across repeated runs and processes.

### How

`scripts/inference.py` saves this record. The run command is `uv run python -m scripts.inference`, with defaults of 3 invocations × (1 warmup + 10 timed runs).

1. **Input.**
   - `load_raw` reads the raw `target.csv` and `snr.csv`. It does not read the feature cache: building features is part of what is timed.
   - The drops kept are the held-out drops of the usual split: `group_split` on `target.csv`'s keys, grouped by (`scenario_id`, `drop_id`), `test_size = 0.2`, seed 42. The earlier timing run on this split had 9,914 targets, 25,360 multipath components and 4,567 drops. `spec.json` records the counts.
   - Channel generation (producing the multipath components) is not timed. It happens upstream in the simulator either way.
2. **Models.** `FullClassifier` from `models/extreme/full_classifier.joblib` (detection) and `FullPositionModel` from `models/position_model.joblib` (range and angle errors). The paths come from `src/model_paths.py`. These are the retrained models (see Caveats, Model provenance).
3. **One timed run** (`run_once`), with `time.perf_counter` around each of three stages:
   - **features:** SNR and multipath aggregation (`build_snr_features`), geometry (`build_geometry_features`), the angle grid (`build_angle_features`) and nearest-neighbour features (`build_nn_features`, extreme fill for isolated targets), joined into the model feature set. The detector-estimate columns don't exist at inference time, so they are filled with nulls; they only feed labels, not features.
   - **detection:** `predict_proba` (independent and pair probabilities), `sample` (Bernoulli and categorical draws), `reassemble` (back onto targets).
   - **error:** `FullPositionModel.sample` on the detected targets only: range regime, range error, angle slips and the 3D position error.
   - **total** is the sum of the three stage times.
4. **Invocations.** The main process starts `--invocations` separate Python processes (`python -m scripts.inference --worker`). Each one loads the input and both models, times the model load once (`load_seconds`), runs `--warmup` untimed runs, then `--runs` timed runs. All runs share one `default_rng(42)`. A fresh process per invocation exposes process-to-process variation (allocator state, caches, CPU frequency) that repeated runs in one process would hide.
5. **Summary** (`summarize`). One row per invocation: mean, min and max of each stage over its runs, plus `seconds_per_drop` = mean total / number of test drops and `seconds_per_target` = mean total / number of test targets.
6. **What is stored.**
   - tables: `runs` (every timed run: invocation, stage times, targets, detections, load time) and `invocations` (the summary)
   - headline scalars: each summary column per invocation, plus its range across invocations (`_lo`, `_hi`), which is the form Table VII reports
   - spec facts: the split, the test-set size, both models with path and sha256, and `hardware` (platform, CPU model, logical cores, RAM)
   - computed notes: error generation's share of the total, that model loading is excluded, and that the reference processor is not measured here

### Expectation

**Against the paper's Table VII and the earlier timing.** Ranges are across invocation means.

| stage | paper Table VII | earlier timing (`main`, previous models, legacy far+ path) |
|---|---|---|
| features | 0.102–0.110 s | 0.038–0.041 s |
| detection | 0.107–0.117 s | 0.052–0.054 s |
| error | 0.682–0.739 s | 0.327–0.342 s |
| total | 0.892–0.966 s | 0.419–0.433 s |
| per drop | (1.95–2.12) × 10⁻⁴ s | (0.918–0.947) × 10⁻⁴ s |
| model load (excluded) | 0.035 s | 0.019–0.020 s |

The earlier timing was a plain script run on this machine on 2026-12-21, not a test record. The paper's numbers came from an earlier run on unrecorded hardware.

**What to expect.**
- **Same order as the earlier timing.** The code path and input are the same, and the retrained models have the same structure. Expect totals within about 10% of 0.42–0.43 s on this machine. A small change could come from the retrained models' tree counts (the regime classifier predicts with its best iterations, which went from 507 to 481 rounds in total over its 5 models) and from the fixed far+ path, which looks up stored breaks instead of recomputing quantiles. Both are small next to the error stage's cost.
- **Error generation dominates**, at about three quarters of the total, as in both the paper and the earlier timing. The script does not time inside the stage, so the record cannot say which part (regime classifier, range sampling, angle sampling) costs most.
- **Invocations agree** to within a few percent. A spread much larger than that means the machine was busy and the run should be repeated on an idle machine.
- **Speedup.** The record does not compute one. With the paper's reference runtime of 36.217–68.767 s per drop, a per-drop time near 0.93 × 10⁻⁴ s gives a speedup of about 3.8 × 10⁵ to 7.5 × 10⁵, about twice the paper's 1.7 × 10⁵ to 3.5 × 10⁵. The analysis should state the speedup only as this ratio, citing where the reference runtime comes from.

**What would be a problem.** A total several times the earlier timing, or error generation no longer dominating, would mean the retrained models or the code changed cost in a way not expected from the retrain. That should be explained before Table VII is updated.

### Caveats

- **Hardware dependent.** The numbers hold only for the machine in `spec.json`'s `hardware` fact. This machine runs WSL2, which is not necessarily the machine the paper's numbers or the reference runtime came from. The paper's table and the speedup must say which hardware each side used.
- **The speedup mixes two measurements.** The reference processor's per-drop runtime (36.217–68.767 s) is not measured here and may come from different hardware and a different set of drops. Treat the speedup as an order of magnitude.
- **Model provenance (retrained).** Both models are written by `uv run python -m scripts.train` (detection and position groups, on the `retrain-extreme` branch). `models/extreme/train_manifest.json` and `models/train_manifest.json` record the commit, split and feature-file hashes. `spec.json` records each model file's sha256, and `data.md` should match them against the manifests.
- **Not the same as the earlier timing.** The earlier run used the previous position model through the legacy far+ path (`legacy_far_plus_quintile`, which recomputes quantiles each call). The retrained model uses stored breaks. Any change against the earlier timing mixes the model change and the code path.
- **Model loading is excluded** from every stage and from the per-drop time. It is a one-off cost per simulation, recorded separately as `load_seconds`.
- **Per drop is an average over the test drops.** Drops have different numbers of targets and multipath components, and the batch processes all 4,567 test drops at once. A simulator calling the abstraction one drop at a time would pay per-call overhead (polars and LightGBM setup) on every drop, so the per-drop time here is a lower bound for that use.
- **Threads are not pinned.** LightGBM and polars may use several cores. The record states the logical core count but does not pin threads, so the number depends on the cores available. The reference runtime's threading is not known here either.
- **The timed work includes random draws.** All runs share one rng, so each run samples different detections and errors. The number of detected targets, and so the error stage's work, varies slightly between runs. `runs` records `n_detected` per run.
- **Warmup.** One untimed run per process absorbs import and first-call costs. The first timed run can still be slightly slower; the min and max per invocation show this.

### Review notes

_Reviewer notes go here._

## 2. Spec

### Settings

| setting | value |
|---|---|
| invocations | 3 |
| runs | 10 |
| warmup | 1 |
| draw_seed | 42 |
| stages | features, detection, error, total |
| timer | time.perf_counter, per stage, inside each timed run |

### Data facts

| split | rows | n_scenarios | n_drops | targets_per_drop | n_multipath_components | role |
|---|---|---|---|---|---|---|
| test | 9914 | 5 | 4567 | 1: 2035, 2: 1016, 3: 628, 4: 477, 5: 411 | 25360 | the input every timed run processes: target geometry and multipath components |

### Models

| model | class | file | sha256 | modified |
|---|---|---|---|---|
| detection | FullClassifier | models/extreme/full_classifier.joblib | 3f6b34abfb50 | 2026-12-21T19:25:16 |
| position | FullPositionModel | models/position_model.joblib | 9ab734efd311 | 2026-12-21T19:25:20 |

<details><summary>model settings</summary>

```json
{
  "detection": {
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
          "best_iteration": 99,
          "num_trees": 99,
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
    "role": "FullClassifier: probabilities, draws and reassembly are the detection stage"
  },
  "position": {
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
    "role": "FullPositionModel: range + angle draws and 3D error are the error stage"
  }
}
```

</details>

### Other facts

| fact | value |
|---|---|
| split | method: GroupShuffleSplit by (scenario_id, drop_id) via group_split on target.csv, test_size: 0.2, random_state: 42 |
| hardware | platform: Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39, logical_cores: 8, cpu: Intel(R) Core(TM) Ultra 5 225H, ram_gb: 12.3 |

### Environment

| key | value |
|---|---|
| commit | 42134dc (retrain-extreme) |
| uncommitted changes | yes, 24 files, sha256 70ee1b43afbf |
| untracked files | 13 |
| python | 3.12.3 |
| packages | numpy 2.5.2, polars 1.44.1, scikit-learn 1.9.0, lightgbm 4.7.0.99, plotly 7.0.0, kaleido 1.5.2, scipy 1.18.1, shap 0.52.0 |
| platform | Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| timestamp | 2026-12-21T21:12:24 |

### Data and split (agent)

#### Dataset

- **Loader:** `load_raw(names = ["target", "detection", "error", "snr"])` from `src/data/load.py`, which reads the raw simulator tables, not the feature cache. Only `target.csv` (target geometry) and `snr.csv` (multipath components) are used; building features from them is part of what is timed.
- **One row of `target.csv` is one target in one drop.** One row of `snr.csv` is one multipath component of a target.
- **Test input** (`spec.json` data.test): 9,914 targets in 4,567 drops over 5 scenarios, with 25,360 multipath components. Every timed run processes all of it.

#### Split

- **Method:** `group_split` on `target.csv`'s keys, a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42` (`spec.json` extra.split). The test drops are kept, and `snr.csv` is cut to the same drops with a semi join.
- **This is the detection test split.** Its counts (9,914 targets, 4,567 drops, drops with 1 / 2 / 3 / 4 / 5 targets = 2,035 / 1,016 / 628 / 477 / 411) match the detection records' test side (`detection/brier` 2026-12-21_192803) and `models/extreme/train_manifest.json`'s held-out entry. So no timed target was used to train the detection model.
- **No training happens in this test.** The training side is not read.

#### Groups and seeds

- **Split groups:** a polars hash of (`scenario_id`, `drop_id`), polars 1.44.1, the same as the training manifests.
- **Split seed:** `random_state = 42`.
- **Draw seed:** each invocation creates one `default_rng(42)` (`spec.json` settings.draw_seed) and uses it for its warmup and its 10 timed runs in turn, so each run samples different detections and errors. All three invocations use the same seed, so invocation i's runs draw the same values as invocation j's.
- **Timer:** `time.perf_counter` around each stage inside each run (settings.timer).

#### Scenario breakdown

| split | targets | drops | scenarios | drops with 1 / 2 / 3 / 4 / 5 targets | multipath components |
|---|---|---|---|---|---|
| test | 9,914 | 4,567 | 5 | 2,035 / 1,016 / 628 / 477 / 411 | 25,360 |

The number of detected targets, and so the error stage's work, varies from run to run: 8,939 to 8,979 across the 30 timed runs (`tables/runs.csv`).

#### Models

I checked each sha256 against the file on disk after the run (both match). The manifests record the feature file's sha256 but not the model files' own.

- **detection:** `FullClassifier` from `models/extreme/full_classifier.joblib`, sha256 `3f6b34abfb50…`, modified 2026-12-21T19:25:16. The same file as every detection record of this retrain.
- **position:** `FullPositionModel` from `models/position_model.joblib`, sha256 `9ab734efd311…`, modified 2026-12-21T19:25:20. The same file as every position record of this retrain. It samples far+ through its stored breaks.

#### Notes

- **Hardware** (`spec.json` extra.hardware): Intel Core Ultra 5 225H, 8 logical cores, 12.3 GB RAM, Linux 6.18 under WSL2. The paper's Table VII text states an Intel Core i7-8700K (six cores, twelve threads) with 8.3 GB RAM, so the paper's timings were not measured on this machine.
- **The machine was idle when the run started.** No test was running. The load average was 3.37, decaying from the tests that had just finished.
- **The run came from a working tree with uncommitted changes**, but only retrained model files, manifests, record pointers and `README.md`. The code is commit `42134dc`.

## 3. Results

### Headline numbers

| invocation | features_mean | features_min | features_max | detection_mean | detection_min | detection_max | error_mean | error_min | error_max | total_mean | total_min | total_max | load_seconds | seconds_per_drop | seconds_per_target | features_mean_lo | features_mean_hi | features_min_lo | features_min_hi | features_max_lo | features_max_hi | detection_mean_lo | detection_mean_hi | detection_min_lo | detection_min_hi | detection_max_lo | detection_max_hi | error_mean_lo | error_mean_hi | error_min_lo | error_min_hi | error_max_lo | error_max_hi | total_mean_lo | total_mean_hi | total_min_lo | total_min_hi | total_max_lo | total_max_hi | load_seconds_lo | load_seconds_hi | seconds_per_drop_lo | seconds_per_drop_hi | seconds_per_target_lo | seconds_per_target_hi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.04081 | 0.03444 | 0.05221 | 0.05326 | 0.04953 | 0.06211 | 0.2416 | 0.2297 | 0.255 | 0.3356 | 0.3185 | 0.3502 | 0.02421 | 7.349e-05 | 3.385e-05 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| 1 | 0.038 | 0.03451 | 0.04182 | 0.05338 | 0.04634 | 0.06308 | 0.2475 | 0.2326 | 0.2661 | 0.3389 | 0.3266 | 0.3552 | 0.01951 | 7.421e-05 | 3.419e-05 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| 2 | 0.03795 | 0.03363 | 0.04177 | 0.05382 | 0.05012 | 0.06288 | 0.2486 | 0.2351 | 0.2566 | 0.3404 | 0.3283 | 0.3492 | 0.02644 | 7.453e-05 | 3.433e-05 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |
| range | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | 0.03795 | 0.04081 | 0.03363 | 0.03451 | 0.04177 | 0.05221 | 0.05326 | 0.05382 | 0.04634 | 0.05012 | 0.06211 | 0.06308 | 0.2416 | 0.2486 | 0.2297 | 0.2351 | 0.255 | 0.2661 | 0.3356 | 0.3404 | 0.3185 | 0.3283 | 0.3492 | 0.3552 | 0.01951 | 0.02644 | 7.349e-05 | 7.453e-05 | 3.385e-05 | 3.433e-05 |

### Tables

CSV files are kept locally and not committed.

- [runs](tables/runs.csv) : 30 rows
- [invocations](tables/invocations.csv) : 3 rows

## 4. Analysis (agent)

### Summary

On this machine (Intel Core Ultra 5 225H, WSL2), the retrained abstraction processes the 4,567 test drops in 0.336–0.340 s, which is (7.35–7.45) × 10⁻⁵ s per drop. Error generation is 72–73% of that. The three invocations agree to within 1.4%. That is about 20% faster than the earlier timing on the same machine (0.419–0.433 s), and the gain is all in the error stage. A direct check outside the record puts it on the fixed far+ path: the old model's legacy rule recomputed four quantiles of the far+ pool for every far+ target. Against the paper's reference runtime of 36.217–68.767 s per drop, the per-drop time gives a speedup of 4.9 × 10⁵ to 9.4 × 10⁵. But the paper's Table VII numbers and its stated hardware (i7-8700K) are not from this machine, so the paper has to say which hardware each number comes from.

### Against expectation

From `tables/invocations.csv` (ranges across the three invocation means):

| stage | this run | earlier timing (same machine, previous models) | paper Table VII |
|---|---|---|---|
| features | 0.0380–0.0408 s | 0.038–0.041 s | 0.102–0.110 s |
| detection | 0.0533–0.0538 s | 0.052–0.054 s | 0.107–0.117 s |
| error | 0.2416–0.2486 s | 0.327–0.342 s | 0.682–0.739 s |
| total | 0.3356–0.3404 s | 0.419–0.433 s | 0.892–0.966 s |
| per drop | (7.349–7.453) × 10⁻⁵ s | (0.918–0.947) × 10⁻⁴ s | (1.95–2.12) × 10⁻⁴ s |
| model load (excluded) | 0.0195–0.0264 s | 0.019–0.020 s | 0.035 s |

- **Totals within about 10% of the earlier 0.42–0.43 s.** Not met: the totals are 20% lower. Features and detection match the earlier timing to within a millisecond. The whole difference is in the error stage, 0.327–0.342 → 0.242–0.249 s.
  - **Cause.** I timed `FullPositionModel.sample` for the old model (`git show HEAD:models/position_model.joblib`) and the retrained one on the same 9,011 test rows, outside this record. Over 10 calls each, the means were 0.307 s against 0.239 s. The old model has no stored far+ breaks, so it samples far+ through `legacy_far_plus_quintile`, which computes four polars quantiles of the pool for every far+ target. The retrained model looks the breaks up. The context had guessed this path was cheap. It isn't: it accounts for about 0.07 s per run, nearly all of the gap.
  - The regime classifier's smaller tree count (481 rounds in total, against 507) can only explain a few percent.
- **Error generation dominates, at about three quarters.** Confirmed: 72.0–73.0% of the mean total (computed note), against "approximately three quarters" in the paper.
- **Invocations agree to within a few percent.** Confirmed. The invocation means span 0.3356–0.3404 s (1.4%). Within an invocation, runs range from 0.3185 to 0.3552 s. The first timed run of each invocation is not consistently slower (0.344, 0.336 and 0.349 s, against a mean of 0.338 s for the other runs), so one warmup is enough.
- **Speedup.** With the paper's reference runtime (36.217–68.767 s per drop), the per-drop time gives 36.217 / 7.453 × 10⁻⁵ ≈ 4.9 × 10⁵ to 68.767 / 7.349 × 10⁻⁵ ≈ 9.4 × 10⁵. That is "more than five orders of magnitude", as the abstract says. It is about 2.7 times the paper's 1.7 × 10⁵ to 3.5 × 10⁵. But it mixes this machine's abstraction timing with a reference runtime from elsewhere (see Concerns).
- **What would be a problem: a total several times the earlier timing, or error generation no longer dominating.** Neither happened.

### Effect size vs significance

There is no test and no p-value. The spread across invocations (1.4% of the total) and within them (about ±5%) is small next to every difference discussed here. The 20% gain over the earlier timing, and the factor of 2.7 against the paper, are both far outside that spread.

### Change since last run

There is no previous record of this test; this is the first. The earlier timing on this machine (2026-12-21, a plain script run, not a record) used the previous models and the legacy far+ path. The comparison is in Against expectation.

### Concerns and anomalies

- **The paper's hardware statement doesn't match this machine.** `spec.json` records an Intel Core Ultra 5 225H with 8 logical cores and 12.3 GB RAM. The paper says the timings came from an Intel Core i7-8700K (six cores, twelve threads) with 8.3 GB RAM under WSL2. Either Table VII keeps its numbers and its hardware statement, and this record isn't its source. Or Table VII takes this run's numbers, and the hardware sentence must change to the Core Ultra 5 225H. The two can't be mixed.
- **The speedup compares two machines.** The reference processor's 36.217–68.767 s per drop isn't measured here. If it was measured on the i7-8700K, a speedup computed from this run's abstraction time overstates the gain by however much faster this machine is. To keep the speedup like for like, either rerun this test on the reference processor's machine or time the reference processor here.
- **The paper's timing very likely includes the legacy far+ cost.** Every position model before this retrain sampled far+ through the legacy rule, which costs about 0.07 s per batch on this machine. This record can't confirm which model the paper's numbers came from. With the fixed model the error stage is cheaper on any hardware.
- **Batched, not per-drop.** As the context says, the per-drop time is an average over one batch of 4,567 drops. A simulator calling the abstraction one drop at a time would pay per-call overhead on every drop. The paper already says this.
- **Run from a working tree with uncommitted changes,** only retrained models, manifests, record pointers and `README.md`. The code is commit `42134dc`.

### Next steps

1. **Decide which machine Table VII reports**, then make the numbers and the hardware sentence agree. If this machine: features 0.038–0.041 s, detection 0.053–0.054 s, error generation 0.242–0.249 s, total 0.336–0.340 s, per drop (7.35–7.45) × 10⁻⁵ s, model load 0.020–0.026 s, CPU Intel Core Ultra 5 225H with 12.3 GB RAM. In the text, "approximately 0.2 ms per drop" becomes about 0.07 ms, and "0.892–0.966 s" becomes 0.336–0.340 s.
2. **Make the speedup like for like.** Time the reference processor on the same machine as the abstraction (or rerun this test on the i7-8700K), then recompute the speedup. With the paper's reference runtime and this run, it would be 4.9 × 10⁵ to 9.4 × 10⁵.
3. **Correct the context's expectation** about the far+ path's cost before the next timing run: the legacy path was a measurable part of the error stage, not negligible.

### Review notes

_Reviewer notes go here._
