# position_error / angle_w1 : 2026-12-20_180202_9ea1730-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-20T17:48:24 | 2026-12-20T17:53:46 |
| Data and split | written | claude-opus-5-5 | 2026-12-20T18:03:12 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-20T18:03:59 | 2026-12-20T18:11:46 |

| key | value |
|---|---|
| created | 2026-12-20T18:02:02 |
| previous run | – |
| exact rerun of | – |

**Computed notes**

- W1 null p value at its floor 1/(30 + 1) = 0.0323 for: no slip az, no slip el, angle model el.
- no slip az: largest difference between its draw columns is 0 deg (identical columns put its null p at the floor for any W1 > 0).
- no slip az on the 8750 test rows with no slip in either axis: largest |draw - ISAC| = 8.49e-14 deg; on the 261 slipped rows: median 1.97 deg.
- no slip el: largest difference between its draw columns is 0 deg (identical columns put its null p at the floor for any W1 > 0).
- no slip el on the 8750 test rows with no slip in either axis: largest |draw - ISAC| = 7.59e-14 deg; on the 261 slipped rows: median 4.95e-14 deg.
- The nn_norm_range_sep slices drop the 1927 test rows with a null separation (no neighbour).
- Run from a working tree with uncommitted changes (spec.json environment.git lists the changed files).

## 1. Context

### What

This test measures how closely the simulator's angle error matches ISAC's on held-out scenes, one axis at a time:
- **azimuth error** (`rx_azimuth_error_deg`)
- **elevation error** (`rx_elevation_error_deg`)

The measure is the 1D Wasserstein distance (W1, in degrees) between the real errors and the model's pooled draws. Each W1 gets a scene-bootstrap 95% CI and a Monte Carlo null p-value. The test compares three models:
- **climatology:** ignores the features
- **no slip:** grid quantization only
- **the angle model:** quantization plus sampled grid slips, the production `AngleModel` inside `FullPositionModel`

The angle model says the estimated angle is the true angle snapped to a 32-cell grid in (u, v) space, sometimes offset by a whole number of cells (a slip). The quantization part is deterministic given the true angle. The only random part is the slip. The test asks two things:
- whether adding slips brings the error distribution closer to ISAC's than quantization alone
- whether what remains is consistent with sampling noise

Angle errors feed the 3D position error (`position_error/w1_crps`). An angle model that gets the slip rate or size wrong puts the error in the wrong tail of the position error. This test is the paper's angle W1 table.

### How

`src/evaluation/angle_tests.py` runs everything at module level: it builds the models, then loops over the two axes.

1. **Data and split.**
   - `load_pos()` reads `data/feature_cache/pos_features.csv`, with one row per detected target.
   - This is the default cache, not the extreme-fill one. Targets with no neighbour have a null `nn_norm_range_sep`.
   - `group_split(..., return_tags = True)` is a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42`, grouped by a polars hash of (`scenario_id`, `drop_id`). This rebuilds the split that `scripts/train.py` used: `models/train_manifest.json` lists 9,011 held-out rows over 5 scenarios and 4,478 drops.
   - All W1 values are computed on these 9,011 rows (`X_val`, `y_val`).
2. **Models.** Each is a draws matrix of shape (9,011, `N_DRAWS = 30`) per axis. All three share one `default_rng(seed = 42)`, used in this order: climatology, no slip, angle model.
   - **angle model** (`sample_angles`):
     - `FullPositionModel.load("models/position_model.joblib").angle_model`.
     - `predict_proba` gives per-target slip probabilities `p_u`, `p_v` from the `SlipModel` logistic regression. Its inputs are the log edge distance `log(0.5 − |frac| + 1e-3)`, the neighbour closeness `exp(−nn_norm_range_sep / 5)` (null filled with the batch maximum) and `rss_max`.
     - The rows are tiled 30 times (`tile_frame`), then sampled in one call to `AngleModel.sample`.
     - Per axis, a slip happens with probability `p`. It goes toward the nearest grid edge with probability 0.935. Its size (1–4 cells) comes from `SlipMagModel`, a logistic regression on `log_R` and `rss_max`.
     - The estimate is `(ku_true + slip) / 32` in u and v. It is mapped back to (az, el) by `inv_uv`, with AZ0 = 30°.
     - `az_err` = az_est − az_true, wrapped to [−180, 180). `el_err` = el_est − el_true.
     - u and v slips are drawn independently given the features. Elevation depends on v only. Azimuth depends on both.
   - **no slip** (`no_slip_draws`): the same `AngleModel.sample` with `p_u = p_v = 0`. Every draw is pure quantization, so all 30 columns are identical.
   - **climatology** (`climatology_draws`): resamples each axis's training-side errors with replacement, independently of the features. It uses all 36,042 training-side rows: the fit and early-stopping rows together.
3. **Pooled W1** (`score_models(y_true, scene, models, n_boot = 1000)`, with no CRPS for this test). `w1` is `scipy.stats.wasserstein_distance` between the 9,011 real errors and all 270,330 draws pooled.
4. **Scene bootstrap CI** (`scene_bootstrap`, seed 42).
   - Whole scenes (`scenario_id`, `drop_id`) are resampled with replacement 1000 times, and W1 is recomputed on each resample.
   - The CI is the 2.5% and 97.5% percentiles.
   - Every model uses the same seed, so the models see the same scene resamples.
5. **MC null p** (`w1_null`, called inside `score_models` for every model).
   - The null hypothesis is that the model is the true data-generating process. The real error column is then exchangeable with the 30 draw columns.
   - The 31 columns are pooled, and each is scored by its mean W1 to the other 30. With equal sizes, W1 is the mean absolute difference of the sorted columns.
   - The p-value is one-sided: p = (1 + #{draw scores ≥ real score}) / 31, with floor 1/31 ≈ 0.032.
   - The script also calls `w1_null` again for the angle model alone, to plot its null histogram. That gives the same p.
6. **Other outputs.**
   - `plot_marginals`: real against pooled histograms per axis.
   - `slice_metrics` / `plot_slices`: W1 in 8 equal-mass bins of `az_off_boresight`, `rx_elevation_deg` and `nn_norm_range_sep`, with no CI and no null.
7. **What is stored.** At present, nothing. The script prints a table per axis (`print_table`: W1 [lo, hi] and `w1_null_p` per model) and opens the figures with `.show()`. It does not create a `TestRecord` or save one. It has to be converted before the run can be recorded (see Caveats).

**Paper claims the run should confirm:**
- 9,011 targets, 30 draws, and a smallest possible p of 0.032
- the text's statement that the remaining elevation mismatch of the angle model is "under 0.01°"

### Expectation

**Effect size is W1 in degrees.** One u-cell is 1/32, about 1.79° of azimuth at boresight, and more off boresight and at higher elevation. Quantization error alone is therefore within about ±0.9°, and a single slip moves the error by about 1.8°. A W1 of 0.01° is a tiny fraction of a cell. Read every W1 against that scale, and compare models on the same axis.

**No slip is the main reference.** Quantization exactly reproduces ISAC's error on rows where ISAC did not slip. On the training side, on the 35,093 of 36,042 rows with no slip in either axis, the no-slip error equals the label exactly. So the no-slip W1 measures only the mass of slipped rows that it puts at the quantization error instead. About 1.5% (u) and 1.3% (v) of training rows slipped. The gap between no slip and the angle model is what the slip model adds.

**A good angle model** has a W1 well below no slip on both axes, ideally a small fraction of it. Its null p-value is not small: the leftover mismatch is about the size the model's own draws produce between each other.

**A bad angle model** has a W1 close to no slip. That means slips are too rare, too large, or in the wrong direction. Or its W1 is above no slip, meaning it adds slips where ISAC has none. The marginal plot's tails show which.

**Climatology.** It resamples the training errors, so its pooled marginal matches ISAC's up to the shift between training and test, and its pooled W1 can be small. It may even beat the angle model, and that is not evidence that climatology is the better model: pooled W1 cannot see the link between error and features. The slices show this. Climatology should be clearly worse in the bins of `az_off_boresight` and `rx_elevation_deg`, since the quantization error depends on where the target sits on the grid.

**Azimuth vs elevation.** Azimuth depends on both u and v slips and is stretched off boresight. Expect a larger W1 on azimuth, and a W1 that grows with `az_off_boresight` in the slices. Elevation depends on v only.

**Significance.** The p floor is high (0.032), so 30 draws cannot give strong evidence against the null. A p at the floor means only that the real W1 is above all 30 null scores. For no slip, p is at the floor by construction (see Caveats). So it says nothing, and W1 decides. For the angle model, most rows have a slip probability near 0, and their draws barely vary. The null's spread is therefore narrow, and even a small mismatch in the slip rate can put p at its floor. A p at the floor on the angle model is likely, and is not by itself a verdict.

### Caveats

- **No-slip p is fixed at the floor.** Its 30 columns are identical, so the W1 between draws is 0. Each draw's score is W1/30 and the real score is W1. For any W1 > 0, p = 1/31. Report its W1 and CI, not its p.
- **The point estimate can sit outside its own CI.** W1 is never negative, and resampling whole scenes almost always adds mismatch. So when the true W1 is near 0, the bootstrapped W1 values sit above the full-sample value, and the percentile interval can lie entirely above the point estimate. The paper's angle model azimuth result, 0.0059 [0.0060, 0.0132], shows this. It is a property of the percentile method, not a code bug, and a rerun will not remove it. A basic (pivotal) interval, 2θ̂ − q_hi to 2θ̂ − q_lo, or reporting the bootstrap bias, would fix it. That needs a change to `score_models`, which `range_w1` and `position_error/w1_crps` share.
- **Slips are rare, and the slip model's coupling is simplified.** About 1–2% of rows slip per axis, so the W1 is decided by a few hundred held-out rows. The u and v slips are drawn independently given the features, and a slip that moves both axes at once is not modelled. The draws use the same magnitude probabilities for u and v. Pooled W1 per axis cannot see the joint.
- **The slices have no CI and no null.** 8 equal-mass bins give about 1,100 rows each, so only a few dozen slipped rows per bin. Read them as shape only.
  - The `nn_norm_range_sep` slice drops the 1,927 held-out rows with a null separation (no neighbour), so it covers about 7,084 rows.
- **Climatology uses more training rows than the angle model.** Climatology resamples all 36,042 training-side rows. The slip model was fit on the 28,866 fit rows (`models/train_manifest.json`). No held-out row is used by either.
- **Draws depend on the order of the rng calls.** One `default_rng(42)` feeds all three models in turn. Changing the models, their order or `N_DRAWS` changes the angle model's draws even with the same seed. Only an exact rerun of the same code reproduces the numbers.
- **The p floor** is 1/31 ≈ 0.032. `position_error/w1_crps` now uses 199 draws (floor 0.005). If the two are reported side by side, the different floors should be stated.
- **Split reproducibility.** The held-out set is rebuilt from a polars hash of (`scenario_id`, `drop_id`). A different polars version, or a different `pos_features.csv` from the one in the manifest (sha256 `0d444435…`), could change the split and let training scenes leak into the test side. `data.md` should confirm that the 9,011 rows and the cache hash match.
- **The script must be converted before it can be recorded.** `src/evaluation/angle_tests.py` is a module that runs on import. It does not build a `TestRecord`, record the scores or figures, or call `save()`. The duplicate `w1_null` call for the angle model can be dropped in the conversion. The run also needs the sha256 of `models/position_model.joblib` in `spec.json`, matched against the manifest.

### Review notes

_Reviewer notes go here._

## 2. Spec

### Settings

| setting | value |
|---|---|
| n_draws | 30 |
| draw_seed | 42 |
| draw_order | climatology, no slip, angle model |
| n_boot | 1000 |
| bootstrap_seed | 42 |
| alpha | 0.05 |
| bootstrap_groups | (scenario_id, drop_id) |
| ci | percentile |
| null_p | one sided (draw score >= real score) |
| null_p_floor | 0.03226 |
| axes | az: rx_azimuth_error_deg, el: rx_elevation_error_deg |
| slice_features | az_off_boresight, rx_elevation_deg, nn_norm_range_sep |
| n_slice_bins | 8 |

### Data facts

| split | rows | n_scenarios | n_drops | targets_per_drop | role | n_slip_u | n_slip_v | n_slip_any |
|---|---|---|---|---|---|---|---|---|
| train | 36042 | 5 | 17910 | 1: 9248, 2: 3076, 3: 2683, 4: 1922, 5: 981 | climatology resamples these errors | 529 | 461 | 949 |
| test | 9011 | 5 | 4478 | 1: 2295, 2: 792, 3: 679, 4: 465, 5: 247 | every W1 is computed on these rows | 150 | 123 | 261 |

### Models

| model | class | file | sha256 | modified |
|---|---|---|---|---|
| angle model | AngleModel | models/position_model.joblib | b732d71b22d5 | 2026-12-19T20:34:18 |
| no slip | AngleModel | models/position_model.joblib | b732d71b22d5 | 2026-12-19T20:34:18 |
| climatology | – | – | – | – |

<details><summary>model settings</summary>

```json
{
  "angle model": {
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
    },
    "role": "FullPositionModel.angle_model: grid quantization plus sampled slips"
  },
  "no slip": {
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
    },
    "role": "the same AngleModel with p_u = p_v = 0"
  },
  "climatology": {
    "role": "training side errors resampled with replacement per axis, no features"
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
| uncommitted changes | yes, 18 files, sha256 f9162eda50c5 |
| untracked files | 8 |
| python | 3.12.3 |
| packages | numpy 2.5.2, polars 1.44.1, scikit-learn 1.9.0, lightgbm 4.7.0.99, plotly 7.0.0, kaleido 1.5.2, scipy 1.18.1, shap 0.52.0 |
| platform | Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| timestamp | 2026-12-20T18:02:02 |

### Data and split (agent)

#### Dataset

- **Loader:** `load_pos()` from `src/data/load.py`.
- **File:** the default position cache `data/feature_cache/pos_features.csv`, sha256 `0d44443503fc7f0cc3e1ea511211457b8cbe37381b107628d112b5176b006cfb`. This is the same hash as the position entry in `models/train_manifest.json`.
- **One row is one detected target**, with:
  - the 24 `PosFeature` columns as inputs
  - the labels `rx_azimuth_error_deg` and `rx_elevation_error_deg`, which the test compares against
  - `slip_u` and `slip_v`, used only to count slipped rows and for the computed notes
- This is not the extreme-fill cache. Targets with no neighbour have a null `nn_norm_range_sep`.

#### Split

- **Method:** `group_split(tags, labels, features, return_tags = True)`, a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42` (`spec.json` extra.split).
- **Training side (36,042 rows):**
  - Climatology resamples its errors.
  - `scripts/train.py` split this same side again, into 28,866 fit rows and 7,176 early-stopping rows (`models/train_manifest.json`; 28,866 + 7,176 = 36,042). The slip model was fit on the 28,866 fit rows.
- **Test side (9,011 rows):** every W1, CI, null p and slice is computed on these rows. No model was fit on them.
- **No folds inside the test.** The scene bootstrap resamples the test side only.

#### Groups and seeds

- **Groups:** the split and the bootstrap both group by (`scenario_id`, `drop_id`). The split uses a polars hash of the pair (polars 1.44.1, the same version as in the training manifest). The bootstrap uses `scene_ids`, the same hash.
- **Split seed:** `random_state = 42`.
- **Draw seed:** `default_rng(42)`, shared by the three models in the order climatology, no slip, angle model (`spec.json` settings.draw_order). 30 draws per model.
- **Bootstrap seed:** 42 inside `scene_bootstrap`, with 1000 resamples. Each model and axis restarts the seed, so they all use the same scene resamples.
- **MC null:** no seed of its own. It reuses the 30 draw columns.

#### Scenario breakdown

| split | rows | scenarios | drops | drops with 1 / 2 / 3 / 4 / 5 targets | rows with u slip | rows with v slip | rows with any slip |
|---|---|---|---|---|---|---|---|
| train | 36,042 | 5 | 17,910 | 9,248 / 3,076 / 2,683 / 1,922 / 981 | 529 (1.47%) | 461 (1.28%) | 949 (2.63%) |
| test | 9,011 | 5 | 4,478 | 2,295 / 792 / 679 / 465 / 247 | 150 (1.66%) | 123 (1.37%) | 261 (2.90%) |

- The test-side counts match the "test (held out, unused)" entry in `models/train_manifest.json`.
- 1,927 test rows have a null `nn_norm_range_sep` (computed notes), so the separation slices cover 7,084 rows.
- 8,750 test rows have no slip in either axis.

#### Models

- **angle model:** `FullPositionModel.angle_model` from `models/position_model.joblib`.
  - sha256 `b732d71b22d5279efc133ec6e10059a9892677cd709a3c21e669cbc2b1922415`, modified 2026-12-19T20:34:18. Both match the manifest.
  - An `AngleModel` (32-cell grid) with a `SlipModel`. The slip model is a logistic regression with C = 10 on edge, closeness and rss: coefficients −1.223, 2.450 and −0.0868, intercept −16.99.
  - Its `SlipMagModel` is a scaled logistic regression on `log_R` and `rss_max` over slip sizes 1–4, and slips go toward the nearest edge with probability 0.935.
  - Trained by `scripts/train.py` on the 28,866 fit rows. The test side was held out.
- **no slip:** the same file and object, sampled with `p_u = p_v = 0`. Nothing is fitted beyond the grid.
- **climatology:** no file. It resamples each axis's errors from the 36,042 training-side rows, with replacement. Nothing on the test side is used.

#### Notes

- **The frozen context's description of the script is out of date.** The context (step 7 of How, and the last caveat) says `angle_tests.py` runs at module level and saves nothing. The script was converted before this run to a `main()` that builds and saves this `TestRecord`. Its procedure, settings, rng order and `w1_null` call are the ones the context describes. Every count and hash I checked matches `spec.json` and `models/train_manifest.json`.
- The run used a working tree with uncommitted changes (`spec.json` environment.git: dirty, commit `9ea1730`). `src/evaluation/angle_tests.py` itself is among the changed files.

## 3. Results

### Headline numbers

| model | axis | w1 | w1_lo | w1_hi | w1_null_p |
|---|---|---|---|---|---|
| climatology | az | 0.02171 | 0.01913 | 0.0378 | 0.2903 |
| no slip | az | 0.01355 | 0.009506 | 0.01999 | 0.03226 |
| angle model | az | 0.005895 | 0.0055 | 0.01372 | 0.7419 |
| climatology | el | 0.01614 | 0.009564 | 0.02924 | 0.09677 |
| no slip | el | 0.01269 | 0.008338 | 0.01782 | 0.03226 |
| angle model | el | 0.009133 | 0.005554 | 0.01421 | 0.03226 |

### Tables

CSV files are kept locally and not committed.

- [slices_az_az_off_boresight](tables/slices_az_az_off_boresight.csv) : 24 rows
- [slices_az_rx_elevation_deg](tables/slices_az_rx_elevation_deg.csv) : 24 rows
- [slices_az_nn_norm_range_sep](tables/slices_az_nn_norm_range_sep.csv) : 24 rows
- [slices_el_az_off_boresight](tables/slices_el_az_off_boresight.csv) : 24 rows
- [slices_el_rx_elevation_deg](tables/slices_el_rx_elevation_deg.csv) : 24 rows
- [slices_el_nn_norm_range_sep](tables/slices_el_nn_norm_range_sep.csv) : 24 rows
- [scores](tables/scores.csv) : 12 rows
- [angle_table](tables/angle_table.csv) : 6 rows

### Figures

![Real azimuth error's mean W1 to the 30 angle model draws against each draw's mean W1 to the others](figures/w1_null_angle_model_az.png)

![ISAC azimuth error against each model's pooled draws (0.1% to 99.9% of ISAC)](figures/marginals_az.png)

![W1 of azimuth error in 8 equal mass bins of az_off_boresight, no CI](figures/slices_az_az_off_boresight_w1.png)

![W1 of azimuth error in 8 equal mass bins of rx_elevation_deg, no CI](figures/slices_az_rx_elevation_deg_w1.png)

![W1 of azimuth error in 8 equal mass bins of nn_norm_range_sep, no CI](figures/slices_az_nn_norm_range_sep_w1.png)

![Real elevation error's mean W1 to the 30 angle model draws against each draw's mean W1 to the others](figures/w1_null_angle_model_el.png)

![ISAC elevation error against each model's pooled draws (0.1% to 99.9% of ISAC)](figures/marginals_el.png)

![W1 of elevation error in 8 equal mass bins of az_off_boresight, no CI](figures/slices_el_az_off_boresight_w1.png)

![W1 of elevation error in 8 equal mass bins of rx_elevation_deg, no CI](figures/slices_el_rx_elevation_deg_w1.png)

![W1 of elevation error in 8 equal mass bins of nn_norm_range_sep, no CI](figures/slices_el_nn_norm_range_sep_w1.png)

## 4. Analysis (agent)

### Summary

Adding slips brings the angle error closer to ISAC's than quantization alone on both axes:
- **azimuth:** W1 0.005895° against 0.01355° for no slip, 56% lower
- **elevation:** W1 0.009133° against 0.01269°, 28% lower

All of these are well under 1% of a 1.79° grid cell. On azimuth the angle model is consistent with its own sampling noise (null p = 0.7419). On elevation its p is at the floor (0.0323), with the real score just above the largest of the 30 null scores. The slices suggest the model puts v slips at far separations and high elevations, where ISAC has fewer.

### Against expectation

- **Quantization reproduces ISAC exactly without slips.** Confirmed on the test side. On the 8,750 test rows with no slip in either axis, the largest |no-slip draw − ISAC| is 8.49e-14° for azimuth and 7.59e-14° for elevation (computed notes). The whole W1 of every model therefore comes from the 261 slipped rows (2.90%) and from how each model spreads its mass over them.
- **A good angle model has a W1 well below no slip, with a null p that is not small.**
  - Azimuth meets this: 0.005895 [0.0055, 0.01372] against no slip's 0.01355 [0.009506, 0.01999], with p = 0.7419. The null figure puts the real score (0.0081) near the middle of the 30 null scores, which run from about 0.007 to 0.015.
  - Elevation meets it only partly: 0.009133 [0.005554, 0.01421] against 0.01269 [0.008338, 0.01782], with p = 0.0323 at the floor. The real score (0.0096) is above every null score, the largest being about 0.009.
  - Neither axis has the angle model's W1 close to or above no slip in the pooled numbers.
- **Climatology can have a small pooled W1 but should lose in the slices.**
  - Pooled, it is the worst of the three on both axes: azimuth 0.02171 [0.01913, 0.0378], elevation 0.01614 [0.009564, 0.02924].
  - Its null p is not small (azimuth 0.2903, elevation 0.09677), because its draws come from the same marginal as ISAC's, so the null cannot reject it.
  - In the slices it is far worse, as expected:
    - azimuth W1 per bin of `az_off_boresight` 0.0492–0.2256, against 0.0104–0.0294 for no slip
    - azimuth W1 per bin of `rx_elevation_deg` 0.0801–0.4843
    - elevation W1 per bin of `rx_elevation_deg` 0.065–0.243
- **Azimuth should have a larger W1 than elevation.** Not confirmed.
  - No slip is about equal on the two axes (0.01355 vs 0.01269). The angle model is lower on azimuth (0.005895) than on elevation (0.009133).
  - Within azimuth, the slices do grow toward the edges: no-slip W1 is 0.0291–0.0294 in the two bins around +28° and +44° off boresight, against 0.0104–0.0201 in the middle bins. The highest elevation bin (54.1°) is the worst for both no slip (0.0439) and the angle model (0.0336).
- **Paper claim: elevation mismatch "under 0.01°".** The point estimate supports it (0.009133°), but the CI reaches 0.01421°. "Under 0.01°" holds for the point estimate only.
- **Paper claims: 9,011 targets, 30 draws, p floor 0.032.** Confirmed (`spec.json`: test rows 9,011, n_draws 30, null_p_floor 0.03226).

### Effect size vs significance

- **Scale.** All six W1 values are between 0.0059° and 0.0217°. A grid cell is about 1.79° at boresight, and a single slip moves the error by about that much. Even climatology's azimuth W1 is about 1.2% of a cell. For the 3D position error these angle mismatches are tiny. What matters is which model has the right shape, not whether any of them is "far off".
- **No slip, p = 0.0323 on both axes.** This is the floor by construction: its 30 columns are identical (largest column difference 0°, computed notes). It carries no information. Its W1 is the effect size.
- **Angle model, azimuth, p = 0.7419.** This is not at the floor. The leftover 0.0059° is the size of the mismatch between the model's own draws.
- **Angle model, elevation, p = 0.0323.** This is at the floor of a coarse test (1/31): the real score is above all 30 null scores, but only just (0.0096 against about 0.009). With 30 draws, this is weak evidence. A rerun with different draws could plausibly give p of 0.06–0.1. The effect behind it, 0.0091°, is about 0.5% of a cell. It is real enough to look into (see the slices below), but it would not change a decision about using the model.
- **Climatology, p = 0.2903 (azimuth) and 0.09677 (elevation).** Not rejecting climatology shows what the pooled null cannot see: a model with the right marginal and no feature dependence passes it. The p-value here is not evidence that climatology is good.
- **CIs overlap, but the comparison is paired.** The angle model's and no slip's CIs overlap on both axes. They use the same scene resamples, though, so the overlap understates how sure the ordering is. No paired difference CI was computed.

### Change since last run

This is the first recorded run of this test, so there is no change table.

The paper's earlier, unrecorded value for the angle model on azimuth was 0.0059 [0.0060, 0.0132] (from the user's notes). This run gives 0.005895 [0.0055, 0.01372]:
- The point estimate is the same to two significant figures.
- The CI differs, and the point estimate now lies inside it, just: 0.0004 above the lower end and 0.0078 below the upper end.
- Nothing records how the earlier run was set up, such as its draw order, bootstrap seed or resample count. So the cause of the different CI cannot be determined, and the earlier CI cannot be called nondeterminism.

### Concerns and anomalies

- **The frozen context is out of date about the script.** It says `angle_tests.py` saves nothing and must be converted. It was converted before this run, with the same procedure and settings (see `data.md` Notes). The context template should be updated and signed off again.
- **The percentile CIs are skewed upward, as the context's caveat predicted.**
  - Angle model azimuth: 0.005895 in [0.0055, 0.01372].
  - Climatology azimuth: 0.02171 in [0.01913, 0.0378].
  - In both, the point estimate sits near the lower end. That matches the upward bias of a bootstrapped W1 near 0. No point estimate is outside its CI in this run (no computed note flagged one), but the azimuth one is close.
- **In several slices the angle model is worse than no slip.**
  - Elevation by `rx_elevation_deg`:
    - 27.6°: 0.0178 vs 0.0108
    - 40.3°: 0.0100 vs 0.0070
    - 54.1°: 0.0198 vs 0.0100
  - Elevation by `nn_norm_range_sep`:
    - around 64: 0.0124 vs 0.0093
    - around 86: 0.0223 vs 0.0184
    - around 118: 0.0162 vs 0.0045
  - Azimuth by `nn_norm_range_sep`:
    - 45.3: 0.0095 vs 0.0065
    - 64.3: 0.0133 vs 0.0076
    - 85.9: 0.0121 vs 0.0080
  - The pattern is consistent: at medium to far separations, the model adds slips where ISAC has fewer. The closeness feature `exp(−sep/5)` is effectively 0 beyond a separation of about 20, so out there the slip rate depends only on edge distance and rss.
  - Each bin has about 1,100 rows and only a few dozen slipped rows, with no CI. This is a pattern to check, not a confirmed finding.
- **The closest-neighbour bin is the worst for every model.** At separation about 2.3:
  - azimuth: no slip 0.1123, angle model 0.0764, climatology 0.0679
  - elevation: no slip 0.0282, angle model 0.0145, climatology 0.0365

  Slips are concentrated there. The angle model removes about a third of no slip's azimuth mismatch, but still trails climatology on azimuth.
- **The el null figure's number is not the table's W1.** The figure's "ISAC errors" value (0.0096 for elevation, 0.0081 for azimuth) is the real column's mean W1 to the 30 draw columns, not the pooled W1 in the table (0.009133, 0.005895). Both are correct, but they should not be quoted interchangeably.
- **One computed note reads oddly.** "no slip el … on the 261 slipped rows: median 4.95e-14 deg" is expected. The 261 rows include the 138 that slipped only in u, and a u slip does not change elevation, so the median lands on an exact match.
- **The working tree had uncommitted changes** (git dirty, commit `9ea1730`), including `angle_tests.py`.

### Next steps

1. **Add a paired difference CI.** Compute W1(angle model) − W1(no slip) per axis on the same scene resamples in `scene_bootstrap`. This tells whether the 28% elevation gain is resolved. Also switch `score_models` to a basic (pivotal) interval, or record the bootstrap mean next to the percentile bounds. This also affects `range_w1` and `position_error/w1_crps`.
2. **Rerun with more draws.** Use `N_DRAWS = 199` (p floor 0.005, the same as `position_error/w1_crps`) to see whether the elevation p = 0.0323 holds up or was the coarse floor. Draws are cheap. The 1000 bootstrap resamples of a 270k-draw pool dominate the run time.
3. **Check the slip classifier's calibration on the test side.** Compare the mean predicted `p_v` and `p_u` against the observed `slip_v` and `slip_u` rate in the 8 bins of `nn_norm_range_sep` and `rx_elevation_deg`. That shows whether the slice pattern above is an over-predicted slip rate at far separations or high elevations, or a wrong slip size.
4. **Update the context template.** Change step 7 of How and the last caveat in `src/evaluation/contexts/position_error/angle_w1.md` now that the script saves a record, and send it for sign-off again.
5. **Update the paper's angle table.** Use this run's CIs, or the pivotal ones from step 1. Change the elevation claim to "W1 0.0091° (95% CI 0.0056–0.0142)" rather than "under 0.01°".
