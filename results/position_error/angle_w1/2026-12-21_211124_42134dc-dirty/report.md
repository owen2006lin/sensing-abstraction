# position_error / angle_w1 : 2026-12-21_211124_42134dc-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-21T19:23:16 | 2026-12-21T19:24:14 |
| Data and split | written | claude-opus-5-5 | 2026-12-21T21:14:05 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-21T21:14:05 | 2026-12-21T22:40:06 |

| key | value |
|---|---|
| created | 2026-12-21T21:11:24 |
| previous run | 2026-12-21_002646_9ea1730-dirty |
| exact rerun of | – |

**Computed notes**

- W1 null p value at its floor 1/(199 + 1) = 0.0050 for: no slip az, no slip el.
- no slip az: largest difference between its draw columns is 0 deg (identical columns put its null p at the floor for any W1 > 0).
- no slip az on the 8750 test rows with no slip in either axis: largest |draw - ISAC| = 8.49e-14 deg; on the 261 slipped rows: median 1.97 deg.
- no slip el: largest difference between its draw columns is 0 deg (identical columns put its null p at the floor for any W1 > 0).
- no slip el on the 8750 test rows with no slip in either axis: largest |draw - ISAC| = 7.59e-14 deg; on the 261 slipped rows: median 4.95e-14 deg.
- The nn_norm_range_sep slices drop the 1927 isolated test rows (no neighbour, separation at its fill value or null).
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

`src/evaluation/angle_tests.py` has a `main()` that builds the draws once, loops over the two axes, and saves this record. The run command is `uv run python -m src.evaluation.angle_tests`.

1. **Data and split.**
   - `load_pos()` reads `data/feature_cache_extreme/pos_features.csv` (`CACHE_PATH`), with one row per detected target. Isolated targets' neighbour separations are 1000 there, not null.
   - `group_split(..., return_tags = True)` is a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42`, grouped by a polars hash of (`scenario_id`, `drop_id`). This rebuilds the split that `scripts/train.py` used: `models/train_manifest.json` lists 9,011 held-out rows over 5 scenarios and 4,478 drops.
   - All W1 values are computed on these 9,011 rows (`X_val`, `y_val`).
2. **Models.** Each is a draws matrix of shape (9,011, `N_DRAWS = 199`) per axis. All three share one `default_rng(seed = 42)`, used in this order: climatology, no slip, angle model.
   - **angle model** (`sample_angles`):
     - `FullPositionModel.load("models/position_model.joblib").angle_model`.
     - `predict_proba` gives per-target slip probabilities `p_u`, `p_v` from the `SlipModel` logistic regression. Its inputs are the log edge distance `log(0.5 − |frac| + 1e-3)`, the neighbour closeness `exp(−nn_norm_range_sep / 5)` and `rss_max`. Isolated targets carry 1000, so their closeness is exp(−200) ≈ 0. (The code still fills a null with the batch maximum; the extreme cache has none. With the previous null cache the fill gave a closeness of about 0 as well.)
     - The rows are tiled 199 times (`tile_frame`), then sampled in one call to `AngleModel.sample`.
     - Per axis, a slip happens with probability `p`. It goes toward the nearest grid edge with probability 0.935. Its size (1–4 cells) comes from `SlipMagModel`, a logistic regression on `log_R` and `rss_max`.
     - The estimate is `(ku_true + slip) / 32` in u and v. It is mapped back to (az, el) by `inv_uv`, with AZ0 = 30°.
     - `az_err` = az_est − az_true, wrapped to [−180, 180). `el_err` = el_est − el_true.
     - u and v slips are drawn independently given the features. Elevation depends on v only. Azimuth depends on both.
   - **no slip** (`no_slip_draws`): the same `AngleModel.sample` with `p_u = p_v = 0`. Every draw is pure quantization, so all 199 columns are identical.
   - **climatology** (`climatology_draws`): resamples each axis's training-side errors with replacement, independently of the features. It uses all 36,042 training-side rows: the fit and early-stopping rows together.
3. **Pooled W1** (`score_models(y_true, scene, models, n_boot = 1000)`, with no CRPS for this test). `w1` is `scipy.stats.wasserstein_distance` between the 9,011 real errors and all 1,793,189 draws pooled.
4. **Scene bootstrap CI** (`scene_bootstrap`, seed 42).
   - Whole scenes (`scenario_id`, `drop_id`) are resampled with replacement 1000 times, and W1 is recomputed on each resample.
   - The CI is the 2.5% and 97.5% percentiles.
   - Every model uses the same seed, so the models see the same scene resamples.
5. **MC null p** (`w1_null`, called inside `score_models` for every model).
   - The null hypothesis is that the model is the true data-generating process. The real error column is then exchangeable with the 199 draw columns.
   - The 200 columns are pooled, and each is scored by its mean W1 to the other 199. With equal sizes, W1 is the mean absolute difference of the sorted columns.
   - The p-value is one-sided: p = (1 + #{draw scores ≥ real score}) / 200, with floor 1/200 = 0.005.
   - `record_figures` calls `w1_null` again for the angle model alone, to plot its null histogram. That gives the same p.
6. **Other outputs.**
   - `plot_marginals`: real against pooled histograms per axis.
   - `slice_metrics` / `plot_slices`: W1 in 8 equal-mass bins of `az_off_boresight`, `rx_elevation_deg` and `nn_norm_range_sep`, with no CI and no null.
7. **What is stored.**
   - the long `scores` table, headline numbers (W1 with CI and null p per model and axis), and `angle_table`, the paper's layout
   - one slice table per axis and feature
   - figures per axis: the angle model's W1 null histogram, real against pooled marginals, and the slice curves
   - computed notes: cells at the p floor, point estimates outside their CI, the spread between no-slip draw columns, and how exactly no slip reproduces ISAC on the test rows that did not slip

**Paper claims the run should confirm:**
- 9,011 targets, 199 draws, and a smallest possible p of 0.005 (Table VI's caption says 30 draws and must be updated)
- the text's statement that the remaining elevation mismatch of the angle model is "under 0.01°"

### Expectation

**Effect size is W1 in degrees.** One u-cell is 1/32, about 1.79° of azimuth at boresight, and more off boresight and at higher elevation. Quantization error alone is therefore within about ±0.9°, and a single slip moves the error by about 1.8°. A W1 of 0.01° is a tiny fraction of a cell. Read every W1 against that scale, and compare models on the same axis.

**No slip is the main reference.** Quantization exactly reproduces ISAC's error on rows where ISAC did not slip. On the training side, on the 35,093 of 36,042 rows with no slip in either axis, the no-slip error equals the label exactly. So the no-slip W1 measures only the mass of slipped rows that it puts at the quantization error instead. About 1.5% (u) and 1.3% (v) of training rows slipped. The gap between no slip and the angle model is what the slip model adds.

**A good angle model** has a W1 well below no slip on both axes, ideally a small fraction of it. Its null p-value is not small: the leftover mismatch is about the size the model's own draws produce between each other.

**A bad angle model** has a W1 close to no slip. That means slips are too rare, too large, or in the wrong direction. Or its W1 is above no slip, meaning it adds slips where ISAC has none. The marginal plot's tails show which.

**Climatology.** It resamples the training errors, so its pooled marginal matches ISAC's up to the shift between training and test, and its pooled W1 can be small. It may even beat the angle model, and that is not evidence that climatology is the better model: pooled W1 cannot see the link between error and features. The slices show this. Climatology should be clearly worse in the bins of `az_off_boresight` and `rx_elevation_deg`, since the quantization error depends on where the target sits on the grid.

**Azimuth vs elevation.** Azimuth depends on both u and v slips and is stretched off boresight. Expect a larger W1 on azimuth, and a W1 that grows with `az_off_boresight` in the slices. Elevation depends on v only.

**Significance.** The p floor is 0.005. A p at the floor means the real W1 is above all 199 null scores. With 199 draws, p can place the real column within its null, where 30 draws (floor 0.032) could only say whether it was above the null's maximum. That matters most for elevation: at 30 draws, the angle model and no slip were both at the floor, and climatology's elevation p was borderline (0.097). For no slip, p is at the floor by construction (see Caveats). So it says nothing, and W1 decides. For the angle model, most rows have a slip probability near 0, and their draws barely vary. The null's spread is therefore narrow, and even a small mismatch in the slip rate can put p at its floor. A p at the floor on the angle model is likely, and is not by itself a verdict.

**Against the previous run.** The previous run (`2026-12-21_002646_9ea1730-dirty`) used the same 199 draws, the same rng order and the earlier model. Table VI comes from it:

| axis | model | W1 (°) | 95% CI | null p |
|---|---|---|---|---|
| az | climatology | 0.0223 | [0.0191, 0.0379] | 0.135 |
| az | no slip | 0.0135 | [0.0095, 0.0200] | 0.005 |
| az | angle model | 0.0060 | [0.0057, 0.0137] | 0.720 |
| el | climatology | 0.0155 | [0.0096, 0.0284] | 0.085 |
| el | no slip | 0.0127 | [0.0083, 0.0178] | 0.005 |
| el | angle model | 0.0093 | [0.0058, 0.0145] | 0.015 |

The rng order is unchanged and climatology and no slip consume the same random numbers, so their rows should reproduce exactly. If the refit leaves the slip models' coefficients unchanged to printed precision, the angle model's rows should reproduce too, or move by much less than their CIs. A change beyond that would mean the refit moved the slip model, and `spec.json` should show which coefficient.

### Caveats

- **No-slip p is fixed at the floor.** Its 199 columns are identical, so the W1 between draws is 0. Each draw's score is W1/199 and the real score is W1. For any W1 > 0, p = 1/200. More draws do not change this. Report its W1 and CI, not its p.
- **The point estimate can sit outside its own CI.** W1 is never negative, and resampling whole scenes almost always adds mismatch. So when the true W1 is near 0, the bootstrapped W1 values sit above the full-sample value, and the percentile interval can lie entirely above the point estimate. The paper's angle model azimuth result, 0.0059 [0.0060, 0.0132], shows this. It is a property of the percentile method, not a code bug, and a rerun will not remove it. A basic (pivotal) interval, 2θ̂ − q_hi to 2θ̂ − q_lo, or reporting the bootstrap bias, would fix it. That needs a change to `score_models`, which `range_w1` and `position_error/w1_crps` share.
- **Slips are rare, and the slip model's coupling is simplified.** About 1–2% of rows slip per axis, so the W1 is decided by a few hundred held-out rows. The u and v slips are drawn independently given the features, and a slip that moves both axes at once is not modelled. The draws use the same magnitude probabilities for u and v. Pooled W1 per axis cannot see the joint.
- **The slices have no CI and no null.** 8 equal-mass bins give about 1,100 rows each, so only a few dozen slipped rows per bin. Read them as shape only.
  - The `nn_norm_range_sep` slice drops the 1,927 held-out isolated targets (no neighbour), which carry the fill value 1000 there (`isolated_mask` in `src/feature_building/nn.py`; a null counts as isolated too), so it covers about 7,084 rows, the same rows as before.
- **Climatology uses more training rows than the angle model.** Climatology resamples all 36,042 training-side rows. The slip model was fit on the 28,866 fit rows (`models/train_manifest.json`). No held-out row is used by either.
- **Draws depend on the order of the rng calls.** One `default_rng(42)` feeds all three models in turn. Changing the models, their order or `N_DRAWS` changes the angle model's draws even with the same seed. Only an exact rerun of the same code reproduces the numbers.
- **The p floor** is 1/200 = 0.005, the same as `range_w1`, `w1_crps` and `c2st` at 199 draws.
- **Not comparable draw for draw with the 30-draw run** (`2026-12-20_180202`). Changing `N_DRAWS` changes the climatology and angle-model draws through the shared rng, so W1 moves by draw noise, and p is on a different grid (steps of 0.005 against 0.032). No slip has no randomness, so its W1 should not change.
- **Run time.** The W1 null scales with the square of the number of columns, and each bootstrap resample recomputes W1 on about 1.8 million pooled draws per model and axis, so the run takes several times longer than at 30 draws.
- **Model provenance (retrained).** `models/position_model.joblib` is retrained by `uv run python -m scripts.train` (its `position` and `baselines` groups, on the `retrain-extreme` branch) from `data/feature_cache_extreme/pos_features.csv`. It uses the same two drop-grouped splits as before: train / test, then fit / early stopping, `test_size = 0.2`, seed 42, giving 28,866 fit rows and 7,176 early-stopping rows. `models/train_manifest.json` and `src/evaluation/baselines/models/train_manifest.json` record the commit, environment, split and feature-file sha256. Check its sha256 in `spec.json` against them. Fitted values quoted here come from a check fit with the same code and recipe on 2026-12-21 (the fit is seeded and run on CPU); `spec.json` must confirm them.
- **What the retrain changes for this test.** The angle model does not use the range model, so the far+ fix does not reach it. The new encoding reaches it only through the slip closeness, which is about 0 for isolated targets either way. The slip and slip-size regressions are refit on the same 28,866 fit rows, so the angle model should be practically unchanged. No slip and climatology do not depend on the retrain at all.
- **Split reproducibility.** The held-out set is rebuilt from a polars hash of (`scenario_id`, `drop_id`). A different polars version, or a different `pos_features.csv` from the one in the manifest (sha256 `0d444435…`), could change the split and let training scenes leak into the test side. `data.md` should confirm that the 9,011 rows and the cache hash match.
- **Model provenance.** `spec.json` records the sha256 of `models/position_model.joblib`. `data.md` should match it against `models/train_manifest.json`.

### Review notes

_Reviewer notes go here._

## 2. Spec

### Settings

| setting | value |
|---|---|
| n_draws | 199 |
| draw_seed | 42 |
| draw_order | climatology, no slip, angle model |
| n_boot | 1000 |
| bootstrap_seed | 42 |
| alpha | 0.05 |
| bootstrap_groups | (scenario_id, drop_id) |
| ci | percentile |
| null_p | one sided (draw score >= real score) |
| null_p_floor | 0.005 |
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
| angle model | AngleModel | models/position_model.joblib | 9ab734efd311 | 2026-12-21T19:25:20 |
| no slip | AngleModel | models/position_model.joblib | 9ab734efd311 | 2026-12-21T19:25:20 |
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
| feature_file | path: data/feature_cache_extreme/pos_features.csv, sha256: 875c159485473d1680eacd20e956a44be1d2f3bc409fd5e05e1c8df126c24176 |
| split | method: GroupShuffleSplit by (scenario_id, drop_id) via group_split, test_size: 0.2, random_state: 42 |

### Environment

| key | value |
|---|---|
| commit | 42134dc (retrain-extreme) |
| uncommitted changes | yes, 21 files, sha256 fe16cada24ec |
| untracked files | 11 |
| python | 3.12.3 |
| packages | numpy 2.5.2, polars 1.44.1, scikit-learn 1.9.0, lightgbm 4.7.0.99, plotly 7.0.0, kaleido 1.5.2, scipy 1.18.1, shap 0.52.0 |
| platform | Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| timestamp | 2026-12-21T21:11:24 |

### Data and split (agent)

#### Dataset

- **Loader:** `load_pos()` from `src/data/load.py`, which now reads `CACHE_PATH` = `data/feature_cache_extreme/`.
- **File:** `data/feature_cache_extreme/pos_features.csv`, sha256 `875c159485473d1680eacd20e956a44be1d2f3bc409fd5e05e1c8df126c24176` (`spec.json` extra.feature_file). This is the same hash as the position entry in `models/train_manifest.json`.
- **One row is one detected target**, with:
  - the 24 `PosFeature` columns as inputs
  - the labels `rx_azimuth_error_deg` and `rx_elevation_error_deg`, which the test compares against
  - `slip_u` and `slip_v`, used only to count slipped rows and for the computed notes
- This is the extreme-fill cache. Targets with no neighbour have `nn_norm_range_sep` = 1000 instead of null.

#### Split

- **Method:** `group_split(tags, labels, features, return_tags = True)`, a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42` (`spec.json` extra.split).
- **Training side (36,042 rows):**
  - Climatology resamples its errors.
  - `scripts.train` (its `position` group, 2026-12-21) split this same side again, into 28,866 fit rows and 7,176 early-stopping rows (`models/train_manifest.json`; 28,866 + 7,176 = 36,042). The slip model was fit on the 28,866 fit rows.
- **Test side (9,011 rows):** every W1, CI, null p and slice is computed on these rows. No model was fit on them.
- **No folds inside the test.** The scene bootstrap resamples the test side only.

#### Groups and seeds

- **Groups:** the split and the bootstrap both group by (`scenario_id`, `drop_id`). The split uses a polars hash of the pair (polars 1.44.1, the same version as in the training manifest). The bootstrap uses `scene_ids`, the same hash.
- **Split seed:** `random_state = 42`.
- **Draw seed:** `default_rng(42)`, shared by the three models in the order climatology, no slip, angle model (`spec.json` settings.draw_order). 199 draws per model (`spec.json` settings.n_draws).
- **Bootstrap seed:** 42 inside `scene_bootstrap`, with 1000 resamples. Each model and axis restarts the seed, so they all use the same scene resamples.
- **MC null:** no seed of its own. It reuses the 199 draw columns.

#### Scenario breakdown

| split | rows | scenarios | drops | drops with 1 / 2 / 3 / 4 / 5 targets | rows with u slip | rows with v slip | rows with any slip |
|---|---|---|---|---|---|---|---|
| train | 36,042 | 5 | 17,910 | 9,248 / 3,076 / 2,683 / 1,922 / 981 | 529 (1.47%) | 461 (1.28%) | 949 (2.63%) |
| test | 9,011 | 5 | 4,478 | 2,295 / 792 / 679 / 465 / 247 | 150 (1.66%) | 123 (1.37%) | 261 (2.90%) |

- The test-side counts match the "test (held out, unused)" entry in `models/train_manifest.json`.
- 1,927 test rows are isolated (`nn_norm_range_sep` at its fill value, computed notes), so the separation slices cover 7,084 rows.
- 8,750 test rows have no slip in either axis.

#### Models

- **angle model:** `FullPositionModel.angle_model` from `models/position_model.joblib`.
  - sha256 `9ab734efd311…`, modified 2026-12-21T19:25:20. I checked the sha256 against the file on disk after the run (it matches); the manifest records the feature file's sha256, not the model's.
  - An `AngleModel` (32-cell grid) with a `SlipModel`. The slip model is a logistic regression with C = 10 on edge, closeness and rss: coefficients −1.223, 2.450 and −0.0868, intercept −16.99.
  - Its `SlipMagModel` is a scaled logistic regression on `log_R` and `rss_max` over slip sizes 1–4, and slips go toward the nearest edge with probability 0.935.
  - Retrained by `scripts.train` on the 28,866 fit rows. Every fitted value in `spec.json` (coefficients, intercepts, magnitude model) is identical to the previous run's. The test side was held out.
- **no slip:** the same file and object, sampled with `p_u = p_v = 0`. Nothing is fitted beyond the grid.
- **climatology:** no file. It resamples each axis's errors from the 36,042 training-side rows, with replacement. Nothing on the test side is used.

#### Notes

- **The data, split and settings are identical to the previous run** (`2026-12-21_002646_9ea1730-dirty`): `spec.json` data and settings match exactly. The feature file changed (null → 1000 for isolated separations), and the model file was rewritten by the retrain.
- **The angle model came out of the retrain unchanged.** Its full description in `spec.json` (all fitted values) is identical to the previous run's, apart from path metadata and sha256. The slip closeness exp(−separation / 5) is about 0 for isolated targets either way, so the new encoding couldn't move the fit.
- **The run came from a working tree with uncommitted changes**, but only retrained model files, manifests, record pointers and `README.md`. The code is commit `42134dc`.

## 3. Results

### Headline numbers

| model | axis | w1 | w1_lo | w1_hi | w1_null_p |
|---|---|---|---|---|---|
| climatology | az | 0.02226 | 0.01912 | 0.03791 | 0.135 |
| no slip | az | 0.01355 | 0.009506 | 0.01999 | 0.005 |
| angle model | az | 0.006044 | 0.005666 | 0.0137 | 0.72 |
| climatology | el | 0.01551 | 0.009576 | 0.02842 | 0.085 |
| no slip | el | 0.01269 | 0.008338 | 0.01782 | 0.005 |
| angle model | el | 0.009323 | 0.005788 | 0.01454 | 0.015 |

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

![Real azimuth error's mean W1 to the 199 angle model draws against each draw's mean W1 to the others](figures/w1_null_angle_model_az.png)

![ISAC azimuth error against each model's pooled draws (0.1% to 99.9% of ISAC)](figures/marginals_az.png)

![W1 of azimuth error in 8 equal mass bins of az_off_boresight, no CI](figures/slices_az_az_off_boresight_w1.png)

![W1 of azimuth error in 8 equal mass bins of rx_elevation_deg, no CI](figures/slices_az_rx_elevation_deg_w1.png)

![W1 of azimuth error in 8 equal mass bins of nn_norm_range_sep, no CI](figures/slices_az_nn_norm_range_sep_w1.png)

![Real elevation error's mean W1 to the 199 angle model draws against each draw's mean W1 to the others](figures/w1_null_angle_model_el.png)

![ISAC elevation error against each model's pooled draws (0.1% to 99.9% of ISAC)](figures/marginals_el.png)

![W1 of elevation error in 8 equal mass bins of az_off_boresight, no CI](figures/slices_el_az_off_boresight_w1.png)

![W1 of elevation error in 8 equal mass bins of rx_elevation_deg, no CI](figures/slices_el_rx_elevation_deg_w1.png)

![W1 of elevation error in 8 equal mass bins of nn_norm_range_sep, no CI](figures/slices_el_nn_norm_range_sep_w1.png)

## 4. Analysis (agent)

### Summary

With 199 draws, the angle model is not rejected on azimuth. Its W1 is 0.00604° (p = 0.72), 45% of the no-slip baseline's 0.01355°. On elevation it is rejected, but the effect is small: W1 0.00932° (p = 0.015), 73% of no slip's 0.01269°, and under the 0.01° the paper states. Climatology is not rejected on either axis (p = 0.135 and 0.085), but it is several times worse than both grid models in every geometry slice, as the context predicted.

After the retrain, this run reproduces the previous run (`2026-12-21_002646_9ea1730-dirty`) exactly: every table is byte-identical, so Table VI does not change.

### Against expectation

- **The angle model's W1 is well below no slip on both axes.** Confirmed on azimuth: 0.00604 against 0.01355 (45%). Elevation's improvement is smaller: 0.00932 against 0.01269 (73%). The CIs overlap on both axes ([0.00567, 0.01370] against [0.00951, 0.01999] for azimuth, and [0.00579, 0.01454] against [0.00834, 0.01782] for elevation). The two models share the scene resamples, but the paired difference is not computed.
- **A good angle model's null p is not small.** Azimuth: confirmed, p = 0.72. Elevation: not confirmed, p = 0.015 = 3/200, so only 2 of the 199 draw columns are at least as far from the others as ISAC is. The context warned that the narrow null for rarely slipping rows makes this likely.
- **The elevation mismatch is under 0.01°.** Confirmed: 0.00932°, against a v-cell of about 1.8°.
- **Climatology's pooled W1 can be small, and it should lose in the geometry slices.** Confirmed. Its pooled W1 is the largest of the three on both axes (0.0223° and 0.0155°), and its p is not small. In the slices it is far worse:
  - azimuth by `az_off_boresight`: 0.050–0.227° against at most 0.0208° for the angle model
  - azimuth by `rx_elevation_deg`: 0.080–0.476° against at most 0.0338°
  - elevation by `rx_elevation_deg`: 0.063–0.243° against at most 0.0240°
- **Azimuth W1 should grow with `az_off_boresight`.** Not seen. The angle model's azimuth W1 across the 8 bins ranges from 0.0103° to 0.0208° with no trend. No slip is larger on the positive side (0.0294° and 0.0291° in the two highest bins) than the negative side (0.0155° and 0.0104°). Each bin holds about 1,126 rows and a few dozen slipped rows, so this is shape only.
- **No slip's p is at the floor by construction.** Confirmed: p = 0.005 on both axes, and its draw columns differ by 0° (computed notes). On the 8,750 test rows with no slip in either axis, no slip reproduces ISAC to within 8.5e-14° (azimuth) and 7.6e-14° (elevation).

### Effect size vs significance

- **Angle model, elevation: p = 0.015, not at the floor (0.005).** The effect is W1 0.00932°, about 0.5% of a v-cell. Only about 123 test rows slipped in v (1.37%), so the elevation W1 is set by a few hundred values, and a small error in the v-slip rate or size is enough to place ISAC near the top of the null. This is a real but small mismatch. It would matter only for a use that needs the elevation slip rate to within a fraction of a percent.
- **Angle model, azimuth: p = 0.72.** No detectable mismatch.
- **No slip, both axes: p = 0.005 (floor).** By construction, as above. Its W1 is the measure.
- **Climatology: p = 0.135 (azimuth) and 0.085 (elevation).** Its pooled marginal is close to ISAC's, as expected. The slices, not p, show it is the worst model.
- **Resolution.** With 199 draws, p moves in steps of 0.005, so p = 0.015 and p = 0.005 are distinguishable, which they were not at 30 draws.

### Change since last run

This is a rerun after retraining the position model with `scripts.train` on the extreme-fill cache, against `2026-12-21_002646_9ea1730-dirty` (same 199 draws, same rng order).

- **Every table is byte-identical** to the previous run's (`angle_table.csv`, `scores.csv` and all six slice tables, compared outside this record). `results.json` differs only in the wording of one computed note, which now says the separation slices drop "isolated" rows instead of "null separation" rows. The count, 1,927, is the same.
- **Why nothing moved.** The angle model's fitted values are identical (`data.md`): the new encoding reaches the slip model only through exp(−separation / 5), which is about 0 for isolated targets with either encoding. Climatology and no slip don't depend on the retrain at all. With the same rng order, all three models drew the same numbers.
- **So this run measures no nondeterminism.** The context expected the climatology and no-slip rows to reproduce exactly and the angle model's to reproduce or move far less than its CI. All three reproduced exactly.

The text of Against expectation and Effect size vs significance above is carried over from the previous run's analysis, with record references updated. Because this run's tables are identical to that run's, every number quoted there is also this run's number.

### Concerns and anomalies

- **In the closest-neighbour bin, the angle model is worse than climatology on azimuth:** 0.0709° against 0.0653° (no slip 0.1123°). This bin (`nn_norm_range_sep` around 2.3, 886 rows) is where slips concentrate. The slip model halves no slip's gap there but does not close it. On elevation in the same bin, the angle model does well (0.0125° against 0.0282° for no slip).
- **On elevation, the angle model is worse than no slip in 3 of 8 `rx_elevation_deg` bins:** 0.0186° against 0.0108° around 27.6°, 0.0084° against 0.0070° around 40.3°, and 0.0240° against 0.0100° in the highest bin, around 54.1°. In those bins it adds v-slips where ISAC has fewer. This is the likely source of the elevation rejection. The slices have no CI, so this is a direction to check, not a finding.
- **The CIs of the angle model and no slip overlap on both axes.** The ordering rests on the point estimates and the shared resamples. A paired bootstrap of the W1 difference would settle it.
- **Run from a working tree with uncommitted changes,** only retrained models, manifests, record pointers and `README.md`. The code is commit `42134dc`.

### Next steps

1. **Table VI needs no change.** The paper already has these values (azimuth 0.0223 / 0.135, 0.0135 / 0.005, 0.0060 / 0.720; elevation 0.0155 / 0.085, 0.0127 / 0.005, 0.0093 / 0.015) and its caption already says 199 draws. Cite this run for it.
2. **Check the v-slip rate by elevation.** Compare the angle model's mean `p_v` with ISAC's observed v-slip rate in the `rx_elevation_deg` bins above 25°. If the model over-predicts there, the slip model may need elevation as an input.
3. **Add a paired bootstrap of W1(angle model) − W1(no slip)** to `score_models`, so the improvement over no slip has its own CI.

### Review notes

_Reviewer notes go here._
