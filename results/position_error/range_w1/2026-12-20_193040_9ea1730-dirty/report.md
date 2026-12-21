# position_error / range_w1 : 2026-12-20_193040_9ea1730-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-20T19:20:39 | 2026-12-20T19:24:32 |
| Data and split | written | claude-opus-5-5 | 2026-12-20T19:32:08 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-20T19:33:38 | 2026-12-20T20:01:21 |

| key | value |
|---|---|
| created | 2026-12-20T19:30:40 |
| previous run | – |
| exact rerun of | – |

**Computed notes**

- W1 null p value at its floor 1/(30 + 1) = 0.0323 for: gaussian, range model.
- climatology: point w1 0.01609 lies outside its percentile CI [0.01625, 0.04049].
- 'climatology' is the CRPSS reference, so its crpss is 0 with CI [0, 0] by construction.
- The nn_norm_range_sep slices drop the 1927 test rows with a null separation (no neighbour); those rows are in the pooled scores.
- Run from a working tree with uncommitted changes (spec.json environment.git lists the changed files).

## 1. Context

### What

This test scores the simulator's range error against ISAC's on held-out scenes. It compares three models:
- **climatology:** training errors resampled, ignores the features
- **Gaussian:** a single normal fit to the training errors
- **the range model:** the production `RangeModel` inside `FullPositionModel`. It is a 6-regime classifier, then a regime-specific sampler.

There are three measures, all in metres:
- **Pooled W1** between the real errors and the model's pooled draws, with a Monte Carlo null p-value. It checks the marginal error distribution.
- **CRPS** per target, averaged over targets. It checks each target's predictive distribution.
- **CRPSS:** the CRPS gain over climatology.

All get scene-bootstrap CIs. W1 and CRPS are also computed per bin of bistatic range and neighbour separation.

The range error is the along-line-of-sight part of the 3D error. ISAC's range error is strongly non-Gaussian: on the training side, its median is 0.168 m, its 1st percentile −0.46 m and its 99th percentile 6.4 m. Most of the bulk is near zero, but there are discrete sideband peaks and long far tails. The regime structure exists to reproduce that shape. This is the paper's Table IV.

### How

`src/evaluation/range_tests.py` is converted to a `main()` that saves this record. The run command is `uv run python -m src.evaluation.range_tests`.

1. **Data and split.**
   - `load_pos()` reads `data/feature_cache/pos_features.csv`, with one row per detected target.
   - `group_split(..., test_size = 0.2, random_state = 42)` is grouped by a polars hash of (`scenario_id`, `drop_id`). This is the split `scripts/train.py` used.
   - Scores use the 9,011 held-out rows. The real value is `range_error_m`.
2. **Models.** Each is a (9,011, **30**) matrix of range-error draws. All three share one `default_rng(42)`, used in this order: climatology, Gaussian, range model.
   - **climatology** (`climatology_draws`): resamples the 36,042 training-side `range_error_m` values with replacement, ignoring the features. It is the CRPSS reference.
   - **gaussian** (`gaussian_draws`): N(mean, std) of the same 36,042 values, using numpy's std with ddof 0. On the training side that is N(0.3212, 1.3317) m. It is the error model of the B1 baseline.
   - **range model** (`sample_range`): `FullPositionModel.load("models/position_model.joblib").range_model`. `predict_proba` gives the 6 regime probabilities per target once. They are tiled 30 times, and `RangeModel.sample` is called once on the tiled frame.
3. **Pooled W1, W1 null p, CRPS, CRPSS and the scene bootstrap.** The script calls `score_models(y_true, scene, models, crps = True, ref = "climatology", n_boot = 1000)`, the same function as `position_error/w1_crps`:
   - **W1:** `scipy.stats.wasserstein_distance` between the 9,011 real errors and the 270,330 pooled draws.
   - **W1 null:** the real column and the 30 draw columns are pooled. Each is scored by its mean W1 to the other 30. The p-value is one-sided, p = (1 + #{draw scores ≥ real score}) / 31, with floor 1/31 ≈ 0.032.
   - **CRPS:** the fair ensemble estimator per target, with m = 30, averaged over targets.
   - **CRPSS:** 1 − CRPS / CRPS(climatology).
   - **CIs:** 1000 whole-scene resamples (seed 42). CRPSS is paired on each resample. The CI is the 2.5% and 97.5% percentiles.
4. **Slices** (`slice_metrics`). W1 and CRPS in 8 equal-count bins of `bistatic_range_m` and `nn_norm_range_sep`. Rows with a null value are dropped. There is no CI and no null.
5. **What is stored.**
   - the long `scores` table
   - a Table IV layout: one row per model with W1 [CI], W1 null p, CRPS [CI] and CRPSS [CI]
   - headline numbers
   - one slice table per feature
   - figures: the range model's W1 null histogram, real against pooled marginals, and slice curves per feature and metric
   - spec facts: the ISAC regime counts (`label_regime`) on the training and test sides
   - computed notes: models at the p floor, point estimates outside their CI, rows dropped from the separation slices

**Range model, in full (for reproducibility).** The code is in `src/components/range/`. Fitted values are read from `models/position_model.joblib` (sha256 `b732d71b…`, trained 2026-12-19 by `scripts/train.py`).

- **Regime borders.** `label_regime` assigns each row a regime from its ISAC `range_error_m`, in metres. The rules are applied in the order below and the first match wins. Both ends are included.

  | label | regime | range error e (m) | fit rows in the pool |
  |---|---|---|---|
  | 0 | bulk | −0.52 ≤ e ≤ 0.82 | 27,513 residuals, after the mask below |
  | 1 | sideband+ | 1.40 ≤ e ≤ 1.85 | 182 |
  | 2 | sideband− | −2.25 ≤ e ≤ −1.55 | 188 |
  | 3 | far+ | e > 1.85 | 673 |
  | 4 | far− | e < −2.25 | 19 |
  | 5 | near | everything else: 0.82 < e < 1.40 or −1.55 < e < −0.52 | 119 |

  Across the whole training side (36,042 rows), the counts are: bulk 34,561 (95.9%), far+ 845, sideband+ 230, sideband− 230, near 152, far− 24.
- **Were the borders fitted on the training set only?** Yes. According to the author, they were read by eye from plots of the training-side range errors, with no other fitting. No code fits them: they are hand-set constants in `regime.py`, `distributions.py` and `jitter.py`. Everything fitted given the borders uses training-side rows only, and no held-out row is used.
- **Regime classifier** (`RegimeClassifier`).
  - A 6-class LightGBM using the 24 `PosFeature` columns. It has at most 500 rounds, learning rate 0.05, `max_depth` 4, `min_data_in_leaf` 200, λ₂ 1.0, seed 42, and runs deterministically on CPU.
  - It is cross-fitted as 5 models over scene folds of the 28,866 fit rows (`assign_folds`, seed 0). Each stops early after 100 rounds without improvement on the 7,176 early-stopping rows. Best iterations: 100, 92, 98, 99, 118.
  - A per-class bias is fit on the out-of-fold raw scores (`fit_bias`): [0, 0.0497, 0.0659, 0.0283, 0.4718, 0.1081].
  - `predict_proba` averages softmax(raw + bias) over the 5 models. `sample` draws one regime per target.
- **Bulk sampler** (regime 0).
  - A linear regression of e on `bistatic_range_m`, fit on the bulk fit rows. Rows with `bistatic_range_m` < 110 m and |e| < 0.03 m are excluded.
  - Fitted slope −1.425e-4 m per metre, intercept 0.2283 m.
  - A draw is the regression prediction plus a residual picked uniformly from 27,513 training residuals (range −0.690 to 0.678 m, sd 0.351 m).
  - No perturbation is added, and the result is not clipped to the bulk band. It does not use separation.
- **Non-bulk samplers** (regimes 1–5). A draw picks a value uniformly from the fit rows' ISAC errors in the sampled regime, then adds a perturbation. Far+ instead picks within a separation quintile and is not perturbed.
- **Nearest-neighbour conditioning intervals** (far+ only).
  - At fit time, far+ fit rows' `nn_norm_range_sep` (null replaced by +∞) is cut into 5 equal-count quintiles: 0.0–0.259, 0.271–1.635, 1.647–25.76, 25.89–77.66, and 78.39–249.1 plus the 2 rows with no neighbour. These hold 135, 134, 135, 134 and 135 rows.
  - At sampling time, the breaks are recomputed with nulls ignored: 0.259, 1.635, 25.64, 77.45.
  - **A target with no neighbour is put in quintile 1, the closest-neighbour pool,** because NaN > break is False for every break.
- **Perturbation distribution.**
  - An additive draw j ~ Uniform(−a, a), with a hand-set half-width per regime: sideband+ 0.03 m, sideband− 0.06 m, far− 0.15 m, near 0.03 m. A far+ half-width of 0.10 m is defined but unused.
  - If e + j leaves the regime's band, e − j is used instead.
  - Near checks only its outer edge, so a near draw can move up to 0.03 m into the bulk band.
- **Physically invalid range estimates** (R + e < 0, with R = `bistatic_range_m` / 2). They are not checked, clipped or resampled.
  - ISAC's training labels have none (0 of 36,042).
  - The model can produce one only from a far− draw (pool −2.29 to −11.83 m) on a target with R < |e|. 11 training targets have R < 11.83 m.
  - In this test such a draw is scored like any other range error.

### Expectation

**Effect sizes are in metres.** Read W1 and CRPS against ISAC's error scale: a median of about 0.17 m, a bulk band 1.34 m wide, and far tails reaching several metres. CRPSS is the fractional gain over climatology.

**Gaussian.** ISAC's range error is skewed and multi-modal: 96% of training rows are in the bulk band, and the far+ tail reaches 6.4 m at the 99th percentile. A single normal with sd 1.33 m spreads mass below −0.52 m, where ISAC has very little, and blurs the sidebands. Expect a W1 clearly above the other two, a p at the floor, and a CRPSS below 0, meaning worse than climatology. It is a deliberately simple reference.

**Climatology.** Its pooled W1 should be small, since it is the training marginal, and its null p should not be small. Its CRPSS is 0 by definition.

**Range model.**
- **W1:** should be close to climatology's. Its draws reproduce the training regime mix through the classifier, and the training errors within each regime through resampling.
- **CRPS:** should be below climatology's, so its CRPSS is above 0. The gain has to come from the regime classifier: telling, per target, when sideband or far errors are likely. Inside the bulk, the model is close to a shifted climatology. Across 89–697 m of bistatic range (the training 1st to 99th percentile), the bulk slope moves the mean by only about 0.09 m, against a residual sd of 0.35 m. Expect a positive but modest CRPSS. A CRPSS near 0 would mean the classifier adds little beyond the marginal mix.

**Slices.** The closest `nn_norm_range_sep` bin should hold the most non-bulk errors and the largest W1 and CRPS for every model. The range model's advantage over climatology should be largest there. Against `bistatic_range_m`, the bulk slope is weak, so no model should show a strong trend unless the regime mix changes with range.

**Significance.** The W1 null floor is 1/31 ≈ 0.032, so 30 draws give coarse p-values. A p at the floor for the range model means only "above all 30 draw scores". Judge the W1 in metres against the scales above. CRPS and CRPSS have no p-value. Their CIs, from the same resamples for all models, decide the ordering.

### Caveats

- **The point estimate can sit outside its own CI.** For small W1 values, the percentile CI is biased upward, as in `position_error/angle_w1` and `w1_crps`. A point estimate at or below the lower CI bound is the method, not a bug.
- **The p floor** is 1/31 ≈ 0.032, with steps of the same size. The number of draws (30) is fixed in the script and is independent of the c2st B.
- **The Gaussian is a weak baseline.** Beating it shows only that a non-Gaussian shape is needed. The meaningful comparison is the range model against climatology in CRPS.
- **Isolated far+ targets draw from the wrong pool.** Targets with no neighbour that are sampled into far+ draw from the closest-neighbour quintile (separation ≤ 0.259). This affects the pooled scores, but it is invisible in the `nn_norm_range_sep` slices, which drop the 1,927 null-separation test targets.
- **Hand-set parts.** The borders and jitter half-widths are hand-set from training-side plots. A different split or dataset would need them set again by hand, and only the constants make the model reproducible.
- **Bulk draws are not clipped to the bulk band,** and the bulk mask drops short-range rows with near-zero error from the regression and from the residual pool. Both shape the bulk part of the marginal that W1 sees.
- **Climatology resamples more rows than the range model was fit on.** Climatology uses all 36,042 training-side rows. The range model's pools and regression use the 28,866 fit rows. No held-out row is used by either.
- **Slices have no CI.** There are about 1,126 rows per range bin and 885 per separation bin, with only a few dozen non-bulk rows per bin.
- **Split reproducibility.** `data.md` should confirm the 9,011 rows, the cache hash and the polars version against `models/train_manifest.json`, and give the test-side regime counts from `spec.json`.

### Review notes

_Reviewer notes go here._

## 2. Spec

### Settings

| setting | value |
|---|---|
| n_draws | 30 |
| draw_seed | 42 |
| draw_order | climatology, gaussian, range model |
| n_boot | 1000 |
| bootstrap_seed | 42 |
| alpha | 0.05 |
| bootstrap_groups | (scenario_id, drop_id) |
| ci | percentile |
| crps | fair ensemble estimator |
| reference | climatology |
| null_p | one sided (draw score >= real score) |
| null_p_floor | 0.03226 |
| label | range_error_m |
| slice_features | bistatic_range_m, nn_norm_range_sep |
| n_slice_bins | 8 |

### Data facts

| split | rows | n_scenarios | n_drops | targets_per_drop | role | regime_counts | n_null_nn_norm_range_sep |
|---|---|---|---|---|---|---|---|
| train | 36042 | 5 | 17910 | 1: 9248, 2: 3076, 3: 2683, 4: 1922, 5: 981 | climatology and gaussian are built from these errors | sideband-: 230, far+: 845, far-: 24, bulk: 34561, near: 152, sideband+: 230 | – |
| test | 9011 | 5 | 4478 | 1: 2295, 2: 792, 3: 679, 4: 465, 5: 247 | every W1, CRPS and CI is computed on these rows | near: 37, sideband+: 58, far+: 226, sideband-: 40, bulk: 8646, far-: 4 | 1927 |

### Models

| model | class | file | sha256 | modified |
|---|---|---|---|---|
| climatology | – | – | – | – |
| gaussian | – | – | – | – |
| range model | RangeModel | models/position_model.joblib | b732d71b22d5 | 2026-12-19T20:34:18 |

<details><summary>model settings</summary>

```json
{
  "climatology": {
    "role": "training side range errors resampled with replacement, no features"
  },
  "gaussian": {
    "role": "N(mean, std) of the training side range errors (numpy std, ddof 0)",
    "mean": 0.32124980613246973,
    "std": 1.3316650654790856
  },
  "range model": {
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
    },
    "role": "FullPositionModel.range_model: regime classifier, then bulk regression or regime pools"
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
| timestamp | 2026-12-20T19:30:40 |

### Data and split (agent)

#### Dataset

- **Loader:** `load_pos()` reads `data/feature_cache/pos_features.csv`, sha256 `0d44443503fc7f0cc3e1ea511211457b8cbe37381b107628d112b5176b006cfb`. This matches `models/train_manifest.json`.
- **One row is one detected target.** The real value is `range_error_m`, ISAC's range error in metres. The range model draws from the 24 `PosFeature` columns.
- 1,927 test targets have a null `nn_norm_range_sep`. They are in the pooled scores, and are dropped only from that feature's slices.

#### Split

- **Method:** `group_split(..., return_tags = True)`, a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42`.
- **Training side (36,042 rows):** climatology resamples its range errors, and the Gaussian is fit to them.
- **Test side (9,011 rows):** every W1, CRPS, null, bootstrap and slice is computed on these rows.
- **No folds.** The scene bootstrap resamples the test side only.

#### Groups and seeds

- **Groups:** the split and the bootstrap both group by a polars hash of (`scenario_id`, `drop_id`), with polars 1.44.1, the same as the manifest.
- **Split seed:** `random_state = 42`.
- **Draw seed:** `default_rng(42)`, used in the order climatology, gaussian, range model, with **30 draws** each (`spec.json` settings).
- **Bootstrap:** 1000 whole-scene resamples, seed 42, the same for every model.
- **W1 null:** reuses the 30 draw columns. p floor 1/31 ≈ 0.0323.

#### Scenario breakdown

| split | rows | scenarios | drops | drops with 1 / 2 / 3 / 4 / 5 targets |
|---|---|---|---|---|
| train | 36,042 | 5 | 17,910 | 9,248 / 3,076 / 2,683 / 1,922 / 981 |
| test | 9,011 | 5 | 4,478 | 2,295 / 792 / 679 / 465 / 247 |

**ISAC rows per range regime** (`label_regime` borders, `spec.json` data.*.regime_counts):

| split | bulk | far+ | sideband+ | sideband− | near | far− |
|---|---|---|---|---|---|---|
| train | 34,561 (95.9%) | 845 (2.34%) | 230 (0.64%) | 230 (0.64%) | 152 (0.42%) | 24 (0.07%) |
| test | 8,646 (95.9%) | 226 (2.51%) | 58 (0.64%) | 40 (0.44%) | 37 (0.41%) | 4 (0.04%) |

#### Models

- **climatology:** no file. It resamples the 36,042 training-side range errors, ignoring the features. It is the CRPSS reference.
- **gaussian:** no file. It is N(0.3212, 1.3317) m, the mean and the numpy std (ddof 0) of the same 36,042 errors (`spec.json` models.gaussian).
- **range model:** `FullPositionModel.range_model` from `models/position_model.joblib`, sha256 `b732d71b22d5279efc133ec6e10059a9892677cd709a3c21e669cbc2b1922415`, which matches the manifest.
  - A 6-regime classifier (5 cross-fitted LightGBM models) with a bulk regression and regime pools.
  - It was trained on the 28,866 fit rows, with early stopping on 7,176 rows. The test side was held out.

#### Notes

- Every count, hash and setting checked against `spec.json` and the manifest matches. The training regime counts equal those in the context.
- The working tree had uncommitted changes (commit `9ea1730`, dirty), including the conversion of `src/evaluation/range_tests.py`.

## 3. Results

### Headline numbers

| model | w1 | w1_lo | w1_hi | crps | crps_lo | crps_hi | crpss | crpss_lo | crpss_hi | w1_null_p |
|---|---|---|---|---|---|---|---|---|---|---|
| climatology | 0.01609 | 0.01625 | 0.04049 | 0.379 | 0.3547 | 0.4035 | 0 | 0 | 0 | 0.7097 |
| gaussian | 0.7719 | 0.7563 | 0.7893 | 0.5061 | 0.4834 | 0.5284 | -0.3354 | -0.3651 | -0.309 | 0.03226 |
| range model | 0.02527 | 0.01921 | 0.04297 | 0.2899 | 0.2776 | 0.3027 | 0.2351 | 0.2046 | 0.2649 | 0.03226 |

### Tables

CSV files are kept locally and not committed.

- [scores](tables/scores.csv) : 12 rows
- [table_iv](tables/table_iv.csv) : 3 rows
- [slices_bistatic_range_m](tables/slices_bistatic_range_m.csv) : 24 rows
- [slices_nn_norm_range_sep](tables/slices_nn_norm_range_sep.csv) : 24 rows

### Figures

![Real range error's mean W1 to the 30 range model draws against each draw's mean W1 to the others](figures/w1_null_range_model.png)

![ISAC range error against each model's pooled draws (0.1% to 99.9% of ISAC)](figures/marginals.png)

![Range error W1 / CRPS per model in 8 equal count bins of bistatic_range_m, no CI](figures/slices_bistatic_range_m_w1.png)

![Range error W1 / CRPS per model in 8 equal count bins of bistatic_range_m, no CI](figures/slices_bistatic_range_m_crps.png)

![Range error W1 / CRPS per model in 8 equal count bins of nn_norm_range_sep, no CI](figures/slices_nn_norm_range_sep_w1.png)

![Range error W1 / CRPS per model in 8 equal count bins of nn_norm_range_sep, no CI](figures/slices_nn_norm_range_sep_crps.png)

## 4. Analysis (agent)

### Summary

- **The range model is best per target.** CRPS 0.2899 m [0.2776, 0.3027] against 0.3790 m for climatology, so CRPSS 0.2351 [0.2046, 0.2649].
- **The Gaussian does worse than climatology:** CRPSS −0.3354 [−0.3651, −0.3090], W1 0.7720 m.
- **The range model's pooled W1** is 0.02527 m, with null p = 0.0323 at the floor. That is a small but detectable marginal mismatch, slightly larger than climatology's 0.01609 m.
- **The gain comes from the regime classifier, and is concentrated where non-bulk errors are common.**
  - In the closest-neighbour bin it cuts CRPS by 25% (0.6068 against 0.8076 m).
  - In the shortest-range bin it cuts CRPS by 32%.
  - In the longest-range bin it barely beats climatology (0.2290 against 0.2306 m).

### Against expectation

- **The Gaussian has a W1 clearly above the others, p at the floor and a CRPSS below 0.** Confirmed.
  - W1 0.7720 m [0.7563, 0.7893], p = 0.0323 (floor), CRPSS −0.3354.
  - A single normal with sd 1.33 m cannot follow an error that is 95.9% inside a 1.34 m-wide bulk band, with sparse far tails.
- **Climatology has a small W1, a p that isn't small, and a CRPSS of 0.** Confirmed: W1 0.01609 m, p = 0.7097.
- **The range model's W1 is close to climatology's.** Partly. It is 0.02527 m against 0.01609 m: both under 3 cm, against a bulk band 1.34 m wide. But the range model's p is at the floor (0.0323), while climatology's is 0.7097. So the range model's pooled marginal differs from ISAC's by more than its own draws differ from each other, even though the gap is small in metres.
- **The range model's CRPSS is positive but modest.** Confirmed: 0.2351 [0.2046, 0.2649], clear of 0. Per target, it is about 23% better than ignoring the features.
- **The closest-separation bin has the most non-bulk errors, and the range model's advantage is largest there.** Confirmed.
  - In the closest `nn_norm_range_sep` bin (mean 2.3), all models have their highest CRPS. The range model is at 0.6068 m against 0.8076 m for climatology.
  - Its W1 is 0.1032 m against 0.4797 m. Its CRPS gain in the other separation bins is 17–32%.
- **No strong trend against `bistatic_range_m`.** Not quite.
  - Climatology's W1 is U-shaped: 0.1252 and 0.174 m in the two shortest-range bins, 0.1359 and 0.1952 m in the two longest, and 0.04–0.06 m in between. So the error distribution does change with range, through the regime mix more than through the weak bulk slope.
  - The range model follows it (W1 0.029–0.094 m).
  - Its CRPS gain over climatology shrinks with range: 32% at 183 m, about 0–1% at 639 m (0.2290 against 0.2306).

### Effect size vs significance

- **Range model, W1 p = 0.0323 (floor).** The real score is above all 30 draw scores, but the effect is 2.5 cm of W1, against ISAC's median range error of 0.17 m and a bulk band 1.34 m wide. It is real but small. The CRPS result, a 23% gain with a CI clear of 0, is the one that matters for using the model.
- **Gaussian, p = 0.0323 (floor).** The effect is 0.77 m of W1, which is large.
- **Climatology, p = 0.7097.** Consistent with the null by construction.
- **CRPSS CIs.** The range model's [0.2046, 0.2649] and the Gaussian's [−0.3651, −0.3090] are both well clear of 0 and of each other. The ordering is solid.

### Change since last run

This is the first recorded run of `range_w1`, so there is no change table.

### Concerns and anomalies

- **Climatology's point W1 is outside its CI** (0.01609 against [0.01625, 0.04049], computed note). This is the percentile bootstrap's upward bias, as in `w1_crps` and `angle_w1`. The range model's point estimate also sits near the bottom of its CI: 0.02527 in [0.01921, 0.04297].
- **The range model's marginal is rejected, slightly.** The sources the context lists could each contribute:
  - bulk draws not clipped to the bulk band
  - near draws pushed up to 0.03 m into the bulk band
  - isolated far+ targets drawing from the closest-neighbour pool
  - the test side's slightly higher far+ share (2.51% against 2.34% on the training side, `spec.json`)

  This run does not separate them.
- **At long range, the range model adds almost nothing over climatology** (CRPS 0.2290 against 0.2306 m in the 639 m bin). Either the regime classifier has little signal there, or the bulk spread dominates. Worth knowing before claiming the model helps uniformly.
- **The separation slices drop the 1,927 targets with no neighbour.** The isolated far+ issue is in the pooled scores, but not in any slice.
- **The working tree had uncommitted changes** (commit `9ea1730`, dirty).

### Next steps

1. **Compare the regime mix.** Record the share of each regime in the range model's sampled regimes alongside the ISAC test shares from `spec.json` (bulk 95.9%, far+ 2.51%, sideband+ 0.64%, sideband− 0.44%, near 0.41%, far− 0.04%). Do it pooled, and per bistatic-range and separation bin. This locates the marginal mismatch behind the W1 rejection, and explains the lack of gain at long range.
2. **Fix the isolated far+ path, then rerun.** In `NonBulkModel.sample`, treat a null separation as quintile 5, then rerun `range_w1` with the same seeds. If W1 drops and its p leaves the floor, that was the cause. Add a bin for targets with no neighbour so the effect is measured directly.
3. **Clip the bulk draws to [−0.52, 0.82]** as a variant, and compare W1. This is a quick check on whether unclipped bulk draws contribute to the marginal gap.
4. **Use this run for Table IV.** It has 30 draws and a W1 null floor of 0.0323, which matches the paper's note. Report CRPS and CRPSS with their CIs as the main result, and W1 with the caveat about the percentile CI.
