# position_error / range_w1 : 2026-12-21_204901_42134dc-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-21T19:23:16 | 2026-12-21T19:24:15 |
| Data and split | written | claude-opus-5-5 | 2026-12-21T20:53:37 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-21T20:53:37 | 2026-12-21T22:40:05 |

| key | value |
|---|---|
| created | 2026-12-21T20:49:01 |
| previous run | 2026-12-20_193040_9ea1730-dirty |
| exact rerun of | – |

**Computed notes**

- W1 null p value at its floor 1/(199 + 1) = 0.0050 for: gaussian.
- 'climatology' is the CRPSS reference, so its crpss is 0 with CI [0, 0] by construction.
- The nn_norm_range_sep slices drop the 1927 isolated test rows (no neighbour, separation at its fill value or null); those rows are in the pooled scores.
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

The range error is the along-line-of-sight part of the 3D error. ISAC's range error is strongly non-Gaussian: on the training side, its median is 0.168 m, its 1st percentile −0.46 m and its 99th percentile 6.4 m. Most of the bulk is near zero, but there are discrete sideband peaks and long far tails. The regime structure exists to reproduce that shape. This is the range part of the paper's Table V.

### How

`src/evaluation/range_tests.py` is converted to a `main()` that saves this record. The run command is `uv run python -m src.evaluation.range_tests`.

1. **Data and split.**
   - `load_pos()` reads `data/feature_cache_extreme/pos_features.csv` (`CACHE_PATH`), with one row per detected target. Isolated targets' neighbour separations are 1000 there, not null.
   - `group_split(..., test_size = 0.2, random_state = 42)` is grouped by a polars hash of (`scenario_id`, `drop_id`). This is the split `scripts/train.py` used.
   - Scores use the 9,011 held-out rows. The real value is `range_error_m`.
2. **Models.** Each is a (9,011, **199**) matrix of range-error draws (`N_DRAWS = 199`). All three share one `default_rng(42)`, used in this order: climatology, Gaussian, range model.
   - **climatology** (`climatology_draws`): resamples the 36,042 training-side `range_error_m` values with replacement, ignoring the features. It is the CRPSS reference.
   - **gaussian** (`gaussian_draws`): N(mean, std) of the same 36,042 values, using numpy's std with ddof 0. On the training side that is N(0.3212, 1.3317) m. It is the error model of the B1 baseline.
   - **range model** (`sample_range`): `FullPositionModel.load("models/position_model.joblib").range_model`. `predict_proba` gives the 6 regime probabilities per target once. They are tiled 199 times, and `RangeModel.sample` is called once on the tiled frame.
3. **Pooled W1, W1 null p, CRPS, CRPSS and the scene bootstrap.** The script calls `score_models(y_true, scene, models, crps = True, ref = "climatology", n_boot = 1000)`, the same function as `position_error/w1_crps`:
   - **W1:** `scipy.stats.wasserstein_distance` between the 9,011 real errors and the 1,793,189 pooled draws.
   - **W1 null:** the real column and the 199 draw columns are pooled. Each is scored by its mean W1 to the other 199. The p-value is one-sided, p = (1 + #{draw scores ≥ real score}) / 200, with floor 1/200 = 0.005.
   - **CRPS:** the fair ensemble estimator per target, with m = 199, averaged over targets.
   - **CRPSS:** 1 − CRPS / CRPS(climatology).
   - **CIs:** 1000 whole-scene resamples (seed 42). CRPSS is paired on each resample. The CI is the 2.5% and 97.5% percentiles.
4. **Slices** (`slice_metrics`). W1 and CRPS in 8 equal-count bins of `bistatic_range_m` and `nn_norm_range_sep`. Rows with a null value are dropped, and for `nn_norm_range_sep` so are isolated targets (no neighbour), which carry the fill value 1000 there (`isolated_mask` in `src/feature_building/nn.py`; a null counts as isolated too). There is no CI and no null.
5. **What is stored.**
   - the long `scores` table
   - `table_iv`, the paper's layout for the range rows (paper Table V; the name predates the renumbering): one row per model with W1 [CI], W1 null p, CRPS [CI] and CRPSS [CI]
   - headline numbers
   - one slice table per feature
   - figures: the range model's W1 null histogram, real against pooled marginals, and slice curves per feature and metric
   - spec facts: the ISAC regime counts (`label_regime`) on the training and test sides
   - computed notes: models at the p floor, point estimates outside their CI, rows dropped from the separation slices

**Range model, in full (for reproducibility).** The code is in `src/components/range/`. Fitted values below are from the check fit of the retrained model (see Caveats, Model provenance). The run's `spec.json` records the retrained file's own values and sha256.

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
  - It is cross-fitted as 5 models over scene folds of the 28,866 fit rows (`assign_folds`, seed 0). Each stops early after 100 rounds without improvement on the 7,176 early-stopping rows. Best iterations: 111, 96, 91, 75, 108 (previous model: 100, 92, 98, 99, 118).
  - A per-class bias is fit on the out-of-fold raw scores (`fit_bias`): [0, 0.0434, 0.0578, 0.0170, 0.4829, 0.1087] (previous model: [0, 0.0497, 0.0659, 0.0283, 0.4718, 0.1081]).
  - `predict_proba` averages softmax(raw + bias) over the 5 models. `sample` draws one regime per target.
- **Bulk sampler** (regime 0).
  - A linear regression of e on `bistatic_range_m`, fit on the bulk fit rows. Rows with `bistatic_range_m` < 110 m and |e| < 0.03 m are excluded.
  - Fitted slope −1.425e-4 m per metre, intercept 0.2283 m.
  - A draw is the regression prediction plus a residual picked uniformly from 27,513 training residuals (range −0.690 to 0.678 m, sd 0.351 m).
  - No perturbation is added, and the result is not clipped to the bulk band. It does not use separation.
- **Non-bulk samplers** (regimes 1–5). A draw picks a value uniformly from the fit rows' ISAC errors in the sampled regime, then adds a perturbation. Far+ instead picks within a separation quintile and is not perturbed.
- **Nearest-neighbour conditioning intervals** (far+ only).
  - At fit time, the 673 far+ fit rows' `nn_norm_range_sep` is cut at the 20/40/60/80% quantiles of the pool (`far_plus_breaks`: nearest interpolation, duplicates removed, all below the max) into bins (b[i−1], b[i]]. The extreme cache has no nulls: the 2 isolated far+ fit rows carry 1000, the pool's maximum, so `far_plus_fill` = 1000 and they sit in quintile 5. Check-fit values:

    | quintile | separation range in the pool | rows |
    |---|---|---|
    | 1 | 0.0 – 0.2593 | 135 |
    | 2 | 0.2713 – 1.647 | 135 |
    | 3 | 1.663 – 25.76 | 134 |
    | 4 | 25.89 – 78.39 | 135 |
    | 5 | 78.52 – 249.1, plus the 2 isolated rows at 1000 | 134 |

  - At sampling time, a target's quintile comes from the same stored breaks (`far_plus_quintile`): 0.2593, 1.647, 25.76, 78.39. Test targets are binned exactly as the pool was, and an isolated target (1000, or a null replaced by `far_plus_fill`) draws from quintile 5. The previous model recomputed the breaks at sampling time and put isolated targets in quintile 1 (`legacy_far_plus_quintile`); the retrained model does not use that path.
  - Both values are fitted and stored in the model. They are recorded in `spec.json` (models.range model … non_bulk_model.fitted).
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

**Significance.** The W1 null floor is 1/200 = 0.005. A p at the floor for the range model means "above all 199 draw scores". With 199 draws, p places the real column within its null rather than only against the null's maximum, and it depends much less on the seed. At 30 draws, the same model gave p anywhere from 0.032 to 0.161 depending only on the seed, with the real column always among the 5 most outlying of 31. So expect the range model's p near 0.05: a small, stable mismatch in the marginal. Judge the W1 in metres against the scales above. CRPS and CRPSS have no p-value. Their CIs, from the same resamples for all models, decide the ordering.

**Against the previous run.** The previous run (`2026-12-20_193040_9ea1730-dirty`) used 30 draws and the earlier model. Table V's range rows come from it:
- climatology: W1 0.0161 m, CRPS 0.3790 m, p 0.710
- Gaussian: W1 0.7719 m, CRPSS −0.335, p at its floor (0.032)
- range model: W1 0.0253 m [0.0192, 0.0430], CRPS 0.2899 m, CRPSS 0.235 [0.205, 0.265], p at its floor (0.032)

Climatology and the Gaussian change by draw noise only. The Gaussian's W1 and CRPSS should stay within a few thousandths of the previous run. For the range model, a CRPSS inside the previous CI says the retrain did not change its per-target skill. The regime classifier is the part that changed most (its best iterations and bias moved), so a CRPSS shift outside that CI would point there rather than at the far+ fix.

### Caveats

- **The point estimate can sit outside its own CI.** For small W1 values, the percentile CI is biased upward, as in `position_error/angle_w1` and `w1_crps`. A point estimate at or below the lower CI bound is the method, not a bug.
- **The p floor** is 1/200 = 0.005, with steps of the same size. The number of draws (199) is fixed in the script. It matches the 199 draws of `position_error/c2st` and `w1_crps`, but the draws themselves differ, since each script has its own rng order.
- **Not comparable draw for draw with the 30-draw run** (`2026-12-20_193040`). Changing `N_DRAWS` changes every model's draws through the shared rng, so W1 and CRPS move by draw noise, and p is on a different grid (steps of 0.005 against 0.032). The range model is also retrained (see Model provenance).
- **Run time.** The W1 null scales with the square of the number of columns, and each bootstrap resample recomputes W1 on about 1.8 million pooled draws, so the run takes several times longer than at 30 draws.
- **The Gaussian is a weak baseline.** Beating it shows only that a non-Gaussian shape is needed. The meaningful comparison is the range model against climatology in CRPS.
- **Model provenance (retrained).** `models/position_model.joblib` and B2 (`src/evaluation/baselines/models/quantile.joblib`) are retrained by `uv run python -m scripts.train` (its `position` and `baselines` groups, on the `retrain-extreme` branch) from `data/feature_cache_extreme/pos_features.csv`. Both use the same two drop-grouped splits as before: train / test, then fit / early stopping, `test_size = 0.2`, seed 42, giving 28,866 fit rows and 7,176 early-stopping rows. `models/train_manifest.json` and `src/evaluation/baselines/models/train_manifest.json` record the commit, environment, split and feature-file sha256. Check both files' sha256 in `spec.json` against them. Fitted values quoted here come from a check fit with the same code and recipe on 2026-12-21 (the fits are seeded and run on CPU); `spec.json` must confirm them.
- **What the retrain changes.** Two things change at once, so this run alone can't pin a difference on one of them:
  - **Encoding.** Isolated targets (no neighbour in the drop; 1,927 of the 9,011 test rows) now carry `nn_norm_range_sep` = `nn_norm_ang_sep` = 1000 instead of null. The range regime classifier and B2 see a large separation instead of a missing value. The slip model's closeness feature, exp(−separation / 5), is about 0 either way.
  - **The far+ fix.** The retrained range model stores its far+ quintile breaks at fit time (`far_plus_breaks`), and isolated targets fall in the most-separated quintile. The previous model sampled with the pre-fix rule (`legacy_far_plus_quintile` in `src/components/range/distributions.py`), which put isolated targets in quintile 1, the closest-neighbour pool. Isolated targets are rarely sampled into far+ (about 0.8 per pass over the test rows with the previous model), so this part should barely move pooled scores.
  - The test rows, the split and ISAC's errors are unchanged, and climatology resamples the same training errors.
  - The `nn_norm_range_sep` slices drop the 1,927 isolated test targets in any case, as before, so the separation bins are the same rows.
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
| n_draws | 199 |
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
| null_p_floor | 0.005 |
| label | range_error_m |
| slice_features | bistatic_range_m, nn_norm_range_sep |
| n_slice_bins | 8 |

### Data facts

| split | rows | n_scenarios | n_drops | targets_per_drop | role | regime_counts | n_isolated |
|---|---|---|---|---|---|---|---|
| train | 36042 | 5 | 17910 | 1: 9248, 2: 3076, 3: 2683, 4: 1922, 5: 981 | climatology and gaussian are built from these errors | sideband-: 230, bulk: 34561, sideband+: 230, near: 152, far-: 24, far+: 845 | – |
| test | 9011 | 5 | 4478 | 1: 2295, 2: 792, 3: 679, 4: 465, 5: 247 | every W1, CRPS and CI is computed on these rows | far-: 4, sideband-: 40, near: 37, bulk: 8646, far+: 226, sideband+: 58 | 1927 |

### Models

| model | class | file | sha256 | modified |
|---|---|---|---|---|
| climatology | – | – | – | – |
| gaussian | – | – | – | – |
| range model | RangeModel | models/position_model.joblib | 9ab734efd311 | 2026-12-21T19:25:20 |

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
    },
    "role": "FullPositionModel.range_model: regime classifier, then bulk regression or regime pools"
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
| uncommitted changes | yes, 19 files, sha256 588c073e0d85 |
| untracked files | 10 |
| python | 3.12.3 |
| packages | numpy 2.5.2, polars 1.44.1, scikit-learn 1.9.0, lightgbm 4.7.0.99, plotly 7.0.0, kaleido 1.5.2, scipy 1.18.1, shap 0.52.0 |
| platform | Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| timestamp | 2026-12-21T20:49:01 |

### Data and split (agent)

#### Dataset

- **Loader:** `load_pos()` from `src/data/load.py`, which now reads `CACHE_PATH` = `data/feature_cache_extreme/`.
- **File:** `data/feature_cache_extreme/pos_features.csv`, sha256 `875c15948547…` (`spec.json` extra.feature_file). This matches the data sha256 in `models/train_manifest.json` (position), so the range model here was trained on this file.
- **One row is one detected target.**
  - The real value scored is ISAC's `range_error_m` (`spec.json` settings.label). The features are used only by the range model to make its draws.
- **Isolated targets.** 1,927 test targets have no neighbour (`spec.json` data.test.n_isolated). In this cache their `nn_norm_range_sep` and `nn_norm_ang_sep` are 1000, not null as in the previous run's cache (`data/feature_cache/`). The rows, keys and every other column are the same.

#### Split

- **Method:** `group_split(..., return_tags = True)`, a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42` (`spec.json` extra.split).
- **Training side (36,042 rows):** climatology resamples its `range_error_m`, and the Gaussian is fit to the same values (`spec.json` data.train.role). The range model is loaded from file. `scripts.train` fit it on a second group split of this side: 28,866 fit rows and 7,176 early-stopping rows (`models/train_manifest.json`). The test side was held out.
- **Test side (9,011 rows):** every W1, CRPS and CI is computed on these rows (`spec.json` data.test.role). Slices cut `bistatic_range_m` and `nn_norm_range_sep` into 8 equal-count bins; the separation slices drop the 1,927 isolated rows first (computed note), leaving bins of 885–886 rows.
- **Inside the test:** 1000 scene-bootstrap resamples (`bootstrap_seed = 42`, groups (`scenario_id`, `drop_id`)), the same resamples for every model. The W1 null pools the real column with the 199 draw columns; it has no resampling.

#### Groups and seeds

- **Groups:** the split and the scene bootstrap both group by a polars hash of (`scenario_id`, `drop_id`), with polars 1.44.1, the same as both training manifests.
- **Split seed:** `random_state = 42`.
- **Draw seed:** `default_rng(42)`, shared by climatology, the Gaussian and the range model, in that order (`spec.json` settings.draw_order).
  - Each model gets **199 draws** per target (`spec.json` settings.n_draws, `N_DRAWS` in `src/evaluation/range_tests.py`). The previous run had 30.
  - The draws are this script's own; they differ from `position_error/w1_crps`'s, since each script has its own rng order.
- **Bootstrap seed:** 42, percentile CIs at α = 0.05.
- **W1 null:** one-sided, p = (1 + #{draw score ≥ real score}) / 200, floor 0.005 (settings.null_p_floor).

#### Scenario breakdown

| split | rows | scenarios | drops | drops with 1 / 2 / 3 / 4 / 5 targets |
|---|---|---|---|---|
| train | 36,042 | 5 | 17,910 | 9,248 / 3,076 / 2,683 / 1,922 / 981 |
| test | 9,011 | 5 | 4,478 | 2,295 / 792 / 679 / 465 / 247 |

These are identical to the previous run's data facts and to the manifest's held-out test entry. 1,927 test rows are isolated (`spec.json` data.test.n_isolated).

ISAC regime counts (`label_regime`, `spec.json` data.*.regime_counts):

| regime | train | test |
|---|---|---|
| bulk | 34,561 (95.89%) | 8,646 (95.95%) |
| far+ | 845 (2.34%) | 226 (2.51%) |
| sideband+ | 230 (0.64%) | 58 (0.64%) |
| sideband− | 230 (0.64%) | 40 (0.44%) |
| near | 152 (0.42%) | 37 (0.41%) |
| far− | 24 (0.07%) | 4 (0.04%) |

#### Models

I checked the range model's sha256 against the file on disk after the run (it matches). The manifest records the feature file's sha256 but not the model file's own.

- **climatology:** no file. It resamples each test target's 199 draws from the 36,042 training-side `range_error_m` values, independently of the features. It is the CRPSS reference.
- **gaussian:** no file. N(mean, std) of the same 36,042 values (numpy std, ddof 0), the B1 error model.
- **range model:** the `range_model` of the `FullPositionModel` in `models/position_model.joblib`, sha256 `9ab734efd311…`, modified 2026-12-21T19:25:20. Refit by `scripts.train`'s `position` group.
  - Regime classifier best iterations 111, 96, 91, 75, 108; bias [0, 0.0434, 0.0578, 0.0170, 0.4829, 0.1087]; far+ breaks 0.2593, 1.647, 25.76, 78.39 with `far_plus_fill` 1000. These are the check-fit values the context quotes: outside this record I compared the retrained model's full `describe()` with the check fit's, and they are identical. It samples far+ through the stored breaks, not the legacy rule.

#### Notes

- **The run came from a working tree with uncommitted changes**, but only retrained model files, manifests and record pointers. The code is commit `42134dc`.
- **The manifests don't record model-file sha256.** The context asked for the spec hashes to be checked against the manifests. I checked them against the files on disk instead (see Models).
- **Invocation.** `uv run python -m src.evaluation.range_tests`, after `position_error/c2st`, `w1_crps` and `slices` in the same chain.

## 3. Results

### Headline numbers

| model | w1 | w1_lo | w1_hi | crps | crps_lo | crps_hi | crpss | crpss_lo | crpss_hi | w1_null_p |
|---|---|---|---|---|---|---|---|---|---|---|
| climatology | 0.0167 | 0.01609 | 0.04201 | 0.3795 | 0.3554 | 0.4035 | 0 | 0 | 0 | 0.55 |
| gaussian | 0.7724 | 0.7568 | 0.7896 | 0.5064 | 0.4842 | 0.5291 | -0.3342 | -0.3635 | -0.3082 | 0.005 |
| range model | 0.0241 | 0.01857 | 0.04131 | 0.2892 | 0.2773 | 0.3022 | 0.238 | 0.2074 | 0.2666 | 0.065 |

### Tables

CSV files are kept locally and not committed.

- [scores](tables/scores.csv) : 12 rows
- [table_iv](tables/table_iv.csv) : 3 rows
- [slices_bistatic_range_m](tables/slices_bistatic_range_m.csv) : 24 rows
- [slices_nn_norm_range_sep](tables/slices_nn_norm_range_sep.csv) : 24 rows

### Figures

![Real range error's mean W1 to the 199 range model draws against each draw's mean W1 to the others](figures/w1_null_range_model.png)

![ISAC range error against each model's pooled draws (0.1% to 99.9% of ISAC)](figures/marginals.png)

![Range error W1 / CRPS per model in 8 equal count bins of bistatic_range_m, no CI](figures/slices_bistatic_range_m_w1.png)

![Range error W1 / CRPS per model in 8 equal count bins of bistatic_range_m, no CI](figures/slices_bistatic_range_m_crps.png)

![Range error W1 / CRPS per model in 8 equal count bins of nn_norm_range_sep, no CI](figures/slices_nn_norm_range_sep_w1.png)

![Range error W1 / CRPS per model in 8 equal count bins of nn_norm_range_sep, no CI](figures/slices_nn_norm_range_sep_crps.png)

## 4. Analysis (agent)

### Summary

- **The range model is best per target.** CRPS 0.2892 m [0.2773, 0.3022] against 0.3795 m for climatology, so CRPSS 0.2380 [0.2074, 0.2666]. The previous run gave 0.2351 [0.2046, 0.2649], so the retrain changed this by less than a tenth of the CI width.
- **The Gaussian is worse than climatology:** CRPSS −0.3342 [−0.3635, −0.3082], W1 0.7724 m, p at the floor (0.005).
- **The range model's pooled W1** is 0.02410 m with null p = 0.065. With 199 draws the p is just above 0.05: a small marginal mismatch, about the size the context expected ("p near 0.05").
- **The gain is concentrated where non-bulk errors are common:** short range and close neighbours. In the longest-range bin the range model barely beats climatology (CRPS 0.2276 against 0.2324 m).

### Against expectation

From `tables/table_iv.csv` (the range rows of paper Table V):

| model | W1 (m) [95% CI] | W1 null p | CRPS (m) [95% CI] | CRPSS [95% CI] |
|---|---|---|---|---|
| climatology | 0.01670 [0.01609, 0.04201] | 0.550 | 0.3795 [0.3554, 0.4035] | 0 (ref.) |
| gaussian | 0.7724 [0.7568, 0.7896] | 0.005 (floor) | 0.5064 [0.4842, 0.5291] | −0.3342 [−0.3635, −0.3082] |
| range model | 0.02410 [0.01857, 0.04131] | 0.065 | 0.2892 [0.2773, 0.3022] | 0.2380 [0.2074, 0.2666] |

- **Gaussian: W1 clearly above the others, p at the floor, CRPSS below 0.** Confirmed on all three: W1 0.7724 m is 46 times climatology's, p = 0.005, CRPSS −0.3342.
- **Climatology: small W1, p not small, CRPSS 0.** Confirmed: W1 0.01670 m, p 0.550.
- **Range model W1 close to climatology's.** Confirmed: 0.02410 against 0.01670 m, a 0.7 cm gap against a bulk band 1.34 m wide.
- **Range model CRPSS above 0 but modest.** Confirmed: 0.2380, with a CI well clear of 0 and well below the 3D CRPSS (0.8555 in `position_error/w1_crps`). Inside the bulk, the model is close to a shifted climatology, so its gain has to come from the regime classifier.
- **Slices: the closest `nn_norm_range_sep` bin should hold the largest W1 and CRPS for every model, and the range model's advantage should be largest there.**
  - CRPS: confirmed for all three. The closest bin (centre 2.3) has CRPS 0.6081 (range model), 0.8084 (climatology) and 0.8422 m (Gaussian), the largest of each model's 8 bins.
  - W1: confirmed for the range model (0.1001 m) and climatology (0.4970 m). Not for the Gaussian, whose W1 is lowest in that bin (0.7428 m): its spread fits the closest bin's wide error distribution best.
  - Advantage: largest in absolute terms (0.2003 m of CRPS over climatology). In relative terms (24.8%) it is about mid-range: the 85.9 bin has 32.5% (0.2328 against 0.3447 m).
- **Slices against `bistatic_range_m`: no strong trend unless the regime mix changes with range.** All three models' CRPS falls with range: climatology from 0.4528 / 0.5206 m in the two shortest bins to 0.2324 m in the longest, the range model from 0.3099 / 0.3532 to 0.2276 m. Since climatology ignores the features, that trend is the regime mix: non-bulk errors are more common at short range. The range model's gain over climatology shrinks with it, from 0.1429 m (32%) in the shortest bin to 0.0048 m (2%) in the longest.
- **Against the previous run: Gaussian within a few thousandths, range-model CRPSS inside the previous CI.** Confirmed. The Gaussian's W1 moved by +0.0004 m and its CRPSS by +0.0012. The range model's CRPSS of 0.2380 is inside the previous [0.2046, 0.2649]. So the retrain didn't change the range model's per-target skill, and nothing points at the regime classifier.

### Effect size vs significance

- **Range model, W1 p = 0.065.** Not rejected at 0.05, by a small margin: 12 of 199 draw columns scored at or above the real column. The effect is 2.4 cm pooled, which is small against the bulk band. The context said p would be near 0.05 with 199 draws. It is, and it no longer depends on the seed as the 30-draw p did (0.032 to 0.161).
- **Gaussian, p = 0.005 (floor).** The effect is 77 cm, far beyond anything 199 draws could resolve.
- **Climatology, p = 0.550.** Consistent by construction.
- **CRPS and CRPSS have no p-value.** The range model's CRPSS CI [0.2074, 0.2666] is far from 0 and from the Gaussian's. In metres, the range model's per-target gain over climatology is 0.090 m of CRPS.

### Change since last run

The previous run is `2026-12-20_193040_9ea1730-dirty`. It is not an exact rerun: 30 → 199 draws, the feature cache changed (isolated separations null → 1000), and the range model was retrained with the far+ fix.

| model | W1 (m) | W1 p | CRPS (m) | CRPSS |
|---|---|---|---|---|
| climatology | 0.01609 → 0.01670 | 0.710 → 0.550 | 0.3790 → 0.3795 | 0 → 0 |
| gaussian | 0.7719 → 0.7724 | 0.032 → 0.005 | 0.5061 → 0.5064 | −0.3354 → −0.3342 |
| range model | 0.02527 → 0.02410 | 0.032 → 0.065 | 0.2899 → 0.2892 | 0.2351 → 0.2380 |

- **Climatology and the Gaussian** change only through their draws. Their CRPS moved by 0.0005 and 0.0003 m. Their p-values are on a new grid (steps of 0.005 against 0.032); the Gaussian is at the floor on both grids.
- **The range model** improved very slightly on every measure: W1 −0.0012 m, CRPS −0.0007 m, CRPSS +0.0029. All are within draw noise (the CRPSS CI is 0.06 wide). Its p left the floor, but the floor itself moved from 0.032 to 0.005: at 30 draws, 0.032 meant "above all 30 draw scores", while now 12 of 199 are above. That is a change of resolution, not evidence that the retrain fixed a mismatch.
- **Slices:** the bins are the same rows (same centres and counts). The range model's per-bin CRPS moved by at most 0.008 m (0.2694 → 0.2769 m in the 64.3 separation bin), its closest-separation bin by +0.0013 m.

### Concerns and anomalies

- **Climatology's point W1 is barely inside its CI:** 0.01670 in [0.01609, 0.04201]. The percentile bootstrap's upward bias is the same as in `w1_crps` and `angle_w1`. The range model's point estimate also sits near the bottom of its CI.
- **At long range the range model adds almost nothing** over climatology (2% in the longest bin), as in the previous run. Either the regime classifier has little signal there, or the bulk spread dominates.
- **The test side has a slightly higher far+ share** than the training side (2.51% against 2.34%, `spec.json`). That can contribute to the small W1 mismatch.
- **Paper numbers in Table V (range rows) and its text need updating** from this run. The ranking and every qualitative claim hold. See Next steps.
- **Run from a working tree with uncommitted changes,** only retrained models, manifests and record pointers. The code is commit `42134dc`.

### Next steps

1. **Update Table V's range rows and caption** to this run: climatology W1 0.017, p 0.550, CRPS 0.380; Gaussian W1 0.772, p 0.005, CRPS 0.506, CRPSS −0.334 [−0.364, −0.308]; proposed W1 0.024, p 0.065, CRPS 0.289, CRPSS 0.238 [0.207, 0.267]. The caption's "30 draws" becomes 199. In the text: "reduces CRPS from 0.379 m to 0.290 m, corresponding to a CRPSS of 23.5 %" → from 0.380 m to 0.289 m, 23.8 %. The Gaussian's "0.506 m" and "W1 of 0.772 m" are unchanged.
2. **Compare the regime mix** of the range model's sampled regimes with ISAC's test shares, pooled and per range bin, to locate the remaining W1 mismatch and the lack of gain at long range. Carried over from the previous run.
3. **Clip the bulk draws to [−0.52, 0.82]** as a variant and compare W1, to check whether unclipped bulk draws contribute to the mismatch.

### Review notes

_Reviewer notes go here._
