---
suite: position_error
test: range_w1
script: src/evaluation/range_tests.py
status: verified
author: claude-opus-5-5
written: 2026-12-21T19:23:16
reviewed: 2026-12-21T19:24:15
source: src/evaluation/contexts/position_error/range_w1.md
source_sha256: 4f36678ccf6eb2f4e6c3dd5b7c0e1a6f22a25b9bd438cbbbace7d70eed522004
---

# position_error / range_w1

## What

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

## How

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

## Expectation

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

## Caveats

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

## Review notes

_Reviewer notes go here._
