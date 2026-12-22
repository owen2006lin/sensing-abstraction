---
suite: position_error
test: w1_crps
script: scripts/position_testing.py
status: verified
author: claude-opus-5-5
written: 2026-12-21T19:23:14
reviewed: 2026-12-21T19:24:13
source: src/evaluation/contexts/position_error/w1_crps.md
source_sha256: 88eab8e403eb1293e724fbc9ee3bc33c994a0bb8a75c2468baf7ebef3eeafa67
---

# position_error / w1_crps

## What

This test scores how well each model's 3D position error matches ISAC's on held-out scenes, using two measures:
- **Pooled W1:** the 1D Wasserstein distance, in metres, between the 9,011 real errors and all of the model's draws pooled. It compares the marginal error distribution. A Monte Carlo null p-value says whether the mismatch is larger than the model's own sampling noise.
- **CRPS:** the continuous ranked probability score, in metres, averaged over targets. It scores each target's predictive distribution against that target's real error, so it rewards a model that puts the right error on the right target. **CRPSS** is 1 − CRPS / CRPS(climatology), the fractional improvement over climatology.

The test compares climatology, the quantile regressor (B2) and Ours (`FullPositionModel`). This is the paper's Table V. The two measures complement each other. W1 can be small for a model that ignores the features (climatology), while CRPS cannot. `position_error/c2st` tests the conditional distribution as a whole, and `position_error/slices` breaks W1 and CRPS down by geometry.

## How

The run command is `uv run python -m scripts.position_testing --n-null 99 --tests w1_crps`. `--n-null B` sets the number of draws per target, 2B + 1. This test is run at **B = 99, so 199 draws**, the same draws as the `position_error/c2st` run at B = 99. The script's default is still B = 20 (41 draws), so `--n-null 99` must be given; `spec.json` settings.n_draws records which was used. The score is `score_models(y_true, scene, models, crps = True, ref = "climatology", n_boot = 1000)` from `src/evaluation/suites/error_metrics.py`.

1. **Data and split.**
   - `load_pos()` reads `data/feature_cache_extreme/pos_features.csv` (`CACHE_PATH`), with one row per detected target. Isolated targets' neighbour separations are 1000 there, not null.
   - `group_split(..., test_size = 0.2, random_state = 42)` is a `GroupShuffleSplit` grouped by a polars hash of (`scenario_id`, `drop_id`). This is the split `scripts/train.py` used.
   - Scores use the 9,011 held-out rows. The real value is `position_error_3d_m`. On the training side, ISAC's 3D error has median 2.958 m, 90th percentile 5.274 m and 99th percentile 9.850 m.
2. **Models** (`cached_models`). Each is a (9,011, 199) matrix of 3D-error draws. All three share one `default_rng(42)`, used in this order: climatology, direct (B2), position model. They are the same three models as in `position_error/c2st`. That context also describes the range model in full: regime borders, conditioning intervals, perturbation and the handling of invalid range estimates.
   - **climatology:** resamples the 36,042 training-side `position_error_3d_m` values with replacement, ignoring the features. It is the CRPSS reference.
   - **direct (B2):** `QuantileErrorModel`, `src/evaluation/baselines/models/quantile.joblib`.
     - 25 LightGBM quantile regressors on log error (τ = 0.005 … 0.995), using the 24 `PosFeature` columns.
     - Draws interpolate linearly in log space between the predicted quantiles, with u clamped to [0.005, 0.995]. The outer 1% of each target's distribution is therefore cut off.
   - **position model (Ours):** `models/position_model.joblib`.
     - The range error comes from the 6-regime range model, and the az/el errors from the angle model. The two are drawn independently given the features.
     - They are combined by `add_3d_position_error`, at range `bistatic_range_m / 2`. On all 36,042 training rows, this formula reproduces `position_error_3d_m` exactly from ISAC's own component errors.
3. **Pooled W1** (`w1`): `scipy.stats.wasserstein_distance` between the 9,011 real errors and all 1,793,189 draws pooled.
4. **W1 null p** (`w1_null`).
   - Under the null hypothesis that the model is the true data-generating process, the real column is exchangeable with the 199 draw columns.
   - The 200 columns are pooled, and each is scored by its mean W1 to the other 199, computed as the mean absolute difference of sorted columns.
   - The p-value is one-sided: p = (1 + #{draw scores ≥ real score}) / 200, with floor 1/200 = 0.005.
5. **CRPS** (`crps_ensemble`): the fair ensemble estimator per target:

   CRPS = mean_j |x_j − y| − Σ_{j,k} |x_j − x_k| / (2m(m − 1)), with m = 199.

   It is unbiased for a finite ensemble, and it is averaged over the 9,011 targets.
6. **CRPSS:** 1 − mean CRPS / mean CRPS(climatology). Climatology's CRPSS is 0 by construction.
7. **Scene bootstrap CI** (`scene_bootstrap`, seed 42).
   - 1000 resamples of whole scenes (`scenario_id`, `drop_id`), with replacement. W1, mean CRPS and CRPSS are recomputed on each resample.
   - CRPS and CRPSS share resamples, and the reference CRPS is taken on the same resample, so CRPSS is paired.
   - The CI is the 2.5% and 97.5% percentiles.
   - Every model uses seed 42, so all models see the same resamples.
8. **What is stored.**
   - the long `scores` table (model, metric, value, lo, hi)
   - a Table V layout: one row per model with W1 [CI], W1 null p, CRPS [CI] and CRPSS [CI]
   - headline numbers
   - per model, the W1 null histogram
   - one figure of the real against pooled marginals (0.1% to 99.9% of ISAC)
   - computed notes: models at the p floor, point estimates outside their CI, CRPSS CIs that cross 0

## Expectation

**Effect sizes are in metres.** Read W1 against ISAC's median 3D error of about 3 m. Read CRPS against climatology's CRPS, which is what CRPSS does. A CRPSS of 0.8 means an average per-target error score 80% below what you get by ignoring the features.

**Climatology** has a small pooled W1, since it resamples the training marginal. It may even have the smallest W1. Its W1 null p should not be small, and its CRPSS is 0 by definition. This combination is the reason both measures are reported: a model that ignores the features can match the marginal.

**Ours vs B2.**
- **CRPS:** both use the features and should have a CRPSS well above 0. Ours should have the lower CRPS. It reproduces the angle quantization error exactly for the roughly 97% of targets that don't slip (`position_error/angle_w1`), while B2 is a smooth conditional distribution, so Ours' per-target distributions should be sharper and better centred.
- **W1:** Ours should be close to climatology's. B2's W1 can be larger, because its interpolated, tail-clamped quantiles distort the pooled marginal, particularly in the upper tail.

**A bad model** has a CRPSS near or below 0, or a W1 well above climatology's with p at the floor.

**Significance.** The W1 null floor is 1/200 = 0.005. A p at the floor means "above all 199 draw scores". With 199 draws, p can place the real column within its null rather than only against the null's maximum, and it depends much less on the seed. It does not by itself mean a large mismatch. With 9,011 targets, a W1 of a few centimetres can sit at the floor. Read the W1 in metres against the 3 m scale. CRPS and CRPSS have no p-value. Their CIs decide whether two models differ. Each model's CI is computed on its own, but on the same resamples, so models whose CIs overlap can still be reliably ordered. The paired comparison is not computed.

**Against the previous run.** The previous run (`2026-12-20_192741_9ea1730-dirty`) used 41 draws and the earlier models: Ours CRPS 0.1423 m, CRPSS 0.8544 [0.8380, 0.8699], W1 0.01717 m (p 0.333); B2 CRPSS 0.7958, W1 0.08228 m (p at its floor). This run changes the draw count and retrains both learned models, so expect movement by draw noise plus whatever the retrain changes. Climatology changes by draw noise only. The ranking climatology < B2 < Ours in CRPSS should hold, with non-overlapping CRPSS CIs for B2 and Ours. A change in Ours' CRPS beyond its CI width would point at the retrain, and the range and angle records (`range_w1`, `angle_w1`) should then show which component moved.

## Caveats

- **The point estimate can sit outside its own CI.** W1 is never negative, and resampling whole scenes adds mismatch. So when the true W1 is small, the bootstrapped W1 values sit above the full-sample value, and the percentile CI can lie entirely above the point estimate. The B = 20 run's loose output showed this for climatology: 0.0222 with CI [0.0228, 0.0575]. It is a property of the percentile method, not a code bug. CRPS is a mean and is not affected.
- **W1 null p floor** is 1/200 = 0.005, with steps of the same size. The number of draws is set by the c2st B (2B + 1).
- **Not comparable draw for draw with the 41-draw run** (`2026-12-20_192741`). Changing B changes every model's draws through the shared rng, so W1 and CRPS move by draw noise, and p is on a different grid (steps of 0.005 against 0.024).
- **Run time.** The W1 null scales with the square of the number of columns, and each bootstrap resample recomputes W1 on about 1.8 million pooled draws, so the run takes several times longer than at 41 draws.
- **CRPS with 199 draws.** The fair estimator removes the finite-ensemble bias in expectation for any m. More draws make each target's CRPS less noisy, but at 41 draws that noise was already small next to the CI, so CRPS and CRPSS should change only by draw noise.
- **B2's cut-off tails.** Clamping u to [0.005, 0.995] removes the extreme 1% of each target's distribution. This biases B2's pooled upper tail low and raises its CRPS for real outliers. Part of any W1 gap between B2 and Ours comes from this design choice, not only from B2's conditional fit. B2 is also probably capped rather than converged: in the check fit, 24 of 25 regressors stopped at 995–1000 of 1000 rounds (the 0.995 quantile at 540).
- **Climatology resamples more rows than Ours was fit on.** Climatology uses all 36,042 training-side rows. Ours was fit on the 28,866 fit rows. No held-out row is used by either.
- **Ours draws range and angle errors independently given the features.** W1 and CRPS of the 3D error see them only combined.
- **Model provenance (retrained).** `models/position_model.joblib` and B2 (`src/evaluation/baselines/models/quantile.joblib`) are retrained by `uv run python -m scripts.train` (its `position` and `baselines` groups, on the `retrain-extreme` branch) from `data/feature_cache_extreme/pos_features.csv`. Both use the same two drop-grouped splits as before: train / test, then fit / early stopping, `test_size = 0.2`, seed 42, giving 28,866 fit rows and 7,176 early-stopping rows. `models/train_manifest.json` and `src/evaluation/baselines/models/train_manifest.json` record the commit, environment, split and feature-file sha256. Check both files' sha256 in `spec.json` against them. Fitted values quoted here come from a check fit with the same code and recipe on 2026-12-21 (the fits are seeded and run on CPU); `spec.json` must confirm them.
- **What the retrain changes.** Two things change at once, so this run alone can't pin a difference on one of them:
  - **Encoding.** Isolated targets (no neighbour in the drop; 1,927 of the 9,011 test rows) now carry `nn_norm_range_sep` = `nn_norm_ang_sep` = 1000 instead of null. The range regime classifier and B2 see a large separation instead of a missing value. The slip model's closeness feature, exp(−separation / 5), is about 0 either way.
  - **The far+ fix.** The retrained range model stores its far+ quintile breaks at fit time (`far_plus_breaks`), and isolated targets fall in the most-separated quintile. The previous model sampled with the pre-fix rule (`legacy_far_plus_quintile` in `src/components/range/distributions.py`), which put isolated targets in quintile 1, the closest-neighbour pool. Isolated targets are rarely sampled into far+ (about 0.8 per pass over the test rows with the previous model), so this part should barely move pooled scores.
  - The test rows, the split and ISAC's errors are unchanged, and climatology resamples the same training errors.
- **Split reproducibility.** The held-out set is rebuilt from a polars hash. `data.md` should confirm the 9,011 rows, the cache hash and the polars version against `models/train_manifest.json`.

## Review notes

_Reviewer notes go here._
