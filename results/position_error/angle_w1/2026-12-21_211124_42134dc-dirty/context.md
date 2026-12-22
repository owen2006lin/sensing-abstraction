---
suite: position_error
test: angle_w1
script: src/evaluation/angle_tests.py
status: verified
author: claude-opus-5-5
written: 2026-12-21T19:23:16
reviewed: 2026-12-21T19:24:14
source: src/evaluation/contexts/position_error/angle_w1.md
source_sha256: a525ec7f8cee320b8444c7c0a3ab2f66769f0934d40409a7d826d9ee36442f42
---

# position_error / angle_w1

## What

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

## How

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

## Expectation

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

## Caveats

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

## Review notes

_Reviewer notes go here._
