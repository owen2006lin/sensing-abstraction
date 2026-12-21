---
suite: position_error
test: slices
script: scripts/position_testing.py
status: verified
author: claude-opus-5-5
written: 2026-12-20T19:20:38
reviewed: 2026-12-20T19:24:32
source: src/evaluation/contexts/position_error/slices.md
source_sha256: c8330fcd94243ec8ff4f07c2a0b194dbd54759b70139bdc95a992d6643d763f7
---

# position_error / slices

## What

This test breaks the 3D position error scores of `position_error/w1_crps` down by geometry and neighbour separation. For each of four features, the held-out targets are split into 8 equal-count bins. W1 and mean CRPS are computed per bin for climatology, the quantile regressor (B2) and Ours.

Pooled W1 only checks the overall error distribution. A model can match it while getting the error wrong at short or long range, at high elevation, off boresight, or for targets with a close neighbour. The slices show where each model's error matches ISAC's and where it does not. They are a diagnostic, not a pass/fail test.

## How

`scripts/position_testing.py --tests slices` uses the same draws as `position_error/w1_crps` and `position_error/c2st`: 41 draws per target at the default B = 20 (2B + 1). The models, data and split are the same as in `position_error/w1_crps`:
- the 9,011 held-out targets from `group_split(test_size = 0.2, random_state = 42)`, grouped by (`scenario_id`, `drop_id`)
- climatology, direct (B2) and the position model, drawn from one `default_rng(42)` in that order
- the real value `position_error_3d_m`

For each feature in `SLICE_FEATURES = ["bistatic_range_m", "rx_elevation_deg", "az_off_boresight", "nn_norm_range_sep"]`, the script calls `slice_metrics(X_val, y_true, models, feature, n_bins = 8, crps = True)` from `src/evaluation/suites/error_metrics.py`:
1. The feature is cast to float, and rows where it is NaN or null are dropped.
2. The remaining rows are sorted by the feature and split into 8 equal-count chunks (`np.array_split`).
3. For each model and chunk, the function records:
   - `f_mid`: the mean of the feature in the chunk
   - `n`: the number of rows
   - `w1`: pooled W1 between the chunk's real errors and all its draws
   - `crps`: the mean fair-ensemble CRPS over the chunk's targets (`crps_ensemble`, m = 41)
4. **What is stored:**
   - one table per feature: model, f_mid, n, w1, crps
   - one figure per feature and metric: the model curves against `f_mid` (`plot_slices`)
   - computed notes: rows dropped per feature, and in each bin the model with the lowest W1 and the lowest CRPS

There is no CI, null or p-value in this test.

## Expectation

**Effect sizes are in metres, and comparable only within a bin.** ISAC's 3D error grows with range, because the cross-range part is R·Δangle. Bins at long range or at high elevation therefore have larger W1 and CRPS for every model. Compare models inside a bin, not one bin with another.

**Climatology.** Its draws ignore the features, so its CRPS should be worst in every bin. It should be furthest off in the outer `bistatic_range_m` bins: too large at short range and too small at long range. Its W1 per bin should be far larger than its pooled W1, since the pooled match is an average over bins that are off in opposite directions.

**Ours.** It should have the lowest CRPS in most bins, and a W1 per bin with no strong trend against any feature.
- `rx_elevation_deg` and `az_off_boresight` test the angle part. `position_error/angle_w1` found Ours' angle error worst at high elevation, so expect the highest elevation bin to be the weakest here too.
- `nn_norm_range_sep` tests the range regimes that depend on a close neighbour. Ours should track ISAC in the closest bin, where far+ and sideband errors are most common.

**B2.** It should be close to Ours in CRPS in mid-range bins. It may fall behind where the error distribution is heavy-tailed, since its quantiles are clamped at 0.5% and 99.5%, or where the grid structure matters most.

**A trend in Ours' W1 against a feature** is the finding to look for: for example, W1 growing with `bistatic_range_m` beyond what all models share. It points to the part of the model to inspect.

## Caveats

- **No CI and no null.** About 1,126 rows per bin (885 for `nn_norm_range_sep`), and rare events such as slips or far regimes contribute only a few dozen rows per bin. Differences of a few centimetres between models in one bin can be noise. Read the slices for shape and ordering, not single values.
- **`nn_norm_range_sep` drops the 1,927 targets with no neighbour** (null separation), so its 8 bins cover about 7,084 rows. Isolated targets, including those affected by the far+ issue described in `position_error/c2st`, are not in any separation bin.
- **W1 per bin can't be compared across bins.** The error scale changes with the feature, so a larger W1 in one bin does not mean a worse fit there. Compare models within a bin, or W1 relative to the bin's ISAC median error, which is not computed.
- **Shared draws and settings.** The draws are those of `position_error/w1_crps` and `c2st` at the same B. A run at a different B changes every draw, so it is not an exact rerun.
- **Equal-count bins are not equal in feature width.** Ties in a feature can split identical values across bins.
- **Split reproducibility.** The held-out set is rebuilt from a polars hash. `data.md` should confirm the rows and the cache hash against `models/train_manifest.json`.

## Review notes

_Reviewer notes go here._
