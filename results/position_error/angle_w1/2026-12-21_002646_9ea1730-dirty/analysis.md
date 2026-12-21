---
run_id: 2026-12-21_002646_9ea1730-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-21T00:28:10
reviewed: 2026-12-21T00:28:37
---

# Analysis

## Summary

With 199 draws, the angle model is not rejected on azimuth. Its W1 is 0.00604° (p = 0.72), 45% of the no-slip baseline's 0.01355°. On elevation it is rejected, but the effect is small: W1 0.00932° (p = 0.015), 73% of no slip's 0.01269°, and under the 0.01° the paper states. Climatology is not rejected on either axis (p = 0.135 and 0.085), but it is several times worse than both grid models in every geometry slice, as the context predicted.

## Against expectation

- **The angle model's W1 is well below no slip on both axes.** Confirmed on azimuth: 0.00604 against 0.01355 (45%). Elevation's improvement is smaller: 0.00932 against 0.01269 (73%). The CIs overlap on both axes ([0.00567, 0.01370] against [0.00951, 0.01999] for azimuth, and [0.00579, 0.01454] against [0.00834, 0.01782] for elevation). The two models share the scene resamples, but the paired difference is not computed.
- **A good angle model's null p is not small.** Azimuth: confirmed, p = 0.72. Elevation: not confirmed, p = 0.015 = 3/200, so only 2 of the 199 draw columns are at least as far from the others as ISAC is. The context warned that the narrow null for rarely slipping rows makes this likely.
- **The elevation mismatch is under 0.01°.** Confirmed: 0.00932°, against a v-cell of about 1.8°.
- **Climatology's pooled W1 can be small, and it should lose in the geometry slices.** Confirmed. Its pooled W1 is the largest of the three on both axes (0.0223° and 0.0155°), and its p is not small. In the slices it is far worse:
  - azimuth by `az_off_boresight`: 0.050–0.227° against at most 0.0208° for the angle model
  - azimuth by `rx_elevation_deg`: 0.080–0.476° against at most 0.0338°
  - elevation by `rx_elevation_deg`: 0.063–0.243° against at most 0.0240°
- **Azimuth W1 should grow with `az_off_boresight`.** Not seen. The angle model's azimuth W1 across the 8 bins ranges from 0.0103° to 0.0208° with no trend. No slip is larger on the positive side (0.0294° and 0.0291° in the two highest bins) than the negative side (0.0155° and 0.0104°). Each bin holds about 1,126 rows and a few dozen slipped rows, so this is shape only.
- **No slip's p is at the floor by construction.** Confirmed: p = 0.005 on both axes, and its draw columns differ by 0° (computed notes). On the 8,750 test rows with no slip in either axis, no slip reproduces ISAC to within 8.5e-14° (azimuth) and 7.6e-14° (elevation).

## Effect size vs significance

- **Angle model, elevation: p = 0.015, not at the floor (0.005).** The effect is W1 0.00932°, about 0.5% of a v-cell. Only about 123 test rows slipped in v (1.37%), so the elevation W1 is set by a few hundred values, and a small error in the v-slip rate or size is enough to place ISAC near the top of the null. This is a real but small mismatch. It would matter only for a use that needs the elevation slip rate to within a fraction of a percent.
- **Angle model, azimuth: p = 0.72.** No detectable mismatch.
- **No slip, both axes: p = 0.005 (floor).** By construction, as above. Its W1 is the measure.
- **Climatology: p = 0.135 (azimuth) and 0.085 (elevation).** Its pooled marginal is close to ISAC's, as expected. The slices, not p, show it is the worst model.
- **Resolution.** With 199 draws, p moves in steps of 0.005, so p = 0.015 and p = 0.005 are distinguishable, which they were not at 30 draws.

## Change since last run

Against `2026-12-20_180202` (30 draws). The data, split and model file are identical, and only `n_draws` changed, so every difference is draw noise or p's finer grid.
- **No slip:** W1 identical on both axes (difference below 1e-17), as expected for a model with no randomness. p moved from 0.0323 to 0.005 only because the floor moved.
- **Angle model:** W1 +0.00015° (azimuth) and +0.00019° (elevation), far inside both CIs. Azimuth p 0.742 → 0.72. Elevation p 0.0323 (the old floor) → 0.015: at 30 draws the elevation result was "above all 30 null scores"; at 199 it is "above all but 2 of 199".
- **Climatology:** W1 +0.00055° (azimuth) and −0.00063° (elevation), inside the CIs. Azimuth p 0.290 → 0.135 and elevation p 0.097 → 0.085. A 30-draw p has a Monte Carlo sd of about 0.07 at p ≈ 0.2, so the azimuth change is within about two of those.

## Concerns and anomalies

- **In the closest-neighbour bin, the angle model is worse than climatology on azimuth:** 0.0709° against 0.0653° (no slip 0.1123°). This bin (`nn_norm_range_sep` around 2.3, 886 rows) is where slips concentrate. The slip model halves no slip's gap there but does not close it. On elevation in the same bin, the angle model does well (0.0125° against 0.0282° for no slip).
- **On elevation, the angle model is worse than no slip in 3 of 8 `rx_elevation_deg` bins:** 0.0186° against 0.0108° around 27.6°, 0.0084° against 0.0070° around 40.3°, and 0.0240° against 0.0100° in the highest bin, around 54.1°. In those bins it adds v-slips where ISAC has fewer. This is the likely source of the elevation rejection. The slices have no CI, so this is a direction to check, not a finding.
- **The CIs of the angle model and no slip overlap on both axes.** The ordering rests on the point estimates and the shared resamples. A paired bootstrap of the W1 difference would settle it.
- **The working tree had uncommitted changes** (commit `9ea1730`, dirty).

## Next steps

1. **Update Table VI** with this run: azimuth 0.0223 / 0.135, 0.0135 / 0.005, **0.0060** / 0.720; elevation 0.0155 / 0.085, 0.0127 / 0.005, **0.0093** / 0.015. Change the caption from 30 to 199 draws.
2. **Check the v-slip rate by elevation.** Compare the angle model's mean `p_v` with ISAC's observed v-slip rate in the `rx_elevation_deg` bins above 25°. If the model over-predicts there, the slip model may need elevation as an input.
3. **Add a paired bootstrap of W1(angle model) − W1(no slip)** to `score_models`, so the improvement over no slip has its own CI.
