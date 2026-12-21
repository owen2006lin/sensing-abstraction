---
run_id: 2026-12-20_180202_9ea1730-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-20T18:03:59
reviewed: 2026-12-20T18:11:46
---

# Analysis

## Summary

Adding slips brings the angle error closer to ISAC's than quantization alone on both axes:
- **azimuth:** W1 0.005895° against 0.01355° for no slip, 56% lower
- **elevation:** W1 0.009133° against 0.01269°, 28% lower

All of these are well under 1% of a 1.79° grid cell. On azimuth the angle model is consistent with its own sampling noise (null p = 0.7419). On elevation its p is at the floor (0.0323), with the real score just above the largest of the 30 null scores. The slices suggest the model puts v slips at far separations and high elevations, where ISAC has fewer.

## Against expectation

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

## Effect size vs significance

- **Scale.** All six W1 values are between 0.0059° and 0.0217°. A grid cell is about 1.79° at boresight, and a single slip moves the error by about that much. Even climatology's azimuth W1 is about 1.2% of a cell. For the 3D position error these angle mismatches are tiny. What matters is which model has the right shape, not whether any of them is "far off".
- **No slip, p = 0.0323 on both axes.** This is the floor by construction: its 30 columns are identical (largest column difference 0°, computed notes). It carries no information. Its W1 is the effect size.
- **Angle model, azimuth, p = 0.7419.** This is not at the floor. The leftover 0.0059° is the size of the mismatch between the model's own draws.
- **Angle model, elevation, p = 0.0323.** This is at the floor of a coarse test (1/31): the real score is above all 30 null scores, but only just (0.0096 against about 0.009). With 30 draws, this is weak evidence. A rerun with different draws could plausibly give p of 0.06–0.1. The effect behind it, 0.0091°, is about 0.5% of a cell. It is real enough to look into (see the slices below), but it would not change a decision about using the model.
- **Climatology, p = 0.2903 (azimuth) and 0.09677 (elevation).** Not rejecting climatology shows what the pooled null cannot see: a model with the right marginal and no feature dependence passes it. The p-value here is not evidence that climatology is good.
- **CIs overlap, but the comparison is paired.** The angle model's and no slip's CIs overlap on both axes. They use the same scene resamples, though, so the overlap understates how sure the ordering is. No paired difference CI was computed.

## Change since last run

This is the first recorded run of this test, so there is no change table.

The paper's earlier, unrecorded value for the angle model on azimuth was 0.0059 [0.0060, 0.0132] (from the user's notes). This run gives 0.005895 [0.0055, 0.01372]:
- The point estimate is the same to two significant figures.
- The CI differs, and the point estimate now lies inside it, just: 0.0004 above the lower end and 0.0078 below the upper end.
- Nothing records how the earlier run was set up, such as its draw order, bootstrap seed or resample count. So the cause of the different CI cannot be determined, and the earlier CI cannot be called nondeterminism.

## Concerns and anomalies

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

## Next steps

1. **Add a paired difference CI.** Compute W1(angle model) − W1(no slip) per axis on the same scene resamples in `scene_bootstrap`. This tells whether the 28% elevation gain is resolved. Also switch `score_models` to a basic (pivotal) interval, or record the bootstrap mean next to the percentile bounds. This also affects `range_w1` and `position_error/w1_crps`.
2. **Rerun with more draws.** Use `N_DRAWS = 199` (p floor 0.005, the same as `position_error/w1_crps`) to see whether the elevation p = 0.0323 holds up or was the coarse floor. Draws are cheap. The 1000 bootstrap resamples of a 270k-draw pool dominate the run time.
3. **Check the slip classifier's calibration on the test side.** Compare the mean predicted `p_v` and `p_u` against the observed `slip_v` and `slip_u` rate in the 8 bins of `nn_norm_range_sep` and `rx_elevation_deg`. That shows whether the slice pattern above is an over-predicted slip rate at far separations or high elevations, or a wrong slip size.
4. **Update the context template.** Change step 7 of How and the last caveat in `src/evaluation/contexts/position_error/angle_w1.md` now that the script saves a record, and send it for sign-off again.
5. **Update the paper's angle table.** Use this run's CIs, or the pivotal ones from step 1. Change the elevation claim to "W1 0.0091° (95% CI 0.0056–0.0142)" rather than "under 0.01°".
