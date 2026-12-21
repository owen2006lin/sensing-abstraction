---
run_id: 2026-12-20_192745_9ea1730-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-20T19:33:38
reviewed: 2026-12-20T20:01:15
---

# Analysis

## Summary

Across all 32 bins (4 features × 8 bins):
- **Ours has the lowest CRPS in every bin.**
- **Ours has the lowest W1 in 30 of 32.** B2 is lower in the other two, by at most 0.012 m.

Climatology is worst everywhere. Its W1 per bin is 0.067–1.46 m, against a pooled 0.022 m, which confirms that its pooled match comes from errors in opposite directions cancelling. Ours' weakest bins are:
- the lowest elevation bin (2.8°): W1 0.2042 m, CRPS 0.3422 m
- the closest-neighbour bin: W1 0.155 m, CRPS 0.6152 m

Every model is worst in both of those bins.

## Against expectation

- **Climatology's CRPS is worst in every bin.** Confirmed: 0.81–1.35 m, against at most 0.65 m for the others.
- **Climatology is furthest off in the outer `bistatic_range_m` bins.** Confirmed. Its W1 is 1.4551 m in the shortest-range bin (mean 183 m) and 1.0715 m in the longest (639 m), against 0.21–0.42 m in the middle bins. It is U-shaped, as expected for a model that ignores range.
- **Ours has the lowest CRPS in most bins.** Confirmed, in all 32 (computed notes).
- **Ours' W1 has no strong trend against any feature.** Mostly confirmed.
  - Against `bistatic_range_m`, it is 0.030–0.087 m with no monotone trend. The highest bin is around 296 m (0.0868).
  - Against `az_off_boresight`, it is 0.027–0.096 m, highest in the +27.6° bin (0.0963 m; B2 0.1543 m in the same bin).
- **The highest elevation bin is the weakest for Ours.** Not confirmed.
  - The weakest is the **lowest** elevation bin (mean 2.8°): Ours W1 0.2042 m and CRPS 0.3422 m. That is about four times its next-worst elevation bin.
  - Every model is worst there: B2 0.2313 m and climatology 0.5629 m W1.
  - The highest bin (54.1°) is second-worst for Ours (W1 0.0635 m), which fits the angle errors at high elevation found in `position_error/angle_w1`. The low-elevation problem is a separate effect that the context did not anticipate.
- **Ours tracks ISAC in the closest-separation bin.** Only partly.
  - In the closest `nn_norm_range_sep` bin (mean 2.3), Ours has W1 0.155 m and CRPS 0.6152 m. That is better than B2 (0.3026 / 0.6524) and climatology (0.4924 / 1.2579).
  - But it is about three times Ours' W1 in the other separation bins. Close-neighbour targets are where the range regimes matter most, and the gap is largest there.
- **B2 is close to Ours in the middle bins.** Partly. Its CRPS is 20–80% higher than Ours' in most bins. The two bins where B2 has the lower W1 (elevation 33.2°: 0.0459 against 0.0575 m; separation 45.3: 0.0453 against 0.0495 m) differ by about a centimetre, which is within slice noise.

## Effect size vs significance

There are no p-values in this test. Effect sizes are W1 and CRPS in metres, compared within a bin.
- Ours' CRPS lead over B2 is consistent in direction across all 32 bins, which is more convincing than any single bin.
- The two B2 W1 wins are about 1 cm and are not meaningful on their own.
- The two weak regions for Ours (low elevation and closest separation) stand out by a factor of 3–4 over its other bins. For every model, that is far beyond what bin-to-bin noise of about 1,100 rows would produce.

## Change since last run

This is the first recorded run of `slices`, so there is no change table. The earlier loose slice CSVs (`results/position_error/slices_*.csv`, written during the B = 20 c2st run) came from the same draws and code path, and were not recorded.

## Concerns and anomalies

- **Low-elevation targets are the weakest region for every model.** The 2.8° bin has W1 0.20–0.56 m for all three. Whether Ours' gap there comes from the range or the angle part is not visible here. The range slices in `position_error/range_w1` don't include elevation, and the angle slices in `angle_w1` do not show the lowest elevation bin as the worst angle bin.
- **The separation slices exclude the 1,927 targets with no neighbour.** These include those affected by the isolated far+ path, so that issue cannot show up here.
- **No CI and no null.** The single-bin comparisons are descriptive.
- **The working tree had uncommitted changes** (commit `9ea1730`, dirty).

## Next steps

1. **Separate the low-elevation gap into range and angle.** For the 1,127 targets in the lowest elevation bin, compare Ours' range-error and az/el-error draws against ISAC's components, using the same W1 per bin. Add `rx_elevation_deg` to `SLICE_FEATURES` in `range_tests.py`. This shows which part of the model fails there.
2. **Slice the closest-separation bin by regime.** In the closest-neighbour bin, compare the share of each range regime in Ours' draws with the share in ISAC's errors (`label_regime`). This shows whether the regime classifier under-predicts sideband or far errors at short separation.
3. **Add a slice for targets with no neighbour.** Add a bin for null `nn_norm_range_sep` to the separation slice. That makes the isolated far+ issue measurable.
