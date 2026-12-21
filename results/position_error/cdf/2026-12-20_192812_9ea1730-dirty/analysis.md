---
run_id: 2026-12-20_192812_9ea1730-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-20T19:33:38
reviewed: 2026-12-20T20:01:19
---

# Analysis

## Summary

Ours' (the position model's) 3D error percentiles match ISAC's within 1.5 cm from the 50th to the 95th percentile:
- ISAC: 2.964, 3.693, 5.279 and 6.159 m
- Ours: +0.0014, +0.0032, +0.0061 and +0.0148 m

At the 99th percentile, Ours is 0.66 m (6.2%) below ISAC's 10.60 m. Climatology misses by the same amount (−0.65 m), so this gap matches the difference between the training and test tails, not a failure specific to Ours. The quantile regressor's tail is clearly short: −0.245 m at the 95th percentile and −2.36 m (−22%) at the 99th.

## Against expectation

- **Climatology's percentiles match ISAC by construction.** Confirmed up to the 95th percentile: −0.0075, +0.0316, −0.0048 and −0.045 m. At the 99th it is −0.647 m. Climatology resamples training errors, so its tail follows the training side's 99th percentile (9.85 m), not the test side's (10.60 m).
- **Ours is within a few tenths of a metre up to the 95th percentile.** Confirmed, and much closer than that: at most 0.0148 m.
- **A 99th-percentile gap for Ours points to the tail regimes.** The gap exists (−0.660 m), but it is nearly identical to climatology's (−0.647 m). Ours was fit on training data, whose 99th percentile is 9.85 m, against 10.60 m on the test side. A model that matches the training tail exactly is expected to fall about 0.65 m short here. So the data do not point to a tail-regime failure in Ours. They point to the held-out set having a heavier tail.
- **B2's 99th percentile is the most likely to fall short.** Confirmed, and by a large margin: −2.362 m (−22.3%), with −0.098 m at the 90th and −0.245 m at the 95th. This is the expected result of clamping each target's quantiles at 0.5% and 99.5% and interpolating between them. It is consistent with B2's W1 being at the null floor in `position_error/w1_crps`.
- **A bad model is off in the bulk, or misses the 99th percentile by a metre or more.** B2 misses the 99th by 2.4 m. Neither Ours nor climatology is off in the bulk.

## Effect size vs significance

There is no test statistic here. Effect sizes are the percentile differences.
- Up to the 95th percentile, Ours' differences (≤ 1.5 cm) are far below anything that matters for a 3D error of 3–6 m.
- At the 99th percentile, ISAC's value rests on about 90 targets, correlated within scenes, and has no CI. The shared −0.65 m gap of Ours and climatology could be partly sampling noise in ISAC's 99th percentile. But training and test differ in the same direction (9.85 against 10.60 m), so a real shift between training and test in the tail is the more likely reading.
- B2's −2.36 m is too large to be noise.

## Change since last run

This is the first recorded run of `cdf`, so there is no change table. Before conversion, `scripts/cdf.py` wrote to `results/position/`. Those files came from an unrecorded earlier run and are not comparable as records.

## Concerns and anomalies

- **ISAC's test tail is heavier than its training tail** (99th percentile 10.60 against 9.85 m). Any model trained on the training side inherits the shorter tail. This should be stated wherever the 99th percentile is quoted, so that Ours' −0.66 m is not read as a model fault.
- **No CI on ISAC's percentiles.** Above the 95th percentile, the comparison is only as good as about 90–450 real targets allow.
- **The draws differ from the other position tests:** 50 here against 41 in `w1_crps`, `slices` and `c2st`. Small inconsistencies between this table and anything derived from those draws are expected.
- **The working tree had uncommitted changes** (commit `9ea1730`, dirty).

## Next steps

1. **Add a scene-bootstrap CI to ISAC's percentiles** in `percentile_table`, resampling whole scenes the same way as `scene_bootstrap`. This tells whether the shared −0.65 m gap at the 99th percentile is outside ISAC's own sampling noise.
2. **Check the shift in the tail between training and test** directly. Compare which scenarios supply the test side's errors above 9.85 m against the training side's (`scenario_id` counts above the training 99th percentile). The split has only 5 scenarios, so one scenario with a heavier tail can produce this.
3. **Use the PDF figures in `results/position_error/`** (`cdf_3d_error_model.pdf`, `cdf_3d_error_all.pdf`) for the paper. They are from this run. The older copies in `results/position/` are not.
