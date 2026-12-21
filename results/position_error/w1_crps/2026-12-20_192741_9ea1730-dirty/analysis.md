---
run_id: 2026-12-20_192741_9ea1730-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-20T19:33:37
reviewed: 2026-12-20T20:01:14
---

# Analysis

## Summary

Ours (the position model) is the best of the three on both measures:
- **CRPS:** 0.1423 m [0.1245, 0.1602], against 0.1995 m [0.1834, 0.2167] for B2 and 0.9773 m for climatology.
- **CRPSS:** 0.8544 [0.8380, 0.8699] against B2's 0.7958 [0.7814, 0.8093]. The two CIs do not overlap.
- **Pooled W1:** 0.01717 m, about 0.6% of ISAC's 2.96 m median, with null p = 0.3333. So its marginal is consistent with its own sampling noise.

B2's W1 (0.08228 m) is at the null floor, which fits its cut-off upper tail.

## Against expectation

- **Climatology has a small W1, a p that isn't small, and a CRPSS of 0.** Confirmed: W1 0.02218 m, p = 0.619, CRPSS 0 by construction. Its CRPS of 0.9773 m is about seven times Ours'. Matching the marginal says nothing about the per-target fit.
- **Ours has a lower CRPS than B2.** Confirmed: 0.1423 against 0.1995 m, 29% lower. The CRPSS CIs are disjoint: [0.8380, 0.8699] against [0.7814, 0.8093].
- **Ours' W1 is close to climatology's.** Confirmed, and it is in fact lower: 0.01717 against 0.02218 m. The context allowed for climatology having the smallest W1, but it doesn't here.
- **B2's W1 can be larger because of its interpolated, tail-clamped quantiles.** Confirmed. W1 is 0.08228 m [0.06568, 0.1011], with p at the floor (0.0238). `position_error/cdf` shows where the gap comes from: B2's pooled 99th percentile is 2.36 m below ISAC's.
- **A bad model has a CRPSS near 0, or a W1 well above climatology's with p at the floor.** None of the three. B2's W1 is at the floor, but its CRPSS is 0.80.

## Effect size vs significance

- **Ours, W1 p = 0.3333.** This is not small. Ours' pooled 3D error is consistent with its own sampling noise. The effect is 1.7 cm, against a 2.96 m median.
- **B2, W1 p = 0.0238 (floor).** The real score is above all 41 draw scores. The effect is 8.2 cm, about 2.8% of the median. It is small in the bulk, and concentrated in the upper tail (`position_error/cdf`).
- **Climatology, W1 p = 0.619.** It is consistent by construction, and is not evidence of a good model: its CRPS is the worst by far.
- **CRPS and CRPSS have no p-value.** Their CIs decide the ordering. Ours' and B2's CRPSS CIs are disjoint even unpaired, so Ours being better per target is solid. In metres, the gain over B2 is 0.057 m of CRPS per target.

## Change since last run

This is the first recorded run of `w1_crps`, so there is no change table. The same code path with the same seeds and 41 draws produced identical numbers in the earlier unrecorded output (`results/position_error/scores.csv`, written during the B = 20 c2st run). That points to the W1, CRPS and bootstrap being deterministic on this machine.

## Concerns and anomalies

- **Climatology's point W1 is outside its CI.** It is 0.02218 against [0.02285, 0.05749] (computed note). This is the percentile bootstrap's upward bias for a W1 near 0, as the context predicted. Ours' point estimate also sits near the bottom of its CI: 0.01717 in [0.01527, 0.03369]. The W1 CIs therefore overstate the upper uncertainty and should not be quoted as symmetric. A basic (pivotal) interval in `score_models` would fix this for all of the position tests.
- **B2 is probably capped, not converged.** 21 of its 25 regressors ran to between 997 and 1000 of 1000 rounds. Its CRPS gap to Ours may partly be a training-budget effect.
- **ISAC's test tail is heavier than its training tail.** ISAC's test 99th percentile is 10.60 m against 9.85 m on the training side (`position_error/cdf`). Climatology and Ours, both built from training data, sit about 0.65 m low there. This affects W1 slightly for both, and is a train/test shift, not a model error.
- **The working tree had uncommitted changes** (commit `9ea1730`, dirty).

## Next steps

1. **Switch the W1 CI to a basic (pivotal) interval** (2θ̂ − q_hi to 2θ̂ − q_lo) in `score_models`, or report the bootstrap mean next to the bounds. Then rerun `w1_crps`, `range_w1` and `angle_w1`, so that no point estimate falls outside its interval.
2. **Add a paired CRPS difference CI**, Ours − B2 on the same scene resamples. The CRPSS CIs are already disjoint, but a paired interval is the right number to quote for "Ours is better by X m".
3. **Refit B2 with a larger round budget** (`num_boost_round` = 3000) and rerun, to check that Ours' CRPS lead holds against a converged B2.
4. **Use this run for Table V.** It has 41 draws and a W1 null floor of 0.0238, which matches the paper's note. Report W1 with its p, and CRPS and CRPSS with their CIs.
