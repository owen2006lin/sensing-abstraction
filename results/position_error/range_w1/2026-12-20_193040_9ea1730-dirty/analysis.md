---
run_id: 2026-12-20_193040_9ea1730-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-20T19:33:38
reviewed: 2026-12-20T20:01:21
---

# Analysis

## Summary

- **The range model is best per target.** CRPS 0.2899 m [0.2776, 0.3027] against 0.3790 m for climatology, so CRPSS 0.2351 [0.2046, 0.2649].
- **The Gaussian does worse than climatology:** CRPSS −0.3354 [−0.3651, −0.3090], W1 0.7720 m.
- **The range model's pooled W1** is 0.02527 m, with null p = 0.0323 at the floor. That is a small but detectable marginal mismatch, slightly larger than climatology's 0.01609 m.
- **The gain comes from the regime classifier, and is concentrated where non-bulk errors are common.**
  - In the closest-neighbour bin it cuts CRPS by 25% (0.6068 against 0.8076 m).
  - In the shortest-range bin it cuts CRPS by 32%.
  - In the longest-range bin it barely beats climatology (0.2290 against 0.2306 m).

## Against expectation

- **The Gaussian has a W1 clearly above the others, p at the floor and a CRPSS below 0.** Confirmed.
  - W1 0.7720 m [0.7563, 0.7893], p = 0.0323 (floor), CRPSS −0.3354.
  - A single normal with sd 1.33 m cannot follow an error that is 95.9% inside a 1.34 m-wide bulk band, with sparse far tails.
- **Climatology has a small W1, a p that isn't small, and a CRPSS of 0.** Confirmed: W1 0.01609 m, p = 0.7097.
- **The range model's W1 is close to climatology's.** Partly. It is 0.02527 m against 0.01609 m: both under 3 cm, against a bulk band 1.34 m wide. But the range model's p is at the floor (0.0323), while climatology's is 0.7097. So the range model's pooled marginal differs from ISAC's by more than its own draws differ from each other, even though the gap is small in metres.
- **The range model's CRPSS is positive but modest.** Confirmed: 0.2351 [0.2046, 0.2649], clear of 0. Per target, it is about 23% better than ignoring the features.
- **The closest-separation bin has the most non-bulk errors, and the range model's advantage is largest there.** Confirmed.
  - In the closest `nn_norm_range_sep` bin (mean 2.3), all models have their highest CRPS. The range model is at 0.6068 m against 0.8076 m for climatology.
  - Its W1 is 0.1032 m against 0.4797 m. Its CRPS gain in the other separation bins is 17–32%.
- **No strong trend against `bistatic_range_m`.** Not quite.
  - Climatology's W1 is U-shaped: 0.1252 and 0.174 m in the two shortest-range bins, 0.1359 and 0.1952 m in the two longest, and 0.04–0.06 m in between. So the error distribution does change with range, through the regime mix more than through the weak bulk slope.
  - The range model follows it (W1 0.029–0.094 m).
  - Its CRPS gain over climatology shrinks with range: 32% at 183 m, about 0–1% at 639 m (0.2290 against 0.2306).

## Effect size vs significance

- **Range model, W1 p = 0.0323 (floor).** The real score is above all 30 draw scores, but the effect is 2.5 cm of W1, against ISAC's median range error of 0.17 m and a bulk band 1.34 m wide. It is real but small. The CRPS result, a 23% gain with a CI clear of 0, is the one that matters for using the model.
- **Gaussian, p = 0.0323 (floor).** The effect is 0.77 m of W1, which is large.
- **Climatology, p = 0.7097.** Consistent with the null by construction.
- **CRPSS CIs.** The range model's [0.2046, 0.2649] and the Gaussian's [−0.3651, −0.3090] are both well clear of 0 and of each other. The ordering is solid.

## Change since last run

This is the first recorded run of `range_w1`, so there is no change table.

## Concerns and anomalies

- **Climatology's point W1 is outside its CI** (0.01609 against [0.01625, 0.04049], computed note). This is the percentile bootstrap's upward bias, as in `w1_crps` and `angle_w1`. The range model's point estimate also sits near the bottom of its CI: 0.02527 in [0.01921, 0.04297].
- **The range model's marginal is rejected, slightly.** The sources the context lists could each contribute:
  - bulk draws not clipped to the bulk band
  - near draws pushed up to 0.03 m into the bulk band
  - isolated far+ targets drawing from the closest-neighbour pool
  - the test side's slightly higher far+ share (2.51% against 2.34% on the training side, `spec.json`)

  This run does not separate them.
- **At long range, the range model adds almost nothing over climatology** (CRPS 0.2290 against 0.2306 m in the 639 m bin). Either the regime classifier has little signal there, or the bulk spread dominates. Worth knowing before claiming the model helps uniformly.
- **The separation slices drop the 1,927 targets with no neighbour.** The isolated far+ issue is in the pooled scores, but not in any slice.
- **The working tree had uncommitted changes** (commit `9ea1730`, dirty).

## Next steps

1. **Compare the regime mix.** Record the share of each regime in the range model's sampled regimes alongside the ISAC test shares from `spec.json` (bulk 95.9%, far+ 2.51%, sideband+ 0.64%, sideband− 0.44%, near 0.41%, far− 0.04%). Do it pooled, and per bistatic-range and separation bin. This locates the marginal mismatch behind the W1 rejection, and explains the lack of gain at long range.
2. **Fix the isolated far+ path, then rerun.** In `NonBulkModel.sample`, treat a null separation as quintile 5, then rerun `range_w1` with the same seeds. If W1 drops and its p leaves the floor, that was the cause. Add a bin for targets with no neighbour so the effect is measured directly.
3. **Clip the bulk draws to [−0.52, 0.82]** as a variant, and compare W1. This is a quick check on whether unclipped bulk draws contribute to the marginal gap.
4. **Use this run for Table IV.** It has 30 draws and a W1 null floor of 0.0323, which matches the paper's note. Report CRPS and CRPSS with their CIs as the main result, and W1 with the caveat about the percentile CI.
