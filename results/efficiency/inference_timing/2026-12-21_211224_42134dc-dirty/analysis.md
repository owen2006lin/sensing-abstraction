---
run_id: 2026-12-21_211224_42134dc-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-21T21:16:50
reviewed: 2026-12-21T22:40:06
---

# Analysis

## Summary

On this machine (Intel Core Ultra 5 225H, WSL2), the retrained abstraction processes the 4,567 test drops in 0.336–0.340 s, which is (7.35–7.45) × 10⁻⁵ s per drop. Error generation is 72–73% of that. The three invocations agree to within 1.4%. That is about 20% faster than the earlier timing on the same machine (0.419–0.433 s), and the gain is all in the error stage. A direct check outside the record puts it on the fixed far+ path: the old model's legacy rule recomputed four quantiles of the far+ pool for every far+ target. Against the paper's reference runtime of 36.217–68.767 s per drop, the per-drop time gives a speedup of 4.9 × 10⁵ to 9.4 × 10⁵. But the paper's Table VII numbers and its stated hardware (i7-8700K) are not from this machine, so the paper has to say which hardware each number comes from.

## Against expectation

From `tables/invocations.csv` (ranges across the three invocation means):

| stage | this run | earlier timing (same machine, previous models) | paper Table VII |
|---|---|---|---|
| features | 0.0380–0.0408 s | 0.038–0.041 s | 0.102–0.110 s |
| detection | 0.0533–0.0538 s | 0.052–0.054 s | 0.107–0.117 s |
| error | 0.2416–0.2486 s | 0.327–0.342 s | 0.682–0.739 s |
| total | 0.3356–0.3404 s | 0.419–0.433 s | 0.892–0.966 s |
| per drop | (7.349–7.453) × 10⁻⁵ s | (0.918–0.947) × 10⁻⁴ s | (1.95–2.12) × 10⁻⁴ s |
| model load (excluded) | 0.0195–0.0264 s | 0.019–0.020 s | 0.035 s |

- **Totals within about 10% of the earlier 0.42–0.43 s.** Not met: the totals are 20% lower. Features and detection match the earlier timing to within a millisecond. The whole difference is in the error stage, 0.327–0.342 → 0.242–0.249 s.
  - **Cause.** I timed `FullPositionModel.sample` for the old model (`git show HEAD:models/position_model.joblib`) and the retrained one on the same 9,011 test rows, outside this record. Over 10 calls each, the means were 0.307 s against 0.239 s. The old model has no stored far+ breaks, so it samples far+ through `legacy_far_plus_quintile`, which computes four polars quantiles of the pool for every far+ target. The retrained model looks the breaks up. The context had guessed this path was cheap. It isn't: it accounts for about 0.07 s per run, nearly all of the gap.
  - The regime classifier's smaller tree count (481 rounds in total, against 507) can only explain a few percent.
- **Error generation dominates, at about three quarters.** Confirmed: 72.0–73.0% of the mean total (computed note), against "approximately three quarters" in the paper.
- **Invocations agree to within a few percent.** Confirmed. The invocation means span 0.3356–0.3404 s (1.4%). Within an invocation, runs range from 0.3185 to 0.3552 s. The first timed run of each invocation is not consistently slower (0.344, 0.336 and 0.349 s, against a mean of 0.338 s for the other runs), so one warmup is enough.
- **Speedup.** With the paper's reference runtime (36.217–68.767 s per drop), the per-drop time gives 36.217 / 7.453 × 10⁻⁵ ≈ 4.9 × 10⁵ to 68.767 / 7.349 × 10⁻⁵ ≈ 9.4 × 10⁵. That is "more than five orders of magnitude", as the abstract says. It is about 2.7 times the paper's 1.7 × 10⁵ to 3.5 × 10⁵. But it mixes this machine's abstraction timing with a reference runtime from elsewhere (see Concerns).
- **What would be a problem: a total several times the earlier timing, or error generation no longer dominating.** Neither happened.

## Effect size vs significance

There is no test and no p-value. The spread across invocations (1.4% of the total) and within them (about ±5%) is small next to every difference discussed here. The 20% gain over the earlier timing, and the factor of 2.7 against the paper, are both far outside that spread.

## Change since last run

There is no previous record of this test; this is the first. The earlier timing on this machine (2026-12-21, a plain script run, not a record) used the previous models and the legacy far+ path. The comparison is in Against expectation.

## Concerns and anomalies

- **The paper's hardware statement doesn't match this machine.** `spec.json` records an Intel Core Ultra 5 225H with 8 logical cores and 12.3 GB RAM. The paper says the timings came from an Intel Core i7-8700K (six cores, twelve threads) with 8.3 GB RAM under WSL2. Either Table VII keeps its numbers and its hardware statement, and this record isn't its source. Or Table VII takes this run's numbers, and the hardware sentence must change to the Core Ultra 5 225H. The two can't be mixed.
- **The speedup compares two machines.** The reference processor's 36.217–68.767 s per drop isn't measured here. If it was measured on the i7-8700K, a speedup computed from this run's abstraction time overstates the gain by however much faster this machine is. To keep the speedup like for like, either rerun this test on the reference processor's machine or time the reference processor here.
- **The paper's timing very likely includes the legacy far+ cost.** Every position model before this retrain sampled far+ through the legacy rule, which costs about 0.07 s per batch on this machine. This record can't confirm which model the paper's numbers came from. With the fixed model the error stage is cheaper on any hardware.
- **Batched, not per-drop.** As the context says, the per-drop time is an average over one batch of 4,567 drops. A simulator calling the abstraction one drop at a time would pay per-call overhead on every drop. The paper already says this.
- **Run from a working tree with uncommitted changes,** only retrained models, manifests, record pointers and `README.md`. The code is commit `42134dc`.

## Next steps

1. **Decide which machine Table VII reports**, then make the numbers and the hardware sentence agree. If this machine: features 0.038–0.041 s, detection 0.053–0.054 s, error generation 0.242–0.249 s, total 0.336–0.340 s, per drop (7.35–7.45) × 10⁻⁵ s, model load 0.020–0.026 s, CPU Intel Core Ultra 5 225H with 12.3 GB RAM. In the text, "approximately 0.2 ms per drop" becomes about 0.07 ms, and "0.892–0.966 s" becomes 0.336–0.340 s.
2. **Make the speedup like for like.** Time the reference processor on the same machine as the abstraction (or rerun this test on the i7-8700K), then recompute the speedup. With the paper's reference runtime and this run, it would be 4.9 × 10⁵ to 9.4 × 10⁵.
3. **Correct the context's expectation** about the far+ path's cost before the next timing run: the legacy path was a measurable part of the error stage, not negligible.

## Review notes

_Reviewer notes go here._
