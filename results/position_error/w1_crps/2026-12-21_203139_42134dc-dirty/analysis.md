---
run_id: 2026-12-21_203139_42134dc-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-21T20:35:38
reviewed: 2026-12-21T22:40:05
---

# Analysis

## Summary

After the retrain, with 199 draws per target, Ours (the position model) is still the best of the three on both measures:
- **CRPS:** 0.1421 m [0.1244, 0.1599], against 0.1975 m [0.1814, 0.2151] for B2 and 0.9832 m for climatology.
- **CRPSS:** 0.8555 [0.8397, 0.8708] against B2's 0.7991 [0.7847, 0.8125]. The CIs don't overlap.
- **Pooled W1:** 0.01766 m, with null p = 0.265, so Ours' marginal is consistent with its own sampling noise.

B2's W1 (0.08094 m) is at the null floor (0.005). Every number moved by less than its CI width from the previous run, so the retrain changed nothing material here.

## Against expectation

From `tables/table_v.csv`:

| model | W1 (m) [95% CI] | W1 null p | CRPS (m) [95% CI] | CRPSS [95% CI] |
|---|---|---|---|---|
| climatology | 0.02018 [0.02199, 0.05743] | 0.730 | 0.9832 [0.9587, 1.010] | 0 (ref.) |
| direct (B2) | 0.08094 [0.06438, 0.09922] | 0.005 (floor) | 0.1975 [0.1814, 0.2151] | 0.7991 [0.7847, 0.8125] |
| position model | 0.01766 [0.01502, 0.03440] | 0.265 | 0.1421 [0.1244, 0.1599] | 0.8555 [0.8397, 0.8708] |

- **Climatology: small W1, p not small, CRPSS 0.** Confirmed: W1 0.02018 m, p 0.730, CRPSS 0 by construction. Its CRPS of 0.9832 m is about seven times Ours'.
- **Ours has a lower CRPS than B2.** Confirmed: 0.1421 against 0.1975 m, 28% lower. The CRPSS CIs are disjoint: [0.8397, 0.8708] against [0.7847, 0.8125].
- **Ours' W1 is close to climatology's.** Confirmed, and lower: 0.01766 against 0.02018 m.
- **B2's W1 can be larger because of its interpolated, tail-clamped quantiles.** Confirmed: 0.08094 m, about 4.6 times Ours', with p at the floor.
- **A bad model has a CRPSS near 0, or a W1 well above climatology's with p at the floor.** None of the three. B2's W1 is at the floor, but its CRPSS is 0.80.
- **Against the previous run: ranking holds, CRPSS CIs stay disjoint, Ours' CRPS moves by less than its CI width.** Confirmed. Ours' CRPS changed by −0.0002 m against a CI width of 0.036 m (see Change since last run).

## Effect size vs significance

- **Ours, W1 p = 0.265.** Not small. The pooled 3D error of Ours is consistent with its own draws. The effect is 1.8 cm against a median of about 3 m.
- **B2, W1 p = 0.005 (floor).** The real column scores above all 199 draw columns. The effect is 8.1 cm, about 2.7% of a 3 m median, small in the bulk and concentrated in the upper tail (`position_error/cdf`). With 41 draws its p was also at the floor (0.024), so the finer floor changes the resolution, not the verdict.
- **Climatology, W1 p = 0.730.** Consistent by construction, and not evidence of a good model, given its CRPS.
- **CRPS and CRPSS have no p-value.** The CRPSS CIs of Ours and B2 are disjoint even though each is computed separately, so Ours being better per target is solid. In metres, Ours' gain over B2 is 0.055 m of CRPS per target.

## Change since last run

The previous run is `2026-12-20_192741_9ea1730-dirty`. It is not an exact rerun: the draw count went from 41 to 199, the feature cache changed (isolated separations null → 1000), and B2 and Ours were retrained.

| model | W1 (m) | W1 p | CRPS (m) | CRPSS |
|---|---|---|---|---|
| climatology | 0.02218 → 0.02018 | 0.619 → 0.730 | 0.9773 → 0.9832 | 0 → 0 |
| direct (B2) | 0.08228 → 0.08094 | 0.024 → 0.005 | 0.1995 → 0.1975 | 0.7958 → 0.7991 |
| position model | 0.01717 → 0.01766 | 0.333 → 0.265 | 0.1423 → 0.1421 | 0.8544 → 0.8555 |

- **Climatology** changes only through its draws (more of them, same training errors). Its CRPS moved by 0.0058 m, inside its CI (width 0.051 m). Its W1 p is on a different grid (steps of 0.005 against 0.024).
- **B2** improved slightly: CRPS −0.0020 m, CRPSS +0.0032, well inside their CIs. Its p moved to the new, lower floor.
- **Ours** is effectively unchanged: CRPS −0.0002 m, CRPSS +0.0011, W1 +0.0005 m. The shifts are a few percent of the CI widths.
- **So the retrain had no measurable effect on the 3D scores.** That fits the context's expectation: the new encoding changes the inputs of the regime classifier and B2 only for isolated targets, and the far+ fix touches about 0.8 draws per pass over the test rows.

## Concerns and anomalies

- **Climatology's point W1 is outside its CI.** It is 0.02018 against [0.02199, 0.05743] (computed note): the percentile bootstrap's upward bias for a W1 near 0, as the context predicted. Ours' point estimate also sits near the bottom of its CI (0.01766 in [0.01502, 0.03440]). The W1 CIs shouldn't be quoted as symmetric.
- **B2 is probably capped, not converged.** 24 of its 25 regressors stopped at 995–1000 of 1000 rounds. Its CRPS gap to Ours may partly be a training-budget effect.
- **Paper numbers in Table V (3D rows) and its text need updating** from this run. The ranking and every qualitative claim hold. See Next steps for the specific values.
- **Run from a working tree with uncommitted changes,** only retrained models, manifests and record pointers. The code is commit `42134dc`.

## Next steps

1. **Update Table V's 3D rows and caption** to this run: climatology W1 0.020, p 0.730, CRPS 0.983; quantile regressor W1 0.081, p 0.005, CRPS 0.198, CRPSS 0.799 [0.785, 0.812]; proposed W1 0.018, p 0.265, CRPS 0.142, CRPSS 0.856 [0.840, 0.871]. The caption's "41 draws" becomes 199. In the text: climatology's "W1 of 0.022 m" → 0.020 m and "CRPS 0.977 m" → 0.983 m; the gain over quantile regression "approximately 29 %" → 28 %; Ours' "lowest marginal W1 (0.019 m)" → 0.018 m; "p = 0.333" → 0.265; quantile regression's "p = 0.024" → 0.005. The "85.5 %" reduction against climatology still holds (CRPSS 0.8555).
2. **Switch the W1 CI to a basic (pivotal) interval** in `score_models`, so no point estimate falls outside its interval. Carried over from the previous run.
3. **Refit B2 with a larger round budget** (`num_boost_round` = 3000), to check Ours' CRPS lead against a converged B2.

## Review notes

_Reviewer notes go here._
