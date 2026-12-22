---
run_id: 2026-12-21_204901_42134dc-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-21T20:53:37
reviewed: 2026-12-21T22:40:05
---

# Analysis

## Summary

- **The range model is best per target.** CRPS 0.2892 m [0.2773, 0.3022] against 0.3795 m for climatology, so CRPSS 0.2380 [0.2074, 0.2666]. The previous run gave 0.2351 [0.2046, 0.2649], so the retrain changed this by less than a tenth of the CI width.
- **The Gaussian is worse than climatology:** CRPSS −0.3342 [−0.3635, −0.3082], W1 0.7724 m, p at the floor (0.005).
- **The range model's pooled W1** is 0.02410 m with null p = 0.065. With 199 draws the p is just above 0.05: a small marginal mismatch, about the size the context expected ("p near 0.05").
- **The gain is concentrated where non-bulk errors are common:** short range and close neighbours. In the longest-range bin the range model barely beats climatology (CRPS 0.2276 against 0.2324 m).

## Against expectation

From `tables/table_iv.csv` (the range rows of paper Table V):

| model | W1 (m) [95% CI] | W1 null p | CRPS (m) [95% CI] | CRPSS [95% CI] |
|---|---|---|---|---|
| climatology | 0.01670 [0.01609, 0.04201] | 0.550 | 0.3795 [0.3554, 0.4035] | 0 (ref.) |
| gaussian | 0.7724 [0.7568, 0.7896] | 0.005 (floor) | 0.5064 [0.4842, 0.5291] | −0.3342 [−0.3635, −0.3082] |
| range model | 0.02410 [0.01857, 0.04131] | 0.065 | 0.2892 [0.2773, 0.3022] | 0.2380 [0.2074, 0.2666] |

- **Gaussian: W1 clearly above the others, p at the floor, CRPSS below 0.** Confirmed on all three: W1 0.7724 m is 46 times climatology's, p = 0.005, CRPSS −0.3342.
- **Climatology: small W1, p not small, CRPSS 0.** Confirmed: W1 0.01670 m, p 0.550.
- **Range model W1 close to climatology's.** Confirmed: 0.02410 against 0.01670 m, a 0.7 cm gap against a bulk band 1.34 m wide.
- **Range model CRPSS above 0 but modest.** Confirmed: 0.2380, with a CI well clear of 0 and well below the 3D CRPSS (0.8555 in `position_error/w1_crps`). Inside the bulk, the model is close to a shifted climatology, so its gain has to come from the regime classifier.
- **Slices: the closest `nn_norm_range_sep` bin should hold the largest W1 and CRPS for every model, and the range model's advantage should be largest there.**
  - CRPS: confirmed for all three. The closest bin (centre 2.3) has CRPS 0.6081 (range model), 0.8084 (climatology) and 0.8422 m (Gaussian), the largest of each model's 8 bins.
  - W1: confirmed for the range model (0.1001 m) and climatology (0.4970 m). Not for the Gaussian, whose W1 is lowest in that bin (0.7428 m): its spread fits the closest bin's wide error distribution best.
  - Advantage: largest in absolute terms (0.2003 m of CRPS over climatology). In relative terms (24.8%) it is about mid-range: the 85.9 bin has 32.5% (0.2328 against 0.3447 m).
- **Slices against `bistatic_range_m`: no strong trend unless the regime mix changes with range.** All three models' CRPS falls with range: climatology from 0.4528 / 0.5206 m in the two shortest bins to 0.2324 m in the longest, the range model from 0.3099 / 0.3532 to 0.2276 m. Since climatology ignores the features, that trend is the regime mix: non-bulk errors are more common at short range. The range model's gain over climatology shrinks with it, from 0.1429 m (32%) in the shortest bin to 0.0048 m (2%) in the longest.
- **Against the previous run: Gaussian within a few thousandths, range-model CRPSS inside the previous CI.** Confirmed. The Gaussian's W1 moved by +0.0004 m and its CRPSS by +0.0012. The range model's CRPSS of 0.2380 is inside the previous [0.2046, 0.2649]. So the retrain didn't change the range model's per-target skill, and nothing points at the regime classifier.

## Effect size vs significance

- **Range model, W1 p = 0.065.** Not rejected at 0.05, by a small margin: 12 of 199 draw columns scored at or above the real column. The effect is 2.4 cm pooled, which is small against the bulk band. The context said p would be near 0.05 with 199 draws. It is, and it no longer depends on the seed as the 30-draw p did (0.032 to 0.161).
- **Gaussian, p = 0.005 (floor).** The effect is 77 cm, far beyond anything 199 draws could resolve.
- **Climatology, p = 0.550.** Consistent by construction.
- **CRPS and CRPSS have no p-value.** The range model's CRPSS CI [0.2074, 0.2666] is far from 0 and from the Gaussian's. In metres, the range model's per-target gain over climatology is 0.090 m of CRPS.

## Change since last run

The previous run is `2026-12-20_193040_9ea1730-dirty`. It is not an exact rerun: 30 → 199 draws, the feature cache changed (isolated separations null → 1000), and the range model was retrained with the far+ fix.

| model | W1 (m) | W1 p | CRPS (m) | CRPSS |
|---|---|---|---|---|
| climatology | 0.01609 → 0.01670 | 0.710 → 0.550 | 0.3790 → 0.3795 | 0 → 0 |
| gaussian | 0.7719 → 0.7724 | 0.032 → 0.005 | 0.5061 → 0.5064 | −0.3354 → −0.3342 |
| range model | 0.02527 → 0.02410 | 0.032 → 0.065 | 0.2899 → 0.2892 | 0.2351 → 0.2380 |

- **Climatology and the Gaussian** change only through their draws. Their CRPS moved by 0.0005 and 0.0003 m. Their p-values are on a new grid (steps of 0.005 against 0.032); the Gaussian is at the floor on both grids.
- **The range model** improved very slightly on every measure: W1 −0.0012 m, CRPS −0.0007 m, CRPSS +0.0029. All are within draw noise (the CRPSS CI is 0.06 wide). Its p left the floor, but the floor itself moved from 0.032 to 0.005: at 30 draws, 0.032 meant "above all 30 draw scores", while now 12 of 199 are above. That is a change of resolution, not evidence that the retrain fixed a mismatch.
- **Slices:** the bins are the same rows (same centres and counts). The range model's per-bin CRPS moved by at most 0.008 m (0.2694 → 0.2769 m in the 64.3 separation bin), its closest-separation bin by +0.0013 m.

## Concerns and anomalies

- **Climatology's point W1 is barely inside its CI:** 0.01670 in [0.01609, 0.04201]. The percentile bootstrap's upward bias is the same as in `w1_crps` and `angle_w1`. The range model's point estimate also sits near the bottom of its CI.
- **At long range the range model adds almost nothing** over climatology (2% in the longest bin), as in the previous run. Either the regime classifier has little signal there, or the bulk spread dominates.
- **The test side has a slightly higher far+ share** than the training side (2.51% against 2.34%, `spec.json`). That can contribute to the small W1 mismatch.
- **Paper numbers in Table V (range rows) and its text need updating** from this run. The ranking and every qualitative claim hold. See Next steps.
- **Run from a working tree with uncommitted changes,** only retrained models, manifests and record pointers. The code is commit `42134dc`.

## Next steps

1. **Update Table V's range rows and caption** to this run: climatology W1 0.017, p 0.550, CRPS 0.380; Gaussian W1 0.772, p 0.005, CRPS 0.506, CRPSS −0.334 [−0.364, −0.308]; proposed W1 0.024, p 0.065, CRPS 0.289, CRPSS 0.238 [0.207, 0.267]. The caption's "30 draws" becomes 199. In the text: "reduces CRPS from 0.379 m to 0.290 m, corresponding to a CRPSS of 23.5 %" → from 0.380 m to 0.289 m, 23.8 %. The Gaussian's "0.506 m" and "W1 of 0.772 m" are unchanged.
2. **Compare the regime mix** of the range model's sampled regimes with ISAC's test shares, pooled and per range bin, to locate the remaining W1 mismatch and the lack of gain at long range. Carried over from the previous run.
3. **Clip the bulk draws to [−0.52, 0.82]** as a variant and compare W1, to check whether unclipped bulk draws contribute to the mismatch.

## Review notes

_Reviewer notes go here._
