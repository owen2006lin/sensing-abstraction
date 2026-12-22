---
run_id: 2026-12-21_203151_42134dc-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-21T20:36:51
reviewed: 2026-12-21T22:40:05
---

# Analysis

## Summary

After the retrain, with 199 draws per target, Ours (the position model) still has the lowest CRPS in all 32 bins and the lowest W1 in 30 of 32, in the same two bins as before. B2 is lower in those two bins by at most 0.012 m. Ours' weakest bins are again the lowest-elevation bin (W1 0.2074 m, CRPS 0.3437 m) and the closest-neighbour bin (W1 0.1664 m, CRPS 0.6117 m). Bin by bin, every model moved by a few millimetres or less from the previous run, so the retrain changed nothing material in any slice.

## Against expectation

Per-bin values are from `tables/slices_*.csv`; best-model counts from the computed notes.

| feature | lowest CRPS (bins) | lowest W1 (bins) |
|---|---|---|
| `bistatic_range_m` | Ours 8 of 8 | Ours 8 of 8 |
| `rx_elevation_deg` | Ours 8 of 8 | Ours 7, B2 1 |
| `az_off_boresight` | Ours 8 of 8 | Ours 8 of 8 |
| `nn_norm_range_sep` | Ours 8 of 8 | Ours 7, B2 1 |

- **Compare models within a bin.** Done throughout. Every model's error grows at short and long range and at low elevation, as the context explains.
- **Climatology is worst in CRPS in every bin, and furthest off in the outer range bins.** Confirmed. Its CRPS is 0.810–1.355 m in every bin, against at most 0.654 m for either learned model. Its W1 is largest in the shortest-range bin (1.463 m, centre 183 m) and the longest (1.090 m, centre 639 m). Its per-bin W1 ranges from 0.0707 to 1.463 m, against 0.02018 m pooled (`position_error/w1_crps`), so the pooled match averages bins that are off in opposite directions.
- **Ours has the lowest CRPS in most bins.** Confirmed: in all 32.
- **No strong trend in Ours' W1.** Confirmed for `bistatic_range_m` (0.031–0.080 m with no monotone trend) and `az_off_boresight` (0.030–0.095 m, largest in the 27.6° bin). Against `rx_elevation_deg` and `nn_norm_range_sep`, each has one clear outlier bin (below).
- **The highest elevation bin should be Ours' weakest.** Not met, as in the previous run. The weakest is the lowest-elevation bin (centre 2.8°): W1 0.2074 m, CRPS 0.3437 m. The highest bin (54.1°) has W1 0.063 m and CRPS 0.165 m. Every model is worst at the lowest elevation (B2 W1 0.2241 m, climatology 0.5603 m), so that bin is hard for all of them, not a fault specific to Ours' angle model.
- **Ours should track ISAC in the closest-neighbour bin.** Partly. That bin (centre 2.3) is Ours' second-weakest in W1 (0.1664 m) and its weakest in CRPS (0.6117 m). But it is also every model's weakest CRPS bin: B2 0.6538 m, climatology 1.268 m. Ours is lowest there on both measures, and its W1 is 55% of B2's.
- **B2 close to Ours in mid-range bins, behind in heavy-tailed bins.** Not met in absolute terms. Along `bistatic_range_m`, B2's CRPS gap to Ours is 0.043–0.066 m in every bin, with no mid-range minimum. Its smallest gaps are in the hard bins: 0.020 m at the lowest elevation (0.3638 against 0.3437 m) and 0.042 m at the closest separation (0.6538 against 0.6117 m), plus 0.0093 m in the azimuth bin at −4.4°. Its largest are at high elevation and wide azimuth (0.126 m at 54.1° elevation). So B2 falls furthest behind where the angle grid matters most, not where the error is heavy-tailed. Its two lower W1 bins are mid-range: elevation 33.2° (B2 0.04540 m against Ours 0.05727 m, a 0.012 m gap) and separation 45.3 (0.04352 against 0.05430 m, a 0.011 m gap). In both bins Ours' CRPS is about half of B2's (0.0767 against 0.1499, 0.0863 against 0.1338).
- **Against the previous run: same ordering.** Confirmed, see Change since last run.

## Effect size vs significance

There are no p-values or CIs in this test. Read the bins as shape.

- **Size of Ours' lead.** In CRPS, Ours beats B2 in every bin, by 0.0093 m (azimuth bin at −4.4°) up to 0.126 m (highest elevation bin). Most gaps are 4–7 cm, against Ours' per-bin CRPS of 0.064–0.612 m.
- **The two B2 W1 wins** are about 1 cm in mid-range bins with about 1,126 and 886 rows each. With no CI, a gap that size could be bin noise. It doesn't change any conclusion: Ours' CRPS is half of B2's in the same bins.
- **The two weak bins** (lowest elevation, closest separation) are where every model does worst, so they mark hard conditions, not a model-specific failure.

## Change since last run

The previous run is `2026-12-20_192745_9ea1730-dirty`. It is not an exact rerun: 41 → 199 draws, the feature cache changed (isolated separations null → 1000), and B2 and Ours were retrained.

- **The bins are the same.** Every bin has the same centre and the same row count in both runs (compared outside this record), including the 7,084 non-isolated rows of `nn_norm_range_sep`. So the comparison is bin for bin.
- **Ours moved by at most 0.011 m in W1 and 0.0047 m in CRPS in any bin.** The largest W1 change is the closest-separation bin, 0.155 → 0.1664 m, where the context said the far+ fix could act most. Its CRPS in that bin moved the other way, 0.6152 → 0.6117 m. With no CI, and draw noise at 41 against 199 draws, these shifts can't be told from noise.
- **The weakest bins and their values are almost unchanged:** lowest elevation W1 0.2042 → 0.2074 m and CRPS 0.3422 → 0.3437 m.
- **B2 and climatology** moved by similar amounts, a few millimetres per bin.
- **The best-model counts are identical** to the previous run, in the same bins.

## Concerns and anomalies

- **A computed note's wording is stale.** It says the `nn_norm_range_sep` rows are dropped for "a null value". This cache has no nulls; `slice_metrics` drops them because their separation equals the fill value. The count (1,927) is right. The note text in `scripts/position_testing.py` should say "isolated (fill value or null)".
- **The context's expectation about high elevation was wrong in both runs.** The lowest-elevation bin is the weak one, for every model. The context should be corrected before the next run.
- **No CIs.** Bin-level differences of about 1 cm can't be called real or noise from this record.
- **Run from a working tree with uncommitted changes,** only retrained models, manifests and record pointers. The code is commit `42134dc`.

## Next steps

1. **Fix the note wording** in `record_slices_notes` (`scripts/position_testing.py`) to say isolated rows, not null rows.
2. **Correct the context's elevation expectation** to "the lowest elevation bin is hardest for every model".
3. **Add scene-bootstrap CIs to the slices**, at least for the two weak bins and the two bins where B2 wins on W1, to tell 1 cm gaps from noise.

## Review notes

_Reviewer notes go here._
