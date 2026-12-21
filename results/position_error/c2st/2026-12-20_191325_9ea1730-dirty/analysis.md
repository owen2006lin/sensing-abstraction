---
run_id: 2026-12-20_191325_9ea1730-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-20T19:14:45
reviewed: 2026-12-20T19:16:03
---

# Analysis

## Summary

With B = 99, all three models are separated from ISAC, and all three p-values are at the floor of 0.01:
- **Ours (position model):** AUC 0.5089, 0.0092 above its null mean, about 3.4 null sd. It is above all 99 null AUCs (largest 0.5066).
- **B2:** 0.0180 above its null mean, about 4.9 sd.
- **Climatology:** 0.3698 above, about 62 sd.

Ours' conditional mismatch is small, about half of B2's, but it is detectable. That reverses the B = 20 run's reading, where Ours sat inside its null. The difference is about what one draw column's noise produces (see Change since last run). The ranking climatology ≫ B2 > Ours holds in both runs.

## Against expectation

- **Climatology is clearly separated, which shows the discriminator has power.** Confirmed.
  - AUC 0.8693, accuracy 0.8077. Its null AUCs range from 0.4863 to 0.5155.
  - The top features by gain are `bistatic_range_m` (20%), `abs_frac_v` (17%), `err_3d` (17%) and `abs_frac_u` (17%). These are the range scaling and grid position that climatology ignores, the same as at B = 20.
- **Ours has a lower AUC than B2.** Confirmed: 0.5089 against 0.5176. The gaps to the null mean are 0.0092 and 0.0180.
- **A good model has an AUC inside the null's range and a p well above the floor.** Not met for Ours in this run.
  - Its AUC is above the largest of its 99 null AUCs (0.5066) and above the 99th percentile (0.5056), so p = 0.01.
  - Its null has mean 0.4997 and sd 0.0027 (from `c2st_null_aucs.csv`), which puts the observed AUC at about 3.4 sd.
- **No single feature should dominate Ours' importance plot.** Mostly confirmed, with the same pattern as at B = 20.
  - `err_3d` has 24% of gain, then `nn_norm_range_sep` 7.2% and `nn_norm_ang_sep` 6.5%. The remaining features are between 4.8% and 5.6%.
  - B2 has the same top three: `err_3d` 31%, `nn_norm_range_sep` 6.3% and `nn_norm_ang_sep` 5.9%.
- **The isolated far+ caveat.** Ours is now detected, and neighbour separation is again second, so the context's caveat about isolated far+ targets fits better than it did at B = 20. But B2, which has no such code path, puts the same two features second and third. The importance shares are nearly flat after `err_3d`. So the plot alone cannot attribute Ours' gap to the far+ path. It needs the direct check in Next steps.

## Effect size vs significance

- **All three p-values are at the floor of 0.01.** For climatology and B2, that tells us nothing new: both were at the B = 20 floor as well, and their effects (62 and 4.9 sd) are far beyond what 99 nulls can resolve. For Ours, p = 0.01 is new information. It is the result of the finer resolution together with a higher observed AUC. Both runs used fixed seeds.
- **Size of Ours' effect.** An AUC of 0.5089 means the discriminator ranks a random real row above a random simulated one 50.9% of the time, using all 24 features and the error. That is a small conditional mismatch: about half of B2's, and about 2.5% of climatology's gap. It is detectable with 18,022 rows. Whether it matters depends on use. For a simulator sampling per-target errors, a gap this size is unlikely to change downstream statistics, but it is not zero.
- **Single-column noise.** The observed AUC comes from one synthetic column, whose own spread is about the null sd (0.0027). So Ours' true gap is roughly 0.009 ± 0.003 from this run alone. Combined with the B = 20 run (next section), it is positive in both runs, somewhere between about 0.003 and 0.009.

## Change since last run

The previous run is `2026-12-20_183358_9ea1730-dirty` (B = 20, 41 draws). It is not an exact rerun: B and N_DRAWS changed, so every draw column changed, including column 0 (see `data.md`). The data, split, both model files and the packages are identical (`spec.json`).

| model | AUC (B = 20 → 99) | AUC − null mean | p |
|---|---|---|---|
| climatology | 0.8652 → 0.8693 | 0.3649 → 0.3698 | 0.0476 → 0.01 (floor both times) |
| direct (B2) | 0.5158 → 0.5176 | 0.01682 → 0.01798 | 0.0476 → 0.01 (floor both times) |
| position model | 0.5042 → 0.5089 | 0.003458 → 0.009246 | 0.0952 → 0.01 |

- **The p-values.** The drop at each floor is only the change of floor (1/21 → 1/100). It is not a change in the models.
- **B2 and climatology.** Their gaps moved by 0.0012 and 0.0049. That is within about one null sd of each (0.0037 and 0.0059), so it is draw noise.
- **Ours moved by 0.0047, about 1.7 null sd.** This is larger, but still within what a different draw column produces, since each observed AUC is a single column. Part of the change in Ours' p also comes from the null: the B = 20 null of 20 values gave sd 0.0019, while 99 values give 0.0027. The 20-value null was narrow, partly by chance.
- **The B = 20 analysis now overstates the result.** It concluded that "Ours has no detectable conditional mismatch at this sample size". That conclusion rested on one draw column landing low. Its analysis is still awaiting your review. It should be revised to say "within its 20-value null on that draw; not separated at B = 20", not "no mismatch".

## Concerns and anomalies

- **One observed column decides the verdict.** Between the two runs, Ours' verdict flipped on the noise of a single draw column. Until the observed AUC is averaged over several columns, a p-value for Ours at either B is fragile. Neither run alone should be cited as "Ours is (not) distinguishable".
- **The working tree changed between runs.** The changed-file hash differs from the previous run. The changed files are the same, and the difference comes from parameterising `scripts/position_testing.py` and revising the context. It does not affect the procedure, which is the same with B as a setting.
- **B2 is probably still capped, not converged.** It is the same file as the previous run: 21 of 25 regressors stopped between 997 and 1000 rounds. The Ours vs B2 comparison may flatter Ours.
- **The loose W1 and slice outputs are stale.** This run used `--c2st-only`, so `results/position_error/scores.csv` and the slice CSVs are still from the B = 20 run (41 draws).

## Next steps

1. **Average the observed AUC over several draw columns.** Fit the observed C2ST on, say, 10 independent synthetic columns, and report the mean AUC − null mean with its standard error. The null pairs would use the remaining columns, for example 10 + 2 × 99 = 208 draws. This needs a change to `run_c2st` and to the context. It removes the single-column noise that flipped Ours' verdict between runs.
2. **Check the isolated far+ path directly.** In `NonBulkModel.sample`, treat a null separation as +∞ (quintile 5, as at fit time), then rerun this C2ST at B = 99 with the same seeds. If Ours' gap and the importance of `nn_norm_range_sep` drop, the gap was that code path. If not, look at the range regimes next.
3. **Refit B2 with a larger round budget** (`num_boost_round` = 3000), then rerun. This shows whether B2's lead over Ours' gap holds once B2 has converged.
4. **Revise the B = 20 analysis.** Mark `2026-12-20_183358_9ea1730-dirty/analysis.md` as `needs_changes`, so its conclusion about Ours matches the point above.
5. **Decide which B the paper cites.** B = 20 is the specified design. B = 99 is the more informative run for Ours. Whichever is cited, report AUC − null mean with the null sd, not just p.
