---
run_id: 2026-12-21_201643_42134dc-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-21T20:21:41
reviewed: 2026-12-21T22:40:05
---

# Analysis

## Summary

With B = 99 and the retrained models, climatology and B2 are still separated from ISAC at the p floor (0.01). Ours (the position model) is just inside: AUC 0.5073, 0.0071 above its null mean (about 2.4 null sd), with one of its 99 null AUCs above it, so p = 0.02. The ranking climatology ≫ B2 > Ours holds. The clearest change is in the importance plots: neighbour separation, second for both B2 and Ours in the previous run, has dropped to 8th–10th for both. So that signal came from the null encoding of isolated targets, not from Ours' far+ sampling.

## Against expectation

From `tables/c2st.csv`, with null sd computed from `tables/c2st_null_aucs.csv`:

| model | AUC | accuracy | null mean | null sd | null max | AUC − null mean | p |
|---|---|---|---|---|---|---|---|
| climatology | 0.8709 | 0.8091 | 0.4995 | 0.0062 | 0.5113 | 0.3714 | 0.01 (floor) |
| direct (B2) | 0.5182 | 0.5130 | 0.4995 | 0.0039 | 0.5092 | 0.01863 | 0.01 (floor) |
| position model | 0.5073 | 0.5022 | 0.5002 | 0.0029 | 0.5087 | 0.007083 | 0.02 |

- **Climatology is clearly separated, so the discriminator has power.** Confirmed: AUC 0.8709, accuracy 0.8091, about 60 null sd above its null mean. Its top features by gain are the same as before: `bistatic_range_m` (20.3%), `err_3d` (17.3%), `abs_frac_v` (17.3%) and `abs_frac_u` (16.5%), the range scaling and grid position that climatology ignores.
- **Ours has a lower AUC than B2.** Confirmed: 0.5073 against 0.5182. The gaps to the null mean are 0.0071 and 0.0186, so Ours' gap is 38% of B2's.
- **A good model has an AUC inside its null range and a p above the floor.** Borderline for Ours. Its AUC is inside the null's range (largest null 0.5087), but above the second largest (0.5062), so p = 0.02: it would be rejected at 0.05. At about 2.4 null sd it is weaker evidence of a mismatch than the previous run's 3.4 sd.
- **No single feature should dominate Ours' importance plot.** Confirmed in the same sense as before. `err_3d` has 23.6% of gain, as it must (it is the only column where real and synthetic rows differ). The next features are `abs_bistatic_doppler_hz` 6.0%, `rx_elevation_deg` 5.9%, `abs_frac_v` 5.5% and `bistatic_range_m` 5.4%, a flat spread.
- **The far+ check the context set.** The context said that if the far+ fix matters, Ours' importance plot should lose its `nn_norm_range_sep` signal. It has: `nn_norm_range_sep` went from 2nd (7.2%) to 8th. But B2, which has no far+ path, shows the same drop, from 2nd (6.3%) to 10th. The cause the two models share is the encoding. In the previous run, 1,927 test rows had a null separation, and LightGBM can send missing values down their own branch in every split. The discriminator was apparently using that branch to find where the models' errors differ. With a value of 1000 the isolated rows are just the far end of an ordinary feature. This record can't separate the two changes for Ours, but the B2 drop shows the encoding alone is enough to explain it.
- **Against the previous run: ranking holds, changes within draw noise.** Confirmed. See Change since last run.

## Effect size vs significance

- **Climatology and B2 are at the floor** with effects of about 60 and 4.8 null sd. 99 nulls can't resolve effects that size, so p carries no information beyond "separated".
- **Ours: p = 0.02, effect 0.0071 AUC.** The discriminator, using all 24 features and the error, ranks a random real row above a random simulated one about 50.7% of the time. That is a small conditional mismatch, 38% of B2's and about 2% of climatology's. With 18,022 rows it sits right at the edge of detectability: one null pair of 99 produced a larger AUC.
- **Single-column noise.** The observed AUC is from one synthetic column, whose own noise is about one null sd (0.0029). So Ours' gap from this run alone is roughly 0.007 ± 0.003. Across the three runs so far (B = 20, the previous B = 99 run and this one), Ours' gap has been 0.0035, 0.0092 and 0.0071: consistently positive and small, between about 0.003 and 0.009.
- **For the paper:** Table V reports only the AUC, so p doesn't change the table. The text's claim that both learned models are close to 0.5 holds. If p is reported anywhere, it should be 0.02 for Ours, not at the floor.

## Change since last run

The previous run is `2026-12-20_191325_9ea1730-dirty`, with the same B = 99 and 199 draws. It is not an exact rerun: the feature cache changed (isolated separations null → 1000) and both learned models were retrained.

| model | AUC (previous → now) | AUC − null mean | null sd | p |
|---|---|---|---|---|
| climatology | 0.8693 → 0.8709 | 0.3698 → 0.3714 | 0.0059 → 0.0062 | 0.01 → 0.01 |
| direct (B2) | 0.5176 → 0.5182 | 0.01798 → 0.01863 | 0.0037 → 0.0039 | 0.01 → 0.01 |
| position model | 0.5089 → 0.5073 | 0.009246 → 0.007083 | 0.0027 → 0.0029 | 0.01 → 0.02 |

- **Climatology moved by 0.0016.** Its draws are unchanged (same rng order, same training errors), so this change comes from the discriminator: its inputs now carry 1000 instead of null for the isolated rows, which changes its splits. That is about 0.3 null sd.
- **B2 moved by 0.0006, about 0.2 null sd.** Draw and retrain noise.
- **Ours moved by −0.0022, about 0.8 null sd,** and its p moved one step off the floor. That is within the single-column noise. B2's and Ours' draws differ from the previous run because both models were refit, and Ours' regime draws also change how far it advances the shared rng. So this run can't say whether the retrain improved Ours. It can say the retrain didn't make it worse.
- **The importance shift** for B2 and Ours (neighbour separation 2nd → 8th–10th) is the one change clearly beyond noise (see Against expectation).

## Concerns and anomalies

- **One observed column still decides Ours' verdict.** At 2.4 null sd, Ours' p would move between the floor and well above 0.05 with a different draw column. Neither this run nor the previous one should be cited as "Ours is (not) distinguishable" on p alone.
- **B2 is probably still capped, not converged.** 24 of its 25 regressors stopped at 995–1000 of 1000 rounds. The Ours vs B2 comparison may flatter Ours.
- **Paper numbers.** Table V's C2ST rows (0.869 / 0.518 / 0.509) become 0.871 / 0.518 / 0.507. The text's "0.868 for climatology" was already off by 0.001 from the previous run, and is now 0.871.
- **Run from a working tree with uncommitted changes,** only retrained models, manifests and record pointers. The code is commit `42134dc`.

## Next steps

1. **Average the observed AUC over several draw columns.** Still the main fix, carried over from the previous run: fit the observed C2ST on, say, 10 synthetic columns and report the mean gap with its standard error. That removes the single-column noise that moves Ours' p between runs.
2. **Refit B2 with a larger round budget** (`num_boost_round` = 3000) and rerun, to check that B2's larger gap holds once it has converged.
3. **Update Table V's C2ST rows and the text's climatology AUC** to this run's values.

## Review notes

_Reviewer notes go here._
