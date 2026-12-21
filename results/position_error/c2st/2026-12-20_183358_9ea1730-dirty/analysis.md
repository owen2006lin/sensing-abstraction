---
run_id: 2026-12-20_183358_9ea1730-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-20T18:38:11
reviewed: 2026-12-20T21:23:48
---

# Analysis

## Summary

The discriminator cannot reliably tell Ours (the position model) from ISAC:
- **Ours:** AUC 0.5042 against a null mean of 0.5007 (AUC − null mean = 0.0035), with p = 0.0952. One of the 20 null AUCs (maximum 0.5049) is above it.
- **The quantile regressor (B2):** separated, but only slightly. AUC 0.5158, 0.0168 above its null mean, with p at the floor (0.0476).
- **Climatology:** separated easily. AUC 0.8652, 0.3649 above its null mean, with p at the floor.

So the test has the power to detect a mismatch, and Ours' conditional 3D error is the closest of the three to ISAC's.

## Against expectation

- **Climatology is clearly separated, which shows the discriminator has power.** Confirmed.
  - AUC 0.8652 and accuracy 0.803 at 0.5. Its null AUCs range from 0.4922 to 0.5094.
  - The top features by gain are `bistatic_range_m` (20% of total gain), `err_3d` (18%), `abs_frac_v` (17%) and `abs_frac_u` (16%). That is what the context predicted: ISAC's error grows with range and depends on grid position, and climatology's draws ignore both.
- **Ours has a lower AUC than B2.** Confirmed: 0.5042 against 0.5158. Ours is 0.0035 above its null mean and B2 is 0.0168 above, about five times as far.
- **A good model has an AUC inside the null's range and a p well above the floor.**
  - Ours' AUC is inside its null range (0.4976 to 0.5049), but near the top. p = 0.0952 = 2/21, so one null AUC is above it.
  - Measured against the spread of its null AUCs (sd 0.0019, from `c2st_null_aucs.csv`), Ours is about 1.8 sd above the null mean. That is unremarkable for a single draw.
- **No single feature should dominate Ours' importance plot.** Mostly confirmed.
  - `err_3d` leads with 22% of gain. The remaining gain is spread fairly evenly: `nn_norm_range_sep` 7.0%, `nn_norm_ang_sep` 6.9%, `abs_bistatic_doppler_hz` 5.5%, `rx_elevation_deg` 5.3%, `bistatic_range_m` 5.3%, `frac_v` 5.2%, `abs_frac_v` 5.2%.
  - `err_3d` is the only column that differs between the real and synthetic rows, so a discriminator fitting mostly noise still splits on it most. With an AUC this close to chance, the gain ranking describes what the discriminator tried, not a confirmed mismatch.
- **If B2 matched or beat Ours, the range model would be the likely weak point.** It doesn't, so the context's diagnostic doesn't apply.
  - B2's importance is `err_3d` (30%), then `nn_norm_range_sep` (6.7%), `nn_norm_ang_sep` (5.9%) and `bistatic_range_m` (5.0%), with the grid features `abs_frac_v` and `frac_v` at about 4.9% each.
  - B2's error is a smooth function of the features. The context expected it to miss the deterministic grid structure. The grid features are in B2's top 8 but not at the top. B2's gap is spread over many features, not one.
- **Neighbour separation and the isolated far+ caveat.** `nn_norm_range_sep` is the second feature for both Ours and B2. That fits the context's caveat that isolated far+ targets draw from the closest-neighbour pool. It is equally consistent with the discriminator using separation to locate noise. Ours' AUC is too close to its null for its importance plot to support either reading.

## Effect size vs significance

- **Climatology, p = 0.0476 (floor).** The effect is very large: AUC − null mean = 0.3649, about 76 null sd. p is at the floor because 20 null replications cannot go lower. The AUC is the measure.
- **B2, p = 0.0476 (floor).** The effect is small but clear: 0.0168 above its null mean, about 4.4 sd of its null (sd 0.0038), and above its null maximum of 0.5080. An AUC of 0.5158 means the discriminator ranks a random real row above a random B2 row 51.6% of the time. Real, but modest. It would matter only where B2's errors are used per target conditioned on features. p at the floor here does not mean "much worse than Ours". It means "above all 20 nulls".
- **Ours, p = 0.0952.** The effect is 0.0035, inside the null's range. With 18,022 rows the discriminator would detect an AUC gap of about 0.006 or more against this null (its null 95th percentile is 0.5036). So Ours has no detectable conditional mismatch at this sample size. Ours' observed AUC comes from a single draw column, so a rerun with different draws could land just above or just below its null maximum. p of either about 0.05 or about 0.1–0.2 would be unsurprising.
- **Resolution.** With B = 20, p moves in steps of 0.0476. The ranking B2 > Ours rests on the AUCs, not on the p-values. The two p-values differ by a single null replication.

## Change since last run

This is the first recorded run of this test, so there is no change table. An earlier attempt with the same code and seeds failed while saving, after computing identical AUCs: 0.8652, 0.5158 and 0.5042. That points to the run being deterministic on this machine, although the C2ST runs on 6 threads without LightGBM's `deterministic` flag.

## Concerns and anomalies

- **The context gives the wrong number of B2's quantile levels.** It says 23. `spec.json` lists 25 (τ from 0.005 to 0.995). The tail clamp the context states is correct, and nothing else in the procedure is affected. The context template should be corrected and signed off again.
- **B2 almost never stopped early.** 21 of its 25 quantile regressors reached between 997 and 1000 of their 1000-round cap, and only τ = 0.995 stopped well short (602). It may be capped rather than converged, which could flatter Ours in the comparison. A B2 with more rounds might close part of its 0.0168 gap.
- **The null spread differs by model.** The null sd is 0.0019 for Ours, 0.0038 for B2 and 0.0048 for climatology. The null 95th percentiles are close (0.5036, 0.5064 and 0.5066), so comparing "AUC − null mean" across models is roughly fair. But the same raw gap is less unusual for B2's null than for Ours'.
- **What the test cannot see.** The discriminator sees only the 3D error. Ours draws range and angle errors independently given the features, and a mismatch that cancels in the 3D error is invisible here.
- **The loose W1 output (not part of this record) shows a point estimate outside its CI again.** Climatology's 3D W1 is 0.0222 with percentile CI [0.0228, 0.0575] (`results/position_error/scores.csv`). This is the same upward bootstrap bias as in `position_error/angle_w1`. It belongs to `position_error/w1_crps` once that has a context. It is noted here because it was produced in the same run.
- **The working tree had uncommitted changes** (commit `9ea1730`, dirty), including the converted `scripts/position_testing.py`.

## Next steps

1. **Rerun with more nulls for Ours.** Ours' p = 0.0952 rests on one null AUC above it. Rerunning with B = 50 (101 draws, about 2.5 min of C2ST) would show whether 0.5042 is typical of its null. Alternatively, compute the AUC over several draw columns, for example the mean over columns 0, 41, 42, …, which would require more draws.
2. **Check B2's convergence.** Refit `QuantileErrorModel` with `num_boost_round` = 3000 and rerun this C2ST. If B2's AUC falls toward Ours', the gap between them is due to B2's training budget rather than the decomposition.
3. **Check the isolated far+ draws directly.** For the 1,927 test targets with null `nn_norm_range_sep`, compare the far+ range-error draws against ISAC's far+ errors for isolated training targets. The C2ST cannot resolve this, and the code path is known to pull from the closest-neighbour pool.
4. **Correct the context template.** Change "23" to "25" quantile regressors in `src/evaluation/contexts/position_error/c2st.md`, and send it for sign-off again.
5. **Write the `w1_crps` context.** The bootstrap and CRPS numbers from this run are already in `results/position_error/scores.csv` as loose output, and need a verified context before they can be recorded and cited.
