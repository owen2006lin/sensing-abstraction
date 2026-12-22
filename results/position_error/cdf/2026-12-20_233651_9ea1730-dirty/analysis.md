---
run_id: 2026-12-20_233651_9ea1730-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-20T23:37:47
reviewed: 2026-12-21T22:40:07
---

# Analysis

## Summary

All four curves lie on top of one another through the bulk of the distribution, up to about 5 m. Ours (the position model) and climatology cannot be told apart from ISAC anywhere on the plot. The quantile regressor (B2) is the only curve that visibly separates: it sits above the others between about 5 and 9 m, so it reaches 1 too early and has too short an upper tail.

## Against expectation

The figure has no numbers of its own. It is byte-identical to `cdf_3d_error_all.png` from run `2026-12-20_192812` (same data, models, seeds and code path), so where a number helps, I quote that run's `tables/percentiles.csv`, which describes exactly these curves.

- **Climatology lies on ISAC's curve.** Confirmed by eye over the whole plot. In the previous run's table it is within 0.045 m of ISAC up to the 95th percentile, and 0.647 m below at the 99th (9.950 m against 10.597 m). As the context says, this is by construction and is not evidence that climatology is a good model.
- **Ours lies on or very close to ISAC's curve up to about the 95% level.** Confirmed: the blue line is hidden under the black one everywhere on the plot. In the previous run's table, Ours is within 0.015 m of ISAC at the 50th, 67th, 90th and 95th percentiles (+0.0014, +0.0032, +0.0061, +0.0148 m). At the 99th it is 0.661 m below ISAC. Climatology is short by almost the same amount there, so the gap tracks the difference between the training and test tails, not a fault in the tail regimes.
- **B2 is the most likely to reach 1 before ISAC.** Confirmed. The dashed orange line is the one curve visibly above the rest, from about 5 m to about 9 m. In the previous run's table it is 0.098 m short at the 90th percentile, 0.245 m short at the 95th and 2.362 m short at the 99th (8.235 m against 10.597 m).
- **A bad model is off in the bulk, or its tail separates by a metre or more.** No curve is off in the bulk. B2's tail separates by more than 2 m at the 99th percentile, which meets this description.

## Effect size vs significance

There is no p-value. The effect size is the horizontal gap between curves in metres.
- **Ours and climatology:** a gap of at most about 1.5 cm below the 95% level, which can't be seen on the plot and doesn't matter for errors of 3–6 m.
- **B2:** the gap is visible between about 5 and 9 m. On this linear axis, which runs to about 19 m, the 99th-percentile gaps (about 0.65 m for Ours and climatology, 2.4 m for B2) are squeezed into the top 1% of the y axis. They are hard to read from the figure itself.

## Change since last run

The previous run (`2026-12-20_192812`) used the earlier version of this test, with a percentile table and two figures. Neither run has headline numbers, so the change table is empty. The draws are unchanged: `spec.json` data, models and extra match, and this run's figure is byte-identical to the previous run's figure with all four curves. The only differences are what is stored: one figure instead of two, and no percentile table, notes or ECDF-point CSVs.

## Concerns and anomalies

- **This run used the far+ sampling code from before the fix.** The saved position model can't sample with the fix until it's retrained, so `distributions.py` was reverted to the committed version for the run (see `data.md` Notes). Isolated test targets assigned to far+ therefore draw from the closest-neighbour quintile. Earlier we estimated this affects about 1 draw in 10,000, which can't move a pooled CDF visibly. But the figure must be regenerated after retraining so that it cites the fixed model.
- **The tail can't be read from this figure.** With a linear x axis out to the 99.9th percentile, everything above the 95% level is compressed against the top of the plot. The difference between B2 and the others shows; the shared shortfall of about 0.65 m at the 99th percentile for Ours and climatology does not.
- **Stale loose files:** `results/position_error/cdf_3d_error_all.pdf` and `cdf_3d_error_model.pdf` from the previous version of the test are still next to this run's `cdf_3d_error.pdf`. The first is the same figure under its old name.
- **The working tree had uncommitted changes** (commit `9ea1730`, dirty).

## Next steps

1. **Retrain the position model with the far+ fix** (`scripts/train.py --only position`), then rerun this test so the paper figure cites the fixed model.
2. **Make the tail readable,** if the paper needs it: add a second panel or an inset with a log-scale 1 − CDF (survival function) for the upper tail. This needs the context updated, since it changes what the test draws.
3. **Delete or archive** `results/position_error/cdf_3d_error_all.pdf` and `cdf_3d_error_model.pdf`, so only this run's `cdf_3d_error.pdf` is picked up for the paper.

## Review notes

_Reviewer notes go here._
