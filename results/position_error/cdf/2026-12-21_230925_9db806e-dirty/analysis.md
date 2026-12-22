---
run_id: 2026-12-21_230925_9db806e-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-21T23:11:28
reviewed: 2026-12-21T23:11:43
---

# Analysis

## Summary

This run reproduces the previous Fig. 3 exactly and adds the numbers behind it. The PNG is byte-identical to the previous run's, and every percentile matches the values the previous analysis recomputed outside the record. Up to the 95th percentile, Ours is within 0.012 m of ISAC and climatology within 0.045 m. The quantile regressor (B2) is the one curve that separates: it is 0.25 m short at the 95th percentile and 2.37 m short at the 99th. At the 99th and 99.9th percentiles, Ours and climatology are off ISAC by nearly the same amounts (−0.70 and −0.65 m; +0.447 and +0.446 m). So the tail gap follows the difference between the training and test tails, not a fault in Ours' tail regimes.

## Against expectation

From `tables/percentiles.csv` (values in metres; ISAC's own value, then each curve minus ISAC):

| percentile | ISAC | climatology − ISAC | B2 − ISAC | Ours − ISAC |
|---|---|---|---|---|
| 50th | 2.964 | −0.0075 | +0.0103 | +0.0017 |
| 67th | 3.693 | +0.0316 | +0.0002 | +0.0030 |
| 90th | 5.279 | −0.0048 | −0.0968 | +0.0034 |
| 95th | 6.159 | −0.0450 | −0.2457 | +0.0117 |
| 99th | 10.597 | −0.6472 | −2.367 | −0.7021 |
| 99.9th | 18.528 | +0.4456 | −1.501 | +0.4474 |

- **Climatology lies on ISAC's curve, by construction.** Confirmed: within 0.045 m of ISAC up to the 95th percentile. Its largest vertical gap on the 0.05 m grid (`tables/ecdf_grid.csv`) is 0.0078 in CDF, at 3.65 m. As the context says, this isn't evidence that climatology is a good model.
- **Ours lies on or very close to ISAC's curve up to the 95th percentile, within a few centimetres.** Confirmed: +0.0017 to +0.0117 m at the 50th to 95th, and its largest vertical gap on the grid is 0.0027, at 4.3 m, the smallest of the three models.
- **Above the 95th, a tail gap about the same as climatology's points to the training and test tails, not to Ours' tail regimes.** That is what this run shows. Ours and climatology are 0.70 and 0.65 m short at the 99th, and 0.447 and 0.446 m long at the 99.9th.
- **B2 reaches 1 before ISAC, with the most negative gap at the 99th and 99.9th.** Confirmed: −2.37 m and −1.50 m, the most negative of the three models at both levels. On the grid, B2 has the largest vertical gap of the three (+0.0104 at 6.3 m), and it sits above ISAC at every grid point from 3.8 m upward (for example 0.9799 against 0.9707 at 7 m).
- **A bad model is off by a tenth of a metre or more between the 50th and 90th, or separates by a metre or more in the tail.** No model is off by 0.1 m in the bulk; B2's −0.097 m at the 90th is just under that. B2's tail separates by more than a metre at both the 99th and the 99.9th, so on the context's terms B2 has a bad tail.
- **Against the previous run: the figure identical, the percentiles matching.** Confirmed exactly. See Change since last run.

## Effect size vs significance

The test computes no p-values or intervals, so every gap above is an effect size without a test.

- **Bulk (50th and 67th):** the gaps are millimetres to a few centimetres against a 2.96 m median, less than 1%. These are too small to matter for any use of the abstraction.
- **Tail:** read the horizontal gaps above the 99th percentile with care. ISAC's 99th rests on about 90 targets and its 99.9th on about 9, and its curve is nearly flat there. For example, at 10 m Ours' and ISAC's CDFs differ by only 0.0014, yet the 99th-percentile gap is 0.70 m. A small vertical difference turns into a large horizontal one where the curve is flat. The 99.9th gaps change sign from the 99th for both Ours and climatology, which also points to noise in ISAC's tail rather than a systematic shortfall.
- **B2's tail gap is different in kind:** it is negative at both levels and more than twice as large, and it matches the clamping of B2's per-target quantiles at 0.5% and 99.5%.

## Change since last run

The previous run is `2026-12-21_211156_42134dc-dirty`, with the same models (sha256s identical), data, split, seed, draw count and draw order.

- **The figure is byte-identical** (`cmp` on the two PNGs).
- **All 20 previously quoted percentile values match.** These are the 5 levels × (ISAC and three gaps) in the previous analysis's table, and they match to the digits quoted there.
- **New in this run:** the `ecdf_grid` (381 rows, 0 to 19.0 m) and `percentiles` tables, the 99.9th percentile, and the headline numbers in `results.json`. The previous run has no headline numbers, so `history` shows nothing to compare yet.

## Concerns and anomalies

- **The ECDF grid stops at 19.0 m,** the figure's clip (the largest 99.9th percentile, Ours' 18.975 m, rounded up). Beyond it lie 0.089% of ISAC's values and 0.044–0.100% of each model's draws, and the table doesn't describe them.
- **The 99.9th percentile is barely estimated for ISAC,** at about 9 targets above it. Its gaps should not be quoted as a model property.
- **Stale loose files:** `results/position_error/cdf_3d_error_all.pdf` and `cdf_3d_error_model.pdf` from an earlier version of the test are still next to `cdf_3d_error.pdf`.
- **Run from a working tree with uncommitted changes,** `scripts/cdf.py` and the context only, on top of commit `9db806e`. Neither touches the draws, which is confirmed by the identical figure.

## Next steps

1. **Use this run for Fig. 3.** The figure is unchanged, so the paper needs no change. The README's Fig. 3 link should move to this run, since it now carries the numbers.
2. **If the paper cites the tail,** quote the 95th percentile (Ours +0.012 m, B2 −0.25 m) rather than the 99th or 99.9th, which rest on too few ISAC targets.
3. **Delete or archive the two stale PDFs** next to `cdf_3d_error.pdf`, so the paper copy is unambiguous.

## Review notes

_Reviewer notes go here._
