---
run_id: 2026-12-21_211156_42134dc-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-21T21:15:11
reviewed: 2026-12-21T22:40:06
---

# Analysis

## Summary

After the retrain, the figure looks the same as the paper's Fig. 3. All four curves lie on top of one another through the bulk, up to about 5 m. Ours and climatology can't be told apart from ISAC anywhere on the plot. The quantile regressor (B2) is the only curve that visibly separates: it sits above the others between about 5 and 9 m, so it reaches 1 too early. Fig. 3 can be regenerated from this run without any change to the caption or the text.

## Against expectation

The figure has no numbers of its own. Where a number helps, I quote percentiles of the same curves, recomputed outside this record with the script's own `load_test_split` and `build_curves` (same data, models, seed and 50 draws, so the same values the figure plots):

| percentile | ISAC (m) | climatology − ISAC | B2 − ISAC | Ours − ISAC |
|---|---|---|---|---|
| 50th | 2.964 | −0.0075 | +0.0103 | +0.0017 |
| 67th | 3.693 | +0.0316 | +0.0002 | +0.0030 |
| 90th | 5.279 | −0.0048 | −0.0968 | +0.0034 |
| 95th | 6.159 | −0.0450 | −0.2457 | +0.0117 |
| 99th | 10.597 | −0.6472 | −2.367 | −0.7021 |

- **Climatology lies on ISAC's curve, by construction.** Confirmed by eye over the whole plot, and within 0.045 m up to the 95th percentile. As the context says, this isn't evidence that climatology is a good model.
- **Ours lies on or very close to ISAC's curve up to about the 95% level.** Confirmed: the blue line is hidden under the black one, and it is within 0.012 m of ISAC at the 50th, 67th, 90th and 95th percentiles. At the 99th it is 0.70 m short, about the same as climatology's 0.65 m, so the gap tracks the difference between the training and test tails rather than a fault in Ours' tail regimes.
- **B2 is the most likely to reach 1 before ISAC.** Confirmed. The dashed orange line is the one curve visibly above the rest, from about 5 m to about 9 m. It is 0.10 m short at the 90th percentile, 0.25 m at the 95th and 2.37 m at the 99th.
- **A bad model is off in the bulk, or its tail separates by a metre or more.** No curve is off in the bulk. B2's tail separates by more than 2 m at the 99th percentile.
- **Against the previous run: ISAC and climatology identical, Ours and B2 indistinguishable by eye.** Confirmed. See Change since last run.

## Effect size vs significance

There is no p-value. The effect size is the horizontal gap between curves, in metres.
- **Ours and climatology:** at most about 1–5 cm below the 95% level. That can't be seen on the plot and doesn't matter for errors of 3–6 m.
- **B2:** the gap is visible between about 5 and 9 m. On this linear axis, which runs to about 19 m, the 99th-percentile gaps (0.65–0.70 m for climatology and Ours, 2.4 m for B2) are squeezed into the top 1% of the y axis, so they're hard to read from the figure itself.

## Change since last run

The previous run is `2026-12-20_233651_9ea1730-dirty`, the paper's current Fig. 3, with the same 50 draws and rng order. This run changes the models (retrained), the feature file (isolated separations null → 1000) and the far+ path (fixed).

- **The figures can't be told apart by eye.** The axis range is the same, and every curve sits in the same place. The PNG files differ byte for byte, as expected with retrained models.
- **ISAC and climatology are unchanged.** ISAC is the same data, and climatology draws first from the same rng, so its percentiles are the same as the previous run's (99th 9.950 m in both).
- **Ours** moved by a few millimetres in the bulk. Against the previous run's percentiles (quoted in its analysis), its gap to ISAC was +0.0014, +0.0032, +0.0061 and +0.0148 m at the 50th–95th, and is now +0.0017, +0.0030, +0.0034 and +0.0117 m. At the 99th it went from −0.661 to −0.702 m. That is draw noise in the top 1% of 450,550 draws.
- **B2** is essentially unchanged: 99th percentile 8.235 → 8.230 m.

## Concerns and anomalies

- **The tail can't be read from this figure.** With a linear x axis out to the 99.9th percentile, everything above the 95% level is compressed against the top of the plot. B2's tail shortfall shows; the shared shortfall of about 0.7 m at the 99th percentile for Ours and climatology doesn't.
- **The percentiles quoted here are not part of the record.** The current version of the test stores only the figure. They come from the same code path and seed, so they describe exactly these curves, but they are not in `results.json`.
- **Stale loose files:** `results/position_error/cdf_3d_error_all.pdf` and `cdf_3d_error_model.pdf` from an earlier version of the test are still next to this run's `cdf_3d_error.pdf`.
- **Run from a working tree with uncommitted changes,** only retrained models, manifests, record pointers and `README.md`. The code is commit `42134dc`.

## Next steps

1. **Use this run's figure for Fig. 3.** No caption or text change is needed; the figure's subtitle (9,011 elements, 4,478 drops, 5 scenarios, 50 draws) is unchanged. `results/position_error/cdf_3d_error.pdf` is the paper copy.
2. **Store the percentile table in the record again** (as `tables/percentiles.csv`), so the tail gaps can be cited without recomputing them. This needs a small change to `scripts/cdf.py` and its context.
3. **Delete or archive the two stale PDFs** next to `cdf_3d_error.pdf`, so the paper copy is unambiguous.

## Review notes

_Reviewer notes go here._
