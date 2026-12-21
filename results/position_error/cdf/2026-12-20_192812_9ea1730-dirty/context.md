---
suite: position_error
test: cdf
script: scripts/cdf.py
status: verified
author: claude-opus-5-5
written: 2026-12-20T19:20:38
reviewed: 2026-12-20T19:24:32
source: src/evaluation/contexts/position_error/cdf.md
source_sha256: 989026b8be60d735cbcb083331798e6b40b21261d5aa5502f4a4ac511a208c86
---

# position_error / cdf

## What

This test compares the distribution of 3D position error that each model produces with ISAC's, as empirical CDFs and as a table of percentiles (50th, 67th, 90th, 95th and 99th). The models are climatology, the quantile regressor (B2) and Ours. It is descriptive: there is no test statistic and no p-value. The CDF figures are the paper's visual summary of the position error, and the percentiles give the error a reader can expect at each level.

The CDF compares only the pooled error distribution. It cannot tell a model that gets each target right from one that only gets the overall mix right. That is the job of `position_error/w1_crps` (CRPS) and `position_error/c2st`.

## How

`scripts/cdf.py` runs on its own, with its own draws.

1. **Data and split.**
   - `load_pos()` reads `data/feature_cache/pos_features.csv`.
   - `group_split(..., test_size = 0.2, random_state = 42)` is grouped by (`scenario_id`, `drop_id`).
   - The real curve is `position_error_3d_m` on the 9,011 held-out targets. The figure subtitle states 9,011 elements, 4,478 drops and 5 scenarios.
2. **Models** (`cached_models`). **N_DRAWS = 50** per target, from one `default_rng(42)` in the order climatology, direct (B2), position model.
   - These are the same three models as in `position_error/w1_crps`. B2 is relabelled "quantile regressor" in the figures.
   - The draw count differs from `w1_crps` (41), so the draws are not the same as that test's, even with the same seed.
   - Each model's curve pools all 450,550 draws.
3. **Percentiles.**
   - `np.percentile` with linear interpolation gives the 50th, 67th, 90th, 95th and 99th percentiles for ISAC (9,011 values) and for each model (450,550 values).
   - The converted script adds each model's difference from ISAC at each percentile, in metres and as a fraction of ISAC's value. These are computed from the same percentiles, not a new statistic.
4. **Figures.** Two ECDF figures in matplotlib:
   - `cdf_3d_error_model`: ISAC and Ours only
   - `cdf_3d_error_all`: ISAC and all three models

   Both have a linear x axis clipped at the largest 99.9th percentile across the curves, so the far tail is off the plot.
5. **What is stored.**
   - in the record: the percentile table with the differences, the two figures as PNG, and computed notes (the largest absolute difference from ISAC per model, and at which percentile)
   - as loose files in `results/position_error/` (they used to go to `results/position/`): the paper's PDF figures and the raw ECDF points behind each figure (`cdf_3d_error_*.csv`, about 1.4 million rows). These are too large for the record.

## Expectation

**Effect size is the percentile difference in metres.** Read it against ISAC's own percentiles. On the training side these are about 2.96 m (50th), 3.72 m (67th), 5.27 m (90th), 6.12 m (95th) and 9.85 m (99th). The held-out values are in the run.

**Climatology** resamples the training errors, so its percentiles match ISAC's up to the shift between training and test, by construction. Its curve lying on ISAC's is expected, and is not evidence that it is a good model. It is the reference for how close "matching the marginal" can get.

**Ours** should be within a few tenths of a metre of ISAC up to the 95th percentile. That is consistent with its pooled W1, which is small compared with the 3 m median. The 99th percentile is where the range model's far regimes and the angle slips act. A gap there points to the tail regimes, such as far+ or far−, or to slip sizes.

**B2.** Its percentiles should be close in the middle. Its interpolated quantiles, clamped at 0.5% and 99.5% per target, can lower the pooled upper tail. Expect its 99th percentile to be the most likely to fall short of ISAC's.

**A bad model** has a curve visibly off ISAC's in the bulk, between the 50th and 90th percentiles, or a 99th-percentile gap of a metre or more.

## Caveats

- **No CI and no test.** ISAC's percentiles come from 9,011 targets that are correlated within scenes. Its 99th percentile rests on about 90 targets above it, so a difference of a few tenths of a metre at the 99th percentile can be sampling noise in ISAC's value. The model percentiles come from 450,550 draws, and their Monte Carlo noise is much smaller. Nothing here quantifies ISAC's sampling noise.
- **Marginal only.** A model can match every percentile while putting large errors on the wrong targets. Climatology does this by construction. Pair this test with `w1_crps` (CRPS) and `c2st`.
- **The draws differ from the other position tests.** With 50 draws here and 41 in `w1_crps`, `slices` and `c2st` (at B = 20), the model curves are not built from the same samples. Small differences between this test's percentiles and anything derived from `w1_crps`' draws are expected.
- **The plot's x axis is clipped** at the largest 99.9th percentile, so the extreme tail (ISAC's training maximum is 22.4 m) is not shown. The percentile table stops at the 99th.
- **Shared model caveats.** These are as in `position_error/w1_crps` and `c2st`:
  - B2's tails are clamped and it is probably capped rather than converged.
  - Ours' isolated far+ targets draw from the closest-neighbour pool.
  - Climatology resamples all 36,042 training-side rows.
- **Split reproducibility.** `data.md` should confirm the 9,011 rows, the cache hash and the polars version against `models/train_manifest.json`.

## Review notes

_Reviewer notes go here._
