---
run_id: 2026-12-21_201336_42134dc-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-21T20:19:44
reviewed: 2026-12-21T22:40:04
---

# Analysis

## Summary

All three models can still be told apart from the real detections: each observed AUC is above all 50 of its null AUCs, so every p is at the floor 0.0196. On the agreed nearest-neighbour encoding, the full classifier is the hardest to tell apart, at AUC 0.5079, against 0.5434 for the MLP and 0.6174 for the constant. Ours is only 0.0026 above its largest null AUC; the MLP is 0.0369 above its own. After retraining every model with `scripts.train`, this run reproduces the previous run (`2026-12-19_233047_9ea1730-dirty`) exactly.

## Against expectation

**Effect size** is the AUC itself, read against the null's range (context). The null standard deviations over the 50 draws, computed from `tables/c2st_null_aucs.csv`, are 0.0029 (constant), 0.0027 (mlp) and 0.0024 (full classifier).

From `tables/c2st.csv` and the computed notes:

| model | AUC | accuracy | null range (50 draws) | null 95th pct | p |
|---|---|---|---|---|---|
| constant | 0.6174 | 0.5771 | [0.4948, 0.5063] | 0.5053 | 0.0196 |
| mlp | 0.5434 | 0.5233 | [0.4950, 0.5065] | 0.5041 | 0.0196 |
| full classifier | 0.5079 | 0.5041 | [0.4930, 0.5053] | 0.5033 | 0.0196 |

**A good model vs a bad model.** No model is inside its null range, so none meets the context's "good model" description. Ours comes closest: 0.0026 above its largest null draw, about one null sd. By the context's scale, that is a difference in the third decimal place, i.e. small. The MLP is 0.0369 above its largest draw, a few hundredths, which the context calls large.

**Constant.** As expected it is the most separated, at 0.6174, well above both learned models, which confirms the discriminator is strong enough to judge them. Its top features by gain are `rss_max` (4,883), `nn_norm_range_sep` (2,811), `nn_norm_ang_sep` (2,236) and `rss_total_db` (1,937), then `detected` (rank 5 of 23) and `nn_detected` (rank 6). That is the pattern expected from a model whose detections ignore signal strength and neighbour geometry.

**Ours vs MLP.** The context set out what each outcome would mean. The C2ST ranks Ours better: its AUC is 0.0355 lower than the MLP's, about 13–15 null sds. This agrees with `detection/brier` 2026-12-21_192803, where Ours has the lower Brier and higher AUROC on every branch and the joint. It does not follow the ECE ranking in `detection/ece_mc_null` 2026-12-21_192859, where the MLP is better calibrated on non-mutual and mutual.

**Where the MLP's simulated detections differ.**
- **Neighbour geometry.** The MLP discriminator's top two features are `nn_norm_ang_sep` (1,324) and `nn_norm_range_sep` (1,117), well ahead of the next (`abs_bistatic_doppler_hz`, 848). In a C2ST, real and simulated rows share identical features, so gain on a feature comes only from splits that combine it with `detected` or `nn_detected`. The MLP's errors therefore sit in particular neighbour geometries.
- **`nn_detected`,** the context's marker for a coupling error, ranks 12 of 23 for the MLP and 16 for Ours; `detected` ranks 11 and 14. Both rank higher for the MLP, but neither stands out.
- **Ours** has no feature where gain stands out: its top eight range from 896 (`abs_frac_v`) to 725 (`rss_max`), with `nn_norm_range_sep` 7th (735).
- Gain alone can't say whether the MLP's geometry-dependent error comes from its independent pairs or from its marginal rates in those regions. The Brier null in `detection/brier` rejects the MLP on mutual and the joint (overconfident, z 4.05 and 5.02), which fits both.

**Significance.** As the context predicted, all three p-values are at the floor 1/51 ≈ 0.0196, so p cannot rank the models. The AUC does.

## Effect size vs significance

- **Ours.** AUC 0.5079 against a null mean of 0.5002: a discriminator can tell its samples from real ones only marginally better than chance. That p is at the floor says the difference is real at 19,828 rows, not that it is large. With 50 draws, "above all 50" is the most the test can say.
- **MLP.** AUC 0.5434, about 0.04 above its null mean. The context's scale makes that a large effect, and it is far beyond one draw's noise.
- **Ours vs MLP.** A gap of 0.0355, with each model's own draw noise around 0.0025, is far beyond what a single real-vs-simulated draw could produce by chance.
- **Constant.** 0.1176 above its null mean, about 15 times Ours' 0.0077 over its null mean and 2.7 times the MLP's 0.0435.

## Change since last run

This is a rerun after retraining every model with `scripts.train`, against the previous run `2026-12-19_233047_9ea1730-dirty`. The context expected every number to match, exactly or to within about 1e-4 of fit noise.

- **Every headline number is unchanged** (change 0 on all 12 rows of the brief's change table), and `results.json` is identical to the previous run's at full precision (compared outside this record).
- **Why the hashes changed but the numbers didn't.** The MLP and constant files are byte-identical to the previous ones. The full classifier's file has a new sha256 (`3f6b34ab…` against `42dae818…`), but both of its boosters are identical tree for tree; the new pickle only adds a `drop_features` attribute (see `data.md`).
- **So this run measures no nondeterminism** in the retrain or the test: the same code, data and seeds gave the same models and the same scores. The fit noise the context allowed for (column order from a `set` in `load_class`) did not show up this time.

The text of Against expectation and Effect size vs significance above is carried over from the previous run's signed-off analysis, with record references updated. Because this run's `results.json` and tables are identical to that run's, every number quoted there is also this run's number.

## Concerns and anomalies

- **Nearest-neighbour encoding (for the run details and appendix only, not the current write-up).**
  - **The agreed design** fills a missing nearest neighbour with extreme values, so isolated targets (single-target drops) are treated as the most separated.
  - **The original tests used mean values, which was incorrect.** `load_raw()` turned NaN into null before that fill ran, so the old cache stored nulls. The MLP filled them with the training mean plus a missing-value flag; the full classifier learned its own handling of missing values.
  - **The MLP performed better with the mean and flags** (previous run: C2ST AUC 0.5320, against 0.5434 here). But mean imputation with a flag is not the agreed design and isn't physically consistent: it places an isolated target at an average neighbour separation and makes isolation a separate category instead of the limit of large separation.
  - **The agreed encoding settles it.** These are the numbers to report. Exploring the other direction is future work, not now.
- **The paper's MLP C2ST AUC doesn't match this record.** B4 is the paper's MLP: its Brier, BSS and AUROC rows match Table III (`detection/brier` 2026-12-21_192803). But Table III gives its C2ST AUC as 0.515, and no recorded run has that value: the null-cache run had 0.5320, an intermediate run 0.5420, and this run (like the previous one) 0.5434. The table should use 0.5434. Any sentence derived from 0.515, such as how much of the MLP's gap Ours closes, should be recomputed.
- **One simulated draw per model.** The observed AUCs carry draw noise of about one null sd (0.0024–0.0029). That matters for Ours, whose margin over its largest null draw (0.0026) is the same size, but not for the ranking.
- **Run from a working tree with uncommitted changes,** but only retrained model files, manifests and record pointers (`spec.json` environment.git). The code is commit `42134dc`.
- **The manifests don't record model-file hashes**, so the context's check of spec hashes against the manifests couldn't be done as written. `data.md` checks them against the files on disk instead; all match.

## Next steps

1. **Repeat the observed draw a few times for Ours** (e.g. 10 seeds), to see whether its AUC stays above the null range or sometimes falls inside it. Its margin over the largest null draw is one null sd.
2. **Check the MLP's geometry-dependent error.** Bin its real vs simulated detection rate by `nn_norm_ang_sep` and `nn_norm_range_sep` on mutual targets, separately for marginal and pair outcomes, to see whether the error is its rates or its missing coupling.
3. **After calibrating the pair model** (next step in `detection/brier` and `detection/ece_mc_null`), rerun this test to check that the C2ST does not get worse.

## Review notes

_Reviewer notes go here._
