---
run_id: 2026-12-19_230828_9ea1730-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-19T23:18:45
reviewed: 2026-12-19T23:19:17
---

# Analysis

## Summary

With isolated targets encoded as maximum separation, as designed in July, the full classifier improves on non-mutual targets:
- its ECE there falls from 0.01585 to 0.008651, now inside its null range (p 0.080)
- its underconfidence there halves (Brier null z from −5.22 to −3.21)
- its non-mutual Brier falls to 0.02042, and its C2ST AUC to 0.5079

Its mutual branch is unchanged, and still overconfident (z 7.01). The MLP trained on the same cache is worse on mutual than the mean-imputed, flagged MLP, so Ours now leads it on Brier, AUROC and C2ST on every branch. The MLP keeps the better ECE on non-mutual and mutual, and is level with Ours pooled.

## Against expectation

**Effect sizes.** As the context sets out, this reads the Brier and BSS (with the Brier null's excess and z), the ECE, and the C2ST AUC.

**Ours.** The context expected little change, or an improvement, on non-mutual if isolation really behaves like maximum separation, and essentially no change on mutual. That is what happened. The comparison is with the same model trained on the null cache (`combined_detection` 2026-12-19_224802, identical to the separate runs):

| full classifier | null cache (learned missing handling) | extreme fill |
|---|---|---|
| non-mutual Brier | 0.02096 | 0.02042 [0.01718, 0.02357] |
| non-mutual AUROC | 0.9838 | 0.9832 |
| non-mutual reliability / resolution | 0.000457 / 0.03947 | 0.000112 / 0.03968 |
| non-mutual ECE (p) | 0.01585 (0.0010, floor) | 0.008651 (0.080) |
| non-mutual Brier null excess (z) | −0.01129 (−5.22) | −0.006147 (−3.21) |
| mutual Brier / ECE / null z | 0.06294 / 0.01558 / 7.01 | 0.06294 / 0.01558 / 7.01 |
| pooled Brier / AUROC | 0.04538 / 0.9287 | 0.04516 / 0.9336 |
| pooled ECE (p) | 0.007512 (0.031) | 0.007083 (0.038) |
| pooled Brier null excess (z, p) | +0.002969 (2.13, 0.040) | +0.005121 (3.88, 0.0020) |
| joint Brier | 0.2148 | 0.2148 |
| C2ST AUC | 0.5096 | 0.5079 |

- **The gain is calibration, not discrimination.** Non-mutual reliability falls by about three quarters while resolution and AUROC barely move. The model now predicts isolated targets' detection rates more accurately, without ranking them any differently.
- **Mutual is identical to four significant figures on every metric,** as expected: the pair model's inputs didn't change and its best iteration stayed 174.
- **Pooled discrimination improves.** AUROC rises from 0.9287 to 0.9336, because the non-mutual probabilities now sit better relative to the mutual ones.
- **The pooled Brier null now rejects more strongly** (z 3.88, at the floor, against 2.13). Before, non-mutual underconfidence partly cancelled mutual overconfidence on the pooled branch. With the non-mutual error halved, less of the mutual overconfidence is cancelled.
- **The C2ST no longer singles out neighbour geometry for Ours.** In `combined_detection`, `nn_norm_ang_sep` and `nn_norm_range_sep` were its discriminator's top two features by gain (919 and 916). Here they rank 7th (735) and 10th (677), behind `abs_frac_v` (896), `abs_frac_u`, `bistatic_range_m`, `az_off_boresight` and `rx_elevation_deg`.

**MLP.** The context expected the 1000.0 fill to squeeze the real separations in the MLP's scaler at least as much as the max fill did, costing it mutual resolution. It did. The three MLP variants (mean imputed with flags in the separate runs, max filled in `combined_detection`, extreme fill here):

| MLP | mean + flag | max fill | extreme fill |
|---|---|---|---|
| non-mutual Brier | 0.02186 | 0.02236 | 0.02178 [0.01844, 0.02509] |
| mutual Brier | 0.06246 | 0.06759 | 0.06791 [0.06315, 0.07286] |
| pooled Brier | 0.04548 | 0.04868 | 0.04862 [0.04555, 0.05188] |
| joint Brier | 0.2240 | 0.2468 | 0.2484 |
| AUROC non-mutual / mutual / pooled | 0.9757 / 0.9162 / 0.9436 | 0.9712 / 0.8981 / 0.9329 | 0.9729 / 0.8931 / 0.9300 |
| mutual resolution | 0.04374 | 0.03717 | 0.03692 |
| ECE non-mutual / mutual / pooled | 0.007823 / 0.01195 / 0.005471 | 0.006309 / 0.01218 / 0.008318 | 0.004983 / 0.01258 / 0.007052 |
| C2ST AUC | 0.5320 | 0.5420 | 0.5434 |

- **Mutual** is the worst of the three: Brier 0.06791, resolution 0.03692, AUROC 0.8931. That is consistent with the squeezing explanation, which this run supports but does not measure directly.
- **Non-mutual** is the MLP's best of the three: Brier 0.02178, ECE 0.004983 (p 0.63, inside its null range).
- **The Brier null** now rejects the MLP on mutual (excess +0.008095, z 4.05), pooled (+0.003796, z 2.72, p 0.0080) and joint (+0.0339, z 5.02). It is consistent with its null on non-mutual (z −1.26, p 0.21).

**Constant.** Brier, BSS and ECE are identical to `combined_detection`, as expected for a byte-identical file on the same split. That also confirms the data and split are unchanged for everything the constant sees. Its C2ST AUC differs slightly: 0.6174 here, 0.6176 there. The context said that for the tree discriminator, 1000.0 and null are interchangeable. That is not exactly true: LightGBM puts nulls in a separate bin, and with the fill the isolated targets share a value bin instead. So the discriminator's fits change a little even though the constant's simulated labels don't. The size of that change (0.0003) is far below the gaps between models.

**Ours vs MLP:**
- Ours has the lower Brier on every branch (0.02042 vs 0.02178, 0.06294 vs 0.06791, 0.04516 vs 0.04862, joint 0.2148 vs 0.2484).
- Ours has the higher AUROC on every branch (0.9832 vs 0.9729, 0.9061 vs 0.8931, 0.9336 vs 0.9300) and the lower C2ST AUC (0.5079 vs 0.5434).
- BSS: Ours 0.6812 / 0.4143 / 0.4944 / joint 0.4535; MLP 0.6601 / 0.3679 / 0.4556 / 0.3680. The CIs overlap on non-mutual, mutual and pooled, and are separate on the joint (MLP [0.3378, 0.3988], Ours [0.4127, 0.4939]).
- On ECE the MLP is better on non-mutual (0.004983 vs 0.008651) and mutual (0.01258 vs 0.01558), and the two are level pooled (0.007052 vs 0.007083).

**Significance.** Many p-values are at their floors, so the effect sizes above carry the comparison. Two of Ours' cells left the floor in this run: non-mutual ECE (p 0.080) and non-mutual Brier null (z −3.21 is still at the floor 0.0020, but with a smaller excess).

## Effect size vs significance

- **Ours, non-mutual.**
  - ECE fell by 0.0072, about 0.7 percentage points of average binned bias. That takes it from the floor to inside its null range, which is the change that matters for a simulator sampling these probabilities.
  - The Brier null excess fell from −0.01129 to −0.006147. Ours is still underconfident on non-mutual, at about half the earlier size.
  - The non-mutual Brier change (−0.00054) is small next to its CI width (about 0.006), so on Brier alone this would read as noise. The calibration terms show it isn't.
- **Ours, mutual.** Unchanged: excess +0.01322 (z 7.01) and ECE 0.01558 at the floor. The pair model's overconfidence is now Ours' largest single error.
- **MLP, mutual.** Compared with the mean-imputed, flagged MLP, mutual Brier rose by 0.0055 and joint Brier by 0.0244. Its mutual Brier CI [0.06315, 0.07286] lies entirely above the flagged MLP's 0.06246.
- **Ours vs MLP.** Brier gaps: 0.0014 non-mutual, 0.0050 mutual, 0.0035 pooled, 0.0336 joint. C2ST AUC gap: 0.0355. With null spreads around 0.0025, that is far beyond draw noise.
  - Against the mean-imputed, flagged MLP, Ours would still trail on mutual Brier (0.06294 vs 0.06246) and pooled AUROC (0.9336 vs 0.9436), on numbers from different runs.
  - So the ranking depends on which MLP is the baseline. Under the designed encoding, the matched MLP is the one in this run.

## Change since last run

This is the first run of `combined_extreme`. Against the earlier records:
- **Real changes:**
  - Ours' non-mutual and pooled rows, from the new cache and the retrained independent model.
  - Every MLP row, from the new model fit on the new cache.
- **Unchanged:**
  - Ours' mutual and joint rows: the pair model's predictions are the same to four significant figures.
  - The constant's Brier and ECE rows: the same file on the same split.
- **Run-to-run variation:** the constant's C2ST AUC (0.6174 vs 0.6176) is the only change without a model change. It comes from the discriminator seeing 1000.0 where it saw null, and gives a scale (about 0.0003) for how much the C2ST moves when only its inputs' encoding changes.

## Concerns and anomalies

- **Nearest-neighbour encoding (for the run details and appendix only, not the current write-up).**
  - **The agreed design.** The idea originally settled on, in July before this repo, fills a missing nearest neighbour with extreme values. Isolated targets, i.e. single-target drops, get "infinitely far" separations, so isolation is treated as the most separation (`src/feature_building/nn.py`).
  - **The original tests used mean values, which was incorrect.** `load_raw()` turned NaN into null before that fill ran, so the feature cache stored nulls. The MLP baselines then filled them with the training mean plus a missing-value flag, and the full classifier learned its own handling of missing values. Neither is the agreed design.
  - **The MLP did better with the mean and flags than with the agreed encoding:**

    | MLP | mean + flag | agreed (extreme) fill |
    |---|---|---|
    | mutual Brier | 0.06246 | 0.06791 |
    | pooled Brier | 0.04548 | 0.04862 |
    | joint Brier | 0.2240 | 0.2484 |
    | C2ST AUC | 0.5320 | 0.5434 |

    The mean-and-flag numbers come from `detection/brier` 2026-12-19_212853 and `detection/c2st` 2026-12-19_222815, the extreme-fill numbers from `detection/combined_extreme` 2026-12-19_230828. But mean imputation with a flag is not the agreed design, and it is not physically consistent. It places an isolated target at an average neighbour separation, and it makes isolation a separate category instead of the limit of large separation.
  - **The agreed encoding settles it.** This run uses the agreed encoding for every model, so its numbers are the ones to report. Exploring the other direction (flags, mean imputation, or input transforms that help the MLP) is future work, not part of the current results.
- **Retraining and the new fill are confounded.** Each of Ours and the MLP is a single new fit, so its change mixes the effect of the fill with ordinary refit variation. For Ours the retrain is deterministic, and the pair model's unchanged results suggest refit noise is small. For the MLP, one seed can't separate the two.
- **The context's claim about the tree discriminator was slightly wrong.** It said 1000.0 and null are interchangeable for it. The constant's C2ST AUC moved by 0.0003 with an identical model, so they are not exactly interchangeable. The effect is negligible next to the gaps between models.
- **Ours' pair model is now its weakest point.** Mutual overconfidence (Brier null z 7.01, joint z 7.86, ECE 0.01558) is unchanged and now drives the pooled rejection (z 3.88).
- **The MLP baseline gets worse under the designed encoding.** As a baseline it now favours Ours more than the mean-imputed, flagged MLP did. That is the fair matched comparison under the July design, but the paper should say which encoding the MLP used.
- **Old and new are side by side.** The current cache, `models/full_classifier.joblib` and the baselines that the separate tests read are still the null versions. The separate tests' records and this one describe different data.
- **Run from a working tree with uncommitted changes** (`spec.json` environment.git).

## Next steps

- **Promote the extreme-fill cache and models (agreed by the user).** Point `CACHE_PATH`, `MODEL_PATH`, `BRANCH_RATE_PATH` and `MLP_PATH` at them (or rebuild `data/feature_cache/` with the fixed `nn.py`), then rerun the separate brier, ECE and C2ST tests so their records match. `scripts/train.py --rebuild-features` will rebuild into `data/feature_cache/` with the fill applied.
- **Address the pair model's mutual overconfidence next.** For example, compare its early-stopping set and best iteration (174) with the independent model's. Or test a temperature scaled on the early-stopping pairs, scored with the same Brier null and ECE on mutual.
- **Future work, not now: give the MLP an input transform suited to the encoding,** for example `log1p` on the two separations before scaling, which keeps 1000.0 as "farthest" without squeezing the real range. Then check whether its mutual resolution returns to the flagged version's 0.04374.
- **Future work, not now: fit 5 seeds of the MLP** on this cache to put a spread on its mutual Brier.

## Review notes

_Reviewer notes go here._
