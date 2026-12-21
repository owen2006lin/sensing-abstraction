---
run_id: 2026-12-19_224802_9ea1730-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-19T23:18:44
reviewed: 2026-12-19T23:19:22
---

# Analysis

## Summary

Max filling the MLP's neighbour separations made it worse, not better. Its Brier rose on every branch: pooled 0.04868, against 0.04548 for the mean-imputed MLP. Its AUROC fell, it now fails the Brier MC null on mutual and on the pair joint, and its C2ST AUC rose from 0.5320 to 0.5420. With this MLP, Ours has the lower Brier, the higher BSS and the lower C2ST AUC on every comparison. The MLP is still better calibrated by ECE on the non-mutual and mutual branches. The constant and the full classifier reproduce their earlier runs exactly.

## Against expectation

**Effect sizes.** As the context sets out, this reads the Brier and BSS (with the Brier null's excess and z), the ECE, and the C2ST AUC.

**What the max fill was expected to change.** The context expected a small change, mostly on non-mutual and pooled, because only non-mutual targets have null separations. The result goes the other way: the largest change is on **mutual**, where no input changed. The MLP before and after (the earlier rows are from `detection/brier` 2026-12-19_212853, `detection/ece_mc_null` 2026-12-19_212953 and `detection/c2st` 2026-12-19_222815, which used the mean-imputed `MLP.joblib`):

| MLP | non-mutual | mutual | pooled | joint |
|---|---|---|---|---|
| Brier, mean imputed | 0.02186 | 0.06246 | 0.04548 | 0.2240 |
| Brier, max filled | 0.02236 [0.01902, 0.02547] | 0.06759 [0.06303, 0.07248] | 0.04868 [0.04558, 0.05189] | 0.2468 [0.2307, 0.2643] |
| AUROC, mean imputed | 0.9757 | 0.9162 | 0.9436 | – |
| AUROC, max filled | 0.9712 | 0.8981 | 0.9329 | – |
| Murphy resolution, mean imputed | 0.03902 | 0.04374 | 0.04258 | – |
| Murphy resolution, max filled | 0.03871 | 0.03717 | 0.03871 | – |
| ECE, mean imputed | 0.007823 | 0.01195 | 0.005471 | – |
| ECE, max filled | 0.006309 | 0.01218 | 0.008318 | – |

- **Mutual.** The mutual Brier rose by 0.0051. The max-filled mutual CI [0.06303, 0.07248] lies entirely above the mean-imputed point estimate 0.06246. Mutual resolution fell from 0.04374 to 0.03717, so the MLP lost discrimination on mutual targets, which matches its mutual AUROC falling from 0.9162 to 0.8981.
- **Non-mutual.** Calibration improved slightly: reliability fell from 0.000225 to 0.0000986, and ECE from 0.007823 to 0.006309. But resolution and AUROC dropped a little, so the Brier still rose, by 0.0005.

The context said a change larger than the MLP–Ours gap would mean the mean imputation had been hurting the old MLP. A change that large did happen, but in the opposite direction: the max fill hurts this MLP.

**A likely mechanism.** This is an interpretation, not something the record measured. The fill values (534.78 and 10.21, `spec.json` MLP `fitted.fill_values`) sit at the very top of each column, and about a fifth of the training rows get them (7,965 single-target train rows out of 40,085). The `StandardScaler` that follows divides by the column's standard deviation, which these rows inflate. So the real separations of targets that do have a neighbour, including every mutual target, get squeezed into a narrow band of the network's input. The flags in the mean-imputed version separated "no neighbour" without changing how real separations were scaled. That fits resolution dropping most on mutual, the branch whose predictions depend most on separation.

**Brier against the constant.** BSS against the paper's Constant:

| | non-mutual | mutual | pooled | joint |
|---|---|---|---|---|
| mlp | 0.6509 [0.6055, 0.6949] | 0.3710 [0.3424, 0.4005] | 0.4549 [0.4288, 0.4816] | 0.3721 [0.3434, 0.4001] |
| full classifier | 0.6728 [0.6279, 0.7166] | 0.4143 [0.3708, 0.4559] | 0.4918 [0.4592, 0.5237] | 0.4535 [0.4127, 0.4939] |

- Ours has the higher BSS on every branch, and its AUROC is higher on non-mutual (0.9838 vs 0.9712) and mutual (0.9061 vs 0.8981).
- On pooled, the AUROCs are close: Ours 0.9287 [0.9174, 0.9393], MLP 0.9329 [0.9249, 0.9403].
- The two models' CIs overlap on every branch except the joint. The record has no paired Ours-minus-MLP CI.

**Brier MC null:**
- **The max-filled MLP** is now overconfident on mutual and on the pair joint:
  - mutual: excess +0.005007, z 2.45, p 0.012
  - joint: excess +0.02232, z 3.19, p 0.0040
  - non-mutual (z −1.31, p 0.20) and pooled (z 1.42, p 0.15) are consistent with its null
  - The mean-imputed MLP passed on every cell, with p from 0.627 to 0.993.
- **Ours** is unchanged:
  - non-mutual: underconfident, excess −0.01129, z −5.22
  - mutual: overconfident, excess +0.01322, z 7.01
  - joint: excess +0.04975, z 7.86
  - all three at the floor 0.0020; pooled p 0.040
- **The constant** is consistent with its null on every cell, with p from 0.084 to 0.983. Its per-branch rates are close to the test branches' rates.

**ECE:**
- **Non-mutual:** the max-filled MLP is the best calibrated model, at 0.006309. That is inside its null range (p 0.27, null 95th percentile 0.008203).
- **Mutual:** 0.01218, borderline (p 0.046, null 95th percentile 0.01198).
- **Pooled:** 0.008318, now above its null's 95th percentile (p 0.029). The mean-imputed MLP had 0.005471 with p 0.357.
- **Ours** is unchanged: 0.01585 and 0.01558 on non-mutual and mutual, both at the floor 0.0010, and 0.007512 pooled (p 0.031). So the MLP is still better calibrated than Ours on both branches, while Ours is now slightly better pooled (0.007512 vs 0.008318).
- **The constant** has ECE 0.0269 / 0.05414 / 0.03495, all at the floor.

**C2ST:**
- **Constant** 0.6176, **max-filled MLP** 0.5420, **Ours** 0.5096. All three are above their full null ranges and at the floor 0.0196.
- The MLP's AUC rose from 0.5320 to 0.5420, which is 0.0366 above its null maximum of 0.5054. Ours is still 0.0037 above its own null maximum.
- The context expected that if isolated targets explained the old MLP's C2ST gap, the max fill would move the MLP toward Ours and lower the gain of `nn_norm_*` and `n_targets`. Neither happened. The top two features gained weight (`nn_norm_ang_sep` 1,446, `nn_norm_range_sep` 1,315, against 1,270 and 1,190 in the C2ST run). `n_targets` rose from 129 to 166 but stays rank 21 of 23. `nn_detected` ranks 10 and `detected` 12.
- The discriminator therefore separates the max-filled MLP mainly along neighbour separation, which fits the squeezed-scale mechanism above.

**Significance.** As expected, many p-values are at their floors (Ours on four cells, the constant's ECE, every C2ST). The effect sizes above carry the comparison.

## Effect size vs significance

- **Brier.**
  - The MLP's changes are 0.0005 on non-mutual, 0.0051 on mutual, 0.0032 pooled and 0.0228 on the joint.
  - For scale, Ours' lead over the max-filled MLP is 0.0014, 0.0047, 0.0033 and 0.0320.
  - So the fill moved the MLP by about as much as the whole Ours-vs-MLP gap. That decides which model ranks first, though both remain far better than the constant (BSS 0.37–0.67).
- **Brier null.** The max-filled MLP's new rejections, mutual p 0.012 and joint p 0.0040, are not at the floor. Their excesses (+0.0050 and +0.0223) are less than half of Ours' on the same cells (+0.0132 and +0.0498). So the max-filled MLP is overconfident on pairs too, but less so than Ours.
- **ECE.**
  - The differences are a few thousandths: the MLP's non-mutual ECE fell by 0.0015 and its pooled ECE rose by 0.0028.
  - The MLP's mutual p of 0.046 is right at the threshold. Across 9 ECE cells it would not survive a multiple-comparison correction.
  - Ours' ECE gap to the MLP is still about a percentage point on non-mutual (0.0159 vs 0.0063), which matters more than these shifts.
- **C2ST.** All three are at the floor, so p can't rank them. The AUCs can: 0.5420 for the MLP against 0.5096 for Ours is a gap of 0.0324, about 12 null standard deviations given null spreads of about 0.0025. This is not draw-to-draw noise.

## Change since last run

This is the first run of `combined_detection`. Against the separate tests' latest runs:
- **Full classifier:** identical on every number compared: Brier, BSS inputs, AUROC, Brier null, ECE and C2ST AUC 0.5096. The pipeline is deterministic for this model.
- **Constant:**
  - Its C2ST AUC 0.6176 is identical to `detection/c2st` 2026-12-19_222815, which used the same file.
  - Its Brier and ECE rows differ from the earlier brier and ECE runs only because those used the one-rate `ConstantClassifier`. This run's values (Brier 0.06406 / 0.1075 / 0.08931, pooled AUROC 0.5726, pooled ECE 0.03495) match the paper's Table I Constant column.
- **MLP:** every change is listed under Against expectation. Each is a real model change (a different file), not run-to-run noise. Part of it may be refit variation, not the fill itself (see Concerns).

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
  - **The agreed encoding settles it.** This run's MLP used the training max without flags, which is neither the agreed encoding nor the original mean imputation. `detection/combined_extreme` 2026-12-19_230828 uses the agreed encoding for every model and supersedes this run for reporting. Exploring the other direction (flags, mean imputation, or input transforms that help the MLP) is future work, not part of the current results.
- **One refit can't separate the fill from refit noise.** `MLP_maxfill.joblib` is a single new fit with 21 inputs instead of 23, so its optimisation path differs from the old MLP's. The 33 epochs it ran (console output) also differ from the old fit's. Some of the change could come from refitting rather than the fill. But the mutual Brier CI excludes the old value, and the drop is concentrated where the scaling mechanism predicts, which points to the fill.
- **The mechanism is inferred, not measured.** The record doesn't store the scaler's statistics, so the squeezed-scale explanation is an interpretation based on the fill values and the share of single-target rows.
- **The MLP now improves on non-mutual calibration but worsens pooled calibration.** Non-mutual ECE got better while pooled got worse, which means the two branches' errors now combine differently in the pooled bins. Pooled ECE alone shouldn't be read as the MLP's calibration.
- **Ours still fails its own nulls hardest.** Brier null z −5.22 / +7.01 / +7.86, and ECE at the floor on both branches. Its lead on Brier and C2ST over this MLP doesn't change that its probabilities are miscalibrated in opposite directions on the two branches.
- **Run from a working tree with uncommitted changes** (`spec.json` environment.git).

## Next steps

- **Future work, not now: test the scaling explanation directly.** Fit a third MLP variant that fills with the max and keeps the missing-value flags, or that fills with the max of the *standardized* column (i.e. after scaling). Compare its mutual Brier and resolution with both runs here. If the mutual loss disappears, the squeezed scale was the cause.
- **Future work, not now: separate the fill from refit noise.** Fit each MLP variant with 5 seeds (`random_state` 0–4) and compare the spread of mutual Brier within each variant to the gap between them.
- **Superseded: use the MLP trained on the extreme-fill cache as B4.** `MLP.joblib` (mean imputed, flagged) is the stronger baseline on every Brier and AUROC cell here, but it does not use the agreed encoding (see Concerns). `detection/combined_extreme` 2026-12-19_230828 replaces this run for reporting.
- **Add a paired Ours-minus-MLP bootstrap CI** to the Brier part (same resamples, difference per resample). That would show whether Ours' lead holds per branch rather than relying on overlapping single-model CIs.

## Review notes

_Reviewer notes go here._
