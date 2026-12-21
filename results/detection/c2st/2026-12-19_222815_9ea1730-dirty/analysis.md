---
run_id: 2026-12-19_222815_9ea1730-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-19T22:29:58
reviewed: 2026-12-19T22:34:13
---

# Analysis

## Summary

All three models can be told apart from the real detections: each observed AUC is above all 50 of its null AUCs, so every p sits at the floor 0.0196. The full classifier is by far the hardest to tell apart, with AUC 0.5096, compared with 0.5320 for the MLP and 0.6176 for the constant. On this test, Ours' simulated detections are closer to the real ones than the MLP's. That is the opposite of the ECE ranking from the 2026-12-19 runs, where the MLP was better calibrated.

## Against expectation

**Effect size.** Following the user's instruction after sign-off, this analysis reads the AUC itself, not `auc_excess` as the context says (see Concerns). The null AUCs give the scale: their means are 0.4999 (constant), 0.5004 (mlp) and 0.5004 (full classifier), and their standard deviations over the 50 draws, computed from `c2st_null_aucs.csv`, are 0.0030, 0.0028 and 0.0023.

**A good model vs a bad model.** No model has an AUC inside its null range:

| model | AUC | accuracy | null range (50 draws) | null 95th pct | p |
|---|---|---|---|---|---|
| constant | 0.6176 | 0.5771 | [0.4949, 0.5075] | 0.5052 | 0.0196 |
| mlp | 0.5320 | 0.5169 | [0.4956, 0.5081] | 0.5055 | 0.0196 |
| full classifier | 0.5096 | 0.5051 | [0.4936, 0.5059] | 0.5033 | 0.0196 |

Ours is 0.0037 above its largest null AUC and the MLP 0.0239 above its own. So Ours is detectably different from the real data, but only just. The MLP is clearly different.

**Constant.** As expected it is the most separated, at AUC 0.6176. That confirms the discriminator is strong enough to judge the learned models. Its gain is highest on `rss_max` (4,886), `nn_norm_range_sep` (2,979), `nn_norm_ang_sep` (2,436) and `rss_total_db` (1,937), followed by `detected` (rank 5 of 23) and `nn_detected` (rank 6). This is the expected pattern for a model that ignores features: real detections depend on signal strength and neighbour separation, and simulated ones don't.

**Ours vs MLP.** The context set out what each outcome would mean. The C2ST ranks Ours better: its AUC is 0.0224 lower than the MLP's, which is about 8–10 null standard deviations. That is far more than one real-vs-simulated draw could produce by chance (see Effect size). By the context's reading, this is a difference the Brier and ECE averages did not show.
- The ECE run (`ece_mc_null` 2026-12-19_212953) has the MLP better calibrated on non-mutual (ECE 0.007823 vs 0.01585) and mutual (0.01195 vs 0.01558).
- The brier run (2026-12-19_212853) has Ours ahead on the pair joint (joint Brier 0.2148 vs 0.2240), and the MLP's independent joint consistent with its own null (p 0.6274).

**Where the MLP's difference lies.** The importance plots don't point at one place.
- **`nn_detected`** was the context's marker for a coupling error. It ranks 11 of 23 for the MLP and 16 of 23 for Ours. `detected` ranks 10 and 14. Both rank somewhat higher for the MLP, which fits a coupling or rate error, but neither stands out.
- **Top features.** For both learned models the two neighbour-separation features lead: the MLP has `nn_norm_ang_sep` 1,270 and `nn_norm_range_sep` 1,190; Ours has 919 and 916. Then come `abs_frac_v`, `abs_frac_u` and `rss_max`, at similar levels for both.
- **Reading gain in a C2ST.** Real and simulated copies share identical features, so gain on a feature can only come from splits that combine it with `detected` or `nn_detected`. High gain on the neighbour-separation features therefore says the MLP's errors sit in particular neighbour geometries. Whether that comes from the missing pair coupling or from its marginal rates there, gain alone can't say.

**Significance.** As the context predicted, all three p-values are at the floor 1/51 ≈ 0.0196, so p can't rank the models. The AUC does.

## Effect size vs significance

- **Every p is at the floor 0.0196.** This is because each observed AUC is above all 50 null AUCs, and 50 replications can't give a smaller p. A larger `n_null` would lower the floor but not change the ranking, since even Ours is outside its null range.
- **How large are the effects?** For a sense of scale, the accuracy at 0.5 shows how often the discriminator labels a row correctly: 57.7% for the constant, 51.7% for the MLP, 50.5% for Ours, against 50% by chance.
  - **The MLP's** AUC of 0.5320 is a small effect in absolute terms. But with detection rates around 0.9, few labels differ between a good and a bad simulation, so it is 0.0239 beyond anything its null produced.
  - **Ours'** 0.5096 is 0.0037 beyond its null maximum, about 1.6 null standard deviations above the null's upper edge. It is a real but small difference.
- **Would it change a decision?** Yes, for the Ours-vs-MLP comparison. The ranking is the reverse of ECE, and the gap of 0.0224 is far larger than the draw-to-draw noise of about 0.002–0.003 that one observed draw carries. For whether Ours "passes", it would not: Ours is detectably different, but by a margin a different simulated draw could shrink.

## Change since last run

None. This is the first run of this test.

## Concerns and anomalies

- **The frozen `context.md` names a different effect size from the one reported here.** It lists `auc_excess` and `auc_minus_half` in the `c2st` table and calls `auc_excess` the effect size. The user signed off the context, then asked for the AUC to be reported instead, so the code no longer writes those two columns. This analysis follows the user's instruction. The source context `src/evaluation/contexts/detection/c2st.md` should be updated to match before the next run.
- **One observed draw per model.** Each observed AUC comes from a single simulated draw. The null standard deviations of 0.0023–0.0030 measure that draw-to-draw noise. Ours' margin over its null maximum (0.0037) is only slightly larger than that, so another draw could put Ours inside its null range. The MLP's margin (0.0239) and the Ours-vs-MLP gap (0.0224) are not at risk from draw noise.
- **The rankings disagree across tests, and this run alone can't explain why.** C2ST sees the joint of a target and its partner and local regions of feature space. ECE sees binned marginal averages, which can cancel within a bin. Both results can hold at once: Ours has the larger average bias per bin, while the MLP is further off in some feature regions or in the pair coupling. The importance plots hint at neighbour geometry but don't separate these two explanations.
- **Gain isn't comparable across models.** Total gain grows with how separable the two samples are: the constant's top feature has 4,886, the learned models' about 900–1,300. Compare ranks within a model, not gain values across models.
- **The ECE and brier runs cited here used a different constant.** They used the one-rate `ConstantClassifier`, not this run's per-branch constant, and are still awaiting review. Their MLP and full classifier files (sha256 `3aded44c…`, `fae93567…`) are the same as in this run, so the Ours-vs-MLP comparison is like for like.
- **Run from a working tree with uncommitted changes** (`spec.json` environment.git).

## Next steps

- **Break the C2ST AUC down by branch.** Compute the AUC of the stored out-of-fold discriminator scores separately for non-mutual and mutual rows (the `C2ST.oof` the suite already computes, masked with `partner >= 0`). If the MLP's excess is concentrated on mutual rows, the missing pair coupling is the cause. If not, its marginal rates in some feature regions are.
- **Rerun without `nn_detected` as an ablation.** Drop it from `c2st_frame` and rerun all three models. If the MLP's AUC falls to about Ours' level, the gap is the pair coupling.
- **Average several observed draws.** Repeat the real-vs-simulated fit for, say, 10 draws per model and report their mean AUC. That would settle whether Ours' AUC is really above its null range, since its margin is currently about 1.6 null standard deviations.
- **Update the context.** Make `src/evaluation/contexts/detection/c2st.md` describe the AUC as the effect size and the table's actual columns, then mark it drafted again for sign-off.

## Review notes

_Reviewer notes go here._
