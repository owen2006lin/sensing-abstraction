---
run_id: 2026-12-21_192803_42134dc-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-21T20:19:44
reviewed: 2026-12-21T22:40:03
---

# Analysis

## Summary

On the agreed nearest-neighbour encoding, the full classifier has the lowest Brier and the highest BSS of the three models on every branch and on the pair joint (BSS 0.6812 / 0.4143 / 0.4944, joint 0.4535). The MLP trained on the same cache is weaker on mutual (BSS 0.3679, joint 0.3680), and its AUROC is below Ours' on every branch. The MC null rejects the MLP on mutual (z 4.05) and the joint (z 5.02), and rejects Ours on every branch: non-mutual underconfident (z −3.21), mutual overconfident (z 7.01), joint overconfident (z 7.86). After retraining every model with `scripts.train`, this run reproduces the previous run (`2026-12-19_232658_9ea1730-dirty`) exactly.

## Against expectation

Table III, top half (`tables/table_1.csv`, joint from `tables/scores.csv`):

| model | branch | Brier [95% CI] | BSS [95% CI] | AUROC | Brier null p |
|---|---|---|---|---|---|
| constant | non-mutual | 0.06406 [0.05764, 0.07052] | 0 | 0.5 | 0.0839 |
| constant | mutual | 0.1075 [0.1012, 0.1137] | 0 | 0.5 | 0.1459 |
| constant | pooled | 0.08931 [0.08466, 0.09375] | 0 | 0.5726 | 0.9830 |
| constant | joint | 0.3930 [0.3725, 0.4133] | 0 | – | 0.1139 |
| mlp | non-mutual | 0.02178 [0.01844, 0.02509] | 0.6601 [0.6107, 0.7058] | 0.9729 | 0.2118 |
| mlp | mutual | 0.06791 [0.06315, 0.07286] | 0.3679 [0.3380, 0.3985] | 0.8931 | 0.0020 |
| mlp | pooled | 0.04862 [0.04555, 0.05188] | 0.4556 [0.4276, 0.4837] | 0.9300 | 0.0080 |
| mlp | joint | 0.2484 [0.2322, 0.2660] | 0.3680 [0.3378, 0.3988] | – | 0.0020 |
| ours | non-mutual | 0.02042 [0.01718, 0.02357] | 0.6812 [0.6354, 0.7253] | 0.9832 | 0.0020 |
| ours | mutual | 0.06294 [0.05744, 0.06826] | 0.4143 [0.3708, 0.4559] | 0.9061 | 0.0020 |
| ours | pooled | 0.04516 [0.04177, 0.04867] | 0.4944 [0.4611, 0.5264] | 0.9336 | 0.0020 |
| ours | joint | 0.2148 [0.1969, 0.2338] | 0.4535 [0.4127, 0.4939] | – | 0.0020 |

**Ours lower Brier than both baselines on every branch, and beating the MLP.** Met on every branch and on the joint. The gaps to the MLP are 0.0014 (non-mutual), 0.0050 (mutual), 0.0035 (pooled) and 0.0336 (joint).

**BSS clearly positive, CI excluding 0.** Met for both learned models everywhere; the lowest lower bound is 0.3380 (MLP, mutual). As the context says, the size matters more than the CI: 0.41–0.68 for Ours is large.

**AUROC well above 0.5, and above the MLP.** Met: Ours 0.9832 / 0.9061 / 0.9336 against the MLP's 0.9729 / 0.8931 / 0.9300.

**Signs of a bad model.**
- No BSS CI straddles 0.
- The MLP does not match or beat Ours on any branch on Brier, BSS or AUROC. Its BSS CIs overlap Ours' on non-mutual, mutual and pooled, though, and are separate only on the joint (MLP upper 0.3988, Ours lower 0.4127).
- Both models are weaker on mutual than non-mutual (Ours BSS 0.4143 vs 0.6812, MLP 0.3679 vs 0.6601). The MLP has the same drop, so the mutual branch is harder for any model, not just a weakness of the pair model.

**Constant baseline.** BSS is 0 with CI [0, 0] and AUROC 0.5 within each branch, both by construction. Pooled AUROC is 0.5726: as the context says, it only separates the two branches. Its training rates (0.9245 non-mutual, marginal 0.8833 mutual) are close to the test rates (0.9313, 0.8776), so its reliability terms are tiny (4.6e-05 and 3.3e-05) and the MC null does not reject it on any cell (smallest p 0.0839, non-mutual, z −1.69). The context expected a small p wherever the rates differ; the differences here are too small for this sample size to detect.

**Mutual branch and the joint.** The context expected the per-target mutual columns to understate the pair model's benefit, and the joint to show it. They do: the Ours − MLP gap is 0.0050 per target on mutual and 0.0336 on the joint, and the joint is the only place the BSS CIs separate. The constant's joint BSS reference is the training pair-outcome frequencies, which already contain the average coupling. The MLP's joint BSS (0.3680) is almost exactly its per-target mutual BSS (0.3679), so its independent product gains nothing on the joint against that reference.

**MC null.** From `tables/mc_null.csv`:

| model | branch | excess | null sd | z | p |
|---|---|---|---|---|---|
| constant | non-mutual | −0.005765 | 0.00341 | −1.69 | 0.0839 |
| constant | mutual | +0.004393 | 0.00299 | +1.47 | 0.1459 |
| constant | pooled | +0.000145 | 0.00224 | +0.06 | 0.9830 |
| constant | joint | +0.01570 | 0.00984 | +1.60 | 0.1139 |
| mlp | non-mutual | −0.002184 | 0.00173 | −1.26 | 0.2118 |
| mlp | mutual | +0.008095 | 0.00200 | +4.05 | 0.0020 (floor) |
| mlp | pooled | +0.003796 | 0.00140 | +2.72 | 0.0080 |
| mlp | joint | +0.03390 | 0.00675 | +5.02 | 0.0020 (floor) |
| ours | non-mutual | −0.006147 | 0.00192 | −3.21 | 0.0020 (floor) |
| ours | mutual | +0.01322 | 0.00189 | +7.01 | 0.0020 (floor) |
| ours | pooled | +0.005121 | 0.00132 | +3.88 | 0.0020 (floor) |
| ours | joint | +0.04975 | 0.00633 | +7.86 | 0.0020 (floor) |

- **Ours** is underconfident on non-mutual and overconfident on mutual and the joint. The two branch errors no longer cancel on pooled (z 3.88), because the non-mutual error is about half the mutual one.
- **The MLP** passes on non-mutual (p 0.2118) and fails on mutual and the joint, both overconfident. Its joint null tests calibration and independence together, so this rejects "two independent targets at the MLP's marginals" as the source of the pair outcomes.

## Effect size vs significance

Six cells are at the two-sided floor 2/1001 = 0.0020 (computed notes): MLP mutual and joint, and Ours non-mutual, mutual, pooled and joint. For those, z and the excess carry the comparison.

- **Ours, mutual and joint.** Excess +0.01322 per target (7 null sds) and +0.04975 on the joint (23% of the observed 0.2148). The mutual excess is about 2.6 times the Ours − MLP Brier gap on mutual (0.0050), and about 30% of the constant → Ours gain on mutual (0.1075 − 0.0629 = 0.0445). That is large enough to matter for a simulator that samples from these probabilities.
- **Ours, non-mutual.** Excess −0.006147 (z −3.21): about 14% of the constant → Ours gain there (0.0436). Real, but half the size of the mutual error.
- **MLP, mutual.** Excess +0.008095 (z 4.05), smaller than Ours' +0.01322. So on mutual the MLP is less miscalibrated but has less resolution (Murphy resolution 0.03692 vs 0.0441), which is why its Brier is still higher.
- **MLP, pooled: p 0.0080, z 2.72.** It would not survive a Bonferroni correction over the 12 cells (0.05 / 12 ≈ 0.0042). It follows from the mutual rejection.
- **Constant.** Nothing is rejected, and its largest |z| is 1.69. Its rates are close enough to the test rates that its Brier is essentially its uncertainty term on every branch.
- **Brier CIs.** The per-target Ours − MLP gaps on non-mutual (0.0014) and pooled (0.0035) are smaller than the CI widths (about 0.006–0.007), so on Brier alone they would not settle the ranking. The joint gap (0.0336) is larger than either CI's half-width.

## Change since last run

This is a rerun after retraining every model with `scripts.train`, against the previous run `2026-12-19_232658_9ea1730-dirty`. The context expected every number to match, exactly or to within about 1e-4 of fit noise.

- **Every headline number is unchanged** (change 0 on all 264 rows of the brief's change table), and `results.json` is identical to the previous run's at full precision (compared outside this record).
- **Why the hashes changed but the numbers didn't.** The MLP and constant files are byte-identical to the previous ones. The full classifier's file has a new sha256 (`3f6b34ab…` against `42dae818…`), but both of its boosters are identical tree for tree; the new pickle only adds a `drop_features` attribute (see `data.md`).
- **So this run measures no nondeterminism** in the retrain or the test: the same code, data and seeds gave the same models and the same scores. The fit noise the context allowed for (column order from a `set` in `load_class`) did not show up this time.

The text of Against expectation and Effect size vs significance above is carried over from the previous run's signed-off analysis, with record references updated. Because this run's `results.json` and tables are identical to that run's, every number quoted there is also this run's number.

## Concerns and anomalies

- **Nearest-neighbour encoding (for the run details and appendix only, not the current write-up).**
  - **The agreed design** fills a missing nearest neighbour with extreme values, so isolated targets (single-target drops) are treated as the most separated.
  - **The original tests used mean values, which was incorrect.** `load_raw()` turned NaN into null before that fill ran, so the old cache stored nulls. The MLP filled them with the training mean plus a missing-value flag; the full classifier learned its own handling of missing values.
  - **The MLP performed better with the mean and flags** (previous run: mutual Brier 0.06246, joint 0.2240, MC null passing everywhere) than with the agreed encoding here (0.06791, 0.2484, rejected on mutual and joint). But mean imputation with a flag is not the agreed design and isn't physically consistent: it places an isolated target at an average neighbour separation and makes isolation a separate category instead of the limit of large separation.
  - **The agreed encoding settles it.** These are the numbers to report. Exploring the other direction is future work, not now.
- **Ours' pair model is its largest error.** Mutual overconfidence (z 7.01) and joint overconfidence (z 7.86) are unchanged from every earlier run and now drive the pooled rejection.
- **The MLP's ranking depends on the encoding.** Under the agreed encoding it trails Ours everywhere. The paper should say which encoding the MLP used.
- **Murphy decomposition:** the reconstruction gap is at most 4.03e-03 (computed notes), so the reliability and resolution terms are rough guides.
- **Run from a working tree with uncommitted changes,** but only retrained model files, manifests and record pointers (`spec.json` environment.git). The code is commit `42134dc`.
- **The manifests don't record model-file hashes**, so the context's check of spec hashes against the manifests couldn't be done as written. `data.md` checks them against the files on disk instead; all match.

## Next steps

1. **Address the pair model's mutual overconfidence.** For example, fit a temperature on the full classifier's early-stopping pairs and rerun this test. Success would be the mutual excess (+0.01322) and joint excess (+0.04975) moving inside their null ranges without losing the joint BSS lead.
2. **Add a paired Ours − MLP bootstrap CI** for the Brier difference on each branch and the joint, from the resamples `score_models` already draws, to settle the non-mutual and pooled gaps that sit inside the individual CIs.
3. **Future work, not now:** encodings or input transforms that suit the MLP (e.g. `log1p` on the separations), and several MLP seeds to put a spread on its mutual Brier.

## Review notes

_Reviewer notes go here._
