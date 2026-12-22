---
run_id: 2026-12-21_201521_42134dc-dirty
status: verified
author: claude-opus-5-5
written: 2026-12-21T20:19:45
reviewed: 2026-12-21T22:40:04
---

# Analysis

## Summary

**SNR channel only.** On non-mutual targets, the link description alone gets almost all of the full model's skill: its BSS is 0.6507 against the full model's 0.6812, so it recovers 95% of the constant → full improvement. On mutual pairs it falls well short: 61% on per-target Brier and 58% on joint Brier, with a joint-Brier delta of 0.0746 [0.0643, 0.0857]. So the fidelity the full feature set adds over a link-quality abstraction sits almost entirely in multi-target situations.

**Feature-group ablations.**
- Dropping NN distance costs little on non-mutual targets (0.0007 Brier) and about 10 times as much on mutual (0.0067 per target, 0.0268 joint), as expected.
- Dropping SNR/channel costs less than expected: a pooled Brier delta of 0.0036, against 0.0042 for NN distance. Its pooled-AUROC delta CI includes 0, so the geometry stands in for much of the channel block.

After retraining every model with `scripts.train`, this run reproduces the previous run (`2026-12-20_000721_9ea1730-dirty`) exactly: every number below is unchanged.

## Against expectation

**No SNR/channel.** Expected to show the largest loss. It doesn't.
- Its non-mutual Brier delta is the largest of the three: 0.0049 [0.0034, 0.0065].
- On mutual and joint it loses less than No NN distance: per target 0.0027 [0.0007, 0.0049] against 0.0067; joint 0.0142 [0.0067, 0.0219] against 0.0268.
- Pooled AUROC drops by only 0.0028 [−0.0072, 0.0020], a CI that includes 0.
- The model keeps a clearly positive BSS: 0.4538 pooled, 0.6052 non-mutual.

The context listed "geometry carries most of what the channel features add" as the reading if the loss came out small. That is what the data show on the pooled numbers. Non-mutual AUROC falls from 0.9832 to 0.9740.

**No NN distance.** As expected:
- non-mutual: a small loss, 0.0007 [0.0001, 0.0014]
- mutual: about 10 times larger, 0.0067 [0.0052, 0.0083]
- joint Brier: the largest delta of the group ablations, 0.0268 [0.0204, 0.0329]

It also has the largest pooled-AUROC drop of the two group ablations, −0.0178 [−0.0224, −0.0135]. The mutual-branch resolution falls from 0.0441 to 0.0382. Without separation, the pair model can't tell close pairs from distant ones.

**SNR channel only.** Expected order of gaps: joint largest, then per target. Confirmed.

| branch | delta vs full [95% CI] | share of constant → full recovered |
|---|---|---|
| non-mutual Brier | 0.0020 [0.0009, 0.0031] | 0.955 |
| mutual Brier | 0.0173 [0.0147, 0.0200] | 0.611 |
| pooled Brier | 0.0109 [0.0093, 0.0125] | 0.753 |
| mutual joint Brier | 0.0746 [0.0643, 0.0857] | 0.581 |
| pooled AUROC | −0.0474 [−0.0554, −0.0391] | |

How the share is computed: 1 − delta(snr channel only) / delta(constant), using the constant's deltas against the full model in `deltas.csv`: 0.0436 non-mutual, 0.0445 mutual, 0.0441 pooled, 0.1782 joint. The same ratio comes out of the BSS columns, e.g. on mutual 0.2531 / 0.4143 = 0.611.

The context asked for a comparison with No SNR/channel:
- **Non-mutual:** SNR channel only loses *less* (0.0020 against 0.0049). For a target without a close neighbour, the link carries more than geometry plus neighbours do.
- **Mutual:** it loses far more (0.0173 against 0.0027), and on joint Brier five times more (0.0746 against 0.0142). For pairs, geometry and separation carry more than the link does.

## Effect size vs significance

The test has no p-values. The deltas use the paired scene bootstrap, so their CIs reflect the model-vs-full difference.

- **Which deltas are clear of 0:** every Brier and joint-Brier delta has a CI that excludes 0. The only CI that includes 0 is No SNR/channel's pooled AUROC. The smallest clear delta, No NN distance on non-mutual (0.0007), is real but negligible: 3% of the full model's non-mutual Brier (0.0204).
- **Fit noise:** the context puts fit-to-fit variation at about 1e-4, and every Brier delta is at least 7 times that. This is an argument, not a measurement (see Next steps).
- **Scale:** the constant → full gap is 0.0441 pooled Brier and 0.1782 joint. Against that:
  - The two group ablations each cost 8–10% of the pooled gap: 0.0036 / 0.0441 and 0.0042 / 0.0441.
  - On joint Brier they cost 8% and 15%.
  - SNR channel only costs 25% of the pooled gap and 42% of the joint gap.
- **Against the MLP:** SNR channel only's joint Brier (0.2894) is worse than the MLP's joint Brier on the same test pairs (0.2484, `detection/pair_dependence` 2026-12-21_201347). A link-only pair model does worse on pairs than an independent MLP that sees every feature. That would change a decision: a link-quality abstraction is not adequate for multi-target scenes.
- **Calibration doesn't drive the differences.** The Murphy reliability terms are at most 0.0008 for every model and branch. The differences are in resolution: mutual resolution is 0.0441 for the full model against 0.0260 for SNR channel only. So the log-loss early stopping that only SNR channel only got, which mostly affects calibration, isn't what drives its gaps.

## Change since last run

This is a rerun after retraining every model with `scripts.train`, against the previous run `2026-12-20_000721_9ea1730-dirty`. The context expected every number to match, exactly or to within about 1e-4 of fit noise.

- **Every headline number is unchanged** (change 0 on all 420 rows of the brief's change table), and `results.json` is identical to the previous run's at full precision (compared outside this record).
- **Why the hashes changed but the numbers didn't.** The constant's file is byte-identical. The four `FullClassifier` files (full model and three ablations) have new sha256 values, but every best iteration is unchanged, and the identical scores show the predictions are too. For the full model I checked directly that both boosters are identical tree for tree; the new pickle only adds a `drop_features` attribute (see `data.md`).
- **So this run measures no nondeterminism** in the retrain or the test: the same code, data and seeds gave the same models and the same scores. The fit noise the context allowed for (column order from a `set` in `load_class`) did not show up this time.

The text of Against expectation and Effect size vs significance above is carried over from the previous run's signed-off analysis, with record references updated. Because this run's `results.json` and tables are identical to that run's, every number quoted there is also this run's number.

## Concerns and anomalies

- **Expectation miss on No SNR/channel**, described above. It isn't an error in the run, but the paper's Table IV story shouldn't present the channel block as the biggest single contributor overall. That holds only on non-mutual targets.
- **Brier and AUROC disagree on non-mutual targets.** SNR channel only has a *better* non-mutual Brier than No SNR/channel (0.0224 against 0.0253) but a *worse* non-mutual AUROC (0.9484 against 0.9740). Brier on this branch is dominated by the 93% of targets that are detected, where the link-only model is sharp. AUROC weighs the ranking of the rare misses, where geometry helps. Report both when describing the non-mutual result.
- **Brier below the noise floor on non-mutual.** Every learned model's non-mutual Brier is below its noise floor, e.g. full 0.0204 against 0.0266, SNR channel only 0.0224 against 0.0257. The outcomes are more predictable than the probabilities claim, i.e. underconfident. This is the same pattern for every model, so it doesn't bias the deltas. The `detection/brier` MC null is where it should be judged.
- **Different early-stopping metric for SNR channel only**, as disclosed in the context. The resolution-driven gaps above suggest it doesn't matter here.
- **Single fit per model.** See Next steps.
- **Run from a working tree with uncommitted changes,** but only retrained model files, manifests and record pointers (`spec.json` environment.git). The code is commit `42134dc`.
- **The manifests don't record model-file hashes**, so the context's check of spec hashes against the manifests couldn't be done as written. `data.md` checks them against the files on disk instead; all match.

## Next steps

1. **Locate the mutual losses by separation.** Score No NN distance and SNR channel only through `pair_dependence`, per `nn_norm_range_sep` quartile. If their joint-Brier loss sits in q1, as the coupling penalty does, the missing input is specifically close-pair competition.
2. **Put the recovered share in the record.** Add (BS_constant − BS_model) / (BS_constant − BS_full) per branch to `table_2`, with a paired bootstrap CI, so the 95% / 61% / 58% figures can be quoted with intervals rather than computed by hand.
3. **Measure fit noise.** Retrain each ablation and the full model with two more LightGBM seeds, e.g. `seed = 7, 99`, and report the spread of each delta. That replaces the 1e-4 argument with a measurement before Table IV is finalised.
4. **Optional lower bound.** The scalar model in `models/extreme/snr_only/` (`rss_total_db` only, log-loss stopping) is still on disk. Adding it as a row would show how much of the link-only skill one number keeps.

## Review notes

_Reviewer notes go here._
