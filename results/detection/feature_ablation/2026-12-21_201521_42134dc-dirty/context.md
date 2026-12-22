---
suite: detection
test: feature_ablation
script: scripts/detection_testing.py
status: verified
author: claude-opus-5-5
written: 2026-12-21T19:23:14
reviewed: 2026-12-21T19:24:13
source: src/evaluation/contexts/detection/feature_ablation.md
source_sha256: 9157dd39f8924add1f8677a3c06f2088c6cffaf473c01656f91c8bf8c72e7f53
---

# detection / feature_ablation

## What

This test asks two questions about the full classifier's ("Ours") inputs. Each is answered by retraining Ours with fewer inputs and scoring the retrain against the full model on held-out scenes.

**1. What does each feature group contribute?** Ours is retrained with one group left out. This is the paper's Table IV, rows "No SNR/channel" and "No NN distance". The two groups are the main physical inputs to the detection abstraction:
- **SNR/channel:** how strong and how clean the link-level signal is
- **NN distance:** how close the nearest other target is, the multi-target interference input

If dropping a group barely changes the scores, the abstraction doesn't need it, and the simulator could leave out whatever produces it. If dropping it hurts a specific branch, e.g. NN distance on mutual pairs, that branch depends on it.

**2. How much fidelity does the full picture add over a link-quality abstraction?** A simpler abstraction would predict P(detected) from the link alone: what the channel delivers to the receiver, with no knowledge of where the target sits in the radar's geometry or what its neighbours are doing. The "SNR channel only" row is Ours retrained on the SNR/channel block alone. It sees all 9 features built from the per-path received powers, and nothing else: no geometry, no quantisation offsets, no neighbour count or separation. Its gap to the full model is the fidelity that geometry and neighbours add on top of a full description of the link. If the gap is small, a link-quality abstraction would do. If it is large, and especially if it is large on mutual pairs, the extra inputs are needed.

## How

`uv run python -m scripts.detection_testing --tests ablation` calls `run_ablation` in `scripts/detection_testing.py`.

1. **Feature groups** (`FEATURE_GROUPS` in `src/data/features.py`), base names:
   - `snr_channel`: `n_mpc`, `rss_max`, `rss_total_db`, `k_factor_db`, `dom_excess_delay`, `rms_delay_spread`, `aoa_spread_w`, `zoa_spread_w`, `first_rss_minus_dom` (the "channel / snr" block of `IndepFeature`, 9 features)
   - `nn_distance`: `nn_norm_range_sep`, `nn_norm_ang_sep`. `n_targets` stays in. It is the neighbour count, not a distance, and it still tells the model whether a target is isolated.

   The `snr_channel` features are all of the features `build_snr_features` builds from `data/raw/snr.csv`, which holds per-path received power (`PathRSS`) with delay and angles. They describe one link from several angles: total and strongest-path power (`rss_total_db`, `rss_max`), the number of paths (`n_mpc`), the Rician K factor, and how the power is spread in delay and angle. The cache has no SNR column as such. `rss_total_db` is SNR up to the noise floor.
2. **Ablated models.** `FullClassifier(drop_features = ...)` leaves the named features out of both of its parts:
   - the independent LightGBM (non-mutual targets) loses the base columns
   - the pair LightGBM (mutual pairs) loses the `_a` and `_b` columns of per-target features, and the shared column itself for shared features (`n_targets`, `nn_norm_range_sep`, `nn_norm_ang_sep`)

   `--keep-features snr_channel` drops everything outside the group (`complement_features`). The SNR-channel-only independent model has the 9 channel features, and its pair model has their 18 `_a` / `_b` columns, with no shared features.

   Branch matching (`indep_mutual_split` over `MATCH_COLS`) still reads `nn_norm_range_sep` from the data, so every target stays in the same branch. Only the model inputs change.

   Each ablation is trained by `scripts/train.py --only ablations`, which replays its recipe from `ABLATION_RECIPES` in `src/model_paths.py` (the same flags as `--only detection --out <dir> <recipe>`) and writes it to its path in `ABLATION_MODEL_PATHS`. The full model comes from the same command's `detection` group. Otherwise the recipe is the full model's: same split, same fit / early-stopping group split inside the training side, `INDEP_PARAMS` / `PAIR_PARAMS`, CPU, deterministic. Each folder has a `train_manifest.json` with `dropped_features`.

   **One deviation, for SNR channel only:** its independent model early-stops on `binary_logloss` (`--indep-metric binary_logloss`) instead of `INDEP_PARAMS`' AUC and average precision. With these few inputs, the ranking of the targets, and so the AUC, settles early. With the standard recipe, AUC stopping halted at 28 trees, with the probabilities still squeezed towards the base rate. In a check on the test rows the predictions spanned only [0.39, 0.97], and the non-mutual ECE was worse than the constant's. That model would have overstated the fidelity gap through a training artefact, not missing information. Log loss is a proper score, so it keeps boosting until the probabilities are calibrated. Retrained that way, the predictions spanned [0.011, 0.998]. The pair models already stop on `multi_logloss`, so they are unaffected. The full model and the two group ablations keep AUC stopping. Their probabilities span the full range, so the deviation isn't needed there.

   | model | recipe | file | inputs (indep / pair) | best iteration of the earlier fit (indep / pair) |
   |---|---|---|---|---|
   | full classifier | (every feature) | `models/extreme/full_classifier.joblib` | 21 / 39 | 99 / 174 |
   | no snr channel | `--drop-features snr_channel` | `models/extreme/no_snr_channel/full_classifier.joblib` | 12 / 21 | 255 / 317 |
   | no nn distance | `--drop-features nn_distance` | `models/extreme/no_nn_distance/full_classifier.joblib` | 19 / 37 | 86 / 279 |
   | snr channel only | `--keep-features snr_channel --indep-metric binary_logloss` | `models/extreme/snr_channel_only/full_classifier.joblib` | 9 / 18 | 149 / 134 |

   The retrained files' sha256 and best iterations are in `spec.json`; the best iterations should match the table.

3. **Data and split.** `load_test_split()` gives the same held-out side as `detection/brier`: `data/feature_cache_extreme/full_class_features.csv`, `group_split(..., test_size = 0.2, random_state = 42)` grouped by a polars hash of (`scenario_id`, `drop_id`). Earlier runs had 9,914 test targets, with 4,146 non-mutual and 2,884 mutual pairs. All five models are scored on the same rows.
4. **Compared models**, each in `(indep_preds, pair_preds)` form:
   - `constant` (`extreme/branch_rate.joblib`), kept as the BSS reference so the rows read like Table III
   - `full classifier`
   - `no snr channel`
   - `no nn distance`
   - `snr channel only`
5. **Scores.** `score_models(..., n_bins = 15, n_boot = 1000, seed = 42, ref = "constant")`, the same function and settings as `detection/brier`:
   - per branch (non-mutual, mutual, pooled): Brier, Murphy terms, AUROC, noise floor
   - joint Brier on mutual pairs
   - scene-bootstrap CIs and BSS against the constant

   No MC null and no ECE.
6. **Paired deltas against the full model** (`paired_deltas`, `ABLATION_KEYS`): Brier on each branch, pooled AUROC and mutual joint Brier, as metric(model) − metric(full classifier). The CI comes from the same 1000 scene resamples (`default_rng(42)`) for both models, so it reflects the difference itself, not each model's own scene noise. Positive is worse for Brier and better for AUROC.
7. **Record.**
   - Tables: `scores` (long, as in `detection/brier`), `deltas`, and `table_2` (one row per model with the `ABLATION_KEYS` values and their deltas).
   - Scalars for all of these.
   - Notes: each ablation's recipe, what it dropped or kept, how many inputs remain, the sign convention, and any delta CI that crosses 0.

## Expectation

**Effect sizes.** Read the delta on each branch with its paired CI, in Brier units and in AUROC points. Compare it with the gap between Ours and the constant (BSS) and between Ours and the MLP in `detection/brier`. That gives the scale of what a feature group is worth.

**No SNR/channel.** These features describe link quality, the main physical driver of detection. Expect the largest loss: higher Brier on both branches and a clearly lower pooled AUROC. Some of the information survives in the geometry (range, `log_R`), since path loss grows with range. So the model keeps part of its skill, and the BSS against the constant should stay positive. A small loss would mean geometry carries most of what the channel features add.

**No NN distance.** These features matter only where a neighbour is close.
- Non-mutual: expect a small loss. Most non-mutual targets have a distant neighbour or none, and `n_targets` still marks isolation.
- Mutual: expect a clearly larger loss, in particular in the joint Brier. Without separation, the pair model can't tell close pairs, which compete for a detection, from distant ones (see `detection/pair_dependence`).

If the mutual delta is no larger than the non-mutual one, the separation features aren't doing the job they're in the model for.

**SNR channel only.** This model is the complement of "No SNR/channel": one sees only the link, the other everything but the link. Received power is the main driver of detection, so it should keep most of the full model's skill, with AUROC well above 0.5 on every branch. What it can't see:
- the geometry that decides whether a strong return lands cleanly in a detection cell (quantisation offsets `abs_frac_u` / `abs_frac_v`, off-boresight angle, Doppler, range)
- on mutual pairs, whether there is a neighbour and how close it is

Expect, in order of size:
- **Mutual joint Brier:** the largest gap. With no separation input, the pair model can only learn coupling from the two targets' channel features, and the close-pair competition (`detection/pair_dependence`) depends on separation.
- **Per-target Brier, both branches:** a gap whose size says how much geometry adds beyond the link. Read it against "No SNR/channel". If SNR channel only loses less than No SNR/channel, the link carries more than the geometry and neighbours do. If it loses more, the reverse.
- **Reading the gap as fidelity:** compare the SNR-channel-only − full delta with the constant − full delta. The share of the constant → full improvement that the link alone recovers is the useful single number: (BS_constant − BS_snr channel only) / (BS_constant − BS_full), on each branch and for the joint. The record doesn't compute it; the analysis should, from `table_2`.

**Possible gains.** An ablation could score slightly better than the full model on some branch, through ordinary fit-to-fit variation or less overfitting. A delta CI that crosses 0 means the group adds nothing measurable on that branch.

**Significance.** There are no p-values. With 1000 paired resamples and thousands of targets, small deltas can still have CIs that exclude 0. Judge whether a delta is large enough to matter against the Ours vs constant and Ours vs MLP gaps.

**Against the previous run.** The retrain uses the same code paths, cache, splits, seeds and recipes as the previous run (`2026-12-20_000721_9ea1730-dirty`). The full model and the constant reproduced exactly in a check refit. The ablations were not checked, but they go through the same `FullClassifier` fit with their recipes. Expect every row to match that run, exactly or to within fit noise (about 1e-4, see the first caveat). A larger difference in an ablation row, with the full row unchanged, would point at its recipe or its fit.

## Caveats

- **One fit per model.** Each ablation is a single retrain, so its delta includes the ordinary difference between two fits, which one fit can't separate from the effect of the group. The training is deterministic, but the column order is not fully stable across processes (`load_class` builds its column list from a `set`), so retrains are not byte-identical. Earlier retrains on the same data agreed to 4–5 decimal places, so deltas larger than about 1e-4 are not fit noise.
- **Early stopping changes the capacity.** The two group ablations stop much later than the full model (see the table in How). Fewer informative inputs give a slower fit, so the ablations are not equal-capacity comparisons. That is the intended "retrain without the feature" design.
- **SNR channel only uses a different stopping metric** for its independent model (log loss, see How). This makes it a fair best effort at a link-quality abstraction, but it isn't the identical recipe. Log-loss stopping targets calibration directly, so if anything it could give this model a small edge on Brier over the AUC-stopped full model. That would make the measured gap a slight underestimate.
- **An upper bound for a link-quality abstraction.** A LightGBM on all 9 channel features is about as good as a mapping from the link to P(detected) gets. A simpler abstraction, such as an analytic Pd(SNR) curve on one number, would probably do worse. So the gap to the full model is the least that geometry and neighbours add, not the gap a simple SNR lookup would show.
- **Received power, not SNR.** `rss_total_db` and `rss_max` are received powers. They equal SNR up to a constant only if the noise floor is the same for every target. The cache has no noise column, so this can't be checked here. The tree model doesn't care about a constant offset, but a varying noise floor would hide information from every model alike.
- **Correlated features.** Dropping a group only shows what no other feature can stand in for. The geometry features overlap with SNR (range ↔ path loss), and `n_targets` overlaps with NN distance (isolation). The deltas are a lower bound on how much the group is used.
- **Branches are unchanged by design.** The no-NN-distance model still has its targets routed to the pair branch by `nn_norm_range_sep`. It is not a model that knows nothing about neighbours, only one that can't see how far away they are.
- **Inherited caveats:**
  - Split reproducibility depends on the polars hash. `data.md` should check the polars version and cache sha256 against the train manifests.
  - The Murphy decomposition is approximate.
  - The constant BSS reference knows the branch.
  - Bootstrap CI width depends on the number of test scenes.
- **Provenance (retrained).** Every model here is retrained by `uv run python -m scripts.train` (all model groups, on the `retrain-extreme` branch), which writes each file to its path in `src/model_paths.py` with a `train_manifest.json` next to it (commit, environment, split, feature-file sha256, `dropped_features`). The baseline constant comes from its `baselines` group (`src/evaluation/baselines/training.py`). A check refit on 2026-12-21 reproduced the full model and the constant exactly; the ablations were not part of that check. `models/extreme/snr_only/` holds an earlier scalar-SNR model (`rss_total_db` alone) that this test does not use and the retrain does not touch.
- **Feature names, seen while reading `build_snr_features`.** `dom_excess_delay` is computed as an RSS gap (dominant path RSS − first path RSS), and `first_rss_minus_dom` as a delay gap. The two names look swapped. The scores in this test don't depend on the names, but both features are inputs to SNR channel only, so anyone reading that model's feature importances should know.
- **Run time** is one to two minutes, mostly the bootstrap.

## Review notes

_Reviewer notes go here._
