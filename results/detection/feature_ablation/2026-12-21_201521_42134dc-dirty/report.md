# detection / feature_ablation : 2026-12-21_201521_42134dc-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-21T19:23:14 | 2026-12-21T19:24:13 |
| Data and split | written | claude-opus-5-5 | 2026-12-21T20:18:42 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-21T20:19:45 | 2026-12-21T22:40:04 |

| key | value |
|---|---|
| created | 2026-12-21T20:15:21 |
| previous run | 2026-12-20_000721_9ea1730-dirty |
| exact rerun of | – |

**Computed notes**

- 'no snr channel' (--drop-features snr_channel) drops n_mpc, rss_max, rss_total_db, k_factor_db, dom_excess_delay, rms_delay_spread, aoa_spread_w, zoa_spread_w, first_rss_minus_dom in the independent model, and the matching _a / _b and shared columns in the pair model: 12 independent and 21 pair features left.
- 'no nn distance' (--drop-features nn_distance) drops nn_norm_range_sep, nn_norm_ang_sep in the independent model, and the matching _a / _b and shared columns in the pair model: 19 independent and 37 pair features left.
- 'snr channel only' (--keep-features snr_channel --indep-metric binary_logloss) keeps only n_mpc, rss_max, rss_total_db, k_factor_db, dom_excess_delay, rms_delay_spread, aoa_spread_w, zoa_spread_w, first_rss_minus_dom in the independent model, and the matching _a / _b and shared columns in the pair model: 9 independent and 18 pair features left.
- Deltas are metric(model) - metric(full classifier): positive is worse for Brier, better for AUROC.
- delta auroc CI crosses 0 for no snr channel on pooled: [-0.0072, 0.0020].
- Run from a working tree with uncommitted changes (spec.json environment.git lists the changed files).

## 1. Context

### What

This test asks two questions about the full classifier's ("Ours") inputs. Each is answered by retraining Ours with fewer inputs and scoring the retrain against the full model on held-out scenes.

**1. What does each feature group contribute?** Ours is retrained with one group left out. This is the paper's Table IV, rows "No SNR/channel" and "No NN distance". The two groups are the main physical inputs to the detection abstraction:
- **SNR/channel:** how strong and how clean the link-level signal is
- **NN distance:** how close the nearest other target is, the multi-target interference input

If dropping a group barely changes the scores, the abstraction doesn't need it, and the simulator could leave out whatever produces it. If dropping it hurts a specific branch, e.g. NN distance on mutual pairs, that branch depends on it.

**2. How much fidelity does the full picture add over a link-quality abstraction?** A simpler abstraction would predict P(detected) from the link alone: what the channel delivers to the receiver, with no knowledge of where the target sits in the radar's geometry or what its neighbours are doing. The "SNR channel only" row is Ours retrained on the SNR/channel block alone. It sees all 9 features built from the per-path received powers, and nothing else: no geometry, no quantisation offsets, no neighbour count or separation. Its gap to the full model is the fidelity that geometry and neighbours add on top of a full description of the link. If the gap is small, a link-quality abstraction would do. If it is large, and especially if it is large on mutual pairs, the extra inputs are needed.

### How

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

### Expectation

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

### Caveats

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

### Review notes

_Reviewer notes go here._

## 2. Spec

### Settings

| setting | value |
|---|---|
| n_bins | 15 |
| n_boot | 1000 |
| bootstrap_seed | 42 |
| alpha | 0.05 |
| bss_reference | constant |
| delta_reference | full classifier |
| bootstrap_groups | (scenario_id, drop_id) |
| keys | non_mutual, brier, mutual, brier, pooled, brier, pooled, auroc, mutual, brier_joint |
| recipes | no snr channel: --drop-features snr_channel, no nn distance: --drop-features nn_distance, snr channel only: --keep-features snr_channel --indep-metric binary_logloss |
| feature_groups | snr_channel: n_mpc, rss_max, rss_total_db, k_factor_db, dom_excess_delay, rms_delay_spread, aoa_spread_w, zoa_spread_w, first_rss_minus_dom, nn_distance: nn_norm_range_sep, nn_norm_ang_sep |

### Data facts

| split | rows | n_scenarios | n_drops | targets_per_drop | n_non_mutual_targets | n_mutual_targets | n_mutual_pairs | detection_rate |
|---|---|---|---|---|---|---|---|---|
| train | 40085 | 5 | 18266 | 1: 7965, 2: 3984, 3: 2705, 4: 2023, 5: 1589 | – | – | – | – |
| test | 9914 | 5 | 4567 | 1: 2035, 2: 1016, 3: 628, 4: 477, 5: 411 | 4146 | 5768 | 2884 | non_mutual: 0.9313, mutual: 0.8776, pooled: 0.9 |

### Models

| model | class | file | sha256 | modified |
|---|---|---|---|---|
| constant | BranchRateClassifier | src/evaluation/baselines/models/extreme/branch_rate.joblib | d3edfe1048c1 | 2026-12-21T19:25:55 |
| full classifier | FullClassifier | models/extreme/full_classifier.joblib | 3f6b34abfb50 | 2026-12-21T19:25:16 |
| no snr channel | FullClassifier | models/extreme/no_snr_channel/full_classifier.joblib | b246e1447e68 | 2026-12-21T19:26:04 |
| no nn distance | FullClassifier | models/extreme/no_nn_distance/full_classifier.joblib | 159b487a7511 | 2026-12-21T19:26:12 |
| snr channel only | FullClassifier | models/extreme/snr_channel_only/full_classifier.joblib | a0bf103fa85e | 2026-12-21T19:26:14 |

<details><summary>model settings</summary>

```json
{
  "constant": {
    "class": "src.evaluation.baselines.detection_classes.BranchRateClassifier",
    "settings": {
      "match_cols": [
        "scenario_id",
        "drop_id",
        "nn_norm_range_sep"
      ]
    },
    "fitted": {
      "non_mutual_rate": 0.9245001492091913,
      "pair_freqs": [
        0.007023518144088539,
        0.1096626582952006,
        0.1096626582952006,
        0.7736511652655103
      ]
    },
    "role": "BSS reference, per branch training rates"
  },
  "full classifier": {
    "class": "src.components.detection.FullClassifier",
    "settings": {
      "match_cols": [
        "scenario_id",
        "drop_id",
        "nn_norm_range_sep"
      ],
      "indep_callbacks": [
        {
          "type": "EarlyStoppingCallback",
          "stopping_rounds": 200,
          "first_metric_only": false,
          "min_delta": 0.0
        },
        {
          "type": "LogEvaluationCallback",
          "period": 20
        }
      ],
      "pair_callbacks": [
        {
          "type": "EarlyStoppingCallback",
          "stopping_rounds": 200,
          "first_metric_only": false,
          "min_delta": 0.0
        },
        {
          "type": "LogEvaluationCallback",
          "period": 20
        }
      ]
    },
    "parts": {
      "indep_model": {
        "class": "src.components.detection.IndepClassifier",
        "params": {
          "objective": "binary",
          "metric": [
            "auc",
            "average_precision"
          ],
          "learning_rate": 0.03,
          "num_leaves": 63,
          "min_data_in_leaf": 50,
          "feature_fraction": 0.65,
          "bagging_fraction": 0.8,
          "bagging_freq": 1,
          "lambda_l2": 1.0,
          "verbosity": -1,
          "seed": 42,
          "num_boost_round": 5000,
          "device": "cpu",
          "deterministic": true,
          "force_row_wise": true
        },
        "fitted": {
          "best_iteration": 99,
          "num_trees": 99,
          "features": [
            "bistatic_range_m",
            "log_R",
            "az_off_boresight",
            "rx_elevation_deg",
            "radial_velocity",
            "abs_bistatic_doppler_hz",
            "speed",
            "abs_frac_u",
            "abs_frac_v",
            "n_mpc",
            "rss_max",
            "rss_total_db",
            "k_factor_db",
            "dom_excess_delay",
            "rms_delay_spread",
            "aoa_spread_w",
            "zoa_spread_w",
            "first_rss_minus_dom",
            "n_targets",
            "nn_norm_range_sep",
            "nn_norm_ang_sep"
          ]
        }
      },
      "pair_model": {
        "class": "src.components.detection.PairClassifier",
        "params": {
          "objective": "multiclass",
          "num_class": 4,
          "metric": "multi_logloss",
          "learning_rate": 0.03,
          "num_leaves": 63,
          "min_data_in_leaf": 50,
          "feature_fraction": 0.65,
          "bagging_fraction": 0.8,
          "bagging_freq": 1,
          "lambda_l2": 1.0,
          "verbosity": -1,
          "seed": 42,
          "num_boost_round": 5000,
          "device": "cpu",
          "deterministic": true,
          "force_row_wise": true
        },
        "fitted": {
          "best_iteration": 174,
          "num_trees": 696,
          "features": [
            "bistatic_range_m_a",
            "bistatic_range_m_b",
            "rx_elevation_deg_a",
            "rx_elevation_deg_b",
            "log_R_a",
            "log_R_b",
            "az_off_boresight_a",
            "az_off_boresight_b",
            "radial_velocity_a",
            "radial_velocity_b",
            "abs_bistatic_doppler_hz_a",
            "abs_bistatic_doppler_hz_b",
            "speed_a",
            "speed_b",
            "abs_frac_u_a",
            "abs_frac_u_b",
            "abs_frac_v_a",
            "abs_frac_v_b",
            "n_mpc_a",
            "n_mpc_b",
            "rss_max_a",
            "rss_max_b",
            "rss_total_db_a",
            "rss_total_db_b",
            "k_factor_db_a",
            "k_factor_db_b",
            "dom_excess_delay_a",
            "dom_excess_delay_b",
            "rms_delay_spread_a",
            "rms_delay_spread_b",
            "aoa_spread_w_a",
            "aoa_spread_w_b",
            "zoa_spread_w_a",
            "zoa_spread_w_b",
            "first_rss_minus_dom_a",
            "first_rss_minus_dom_b",
            "n_targets",
            "nn_norm_range_sep",
            "nn_norm_ang_sep"
          ]
        }
      }
    },
    "role": "ours, every feature, delta reference"
  },
  "no snr channel": {
    "class": "src.components.detection.FullClassifier",
    "settings": {
      "match_cols": [
        "scenario_id",
        "drop_id",
        "nn_norm_range_sep"
      ],
      "indep_callbacks": [
        {
          "type": "EarlyStoppingCallback",
          "stopping_rounds": 200,
          "first_metric_only": false,
          "min_delta": 0.0
        },
        {
          "type": "LogEvaluationCallback",
          "period": 20
        }
      ],
      "pair_callbacks": [
        {
          "type": "EarlyStoppingCallback",
          "stopping_rounds": 200,
          "first_metric_only": false,
          "min_delta": 0.0
        },
        {
          "type": "LogEvaluationCallback",
          "period": 20
        }
      ],
      "drop_features": [
        "n_mpc",
        "rss_max",
        "rss_total_db",
        "k_factor_db",
        "dom_excess_delay",
        "rms_delay_spread",
        "aoa_spread_w",
        "zoa_spread_w",
        "first_rss_minus_dom"
      ]
    },
    "parts": {
      "indep_model": {
        "class": "src.components.detection.IndepClassifier",
        "params": {
          "objective": "binary",
          "metric": [
            "auc",
            "average_precision"
          ],
          "learning_rate": 0.03,
          "num_leaves": 63,
          "min_data_in_leaf": 50,
          "feature_fraction": 0.65,
          "bagging_fraction": 0.8,
          "bagging_freq": 1,
          "lambda_l2": 1.0,
          "verbosity": -1,
          "seed": 42,
          "num_boost_round": 5000,
          "device": "cpu",
          "deterministic": true,
          "force_row_wise": true
        },
        "fitted": {
          "best_iteration": 255,
          "num_trees": 255,
          "features": [
            "bistatic_range_m",
            "log_R",
            "az_off_boresight",
            "rx_elevation_deg",
            "radial_velocity",
            "abs_bistatic_doppler_hz",
            "speed",
            "abs_frac_u",
            "abs_frac_v",
            "n_targets",
            "nn_norm_range_sep",
            "nn_norm_ang_sep"
          ]
        }
      },
      "pair_model": {
        "class": "src.components.detection.PairClassifier",
        "params": {
          "objective": "multiclass",
          "num_class": 4,
          "metric": "multi_logloss",
          "learning_rate": 0.03,
          "num_leaves": 63,
          "min_data_in_leaf": 50,
          "feature_fraction": 0.65,
          "bagging_fraction": 0.8,
          "bagging_freq": 1,
          "lambda_l2": 1.0,
          "verbosity": -1,
          "seed": 42,
          "num_boost_round": 5000,
          "device": "cpu",
          "deterministic": true,
          "force_row_wise": true
        },
        "fitted": {
          "best_iteration": 317,
          "num_trees": 1268,
          "features": [
            "bistatic_range_m_a",
            "bistatic_range_m_b",
            "rx_elevation_deg_a",
            "rx_elevation_deg_b",
            "log_R_a",
            "log_R_b",
            "az_off_boresight_a",
            "az_off_boresight_b",
            "radial_velocity_a",
            "radial_velocity_b",
            "abs_bistatic_doppler_hz_a",
            "abs_bistatic_doppler_hz_b",
            "speed_a",
            "speed_b",
            "abs_frac_u_a",
            "abs_frac_u_b",
            "abs_frac_v_a",
            "abs_frac_v_b",
            "n_targets",
            "nn_norm_range_sep",
            "nn_norm_ang_sep"
          ]
        }
      }
    },
    "role": "ours retrained with scripts/train.py --drop-features snr_channel",
    "independent_features": [
      "bistatic_range_m",
      "log_R",
      "az_off_boresight",
      "rx_elevation_deg",
      "radial_velocity",
      "abs_bistatic_doppler_hz",
      "speed",
      "abs_frac_u",
      "abs_frac_v",
      "n_targets",
      "nn_norm_range_sep",
      "nn_norm_ang_sep"
    ]
  },
  "no nn distance": {
    "class": "src.components.detection.FullClassifier",
    "settings": {
      "match_cols": [
        "scenario_id",
        "drop_id",
        "nn_norm_range_sep"
      ],
      "indep_callbacks": [
        {
          "type": "EarlyStoppingCallback",
          "stopping_rounds": 200,
          "first_metric_only": false,
          "min_delta": 0.0
        },
        {
          "type": "LogEvaluationCallback",
          "period": 20
        }
      ],
      "pair_callbacks": [
        {
          "type": "EarlyStoppingCallback",
          "stopping_rounds": 200,
          "first_metric_only": false,
          "min_delta": 0.0
        },
        {
          "type": "LogEvaluationCallback",
          "period": 20
        }
      ],
      "drop_features": [
        "nn_norm_range_sep",
        "nn_norm_ang_sep"
      ]
    },
    "parts": {
      "indep_model": {
        "class": "src.components.detection.IndepClassifier",
        "params": {
          "objective": "binary",
          "metric": [
            "auc",
            "average_precision"
          ],
          "learning_rate": 0.03,
          "num_leaves": 63,
          "min_data_in_leaf": 50,
          "feature_fraction": 0.65,
          "bagging_fraction": 0.8,
          "bagging_freq": 1,
          "lambda_l2": 1.0,
          "verbosity": -1,
          "seed": 42,
          "num_boost_round": 5000,
          "device": "cpu",
          "deterministic": true,
          "force_row_wise": true
        },
        "fitted": {
          "best_iteration": 86,
          "num_trees": 86,
          "features": [
            "bistatic_range_m",
            "log_R",
            "az_off_boresight",
            "rx_elevation_deg",
            "radial_velocity",
            "abs_bistatic_doppler_hz",
            "speed",
            "abs_frac_u",
            "abs_frac_v",
            "n_mpc",
            "rss_max",
            "rss_total_db",
            "k_factor_db",
            "dom_excess_delay",
            "rms_delay_spread",
            "aoa_spread_w",
            "zoa_spread_w",
            "first_rss_minus_dom",
            "n_targets"
          ]
        }
      },
      "pair_model": {
        "class": "src.components.detection.PairClassifier",
        "params": {
          "objective": "multiclass",
          "num_class": 4,
          "metric": "multi_logloss",
          "learning_rate": 0.03,
          "num_leaves": 63,
          "min_data_in_leaf": 50,
          "feature_fraction": 0.65,
          "bagging_fraction": 0.8,
          "bagging_freq": 1,
          "lambda_l2": 1.0,
          "verbosity": -1,
          "seed": 42,
          "num_boost_round": 5000,
          "device": "cpu",
          "deterministic": true,
          "force_row_wise": true
        },
        "fitted": {
          "best_iteration": 279,
          "num_trees": 1116,
          "features": [
            "bistatic_range_m_a",
            "bistatic_range_m_b",
            "rx_elevation_deg_a",
            "rx_elevation_deg_b",
            "log_R_a",
            "log_R_b",
            "az_off_boresight_a",
            "az_off_boresight_b",
            "radial_velocity_a",
            "radial_velocity_b",
            "abs_bistatic_doppler_hz_a",
            "abs_bistatic_doppler_hz_b",
            "speed_a",
            "speed_b",
            "abs_frac_u_a",
            "abs_frac_u_b",
            "abs_frac_v_a",
            "abs_frac_v_b",
            "n_mpc_a",
            "n_mpc_b",
            "rss_max_a",
            "rss_max_b",
            "rss_total_db_a",
            "rss_total_db_b",
            "k_factor_db_a",
            "k_factor_db_b",
            "dom_excess_delay_a",
            "dom_excess_delay_b",
            "rms_delay_spread_a",
            "rms_delay_spread_b",
            "aoa_spread_w_a",
            "aoa_spread_w_b",
            "zoa_spread_w_a",
            "zoa_spread_w_b",
            "first_rss_minus_dom_a",
            "first_rss_minus_dom_b",
            "n_targets"
          ]
        }
      }
    },
    "role": "ours retrained with scripts/train.py --drop-features nn_distance",
    "independent_features": [
      "bistatic_range_m",
      "log_R",
      "az_off_boresight",
      "rx_elevation_deg",
      "radial_velocity",
      "abs_bistatic_doppler_hz",
      "speed",
      "abs_frac_u",
      "abs_frac_v",
      "n_mpc",
      "rss_max",
      "rss_total_db",
      "k_factor_db",
      "dom_excess_delay",
      "rms_delay_spread",
      "aoa_spread_w",
      "zoa_spread_w",
      "first_rss_minus_dom",
      "n_targets"
    ]
  },
  "snr channel only": {
    "class": "src.components.detection.FullClassifier",
    "settings": {
      "match_cols": [
        "scenario_id",
        "drop_id",
        "nn_norm_range_sep"
      ],
      "indep_callbacks": [
        {
          "type": "EarlyStoppingCallback",
          "stopping_rounds": 200,
          "first_metric_only": false,
          "min_delta": 0.0
        },
        {
          "type": "LogEvaluationCallback",
          "period": 20
        }
      ],
      "pair_callbacks": [
        {
          "type": "EarlyStoppingCallback",
          "stopping_rounds": 200,
          "first_metric_only": false,
          "min_delta": 0.0
        },
        {
          "type": "LogEvaluationCallback",
          "period": 20
        }
      ],
      "drop_features": [
        "bistatic_range_m",
        "log_R",
        "az_off_boresight",
        "rx_elevation_deg",
        "radial_velocity",
        "abs_bistatic_doppler_hz",
        "speed",
        "abs_frac_u",
        "abs_frac_v",
        "n_targets",
        "nn_norm_range_sep",
        "nn_norm_ang_sep"
      ]
    },
    "parts": {
      "indep_model": {
        "class": "src.components.detection.IndepClassifier",
        "params": {
          "objective": "binary",
          "metric": [
            "binary_logloss"
          ],
          "learning_rate": 0.03,
          "num_leaves": 63,
          "min_data_in_leaf": 50,
          "feature_fraction": 0.65,
          "bagging_fraction": 0.8,
          "bagging_freq": 1,
          "lambda_l2": 1.0,
          "verbosity": -1,
          "seed": 42,
          "num_boost_round": 5000,
          "device": "cpu",
          "deterministic": true,
          "force_row_wise": true
        },
        "fitted": {
          "best_iteration": 149,
          "num_trees": 149,
          "features": [
            "n_mpc",
            "rss_max",
            "rss_total_db",
            "k_factor_db",
            "dom_excess_delay",
            "rms_delay_spread",
            "aoa_spread_w",
            "zoa_spread_w",
            "first_rss_minus_dom"
          ]
        }
      },
      "pair_model": {
        "class": "src.components.detection.PairClassifier",
        "params": {
          "objective": "multiclass",
          "num_class": 4,
          "metric": "multi_logloss",
          "learning_rate": 0.03,
          "num_leaves": 63,
          "min_data_in_leaf": 50,
          "feature_fraction": 0.65,
          "bagging_fraction": 0.8,
          "bagging_freq": 1,
          "lambda_l2": 1.0,
          "verbosity": -1,
          "seed": 42,
          "num_boost_round": 5000,
          "device": "cpu",
          "deterministic": true,
          "force_row_wise": true
        },
        "fitted": {
          "best_iteration": 134,
          "num_trees": 536,
          "features": [
            "n_mpc_a",
            "n_mpc_b",
            "rss_max_a",
            "rss_max_b",
            "rss_total_db_a",
            "rss_total_db_b",
            "k_factor_db_a",
            "k_factor_db_b",
            "dom_excess_delay_a",
            "dom_excess_delay_b",
            "rms_delay_spread_a",
            "rms_delay_spread_b",
            "aoa_spread_w_a",
            "aoa_spread_w_b",
            "zoa_spread_w_a",
            "zoa_spread_w_b",
            "first_rss_minus_dom_a",
            "first_rss_minus_dom_b"
          ]
        }
      }
    },
    "role": "ours retrained with scripts/train.py --keep-features snr_channel --indep-metric binary_logloss",
    "independent_features": [
      "n_mpc",
      "rss_max",
      "rss_total_db",
      "k_factor_db",
      "dom_excess_delay",
      "rms_delay_spread",
      "aoa_spread_w",
      "zoa_spread_w",
      "first_rss_minus_dom"
    ]
  }
}
```

</details>

### Other facts

| fact | value |
|---|---|
| feature_file | path: data/feature_cache_extreme/full_class_features.csv, sha256: 311fca8c2f0139a56695caa681c5cbaf601ccbbb6dad6a2e8a4595af54a1fbbe |
| split | method: GroupShuffleSplit by (scenario_id, drop_id) via group_split, test_size: 0.2, random_state: 42 |

### Environment

| key | value |
|---|---|
| commit | 42134dc (retrain-extreme) |
| uncommitted changes | yes, 15 files, sha256 e122dd80a147 |
| untracked files | 6 |
| python | 3.12.3 |
| packages | numpy 2.5.2, polars 1.44.1, scikit-learn 1.9.0, lightgbm 4.7.0.99, plotly 7.0.0, kaleido 1.5.2, scipy 1.18.1, shap 0.52.0 |
| platform | Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| timestamp | 2026-12-21T20:15:21 |

### Data and split (agent)

#### Dataset

The loader is `load_class(path = "data/feature_cache_extreme/")`, called by `load_test_split` in `scripts/detection_testing.py`. It reads `data/feature_cache_extreme/full_class_features.csv`, sha256 `311fca8c…1fbbe` (`spec.json` extra.feature_file). This is the extreme-fill cache: isolated targets have `nn_norm_range_sep` = `nn_norm_ang_sep` = 1000.0. Every model in this run was trained on it.

One row is one target in one drop. The keys are `scenario_id`, `drop_id`, `target_id`, and the label is `detected` (0/1). A target is mutual if its group over (`scenario_id`, `drop_id`, `nn_norm_range_sep`) has exactly 2 rows (`indep_mutual_split`). Mutual targets are scored per target and also as pairs (joint Brier). Branch matching reads `nn_norm_range_sep` from the data, not from the model inputs, so every model sees the same branches, including those trained without that feature.

#### Split

`group_split(tags, labels, features, return_tags = True)` is a single `GroupShuffleSplit` with `test_size = 0.2`, `random_state = 42` (`spec.json` extra.split).

- **Train side (40,085 rows).** Used only for training, before this run. Each `FullClassifier`, the full one and the three ablations, was refit on 2026-12-21 by `uv run python -m scripts.train` (its `detection` and `ablations` groups; the ablations replay the recipes in `src/model_paths.py`). That script splits the train side again by group into fit and early-stopping parts, with the same seeds for every model. Each model folder has a `train_manifest.json`. The constant was fit by the same command's `baselines` group on the first part of the inner group split.
- **Test side (9,914 rows).** Every metric and bootstrap resample comes from these rows.

**Inside the test:** 1000 scene-bootstrap resamples, the same resamples for every model. The CIs on scores and BSS, and the paired deltas against the full classifier, are all computed on these resamples.

#### Groups and seeds

- **Split groups:** a polars hash of the struct (`scenario_id`, `drop_id`). This run used polars 1.44.1, the same version as `models/extreme/train_manifest.json`.
- **Split seed:** `random_state = 42`, for the test split and the inner fit / early-stopping split.
- **Model training:**
  - LightGBM `seed = 42`, `deterministic = true`, CPU, for both parts of every `FullClassifier`.
  - The constant has no randomness.
- **Scene bootstrap:** `default_rng(42)` (`settings.bootstrap_seed`), groups (`scenario_id`, `drop_id`). `score_models` and `paired_deltas` each restart it, so resample i picks the same scenes for every model.

#### Scenario breakdown

From `spec.json` data:

| | train | test |
|---|---|---|
| rows (targets) | 40,085 | 9,914 |
| scenarios | 5 | 5 |
| drops | 18,266 | 4,567 |
| drops with 1 target | 7,965 | 2,035 |
| drops with 2 targets | 3,984 | 1,016 |
| drops with 3 targets | 2,705 | 628 |
| drops with 4 targets | 2,023 | 477 |
| drops with 5 targets | 1,589 | 411 |

On the test side:
- **Targets by branch:** 4,146 non-mutual and 5,768 mutual, which form 2,884 mutual pairs.
- **Detection rate:** 0.9313 non-mutual, 0.8776 mutual, 0.9000 pooled.

These are the same counts as `detection/pair_dependence` 2026-12-21_201347_42134dc-dirty and the context.

#### Models

All five were refit on 2026-12-21 on the train side only, so the test rows are held out from every model. The sha256 values and best iterations below are from `spec.json`. I checked each sha256 against the file on disk after the run (all match).

| model | file | sha256 | independent / pair inputs | early-stopping metric (independent) | best iteration (independent / pair) |
|---|---|---|---|---|---|
| constant | `src/evaluation/baselines/models/extreme/branch_rate.joblib` | `d3edfe10…2f3f` | none (per-branch training rates) | n/a | n/a |
| full classifier | `models/extreme/full_classifier.joblib` | `3f6b34ab…c04f` | 21 / 39 | auc, average_precision | 99 / 174 |
| no snr channel | `models/extreme/no_snr_channel/full_classifier.joblib` | `b246e144…f66e` | 12 / 21 | auc, average_precision | 255 / 317 |
| no nn distance | `models/extreme/no_nn_distance/full_classifier.joblib` | `159b487a…5997` | 19 / 37 | auc, average_precision | 86 / 279 |
| snr channel only | `models/extreme/snr_channel_only/full_classifier.joblib` | `a0bf103f…da27` | 9 / 18 | binary_logloss | 149 / 134 |

- The best iterations are the same as the previous run's for every model. The constant's file is byte-identical to the previous one. The four `FullClassifier` files have new sha256 values (previously `42dae818…`, `c812b7d0…`, `d42cac7e…`, `fead35a9…`).
- The ablations' input counts come from the computed notes. Their recipes are in `spec.json` settings.recipes, and each model's dropped features are in its `settings.drop_features`.
- All pair models stop on `multi_logloss`.
- The constant is the BSS reference. The full classifier is the reference for the deltas.

#### Notes

- **This run reproduces the previous run (`2026-12-20_000721_9ea1730-dirty`) exactly.** Its `results.json` is identical to that run's at full precision (compared after the run, outside this record). The split, data hash and seeds are the same, and the retrained models make the same predictions. The context had expected agreement only to about 1e-4, because `load_class` builds its column list from a `set`; this time all five models came out the same.
- **The run came from a working tree with uncommitted changes**, but only in model files and records. The code is commit `42134dc`. `spec.json` environment.git lists the retrained model files and manifests (`models/extreme/…`, `models/position_model.joblib`, `src/evaluation/baselines/models/quantile.joblib`) and the `LATEST` pointers of records saved earlier in the same session. No source file is listed.
- **The manifests don't record the model files' sha256.** The context asked for the spec hashes to be checked against the manifests. That isn't possible as written, so I checked them against the files on disk and the training time instead (see Models).

## 3. Results

### Headline numbers

| model | branch | brier | brier_lo | brier_hi | reliability | reliability_lo | reliability_hi | resolution | resolution_lo | resolution_hi | uncertainty | uncertainty_lo | uncertainty_hi | auroc | auroc_lo | auroc_hi | noise_floor | noise_floor_lo | noise_floor_hi | brier_joint | brier_joint_lo | brier_joint_hi | noise_floor_joint | noise_floor_joint_lo | noise_floor_joint_hi | bss | bss_lo | bss_hi | bss_joint | bss_joint_lo | bss_joint_hi | delta_brier | delta_brier_lo | delta_brier_hi | delta_auroc | delta_auroc_lo | delta_auroc_hi | delta_brier_joint | delta_brier_joint_lo | delta_brier_joint_hi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| constant | non_mutual | 0.06406 | 0.05764 | 0.07052 | 4.568e-05 | 4.224e-07 | 0.000205 | 0 | 0 | 0 | 0.06402 | 0.05744 | 0.07052 | 0.5 | 0.5 | 0.5 | 0.0698 | 0.0698 | 0.0698 | – | – | – | – | – | – | 0 | 0 | 0 | – | – | – | 0.04364 | 0.03808 | 0.0494 | – | – | – | – | – | – |
| constant | mutual | 0.1075 | 0.1012 | 0.1137 | 3.264e-05 | 1.148e-07 | 0.0001934 | 0 | 0 | 0 | 0.1074 | 0.1012 | 0.1135 | 0.5 | 0.5 | 0.5 | 0.1031 | 0.1031 | 0.1031 | 0.393 | 0.3725 | 0.4133 | 0.3774 | 0.3774 | 0.3774 | 0 | 0 | 0 | 0 | 0 | 0 | 0.04451 | 0.03906 | 0.04999 | – | – | – | 0.1782 | 0.1585 | 0.1973 |
| constant | pooled | 0.08931 | 0.08466 | 0.09375 | 3.81e-05 | 4.264e-06 | 0.0001556 | 0.0007005 | 0.000431 | 0.001022 | 0.08997 | 0.08528 | 0.09435 | 0.5726 | 0.5575 | 0.5881 | 0.08916 | 0.08885 | 0.08943 | – | – | – | – | – | – | 0 | 0 | 0 | – | – | – | 0.04415 | 0.04028 | 0.04831 | -0.361 | -0.3793 | -0.3423 | – | – | – |
| full classifier | non_mutual | 0.02042 | 0.01718 | 0.02357 | 0.0001115 | 5.925e-05 | 0.0004398 | 0.03968 | 0.03228 | 0.04795 | 0.06402 | 0.05744 | 0.07052 | 0.9832 | 0.9783 | 0.9876 | 0.02659 | 0.02519 | 0.02792 | – | – | – | – | – | – | 0.6812 | 0.6354 | 0.7253 | – | – | – | – | – | – | – | – | – | – | – | – |
| full classifier | mutual | 0.06294 | 0.05744 | 0.06826 | 0.0003598 | 0.0001861 | 0.0009949 | 0.0441 | 0.03918 | 0.04982 | 0.1074 | 0.1012 | 0.1135 | 0.9061 | 0.8921 | 0.9192 | 0.04976 | 0.04748 | 0.05217 | 0.2148 | 0.1969 | 0.2338 | 0.1652 | 0.1582 | 0.1725 | 0.4143 | 0.3708 | 0.4559 | 0.4535 | 0.4127 | 0.4939 | – | – | – | – | – | – | – | – | – |
| full classifier | pooled | 0.04516 | 0.04177 | 0.04867 | 9.683e-05 | 5.197e-05 | 0.0003947 | 0.04312 | 0.03919 | 0.04712 | 0.08997 | 0.08528 | 0.09435 | 0.9336 | 0.9233 | 0.9433 | 0.04007 | 0.03852 | 0.04158 | – | – | – | – | – | – | 0.4944 | 0.4611 | 0.5264 | – | – | – | – | – | – | – | – | – | – | – | – |
| no snr channel | non_mutual | 0.02529 | 0.0217 | 0.02867 | 0.0001974 | 3.705e-05 | 0.000707 | 0.03659 | 0.02958 | 0.04319 | 0.06402 | 0.05744 | 0.07052 | 0.974 | 0.9662 | 0.9808 | 0.02715 | 0.02553 | 0.02886 | – | – | – | – | – | – | 0.6052 | 0.5579 | 0.6516 | – | – | – | 0.004871 | 0.003368 | 0.006518 | – | – | – | – | – | – |
| no snr channel | mutual | 0.06566 | 0.0607 | 0.07046 | 0.0002442 | 0.0001973 | 0.0007899 | 0.04032 | 0.0357 | 0.0456 | 0.1074 | 0.1012 | 0.1135 | 0.8984 | 0.8842 | 0.9115 | 0.0551 | 0.05271 | 0.05756 | 0.229 | 0.2121 | 0.2464 | 0.185 | 0.178 | 0.1922 | 0.3889 | 0.3512 | 0.4248 | 0.4173 | 0.3793 | 0.4527 | 0.002723 | 0.0006555 | 0.004877 | – | – | – | 0.01424 | 0.0067 | 0.02187 |
| no snr channel | pooled | 0.04878 | 0.04547 | 0.05208 | 0.0001226 | 7.81e-05 | 0.0003782 | 0.03931 | 0.03591 | 0.04326 | 0.08997 | 0.08528 | 0.09435 | 0.9308 | 0.9219 | 0.939 | 0.04341 | 0.0418 | 0.04507 | – | – | – | – | – | – | 0.4538 | 0.423 | 0.4837 | – | – | – | 0.003621 | 0.002188 | 0.004973 | -0.002774 | -0.007173 | 0.001997 | – | – | – |
| no nn distance | non_mutual | 0.02117 | 0.01796 | 0.02433 | 0.0001488 | 8.81e-05 | 0.0005751 | 0.03858 | 0.03151 | 0.04679 | 0.06402 | 0.05744 | 0.07052 | 0.9808 | 0.9751 | 0.9859 | 0.0296 | 0.02826 | 0.03094 | – | – | – | – | – | – | 0.6695 | 0.6208 | 0.7151 | – | – | – | 0.0007469 | 0.0001198 | 0.001355 | – | – | – | – | – | – |
| no nn distance | mutual | 0.06967 | 0.06411 | 0.07521 | 0.0007621 | 0.0004398 | 0.0017 | 0.03824 | 0.03299 | 0.04404 | 0.1074 | 0.1012 | 0.1135 | 0.8841 | 0.8699 | 0.8988 | 0.05199 | 0.04959 | 0.05456 | 0.2416 | 0.2228 | 0.2609 | 0.1819 | 0.1737 | 0.1903 | 0.3516 | 0.3085 | 0.396 | 0.3854 | 0.3443 | 0.4274 | 0.006735 | 0.005186 | 0.008299 | – | – | – | 0.02678 | 0.02037 | 0.03294 |
| no nn distance | pooled | 0.04939 | 0.04574 | 0.05306 | 0.0002051 | 0.0001056 | 0.0005007 | 0.03862 | 0.03501 | 0.04283 | 0.08997 | 0.08528 | 0.09435 | 0.9158 | 0.9047 | 0.9269 | 0.04263 | 0.04117 | 0.04418 | – | – | – | – | – | – | 0.447 | 0.4123 | 0.4804 | – | – | – | 0.004231 | 0.003236 | 0.005179 | -0.0178 | -0.0224 | -0.01352 | – | – | – |
| snr channel only | non_mutual | 0.02238 | 0.0187 | 0.02582 | 0.0002084 | 0.0001038 | 0.0005245 | 0.03784 | 0.02956 | 0.0461 | 0.06402 | 0.05744 | 0.07052 | 0.9484 | 0.9311 | 0.9634 | 0.02573 | 0.02452 | 0.02707 | – | – | – | – | – | – | 0.6507 | 0.5976 | 0.7017 | – | – | – | 0.001957 | 0.0008547 | 0.003085 | – | – | – | – | – | – |
| snr channel only | mutual | 0.08025 | 0.07435 | 0.08599 | 0.0007902 | 0.000453 | 0.001697 | 0.02605 | 0.02206 | 0.03096 | 0.1074 | 0.1012 | 0.1135 | 0.8263 | 0.8089 | 0.844 | 0.06718 | 0.06534 | 0.06915 | 0.2894 | 0.2696 | 0.3084 | 0.2471 | 0.2406 | 0.2538 | 0.2531 | 0.2149 | 0.2926 | 0.2637 | 0.2273 | 0.3028 | 0.01732 | 0.01473 | 0.01998 | – | – | – | 0.07461 | 0.0643 | 0.08575 |
| snr channel only | pooled | 0.05605 | 0.05222 | 0.05964 | 0.0002189 | 0.0001069 | 0.0005771 | 0.03117 | 0.0276 | 0.03522 | 0.08997 | 0.08528 | 0.09435 | 0.8862 | 0.8744 | 0.8975 | 0.04985 | 0.04857 | 0.05112 | – | – | – | – | – | – | 0.3724 | 0.3396 | 0.4047 | – | – | – | 0.01089 | 0.009321 | 0.01247 | -0.04737 | -0.05539 | -0.03909 | – | – | – |

### Tables

CSV files are kept locally and not committed.

- [scores](tables/scores.csv) : 120 rows
- [deltas](tables/deltas.csv) : 20 rows
- [table_2](tables/table_2.csv) : 5 rows

## 4. Analysis (agent)

### Summary

**SNR channel only.** On non-mutual targets, the link description alone gets almost all of the full model's skill: its BSS is 0.6507 against the full model's 0.6812, so it recovers 95% of the constant → full improvement. On mutual pairs it falls well short: 61% on per-target Brier and 58% on joint Brier, with a joint-Brier delta of 0.0746 [0.0643, 0.0857]. So the fidelity the full feature set adds over a link-quality abstraction sits almost entirely in multi-target situations.

**Feature-group ablations.**
- Dropping NN distance costs little on non-mutual targets (0.0007 Brier) and about 10 times as much on mutual (0.0067 per target, 0.0268 joint), as expected.
- Dropping SNR/channel costs less than expected: a pooled Brier delta of 0.0036, against 0.0042 for NN distance. Its pooled-AUROC delta CI includes 0, so the geometry stands in for much of the channel block.

After retraining every model with `scripts.train`, this run reproduces the previous run (`2026-12-20_000721_9ea1730-dirty`) exactly: every number below is unchanged.

### Against expectation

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

### Effect size vs significance

The test has no p-values. The deltas use the paired scene bootstrap, so their CIs reflect the model-vs-full difference.

- **Which deltas are clear of 0:** every Brier and joint-Brier delta has a CI that excludes 0. The only CI that includes 0 is No SNR/channel's pooled AUROC. The smallest clear delta, No NN distance on non-mutual (0.0007), is real but negligible: 3% of the full model's non-mutual Brier (0.0204).
- **Fit noise:** the context puts fit-to-fit variation at about 1e-4, and every Brier delta is at least 7 times that. This is an argument, not a measurement (see Next steps).
- **Scale:** the constant → full gap is 0.0441 pooled Brier and 0.1782 joint. Against that:
  - The two group ablations each cost 8–10% of the pooled gap: 0.0036 / 0.0441 and 0.0042 / 0.0441.
  - On joint Brier they cost 8% and 15%.
  - SNR channel only costs 25% of the pooled gap and 42% of the joint gap.
- **Against the MLP:** SNR channel only's joint Brier (0.2894) is worse than the MLP's joint Brier on the same test pairs (0.2484, `detection/pair_dependence` 2026-12-21_201347). A link-only pair model does worse on pairs than an independent MLP that sees every feature. That would change a decision: a link-quality abstraction is not adequate for multi-target scenes.
- **Calibration doesn't drive the differences.** The Murphy reliability terms are at most 0.0008 for every model and branch. The differences are in resolution: mutual resolution is 0.0441 for the full model against 0.0260 for SNR channel only. So the log-loss early stopping that only SNR channel only got, which mostly affects calibration, isn't what drives its gaps.

### Change since last run

This is a rerun after retraining every model with `scripts.train`, against the previous run `2026-12-20_000721_9ea1730-dirty`. The context expected every number to match, exactly or to within about 1e-4 of fit noise.

- **Every headline number is unchanged** (change 0 on all 420 rows of the brief's change table), and `results.json` is identical to the previous run's at full precision (compared outside this record).
- **Why the hashes changed but the numbers didn't.** The constant's file is byte-identical. The four `FullClassifier` files (full model and three ablations) have new sha256 values, but every best iteration is unchanged, and the identical scores show the predictions are too. For the full model I checked directly that both boosters are identical tree for tree; the new pickle only adds a `drop_features` attribute (see `data.md`).
- **So this run measures no nondeterminism** in the retrain or the test: the same code, data and seeds gave the same models and the same scores. The fit noise the context allowed for (column order from a `set` in `load_class`) did not show up this time.

The text of Against expectation and Effect size vs significance above is carried over from the previous run's signed-off analysis, with record references updated. Because this run's `results.json` and tables are identical to that run's, every number quoted there is also this run's number.

### Concerns and anomalies

- **Expectation miss on No SNR/channel**, described above. It isn't an error in the run, but the paper's Table IV story shouldn't present the channel block as the biggest single contributor overall. That holds only on non-mutual targets.
- **Brier and AUROC disagree on non-mutual targets.** SNR channel only has a *better* non-mutual Brier than No SNR/channel (0.0224 against 0.0253) but a *worse* non-mutual AUROC (0.9484 against 0.9740). Brier on this branch is dominated by the 93% of targets that are detected, where the link-only model is sharp. AUROC weighs the ranking of the rare misses, where geometry helps. Report both when describing the non-mutual result.
- **Brier below the noise floor on non-mutual.** Every learned model's non-mutual Brier is below its noise floor, e.g. full 0.0204 against 0.0266, SNR channel only 0.0224 against 0.0257. The outcomes are more predictable than the probabilities claim, i.e. underconfident. This is the same pattern for every model, so it doesn't bias the deltas. The `detection/brier` MC null is where it should be judged.
- **Different early-stopping metric for SNR channel only**, as disclosed in the context. The resolution-driven gaps above suggest it doesn't matter here.
- **Single fit per model.** See Next steps.
- **Run from a working tree with uncommitted changes,** but only retrained model files, manifests and record pointers (`spec.json` environment.git). The code is commit `42134dc`.
- **The manifests don't record model-file hashes**, so the context's check of spec hashes against the manifests couldn't be done as written. `data.md` checks them against the files on disk instead; all match.

### Next steps

1. **Locate the mutual losses by separation.** Score No NN distance and SNR channel only through `pair_dependence`, per `nn_norm_range_sep` quartile. If their joint-Brier loss sits in q1, as the coupling penalty does, the missing input is specifically close-pair competition.
2. **Put the recovered share in the record.** Add (BS_constant − BS_model) / (BS_constant − BS_full) per branch to `table_2`, with a paired bootstrap CI, so the 95% / 61% / 58% figures can be quoted with intervals rather than computed by hand.
3. **Measure fit noise.** Retrain each ablation and the full model with two more LightGBM seeds, e.g. `seed = 7, 99`, and report the spread of each delta. That replaces the 1e-4 argument with a measurement before Table IV is finalised.
4. **Optional lower bound.** The scalar model in `models/extreme/snr_only/` (`rss_total_db` only, log-loss stopping) is still on disk. Adding it as a row would show how much of the link-only skill one number keeps.

### Review notes

_Reviewer notes go here._
