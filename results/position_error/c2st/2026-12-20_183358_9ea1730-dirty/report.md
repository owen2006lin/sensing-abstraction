# position_error / c2st : 2026-12-20_183358_9ea1730-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-20T18:21:14 | 2026-12-20T18:30:37 |
| Data and split | written | claude-opus-5-5 | 2026-12-20T18:37:40 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-20T18:38:11 | 2026-12-20T21:23:48 |

| key | value |
|---|---|
| created | 2026-12-20T18:33:58 |
| previous run | – |
| exact rerun of | – |

**Computed notes**

- C2ST p value at its floor 1/(20 + 1) = 0.0476 for: climatology, direct (B2).
- climatology: null AUCs range 0.4922 to 0.5094, observed AUC 0.8652; top features by gain: bistatic_range_m (1.45e+04), err_3d (1.26e+04), abs_frac_v (1.22e+04).
- direct (B2): null AUCs range 0.4915 to 0.5080, observed AUC 0.5158; top features by gain: err_3d (4.3e+03), nn_norm_range_sep (958), nn_norm_ang_sep (847).
- position model: null AUCs range 0.4976 to 0.5049, observed AUC 0.5042; top features by gain: err_3d (2.63e+03), nn_norm_range_sep (822), nn_norm_ang_sep (816).
- Run from a working tree with uncommitted changes (spec.json environment.git lists the changed files).

## 1. Context

### What

This test asks whether a classifier can tell real 3D position errors from simulated ones once it also sees each target's features. It is a classifier two-sample test (C2ST):
- A LightGBM discriminator is trained on rows of (features, 3D error).
- Real rows carry ISAC's error. Synthetic rows carry the same features with one draw of a model's error.
- It is scored by out-of-fold AUC on held-out scenes.

It compares three models:
- **climatology:** training errors resampled, ignores the features
- **the quantile regressor:** B2, a direct quantile GBM from features to 3D error
- **Ours:** `FullPositionModel`, with sampled range and angle errors combined through the geometry

Pooled W1 and CRPS (`position_error/w1_crps`) compare the marginal error distribution, or score each point on its own. The C2ST tests the conditional, p(error | features), all at once. A model whose errors have the right overall spread but sit on the wrong targets is caught here and not there. This matters for the simulator, because downstream users condition on geometry: they want the right error for a target at a given range and angle, not just the right histogram.

### How

`scripts/position_testing.py` builds the draws once with `cached_models`, then calls `c2st_models(X_val, y_true, scene, models, n_null = N_NULL)` from `src/evaluation/suites/positional_tests.py`. For this test the settings are **`N_NULL = 20`** (B = 20 null replications) and **`N_DRAWS = 41`** (2B + 1, see Caveats).

1. **Data and split.**
   - `load_pos()` reads `data/feature_cache/pos_features.csv`, with one row per detected target.
   - `group_split(..., return_tags = True)` is a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42`, grouped by a polars hash of (`scenario_id`, `drop_id`). This is the split `scripts/train.py` used.
   - The test uses the 9,011 held-out rows (`X_val`). `models/train_manifest.json` lists them as 5 scenarios and 4,478 drops.
   - The real 3D error is `position_error_3d_m`.
2. **Models** (`cached_models`). Each is a draws matrix of shape (9,011, 41) of 3D error in metres. All three share one `default_rng(seed = 42)`, used in this order: climatology, direct (B2), position model.
   - **climatology** (`climatology_draws`): resamples the 36,042 training-side `position_error_3d_m` values with replacement, independently of the features.
   - **direct (B2)** (`direct_draws`): `QuantileErrorModel` from `src/evaluation/baselines/models/quantile.joblib`.
     - 23 LightGBM quantile regressors on log error at τ = 0.005 … 0.995, using the 24 `PosFeature` columns.
     - `predict_proba` gives the sorted quantiles per target.
     - `sample` draws u ~ U(0, 1), clamps it to [0.005, 0.995], and interpolates linearly in log space. The outer 1% of the tails is therefore cut off.
   - **position model** (`sample_position`): `FullPositionModel.load("models/position_model.joblib")`.
     - `sample` draws a range error from the `RangeModel` (a 6-regime classifier, then bulk or non-bulk samplers) and az/el errors from the `AngleModel` (grid quantization plus slips).
     - The two are drawn independently given the features.
     - `add_3d_position_error` combines them into the exact 3D error `err_3d`, at range `bistatic_range_m / 2`.
   - **The formula matches ISAC exactly.** On the training side, `add_3d_position_error` applied to ISAC's own range, az and el errors reproduces `position_error_3d_m` exactly on all 36,042 rows (largest gap 0.0 m). So the discriminator cannot pick up a mismatch in the geometry, only in the sampled errors.

**Range model, in full (for reproducibility).** The code is in `src/components/range/`. Fitted values are read from `models/position_model.joblib` (sha256 `b732d71b…`, trained 2026-12-19 by `scripts/train.py`).

- **Regime borders.** `label_regime` assigns each row a regime from its ISAC `range_error_m`, in metres. The rules are applied in the order below and the first match wins. `is_between` includes both ends, so 1.85 is sideband+ and −2.25 is sideband−.

  | label | regime | range error e (m) | fit rows in the pool |
  |---|---|---|---|
  | 0 | bulk | −0.52 ≤ e ≤ 0.82 | 27,513 residuals, after the mask below |
  | 1 | sideband+ | 1.40 ≤ e ≤ 1.85 | 182 |
  | 2 | sideband− | −2.25 ≤ e ≤ −1.55 | 188 |
  | 3 | far+ | e > 1.85 | 673 |
  | 4 | far− | e < −2.25 | 19 |
  | 5 | near | everything else: 0.82 < e < 1.40 or −1.55 < e < −0.52 | 119 |

  Across the whole training side (36,042 rows), the counts are: bulk 34,561, far+ 845, sideband+ 230, sideband− 230, near 152, far− 24.
- **Were the borders fitted on the training set only?**
  - Yes. According to the author, the borders were read by eye from plots of the training-side range errors. No other fitting was done, and no held-out errors were used.
  - No code fits them. They are hand-set constants, written identically in `label_regime` in both `regime.py` and `distributions.py`, and again as the jitter bands in `jitter.py`.
  - Everything fitted given the borders uses training-side rows only:
    - the regime classifier: the 28,866 fit rows, with early stopping on the 7,176 early-stopping rows
    - the bulk regression, the regime pools and the far+ quintiles: the fit rows only
  - No held-out row is used anywhere.
- **Regime classifier** (`RegimeClassifier`).
  - A 6-class LightGBM with `GBM_PARAMS`: at most 500 rounds, learning rate 0.05, `max_depth` 4, `min_data_in_leaf` 200, λ₂ 1.0, seed 42, CPU, deterministic. Its inputs are the 24 `PosFeature` columns.
  - It is cross-fitted as 5 models over scene folds of the fit rows (`assign_folds`, seed 0). Each stops early after 100 rounds without improvement on the early-stopping rows. Best iterations: 100, 92, 98, 99, 118.
  - A per-class bias is fit by minimising log loss on the out-of-fold raw scores (`fit_bias`, with bulk fixed at 0). It is [0, 0.0497, 0.0659, 0.0283, 0.4718, 0.1081] for bulk, sideband+, sideband−, far+, far−, near.
  - `predict_proba` averages softmax(raw + bias) over the 5 models. `sample` draws one regime per target from those probabilities.
- **Bulk sampler** (`BulkModel`, regime 0).
  - A linear regression of range error on `bistatic_range_m`, fit on the bulk fit rows. Rows with `bistatic_range_m` < 110 m and |e| < 0.03 m are excluded (`MASK_MAX_RANGE`, `MASK_MAX_ERROR`).
  - Fitted slope −1.425e-4 m per metre of bistatic range, intercept 0.2283 m.
  - A draw is intercept + slope × `bistatic_range_m` + a residual picked uniformly from the 27,513 stored training residuals (range −0.690 to 0.678 m, sd 0.351 m).
  - No perturbation is added, and the result is not clipped to the bulk band, so a bulk draw can fall outside [−0.52, 0.82].
  - `RangeModel.describe` lists `nn_norm_range_sep` as a bulk feature, but the bulk sampler does not use it.
- **Non-bulk samplers** (`NonBulkModel`, regimes 1–5). A draw picks a value uniformly from the fit rows' ISAC range errors in the sampled regime (pool sizes in the table). Sideband+, sideband−, far− and near draws are then perturbed (see below). Far+ instead picks within a neighbour-separation quintile and is not perturbed.
- **Nearest-neighbour conditioning intervals** (far+ only; no other regime conditions on separation).
  - At fit time, the 673 far+ fit rows' `nn_norm_range_sep` (null replaced by +∞) is cut into 5 equal-count quintiles (`qcut`):

    | quintile | separation range in the pool | rows |
    |---|---|---|
    | 1 | 0.0 – 0.259 | 135 |
    | 2 | 0.271 – 1.635 | 134 |
    | 3 | 1.647 – 25.76 | 135 |
    | 4 | 25.89 – 77.66 | 134 |
    | 5 | 78.39 – 249.1, plus 2 rows with no neighbour | 135 |

  - At sampling time, the breaks are recomputed as the 20/40/60/80% quantiles of the stored column, with nulls ignored: 0.259, 1.635, 25.64, 77.45. A target's quintile is 1 + #{breaks < its separation}. These breaks differ slightly from the fit-time edges, for example 25.64 against the gap between 25.76 and 25.89. A few separations therefore map to the neighbouring pool.
  - **A target with no neighbour (null separation) is put in quintile 1, the closest-neighbour pool.** NaN > break is False for every break. At fit time, by contrast, the null rows went into quintile 5. 1,927 held-out targets have a null separation.
- **Perturbation distribution** (`jitter.py`).
  - An additive draw j ~ Uniform(−a, a), with a hand-set half-width per regime: sideband+ 0.03 m, sideband− 0.06 m, far− 0.15 m, near 0.03 m. A far+ half-width of 0.10 m is defined but never used, because far+ takes the quintile path.
  - The half-widths are not fitted. The file ends "JITTER FITTING TBD".
  - If e + j leaves the regime's band, e − j is used instead (a reflection).
    - The sidebands check both band edges, and far− checks ≤ −2.25.
    - Near checks only its outer edge: ≤ 1.40 for the positive band and ≥ −1.55 for the negative band. A near draw can therefore be pushed up to 0.03 m into the bulk band.
- **Physically invalid range estimates.** They are not handled.
  - The estimated range R + e, with R = `bistatic_range_m` / 2, is not checked, clipped or resampled. No other geometric constraint is checked either.
  - If R + e < 0, `add_3d_position_error` still returns a distance, with the estimated point mirrored through the receiver.
  - R + e < 0 never occurs in ISAC's training labels (0 of 36,042).
  - The model can produce it only when a far− draw (pool −2.29 to −11.83 m) lands on a target with R < |e|. 11 of the 36,042 training targets have R < 11.83 m; the smallest R is 5.74 m. The other regimes cannot reach it, since their most negative values are about −2.25 m, well above −5.74 m.

3. **Discriminator** (`run_c2st` → `C2ST.fit`).
   - Rows are the 24 `PosFeature` columns plus `err_3d` (`c2st_frame`).
   - The real set has ISAC's error, label 1. The synthetic set has the same features with draw column 0, label 0. That gives 18,022 rows.
   - `GroupKFold(n_splits = 5)` groups by scene (`scene_ids`, the same (`scenario_id`, `drop_id`) hash), so a target's real and synthetic copies always share a fold.
   - Per fold, `lgb.train` runs `C2ST_PARAMS` for 200 rounds: learning rate 0.05, 31 leaves, `min_data_in_leaf` 50, feature and bagging fraction 0.8, λ₂ 1.0, seed 42, CPU, 6 threads.
   - Out-of-fold predictions give the AUC over all 18,022 rows, plus the accuracy at 0.5. Gain importance is averaged over the 5 folds.
4. **Null.**
   - For k = 0 … 19, the same C2ST is fit on draw column 2k + 1 (label 1) against column 2k + 2 (label 0). Both are the model's own draws, so the AUC is what the discriminator scores when the model is the truth.
   - The 41 columns are used once each: column 0 for the observed AUC and columns 1–40 for the 20 null pairs.
   - p = (1 + #{null AUC ≥ observed AUC}) / (1 + 20). This is one-sided, with floor 1/21 ≈ 0.0476.
5. **What is stored.**
   - per model: the AUC, accuracy, null mean, null 95th percentile and p (`c2st_models` table)
   - the null histogram (`plot_c2st_null`)
   - the top 15 features by gain (`plot_c2st_importance`)
   - There is no bootstrap CI on the AUC.

### Expectation

**Effect size is AUC − the null mean.** The null mean should be close to 0.5. With 18,022 rows, the null AUCs should cluster within a few thousandths of it, so the spread of the 20 null values is the noise scale. An AUC of 0.55 means the discriminator ranks a random real row above a random synthetic one 55% of the time. That is modest, but visible across 9,011 targets.

**A good model** has an AUC inside the null's range and a p well above the floor, and no single feature dominates its importance plot.

**A bad model** has an AUC above all 20 null values. Its importance plot says which features let the discriminator separate the rows. For example, `err_3d` with `bistatic_range_m` at the top points to an error that is wrong at some ranges.

**Climatology.** Its errors ignore the features. ISAC's 3D error scales with range, since the cross-range part is R·Δangle, and depends on grid position. Expect a high AUC and p at the floor. This is the check that the discriminator is strong enough. If climatology is not clearly separated, the test cannot judge the other two.

**Quantile regressor vs Ours.** Ours reproduces the angle error's grid structure exactly for every target that does not slip, which is about 97% of rows (`position_error/angle_w1`). Its remaining freedom is the range error and the rare slips. B2 models the 3D error as a smooth conditional distribution. It cannot reproduce how the error depends on `frac_u`, `frac_v`, `u_true` and `v_true`, which the discriminator can see. Its cut-off tails also lose the outer 1%. Expect Ours to have the lower AUC. If B2 matches or beats Ours, the range model is the likely weak point: look for `bistatic_range_m`, `nn_norm_range_sep` or the channel features near the top of Ours' importance.

**Significance.** With B = 20 the floor is 1/21 ≈ 0.0476, just under 0.05. "p < 0.05" here means exactly "above all 20 null AUCs". It cannot tell a small miss from a large one. A large discriminator on 18k rows will often find something, so Ours at the floor would not be a surprise. Read the AUC − null mean and the importance plot to decide whether the miss matters.

### Caveats

- **The script does not yet run this test as specified.**
  - `scripts/position_testing.py` currently sets `N_NULL = 99` and `N_DRAWS = 199` (floor 0.01). This test is specified with B = 20 and 41 draws, the design in `positional_tests.py`'s `__main__` block and the one behind the paper.
  - The script also does not create a `TestRecord`, and it writes loose CSVs to `results/position/`.
  - Before the run, it must be set to `N_NULL = 20` and `N_DRAWS = 41`, and save a `position_error/c2st` record.
  - `w1_crps` and `slices` run from the same draws in the same script, so the same `N_DRAWS` also sets their W1 null floor (1/42 ≈ 0.024).
- **p floor and resolution.**
  - p moves in steps of 1/21 ≈ 0.048. Two models at the floor cannot be ranked by p, so compare their AUCs instead.
  - The null's 95th percentile is estimated from 20 values, so it is rough.
- **One synthetic column.** The observed AUC comes from a single draw column (column 0). Its own draw-to-draw variation is about the null's spread. A model whose AUC sits just above the null's maximum could fall inside it on another draw.
- **The null includes the discriminator's own bias.** With 200 rounds and grouped folds, the out-of-fold AUC on identical distributions can sit slightly above 0.5. The null captures this, because it uses the same procedure. This is why p is computed against the null and not against 0.5.
- **The regime borders were set by eye.** The borders were read from plots of the training-side range errors, so no held-out data went into them, according to the author. Nothing in the repository records that choice, and it can't be reproduced by a procedure, only by reusing the constants. A different training split or dataset would need the borders set again by hand. The jitter half-widths are also hand-set.
- **Isolated far+ targets draw from the wrong pool.** As described in How, a target with no neighbour that is sampled into far+ draws its error from the closest-neighbour quintile (separation ≤ 0.259), not the farthest. Since 1,927 of the 9,011 held-out targets have no neighbour, this can show up in the C2ST importance as `nn_norm_range_sep` (or `n_targets`) combined with `err_3d` for Ours. It also only affects targets sampled into far+, which is about 2–3% of training rows.
- **What the C2ST can see.** It sees only (features, `err_3d`), not the range and angle components. Ours draws range and angle errors independently given the features. Any real dependence between them is visible only through their combined 3D error.
- **Missing neighbour separations.** `nn_norm_range_sep` is null for the 1,927 held-out targets with no neighbour. LightGBM treats it as missing. The real and synthetic copies of a target always share the value, so it carries no label information.
- **B2 provenance.**
  - `quantile.joblib` was saved on 2026-12-19 at 18:35 by `positional_tests.py`'s `__main__`.
  - It was fit on the inner group split of the training side (`group_split(t, y, X)`), with early stopping on the inner 20%. That is the same procedure `scripts/train.py` uses for the position model's 28,866 fit rows.
  - It was fit about two hours before the position model was retrained (20:34). `data.md` should confirm from `spec.json` that both were built from the same `pos_features.csv` (sha256 `0d444435…`), and give B2's sha256.
- **Draws depend on the order of the rng calls.** One `default_rng(42)` feeds climatology, B2 and the position model in turn. Changing `N_DRAWS` or the model order changes every model's draws.
- **Determinism.** `C2ST_PARAMS` fixes `seed = 42` but uses 6 threads without LightGBM's `deterministic` flag. A rerun on another machine can differ slightly in AUC, by about as much as the null's spread.
- **Split reproducibility.** The held-out set is rebuilt from a polars hash of (`scenario_id`, `drop_id`). `data.md` should confirm the 9,011 rows and that the polars version matches `models/train_manifest.json` (1.44.1).

### Review notes

_Reviewer notes go here._

## 2. Spec

### Settings

| setting | value |
|---|---|
| n_draws | 41 |
| n_null | 20 |
| n_folds | 5 |
| folds | GroupKFold by (scenario_id, drop_id) |
| num_boost_round | 200 |
| c2st_params | objective: binary, metric: auc, learning_rate: 0.05, num_leaves: 31, min_data_in_leaf: 50, feature_fraction: 0.8, bagging_fraction: 0.8, bagging_freq: 1, lambda_l2: 1, verbosity: -1, seed: 42, device: cpu, num_threads: 6 |
| features | bistatic_range_m, abs_bistatic_doppler_hz, log_R, rx_elevation_deg, rx_azimuth_deg, az_off_boresight, frac_u, frac_v, abs_frac_u, abs_frac_v, u_true, v_true, n_mpc, rss_max, rss_total_db, k_factor_db, dom_excess_delay, rms_delay_spread, aoa_spread_w, zoa_spread_w, first_rss_minus_dom, n_targets, nn_norm_range_sep, nn_norm_ang_sep, err_3d |
| observed | real vs draw column 0 |
| null | draw column 2k + 1 vs 2k + 2, k = 0 .. N_NULL - 1 |
| null_p | one sided (null AUC >= observed AUC) |
| null_p_floor | 0.04762 |
| draw_seed | 42 |
| draw_order | climatology, direct (B2), position model |

### Data facts

| split | rows | n_scenarios | n_drops | targets_per_drop | role | n_null_nn_norm_range_sep |
|---|---|---|---|---|---|---|
| train | 36042 | 5 | 17910 | 1: 9248, 2: 3076, 3: 2683, 4: 1922, 5: 981 | climatology resamples its errors | – |
| test | 9011 | 5 | 4478 | 1: 2295, 2: 792, 3: 679, 4: 465, 5: 247 | real rows of every C2ST | 1927 |

### Models

| model | class | file | sha256 | modified |
|---|---|---|---|---|
| climatology | – | – | – | – |
| direct (B2) | QuantileErrorModel | src/evaluation/baselines/models/quantile.joblib | fffb238685bd | 2026-12-19T18:35:11 |
| position model | FullPositionModel | models/position_model.joblib | b732d71b22d5 | 2026-12-19T20:34:18 |

<details><summary>model settings</summary>

```json
{
  "climatology": {
    "role": "training side 3D errors resampled with replacement, no features"
  },
  "direct (B2)": {
    "class": "src.evaluation.baselines.position_classes.QuantileErrorModel",
    "params": {
      "objective": "quantile",
      "metric": "quantile",
      "learning_rate": 0.05,
      "num_leaves": 31,
      "min_data_in_leaf": 100,
      "feature_fraction": 0.8,
      "bagging_fraction": 0.8,
      "bagging_freq": 1,
      "lambda_l2": 1.0,
      "verbosity": -1,
      "seed": 42,
      "device": "cpu",
      "num_threads": 6
    },
    "settings": {
      "taus": [
        0.005,
        0.01,
        0.025,
        0.05,
        0.1,
        0.15,
        0.2,
        0.25,
        0.3,
        0.35,
        0.4,
        0.45,
        0.5,
        0.55,
        0.6,
        0.65,
        0.7,
        0.75,
        0.8,
        0.85,
        0.9,
        0.95,
        0.975,
        0.99,
        0.995
      ],
      "num_boost_round": 1000,
      "early_stopping": 50,
      "features": [
        "bistatic_range_m",
        "abs_bistatic_doppler_hz",
        "log_R",
        "rx_elevation_deg",
        "rx_azimuth_deg",
        "az_off_boresight",
        "frac_u",
        "frac_v",
        "abs_frac_u",
        "abs_frac_v",
        "u_true",
        "v_true",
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
      ],
      "target": "log(position_error_3d_m)"
    },
    "fitted": {
      "best_iteration": [
        1000,
        999,
        999,
        999,
        999,
        1000,
        997,
        1000,
        1000,
        1000,
        1000,
        1000,
        1000,
        999,
        1000,
        1000,
        1000,
        999,
        999,
        1000,
        999,
        994,
        999,
        953,
        602
      ]
    },
    "role": "quantile GBM straight from features to 3D error, tails clamped to [0.005, 0.995]"
  },
  "position model": {
    "class": "src.components.position.FullPositionModel",
    "parts": {
      "range_model": {
        "class": "src.components.range.range.RangeModel",
        "settings": {
          "regions": "label_regime in src/components/range/distributions.py",
          "bulk_features": [
            "bistatic_range_m",
            "nn_norm_range_sep"
          ]
        },
        "parts": {
          "class_model": {
            "class": "src.components.range.regime.RegimeClassifier",
            "params": {
              "objective": "multiclass",
              "num_class": 6,
              "metric": "multi_logloss",
              "n_estimators": 500,
              "learning_rate": 0.05,
              "num_leaves": 31,
              "max_depth": 4,
              "min_data_in_leaf": 200,
              "feature_fraction": 1.0,
              "bagging_fraction": 1.0,
              "bagging_freq": 0,
              "lambda_l2": 1.0,
              "max_bin": 255,
              "verbosity": -1,
              "seed": 42,
              "device": "cpu",
              "deterministic": true,
              "force_row_wise": true
            },
            "settings": {
              "n_models": 5,
              "fold_seed": 0,
              "group_cols": [
                "scenario_id",
                "drop_id"
              ],
              "regions": [
                "bulk",
                "sideband+",
                "sideband-",
                "far+",
                "far-",
                "near"
              ],
              "features": [
                "bistatic_range_m",
                "abs_bistatic_doppler_hz",
                "log_R",
                "rx_elevation_deg",
                "rx_azimuth_deg",
                "az_off_boresight",
                "frac_u",
                "frac_v",
                "abs_frac_u",
                "abs_frac_v",
                "u_true",
                "v_true",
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
              ],
              "early_stopping_rounds": 100,
              "bias": "cross fit on out of fold raw scores (fit_bias)"
            },
            "fitted": {
              "best_iteration": [
                100,
                92,
                98,
                99,
                118
              ],
              "bias": [
                0.0,
                0.049711536869046904,
                0.06586102748428427,
                0.028287388808380214,
                0.4717936840023404,
                0.10809125455289406
              ]
            }
          },
          "bulk_model": {
            "class": "src.components.range.distributions.BulkModel",
            "settings": {
              "regression": {
                "class": "sklearn.linear_model._base.LinearRegression",
                "params": {
                  "copy_X": true,
                  "fit_intercept": true,
                  "n_jobs": null,
                  "positive": false,
                  "tol": 1e-06
                },
                "fitted": {
                  "coef_": [
                    -0.00014249819804866597
                  ],
                  "intercept_": 0.22829360757736758,
                  "n_features_in_": 1
                }
              },
              "feature": "bistatic_range_m",
              "train_mask": {
                "drop_below_range_m": 110,
                "and_abs_error_below_m": 0.03
              },
              "sampling": "linear prediction + resampled residual"
            },
            "fitted": {
              "n_residuals": 27513
            }
          },
          "non_bulk_model": {
            "class": "src.components.range.distributions.NonBulkModel",
            "settings": {
              "regions": [
                "sideband+",
                "sideband-",
                "far+",
                "far-",
                "near"
              ],
              "sampling": "empirical resampling per region + jitter (src/components/range/jitter.py), far+ resampled within nn_norm_range_sep quintiles"
            },
            "fitted": {
              "rows_per_region": {
                "sideband+": 182,
                "sideband-": 188,
                "far+": 673,
                "far-": 19,
                "near": 119
              }
            }
          }
        }
      },
      "angle_model": {
        "class": "src.components.angular.quantization.AngleModel",
        "settings": {
          "ngrid": 32.0
        },
        "parts": {
          "slip_model": {
            "class": "src.components.angular.slip.SlipModel",
            "settings": {
              "model": {
                "class": "sklearn.linear_model._logistic.LogisticRegression",
                "params": {
                  "C": 10,
                  "class_weight": null,
                  "dual": false,
                  "fit_intercept": true,
                  "intercept_scaling": 1,
                  "l1_ratio": 0.0,
                  "max_iter": 1000,
                  "n_jobs": null,
                  "penalty": "deprecated",
                  "random_state": null,
                  "solver": "lbfgs",
                  "tol": 0.0001,
                  "verbose": 0,
                  "warm_start": false
                },
                "fitted": {
                  "coef_": [
                    [
                      -1.222995839506298,
                      2.449992456219267,
                      -0.08677202528796167
                    ]
                  ],
                  "intercept_": [
                    -16.987952577592456
                  ],
                  "classes_": [
                    false,
                    true
                  ],
                  "n_features_in_": 3
                }
              },
              "ngrid": 32.0,
              "edge_min": 0.001,
              "close_scale": 5.0,
              "p_towards_edge": 0.935
            },
            "parts": {
              "mag_model": {
                "class": "src.components.angular.slip.SlipMagModel",
                "settings": {
                  "features": [
                    "log_R",
                    "rss_max"
                  ],
                  "values": [
                    1,
                    2,
                    3,
                    4
                  ],
                  "model": {
                    "class": "sklearn.pipeline.Pipeline",
                    "steps": {
                      "standardscaler": {
                        "class": "sklearn.preprocessing._data.StandardScaler",
                        "params": {
                          "copy": true,
                          "with_mean": true,
                          "with_std": true
                        },
                        "fitted": {
                          "n_features_in_": 2
                        }
                      },
                      "logisticregression": {
                        "class": "sklearn.linear_model._logistic.LogisticRegression",
                        "params": {
                          "C": 1.0,
                          "class_weight": null,
                          "dual": false,
                          "fit_intercept": true,
                          "intercept_scaling": 1,
                          "l1_ratio": 0.0,
                          "max_iter": 1000,
                          "n_jobs": null,
                          "penalty": "deprecated",
                          "random_state": null,
                          "solver": "lbfgs",
                          "tol": 0.0001,
                          "verbose": 0,
                          "warm_start": false
                        },
                        "fitted": {
                          "coef_": [
                            [
                              0.36190287206884036,
                              -0.5300357026542272
                            ],
                            [
                              0.11545386666438966,
                              -0.008755801588378225
                            ],
                            [
                              0.056960864118958,
                              0.22495880489891873
                            ],
                            [
                              -0.5343176028521867,
                              0.31383269934368946
                            ]
                          ],
                          "intercept_": [
                            3.733273896670222,
                            0.38541701977239257,
                            -1.252696511310934,
                            -2.865994405131566
                          ],
                          "classes_": [
                            1,
                            2,
                            3,
                            4
                          ],
                          "n_features_in_": 2
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    },
    "role": "ours: range model + angle model, combined by add_3d_position_error"
  }
}
```

</details>

### Other facts

| fact | value |
|---|---|
| feature_file | path: data/feature_cache/pos_features.csv, sha256: 0d44443503fc7f0cc3e1ea511211457b8cbe37381b107628d112b5176b006cfb |
| split | method: GroupShuffleSplit by (scenario_id, drop_id) via group_split, test_size: 0.2, random_state: 42 |

### Environment

| key | value |
|---|---|
| commit | 9ea1730 (main) |
| uncommitted changes | yes, 19 files, sha256 e91ee18f3f6a |
| untracked files | 8 |
| python | 3.12.3 |
| packages | numpy 2.5.2, polars 1.44.1, scikit-learn 1.9.0, lightgbm 4.7.0.99, plotly 7.0.0, kaleido 1.5.2, scipy 1.18.1, shap 0.52.0 |
| platform | Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| timestamp | 2026-12-20T18:33:58 |

### Data and split (agent)

#### Dataset

- **Loader:** `load_pos()` from `src/data/load.py`.
- **File:** `data/feature_cache/pos_features.csv`, sha256 `0d44443503fc7f0cc3e1ea511211457b8cbe37381b107628d112b5176b006cfb`. This is the same hash as the position entry in `models/train_manifest.json`.
- **One row is one detected target.**
  - The discriminator's inputs are the 24 `PosFeature` columns plus `err_3d`, 25 columns in all (`spec.json` settings.features).
  - The real `err_3d` is ISAC's `position_error_3d_m`.
- The cache is the default one, so `nn_norm_range_sep` is null for targets with no neighbour: 1,927 test rows (`spec.json` data.test.n_null_nn_norm_range_sep).

#### Split

- **Method:** `group_split(..., return_tags = True)`, a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42` (`spec.json` extra.split).
- **Training side (36,042 rows):** used only by climatology, which resamples its `position_error_3d_m`. B2 and the position model were fit earlier on the inner fit split of this side and are loaded from file.
- **Test side (9,011 rows):** every C2ST uses these rows. Each discriminator is trained on 18,022 rows: the 9,011 real rows plus 9,011 synthetic rows with the same features.
- **Folds inside the test:** `GroupKFold(n_splits = 5)` over scenes. A target's real and synthetic copies always share a fold. Every AUC is out of fold. The same folds are used for the observed C2ST and all 20 null C2STs of each model.

#### Groups and seeds

- **Groups:** the split, and the C2ST folds through `scene_ids`, both group by a polars hash of (`scenario_id`, `drop_id`). The polars version is 1.44.1, the same as the training manifest.
- **Split seed:** `random_state = 42`.
- **Draw seed:** `default_rng(42)`, shared by climatology, direct (B2) and the position model, in that order (`spec.json` settings.draw_order). Each model gets 41 draws.
- **Discriminator seed:** LightGBM `seed = 42` in `C2ST_PARAMS`, with 6 threads and no `deterministic` flag. `GroupKFold` has no seed: it assigns folds deterministically from group sizes.
- **Null:** no seed of its own. It reuses draw columns 1–40 in pairs (1, 2) … (39, 40).

#### Scenario breakdown

| split | rows | scenarios | drops | drops with 1 / 2 / 3 / 4 / 5 targets |
|---|---|---|---|---|
| train | 36,042 | 5 | 17,910 | 9,248 / 3,076 / 2,683 / 1,922 / 981 |
| test | 9,011 | 5 | 4,478 | 2,295 / 792 / 679 / 465 / 247 |

The test-side counts match the "test (held out, unused)" entry in `models/train_manifest.json`. On the test side, 1,927 rows have no neighbour separation.

#### Models

- **climatology:** no file. It resamples each test target's draws from the 36,042 training-side `position_error_3d_m` values, with replacement, independently of the features.
- **direct (B2):** `QuantileErrorModel` from `src/evaluation/baselines/models/quantile.joblib`.
  - sha256 `fffb238685bd2c5f7887397fe8603bde9d0a161fbc3b845129716a23cbba1b00`, modified 2026-12-19T18:35:11.
  - 25 LightGBM quantile regressors on log error, using the 24 `PosFeature` columns. The levels are τ = 0.005, 0.01, 0.025, 0.05, 0.10, …, 0.95, 0.975, 0.99 and 0.995.
  - Each has at most 1000 rounds, with early stopping after 50 rounds. Best iterations range from 602 (τ = 0.995) to 1000, and 21 of the 25 levels are between 997 and 1000.
  - It was fit by `positional_tests.py`'s `__main__` on the inner group split of the training side. The test side was held out. It is not in `models/train_manifest.json`, so its exact fit row count is not recorded.
- **position model:** `FullPositionModel` from `models/position_model.joblib`.
  - sha256 `b732d71b22d5279efc133ec6e10059a9892677cd709a3c21e669cbc2b1922415`, modified 2026-12-19T20:34:18. Both match the manifest.
  - Range model: a regime classifier with 5 cross-fitted models (best iterations 100, 92, 98, 99, 118), bias [0, 0.0497, 0.0659, 0.0283, 0.4718, 0.1081]. The bulk regression has 27,513 residuals. The non-bulk pools have sideband+ 182, sideband− 188, far+ 673, far− 19 and near 119 rows.
  - Angle model: the same as in `position_error/angle_w1`.
  - It was trained by `scripts/train.py` on the 28,866 fit rows, with early stopping on 7,176 rows. The test side was held out.

#### Notes

- **The context gives the wrong number of quantile levels for B2.** It says "23 LightGBM quantile regressors". `spec.json` (models.direct (B2).settings.taus) lists 25, because `TAUS` adds 0.005, 0.01 and 0.025 below, and 0.975, 0.99 and 0.995 above, the 19 levels from 0.05 to 0.95. The tail clamp of [0.005, 0.995] that the context gives is correct.
- B2 is fit about two hours before the position model, but on the same feature cache: `spec.json` records only the current cache's hash, which matches the manifest. Nothing records which cache B2 itself was fit on. If the cache had changed in between, B2's file would not show it.
- The run used a working tree with uncommitted changes (commit `9ea1730`, dirty). `scripts/position_testing.py` was converted for this run: it sets `N_NULL = 20` and `N_DRAWS = 41` and saves this record, as the context requires.
- An earlier attempt at this run, with the same code and seeds, computed the same three AUCs but failed while saving, on a figure name with an upper-case letter. Nothing was stored, and this run is the first saved one.

## 3. Results

### Headline numbers

| model | auc | acc | null_mean | null_95 | p_value | auc_minus_null_mean |
|---|---|---|---|---|---|---|
| climatology | 0.8652 | 0.803 | 0.5003 | 0.5066 | 0.04762 | 0.3649 |
| direct (B2) | 0.5158 | 0.5079 | 0.4989 | 0.5064 | 0.04762 | 0.01682 |
| position model | 0.5042 | 0.5016 | 0.5007 | 0.5036 | 0.09524 | 0.003458 |

### Tables

CSV files are kept locally and not committed.

- [c2st](tables/c2st.csv) : 3 rows
- [c2st_null_aucs](tables/c2st_null_aucs.csv) : 60 rows
- [c2st_importance](tables/c2st_importance.csv) : 75 rows

### Figures

![Out of fold AUC of real vs climatology (draw column 0) against 20 AUCs of climatology's own draw pairs](figures/c2st_null_climatology.png)

![Top 15 features by gain of the real vs climatology discriminator, mean over 5 folds](figures/c2st_importance_climatology.png)

![Out of fold AUC of real vs direct (B2) (draw column 0) against 20 AUCs of direct (B2)'s own draw pairs](figures/c2st_null_direct_b2.png)

![Top 15 features by gain of the real vs direct (B2) discriminator, mean over 5 folds](figures/c2st_importance_direct_b2.png)

![Out of fold AUC of real vs position model (draw column 0) against 20 AUCs of position model's own draw pairs](figures/c2st_null_position_model.png)

![Top 15 features by gain of the real vs position model discriminator, mean over 5 folds](figures/c2st_importance_position_model.png)

## 4. Analysis (agent)

### Summary

The discriminator cannot reliably tell Ours (the position model) from ISAC:
- **Ours:** AUC 0.5042 against a null mean of 0.5007 (AUC − null mean = 0.0035), with p = 0.0952. One of the 20 null AUCs (maximum 0.5049) is above it.
- **The quantile regressor (B2):** separated, but only slightly. AUC 0.5158, 0.0168 above its null mean, with p at the floor (0.0476).
- **Climatology:** separated easily. AUC 0.8652, 0.3649 above its null mean, with p at the floor.

So the test has the power to detect a mismatch, and Ours' conditional 3D error is the closest of the three to ISAC's.

### Against expectation

- **Climatology is clearly separated, which shows the discriminator has power.** Confirmed.
  - AUC 0.8652 and accuracy 0.803 at 0.5. Its null AUCs range from 0.4922 to 0.5094.
  - The top features by gain are `bistatic_range_m` (20% of total gain), `err_3d` (18%), `abs_frac_v` (17%) and `abs_frac_u` (16%). That is what the context predicted: ISAC's error grows with range and depends on grid position, and climatology's draws ignore both.
- **Ours has a lower AUC than B2.** Confirmed: 0.5042 against 0.5158. Ours is 0.0035 above its null mean and B2 is 0.0168 above, about five times as far.
- **A good model has an AUC inside the null's range and a p well above the floor.**
  - Ours' AUC is inside its null range (0.4976 to 0.5049), but near the top. p = 0.0952 = 2/21, so one null AUC is above it.
  - Measured against the spread of its null AUCs (sd 0.0019, from `c2st_null_aucs.csv`), Ours is about 1.8 sd above the null mean. That is unremarkable for a single draw.
- **No single feature should dominate Ours' importance plot.** Mostly confirmed.
  - `err_3d` leads with 22% of gain. The remaining gain is spread fairly evenly: `nn_norm_range_sep` 7.0%, `nn_norm_ang_sep` 6.9%, `abs_bistatic_doppler_hz` 5.5%, `rx_elevation_deg` 5.3%, `bistatic_range_m` 5.3%, `frac_v` 5.2%, `abs_frac_v` 5.2%.
  - `err_3d` is the only column that differs between the real and synthetic rows, so a discriminator fitting mostly noise still splits on it most. With an AUC this close to chance, the gain ranking describes what the discriminator tried, not a confirmed mismatch.
- **If B2 matched or beat Ours, the range model would be the likely weak point.** It doesn't, so the context's diagnostic doesn't apply.
  - B2's importance is `err_3d` (30%), then `nn_norm_range_sep` (6.7%), `nn_norm_ang_sep` (5.9%) and `bistatic_range_m` (5.0%), with the grid features `abs_frac_v` and `frac_v` at about 4.9% each.
  - B2's error is a smooth function of the features. The context expected it to miss the deterministic grid structure. The grid features are in B2's top 8 but not at the top. B2's gap is spread over many features, not one.
- **Neighbour separation and the isolated far+ caveat.** `nn_norm_range_sep` is the second feature for both Ours and B2. That fits the context's caveat that isolated far+ targets draw from the closest-neighbour pool. It is equally consistent with the discriminator using separation to locate noise. Ours' AUC is too close to its null for its importance plot to support either reading.

### Effect size vs significance

- **Climatology, p = 0.0476 (floor).** The effect is very large: AUC − null mean = 0.3649, about 76 null sd. p is at the floor because 20 null replications cannot go lower. The AUC is the measure.
- **B2, p = 0.0476 (floor).** The effect is small but clear: 0.0168 above its null mean, about 4.4 sd of its null (sd 0.0038), and above its null maximum of 0.5080. An AUC of 0.5158 means the discriminator ranks a random real row above a random B2 row 51.6% of the time. Real, but modest. It would matter only where B2's errors are used per target conditioned on features. p at the floor here does not mean "much worse than Ours". It means "above all 20 nulls".
- **Ours, p = 0.0952.** The effect is 0.0035, inside the null's range. With 18,022 rows the discriminator would detect an AUC gap of about 0.006 or more against this null (its null 95th percentile is 0.5036). So Ours has no detectable conditional mismatch at this sample size. Ours' observed AUC comes from a single draw column, so a rerun with different draws could land just above or just below its null maximum. p of either about 0.05 or about 0.1–0.2 would be unsurprising.
- **Resolution.** With B = 20, p moves in steps of 0.0476. The ranking B2 > Ours rests on the AUCs, not on the p-values. The two p-values differ by a single null replication.

### Change since last run

This is the first recorded run of this test, so there is no change table. An earlier attempt with the same code and seeds failed while saving, after computing identical AUCs: 0.8652, 0.5158 and 0.5042. That points to the run being deterministic on this machine, although the C2ST runs on 6 threads without LightGBM's `deterministic` flag.

### Concerns and anomalies

- **The context gives the wrong number of B2's quantile levels.** It says 23. `spec.json` lists 25 (τ from 0.005 to 0.995). The tail clamp the context states is correct, and nothing else in the procedure is affected. The context template should be corrected and signed off again.
- **B2 almost never stopped early.** 21 of its 25 quantile regressors reached between 997 and 1000 of their 1000-round cap, and only τ = 0.995 stopped well short (602). It may be capped rather than converged, which could flatter Ours in the comparison. A B2 with more rounds might close part of its 0.0168 gap.
- **The null spread differs by model.** The null sd is 0.0019 for Ours, 0.0038 for B2 and 0.0048 for climatology. The null 95th percentiles are close (0.5036, 0.5064 and 0.5066), so comparing "AUC − null mean" across models is roughly fair. But the same raw gap is less unusual for B2's null than for Ours'.
- **What the test cannot see.** The discriminator sees only the 3D error. Ours draws range and angle errors independently given the features, and a mismatch that cancels in the 3D error is invisible here.
- **The loose W1 output (not part of this record) shows a point estimate outside its CI again.** Climatology's 3D W1 is 0.0222 with percentile CI [0.0228, 0.0575] (`results/position_error/scores.csv`). This is the same upward bootstrap bias as in `position_error/angle_w1`. It belongs to `position_error/w1_crps` once that has a context. It is noted here because it was produced in the same run.
- **The working tree had uncommitted changes** (commit `9ea1730`, dirty), including the converted `scripts/position_testing.py`.

### Next steps

1. **Rerun with more nulls for Ours.** Ours' p = 0.0952 rests on one null AUC above it. Rerunning with B = 50 (101 draws, about 2.5 min of C2ST) would show whether 0.5042 is typical of its null. Alternatively, compute the AUC over several draw columns, for example the mean over columns 0, 41, 42, …, which would require more draws.
2. **Check B2's convergence.** Refit `QuantileErrorModel` with `num_boost_round` = 3000 and rerun this C2ST. If B2's AUC falls toward Ours', the gap between them is due to B2's training budget rather than the decomposition.
3. **Check the isolated far+ draws directly.** For the 1,927 test targets with null `nn_norm_range_sep`, compare the far+ range-error draws against ISAC's far+ errors for isolated training targets. The C2ST cannot resolve this, and the code path is known to pull from the closest-neighbour pool.
4. **Correct the context template.** Change "23" to "25" quantile regressors in `src/evaluation/contexts/position_error/c2st.md`, and send it for sign-off again.
5. **Write the `w1_crps` context.** The bootstrap and CRPS numbers from this run are already in `results/position_error/scores.csv` as loose output, and need a verified context before they can be recorded and cited.
