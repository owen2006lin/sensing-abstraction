# position_error / c2st : 2026-12-20_191325_9ea1730-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-20T19:01:08 | 2026-12-20T19:07:52 |
| Data and split | written | claude-opus-5-5 | 2026-12-20T19:14:06 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-20T19:14:45 | 2026-12-20T19:16:03 |

| key | value |
|---|---|
| created | 2026-12-20T19:13:25 |
| previous run | 2026-12-20_183358_9ea1730-dirty |
| exact rerun of | – |

**Computed notes**

- C2ST p value at its floor 1/(99 + 1) = 0.0100 for: climatology, direct (B2), position model.
- climatology: null AUCs range 0.4863 to 0.5155, observed AUC 0.8693; top features by gain: bistatic_range_m (1.5e+04), abs_frac_v (1.26e+04), err_3d (1.24e+04).
- direct (B2): null AUCs range 0.4915 to 0.5081, observed AUC 0.5176; top features by gain: err_3d (4.44e+03), nn_norm_range_sep (912), nn_norm_ang_sep (856).
- position model: null AUCs range 0.4923 to 0.5066, observed AUC 0.5089; top features by gain: err_3d (2.9e+03), nn_norm_range_sep (854), nn_norm_ang_sep (779).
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

`scripts/position_testing.py` builds the draws once with `cached_models`, then calls `c2st_models(X_val, y_true, scene, models, n_null = N_NULL)` from `src/evaluation/suites/positional_tests.py`. B, the number of null replications, is a run setting: `--n-null B` (default 20), with **`N_DRAWS = 2B + 1`**. Both are recorded in `spec.json` (settings.n_null, settings.n_draws). **B = 20** (41 draws) is the paper's design. **B = 99** (199 draws) is the higher-resolution check. Below, B and N_DRAWS refer to whichever the run used. `--c2st-only` skips the loose W1/CRPS and slice outputs, which do not belong to this test.

1. **Data and split.**
   - `load_pos()` reads `data/feature_cache/pos_features.csv`, with one row per detected target.
   - `group_split(..., return_tags = True)` is a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42`, grouped by a polars hash of (`scenario_id`, `drop_id`). This is the split `scripts/train.py` used.
   - The test uses the 9,011 held-out rows (`X_val`). `models/train_manifest.json` lists them as 5 scenarios and 4,478 drops.
   - The real 3D error is `position_error_3d_m`.
2. **Models** (`cached_models`). Each is a draws matrix of shape (9,011, N_DRAWS) of 3D error in metres. All three share one `default_rng(seed = 42)`, used in this order: climatology, direct (B2), position model.
   - **climatology** (`climatology_draws`): resamples the 36,042 training-side `position_error_3d_m` values with replacement, independently of the features.
   - **direct (B2)** (`direct_draws`): `QuantileErrorModel` from `src/evaluation/baselines/models/quantile.joblib`.
     - 25 LightGBM quantile regressors on log error at τ = 0.005, 0.01, 0.025, 0.05, 0.10, …, 0.95, 0.975, 0.99, 0.995, using the 24 `PosFeature` columns.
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
   - For k = 0 … B − 1, the same C2ST is fit on draw column 2k + 1 (label 1) against column 2k + 2 (label 0). Both are the model's own draws, so the AUC is what the discriminator scores when the model is the truth.
   - The 2B + 1 columns are used once each: column 0 for the observed AUC and columns 1 … 2B for the B null pairs.
   - p = (1 + #{null AUC ≥ observed AUC}) / (1 + B). This is one-sided, with floor 1/(B + 1): 1/21 ≈ 0.0476 for B = 20 and 1/100 = 0.01 for B = 99.
5. **What is stored.**
   - per model: the AUC, accuracy, null mean, null 95th percentile and p (`c2st_models` table)
   - the null histogram (`plot_c2st_null`)
   - the top 15 features by gain (`plot_c2st_importance`)
   - There is no bootstrap CI on the AUC.

### Expectation

**Effect size is AUC − the null mean.** The null mean should be close to 0.5. With 18,022 rows, the null AUCs should cluster within a few thousandths of it, so the spread of the B null values is the noise scale. An AUC of 0.55 means the discriminator ranks a random real row above a random synthetic one 55% of the time. That is modest, but visible across 9,011 targets.

**A good model** has an AUC inside the null's range and a p well above the floor, and no single feature dominates its importance plot.

**A bad model** has an AUC above all B null values. Its importance plot says which features let the discriminator separate the rows. For example, `err_3d` with `bistatic_range_m` at the top points to an error that is wrong at some ranges.

**Climatology.** Its errors ignore the features. ISAC's 3D error scales with range, since the cross-range part is R·Δangle, and depends on grid position. Expect a high AUC and p at the floor. This is the check that the discriminator is strong enough. If climatology is not clearly separated, the test cannot judge the other two.

**Quantile regressor vs Ours.** Ours reproduces the angle error's grid structure exactly for every target that does not slip, which is about 97% of rows (`position_error/angle_w1`). Its remaining freedom is the range error and the rare slips. B2 models the 3D error as a smooth conditional distribution. It cannot reproduce how the error depends on `frac_u`, `frac_v`, `u_true` and `v_true`, which the discriminator can see. Its cut-off tails also lose the outer 1%. Expect Ours to have the lower AUC. If B2 matches or beats Ours, the range model is the likely weak point: look for `bistatic_range_m`, `nn_norm_range_sep` or the channel features near the top of Ours' importance.

**Significance.** With B = 20 the floor is 1/21 ≈ 0.0476, just under 0.05, so "p < 0.05" means exactly "above all 20 null AUCs". With B = 99 the floor is 0.01, and p can place an AUC within the null instead of only against its maximum. Neither can tell a small miss from a large one. A large discriminator on 18k rows will often find something, so Ours at the floor would not be a surprise. Read the AUC − null mean and the importance plot to decide whether the miss matters.

### Caveats

- **B and the number of draws are settings, not fixed.**
  - Runs with different B have different p floors and different draws. Since draws depend on `N_DRAWS` through the shared rng, even draw column 0 changes. So the observed AUCs of a B = 20 run and a B = 99 run differ by about one null sd, even with no change to any model. Compare runs at the same B. When comparing across B, read the AUC − null mean against each run's own null spread.
  - When `w1_crps` and `slices` run in the same call (without `--c2st-only`), the same `N_DRAWS` sets their W1 null floor, 1/(N_DRAWS + 1): 0.024 for 41 draws and 0.005 for 199.
- **p floor and resolution.**
  - p moves in steps of 1/(B + 1): 0.048 for B = 20 and 0.01 for B = 99. Two models at the floor cannot be ranked by p, so compare their AUCs instead.
  - With B = 20, the null's 95th percentile is estimated from 20 values, so it is rough. B = 99 gives a usable estimate.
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
| n_draws | 199 |
| n_null | 99 |
| n_folds | 5 |
| folds | GroupKFold by (scenario_id, drop_id) |
| num_boost_round | 200 |
| c2st_params | objective: binary, metric: auc, learning_rate: 0.05, num_leaves: 31, min_data_in_leaf: 50, feature_fraction: 0.8, bagging_fraction: 0.8, bagging_freq: 1, lambda_l2: 1, verbosity: -1, seed: 42, device: cpu, num_threads: 6 |
| features | bistatic_range_m, abs_bistatic_doppler_hz, log_R, rx_elevation_deg, rx_azimuth_deg, az_off_boresight, frac_u, frac_v, abs_frac_u, abs_frac_v, u_true, v_true, n_mpc, rss_max, rss_total_db, k_factor_db, dom_excess_delay, rms_delay_spread, aoa_spread_w, zoa_spread_w, first_rss_minus_dom, n_targets, nn_norm_range_sep, nn_norm_ang_sep, err_3d |
| observed | real vs draw column 0 |
| null | draw column 2k + 1 vs 2k + 2, k = 0 .. n_null - 1 |
| null_p | one sided (null AUC >= observed AUC) |
| null_p_floor | 0.01 |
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
| uncommitted changes | yes, 19 files, sha256 fb5e2a2db2a2 |
| untracked files | 8 |
| python | 3.12.3 |
| packages | numpy 2.5.2, polars 1.44.1, scikit-learn 1.9.0, lightgbm 4.7.0.99, plotly 7.0.0, kaleido 1.5.2, scipy 1.18.1, shap 0.52.0 |
| platform | Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| timestamp | 2026-12-20T19:13:25 |

### Data and split (agent)

#### Dataset

- **Loader:** `load_pos()` from `src/data/load.py`.
- **File:** `data/feature_cache/pos_features.csv`, sha256 `0d44443503fc7f0cc3e1ea511211457b8cbe37381b107628d112b5176b006cfb`. This matches `models/train_manifest.json` and the previous run, `2026-12-20_183358_9ea1730-dirty`.
- **One row is one detected target.**
  - The discriminator's inputs are the 24 `PosFeature` columns plus `err_3d`, 25 columns in all (`spec.json` settings.features).
  - The real `err_3d` is ISAC's `position_error_3d_m`.
- The cache is the default one, so `nn_norm_range_sep` is null for 1,927 test targets with no neighbour (`spec.json` data.test.n_null_nn_norm_range_sep).

#### Split

- **Method:** `group_split(..., return_tags = True)`, a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42` (`spec.json` extra.split).
- **Training side (36,042 rows):** used only by climatology, which resamples its `position_error_3d_m`. B2 and the position model are loaded from file and were fit earlier on the training side only.
- **Test side (9,011 rows):** every C2ST uses these rows. Each discriminator is trained on 18,022 rows: the 9,011 real rows plus 9,011 synthetic rows.
- **Folds inside the test:** `GroupKFold(n_splits = 5)` over scenes, so a target's real and synthetic copies always share a fold. Every AUC is out of fold. The same folds are used for the observed C2ST and all 99 null C2STs of each model.

#### Groups and seeds

- **Groups:** the split and the C2ST folds both group by a polars hash of (`scenario_id`, `drop_id`), with polars 1.44.1, the same as the training manifest.
- **Split seed:** `random_state = 42`.
- **Draw seed:** `default_rng(42)`, shared by climatology, direct (B2) and the position model, in that order.
  - Each model gets **199 draws** (`spec.json` settings.n_draws), for **B = 99** null pairs (settings.n_null).
  - Because the rng fills a 9,011 × 199 matrix, every draw column differs from the B = 20 run's, including column 0, which the observed AUC uses.
- **Discriminator seed:** LightGBM `seed = 42` in `C2ST_PARAMS`, with 6 threads and no `deterministic` flag. `GroupKFold` has no seed.
- **Null:** draw columns 1–198 in pairs (1, 2) … (197, 198). p floor 1/100 = 0.01 (`spec.json` settings.null_p_floor).

#### Scenario breakdown

| split | rows | scenarios | drops | drops with 1 / 2 / 3 / 4 / 5 targets |
|---|---|---|---|---|
| train | 36,042 | 5 | 17,910 | 9,248 / 3,076 / 2,683 / 1,922 / 981 |
| test | 9,011 | 5 | 4,478 | 2,295 / 792 / 679 / 465 / 247 |

These are identical to the previous run's data facts and to the manifest's held-out test entry. On the test side, 1,927 rows have no neighbour separation.

#### Models

- **climatology:** no file. It resamples each test target's 199 draws from the 36,042 training-side `position_error_3d_m` values, independently of the features.
- **direct (B2):** `QuantileErrorModel` from `src/evaluation/baselines/models/quantile.joblib`, sha256 `fffb238685bd2c5f7887397fe8603bde9d0a161fbc3b845129716a23cbba1b00`. This is the same file as the previous run.
  - 25 quantile regressors on log error, τ from 0.005 to 0.995. 21 of the 25 reached between 997 and 1000 of their 1000-round cap.
  - It was fit on the inner group split of the training side, with the test side held out.
- **position model:** `FullPositionModel` from `models/position_model.joblib`, sha256 `b732d71b22d5279efc133ec6e10059a9892677cd709a3c21e669cbc2b1922415`. It is the same file as the previous run, and it matches the manifest.
  - It was trained by `scripts/train.py` on the 28,866 fit rows, with early stopping on 7,176 rows. The test side was held out.

#### Notes

- **Only the settings and the script changed.** Compared with the previous run, only the settings (n_null 20 → 99, n_draws 41 → 199) and the working-tree hash changed. The changed hash comes from `scripts/position_testing.py` and the context template: the script was given `--n-null` and `--c2st-only`, and the context was revised to treat B as a run setting. It was signed off again before this run. The list of changed files is the same as before.
- The run was started with `--n-null 99 --c2st-only`, so no loose W1/CRPS or slice output was written. `results/position_error/scores.csv` and the `slices_*.csv` files are still from the B = 20 run.

## 3. Results

### Headline numbers

| model | auc | acc | null_mean | null_95 | p_value | auc_minus_null_mean |
|---|---|---|---|---|---|---|
| climatology | 0.8693 | 0.8077 | 0.4995 | 0.5088 | 0.01 | 0.3698 |
| direct (B2) | 0.5176 | 0.5109 | 0.4996 | 0.5054 | 0.01 | 0.01798 |
| position model | 0.5089 | 0.5043 | 0.4997 | 0.5043 | 0.01 | 0.009246 |

### Tables

CSV files are kept locally and not committed.

- [c2st](tables/c2st.csv) : 3 rows
- [c2st_null_aucs](tables/c2st_null_aucs.csv) : 297 rows
- [c2st_importance](tables/c2st_importance.csv) : 75 rows

### Figures

![Out of fold AUC of real vs climatology (draw column 0) against 99 AUCs of climatology's own draw pairs](figures/c2st_null_climatology.png)

![Top 15 features by gain of the real vs climatology discriminator, mean over 5 folds](figures/c2st_importance_climatology.png)

![Out of fold AUC of real vs direct (B2) (draw column 0) against 99 AUCs of direct (B2)'s own draw pairs](figures/c2st_null_direct_b2.png)

![Top 15 features by gain of the real vs direct (B2) discriminator, mean over 5 folds](figures/c2st_importance_direct_b2.png)

![Out of fold AUC of real vs position model (draw column 0) against 99 AUCs of position model's own draw pairs](figures/c2st_null_position_model.png)

![Top 15 features by gain of the real vs position model discriminator, mean over 5 folds](figures/c2st_importance_position_model.png)

## 4. Analysis (agent)

### Summary

With B = 99, all three models are separated from ISAC, and all three p-values are at the floor of 0.01:
- **Ours (position model):** AUC 0.5089, 0.0092 above its null mean, about 3.4 null sd. It is above all 99 null AUCs (largest 0.5066).
- **B2:** 0.0180 above its null mean, about 4.9 sd.
- **Climatology:** 0.3698 above, about 62 sd.

Ours' conditional mismatch is small, about half of B2's, but it is detectable. That reverses the B = 20 run's reading, where Ours sat inside its null. The difference is about what one draw column's noise produces (see Change since last run). The ranking climatology ≫ B2 > Ours holds in both runs.

### Against expectation

- **Climatology is clearly separated, which shows the discriminator has power.** Confirmed.
  - AUC 0.8693, accuracy 0.8077. Its null AUCs range from 0.4863 to 0.5155.
  - The top features by gain are `bistatic_range_m` (20%), `abs_frac_v` (17%), `err_3d` (17%) and `abs_frac_u` (17%). These are the range scaling and grid position that climatology ignores, the same as at B = 20.
- **Ours has a lower AUC than B2.** Confirmed: 0.5089 against 0.5176. The gaps to the null mean are 0.0092 and 0.0180.
- **A good model has an AUC inside the null's range and a p well above the floor.** Not met for Ours in this run.
  - Its AUC is above the largest of its 99 null AUCs (0.5066) and above the 99th percentile (0.5056), so p = 0.01.
  - Its null has mean 0.4997 and sd 0.0027 (from `c2st_null_aucs.csv`), which puts the observed AUC at about 3.4 sd.
- **No single feature should dominate Ours' importance plot.** Mostly confirmed, with the same pattern as at B = 20.
  - `err_3d` has 24% of gain, then `nn_norm_range_sep` 7.2% and `nn_norm_ang_sep` 6.5%. The remaining features are between 4.8% and 5.6%.
  - B2 has the same top three: `err_3d` 31%, `nn_norm_range_sep` 6.3% and `nn_norm_ang_sep` 5.9%.
- **The isolated far+ caveat.** Ours is now detected, and neighbour separation is again second, so the context's caveat about isolated far+ targets fits better than it did at B = 20. But B2, which has no such code path, puts the same two features second and third. The importance shares are nearly flat after `err_3d`. So the plot alone cannot attribute Ours' gap to the far+ path. It needs the direct check in Next steps.

### Effect size vs significance

- **All three p-values are at the floor of 0.01.** For climatology and B2, that tells us nothing new: both were at the B = 20 floor as well, and their effects (62 and 4.9 sd) are far beyond what 99 nulls can resolve. For Ours, p = 0.01 is new information. It is the result of the finer resolution together with a higher observed AUC. Both runs used fixed seeds.
- **Size of Ours' effect.** An AUC of 0.5089 means the discriminator ranks a random real row above a random simulated one 50.9% of the time, using all 24 features and the error. That is a small conditional mismatch: about half of B2's, and about 2.5% of climatology's gap. It is detectable with 18,022 rows. Whether it matters depends on use. For a simulator sampling per-target errors, a gap this size is unlikely to change downstream statistics, but it is not zero.
- **Single-column noise.** The observed AUC comes from one synthetic column, whose own spread is about the null sd (0.0027). So Ours' true gap is roughly 0.009 ± 0.003 from this run alone. Combined with the B = 20 run (next section), it is positive in both runs, somewhere between about 0.003 and 0.009.

### Change since last run

The previous run is `2026-12-20_183358_9ea1730-dirty` (B = 20, 41 draws). It is not an exact rerun: B and N_DRAWS changed, so every draw column changed, including column 0 (see `data.md`). The data, split, both model files and the packages are identical (`spec.json`).

| model | AUC (B = 20 → 99) | AUC − null mean | p |
|---|---|---|---|
| climatology | 0.8652 → 0.8693 | 0.3649 → 0.3698 | 0.0476 → 0.01 (floor both times) |
| direct (B2) | 0.5158 → 0.5176 | 0.01682 → 0.01798 | 0.0476 → 0.01 (floor both times) |
| position model | 0.5042 → 0.5089 | 0.003458 → 0.009246 | 0.0952 → 0.01 |

- **The p-values.** The drop at each floor is only the change of floor (1/21 → 1/100). It is not a change in the models.
- **B2 and climatology.** Their gaps moved by 0.0012 and 0.0049. That is within about one null sd of each (0.0037 and 0.0059), so it is draw noise.
- **Ours moved by 0.0047, about 1.7 null sd.** This is larger, but still within what a different draw column produces, since each observed AUC is a single column. Part of the change in Ours' p also comes from the null: the B = 20 null of 20 values gave sd 0.0019, while 99 values give 0.0027. The 20-value null was narrow, partly by chance.
- **The B = 20 analysis now overstates the result.** It concluded that "Ours has no detectable conditional mismatch at this sample size". That conclusion rested on one draw column landing low. Its analysis is still awaiting your review. It should be revised to say "within its 20-value null on that draw; not separated at B = 20", not "no mismatch".

### Concerns and anomalies

- **One observed column decides the verdict.** Between the two runs, Ours' verdict flipped on the noise of a single draw column. Until the observed AUC is averaged over several columns, a p-value for Ours at either B is fragile. Neither run alone should be cited as "Ours is (not) distinguishable".
- **The working tree changed between runs.** The changed-file hash differs from the previous run. The changed files are the same, and the difference comes from parameterising `scripts/position_testing.py` and revising the context. It does not affect the procedure, which is the same with B as a setting.
- **B2 is probably still capped, not converged.** It is the same file as the previous run: 21 of 25 regressors stopped between 997 and 1000 rounds. The Ours vs B2 comparison may flatter Ours.
- **The loose W1 and slice outputs are stale.** This run used `--c2st-only`, so `results/position_error/scores.csv` and the slice CSVs are still from the B = 20 run (41 draws).

### Next steps

1. **Average the observed AUC over several draw columns.** Fit the observed C2ST on, say, 10 independent synthetic columns, and report the mean AUC − null mean with its standard error. The null pairs would use the remaining columns, for example 10 + 2 × 99 = 208 draws. This needs a change to `run_c2st` and to the context. It removes the single-column noise that flipped Ours' verdict between runs.
2. **Check the isolated far+ path directly.** In `NonBulkModel.sample`, treat a null separation as +∞ (quintile 5, as at fit time), then rerun this C2ST at B = 99 with the same seeds. If Ours' gap and the importance of `nn_norm_range_sep` drop, the gap was that code path. If not, look at the range regimes next.
3. **Refit B2 with a larger round budget** (`num_boost_round` = 3000), then rerun. This shows whether B2's lead over Ours' gap holds once B2 has converged.
4. **Revise the B = 20 analysis.** Mark `2026-12-20_183358_9ea1730-dirty/analysis.md` as `needs_changes`, so its conclusion about Ours matches the point above.
5. **Decide which B the paper cites.** B = 20 is the specified design. B = 99 is the more informative run for Ours. Whichever is cited, report AUC − null mean with the null sd, not just p.
