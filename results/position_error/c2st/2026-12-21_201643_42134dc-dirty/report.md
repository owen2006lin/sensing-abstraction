# position_error / c2st : 2026-12-21_201643_42134dc-dirty

**Run status:** reviewed

| section | status | author | written | reviewed |
|---|---|---|---|---|
| Context | verified | claude-opus-5-5 | 2026-12-21T19:23:15 | 2026-12-21T19:24:14 |
| Data and split | written | claude-opus-5-5 | 2026-12-21T20:21:10 | no sign-off |
| Analysis | verified | claude-opus-5-5 | 2026-12-21T20:21:41 | 2026-12-21T22:40:05 |

| key | value |
|---|---|
| created | 2026-12-21T20:16:43 |
| previous run | 2026-12-20_191325_9ea1730-dirty |
| exact rerun of | – |

**Computed notes**

- C2ST p value at its floor 1/(99 + 1) = 0.0100 for: climatology, direct (B2).
- climatology: null AUCs range 0.4830 to 0.5113, observed AUC 0.8709; top features by gain: bistatic_range_m (1.49e+04), err_3d (1.28e+04), abs_frac_v (1.27e+04).
- direct (B2): null AUCs range 0.4919 to 0.5092, observed AUC 0.5182; top features by gain: err_3d (4.39e+03), rx_elevation_deg (755), abs_frac_v (748).
- position model: null AUCs range 0.4946 to 0.5087, observed AUC 0.5073; top features by gain: err_3d (2.8e+03), abs_bistatic_doppler_hz (709), rx_elevation_deg (693).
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

`scripts/position_testing.py` builds the draws once with `cached_models`, then calls `c2st_models(X_val, y_true, scene, models, n_null = N_NULL)` from `src/evaluation/suites/positional_tests.py`. B, the number of null replications, is a run setting: `--n-null B` (default 20), with **`N_DRAWS = 2B + 1`**. Both are recorded in `spec.json` (settings.n_null, settings.n_draws). **B = 20** (41 draws) is the paper's design. **B = 99** (199 draws) is the higher-resolution check. This rerun uses **B = 99** (`--n-null 99`), like the previous run, so it shares its draws with `w1_crps` and `slices`. Below, B and N_DRAWS refer to whichever the run used. `--c2st-only` skips the loose W1/CRPS and slice outputs, which do not belong to this test.

1. **Data and split.**
   - `load_pos()` reads `data/feature_cache_extreme/pos_features.csv` (`CACHE_PATH`), with one row per detected target. Isolated targets' neighbour separations are 1000 there, not null.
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

**Range model, in full (for reproducibility).** The code is in `src/components/range/`. Fitted values below are from the check fit of the retrained model (see Caveats, Model provenance). The run's `spec.json` records the retrained file's own values and sha256.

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
  - It is cross-fitted as 5 models over scene folds of the fit rows (`assign_folds`, seed 0). Each stops early after 100 rounds without improvement on the early-stopping rows. Best iterations: 111, 96, 91, 75, 108 (previous model: 100, 92, 98, 99, 118).
  - A per-class bias is fit by minimising log loss on the out-of-fold raw scores (`fit_bias`, with bulk fixed at 0). It is [0, 0.0434, 0.0578, 0.0170, 0.4829, 0.1087] for bulk, sideband+, sideband−, far+, far−, near (previous model: [0, 0.0497, 0.0659, 0.0283, 0.4718, 0.1081]).
  - `predict_proba` averages softmax(raw + bias) over the 5 models. `sample` draws one regime per target from those probabilities.
- **Bulk sampler** (`BulkModel`, regime 0).
  - A linear regression of range error on `bistatic_range_m`, fit on the bulk fit rows. Rows with `bistatic_range_m` < 110 m and |e| < 0.03 m are excluded (`MASK_MAX_RANGE`, `MASK_MAX_ERROR`).
  - Fitted slope −1.425e-4 m per metre of bistatic range, intercept 0.2283 m.
  - A draw is intercept + slope × `bistatic_range_m` + a residual picked uniformly from the 27,513 stored training residuals (range −0.690 to 0.678 m, sd 0.351 m).
  - No perturbation is added, and the result is not clipped to the bulk band, so a bulk draw can fall outside [−0.52, 0.82].
  - `RangeModel.describe` lists `nn_norm_range_sep` as a bulk feature, but the bulk sampler does not use it.
- **Non-bulk samplers** (`NonBulkModel`, regimes 1–5). A draw picks a value uniformly from the fit rows' ISAC range errors in the sampled regime (pool sizes in the table). Sideband+, sideband−, far− and near draws are then perturbed (see below). Far+ instead picks within a neighbour-separation quintile and is not perturbed.
- **Nearest-neighbour conditioning intervals** (far+ only; no other regime conditions on separation).
  - At fit time, the 673 far+ fit rows' `nn_norm_range_sep` is cut at the 20/40/60/80% quantiles of the pool (`far_plus_breaks`: nearest interpolation, duplicates removed, all below the max) into bins (b[i−1], b[i]]. The extreme cache has no nulls: the 2 isolated far+ fit rows carry 1000, the pool's maximum, so `far_plus_fill` = 1000 and they sit in quintile 5. Check-fit values:

    | quintile | separation range in the pool | rows |
    |---|---|---|
    | 1 | 0.0 – 0.2593 | 135 |
    | 2 | 0.2713 – 1.647 | 135 |
    | 3 | 1.663 – 25.76 | 134 |
    | 4 | 25.89 – 78.39 | 135 |
    | 5 | 78.52 – 249.1, plus the 2 isolated rows at 1000 | 134 |

  - At sampling time, a target's quintile comes from the same stored breaks (`far_plus_quintile`): 0.2593, 1.647, 25.76, 78.39. Test targets are binned exactly as the pool was, and an isolated target (1000, or a null replaced by `far_plus_fill`) draws from quintile 5. The previous model recomputed the breaks at sampling time and put isolated targets in quintile 1 (`legacy_far_plus_quintile`); the retrained model does not use that path.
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

**Against the previous run.** The previous run (`2026-12-20_191325_9ea1730-dirty`, B = 99) separated all three models at the p floor: Ours AUC 0.5089 (0.0092 above its null mean, about 3.4 null sd), B2 0.0180 above, climatology 0.3698 above. The draw count and the discriminator settings are the same, so differences come from the retrain plus draw noise of about one null sd (see the first caveat). Expect the same ranking, climatology ≫ B2 > Ours. If the far+ fix matters for the conditional distribution, Ours' importance plot should lose any `nn_norm_range_sep` or `n_targets` signal paired with `err_3d`.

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
- **What the C2ST can see.** It sees only (features, `err_3d`), not the range and angle components. Ours draws range and angle errors independently given the features. Any real dependence between them is visible only through their combined 3D error.
- **Isolated targets' separations.** `nn_norm_range_sep` is 1000 for the 1,927 held-out targets with no neighbour (it was null in the previous run, which LightGBM treated as missing). The real and synthetic copies of a target always share the value, so it carries no label information.
- **Model provenance (retrained).** `models/position_model.joblib` and B2 (`src/evaluation/baselines/models/quantile.joblib`) are retrained by `uv run python -m scripts.train` (its `position` and `baselines` groups, on the `retrain-extreme` branch) from `data/feature_cache_extreme/pos_features.csv`. Both use the same two drop-grouped splits as before: train / test, then fit / early stopping, `test_size = 0.2`, seed 42, giving 28,866 fit rows and 7,176 early-stopping rows. `models/train_manifest.json` and `src/evaluation/baselines/models/train_manifest.json` record the commit, environment, split and feature-file sha256. Check both files' sha256 in `spec.json` against them. Fitted values quoted here come from a check fit with the same code and recipe on 2026-12-21 (the fits are seeded and run on CPU); `spec.json` must confirm them.
- **What the retrain changes.** Two things change at once, so this run alone can't pin a difference on one of them:
  - **Encoding.** Isolated targets (no neighbour in the drop; 1,927 of the 9,011 test rows) now carry `nn_norm_range_sep` = `nn_norm_ang_sep` = 1000 instead of null. The range regime classifier and B2 see a large separation instead of a missing value. The slip model's closeness feature, exp(−separation / 5), is about 0 either way.
  - **The far+ fix.** The retrained range model stores its far+ quintile breaks at fit time (`far_plus_breaks`), and isolated targets fall in the most-separated quintile. The previous model sampled with the pre-fix rule (`legacy_far_plus_quintile` in `src/components/range/distributions.py`), which put isolated targets in quintile 1, the closest-neighbour pool. Isolated targets are rarely sampled into far+ (about 0.8 per pass over the test rows with the previous model), so this part should barely move pooled scores.
  - The test rows, the split and ISAC's errors are unchanged, and climatology resamples the same training errors.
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

| split | rows | n_scenarios | n_drops | targets_per_drop | role | n_isolated |
|---|---|---|---|---|---|---|
| train | 36042 | 5 | 17910 | 1: 9248, 2: 3076, 3: 2683, 4: 1922, 5: 981 | climatology resamples its errors | – |
| test | 9011 | 5 | 4478 | 1: 2295, 2: 792, 3: 679, 4: 465, 5: 247 | real rows of every C2ST | 1927 |

### Models

| model | class | file | sha256 | modified |
|---|---|---|---|---|
| climatology | – | – | – | – |
| direct (B2) | QuantileErrorModel | src/evaluation/baselines/models/quantile.joblib | ecf8e8ac3126 | 2026-12-21T19:25:55 |
| position model | FullPositionModel | models/position_model.joblib | 9ab734efd311 | 2026-12-21T19:25:20 |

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
        995,
        998,
        1000,
        1000,
        1000,
        1000,
        999,
        1000,
        1000,
        1000,
        1000,
        1000,
        1000,
        1000,
        1000,
        1000,
        1000,
        1000,
        998,
        999,
        1000,
        998,
        999,
        1000,
        540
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
                111,
                96,
                91,
                75,
                108
              ],
              "bias": [
                0.0,
                0.04337468911080096,
                0.05777030828781346,
                0.016989157124702888,
                0.4829339818359988,
                0.10874933672248288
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
              "sampling": "empirical resampling per region + jitter (src/components/range/jitter.py), far+ resampled within nn_norm_range_sep quintiles, null separation set to the far+ pool's max"
            },
            "fitted": {
              "rows_per_region": {
                "sideband+": 182,
                "sideband-": 188,
                "far+": 673,
                "far-": 19,
                "near": 119
              },
              "far_plus_fill": 1000.0,
              "far_plus_breaks": [
                0.259283055972098,
                1.64668596279781,
                25.7644236355685,
                78.3915591653607
              ]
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
| feature_file | path: data/feature_cache_extreme/pos_features.csv, sha256: 875c159485473d1680eacd20e956a44be1d2f3bc409fd5e05e1c8df126c24176 |
| split | method: GroupShuffleSplit by (scenario_id, drop_id) via group_split, test_size: 0.2, random_state: 42 |

### Environment

| key | value |
|---|---|
| commit | 42134dc (retrain-extreme) |
| uncommitted changes | yes, 16 files, sha256 e210b41ba349 |
| untracked files | 7 |
| python | 3.12.3 |
| packages | numpy 2.5.2, polars 1.44.1, scikit-learn 1.9.0, lightgbm 4.7.0.99, plotly 7.0.0, kaleido 1.5.2, scipy 1.18.1, shap 0.52.0 |
| platform | Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| timestamp | 2026-12-21T20:16:43 |

### Data and split (agent)

#### Dataset

- **Loader:** `load_pos()` from `src/data/load.py`, which now reads `CACHE_PATH` = `data/feature_cache_extreme/`.
- **File:** `data/feature_cache_extreme/pos_features.csv`, sha256 `875c15948547…` (`spec.json` extra.feature_file). This matches the data sha256 in both `models/train_manifest.json` (position) and `src/evaluation/baselines/models/train_manifest.json` (quantile), so all three models here were trained on this file.
- **One row is one detected target.**
  - The discriminator's inputs are the 24 `PosFeature` columns plus `err_3d`, 25 columns in all (`spec.json` settings.features).
  - The real `err_3d` is ISAC's `position_error_3d_m`.
- **Isolated targets.** 1,927 test targets have no neighbour (`spec.json` data.test.n_isolated). In this cache their `nn_norm_range_sep` and `nn_norm_ang_sep` are 1000, not null as in the previous run's cache (`data/feature_cache/`). The rows, keys and every other column are the same.

#### Split

- **Method:** `group_split(..., return_tags = True)`, a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42` (`spec.json` extra.split).
- **Training side (36,042 rows):** used only by climatology, which resamples its `position_error_3d_m`. B2 and the position model are loaded from file. `scripts.train` fit them on a second group split of this side: 28,866 fit rows and 7,176 early-stopping rows (both manifests). The test side was held out.
- **Test side (9,011 rows):** every C2ST uses these rows. Each discriminator is trained on 18,022 rows: the 9,011 real rows plus 9,011 synthetic rows.
- **Folds inside the test:** `GroupKFold(n_splits = 5)` over scenes, so a target's real and synthetic copies always share a fold. Every AUC is out of fold. The same folds are used for the observed C2ST and all 99 null C2STs of each model.

#### Groups and seeds

- **Groups:** the split and the C2ST folds both group by a polars hash of (`scenario_id`, `drop_id`), with polars 1.44.1, the same as both training manifests.
- **Split seed:** `random_state = 42`.
- **Draw seed:** `default_rng(42)`, shared by climatology, direct (B2) and the position model, in that order.
  - Each model gets **199 draws** (`spec.json` settings.n_draws), for **B = 99** null pairs (settings.n_null), the same settings as the previous run.
  - Column 0 is the observed synthetic sample; columns 1–198 form the 99 null pairs.
- **Discriminator seed:** LightGBM `seed = 42` in `C2ST_PARAMS`, 6 threads, no `deterministic` flag. `GroupKFold` has no seed.
- **Null:** p = (1 + #{null AUC ≥ observed}) / 100, floor 0.01.

#### Scenario breakdown

| split | rows | scenarios | drops | drops with 1 / 2 / 3 / 4 / 5 targets |
|---|---|---|---|---|
| train | 36,042 | 5 | 17,910 | 9,248 / 3,076 / 2,683 / 1,922 / 981 |
| test | 9,011 | 5 | 4,478 | 2,295 / 792 / 679 / 465 / 247 |

These are identical to the previous run's data facts and to the manifests' held-out test entry. 1,927 test rows are isolated, the same count as the previous run's null separations.

#### Models

I checked each sha256 below against the file on disk after the run (all match). The manifests record the feature file's sha256 but not the model files' own.

- **climatology:** no file. It resamples each test target's 199 draws from the 36,042 training-side `position_error_3d_m` values, independently of the features.
- **direct (B2):** `QuantileErrorModel` from `src/evaluation/baselines/models/quantile.joblib`, sha256 `ecf8e8ac3126…`, modified 2026-12-21T19:25:55. Refit by `scripts.train`'s `baselines` group on the extreme cache.
  - 25 quantile regressors on log error, τ from 0.005 to 0.995. Best iterations (`spec.json`): 24 of 25 at 995–1000 of their 1000-round cap, the 0.995 quantile at 540.
- **position model:** `FullPositionModel` from `models/position_model.joblib`, sha256 `9ab734efd311…`, modified 2026-12-21T19:25:20. Refit by `scripts.train`'s `position` group.
  - Regime classifier best iterations 111, 96, 91, 75, 108; bias [0, 0.0434, 0.0578, 0.0170, 0.4829, 0.1087]; far+ breaks 0.2593, 1.647, 25.76, 78.39 with `far_plus_fill` 1000. These are the check-fit values the context quotes: outside this record I compared the retrained model's full `describe()` with the check fit's, and they are identical.

#### Notes

- **The run came from a working tree with uncommitted changes**, but only retrained model files, manifests and record pointers. The code is commit `42134dc`.
- **The manifests don't record model-file sha256.** The context asked for the spec hashes to be checked against the manifests. I checked them against the files on disk instead (see Models).
- **Invocation.** The run was started as `uv run python -m scripts.position_testing --n-null 99` (no `--c2st-only`), so the `w1_crps` and `slices` records come from the same invocation and the same draws.

## 3. Results

### Headline numbers

| model | auc | acc | null_mean | null_95 | p_value | auc_minus_null_mean |
|---|---|---|---|---|---|---|
| climatology | 0.8709 | 0.8091 | 0.4995 | 0.5093 | 0.01 | 0.3714 |
| direct (B2) | 0.5182 | 0.513 | 0.4995 | 0.5063 | 0.01 | 0.01863 |
| position model | 0.5073 | 0.5022 | 0.5002 | 0.5053 | 0.02 | 0.007083 |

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

With B = 99 and the retrained models, climatology and B2 are still separated from ISAC at the p floor (0.01). Ours (the position model) is just inside: AUC 0.5073, 0.0071 above its null mean (about 2.4 null sd), with one of its 99 null AUCs above it, so p = 0.02. The ranking climatology ≫ B2 > Ours holds. The clearest change is in the importance plots: neighbour separation, second for both B2 and Ours in the previous run, has dropped to 8th–10th for both. So that signal came from the null encoding of isolated targets, not from Ours' far+ sampling.

### Against expectation

From `tables/c2st.csv`, with null sd computed from `tables/c2st_null_aucs.csv`:

| model | AUC | accuracy | null mean | null sd | null max | AUC − null mean | p |
|---|---|---|---|---|---|---|---|
| climatology | 0.8709 | 0.8091 | 0.4995 | 0.0062 | 0.5113 | 0.3714 | 0.01 (floor) |
| direct (B2) | 0.5182 | 0.5130 | 0.4995 | 0.0039 | 0.5092 | 0.01863 | 0.01 (floor) |
| position model | 0.5073 | 0.5022 | 0.5002 | 0.0029 | 0.5087 | 0.007083 | 0.02 |

- **Climatology is clearly separated, so the discriminator has power.** Confirmed: AUC 0.8709, accuracy 0.8091, about 60 null sd above its null mean. Its top features by gain are the same as before: `bistatic_range_m` (20.3%), `err_3d` (17.3%), `abs_frac_v` (17.3%) and `abs_frac_u` (16.5%), the range scaling and grid position that climatology ignores.
- **Ours has a lower AUC than B2.** Confirmed: 0.5073 against 0.5182. The gaps to the null mean are 0.0071 and 0.0186, so Ours' gap is 38% of B2's.
- **A good model has an AUC inside its null range and a p above the floor.** Borderline for Ours. Its AUC is inside the null's range (largest null 0.5087), but above the second largest (0.5062), so p = 0.02: it would be rejected at 0.05. At about 2.4 null sd it is weaker evidence of a mismatch than the previous run's 3.4 sd.
- **No single feature should dominate Ours' importance plot.** Confirmed in the same sense as before. `err_3d` has 23.6% of gain, as it must (it is the only column where real and synthetic rows differ). The next features are `abs_bistatic_doppler_hz` 6.0%, `rx_elevation_deg` 5.9%, `abs_frac_v` 5.5% and `bistatic_range_m` 5.4%, a flat spread.
- **The far+ check the context set.** The context said that if the far+ fix matters, Ours' importance plot should lose its `nn_norm_range_sep` signal. It has: `nn_norm_range_sep` went from 2nd (7.2%) to 8th. But B2, which has no far+ path, shows the same drop, from 2nd (6.3%) to 10th. The cause the two models share is the encoding. In the previous run, 1,927 test rows had a null separation, and LightGBM can send missing values down their own branch in every split. The discriminator was apparently using that branch to find where the models' errors differ. With a value of 1000 the isolated rows are just the far end of an ordinary feature. This record can't separate the two changes for Ours, but the B2 drop shows the encoding alone is enough to explain it.
- **Against the previous run: ranking holds, changes within draw noise.** Confirmed. See Change since last run.

### Effect size vs significance

- **Climatology and B2 are at the floor** with effects of about 60 and 4.8 null sd. 99 nulls can't resolve effects that size, so p carries no information beyond "separated".
- **Ours: p = 0.02, effect 0.0071 AUC.** The discriminator, using all 24 features and the error, ranks a random real row above a random simulated one about 50.7% of the time. That is a small conditional mismatch, 38% of B2's and about 2% of climatology's. With 18,022 rows it sits right at the edge of detectability: one null pair of 99 produced a larger AUC.
- **Single-column noise.** The observed AUC is from one synthetic column, whose own noise is about one null sd (0.0029). So Ours' gap from this run alone is roughly 0.007 ± 0.003. Across the three runs so far (B = 20, the previous B = 99 run and this one), Ours' gap has been 0.0035, 0.0092 and 0.0071: consistently positive and small, between about 0.003 and 0.009.
- **For the paper:** Table V reports only the AUC, so p doesn't change the table. The text's claim that both learned models are close to 0.5 holds. If p is reported anywhere, it should be 0.02 for Ours, not at the floor.

### Change since last run

The previous run is `2026-12-20_191325_9ea1730-dirty`, with the same B = 99 and 199 draws. It is not an exact rerun: the feature cache changed (isolated separations null → 1000) and both learned models were retrained.

| model | AUC (previous → now) | AUC − null mean | null sd | p |
|---|---|---|---|---|
| climatology | 0.8693 → 0.8709 | 0.3698 → 0.3714 | 0.0059 → 0.0062 | 0.01 → 0.01 |
| direct (B2) | 0.5176 → 0.5182 | 0.01798 → 0.01863 | 0.0037 → 0.0039 | 0.01 → 0.01 |
| position model | 0.5089 → 0.5073 | 0.009246 → 0.007083 | 0.0027 → 0.0029 | 0.01 → 0.02 |

- **Climatology moved by 0.0016.** Its draws are unchanged (same rng order, same training errors), so this change comes from the discriminator: its inputs now carry 1000 instead of null for the isolated rows, which changes its splits. That is about 0.3 null sd.
- **B2 moved by 0.0006, about 0.2 null sd.** Draw and retrain noise.
- **Ours moved by −0.0022, about 0.8 null sd,** and its p moved one step off the floor. That is within the single-column noise. B2's and Ours' draws differ from the previous run because both models were refit, and Ours' regime draws also change how far it advances the shared rng. So this run can't say whether the retrain improved Ours. It can say the retrain didn't make it worse.
- **The importance shift** for B2 and Ours (neighbour separation 2nd → 8th–10th) is the one change clearly beyond noise (see Against expectation).

### Concerns and anomalies

- **One observed column still decides Ours' verdict.** At 2.4 null sd, Ours' p would move between the floor and well above 0.05 with a different draw column. Neither this run nor the previous one should be cited as "Ours is (not) distinguishable" on p alone.
- **B2 is probably still capped, not converged.** 24 of its 25 regressors stopped at 995–1000 of 1000 rounds. The Ours vs B2 comparison may flatter Ours.
- **Paper numbers.** Table V's C2ST rows (0.869 / 0.518 / 0.509) become 0.871 / 0.518 / 0.507. The text's "0.868 for climatology" was already off by 0.001 from the previous run, and is now 0.871.
- **Run from a working tree with uncommitted changes,** only retrained models, manifests and record pointers. The code is commit `42134dc`.

### Next steps

1. **Average the observed AUC over several draw columns.** Still the main fix, carried over from the previous run: fit the observed C2ST on, say, 10 synthetic columns and report the mean gap with its standard error. That removes the single-column noise that moves Ours' p between runs.
2. **Refit B2 with a larger round budget** (`num_boost_round` = 3000) and rerun, to check that B2's larger gap holds once it has converged.
3. **Update Table V's C2ST rows and the text's climatology AUC** to this run's values.

### Review notes

_Reviewer notes go here._
