---
suite: position_error
test: c2st
script: scripts/position_testing.py
status: verified
author: claude-opus-5-5
written: 2026-12-20T19:01:08
reviewed: 2026-12-20T19:07:52
source: src/evaluation/contexts/position_error/c2st.md
source_sha256: 6fa9bd98561e6e7de337b87c5b8a8e8678b92a2cee101ac6c5b1221a4f4c2578
---

# position_error / c2st

## What

This test asks whether a classifier can tell real 3D position errors from simulated ones once it also sees each target's features. It is a classifier two-sample test (C2ST):
- A LightGBM discriminator is trained on rows of (features, 3D error).
- Real rows carry ISAC's error. Synthetic rows carry the same features with one draw of a model's error.
- It is scored by out-of-fold AUC on held-out scenes.

It compares three models:
- **climatology:** training errors resampled, ignores the features
- **the quantile regressor:** B2, a direct quantile GBM from features to 3D error
- **Ours:** `FullPositionModel`, with sampled range and angle errors combined through the geometry

Pooled W1 and CRPS (`position_error/w1_crps`) compare the marginal error distribution, or score each point on its own. The C2ST tests the conditional, p(error | features), all at once. A model whose errors have the right overall spread but sit on the wrong targets is caught here and not there. This matters for the simulator, because downstream users condition on geometry: they want the right error for a target at a given range and angle, not just the right histogram.

## How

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

## Expectation

**Effect size is AUC − the null mean.** The null mean should be close to 0.5. With 18,022 rows, the null AUCs should cluster within a few thousandths of it, so the spread of the B null values is the noise scale. An AUC of 0.55 means the discriminator ranks a random real row above a random synthetic one 55% of the time. That is modest, but visible across 9,011 targets.

**A good model** has an AUC inside the null's range and a p well above the floor, and no single feature dominates its importance plot.

**A bad model** has an AUC above all B null values. Its importance plot says which features let the discriminator separate the rows. For example, `err_3d` with `bistatic_range_m` at the top points to an error that is wrong at some ranges.

**Climatology.** Its errors ignore the features. ISAC's 3D error scales with range, since the cross-range part is R·Δangle, and depends on grid position. Expect a high AUC and p at the floor. This is the check that the discriminator is strong enough. If climatology is not clearly separated, the test cannot judge the other two.

**Quantile regressor vs Ours.** Ours reproduces the angle error's grid structure exactly for every target that does not slip, which is about 97% of rows (`position_error/angle_w1`). Its remaining freedom is the range error and the rare slips. B2 models the 3D error as a smooth conditional distribution. It cannot reproduce how the error depends on `frac_u`, `frac_v`, `u_true` and `v_true`, which the discriminator can see. Its cut-off tails also lose the outer 1%. Expect Ours to have the lower AUC. If B2 matches or beats Ours, the range model is the likely weak point: look for `bistatic_range_m`, `nn_norm_range_sep` or the channel features near the top of Ours' importance.

**Significance.** With B = 20 the floor is 1/21 ≈ 0.0476, just under 0.05, so "p < 0.05" means exactly "above all 20 null AUCs". With B = 99 the floor is 0.01, and p can place an AUC within the null instead of only against its maximum. Neither can tell a small miss from a large one. A large discriminator on 18k rows will often find something, so Ours at the floor would not be a surprise. Read the AUC − null mean and the importance plot to decide whether the miss matters.

## Caveats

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

## Review notes

_Reviewer notes go here._
