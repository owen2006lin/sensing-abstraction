---
run_id: 2026-12-21_204901_42134dc-dirty
status: draft
author: claude-opus-5-5
written: 2026-12-21T20:53:37
reviewed: 
---

# Data and split

## Dataset

- **Loader:** `load_pos()` from `src/data/load.py`, which now reads `CACHE_PATH` = `data/feature_cache_extreme/`.
- **File:** `data/feature_cache_extreme/pos_features.csv`, sha256 `875c15948547…` (`spec.json` extra.feature_file). This matches the data sha256 in `models/train_manifest.json` (position), so the range model here was trained on this file.
- **One row is one detected target.**
  - The real value scored is ISAC's `range_error_m` (`spec.json` settings.label). The features are used only by the range model to make its draws.
- **Isolated targets.** 1,927 test targets have no neighbour (`spec.json` data.test.n_isolated). In this cache their `nn_norm_range_sep` and `nn_norm_ang_sep` are 1000, not null as in the previous run's cache (`data/feature_cache/`). The rows, keys and every other column are the same.

## Split

- **Method:** `group_split(..., return_tags = True)`, a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42` (`spec.json` extra.split).
- **Training side (36,042 rows):** climatology resamples its `range_error_m`, and the Gaussian is fit to the same values (`spec.json` data.train.role). The range model is loaded from file. `scripts.train` fit it on a second group split of this side: 28,866 fit rows and 7,176 early-stopping rows (`models/train_manifest.json`). The test side was held out.
- **Test side (9,011 rows):** every W1, CRPS and CI is computed on these rows (`spec.json` data.test.role). Slices cut `bistatic_range_m` and `nn_norm_range_sep` into 8 equal-count bins; the separation slices drop the 1,927 isolated rows first (computed note), leaving bins of 885–886 rows.
- **Inside the test:** 1000 scene-bootstrap resamples (`bootstrap_seed = 42`, groups (`scenario_id`, `drop_id`)), the same resamples for every model. The W1 null pools the real column with the 199 draw columns; it has no resampling.

## Groups and seeds

- **Groups:** the split and the scene bootstrap both group by a polars hash of (`scenario_id`, `drop_id`), with polars 1.44.1, the same as both training manifests.
- **Split seed:** `random_state = 42`.
- **Draw seed:** `default_rng(42)`, shared by climatology, the Gaussian and the range model, in that order (`spec.json` settings.draw_order).
  - Each model gets **199 draws** per target (`spec.json` settings.n_draws, `N_DRAWS` in `src/evaluation/range_tests.py`). The previous run had 30.
  - The draws are this script's own; they differ from `position_error/w1_crps`'s, since each script has its own rng order.
- **Bootstrap seed:** 42, percentile CIs at α = 0.05.
- **W1 null:** one-sided, p = (1 + #{draw score ≥ real score}) / 200, floor 0.005 (settings.null_p_floor).

## Scenario breakdown

| split | rows | scenarios | drops | drops with 1 / 2 / 3 / 4 / 5 targets |
|---|---|---|---|---|
| train | 36,042 | 5 | 17,910 | 9,248 / 3,076 / 2,683 / 1,922 / 981 |
| test | 9,011 | 5 | 4,478 | 2,295 / 792 / 679 / 465 / 247 |

These are identical to the previous run's data facts and to the manifest's held-out test entry. 1,927 test rows are isolated (`spec.json` data.test.n_isolated).

ISAC regime counts (`label_regime`, `spec.json` data.*.regime_counts):

| regime | train | test |
|---|---|---|
| bulk | 34,561 (95.89%) | 8,646 (95.95%) |
| far+ | 845 (2.34%) | 226 (2.51%) |
| sideband+ | 230 (0.64%) | 58 (0.64%) |
| sideband− | 230 (0.64%) | 40 (0.44%) |
| near | 152 (0.42%) | 37 (0.41%) |
| far− | 24 (0.07%) | 4 (0.04%) |

## Models

I checked the range model's sha256 against the file on disk after the run (it matches). The manifest records the feature file's sha256 but not the model file's own.

- **climatology:** no file. It resamples each test target's 199 draws from the 36,042 training-side `range_error_m` values, independently of the features. It is the CRPSS reference.
- **gaussian:** no file. N(mean, std) of the same 36,042 values (numpy std, ddof 0), the B1 error model.
- **range model:** the `range_model` of the `FullPositionModel` in `models/position_model.joblib`, sha256 `9ab734efd311…`, modified 2026-12-21T19:25:20. Refit by `scripts.train`'s `position` group.
  - Regime classifier best iterations 111, 96, 91, 75, 108; bias [0, 0.0434, 0.0578, 0.0170, 0.4829, 0.1087]; far+ breaks 0.2593, 1.647, 25.76, 78.39 with `far_plus_fill` 1000. These are the check-fit values the context quotes: outside this record I compared the retrained model's full `describe()` with the check fit's, and they are identical. It samples far+ through the stored breaks, not the legacy rule.

## Notes

- **The run came from a working tree with uncommitted changes**, but only retrained model files, manifests and record pointers. The code is commit `42134dc`.
- **The manifests don't record model-file sha256.** The context asked for the spec hashes to be checked against the manifests. I checked them against the files on disk instead (see Models).
- **Invocation.** `uv run python -m src.evaluation.range_tests`, after `position_error/c2st`, `w1_crps` and `slices` in the same chain.
