---
run_id: 2026-12-21_211224_42134dc-dirty
status: draft
author: claude-opus-5-5
written: 2026-12-21T21:16:50
reviewed: 
---

# Data and split

## Dataset

- **Loader:** `load_raw(names = ["target", "detection", "error", "snr"])` from `src/data/load.py`, which reads the raw simulator tables, not the feature cache. Only `target.csv` (target geometry) and `snr.csv` (multipath components) are used; building features from them is part of what is timed.
- **One row of `target.csv` is one target in one drop.** One row of `snr.csv` is one multipath component of a target.
- **Test input** (`spec.json` data.test): 9,914 targets in 4,567 drops over 5 scenarios, with 25,360 multipath components. Every timed run processes all of it.

## Split

- **Method:** `group_split` on `target.csv`'s keys, a `GroupShuffleSplit` with `test_size = 0.2` and `random_state = 42` (`spec.json` extra.split). The test drops are kept, and `snr.csv` is cut to the same drops with a semi join.
- **This is the detection test split.** Its counts (9,914 targets, 4,567 drops, drops with 1 / 2 / 3 / 4 / 5 targets = 2,035 / 1,016 / 628 / 477 / 411) match the detection records' test side (`detection/brier` 2026-12-21_192803) and `models/extreme/train_manifest.json`'s held-out entry. So no timed target was used to train the detection model.
- **No training happens in this test.** The training side is not read.

## Groups and seeds

- **Split groups:** a polars hash of (`scenario_id`, `drop_id`), polars 1.44.1, the same as the training manifests.
- **Split seed:** `random_state = 42`.
- **Draw seed:** each invocation creates one `default_rng(42)` (`spec.json` settings.draw_seed) and uses it for its warmup and its 10 timed runs in turn, so each run samples different detections and errors. All three invocations use the same seed, so invocation i's runs draw the same values as invocation j's.
- **Timer:** `time.perf_counter` around each stage inside each run (settings.timer).

## Scenario breakdown

| split | targets | drops | scenarios | drops with 1 / 2 / 3 / 4 / 5 targets | multipath components |
|---|---|---|---|---|---|
| test | 9,914 | 4,567 | 5 | 2,035 / 1,016 / 628 / 477 / 411 | 25,360 |

The number of detected targets, and so the error stage's work, varies from run to run: 8,939 to 8,979 across the 30 timed runs (`tables/runs.csv`).

## Models

I checked each sha256 against the file on disk after the run (both match). The manifests record the feature file's sha256 but not the model files' own.

- **detection:** `FullClassifier` from `models/extreme/full_classifier.joblib`, sha256 `3f6b34abfb50…`, modified 2026-12-21T19:25:16. The same file as every detection record of this retrain.
- **position:** `FullPositionModel` from `models/position_model.joblib`, sha256 `9ab734efd311…`, modified 2026-12-21T19:25:20. The same file as every position record of this retrain. It samples far+ through its stored breaks.

## Notes

- **Hardware** (`spec.json` extra.hardware): Intel Core Ultra 5 225H, 8 logical cores, 12.3 GB RAM, Linux 6.18 under WSL2. The paper's Table VII text states an Intel Core i7-8700K (six cores, twelve threads) with 8.3 GB RAM, so the paper's timings were not measured on this machine.
- **The machine was idle when the run started.** No test was running. The load average was 3.37, decaying from the tests that had just finished.
- **The run came from a working tree with uncommitted changes**, but only retrained model files, manifests, record pointers and `README.md`. The code is commit `42134dc`.
