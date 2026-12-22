---
suite: efficiency
test: inference_timing
script: scripts/inference.py
status: verified
author: claude-opus-5-5
written: 2026-12-21T19:23:16
reviewed: 2026-12-21T19:24:15
source: src/evaluation/contexts/efficiency/inference_timing.md
source_sha256: 33e6603de38518407e1350943e1da18f38978c11ae71d7fee67a1a963c101a67
---

# efficiency / inference_timing

## What

This test measures how long the trained abstraction takes to replace the sensing processor in a system-level simulator. It takes what the simulator would hand over for a drop: target geometry (`target.csv`) and the channel's multipath components (`snr.csv`). It times everything from there to sampled detections and position errors. This is the paper's Table VII. The paper uses it for the per-drop runtime and the speedup over the reference sensing processor (5GNRad), which appear in the abstract, Section IV-C and the conclusions.

It is a measurement, not a hypothesis test. There is no null, no p-value and no CI. The result is wall-clock seconds per stage on this machine, with the spread across repeated runs and processes.

## How

`scripts/inference.py` saves this record. The run command is `uv run python -m scripts.inference`, with defaults of 3 invocations × (1 warmup + 10 timed runs).

1. **Input.**
   - `load_raw` reads the raw `target.csv` and `snr.csv`. It does not read the feature cache: building features is part of what is timed.
   - The drops kept are the held-out drops of the usual split: `group_split` on `target.csv`'s keys, grouped by (`scenario_id`, `drop_id`), `test_size = 0.2`, seed 42. The earlier timing run on this split had 9,914 targets, 25,360 multipath components and 4,567 drops. `spec.json` records the counts.
   - Channel generation (producing the multipath components) is not timed. It happens upstream in the simulator either way.
2. **Models.** `FullClassifier` from `models/extreme/full_classifier.joblib` (detection) and `FullPositionModel` from `models/position_model.joblib` (range and angle errors). The paths come from `src/model_paths.py`. These are the retrained models (see Caveats, Model provenance).
3. **One timed run** (`run_once`), with `time.perf_counter` around each of three stages:
   - **features:** SNR and multipath aggregation (`build_snr_features`), geometry (`build_geometry_features`), the angle grid (`build_angle_features`) and nearest-neighbour features (`build_nn_features`, extreme fill for isolated targets), joined into the model feature set. The detector-estimate columns don't exist at inference time, so they are filled with nulls; they only feed labels, not features.
   - **detection:** `predict_proba` (independent and pair probabilities), `sample` (Bernoulli and categorical draws), `reassemble` (back onto targets).
   - **error:** `FullPositionModel.sample` on the detected targets only: range regime, range error, angle slips and the 3D position error.
   - **total** is the sum of the three stage times.
4. **Invocations.** The main process starts `--invocations` separate Python processes (`python -m scripts.inference --worker`). Each one loads the input and both models, times the model load once (`load_seconds`), runs `--warmup` untimed runs, then `--runs` timed runs. All runs share one `default_rng(42)`. A fresh process per invocation exposes process-to-process variation (allocator state, caches, CPU frequency) that repeated runs in one process would hide.
5. **Summary** (`summarize`). One row per invocation: mean, min and max of each stage over its runs, plus `seconds_per_drop` = mean total / number of test drops and `seconds_per_target` = mean total / number of test targets.
6. **What is stored.**
   - tables: `runs` (every timed run: invocation, stage times, targets, detections, load time) and `invocations` (the summary)
   - headline scalars: each summary column per invocation, plus its range across invocations (`_lo`, `_hi`), which is the form Table VII reports
   - spec facts: the split, the test-set size, both models with path and sha256, and `hardware` (platform, CPU model, logical cores, RAM)
   - computed notes: error generation's share of the total, that model loading is excluded, and that the reference processor is not measured here

## Expectation

**Against the paper's Table VII and the earlier timing.** Ranges are across invocation means.

| stage | paper Table VII | earlier timing (`main`, previous models, legacy far+ path) |
|---|---|---|
| features | 0.102–0.110 s | 0.038–0.041 s |
| detection | 0.107–0.117 s | 0.052–0.054 s |
| error | 0.682–0.739 s | 0.327–0.342 s |
| total | 0.892–0.966 s | 0.419–0.433 s |
| per drop | (1.95–2.12) × 10⁻⁴ s | (0.918–0.947) × 10⁻⁴ s |
| model load (excluded) | 0.035 s | 0.019–0.020 s |

The earlier timing was a plain script run on this machine on 2026-12-21, not a test record. The paper's numbers came from an earlier run on unrecorded hardware.

**What to expect.**
- **Same order as the earlier timing.** The code path and input are the same, and the retrained models have the same structure. Expect totals within about 10% of 0.42–0.43 s on this machine. A small change could come from the retrained models' tree counts (the regime classifier predicts with its best iterations, which went from 507 to 481 rounds in total over its 5 models) and from the fixed far+ path, which looks up stored breaks instead of recomputing quantiles. Both are small next to the error stage's cost.
- **Error generation dominates**, at about three quarters of the total, as in both the paper and the earlier timing. The script does not time inside the stage, so the record cannot say which part (regime classifier, range sampling, angle sampling) costs most.
- **Invocations agree** to within a few percent. A spread much larger than that means the machine was busy and the run should be repeated on an idle machine.
- **Speedup.** The record does not compute one. With the paper's reference runtime of 36.217–68.767 s per drop, a per-drop time near 0.93 × 10⁻⁴ s gives a speedup of about 3.8 × 10⁵ to 7.5 × 10⁵, about twice the paper's 1.7 × 10⁵ to 3.5 × 10⁵. The analysis should state the speedup only as this ratio, citing where the reference runtime comes from.

**What would be a problem.** A total several times the earlier timing, or error generation no longer dominating, would mean the retrained models or the code changed cost in a way not expected from the retrain. That should be explained before Table VII is updated.

## Caveats

- **Hardware dependent.** The numbers hold only for the machine in `spec.json`'s `hardware` fact. This machine runs WSL2, which is not necessarily the machine the paper's numbers or the reference runtime came from. The paper's table and the speedup must say which hardware each side used.
- **The speedup mixes two measurements.** The reference processor's per-drop runtime (36.217–68.767 s) is not measured here and may come from different hardware and a different set of drops. Treat the speedup as an order of magnitude.
- **Model provenance (retrained).** Both models are written by `uv run python -m scripts.train` (detection and position groups, on the `retrain-extreme` branch). `models/extreme/train_manifest.json` and `models/train_manifest.json` record the commit, split and feature-file hashes. `spec.json` records each model file's sha256, and `data.md` should match them against the manifests.
- **Not the same as the earlier timing.** The earlier run used the previous position model through the legacy far+ path (`legacy_far_plus_quintile`, which recomputes quantiles each call). The retrained model uses stored breaks. Any change against the earlier timing mixes the model change and the code path.
- **Model loading is excluded** from every stage and from the per-drop time. It is a one-off cost per simulation, recorded separately as `load_seconds`.
- **Per drop is an average over the test drops.** Drops have different numbers of targets and multipath components, and the batch processes all 4,567 test drops at once. A simulator calling the abstraction one drop at a time would pay per-call overhead (polars and LightGBM setup) on every drop, so the per-drop time here is a lower bound for that use.
- **Threads are not pinned.** LightGBM and polars may use several cores. The record states the logical core count but does not pin threads, so the number depends on the cores available. The reference runtime's threading is not known here either.
- **The timed work includes random draws.** All runs share one rng, so each run samples different detections and errors. The number of detected targets, and so the error stage's work, varies slightly between runs. `runs` records `n_detected` per run.
- **Warmup.** One untimed run per process absorbs import and first-call costs. The first timed run can still be slightly slower; the min and max per invocation show this.

## Review notes

_Reviewer notes go here._
