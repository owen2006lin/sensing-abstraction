"""
Time the trained sensing abstraction end to end on the held out test drops (paper Table VII), as a test record.

The input is what a system level simulator would hand the abstraction: target geometry (target.csv) and the
channel multipath components (snr.csv). Everything downstream of that is timed, in three stages:
    features  : SNR / multipath aggregation, geometry, angle grid and nearest neighbour features
    detection : FullClassifier probabilities, Bernoulli / categorical draws, reassembly onto targets
    error     : FullPositionModel range + angle draws and the 3D position error, for detected targets only
Model loading is timed once per invocation and reported apart from the runs. Channel generation is not timed.

Each invocation is a separate Python process (one warmup, then the timed runs), so the spread across invocations
shows process to process variation. Saved in results/efficiency/inference_timing/<run_id>/

Run from the repo root (data and model paths are relative):
    uv run python -m scripts.inference                                  # 3 invocations x (1 warmup + 10 runs)
    uv run python -m scripts.inference --invocations 3 --runs 10 --warmup 1
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from src.data.load import load_raw, group_split, KEYS, TEST_SIZE, SPLIT_SEED
from src.feature_building.snr import build_snr_features
from src.feature_building.nn import build_nn_features
from src.feature_building.geo import build_geometry_features
from src.feature_building.quantization import build_angle_features
from src.data.features import IndepFeature, PairFeature, PosFeature
from src.components.detection import FullClassifier
from src.components.position import FullPositionModel
from src.evaluation.record import TestRecord
from src.model_paths import DETECTION_MODEL_PATH, POSITION_MODEL_PATH

SEED = 42
STAGES = ["features", "detection", "error", "total"]
WORKER_PREFIX = "TIMING_JSON "      # marks the worker's result line on stdout

# build_geometry_features / build_angle_features also derive label columns from the detector's estimates.
# Those don't exist at inference time, so they are filled with nulls (only the true geometry columns are features)
ESTIMATE_COLUMNS = ["estimated_bistatic_range_m", "estimated_rx_azimuth_deg", "estimated_rx_elevation_deg"]
FEATURE_COLUMNS = list(dict.fromkeys([feature.value for feature in [*IndepFeature, *PairFeature, *PosFeature]]))


#=====================================Data=====================================#
# The same scene grouped split as scripts/train.py and the evaluation scripts: 20% of drops, seed 42
def test_split(target : pl.DataFrame, snr : pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    tags = target.select(KEYS)
    [_, test_tags,
     _, _] = group_split(tags, tags, tags)
    test_drops = test_tags.select(["scenario_id", "drop_id"]).unique()
    return (target.join(test_drops, on = ["scenario_id", "drop_id"], how = "semi"),
            snr.join(test_drops, on = ["scenario_id", "drop_id"], how = "semi"))


def load_test_inputs() -> tuple[pl.DataFrame, pl.DataFrame]:
    target, _, _, snr = load_raw(names = ["target", "detection", "error", "snr"])
    return test_split(target, snr)


def build_features(target : pl.DataFrame, snr : pl.DataFrame) -> pl.DataFrame:
    snr_features = build_snr_features(snr)
    target = target.with_columns([pl.lit(None, dtype = pl.Float64).alias(column) for column in ESTIMATE_COLUMNS])
    geometry_features = build_geometry_features(target)
    angle_features = build_angle_features(target)
    nn_features = build_nn_features(target)
    features = pl.concat([target.select(KEYS), geometry_features, angle_features, nn_features],
                         how = "horizontal_extend")
    features = features.join(snr_features, on = KEYS, how = "left")
    return (features.with_columns(target["bistatic_range_m"], target["rx_elevation_deg"],
                                  target["rx_azimuth_deg"], target["radial_velocity"])
                    .select([*KEYS, *FEATURE_COLUMNS]))


#=====================================Timing (one invocation)=====================================#
def run_once(target, snr, classifier, position_model, rng) -> dict:
    seconds = {}
    start = time.perf_counter()
    features = build_features(target, snr)
    seconds["features"] = time.perf_counter() - start

    start = time.perf_counter()
    indep_probabilities, pair_probabilities = classifier.predict_proba(features)
    indep_samples, pair_samples = classifier.sample(indep_probabilities, pair_probabilities, rng)
    features = classifier.reassemble(features, indep_samples, pair_samples)
    seconds["detection"] = time.perf_counter() - start

    start = time.perf_counter()
    detected = features.filter(pl.col("detected"))
    position_model.sample(detected.select([feature.value for feature in PosFeature]), rng)
    seconds["error"] = time.perf_counter() - start

    seconds["total"] = seconds["features"] + seconds["detection"] + seconds["error"]
    return {**seconds, "n_targets" : features.height, "n_detected" : detected.height}


# One invocation, run in its own process by run_invocations: load, warm up, time, print the result as one JSON line
def worker(options):
    target, snr = load_test_inputs()

    start = time.perf_counter()
    classifier = FullClassifier.load(DETECTION_MODEL_PATH)
    position_model = FullPositionModel.load(POSITION_MODEL_PATH)
    load_seconds = time.perf_counter() - start

    rng = np.random.default_rng(seed = SEED)
    for _ in range(options.warmup):
        run_once(target, snr, classifier, position_model, rng)
    runs = [run_once(target, snr, classifier, position_model, rng) for _ in range(options.runs)]

    print(WORKER_PREFIX + json.dumps({"load_seconds" : load_seconds, "runs" : runs}))


#=====================================Timing (all invocations)=====================================#
def run_invocations(options) -> pl.DataFrame:
    "One row per timed run: invocation, run, the four stage times, targets and detections, model load time"
    command = [sys.executable, "-m", "scripts.inference", "--worker",
               "--runs", str(options.runs), "--warmup", str(options.warmup)]
    rows = []
    for invocation in range(options.invocations):
        output = subprocess.run(command, capture_output = True, text = True, check = True).stdout
        result = json.loads(next(line for line in output.splitlines() if line.startswith(WORKER_PREFIX))
                            .removeprefix(WORKER_PREFIX))
        rows += [{"invocation" : invocation, "run" : run, **timing, "load_seconds" : result["load_seconds"]}
                 for run, timing in enumerate(result["runs"])]
        print(f"invocation {invocation}: total mean {np.mean([r['total'] for r in result['runs']]):.3f} s, "
              f"model load {result['load_seconds']:.3f} s")
    return pl.DataFrame(rows)


def summarize(timing : pl.DataFrame, n_drops : int, n_targets : int) -> pl.DataFrame:
    "One row per invocation: mean / min / max of each stage over its runs, and the mean total per drop and per target"
    aggregations = []
    for stage in STAGES:
        aggregations += [pl.col(stage).mean().alias(f"{stage}_mean"), pl.col(stage).min().alias(f"{stage}_min"),
                         pl.col(stage).max().alias(f"{stage}_max")]
    return (timing.group_by("invocation", maintain_order = True)
                  .agg(*aggregations, pl.col("load_seconds").first())
                  .with_columns((pl.col("total_mean") / n_drops).alias("seconds_per_drop"),
                                (pl.col("total_mean") / n_targets).alias("seconds_per_target")))


#=====================================Record=====================================#
def hardware() -> dict:
    "CPU model, logical cores and RAM (Linux /proc files; left out where they don't exist)"
    facts = {"platform" : platform.platform(), "logical_cores" : os.cpu_count()}
    cpuinfo, meminfo = Path("/proc/cpuinfo"), Path("/proc/meminfo")
    if cpuinfo.exists():
        names = [line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines() if line.startswith("model name")]
        facts["cpu"] = names[0] if names else None
    if meminfo.exists():
        total_kb = next(int(line.split()[1]) for line in meminfo.read_text().splitlines() if line.startswith("MemTotal"))
        facts["ram_gb"] = round(total_kb / 1e6, 1)
    return facts


def settings(options) -> dict:
    return {"invocations" : options.invocations, "runs" : options.runs, "warmup" : options.warmup,
            "draw_seed" : SEED, "stages" : STAGES,
            "timer" : "time.perf_counter, per stage, inside each timed run"}


def record_spec(record : TestRecord, target : pl.DataFrame, snr : pl.DataFrame):
    record.add_fact("split", {"method" : "GroupShuffleSplit by (scenario_id, drop_id) via group_split on target.csv",
                              "test_size" : TEST_SIZE, "random_state" : SPLIT_SEED})
    record.add_data("test", tags = target.select(KEYS), n_multipath_components = snr.height,
                    role = "the input every timed run processes: target geometry and multipath components")
    record.add_model("detection", FullClassifier.load(DETECTION_MODEL_PATH), path = DETECTION_MODEL_PATH,
                     role = "FullClassifier: probabilities, draws and reassembly are the detection stage")
    record.add_model("position", FullPositionModel.load(POSITION_MODEL_PATH), path = POSITION_MODEL_PATH,
                     role = "FullPositionModel: range + angle draws and 3D error are the error stage")
    record.add_fact("hardware", hardware())


def record_results(record : TestRecord, timing : pl.DataFrame, summary : pl.DataFrame):
    record.add_table("runs", timing)
    record.add_table("invocations", summary)
    record.add_scalars(summary, keys = ["invocation"])
    for column in [c for c in summary.columns if c != "invocation"]:
        record.add_scalar(f"{column}_lo", summary[column].min(), invocation = "range")
        record.add_scalar(f"{column}_hi", summary[column].max(), invocation = "range")
    share = (summary["error_mean"] / summary["total_mean"])
    record.note(f"error generation is {share.min():.1%} to {share.max():.1%} of the mean total across invocations.")
    record.note("Model loading (load_seconds) is excluded from every stage and from seconds_per_drop.")
    record.note("The reference sensing processor's per drop runtime is not measured here; a speedup needs it from "
                "elsewhere (5GNRad).")


#=====================================Main=====================================#
# Control flow:
#   1. load the raw target and multipath tables, keep the test drops
#   2. run --invocations separate processes, each: load both models, warm up, time --runs runs
#   3. summarize each invocation (stage means, per drop and per target time)
#   4. record the data, models, hardware, run times and summaries, then save the test record
# --worker is step 2's per process part, run by step 2 itself
def main(options):
    if options.worker:
        return worker(options)
    target, snr = load_test_inputs()
    record = TestRecord("efficiency", "inference_timing", settings = settings(options))
    record_spec(record, target, snr)

    timing = run_invocations(options)

    n_drops = target.select(["scenario_id", "drop_id"]).n_unique()
    summary = summarize(timing, n_drops, target.height)
    print(summary)

    record_results(record, timing, summary)
    print(f"saved test record {record.save()}")


def parse_options():
    parser = argparse.ArgumentParser(description = "Time the sensing abstraction end to end on the test drops")
    parser.add_argument("--invocations", type = int, default = 3, help = "separate processes (default 3)")
    parser.add_argument("--runs", type = int, default = 10, help = "timed runs per invocation (default 10)")
    parser.add_argument("--warmup", type = int, default = 1, help = "untimed warmup runs per invocation (default 1)")
    parser.add_argument("--worker", action = "store_true", help = argparse.SUPPRESS)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_options())
