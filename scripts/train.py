"""
Train every model the evaluation uses, from the feature cache (src/data/load.py CACHE_PATH, the extreme fill cache):
    detection : the FullClassifier (independent + pair model)
    position  : the FullPositionModel (range regime classifier + bulk / non bulk samplers, and the angle slip model)
    baselines : B4 (MLP) and the paper's Constant (per branch rates) for detection, B2 (quantile GBM) for position
    ablations : the detection model retrained with feature groups left out (recipes in src/model_paths.py)
Each model is written to its path in src/model_paths.py, which is where the evaluation scripts load it from, and
each output folder gets a train_manifest.json saying how its models were trained.

Run from the repo root (data and model paths are relative):
    uv run python -m scripts.train                          # everything
    uv run python -m scripts.train --only detection position
    uv run python -m scripts.train --rebuild-features       # first rebuild the feature cache from data/raw
    uv run python -m scripts.train --only detection --out models/retrain_x    # an experiment, away from the default

Feature ablation (detection only): --drop-features takes feature names or group names from FEATURE_GROUPS in
src/data/features.py, and leaves them out of both the independent and the pair model:
    uv run python -m scripts.train --only detection --out models/extreme/no_snr_channel --drop-features snr_channel
--keep-features is the opposite: every other feature is dropped (here the SNR / channel block alone):
    uv run python -m scripts.train --only detection --out models/extreme/snr_channel_only \
        --keep-features snr_channel --indep-metric binary_logloss
--indep-metric replaces the independent model's early stopping metrics (default auc and average_precision). With few
inputs the ranking, and so AUC, settles within a few dozen trees, so AUC stopping halts while the probabilities are
still squeezed towards the base rate; a proper score (binary_logloss) keeps going until they are calibrated.
--only ablations trains the three ablations the evaluation uses, with their recipes from src/model_paths.py.
"""
import argparse
import json
import runpy
import time
from datetime import datetime
from pathlib import Path

import polars as pl

from src.data.load import load_class, load_pos, group_split, TEST_SIZE, SPLIT_SEED, CACHE_PATH, CLASS_NAME, POS_NAME
from src.components.detection import FullClassifier, INDEP_PARAMS, PAIR_PARAMS
from src.components.position import FullPositionModel
from src.data.features import expand_feature_names, complement_features
from src.evaluation.baselines.training import fit_detection_baselines, fit_quantile_baseline
from src.evaluation.record.describe import describe_data, describe_model, environment, file_hash, git_info, jsonable
from src.model_paths import (DETECTION_MODEL_PATH, POSITION_MODEL_PATH, MLP_PATH, BRANCH_RATE_PATH, QUANTILE_PATH,
                             ABLATION_MODEL_PATHS, ABLATION_RECIPES)

DETECTION_FILE = "full_classifier.joblib"    # file names under --out
POSITION_FILE = "position_model.joblib"
MANIFEST_FILE = "train_manifest.json"
DETECTION_ONLY_FLAGS = "--drop-features, --keep-features and --indep-metric"


#=====================================Data split=====================================#
# Every model uses the same two drop-grouped splits:
#   1. train / test         : the test drops are the ones the evaluation scripts score on, never used here
#   2. fit / early stopping : the training drops split again, the second part only decides when boosting stops
def split_for_training(tags, labels, features, test_size : float, seed : int):
    [train_features, test_features,
     train_labels, test_labels,
     train_tags, test_tags] = group_split(tags, labels, features, return_tags = True,
                                          test_size = test_size, random_state = seed)

    [fit_features, stopping_features,
     fit_labels, stopping_labels,
     fit_tags, stopping_tags] = group_split(train_tags, train_labels, train_features, return_tags = True,
                                            test_size = test_size, random_state = seed)

    fit_df = pl.concat([fit_features, fit_labels, fit_tags], how = "horizontal")
    stopping_df = pl.concat([stopping_features, stopping_labels, stopping_tags], how = "horizontal")
    split_counts = {
        "fit" : describe_data(tags = fit_tags),
        "early_stopping" : describe_data(tags = stopping_tags),
        "test (held out, unused)" : describe_data(tags = test_tags),
    }
    return fit_df, stopping_df, split_counts


def data_entry(file : str, features, split_counts : dict) -> dict:
    return {"file" : file, "sha256" : file_hash(file), "features" : list(features.columns), "splits" : split_counts}


#=====================================Models=====================================#
# Each trainer fits and saves its models, and returns one (path, manifest key, manifest entry) per saved file
def train_detection(options, path : Path = None) -> list:
    path = path or (Path(options.out) / DETECTION_FILE if options.out else Path(DETECTION_MODEL_PATH))
    tags, labels, features = load_class(path = options.cache_dir)
    fit_df, stopping_df, split_counts = split_for_training(tags, labels, features, options.test_size, options.seed)

    start = time.perf_counter()
    indep_params = {**INDEP_PARAMS, "metric" : options.indep_metric} if options.indep_metric else INDEP_PARAMS
    model = FullClassifier(params = [indep_params, PAIR_PARAMS], drop_features = options.drop_features)
    model.fit(fit_df, stopping_df)
    seconds = time.perf_counter() - start

    save(model, path, seconds)
    entry = {"data" : data_entry(options.cache_dir + CLASS_NAME, features, split_counts),
             "dropped_features" : options.drop_features,
             "model" : describe_model(model, path),
             "fit_seconds" : round(seconds, 1)}
    return [(path, "detection", entry)]


def train_position(options) -> list:
    path = Path(options.out) / POSITION_FILE if options.out else Path(POSITION_MODEL_PATH)
    tags, labels, features = load_pos(path = options.cache_dir)
    fit_df, stopping_df, split_counts = split_for_training(tags, labels, features, options.test_size, options.seed)

    start = time.perf_counter()
    model = FullPositionModel()
    model.fit(fit_df, stopping_df)
    seconds = time.perf_counter() - start

    save(model, path, seconds)
    entry = {"data" : data_entry(options.cache_dir + POS_NAME, features, split_counts),
             "model" : describe_model(model, path),
             "fit_seconds" : round(seconds, 1)}
    return [(path, "position", entry)]


def train_baselines(options) -> list:
    start = time.perf_counter()
    mlp, constant, detection_splits = fit_detection_baselines(options.cache_dir, options.test_size, options.seed)
    detection_seconds = time.perf_counter() - start
    start = time.perf_counter()
    quantile, position_splits = fit_quantile_baseline(options.cache_dir, options.test_size, options.seed)
    position_seconds = time.perf_counter() - start

    detection_data = {"file" : options.cache_dir + CLASS_NAME, "sha256" : file_hash(options.cache_dir + CLASS_NAME),
                      "splits" : detection_splits}
    position_data = {"file" : options.cache_dir + POS_NAME, "sha256" : file_hash(options.cache_dir + POS_NAME),
                     "splits" : position_splits}
    outputs = []
    for key, model, path, data, seconds, role in [
            ("mlp", mlp, Path(MLP_PATH), detection_data, detection_seconds,
             "B4: fit on the fit part, early stopping on the early stopping part"),
            ("branch_rate", constant, Path(BRANCH_RATE_PATH), detection_data, detection_seconds,
             "the paper's Constant: training detection rates per branch, fit on the MLP's fit part"),
            ("quantile", quantile, Path(QUANTILE_PATH), position_data, position_seconds,
             "B2: one quantile GBM per level on log 3D error, early stopping on the early stopping part")]:
        save(model, path, seconds)
        outputs.append((path, key, {"data" : data, "role" : role, "model" : describe_model(model, path),
                                    "fit_seconds" : round(seconds, 1)}))
    return outputs


def train_ablations(options) -> list:
    outputs = []
    for name, recipe in ABLATION_RECIPES.items():
        print(f"---- ablation {name}: {recipe}")
        ablation_options = resolve_feature_options(
            parse_options(["--only", "detection", "--cache-dir", options.cache_dir, "--test-size", str(options.test_size),
                           "--seed", str(options.seed), *recipe.split()]))
        outputs += train_detection(ablation_options, path = Path(ABLATION_MODEL_PATHS[name]))
    return outputs


TRAINERS = {"detection" : train_detection, "position" : train_position,
            "baselines" : train_baselines, "ablations" : train_ablations}


#=====================================Helpers=====================================#
def save(model, path : Path, seconds : float):
    path.parent.mkdir(parents = True, exist_ok = True)
    model.save(path)
    print(f"saved {path} ({seconds:.0f} s)")


def rebuild_feature_cache(cache_dir : str):
    print(f"rebuilding the feature cache {cache_dir} from data/raw")
    runpy.run_path("scripts/build_dataset.py", run_name = "__main__")


def resolve_feature_options(options):
    "Expand --drop-features / --keep-features into the list of feature names the detection model leaves out"
    options.cache_dir = options.cache_dir.rstrip("/") + "/"
    if options.keep_features:
        options.drop_features = complement_features(options.keep_features)
    else:
        options.drop_features = expand_feature_names(options.drop_features)
    return options


def start_manifest(out_dir : Path, options) -> dict:
    """
    The manifest records how the models in out_dir were trained. Entries for models not retrained this
    time are kept, the run level facts (commit, environment, split) are replaced
    """
    path = out_dir / MANIFEST_FILE
    manifest = json.loads(path.read_text()) if path.exists() else {}
    manifest.update({
        "trained" : datetime.now().isoformat(timespec = "seconds"),
        "git" : {key : value for key, value in git_info().items() if key != "changed_files"},
        "environment" : environment(),
        "split" : {"method" : "group_split by (scenario_id, drop_id), applied twice: train / test, then fit / early stopping",
                   "test_size" : options.test_size, "random_state" : options.seed},
        "features_rebuilt" : options.rebuild_features,
    })
    manifest.setdefault("models", {})
    return manifest


def write_manifests(outputs : list, options):
    "One manifest per output folder, with an entry per model saved there"
    by_folder = {}
    for path, key, entry in outputs:
        by_folder.setdefault(path.parent, []).append((key, entry))
    for folder, entries in by_folder.items():
        manifest = start_manifest(folder, options)
        for key, entry in entries:
            manifest["models"][key] = entry
        manifest_path = folder / MANIFEST_FILE
        manifest_path.write_text(json.dumps(jsonable(manifest), indent = 2) + "\n")
        print(f"wrote {manifest_path}")


#=====================================Main=====================================#
# Control flow:
#   1. optionally rebuild the feature cache from data/raw
#   2. train each model group in --only (default all, in TRAINERS order), saving each model to its path
#   3. write a manifest into every folder a model was saved to (commit, environment, split, one entry per model)
# --drop-features / --keep-features / --indep-metric (detection only) change the detection model of step 2;
# the ablations get theirs from their recipes
def main(options):
    options = resolve_feature_options(options)
    if (options.drop_features or options.indep_metric) and options.only != ["detection"]:
        raise SystemExit(f"{DETECTION_ONLY_FLAGS} apply to the detection model only, pass --only detection")

    if options.rebuild_features:
        rebuild_feature_cache(options.cache_dir)

    outputs = []
    for name in options.only:
        print(f"==== training {name}")
        outputs += TRAINERS[name](options)

    write_manifests(outputs, options)


def parse_options(argv : list = None):
    parser = argparse.ArgumentParser(description = "Train the detection, position, baseline and ablation models")
    parser.add_argument("--only", nargs = "+", choices = list(TRAINERS), default = list(TRAINERS),
                        help = "train just these model groups (default all)")
    parser.add_argument("--out", help = "write the detection / position model into this folder instead of its "
                                        "path in src/model_paths.py")
    parser.add_argument("--rebuild-features", action = "store_true",
                        help = f"rebuild the feature cache ({CACHE_PATH}) from data/raw first (scripts/build_dataset.py)")
    parser.add_argument("--cache-dir", default = CACHE_PATH, help = f"feature cache to train from (default {CACHE_PATH})")
    feature_choice = parser.add_mutually_exclusive_group()
    feature_choice.add_argument("--drop-features", nargs = "+", default = [],
                                help = "detection only: feature or group names (snr_channel, nn_distance) left out of both models")
    feature_choice.add_argument("--keep-features", nargs = "+", default = [],
                                help = "detection only: the only feature or group names both models see, e.g. snr_channel")
    parser.add_argument("--indep-metric", nargs = "+",
                        help = "detection only: early stopping metrics of the independent model (default auc average_precision)")
    parser.add_argument("--test-size", type = float, default = TEST_SIZE)
    parser.add_argument("--seed", type = int, default = SPLIT_SEED)
    options = parser.parse_args(argv)
    if options.out and options.only not in (["detection"], ["position"]):
        parser.error("--out applies to a single model group: pass --only detection or --only position")
    return options


if __name__ == "__main__":
    main(parse_options())
