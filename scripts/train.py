"""
Train the production models from the feature cache: the detection FullClassifier and the FullPositionModel
(range regime classifier + bulk / non bulk samplers, and the angle slip model). Stitched together from
notebooks 00 - 03.

Run from the repo root (data and model paths are relative):
    uv run python -m scripts.train                      # both models into models/
    uv run python -m scripts.train --only detection
    uv run python -m scripts.train --rebuild-features   # first rebuild data/feature_cache from data/raw
    uv run python -m scripts.train --out models/retrain_x
"""
import argparse
import json
import runpy
import time
from datetime import datetime
from pathlib import Path

import polars as pl

from src.data.load import load_class, load_pos, group_split, TEST_SIZE, SPLIT_SEED, CACHE_PATH, CLASS_NAME, POS_NAME
from src.components.detection import FullClassifier
from src.components.position import FullPositionModel
from src.evaluation.record.describe import describe_data, describe_model, environment, file_hash, git_info, jsonable

OUT_DIR = "models"
DETECTION_FILE = "full_classifier.joblib"
POSITION_FILE = "position_model.joblib"
MANIFEST_FILE = "train_manifest.json"


#=====================================Data split=====================================#
# Both models use the same two drop-grouped splits:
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


#=====================================Models=====================================#
def train_detection(out_dir : Path, options) -> dict:
    tags, labels, features = load_class()
    fit_df, stopping_df, split_counts = split_for_training(tags, labels, features, options.test_size, options.seed)

    start = time.perf_counter()
    model = FullClassifier()
    model.fit(fit_df, stopping_df)
    seconds = time.perf_counter() - start

    path = out_dir / DETECTION_FILE
    model.save(path)
    print(f"saved {path} ({seconds:.0f} s)")
    return {
        "data" : {"file" : CACHE_PATH + CLASS_NAME, "sha256" : file_hash(CACHE_PATH + CLASS_NAME),
                  "features" : list(features.columns), "splits" : split_counts},
        "model" : describe_model(model, path),
        "fit_seconds" : round(seconds, 1),
    }


def train_position(out_dir : Path, options) -> dict:
    tags, labels, features = load_pos()
    fit_df, stopping_df, split_counts = split_for_training(tags, labels, features, options.test_size, options.seed)

    start = time.perf_counter()
    model = FullPositionModel()
    model.fit(fit_df, stopping_df)
    seconds = time.perf_counter() - start

    path = out_dir / POSITION_FILE
    model.save(path)
    print(f"saved {path} ({seconds:.0f} s)")
    return {
        "data" : {"file" : CACHE_PATH + POS_NAME, "sha256" : file_hash(CACHE_PATH + POS_NAME),
                  "features" : list(features.columns), "splits" : split_counts},
        "model" : describe_model(model, path),
        "fit_seconds" : round(seconds, 1),
    }


TRAINERS = {"detection" : train_detection, "position" : train_position}


#=====================================Helpers=====================================#
def rebuild_feature_cache():
    print("rebuilding feature cache from data/raw")
    runpy.run_path("scripts/build_dataset.py", run_name = "__main__")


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


def write_manifest(out_dir : Path, manifest : dict):
    path = out_dir / MANIFEST_FILE
    path.write_text(json.dumps(jsonable(manifest), indent = 2) + "\n")
    print(f"wrote {path}")


#=====================================Main=====================================#
# Control flow:
#   1. optionally rebuild the feature cache from data/raw
#   2. start the manifest (commit, environment, split settings)
#   3. train the detection classifier, save it, add its entry to the manifest
#   4. train the position model, save it, add its entry to the manifest
#   5. write the manifest next to the models
# --only trains just one of steps 3 / 4
def main(options):
    out_dir = Path(options.out)
    out_dir.mkdir(parents = True, exist_ok = True)

    if options.rebuild_features:
        rebuild_feature_cache()

    manifest = start_manifest(out_dir, options)

    models_to_train = [options.only] if options.only else list(TRAINERS)
    for name in models_to_train:
        print(f"==== training {name}")
        manifest["models"][name] = TRAINERS[name](out_dir, options)

    write_manifest(out_dir, manifest)


def parse_options():
    parser = argparse.ArgumentParser(description = "Train the production detection and position models")
    parser.add_argument("--out", default = OUT_DIR, help = "output directory (default models/)")
    parser.add_argument("--only", choices = list(TRAINERS), help = "train just one of the models")
    parser.add_argument("--rebuild-features", action = "store_true",
                        help = "rebuild data/feature_cache from data/raw first (scripts/build_dataset.py)")
    parser.add_argument("--test-size", type = float, default = TEST_SIZE)
    parser.add_argument("--seed", type = int, default = SPLIT_SEED)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_options())
