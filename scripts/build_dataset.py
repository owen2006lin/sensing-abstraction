"""
Build the feature caches from data/raw.

    uv run python -m scripts.build_dataset                                       # into data/feature_cache/
    uv run python -m scripts.build_dataset --cache-dir data/feature_cache_extreme/
"""
import argparse
import sys
from pathlib import Path
import polars as pl
from src.feature_building.nn import build_nn_features
from src.feature_building.geo import build_geometry_features
from src.feature_building.quantization import build_angle_features
from src.feature_building.snr import build_snr_features
from src.feature_building.feature_selector import process_indep_features, process_pair_features, process_pos_features, process_classifier_features
from src.data.load import load_raw, label_error

PATH = "data/raw"
csvs = ["target", "detection", "error", "snr"]
KEYS = ['scenario_id', 'drop_id', 'target_id']

# parse_known_args: scripts/train.py runs this file with its own arguments still in sys.argv
_parser = argparse.ArgumentParser(description = "Build the feature caches from data/raw")
_parser.add_argument("--cache-dir", default = "data/feature_cache/", help = "output directory (default data/feature_cache/)")
CACHE_DIR = _parser.parse_known_args()[0].cache_dir.rstrip("/") + "/"
Path(CACHE_DIR).mkdir(parents = True, exist_ok = True)



#---------------------------------------------------------------Example Usage----------------------------------------------------------------#
# Building all possible features

[target, detect, error, snr] = load_raw()
error = label_error(error)
snr_features = build_snr_features(snr)
nn_features = build_nn_features(target)


# some changes to detection before merging, changing column name "associated_target_id" -> "target_id"
# and also dropping false positives for now
detect = detect.rename({"associated_target_id" : "target_id"})
detect = detect.drop_nans("target_id").with_columns(
    pl.col("target_id").cast(pl.Int64)
)
combined = target.join(detect, on = KEYS, how = "left")
angle_features = build_angle_features(combined)
geo_features = build_geometry_features(combined)
# Completed dataframe with all features and labels, to cache
merged_raw = (target
                .join(detect, on = KEYS, how = "left")
                .join(error, on = KEYS, how = "left")
                .join(snr_features, on = KEYS, how = "left"))

merged = pl.concat([merged_raw, geo_features, angle_features, nn_features], how = "horizontal")
merged.write_csv(CACHE_DIR + "all_labels_features.csv")




# For selecting / pre loading individual model features

features = pl.read_csv(CACHE_DIR + "all_labels_features.csv")
indep_features = process_indep_features(features)
indep_features.write_csv(CACHE_DIR + "indep_features.csv")

pairs = process_pair_features(features)
pairs.write_csv(CACHE_DIR + "pair_features.csv")

pos = process_pos_features(features)
pos.write_csv(CACHE_DIR + "pos_features.csv")

# Loading / caching full classifier features

features = pl.read_csv(CACHE_DIR + "all_labels_features.csv")

class_features = process_classifier_features(features)
class_features.write_csv(CACHE_DIR + "full_class_features.csv")
