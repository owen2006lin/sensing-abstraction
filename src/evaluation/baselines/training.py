"""
Training recipes for the evaluation baselines, called by scripts/train.py --only baselines.

Each baseline uses the same two drop-grouped splits as the production models:
    1. train / test         : the test drops are the ones the evaluation scripts score on, never used here
    2. fit / early stopping : the training drops split again, the second part only decides when boosting stops
The recipes return the fitted models and the split counts; scripts/train.py saves them and writes the manifest.
"""
import polars as pl

from src.components.detection import MATCH_COLS
from src.data.load import load_class, load_pos, group_split
from src.evaluation.baselines.detection_classes import BranchRateClassifier, MLP, ERROR_COLS
from src.evaluation.baselines.position_classes import QuantileErrorModel
from src.evaluation.record.describe import describe_data


# Baselines also learn the error distribution, so attach the load_pos() errors to the detection labels (null if missed)
def baseline_labels(labels, tags, error_cols = ERROR_COLS, cache_path : str = None):
    pos_tags, pos_labels, _ = load_pos() if cache_path is None else load_pos(path = cache_path)
    errors = pl.concat([pos_tags, pos_labels.select(error_cols)], how = "horizontal")

    return (pl.concat([labels, tags], how = "horizontal")
              .join(errors, on = ["scenario_id", "drop_id", "target_id"], how = "left", maintain_order = "left")
              .select(["detected", *error_cols]))


def split_counts(fit_tags, stopping_tags, test_tags) -> dict:
    return {"fit" : describe_data(tags = fit_tags),
            "early_stopping" : describe_data(tags = stopping_tags),
            "test (held out, unused)" : describe_data(tags = test_tags)}


# B4 (MLP) and the paper's Constant (per branch training rates), both on the detection cache.
# The constant is fit on the same rows as the MLP's fit part, so the two see the same training targets
def fit_detection_baselines(cache_path : str, test_size : float, seed : int):
    tags, labels, features = load_class(path = cache_path)
    [train_features, _,
     train_labels, _,
     train_tags, test_tags] = group_split(tags, labels, features, return_tags = True,
                                          test_size = test_size, random_state = seed)
    train_labels = baseline_labels(train_labels, train_tags, cache_path = cache_path)

    [fit_features, stopping_features,
     fit_labels, stopping_labels,
     fit_tags, stopping_tags] = group_split(train_tags, train_labels, train_features, return_tags = True,
                                            test_size = test_size, random_state = seed)

    mlp = MLP().fit(fit_features, fit_labels, stopping_features, stopping_labels)
    fit_df = pl.concat([fit_features, fit_labels.select("detected"), fit_tags], how = "horizontal")
    constant = BranchRateClassifier().fit(fit_df, MATCH_COLS)
    return mlp, constant, split_counts(fit_tags, stopping_tags, test_tags)


# B2 : one LightGBM quantile regressor per level, straight from the position features to log 3D error
def fit_quantile_baseline(cache_path : str, test_size : float, seed : int):
    tags, labels, features = load_pos(path = cache_path)
    [train_features, _,
     train_labels, _,
     train_tags, test_tags] = group_split(tags, labels, features, return_tags = True,
                                          test_size = test_size, random_state = seed)

    [fit_features, stopping_features,
     fit_labels, stopping_labels,
     fit_tags, stopping_tags] = group_split(train_tags, train_labels, train_features, return_tags = True,
                                            test_size = test_size, random_state = seed)

    quantile = QuantileErrorModel().fit(fit_features, fit_labels, stopping_features, stopping_labels)
    return quantile, split_counts(fit_tags, stopping_tags, test_tags)
