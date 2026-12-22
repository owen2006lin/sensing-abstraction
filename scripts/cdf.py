"""
3D position error CDF (position_error / cdf) on the held out test set: one figure with the ECDF of ISAC's 3D error
overlaid with the pooled draws of the position model, climatology and the quantile regressor (B2).

The figure (png) is saved as a test record in results/position_error/cdf/<run_id>/, with the numbers behind it: each
curve's ECDF on a fixed 0.05 m grid, and a percentile table that is also the record's headline numbers. The paper's
pdf copy is a loose file in results/position_error/. No distances or tests are computed.

Run from the repo root (data and model paths are relative):
    uv run python -m scripts.cdf
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from src.data.load import load_pos, group_split, TEST_SIZE, SPLIT_SEED, CACHE_PATH, POS_NAME
from src.components.position import FullPositionModel
from src.evaluation.baselines.position_classes import ERROR_COL, QuantileErrorModel
from src.evaluation.record import TestRecord
from src.evaluation.record.describe import file_hash
from src.evaluation.suites.positional_tests import MODEL_PATH, BASELINE_PATH, cached_models

N_DRAWS = 50
DRAW_SEED = 42      # one rng shared by the three models, in cached_models order
TRUTH = "ISAC (truth)"
FIGURE_NAME = "cdf_3d_error"
GRID_STEP_M = 0.05                                  # spacing of the ECDF table's x grid, from 0 m
PERCENTILES = [50, 67, 90, 95, 99, 99.9]            # numpy's default (linear) interpolation
OUT_PATH = "results/position_error"

# cached_models labels the quantile GBM "direct (B2)", relabel for the figure
RENAME = {"direct (B2)" : "quantile regressor"}

# Truth in neutral ink, models in fixed categorical order (blue, orange, aqua); also the legend order
STYLES = {
    TRUTH                : dict(color = "#0b0b0b", lw = 2.0, ls = "-"),
    "position model"     : dict(color = "#2a78d6", lw = 2.0, ls = "-"),
    "quantile regressor" : dict(color = "#eb6834", lw = 2.0, ls = "--"),
    "climatology"        : dict(color = "#1baf7a", lw = 2.0, ls = ":"),
}

SETTINGS = {"n_draws" : N_DRAWS, "draw_seed" : DRAW_SEED, "draw_order" : ["climatology", "direct (B2)", "position model"],
            "curves" : list(STYLES), "x_axis" : "linear, clipped at the largest 99.9th percentile across curves",
            "grid_step_m" : GRID_STEP_M, "grid_end" : "x axis clip rounded up to the grid step",
            "percentiles" : PERCENTILES, "percentile_method" : "numpy.percentile, linear"}



#=====================================Setup=====================================#
# Same drop grouped split the position model was trained with: every model was fit on the train side only
def load_test_split():
    tags, labels, features = load_pos()
    [train_features, test_features,
     train_labels, test_labels,
     train_tags, test_tags] = group_split(tags, labels, features, return_tags = True)
    return test_features, train_labels, test_labels, train_tags, test_tags


def build_curves(test_features, y_train, y_true) -> tuple:
    "(position model, {curve name : pooled values}), ISAC first, models in the order they draw from the shared rng"
    position_model = FullPositionModel.load(MODEL_PATH)
    models = cached_models(position_model, test_features, y_train, N_DRAWS, np.random.default_rng(seed = DRAW_SEED))
    return position_model, {TRUTH : y_true, **{RENAME.get(name, name) : draws.ravel() for name, draws in models.items()}}



#=====================================Figure=====================================#
def ecdf(x):
    x = np.sort(np.asarray(x).ravel())
    return x, np.arange(1, len(x) + 1) / len(x)


def x_axis_max(curves : dict) -> float:
    "The figure's right edge: the largest 99.9th percentile across the curves"
    return max(np.percentile(values, 99.9) for values in curves.values())


def plot_cdf(curves : dict, test_tags) -> plt.Figure:
    n_drops = test_tags.select(["scenario_id", "drop_id"]).unique().height
    subtitle = (f"N = {len(test_tags):,} elements · {n_drops:,} drops · {test_tags['scenario_id'].n_unique()} scenarios"
                f"  (models: {N_DRAWS} draws per element)")
    x_max = x_axis_max(curves)

    fig, ax = plt.subplots(figsize = (7, 4.5))
    for name, style in STYLES.items():
        xs, ps = ecdf(curves[name])
        ax.plot(xs, ps, label = name, **style)

    ax.set_xlim(0, x_max)
    ax.set_ylim(0, 1)
    ax.set_xlabel("3D position error (m)")
    ax.set_ylabel("CDF")
    ax.set_title("3D position error CDF, held out test set", loc = "left", pad = 20)
    ax.text(0.0, 1.015, subtitle, transform = ax.transAxes, fontsize = 9, color = "#52514e", va = "bottom")
    ax.grid(True, color = "#e4e3df", lw = 0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon = False, loc = "lower right")
    fig.tight_layout()
    return fig



#=====================================Numbers behind the figure=====================================#
def ecdf_grid_table(curves : dict) -> pl.DataFrame:
    "Each curve's ECDF, the share of values <= x, at x = 0, GRID_STEP_M, ... up to the figure's clip rounded up"
    n_steps = int(np.ceil(x_axis_max(curves) / GRID_STEP_M))
    grid = np.round(np.arange(n_steps + 1) * GRID_STEP_M, 10)
    columns = {"error_m" : grid}
    for name in STYLES:
        values = np.sort(np.asarray(curves[name]).ravel())
        columns[name] = np.searchsorted(values, grid, side = "right") / len(values)
    return pl.DataFrame(columns)


def percentile_table(curves : dict) -> pl.DataFrame:
    "One row per curve: the number of values pooled, then its 3D error at each of PERCENTILES"
    truth_levels = np.percentile(curves[TRUTH], PERCENTILES)
    rows = []
    for name in STYLES:
        levels = np.percentile(curves[name], PERCENTILES)
        for percentile, value, truth_value in zip(PERCENTILES, levels, truth_levels):
            rows.append({"curve" : name, "n_values" : len(curves[name]), "percentile" : float(percentile),
                         "error_m" : float(value), "minus_isac_m" : float(value - truth_value)})
    return pl.DataFrame(rows)



#=====================================Record and loose outputs=====================================#
def record_spec(record : TestRecord, position_model, train_tags, test_tags):
    "Data, split and model facts the data.md is checked against"
    record.add_fact("feature_file", {"path" : CACHE_PATH + POS_NAME, "sha256" : file_hash(CACHE_PATH + POS_NAME)})
    record.add_fact("split", {"method" : "GroupShuffleSplit by (scenario_id, drop_id) via group_split",
                              "test_size" : TEST_SIZE, "random_state" : SPLIT_SEED})
    record.add_data("train", tags = train_tags, role = "climatology resamples its errors")
    record.add_data("test", tags = test_tags, role = "ISAC curve, and the features every model draws for")
    record.add_model("climatology", role = "training side 3D errors resampled with replacement, no features")
    record.add_model("quantile regressor", QuantileErrorModel.load(BASELINE_PATH), path = BASELINE_PATH,
                     role = "B2, quantile GBM straight from features to 3D error, tails clamped to [0.005, 0.995]")
    record.add_model("position model", position_model, path = MODEL_PATH,
                     role = "ours: range model + angle model, combined by add_3d_position_error")


def write_paper_figure(fig):
    out_dir = Path(OUT_PATH)
    out_dir.mkdir(parents = True, exist_ok = True)
    fig.savefig(out_dir / f"{FIGURE_NAME}.pdf")



#=====================================Control flow=====================================#
# Control flow:
#   1. rebuild the held out group split the position model was trained with
#   2. draw N_DRAWS 3D errors per test target for each model and pool them, next to the ISAC errors
#   3. overlay the four ECDFs in one figure
#   4. tabulate the numbers behind it: the ECDFs on a 0.05 m grid, and the percentiles (also the headline numbers)
#   5. save the figure and tables in the test record, then the paper's pdf copy as a loose file
def main():
    test_features, train_labels, test_labels, train_tags, test_tags = load_test_split()
    y_train = train_labels[ERROR_COL].to_numpy()
    y_true = test_labels[ERROR_COL].to_numpy()

    record = TestRecord("position_error", "cdf", settings = SETTINGS)
    position_model, curves = build_curves(test_features, y_train, y_true)
    record_spec(record, position_model, train_tags, test_tags)

    fig = plot_cdf(curves, test_tags)
    record.add_figure(FIGURE_NAME, fig, caption = f"ECDF of 3D error: {', '.join(STYLES)}, x axis clipped at the "
                                                  f"largest 99.9th percentile")
    record.add_table("ecdf_grid", ecdf_grid_table(curves))
    percentiles = percentile_table(curves)
    record.add_table("percentiles", percentiles)
    record.add_scalars(percentiles, keys = ["curve", "percentile"], metrics = ["error_m", "minus_isac_m"])
    print(f"saved test record {record.save()}")
    write_paper_figure(fig)


if __name__ == "__main__":
    main()
