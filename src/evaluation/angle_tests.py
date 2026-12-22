"""
Angle error test (position_error / angle_w1) on the held out test drops, azimuth and elevation separately.

Three models, each as a (n_points, n_draws) matrix of error draws:
    climatology : training errors resampled, ignores the features
    no slip     : the angle model's grid quantization with every slip forced to 0
    angle model : the production AngleModel inside FullPositionModel, quantization plus sampled grid slips

For each axis: pooled W1 with scene bootstrap CIs and a one sided MC null p value per model, real vs pooled marginals,
and W1 sliced by geometry and neighbour separation. Saved as a test record in results/position_error/angle_w1/<run_id>/

Run from the repo root (data and model paths are relative):
    uv run python -m src.evaluation.angle_tests
"""
from src.data.load import load_pos, group_split, TEST_SIZE, SPLIT_SEED, CACHE_PATH, POS_NAME
from src.components.position import FullPositionModel
from src.model_paths import POSITION_MODEL_PATH
from src.feature_building.nn import isolated_mask
from src.components.angular.quantization import AngleModel
from src.evaluation.record import TestRecord
from src.evaluation.record.describe import file_hash
from src.evaluation.suites.error_metrics import (scene_ids, tile_frame, to_draws, w1_null, plot_w1_null, score_models,
                                                 print_table, slice_metrics, plot_slices, plot_marginals)
import numpy as np
import polars as pl


MODEL_PATH = POSITION_MODEL_PATH
# model output column -> ISAC label column, az and el are tested separately
AXES = {
    "az" : ("az_err", "rx_azimuth_error_deg"),
    "el" : ("el_err", "rx_elevation_error_deg")
}
AXIS_NAMES = {"az" : "azimuth", "el" : "elevation"}
SLICE_FEATURES = ["az_off_boresight", "rx_elevation_deg", "nn_norm_range_sep"]

N_DRAWS = 199           # W1 null p floor = 1 / (N_DRAWS + 1)
DRAW_SEED = 42          # one rng shared by climatology, no slip, angle model, in that order
N_BOOT = 1000
BOOTSTRAP_SEED = 42     # score_models default, same scene resamples for every model
N_SLICE_BINS = 8
P_FLOOR = 1 / (N_DRAWS + 1)

SETTINGS = {"n_draws" : N_DRAWS, "draw_seed" : DRAW_SEED, "draw_order" : ["climatology", "no slip", "angle model"],
            "n_boot" : N_BOOT, "bootstrap_seed" : BOOTSTRAP_SEED, "alpha" : 0.05,
            "bootstrap_groups" : "(scenario_id, drop_id)", "ci" : "percentile",
            "null_p" : "one sided (draw score >= real score)", "null_p_floor" : P_FLOOR,
            "axes" : {axis : label for axis, (_, label) in AXES.items()},
            "slice_features" : SLICE_FEATURES, "n_slice_bins" : N_SLICE_BINS}



#=====================================Draws=====================================#
# (1) Draws matrices from the angle model : {axis : (n_points, n_draws)}
# Slip probabilities only depend on the features, so predict once and tile, then sample every copy in one call
def sample_angles(model : AngleModel, X, n_draws : int, rng, p_u = None, p_v = None):
    if p_u is None or p_v is None:
        p_u, p_v = model.predict_proba(X)
    samples = model.sample(tile_frame(X, n_draws), np.tile(p_u, n_draws), np.tile(p_v, n_draws), rng)
    return {axis : to_draws(samples[out_col].to_numpy(), len(X), n_draws) for axis, (out_col, _) in AXES.items()}


# (2) Baselines, same draws format
# Quantization only : the same grid model with every slip forced to 0, so the gap to the full model is what slips add
def no_slip_draws(model : AngleModel, X, n_draws : int, rng):
    zeros = np.zeros(len(X))
    return sample_angles(model, X, n_draws, rng, p_u = zeros, p_v = zeros)

# Climatology : resample the training errors per axis, ignores the features
def climatology_draws(y_train : pl.DataFrame, n_points : int, n_draws : int, rng):
    return {axis : rng.choice(y_train[label_col].to_numpy(), size = (n_points, n_draws), replace = True)
            for axis, (_, label_col) in AXES.items()}


def build_draws(angle_model : AngleModel, X_val, y_train, rng) -> dict:
    "{model name : {axis : draws}}, built in the order SETTINGS records since they share one rng"
    return {
        "climatology" : climatology_draws(y_train, len(X_val), N_DRAWS, rng),
        "no slip" : no_slip_draws(angle_model, X_val, N_DRAWS, rng),
        "angle model" : sample_angles(angle_model, X_val, N_DRAWS, rng)
    }



#=====================================Record=====================================#
def record_spec(record : TestRecord, angle_model : AngleModel, train_tags, test_tags, train_labels, test_labels):
    "Data, split and model facts the data.md is checked against"
    record.add_fact("feature_file", {"path" : CACHE_PATH + POS_NAME, "sha256" : file_hash(CACHE_PATH + POS_NAME)})
    record.add_fact("split", {"method" : "GroupShuffleSplit by (scenario_id, drop_id) via group_split",
                              "test_size" : TEST_SIZE, "random_state" : SPLIT_SEED})

    # slip rates per axis, the only random part of the angle error
    def slip_counts(labels):
        return {"n_slip_u" : int((labels["slip_u"] != 0).sum()), "n_slip_v" : int((labels["slip_v"] != 0).sum()),
                "n_slip_any" : int(((labels["slip_u"] != 0) | (labels["slip_v"] != 0)).sum())}
    record.add_data("train", tags = train_tags, role = "climatology resamples these errors", **slip_counts(train_labels))
    record.add_data("test", tags = test_tags, role = "every W1 is computed on these rows", **slip_counts(test_labels))

    record.add_model("angle model", angle_model, path = MODEL_PATH,
                     role = "FullPositionModel.angle_model: grid quantization plus sampled slips")
    record.add_model("no slip", angle_model, path = MODEL_PATH, role = "the same AngleModel with p_u = p_v = 0")
    record.add_model("climatology", role = "training side errors resampled with replacement per axis, no features")


def record_scores(record : TestRecord, scores : pl.DataFrame):
    "Long scores table, headline numbers, and the paper layout (one row per axis and model)"
    record.add_table("scores", scores)
    for row in scores.iter_rows(named = True):
        keys = {"model" : row["model"], "axis" : row["axis"]}
        record.add_scalar(row["metric"], row["value"], **keys)
        if row["lo"] is not None:
            record.add_scalar(f"{row['metric']}_lo", row["lo"], **keys)
            record.add_scalar(f"{row['metric']}_hi", row["hi"], **keys)

    wide = scores.pivot(on = "metric", index = ["axis", "model"], values = ["value", "lo", "hi"])
    table = wide.select(["axis", "model", pl.col("value_w1").alias("w1"), pl.col("lo_w1").alias("w1_lo"),
                         pl.col("hi_w1").alias("w1_hi"), pl.col("value_w1_null_p").alias("w1_null_p")])
    record.add_table("angle_table", table)
    return table


def record_figures(record : TestRecord, axis : str, y_true, models : dict, slices : dict):
    name = AXIS_NAMES[axis]
    observed, null, p_value = w1_null(y_true, models["angle model"])
    record.add_figure(f"w1_null_angle_model_{axis}", plot_w1_null(observed, null, p_value, f"{name} error", "deg"),
                      caption = f"Real {name} error's mean W1 to the {N_DRAWS} angle model draws against each draw's "
                                f"mean W1 to the others")
    record.add_figure(f"marginals_{axis}", plot_marginals(y_true, models, f"{name} error marginal", f"{name} error (deg)"),
                      caption = f"ISAC {name} error against each model's pooled draws (0.1% to 99.9% of ISAC)")
    for feature, table in slices.items():
        record.add_figure(f"slices_{axis}_{feature}", plot_slices(table, feature, f"{name} error"),
                          caption = f"W1 of {name} error in {N_SLICE_BINS} equal mass bins of {feature}, no CI")


def record_notes(record : TestRecord, angle_table : pl.DataFrame, draws : dict, y_val, X_val):
    "Computed facts for the analysis, not judgements"
    at_floor = angle_table.filter(pl.col("w1_null_p") <= P_FLOOR + 1e-12)
    if len(at_floor):
        cells = ", ".join(f"{r['model']} {r['axis']}" for r in at_floor.iter_rows(named = True))
        record.note(f"W1 null p value at its floor 1/({N_DRAWS} + 1) = {P_FLOOR:.4f} for: {cells}.")

    outside = angle_table.filter((pl.col("w1") < pl.col("w1_lo")) | (pl.col("w1") > pl.col("w1_hi")))
    for r in outside.iter_rows(named = True):
        record.note(f"{r['model']} {r['axis']}: point W1 {r['w1']:.4g} lies outside its percentile CI "
                    f"[{r['w1_lo']:.4g}, {r['w1_hi']:.4g}].")

    for axis, (_, label_col) in AXES.items():
        no_slip = draws["no slip"][axis]
        spread = np.abs(no_slip - no_slip[:, [0]]).max()
        record.note(f"no slip {axis}: largest difference between its draw columns is {spread:.3g} deg "
                    f"(identical columns put its null p at the floor for any W1 > 0).")

        # quantization reproduces ISAC exactly where ISAC did not slip : check it on the test side
        not_slipped = ((y_val["slip_u"] == 0) & (y_val["slip_v"] == 0)).to_numpy()
        gap = np.abs(no_slip[:, 0] - y_val[label_col].to_numpy())
        record.note(f"no slip {axis} on the {not_slipped.sum()} test rows with no slip in either axis: largest "
                    f"|draw - ISAC| = {gap[not_slipped].max():.3g} deg; on the {(~not_slipped).sum()} slipped rows: "
                    f"median {np.median(gap[~not_slipped]):.3g} deg.")

    n_isolated = int(isolated_mask(X_val["nn_norm_range_sep"], "nn_norm_range_sep").sum())
    record.note(f"The nn_norm_range_sep slices drop the {n_isolated} isolated test rows (no neighbour, separation at "
                f"its fill value or null).")



#=====================================Control flow=====================================#
# Control flow:
#   1. rebuild the held out group split the position model was trained with
#   2. load the angle model, build the draws for climatology, no slip and the angle model (one shared rng)
#   3. per axis: pooled W1 with scene bootstrap CIs and MC null p, slices, figures
#   4. record the spec, scores, figures and computed notes, then save the test record
def main():
    tags, labels, features = load_pos()
    [train_features, test_features,
     train_labels, test_labels,
     train_tags, test_tags] = group_split(tags, labels, features, return_tags = True)
    scene = scene_ids(test_tags)

    angle_model = FullPositionModel.load(MODEL_PATH).angle_model
    draws = build_draws(angle_model, test_features, train_labels, np.random.default_rng(seed = DRAW_SEED))

    record = TestRecord("position_error", "angle_w1", settings = SETTINGS)
    record_spec(record, angle_model, train_tags, test_tags, train_labels, test_labels)

    all_scores = []
    for axis, (_, label_col) in AXES.items():
        y_true = test_labels[label_col].to_numpy()
        models = {name : model_draws[axis] for name, model_draws in draws.items()}

        scores = score_models(y_true, scene, models, n_boot = N_BOOT, seed = BOOTSTRAP_SEED)
        print_table(scores, f"{axis} error (deg)")
        all_scores.append(scores.with_columns(pl.lit(axis).alias("axis")))

        slices = {feature : slice_metrics(test_features, y_true, models, feature, n_bins = N_SLICE_BINS)
                  for feature in SLICE_FEATURES}
        for feature, table in slices.items():
            record.add_table(f"slices_{axis}_{feature}", table)
        record_figures(record, axis, y_true, models, slices)

    angle_table = record_scores(record, pl.concat(all_scores).select(["model", "axis", "metric", "value", "lo", "hi"]))
    record_notes(record, angle_table, draws, test_labels, test_features)
    print(angle_table)
    print(f"saved test record {record.save()}")


if __name__ == "__main__":
    main()
