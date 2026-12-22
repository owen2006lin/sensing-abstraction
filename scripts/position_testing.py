"""
3D position error evaluation on the held out test drops: climatology, the direct quantile regressor (B2) and the
full position model, each as a (n_points, 2B + 1) matrix of 3D error draws from one shared rng. Every test reads the
same draws and saves its own test record in results/position_error/<test>/<run_id>/

    c2st     : real vs simulated discriminator on (features, 3D error), out of fold AUC over 5 scene grouped folds,
               one sided null from B pairs of the model's own draws
    w1_crps  : pooled W1 with MC null p, CRPS and CRPSS vs climatology, scene bootstrap CIs (paper Table V)
    slices   : W1 / CRPS per equal mass bin of bistatic range, elevation, azimuth off boresight and neighbour separation

Run from the repo root (data and model paths are relative):
    uv run python -m scripts.position_testing                            # all three, B = 20 (41 draws)
    uv run python -m scripts.position_testing --tests w1_crps slices     # just those two records, same draws
    uv run python -m scripts.position_testing --n-null 99 --c2st-only    # B = 99 (199 draws), c2st record only
"""
import argparse

import numpy as np
import polars as pl

from src.feature_building.nn import isolated_mask
from src.data.load import load_pos, group_split, TEST_SIZE, SPLIT_SEED, CACHE_PATH, POS_NAME
from src.components.position import FullPositionModel
from src.evaluation.baselines.position_classes import ERROR_COL, QuantileErrorModel
from src.evaluation.record import TestRecord
from src.evaluation.record.describe import file_hash
from src.evaluation.suites.c2st_classes import C2ST_PARAMS
from src.evaluation.suites.error_metrics import (scene_ids, score_models, print_table, slice_metrics, plot_slices,
                                                 w1_null, plot_w1_null, plot_marginals)
from src.evaluation.suites.positional_tests import (
    MODEL_PATH, BASELINE_PATH, SLICE_FEATURES, C2ST_FEATURES, cached_models, c2st_models, plot_c2st_null,
    plot_c2st_importance
)

DEFAULT_N_NULL = 20 # B : C2ST null pairs, p floor = 1 / (B + 1). Draws = 2B + 1 : column 0 is the observed synthetic
                    # set, (1, 2) ... (2B - 1, 2B) the null pairs. W1 null p floor = 1 / (2B + 2)
N_FOLDS = 5
C2ST_ROUNDS = 200   # C2ST default num_boost_round
DRAW_SEED = 42      # one rng shared by the three models, in cached_models order
N_BOOT = 1000
BOOTSTRAP_SEED = 42 # score_models default, same scene resamples for every model so CRPSS is paired
N_SLICE_BINS = 8
REFERENCE = "climatology"   # CRPSS = 1 - CRPS / CRPS(climatology)
TOP_FEATURES = 3    # features named in the computed notes per model
TESTS = ["c2st", "w1_crps", "slices"]
DRAW_ORDER = ["climatology", "direct (B2)", "position model"]


def n_draws_for(n_null : int) -> int:
    return 2 * n_null + 1


def c2st_settings(n_null : int) -> dict:
    return {"n_draws" : n_draws_for(n_null), "n_null" : n_null, "n_folds" : N_FOLDS,
            "folds" : "GroupKFold by (scenario_id, drop_id)", "num_boost_round" : C2ST_ROUNDS, "c2st_params" : C2ST_PARAMS,
            "features" : C2ST_FEATURES + ["err_3d"], "observed" : "real vs draw column 0",
            "null" : "draw column 2k + 1 vs 2k + 2, k = 0 .. n_null - 1",
            "null_p" : "one sided (null AUC >= observed AUC)", "null_p_floor" : 1 / (n_null + 1),
            "draw_seed" : DRAW_SEED, "draw_order" : DRAW_ORDER}


def w1_crps_settings(n_null : int) -> dict:
    n_draws = n_draws_for(n_null)
    return {"n_draws" : n_draws, "draws_from" : f"2 * n_null + 1 with n_null = {n_null}", "draw_seed" : DRAW_SEED,
            "draw_order" : DRAW_ORDER, "n_boot" : N_BOOT, "bootstrap_seed" : BOOTSTRAP_SEED, "alpha" : 0.05,
            "bootstrap_groups" : "(scenario_id, drop_id)", "ci" : "percentile", "crps" : "fair ensemble estimator",
            "reference" : REFERENCE, "null_p" : "one sided (draw score >= real score)",
            "null_p_floor" : 1 / (n_draws + 1)}


def slices_settings(n_null : int) -> dict:
    return {"n_draws" : n_draws_for(n_null), "draws_from" : f"2 * n_null + 1 with n_null = {n_null}",
            "draw_seed" : DRAW_SEED, "draw_order" : DRAW_ORDER, "slice_features" : SLICE_FEATURES,
            "n_bins" : N_SLICE_BINS, "binning" : "equal count on the sorted feature, null rows dropped",
            "metrics" : ["w1", "crps"]}


def figure_key(name : str) -> str:
    return name.lower().replace(" ", "_").replace("(", "").replace(")", "")



#=====================================Setup=====================================#
# Same drop grouped split the position model was trained with: every model was fit on the train side only
def load_test_split():
    tags, labels, features = load_pos()
    [train_features, test_features,
     train_labels, test_labels,
     train_tags, test_tags] = group_split(tags, labels, features, return_tags = True)
    return train_features, test_features, train_labels, test_labels, train_tags, test_tags


# Shared by every record
def record_spec(record : TestRecord, position_model, train_tags, test_tags, test_features, test_role : str):
    "Data, split and model facts the data.md is checked against"
    record.add_fact("feature_file", {"path" : CACHE_PATH + POS_NAME, "sha256" : file_hash(CACHE_PATH + POS_NAME)})
    record.add_fact("split", {"method" : "GroupShuffleSplit by (scenario_id, drop_id) via group_split",
                              "test_size" : TEST_SIZE, "random_state" : SPLIT_SEED})
    record.add_data("train", tags = train_tags, role = "climatology resamples its errors")
    record.add_data("test", tags = test_tags, role = test_role,
                    n_isolated = int(isolated_mask(test_features["nn_norm_range_sep"], "nn_norm_range_sep").sum()))

    record.add_model("climatology", role = "training side 3D errors resampled with replacement, no features")
    record.add_model("direct (B2)", QuantileErrorModel.load(BASELINE_PATH), path = BASELINE_PATH,
                     role = "quantile GBM straight from features to 3D error, tails clamped to [0.005, 0.995]")
    record.add_model("position model", position_model, path = MODEL_PATH,
                     role = "ours: range model + angle model, combined by add_3d_position_error")



#=====================================C2ST record=====================================#
def record_c2st(record : TestRecord, c2st_table : pl.DataFrame, c2st_results : dict, n_null : int):
    c2st_table = c2st_table.with_columns((pl.col("auc") - pl.col("null_mean")).alias("auc_minus_null_mean"))
    record.add_table("c2st", c2st_table)
    record.add_scalars(c2st_table, keys = ["model"])

    null_rows, importance_rows = [], []
    for name, (c2st, null_aucs, p_value) in c2st_results.items():
        null_rows += [{"model" : name, "null_index" : k, "auc" : auc} for k, auc in enumerate(null_aucs)]
        importance_rows.append(c2st.importance.with_columns(pl.lit(name).alias("model")))

        key = figure_key(name)
        record.add_figure(f"c2st_null_{key}", plot_c2st_null(c2st, null_aucs, p_value, name),
                          caption = f"Out of fold AUC of real vs {name} (draw column 0) against {n_null} AUCs of "
                                    f"{name}'s own draw pairs")
        record.add_figure(f"c2st_importance_{key}", plot_c2st_importance(c2st, name),
                          caption = f"Top 15 features by gain of the real vs {name} discriminator, mean over {N_FOLDS} folds")

    record.add_table("c2st_null_aucs", pl.DataFrame(null_rows))
    record.add_table("c2st_importance", pl.concat(importance_rows).select(["model", "feature", "gain"]))
    return c2st_table


def record_c2st_notes(record : TestRecord, c2st_table : pl.DataFrame, c2st_results : dict, n_null : int):
    "Computed facts for the analysis, not judgements"
    floor = 1 / (n_null + 1)
    at_floor = c2st_table.filter(pl.col("p_value") <= floor + 1e-12)
    if len(at_floor):
        record.note(f"C2ST p value at its floor 1/({n_null} + 1) = {floor:.4f} for: {', '.join(at_floor['model'])}.")

    for name, (c2st, null_aucs, p_value) in c2st_results.items():
        top = ", ".join(f"{row['feature']} ({row['gain']:.3g})" for row in c2st.importance.head(TOP_FEATURES).iter_rows(named = True))
        record.note(f"{name}: null AUCs range {null_aucs.min():.4f} to {null_aucs.max():.4f}, observed AUC {c2st.auc:.4f}; "
                    f"top features by gain: {top}.")


def run_c2st_record(position_model, models, test_features, y_true, scene, train_tags, test_tags, n_null : int):
    record = TestRecord("position_error", "c2st", settings = c2st_settings(n_null))
    record_spec(record, position_model, train_tags, test_tags, test_features, test_role = "real rows of every C2ST")

    c2st_table, c2st_results = c2st_models(test_features, y_true, scene, models, n_null = n_null, n_folds = N_FOLDS)
    c2st_table = record_c2st(record, c2st_table, c2st_results, n_null)
    record_c2st_notes(record, c2st_table, c2st_results, n_null)
    print(c2st_table)
    print(f"saved test record {record.save()}")



#=====================================W1 / CRPS record=====================================#
# Table V layout : one row per model with W1 [CI], the W1 null p, CRPS [CI] and CRPSS [CI]
def table_v(scores : pl.DataFrame) -> pl.DataFrame:
    wide = scores.pivot(on = "metric", index = "model", values = ["value", "lo", "hi"])
    columns = ["model"]
    for metric in ["w1", "crps", "crpss"]:
        columns += [pl.col(f"value_{metric}").alias(metric), pl.col(f"lo_{metric}").alias(f"{metric}_lo"),
                    pl.col(f"hi_{metric}").alias(f"{metric}_hi")]
        if metric == "w1":
            columns.append(pl.col("value_w1_null_p").alias("w1_null_p"))
    return wide.select(columns)


def record_scores(record : TestRecord, scores : pl.DataFrame) -> pl.DataFrame:
    record.add_table("scores", scores)
    for row in scores.iter_rows(named = True):
        record.add_scalar(row["metric"], row["value"], model = row["model"])
        if row["lo"] is not None:
            record.add_scalar(f"{row['metric']}_lo", row["lo"], model = row["model"])
            record.add_scalar(f"{row['metric']}_hi", row["hi"], model = row["model"])
    table = table_v(scores)
    record.add_table("table_v", table)
    return table


def record_w1_figures(record : TestRecord, y_true, models : dict):
    n_draws = next(iter(models.values())).shape[1]
    for name, draws in models.items():
        observed, null, p_value = w1_null(y_true, draws)
        record.add_figure(f"w1_null_{figure_key(name)}", plot_w1_null(observed, null, p_value, f"3D error, {name}", "m"),
                          caption = f"Real 3D error's mean W1 to the {n_draws} {name} draws against each draw's mean "
                                    f"W1 to the others")
    record.add_figure("marginals", plot_marginals(y_true, models, "3D position error marginal", "3D error (m)"),
                      caption = "ISAC 3D error against each model's pooled draws (0.1% to 99.9% of ISAC)")


def record_w1_crps_notes(record : TestRecord, table : pl.DataFrame, n_draws : int):
    "Computed facts for the analysis, not judgements"
    floor = 1 / (n_draws + 1)
    at_floor = table.filter(pl.col("w1_null_p") <= floor + 1e-12)
    if len(at_floor):
        record.note(f"W1 null p value at its floor 1/({n_draws} + 1) = {floor:.4f} for: {', '.join(at_floor['model'])}.")
    for metric in ["w1", "crps", "crpss"]:
        outside = table.filter((pl.col(metric) < pl.col(f"{metric}_lo")) | (pl.col(metric) > pl.col(f"{metric}_hi")))
        for r in outside.iter_rows(named = True):
            record.note(f"{r['model']}: point {metric} {r[metric]:.4g} lies outside its percentile CI "
                        f"[{r[f'{metric}_lo']:.4g}, {r[f'{metric}_hi']:.4g}].")
    crosses = table.filter((pl.col("model") != REFERENCE) & (pl.col("crpss_lo") <= 0) & (pl.col("crpss_hi") >= 0))
    for r in crosses.iter_rows(named = True):
        record.note(f"CRPSS CI crosses 0 for {r['model']}: [{r['crpss_lo']:.4f}, {r['crpss_hi']:.4f}].")
    record.note(f"'{REFERENCE}' is the CRPSS reference, so its crpss is 0 with CI [0, 0] by construction.")


def run_w1_crps_record(position_model, models, test_features, y_true, scene, train_tags, test_tags, n_null : int):
    record = TestRecord("position_error", "w1_crps", settings = w1_crps_settings(n_null))
    record_spec(record, position_model, train_tags, test_tags, test_features,
                test_role = "every W1, CRPS and CI is computed on these rows")

    scores = score_models(y_true, scene, models, crps = True, ref = REFERENCE, n_boot = N_BOOT, seed = BOOTSTRAP_SEED)
    print_table(scores, "3D position error (m)")
    table = record_scores(record, scores)
    record_w1_figures(record, y_true, models)
    record_w1_crps_notes(record, table, n_draws_for(n_null))
    print(table)
    print(f"saved test record {record.save()}")



#=====================================Slices record=====================================#
def record_slices_notes(record : TestRecord, slices : dict, test_features : pl.DataFrame):
    "Computed facts for the analysis, not judgements"
    for feature, table in slices.items():
        n_dropped = len(test_features) - int(table.filter(pl.col("model") == table["model"][0])["n"].sum())
        if n_dropped:
            record.note(f"{feature}: {n_dropped} isolated test rows (no neighbour, separation at its fill value "
                        f"or null) are dropped before binning.")
        for metric in ["w1", "crps"]:
            best = (table.sort(metric).group_by("f_mid", maintain_order = True).first().sort("f_mid"))
            counts = best["model"].value_counts().sort("count", descending = True)
            summary = ", ".join(f"{r['model']} {r['count']}" for r in counts.iter_rows(named = True))
            record.note(f"{feature}: lowest {metric} per bin ({N_SLICE_BINS} bins): {summary}.")


def run_slices_record(position_model, models, test_features, y_true, train_tags, test_tags, n_null : int):
    record = TestRecord("position_error", "slices", settings = slices_settings(n_null))
    record_spec(record, position_model, train_tags, test_tags, test_features,
                test_role = "binned by each slice feature, W1 and CRPS per bin")

    slices = {feature : slice_metrics(test_features, y_true, models, feature, n_bins = N_SLICE_BINS, crps = True)
              for feature in SLICE_FEATURES}
    for feature, table in slices.items():
        record.add_table(f"slices_{feature}", table)
        record.add_figure(f"slices_{feature}", plot_slices(table, feature, "3D error"),
                          caption = f"3D error W1 / CRPS per model in {N_SLICE_BINS} equal count bins of {feature}, no CI")
    record_slices_notes(record, slices, test_features)
    print(f"saved test record {record.save()}")



#=====================================Control flow=====================================#
# Control flow:
#   1. rebuild the held out group split the position model was trained with
#   2. draw 2B + 1 3D errors per test target for climatology, B2 and the position model (one shared rng)
#   3. for each selected test (c2st, w1_crps, slices), compute it on those draws and save its test record
def main(options):
    [train_features, test_features,
     train_labels, test_labels,
     train_tags, test_tags] = load_test_split()
    y_train = train_labels[ERROR_COL].to_numpy()
    y_true = test_labels[ERROR_COL].to_numpy()
    scene = scene_ids(test_tags)

    position_model = FullPositionModel.load(MODEL_PATH)
    models = cached_models(position_model, test_features, y_train, n_draws_for(options.n_null),
                           np.random.default_rng(seed = DRAW_SEED))

    if "c2st" in options.tests:
        run_c2st_record(position_model, models, test_features, y_true, scene, train_tags, test_tags, options.n_null)
    if "w1_crps" in options.tests:
        run_w1_crps_record(position_model, models, test_features, y_true, scene, train_tags, test_tags, options.n_null)
    if "slices" in options.tests:
        run_slices_record(position_model, models, test_features, y_true, train_tags, test_tags, options.n_null)


def parse_options():
    parser = argparse.ArgumentParser(description = "3D position error tests, each saved as a test record")
    parser.add_argument("--n-null", type = int, default = DEFAULT_N_NULL,
                        help = "B, C2ST null pairs; the run draws 2B + 1 errors per target (default 20)")
    parser.add_argument("--tests", nargs = "+", choices = TESTS, default = TESTS,
                        help = "which test records to compute from the shared draws (default: all)")
    parser.add_argument("--c2st-only", action = "store_true", help = "shorthand for --tests c2st")
    options = parser.parse_args()
    if options.c2st_only:
        options.tests = ["c2st"]
    return options


if __name__ == "__main__":
    main(parse_options())
