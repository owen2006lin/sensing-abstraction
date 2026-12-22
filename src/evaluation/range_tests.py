"""
Range error test (position_error / range_w1) on the held out test drops.

Three models, each as a (n_points, n_draws) matrix of range error draws:
    climatology : training errors resampled, ignores the features (the CRPSS reference)
    gaussian    : one N(mean, std) fit on the training errors, the B1 error model
    range model : the production RangeModel inside FullPositionModel (6 regime classifier + regime samplers)

Pooled W1 with a one sided MC null p, CRPS and CRPSS vs climatology, scene bootstrap CIs (paper Table IV), real vs
pooled marginals, and W1 / CRPS sliced by bistatic range and neighbour separation.
Saved as a test record in results/position_error/range_w1/<run_id>/

Run from the repo root (data and model paths are relative):
    uv run python -m src.evaluation.range_tests
"""
from src.data.load import load_pos, group_split, TEST_SIZE, SPLIT_SEED, CACHE_PATH, POS_NAME
from src.components.position import FullPositionModel
from src.model_paths import POSITION_MODEL_PATH
from src.feature_building.nn import isolated_mask
from src.components.range.range import RangeModel
from src.components.range.regime import label_regime
from src.evaluation.record import TestRecord
from src.evaluation.record.describe import file_hash
from src.evaluation.suites.error_metrics import (scene_ids, tile_frame, to_draws, w1_null, plot_w1_null, score_models,
                                                 print_table, slice_metrics, plot_slices, plot_marginals)
import numpy as np
import polars as pl


MODEL_PATH = POSITION_MODEL_PATH
ERROR_COL = "range_error_m"
SLICE_FEATURES = ["bistatic_range_m", "nn_norm_range_sep"]

N_DRAWS = 199           # W1 null p floor = 1 / (N_DRAWS + 1)
DRAW_SEED = 42          # one rng shared by climatology, gaussian, range model, in that order
N_BOOT = 1000
BOOTSTRAP_SEED = 42     # score_models default, same scene resamples for every model so CRPSS is paired
N_SLICE_BINS = 8
REFERENCE = "climatology"
P_FLOOR = 1 / (N_DRAWS + 1)

SETTINGS = {"n_draws" : N_DRAWS, "draw_seed" : DRAW_SEED, "draw_order" : ["climatology", "gaussian", "range model"],
            "n_boot" : N_BOOT, "bootstrap_seed" : BOOTSTRAP_SEED, "alpha" : 0.05,
            "bootstrap_groups" : "(scenario_id, drop_id)", "ci" : "percentile", "crps" : "fair ensemble estimator",
            "reference" : REFERENCE, "null_p" : "one sided (draw score >= real score)", "null_p_floor" : P_FLOOR,
            "label" : ERROR_COL, "slice_features" : SLICE_FEATURES, "n_slice_bins" : N_SLICE_BINS}



#=====================================Draws=====================================#
# (1) Draws matrix from the range model : (n_points, n_draws)
# Regime probabilities only depend on the features, so predict once and tile, then sample every copy in one call
def sample_range(model : RangeModel, X, n_draws : int, rng):
    probs = model.predict_proba(X)
    samples = model.sample(tile_frame(X, n_draws), np.tile(probs, (n_draws, 1)), rng)
    return to_draws(samples["sampled_error"].to_numpy(), len(X), n_draws)


# (2) Baselines, same draws format
# Climatology : resample the training errors, ignores the features (the CRPS reference)
def climatology_draws(y_train, n_points : int, n_draws : int, rng):
    return rng.choice(y_train, size = (n_points, n_draws), replace = True)

# Gaussian : single N(mean, std) fit on the training errors, same error model as B1 (ConstantClassifier)
def gaussian_draws(y_train, n_points : int, n_draws : int, rng):
    return rng.normal(y_train.mean(), y_train.std(), size = (n_points, n_draws))


def build_draws(range_model : RangeModel, X_val, y_train, rng) -> dict:
    "{model name : draws}, built in the order SETTINGS records since they share one rng"
    return {
        "climatology" : climatology_draws(y_train, len(X_val), N_DRAWS, rng),
        "gaussian" : gaussian_draws(y_train, len(X_val), N_DRAWS, rng),
        "range model" : sample_range(range_model, X_val, N_DRAWS, rng)
    }



#=====================================Record=====================================#
def regime_counts(labels : pl.DataFrame) -> dict:
    "ISAC rows per range regime (label_regime borders), the mix the regime classifier has to reproduce"
    counts = label_regime(labels.select(ERROR_COL))["region_txt"].value_counts()
    return {r["region_txt"] : int(r["count"]) for r in counts.iter_rows(named = True)}


def record_spec(record : TestRecord, range_model : RangeModel, y_train, train_tags, test_tags,
                train_labels, test_labels, test_features):
    "Data, split and model facts the data.md is checked against"
    record.add_fact("feature_file", {"path" : CACHE_PATH + POS_NAME, "sha256" : file_hash(CACHE_PATH + POS_NAME)})
    record.add_fact("split", {"method" : "GroupShuffleSplit by (scenario_id, drop_id) via group_split",
                              "test_size" : TEST_SIZE, "random_state" : SPLIT_SEED})
    record.add_data("train", tags = train_tags, role = "climatology and gaussian are built from these errors",
                    regime_counts = regime_counts(train_labels))
    record.add_data("test", tags = test_tags, role = "every W1, CRPS and CI is computed on these rows",
                    regime_counts = regime_counts(test_labels),
                    n_isolated = int(isolated_mask(test_features["nn_norm_range_sep"], "nn_norm_range_sep").sum()))

    record.add_model("climatology", role = "training side range errors resampled with replacement, no features")
    record.add_model("gaussian", role = "N(mean, std) of the training side range errors (numpy std, ddof 0)",
                     mean = float(y_train.mean()), std = float(y_train.std()))
    record.add_model("range model", range_model, path = MODEL_PATH,
                     role = "FullPositionModel.range_model: regime classifier, then bulk regression or regime pools")


# Table IV layout : one row per model with W1 [CI], the W1 null p, CRPS [CI] and CRPSS [CI]
def table_iv(scores : pl.DataFrame) -> pl.DataFrame:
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
    table = table_iv(scores)
    record.add_table("table_iv", table)
    return table


def record_figures(record : TestRecord, y_true, models : dict, slices : dict):
    observed, null, p_value = w1_null(y_true, models["range model"])
    record.add_figure("w1_null_range_model", plot_w1_null(observed, null, p_value, "range error", "m"),
                      caption = f"Real range error's mean W1 to the {N_DRAWS} range model draws against each draw's "
                                f"mean W1 to the others")
    record.add_figure("marginals", plot_marginals(y_true, models, "range error marginal", "range error (m)"),
                      caption = "ISAC range error against each model's pooled draws (0.1% to 99.9% of ISAC)")
    for feature, table in slices.items():
        record.add_figure(f"slices_{feature}", plot_slices(table, feature, "range error"),
                          caption = f"Range error W1 / CRPS per model in {N_SLICE_BINS} equal count bins of {feature}, no CI")


def record_notes(record : TestRecord, table : pl.DataFrame, test_features : pl.DataFrame):
    "Computed facts for the analysis, not judgements"
    at_floor = table.filter(pl.col("w1_null_p") <= P_FLOOR + 1e-12)
    if len(at_floor):
        record.note(f"W1 null p value at its floor 1/({N_DRAWS} + 1) = {P_FLOOR:.4f} for: {', '.join(at_floor['model'])}.")
    for metric in ["w1", "crps", "crpss"]:
        outside = table.filter((pl.col(metric) < pl.col(f"{metric}_lo")) | (pl.col(metric) > pl.col(f"{metric}_hi")))
        for r in outside.iter_rows(named = True):
            record.note(f"{r['model']}: point {metric} {r[metric]:.4g} lies outside its percentile CI "
                        f"[{r[f'{metric}_lo']:.4g}, {r[f'{metric}_hi']:.4g}].")
    crosses = table.filter((pl.col("model") != REFERENCE) & (pl.col("crpss_lo") <= 0) & (pl.col("crpss_hi") >= 0))
    for r in crosses.iter_rows(named = True):
        record.note(f"CRPSS CI crosses 0 for {r['model']}: [{r['crpss_lo']:.4f}, {r['crpss_hi']:.4f}].")
    record.note(f"'{REFERENCE}' is the CRPSS reference, so its crpss is 0 with CI [0, 0] by construction.")

    n_isolated = int(isolated_mask(test_features["nn_norm_range_sep"], "nn_norm_range_sep").sum())
    record.note(f"The nn_norm_range_sep slices drop the {n_isolated} isolated test rows (no neighbour, separation at "
                f"its fill value or null); those rows are in the pooled scores.")



#=====================================Control flow=====================================#
# Control flow:
#   1. rebuild the held out group split the position model was trained with
#   2. load the range model, build the draws for climatology, gaussian and the range model (one shared rng)
#   3. pooled W1 with MC null p, CRPS / CRPSS vs climatology, scene bootstrap CIs, and the slices
#   4. record the spec, scores, figures and computed notes, then save the test record
def main():
    tags, labels, features = load_pos()
    [train_features, test_features,
     train_labels, test_labels,
     train_tags, test_tags] = group_split(tags, labels, features, return_tags = True)
    y_train = train_labels[ERROR_COL].to_numpy()
    y_true = test_labels[ERROR_COL].to_numpy()
    scene = scene_ids(test_tags)

    range_model = FullPositionModel.load(MODEL_PATH).range_model
    models = build_draws(range_model, test_features, y_train, np.random.default_rng(seed = DRAW_SEED))

    record = TestRecord("position_error", "range_w1", settings = SETTINGS)
    record_spec(record, range_model, y_train, train_tags, test_tags, train_labels, test_labels, test_features)

    scores = score_models(y_true, scene, models, crps = True, ref = REFERENCE, n_boot = N_BOOT, seed = BOOTSTRAP_SEED)
    print_table(scores, "range error (m)")
    table = record_scores(record, scores)

    slices = {feature : slice_metrics(test_features, y_true, models, feature, n_bins = N_SLICE_BINS, crps = True)
              for feature in SLICE_FEATURES}
    for feature, slice_table in slices.items():
        record.add_table(f"slices_{feature}", slice_table)
    record_figures(record, y_true, models, slices)
    record_notes(record, table, test_features)
    print(table)
    print(f"saved test record {record.save()}")


if __name__ == "__main__":
    main()
