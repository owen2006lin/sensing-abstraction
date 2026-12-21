"""
Detection evaluation on the held out test drops: the constant baseline (the paper's per branch training rates),
the MLP baseline (B4) and the full classifier, scored per branch (non mutual, mutual, pooled). By default every
model and the data come from the extreme fill cache (data/feature_cache_extreme/, the agreed encoding of isolated
targets); combined_detection is pinned to the earlier null cache.

    brier : Brier + Murphy decomposition, AUROC, noise floor, BSS vs constant, scene bootstrap CIs, and a two sided
            MC null p value for each Brier (labels simulated from each model itself).
            Saved as a test record in results/detection/brier/<run_id>/
    ece   : ECE per branch with a one sided MC null p value, on the same simulated label sets as the Brier null.
            Saved as a test record in results/detection/ece_mc_null/<run_id>/
    c2st  : real vs simulated discriminator (out of fold AUC), one sided null from simulated vs simulated.
            Saved as a test record in results/detection/c2st/<run_id>/
    combined : brier, ece and c2st in one record, with the MLP whose neighbour separations are max filled
            (MLP_maxfill.joblib) instead of mean imputed. Saved in results/detection/combined_detection/<run_id>/
    extreme : brier, ece and c2st in one record on the extreme fill feature cache (isolated targets' neighbour
            features at their "infinitely far" values, src/feature_building/nn.py), every model trained on it.
            Saved in results/detection/combined_extreme/<run_id>/
    pairs : joint Brier on mutual pairs for Ours, Ours with its pair joint rebuilt as the product of its own marginals,
            the MLP and the constant, overall and per separation quartile, with the real detection correlation of each
            quartile. Saved in results/detection/pair_dependence/<run_id>/
    ablation : full classifier against retrains with a feature group dropped from both its models (no SNR/channel,
            no NN distance) and with the SNR / channel block as its only inputs: Brier per branch, AUROC, joint
            Brier, paired deltas against the full model.
            Saved in results/detection/feature_ablation/<run_id>/

Run from the repo root (data and model paths are relative):
    uv run python -m scripts.detection_testing                      # brier, ece and c2st
    uv run python -m scripts.detection_testing --tests brier ece    # just those two records
    uv run python -m scripts.detection_testing --tests combined     # the combined record (max filled MLP)
    uv run python -m scripts.detection_testing --tests extreme      # the combined record on the extreme fill cache
    uv run python -m scripts.detection_testing --tests pairs        # pair dependence
    uv run python -m scripts.detection_testing --tests ablation     # feature ablation (train the ablation models first,
                                                                    # see ABLATION_MODEL_PATHS in detection_tests.py)
"""
import argparse
from pathlib import Path

import polars as pl

from src.data.load import load_class, group_split, TEST_SIZE, SPLIT_SEED, CACHE_PATH, CLASS_NAME
from src.feature_building.nn import NN_NORM_FILL
from src.data.features import FEATURE_GROUPS
from src.components.detection import FullClassifier
from src.evaluation.baselines.detection_classes import BranchRateClassifier, MLP
from src.evaluation.record import TestRecord
from src.evaluation.record.describe import file_hash
from src.evaluation.suites.c2st_classes import C2ST_PARAMS
from src.evaluation.suites.detection_tests import (
    MODEL_PATH, BRANCH_RATE_PATH, MLP_PATH, MLP_MAXFILL_PATH, C2ST_FEATURES, DETECTION_CACHE_PATH,
    NULL_CACHE_PATH, NULL_MODEL_PATH, NULL_BRANCH_RATE_PATH,
    EXTREME_CACHE_PATH, EXTREME_MODEL_PATH, EXTREME_BRANCH_RATE_PATH, EXTREME_MLP_PATH, BRANCHES, cached_models, build_eval, score_models, print_tables,
    brier_null_models, ece_models, plot_mc_null, c2st_models, plot_c2st_null, plot_c2st_importance, detection_table,
    ABLATION_MODEL_PATHS, ABLATION_RECIPES, independent_pairs, pair_dependence, column_key, paired_deltas
)

N_BINS = 15
N_BOOT = 1000
BOOTSTRAP_SEED = 42     # score_models default, same scenes for every model so BSS is paired
ALPHA = 0.05
REFERENCE = "constant"  # BSS = 1 - BS_model / BS_constant
# MC nulls : the brier and ece tests use the same sims and seed, so both are scored on the same simulated label sets
# p floors : Brier (two sided) 2 / (N_NULL_SIMS + 1), ECE (one sided) 1 / (N_NULL_SIMS + 1)
N_NULL_SIMS = 1000
NULL_SEED = 42
# C2ST : one discriminator per model, null from N_C2ST_NULL pairs of simulated draws, p floor 1 / (N_C2ST_NULL + 1)
N_C2ST_NULL = 50
C2ST_FOLDS = 5
C2ST_SEED = 42          # c2st_models restarts default_rng(C2ST_SEED) for each model
C2ST_ROUNDS = 200       # C2ST default num_boost_round
OUT_PATH = "results/detection"
TESTS = ["brier", "ece", "c2st", "combined", "extreme", "pairs", "ablation"]
DEFAULT_TESTS = ["brier", "ece", "c2st"]
MLP_ROLE = "B4 trained on the extreme fill cache (no nulls, so no imputation or flags), pairs as product of marginals"
MLP_MAXFILL_ROLE = "B4 with nn_norm_range_sep / nn_norm_ang_sep nulls filled with their training max, pairs as product of marginals"



#=====================================Setup=====================================#
# Same drop grouped split the models were trained with: every model was fit on the train side only
def load_test_split(cache_path : str = DETECTION_CACHE_PATH):
    tags, labels, features = load_class(path = cache_path)
    [train_features, test_features,
     train_labels, test_labels,
     train_tags, test_tags] = group_split(tags, labels, features, return_tags = True)

    inf_df = pl.concat([test_features, test_tags], how = "horizontal")
    y_val = test_labels.to_numpy().ravel()
    return train_tags, test_tags, inf_df, y_val


# Shared by every record
def record_data_facts(record : TestRecord, full_classifier, train_tags, test_tags, inf_df, y_val, models,
                      cache_path : str = DETECTION_CACHE_PATH):
    "Data and split facts the data.md is checked against"
    record.add_fact("feature_file", {"path" : cache_path + CLASS_NAME, "sha256" : file_hash(cache_path + CLASS_NAME)})
    record.add_fact("split", {"method" : "GroupShuffleSplit by (scenario_id, drop_id) via group_split",
                              "test_size" : TEST_SIZE, "random_state" : SPLIT_SEED})

    # branch sizes and detection rates on the test side, from the same row -> branch lookup the metrics use
    indep_preds, pair_preds = models["full classifier"]
    evaluation = build_eval(full_classifier, inf_df, y_val, indep_preds, pair_preds)
    mutual = evaluation["mutual"]
    record.add_data("train", tags = train_tags)
    record.add_data("test", tags = test_tags,
                    n_non_mutual_targets = int((~mutual).sum()), n_mutual_targets = int(mutual.sum()),
                    n_mutual_pairs = len(pair_preds),
                    detection_rate = {"non_mutual" : y_val[~mutual].mean(), "mutual" : y_val[mutual].mean(),
                                      "pooled" : y_val.mean()})


def record_spec(record : TestRecord, full_classifier, train_tags, test_tags, inf_df, y_val, models,
                mlp_path : str = MLP_PATH, mlp_role : str = MLP_ROLE, cache_path : str = DETECTION_CACHE_PATH,
                constant_path : str = BRANCH_RATE_PATH, model_path : str = MODEL_PATH):
    "Data, split and model facts the data.md is checked against"
    record_data_facts(record, full_classifier, train_tags, test_tags, inf_df, y_val, models, cache_path)
    record.add_model("constant", BranchRateClassifier.load(constant_path), path = constant_path,
                     role = "paper Constant, BSS reference: non mutual training rate, pairs from training outcome frequencies")
    record.add_model("mlp", MLP.load(mlp_path), path = mlp_path, role = mlp_role)
    record.add_model("full classifier", full_classifier, path = model_path, role = "ours")



#=====================================Brier=====================================#
# Table I layout : one row per (model, branch) with value, lo, hi for brier, bss and auroc,
# and the per target Brier's MC null p value
def brier_table(scores : pl.DataFrame, null_table : pl.DataFrame) -> pl.DataFrame:
    long = scores.filter(pl.col("metric").is_in(["brier", "bss", "auroc"]))
    wide = long.pivot(on = "metric", index = ["model", "branch"], values = ["value", "lo", "hi"])
    columns = ["model", "branch"]
    for metric in ["brier", "bss", "auroc"]:
        columns += [pl.col(f"value_{metric}").alias(metric), pl.col(f"lo_{metric}").alias(f"{metric}_lo"),
                    pl.col(f"hi_{metric}").alias(f"{metric}_hi")]

    brier_null = (null_table.filter(pl.col("metric") == "brier")
                            .select(["model", "branch", pl.col("p_value").alias("brier_null_p")]))
    return wide.select(columns).join(brier_null, on = ["model", "branch"], how = "left", maintain_order = "left")


def record_scores(record : TestRecord, scores : pl.DataFrame):
    record.add_table("scores", scores)
    for row in scores.iter_rows(named = True):
        keys = {"model" : row["model"], "branch" : row["branch"]}
        record.add_scalar(row["metric"], row["value"], **keys)
        record.add_scalar(f"{row['metric']}_lo", row["lo"], **keys)
        record.add_scalar(f"{row['metric']}_hi", row["hi"], **keys)


def record_null(record : TestRecord, null_table : pl.DataFrame):
    record.add_table("mc_null", null_table)
    for row in null_table.iter_rows(named = True):
        keys = {"model" : row["model"], "branch" : row["branch"]}
        for column in ["null_mean", "excess", "z", "p_value"]:
            record.add_scalar(f"{row['metric']}_{column}", row[column], **keys)

    floor = 2 / (N_NULL_SIMS + 1)
    at_floor = null_table.filter(pl.col("p_value") <= floor + 1e-12)
    if len(at_floor):
        cells = ", ".join(f"{r['model']} {r['branch']} {r['metric']}" for r in at_floor.iter_rows(named = True))
        record.note(f"MC null Brier p value at its floor 2/({N_NULL_SIMS} + 1) = {floor:.4f} for: {cells}.")


def constant_description(constant : BranchRateClassifier) -> str:
    freqs = constant.pair_freqs
    return (f"constant predicts {constant.rate:.4f} for every non mutual target and the pair outcome frequencies "
            f"[{', '.join(f'{f:.4f}' for f in freqs)}] for every mutual pair (marginal {freqs[2] + freqs[3]:.4f})")


def record_notes(record : TestRecord, scores : pl.DataFrame, constant : BranchRateClassifier, detection_rate : dict):
    "Computed facts for the analysis, not judgements"
    record.note(f"'{REFERENCE}' is the BSS reference, so its bss is 0 with CI [0, 0] by construction.")
    record.note(constant_description(constant) + ", so its AUROC is 0.5 within each branch; pooled it separates the "
                f"two branches only. Test detection rate: non_mutual {detection_rate['non_mutual']:.4f}, "
                f"mutual {detection_rate['mutual']:.4f}, pooled {detection_rate['pooled']:.4f}.")

    wide = scores.pivot(on = "metric", index = ["model", "branch"], values = "value")
    reconstructed = wide["reliability"] - wide["resolution"] + wide["uncertainty"]
    gap = (reconstructed - wide["brier"]).abs().max()
    note = "Murphy rel - res + unc differs from the Brier score by at most "
    record.note(note + f"{gap:.2e} (within bin variance dropped, {N_BINS} equal mass bins).")

    straddles = scores.filter(pl.col("metric").str.starts_with("bss") & (pl.col("model") != REFERENCE)
                              & (pl.col("lo") <= 0) & (pl.col("hi") >= 0))
    for row in straddles.iter_rows(named = True):
        record.note(f"{row['metric']} CI crosses 0 for {row['model']} on {row['branch']}: [{row['lo']:.4f}, {row['hi']:.4f}].")


BRIER_SETTINGS = {"n_bins" : N_BINS, "n_boot" : N_BOOT, "bootstrap_seed" : BOOTSTRAP_SEED, "alpha" : ALPHA,
                  "reference" : REFERENCE, "branches" : BRANCHES, "bootstrap_groups" : "(scenario_id, drop_id)",
                  "n_null_sims" : N_NULL_SIMS, "null_seed" : NULL_SEED, "null_p" : "two sided"}

def add_brier(record : TestRecord, full_classifier, inf_df, y_val, models,
              constant_path : str = BRANCH_RATE_PATH) -> pl.DataFrame:
    scores = score_models(full_classifier, inf_df, y_val, models, n_bins = N_BINS, n_boot = N_BOOT,
                          seed = BOOTSTRAP_SEED, ref = REFERENCE, alpha = ALPHA)
    print_tables(scores)
    null_table = brier_null_models(full_classifier, inf_df, y_val, models, n_sims = N_NULL_SIMS, seed = NULL_SEED)
    print(null_table)

    record_scores(record, scores)
    record_null(record, null_table)
    record.add_table("table_1", brier_table(scores, null_table))
    detection_rate = record.facts["data"]["test"]["detection_rate"]
    record_notes(record, scores, BranchRateClassifier.load(constant_path), detection_rate)
    return scores


def run_brier(full_classifier, train_tags, test_tags, inf_df, y_val, models) -> pl.DataFrame:
    record = TestRecord("detection", "brier", settings = BRIER_SETTINGS)
    record_spec(record, full_classifier, train_tags, test_tags, inf_df, y_val, models)
    scores = add_brier(record, full_classifier, inf_df, y_val, models)
    print(f"saved test record {record.save()}")
    return scores


#=====================================ECE MC null=====================================#
# ECE itself is the reported effect size. The null summary (mean, 95th percentile) stays in the table as a
# description of the null distribution only
def record_ece(record : TestRecord, ece_table : pl.DataFrame, ece_results : dict):
    record.add_table("ece_null", ece_table)
    for row in ece_table.iter_rows(named = True):
        keys = {"model" : row["model"], "branch" : row["branch"]}
        record.add_scalar("ece", row["ece"], **keys)
        record.add_scalar("ece_null_95", row["null_95"], **keys)
        record.add_scalar("ece_p_value", row["p_value"], **keys)

    for name, branches in ece_results.items():
        for branch, (observed, null, p_value) in branches.items():
            figure = plot_mc_null(observed, null, p_value, n_bins = N_BINS)
            figure.update_layout(title = f"{name}, {branch} : " + figure.layout.title.text)
            record.add_figure(f"ece_null_{name.replace(' ', '_')}_{branch}", figure,
                              caption = f"ECE of {name} on {branch} ({N_BINS} equal mass bins) against {N_NULL_SIMS} "
                                        f"label sets simulated from {name} itself")


def record_ece_notes(record : TestRecord, ece_table : pl.DataFrame, constant : BranchRateClassifier):
    "Computed facts for the analysis, not judgements"
    floor = 1 / (N_NULL_SIMS + 1)
    at_floor = ece_table.filter(pl.col("p_value") <= floor + 1e-12)
    if len(at_floor):
        cells = ", ".join(f"{r['model']} {r['branch']}" for r in at_floor.iter_rows(named = True))
        record.note(f"MC null ECE p value at its floor 1/({N_NULL_SIMS} + 1) = {floor:.4f} for: {cells}.")
    record.note(constant_description(constant) + f". ece() does not merge tied predictions, so within a branch its "
                f"{N_BINS} bins are arbitrary but fixed chunks of one value (argsort order of ties, the same in every null draw).")


ECE_SETTINGS = {"n_bins" : N_BINS, "binning" : "equal mass on sorted p", "branches" : BRANCHES,
                "n_null_sims" : N_NULL_SIMS, "null_seed" : NULL_SEED, "null_p" : "one sided (null >= observed)"}

def add_ece(record : TestRecord, full_classifier, inf_df, y_val, models,
              constant_path : str = BRANCH_RATE_PATH) -> pl.DataFrame:
    ece_table, ece_results = ece_models(full_classifier, inf_df, y_val, models, n_bins = N_BINS,
                                        n_sims = N_NULL_SIMS, seed = NULL_SEED)
    print(ece_table)

    record_ece(record, ece_table, ece_results)
    record_ece_notes(record, ece_table, BranchRateClassifier.load(constant_path))
    return ece_table


def run_ece(full_classifier, train_tags, test_tags, inf_df, y_val, models) -> pl.DataFrame:
    record = TestRecord("detection", "ece_mc_null", settings = ECE_SETTINGS)
    record_spec(record, full_classifier, train_tags, test_tags, inf_df, y_val, models)
    ece_table = add_ece(record, full_classifier, inf_df, y_val, models)
    print(f"saved test record {record.save()}")
    return ece_table


#=====================================C2ST=====================================#
# The out of fold AUC itself is the reported effect size. The null summary (mean, 95th percentile) stays in the table
# as a description of the null distribution only, and the null AUCs per draw are kept
def record_c2st(record : TestRecord, c2st_table : pl.DataFrame, c2st_results : dict):
    record.add_table("c2st", c2st_table)
    for row in c2st_table.iter_rows(named = True):
        for column in ["auc", "acc", "null_95", "p_value"]:
            record.add_scalar(f"c2st_{column}", row[column], model = row["model"])

    null_rows = [{"model" : name, "draw" : i, "null_auc" : float(auc)}
                 for name, (_, null_aucs, _) in c2st_results.items() for i, auc in enumerate(null_aucs)]
    record.add_table("c2st_null_aucs", pl.DataFrame(null_rows))

    for name, (c2st, null_aucs, p_value) in c2st_results.items():
        key = name.replace(" ", "_")
        record.add_table(f"c2st_importance_{key}", c2st.importance)
        record.add_figure(f"c2st_null_{key}", plot_c2st_null(c2st, null_aucs, p_value, name),
                          caption = f"Out of fold AUC of real vs {name} against {len(null_aucs)} AUCs of two "
                                    f"independent {name} draws against each other")
        record.add_figure(f"c2st_importance_{key}", plot_c2st_importance(c2st, name),
                          caption = f"Mean gain per feature over the {C2ST_FOLDS} fold discriminators, real vs {name}")


def record_c2st_notes(record : TestRecord, c2st_table : pl.DataFrame, c2st_results : dict, constant : BranchRateClassifier):
    "Computed facts for the analysis, not judgements"
    floor = 1 / (N_C2ST_NULL + 1)
    at_floor = c2st_table.filter(pl.col("p_value") <= floor + 1e-12)
    if len(at_floor):
        record.note(f"C2ST p value at its floor 1/({N_C2ST_NULL} + 1) = {floor:.4f} for: "
                    + ", ".join(at_floor["model"].to_list()) + ".")

    for name, (c2st, null_aucs, _) in c2st_results.items():
        ranks = c2st.importance.with_row_index("rank")
        cells = []
        for feature in ["detected", "nn_detected"]:
            row = ranks.filter(pl.col("feature") == feature)
            cells.append(f"{feature} rank {int(row['rank'][0]) + 1} of {len(ranks)}")
        record.note(f"{name}: " + ", ".join(cells) + f" by gain; null AUC range [{null_aucs.min():.4f}, {null_aucs.max():.4f}].")
    record.note(constant_description(constant) + ", so its simulated detections ignore every feature.")


C2ST_SETTINGS = {"n_null" : N_C2ST_NULL, "n_folds" : C2ST_FOLDS, "fold_groups" : "(scenario_id, drop_id)",
                 "seed" : C2ST_SEED, "num_boost_round" : C2ST_ROUNDS, "discriminator_params" : C2ST_PARAMS,
                 "features" : C2ST_FEATURES + ["detected", "nn_detected"], "null_p" : "one sided (null >= observed)"}

def add_c2st(record : TestRecord, full_classifier, inf_df, y_val, models,
              constant_path : str = BRANCH_RATE_PATH) -> pl.DataFrame:
    c2st_table, c2st_results = c2st_models(full_classifier, inf_df, y_val, models, n_null = N_C2ST_NULL,
                                           n_folds = C2ST_FOLDS, seed = C2ST_SEED)
    print(c2st_table)

    record_c2st(record, c2st_table, c2st_results)
    record_c2st_notes(record, c2st_table, c2st_results, BranchRateClassifier.load(constant_path))
    return c2st_table


def run_c2st(full_classifier, train_tags, test_tags, inf_df, y_val, models) -> pl.DataFrame:
    record = TestRecord("detection", "c2st", settings = C2ST_SETTINGS)
    record_spec(record, full_classifier, train_tags, test_tags, inf_df, y_val, models)
    c2st_table = add_c2st(record, full_classifier, inf_df, y_val, models)
    print(f"saved test record {record.save()}")
    return c2st_table


#=====================================Combined=====================================#
# All three tests in one record, same settings as the separate records. The only model change: the MLP is
# MLP_maxfill.joblib (neighbour separations max filled instead of mean imputed). No loose CSVs, so the separate
# tests' CSVs are not overwritten
# Historical : the null cache and its models, with the max filled MLP. Pinned to the NULL_* files so it stays
# reproducible now that the detection defaults are the extreme fill ones
def run_combined():
    train_tags, test_tags, inf_df, y_val = load_test_split(NULL_CACHE_PATH)
    full_classifier = FullClassifier.load(NULL_MODEL_PATH)
    models = cached_models(full_classifier, inf_df, constant_path = NULL_BRANCH_RATE_PATH, mlp_path = MLP_MAXFILL_PATH)

    settings = {"brier" : BRIER_SETTINGS, "ece" : ECE_SETTINGS, "c2st" : C2ST_SETTINGS,
                "mlp_imputation" : "nn_norm_range_sep / nn_norm_ang_sep nulls filled with their max over the MLP's fit rows"}
    record = TestRecord("detection", "combined_detection", settings = settings)
    record_spec(record, full_classifier, train_tags, test_tags, inf_df, y_val, models,
                mlp_path = MLP_MAXFILL_PATH, mlp_role = MLP_MAXFILL_ROLE, cache_path = NULL_CACHE_PATH,
                constant_path = NULL_BRANCH_RATE_PATH, model_path = NULL_MODEL_PATH)
    for add in [add_brier, add_ece, add_c2st]:
        add(record, full_classifier, inf_df, y_val, models, constant_path = NULL_BRANCH_RATE_PATH)
    print(f"saved test record {record.save()}")


# Same three tests on the extreme fill cache : data, split, full classifier and both baselines all come from it
EXTREME_MLP_ROLE = "B4 trained on the extreme fill cache (no nulls, so no imputation or flags), pairs as product of marginals"

def run_extreme():
    train_tags, test_tags, inf_df, y_val = load_test_split(EXTREME_CACHE_PATH)
    full_classifier = FullClassifier.load(EXTREME_MODEL_PATH)
    models = cached_models(full_classifier, inf_df, constant_path = EXTREME_BRANCH_RATE_PATH, mlp_path = EXTREME_MLP_PATH)

    settings = {"brier" : BRIER_SETTINGS, "ece" : ECE_SETTINGS, "c2st" : C2ST_SETTINGS,
                "feature_cache" : EXTREME_CACHE_PATH,
                "isolated_target_fill" : {"nn_norm_range_sep" : NN_NORM_FILL, "nn_norm_ang_sep" : NN_NORM_FILL}}
    record = TestRecord("detection", "combined_extreme", settings = settings)
    record_spec(record, full_classifier, train_tags, test_tags, inf_df, y_val, models,
                mlp_path = EXTREME_MLP_PATH, mlp_role = EXTREME_MLP_ROLE, cache_path = EXTREME_CACHE_PATH,
                constant_path = EXTREME_BRANCH_RATE_PATH, model_path = EXTREME_MODEL_PATH)
    for add in [add_brier, add_ece, add_c2st]:
        add(record, full_classifier, inf_df, y_val, models, constant_path = EXTREME_BRANCH_RATE_PATH)
    print(f"saved test record {record.save()}")


#=====================================Pair dependence=====================================#
# Ours' pair joint against the same joint made independent (product of its own marginals): identical per target
# probabilities, so any joint Brier difference is the value of modelling the pair correlation. The MLP's joint (product
# of its marginals) is the reference the penalty is compared with, so penalty / reference gap is the share of Ours'
# advantage over the MLP that comes from the coupling
OURS = "full classifier"
OURS_INDEPENDENT = "full classifier (independent pairs)"
PAIR_REFERENCE = "mlp"
SEPARATION_COLUMNS = ["nn_norm_range_sep", "nn_norm_ang_sep"]   # first one is the headline split
N_QUANTILES = 4
N_RHO_SIMS = 200        # label draws per joint for the simulated pooled correlation, default_rng(BOOTSTRAP_SEED + 1)

def pair_models(models : dict) -> dict:
    indep_preds, pair_preds = models[OURS]
    return {**models, OURS_INDEPENDENT : (indep_preds, independent_pairs(pair_preds))}


def record_pair_dependence(record : TestRecord, table : pl.DataFrame, model_names : list[str]):
    record.add_table("pair_dependence", table)

    overall = table.filter(pl.col("covariate") == "all").row(0, named = True)
    joint_rows = [{"model" : name, "brier_joint" : overall[f"brier_joint_{column_key(name)}"],
                   "lo" : overall[f"brier_joint_{column_key(name)}_lo"], "hi" : overall[f"brier_joint_{column_key(name)}_hi"]}
                  for name in model_names]
    record.add_table("joint_brier", pl.DataFrame(joint_rows))

    for row in joint_rows:
        record.add_scalar("brier_joint", row["brier_joint"], model = row["model"])
        record.add_scalar("brier_joint_lo", row["lo"], model = row["model"])
        record.add_scalar("brier_joint_hi", row["hi"], model = row["model"])

    for row in table.iter_rows(named = True):
        keys = {"covariate" : row["covariate"], "slice" : row["slice"]}
        for metric in ["penalty", "reference_gap", "rho_real"]:
            record.add_scalar(metric, row[metric], **keys)
            record.add_scalar(f"{metric}_lo", row[f"{metric}_lo"], **keys)
            record.add_scalar(f"{metric}_hi", row[f"{metric}_hi"], **keys)
        for column in ["rho_implied_mean", f"rho_sim_{column_key(OURS)}", f"rho_sim_{column_key(OURS_INDEPENDENT)}"]:
            record.add_scalar(column, row[column], **keys)
        record.add_scalar("n_pairs", row["n_pairs"], **keys)

    record.add_scalar("penalty_share", overall["penalty"] / overall["reference_gap"])


def record_pair_notes(record : TestRecord, table : pl.DataFrame):
    "Computed facts for the analysis, not judgements"
    overall = table.filter(pl.col("covariate") == "all").row(0, named = True)
    record.note(f"'{OURS_INDEPENDENT}' has the same per target probabilities as '{OURS}' by construction, so only "
                f"their joint Brier differs. Penalty = joint Brier({OURS_INDEPENDENT}) - joint Brier({OURS}) = "
                f"{overall['penalty']:.4f}; reference gap = joint Brier({PAIR_REFERENCE}) - joint Brier({OURS}) = "
                f"{overall['reference_gap']:.4f}; share = {overall['penalty'] / overall['reference_gap']:.3f}.")

    for column in SEPARATION_COLUMNS:
        quantiles = table.filter(pl.col("covariate") == column)
        largest = quantiles.sort("penalty", descending = True).row(0, named = True)
        edges = ", ".join(f"{r['slice']} [{r['covariate_lo']:.4g}, {r['covariate_hi']:.4g}] n={r['n_pairs']}"
                          for r in quantiles.iter_rows(named = True))
        record.note(f"{column} quartiles (q1 = closest): {edges}. Largest penalty in {largest['slice']} "
                    f"({largest['penalty']:.4f}, rho_real {largest['rho_real']:.3f}).")

    straddles = table.filter((pl.col("penalty_lo") <= 0) & (pl.col("penalty_hi") >= 0))
    for row in straddles.iter_rows(named = True):
        record.note(f"Penalty CI crosses 0 for {row['covariate']} {row['slice']}: "
                    f"[{row['penalty_lo']:.4f}, {row['penalty_hi']:.4f}].")


PAIR_SETTINGS = {"n_boot" : N_BOOT, "bootstrap_seed" : BOOTSTRAP_SEED, "alpha" : ALPHA,
                 "bootstrap_groups" : "(scenario_id, drop_id)", "ours" : OURS, "independent" : OURS_INDEPENDENT,
                 "reference" : PAIR_REFERENCE, "separation_columns" : SEPARATION_COLUMNS, "n_quantiles" : N_QUANTILES,
                 "quantile_edges" : "from the test pairs, fixed across bootstrap resamples",
                 "n_rho_sims" : N_RHO_SIMS, "rho_sim_seed" : BOOTSTRAP_SEED + 1}

def run_pair_dependence(full_classifier, train_tags, test_tags, inf_df, y_val, models) -> pl.DataFrame:
    models_with_independent = pair_models(models)
    table = pair_dependence(full_classifier, inf_df, y_val, models_with_independent, SEPARATION_COLUMNS,
                            ours = OURS, independent = OURS_INDEPENDENT, reference = PAIR_REFERENCE,
                            n_quantiles = N_QUANTILES, n_boot = N_BOOT, alpha = ALPHA, seed = BOOTSTRAP_SEED,
                            n_sims = N_RHO_SIMS)
    print(table)

    record = TestRecord("detection", "pair_dependence", settings = PAIR_SETTINGS)
    record_spec(record, full_classifier, train_tags, test_tags, inf_df, y_val, models)
    record.add_fact("derived_models", {OURS_INDEPENDENT : f"pair joint of '{OURS}' rebuilt as p_a * p_b from its own "
                                                          "marginals (independent_pairs), non mutual predictions unchanged"})
    record_pair_dependence(record, table, list(models_with_independent))
    record_pair_notes(record, table)
    print(f"saved test record {record.save()}")
    return table


#=====================================Feature ablation=====================================#
# Table II : the full classifier against retrains with one feature group left out of both its models, and against
# "snr channel only" (the SNR / channel block, no geometry or neighbour features), which measures what the full
# feature picture adds over a link quality abstraction. The constant stays in as the BSS reference, so the ablations
# can be read against Table I; deltas are against the full classifier
ABLATION_REFERENCE = "full classifier"
ABLATION_KEYS = [("non_mutual", "brier"), ("mutual", "brier"), ("pooled", "brier"), ("pooled", "auroc"),
                 ("mutual", "brier_joint")]

def load_ablations() -> dict:
    missing = [name for name, path in ABLATION_MODEL_PATHS.items() if not Path(path).exists()]
    if missing:
        commands = "; ".join(f"uv run python -m scripts.train --only detection --cache-dir {EXTREME_CACHE_PATH} "
                             f"--out {Path(ABLATION_MODEL_PATHS[name]).parent} {ABLATION_RECIPES[name]}" for name in missing)
        raise SystemExit(f"missing ablation models {missing}, train them with: {commands}")
    return {name : FullClassifier.load(path) for name, path in ABLATION_MODEL_PATHS.items()}


def ablation_table(scores : pl.DataFrame, deltas : pl.DataFrame) -> pl.DataFrame:
    "One row per model: the ABLATION_KEYS values, and their delta against the full classifier (0 for itself)"
    rows = []
    for name in scores["model"].unique(maintain_order = True):
        row = {"model" : name}
        for branch, metric in ABLATION_KEYS:
            cell = scores.filter((pl.col("model") == name) & (pl.col("branch") == branch) & (pl.col("metric") == metric))
            row[f"{metric}_{branch}"] = cell["value"][0]
            delta = deltas.filter((pl.col("model") == name) & (pl.col("branch") == branch) & (pl.col("metric") == metric))
            row[f"delta_{metric}_{branch}"] = delta["delta"][0] if len(delta) else (0.0 if name == ABLATION_REFERENCE else None)
        rows.append(row)
    return pl.DataFrame(rows)


def record_deltas(record : TestRecord, deltas : pl.DataFrame):
    record.add_table("deltas", deltas)
    for row in deltas.iter_rows(named = True):
        keys = {"model" : row["model"], "branch" : row["branch"]}
        record.add_scalar(f"delta_{row['metric']}", row["delta"], **keys)
        record.add_scalar(f"delta_{row['metric']}_lo", row["lo"], **keys)
        record.add_scalar(f"delta_{row['metric']}_hi", row["hi"], **keys)


def record_ablation_notes(record : TestRecord, ablations : dict, deltas : pl.DataFrame):
    "Computed facts for the analysis, not judgements"
    for name, model in ablations.items():
        kept = model.indep_feature_names()
        change = (f"keeps only {', '.join(kept)}" if len(kept) < len(model.drop_features)
                  else f"drops {', '.join(model.drop_features)}")
        record.note(f"'{name}' ({ABLATION_RECIPES[name]}) {change} in the independent model, and the matching _a / _b "
                    f"and shared columns in the pair model: {len(kept)} independent and "
                    f"{len(model.pair_feature_names())} pair features left.")
    record.note(f"Deltas are metric(model) - metric({ABLATION_REFERENCE}): positive is worse for Brier, better for AUROC.")
    straddles = deltas.filter((pl.col("lo") <= 0) & (pl.col("hi") >= 0))
    for row in straddles.iter_rows(named = True):
        record.note(f"delta {row['metric']} CI crosses 0 for {row['model']} on {row['branch']}: "
                    f"[{row['lo']:.4f}, {row['hi']:.4f}].")


ABLATION_SETTINGS = {"n_bins" : N_BINS, "n_boot" : N_BOOT, "bootstrap_seed" : BOOTSTRAP_SEED, "alpha" : ALPHA,
                     "bss_reference" : REFERENCE, "delta_reference" : ABLATION_REFERENCE,
                     "bootstrap_groups" : "(scenario_id, drop_id)", "keys" : [list(k) for k in ABLATION_KEYS],
                     "recipes" : ABLATION_RECIPES, "feature_groups" : FEATURE_GROUPS}

def run_ablation(full_classifier, train_tags, test_tags, inf_df, y_val, models) -> pl.DataFrame:
    ablations = load_ablations()
    compared = {"constant" : models["constant"], ABLATION_REFERENCE : models["full classifier"],
                **{name : model.predict_proba(inf_df) for name, model in ablations.items()}}

    scores = score_models(full_classifier, inf_df, y_val, compared, n_bins = N_BINS, n_boot = N_BOOT,
                          seed = BOOTSTRAP_SEED, ref = REFERENCE, alpha = ALPHA)
    print_tables(scores)
    deltas = paired_deltas(full_classifier, inf_df, y_val, compared, ref = ABLATION_REFERENCE, keys = ABLATION_KEYS,
                           n_bins = N_BINS, n_boot = N_BOOT, alpha = ALPHA, seed = BOOTSTRAP_SEED)
    print(deltas)

    record = TestRecord("detection", "feature_ablation", settings = ABLATION_SETTINGS)
    record_data_facts(record, full_classifier, train_tags, test_tags, inf_df, y_val, models)
    record.add_model("constant", BranchRateClassifier.load(BRANCH_RATE_PATH), path = BRANCH_RATE_PATH,
                     role = "BSS reference, per branch training rates")
    record.add_model(ABLATION_REFERENCE, full_classifier, path = MODEL_PATH, role = "ours, every feature, delta reference")
    for name, model in ablations.items():
        record.add_model(name, model, path = ABLATION_MODEL_PATHS[name],
                         role = f"ours retrained with scripts/train.py {ABLATION_RECIPES[name]}",
                         independent_features = model.indep_feature_names())

    record_scores(record, scores)
    record_deltas(record, deltas)
    table = ablation_table(scores, deltas)
    record.add_table("table_2", table)
    record_ablation_notes(record, ablations, deltas)
    print(f"saved test record {record.save()}")
    return table


# Loose CSVs from before test records; the paper table needs both the Brier and ECE results
def write_csvs(tables : dict):
    Path(OUT_PATH).mkdir(parents = True, exist_ok = True)
    if "brier" in tables:
        tables["brier"].write_csv(f"{OUT_PATH}/brier_scores.csv")
    if "ece" in tables:
        tables["ece"].write_csv(f"{OUT_PATH}/ece_null.csv")
    if "c2st" in tables:
        tables["c2st"].write_csv(f"{OUT_PATH}/c2st.csv")
    if "brier" in tables and "ece" in tables:
        detection_table(tables["brier"], tables["ece"]).write_csv(f"{OUT_PATH}/detection_table.csv")


#=====================================Main=====================================#
# Control flow:
#   1. rebuild the held out test split and load the full classifier
#   2. get every model's (indep_preds, pair_preds) on the test rows: constant (per branch rates), mlp (B4), full classifier
#   3. brier : score every model per branch with scene bootstrap CIs and an MC null Brier, save the test record
#   4. ece : ECE per branch against its MC null, save the test record
#   5. c2st : real vs simulated discriminator per model against its simulated vs simulated null, save the test record
#   6. write the loose CSVs for whichever of steps 3 - 5 ran
#   7. combined : steps 3 - 5 again into one record, with the max filled MLP in place of the mean imputed one
#   8. extreme : steps 3 - 5 into one record on the extreme fill cache, with every model trained on it
#   9. pairs : joint Brier of Ours, Ours made independent, the MLP and the constant, per separation quartile
#  10. ablation : Ours against its retrains without a feature group, with paired deltas
# --tests picks which of steps 3 - 5 and 7 - 10 run (default 3 - 5)
def main(options):
    train_tags, test_tags, inf_df, y_val = load_test_split()
    full_classifier = FullClassifier.load(MODEL_PATH)

    models = cached_models(full_classifier, inf_df)

    tables = {}
    if "brier" in options.tests:
        tables["brier"] = run_brier(full_classifier, train_tags, test_tags, inf_df, y_val, models)
    if "ece" in options.tests:
        tables["ece"] = run_ece(full_classifier, train_tags, test_tags, inf_df, y_val, models)
    if "c2st" in options.tests:
        tables["c2st"] = run_c2st(full_classifier, train_tags, test_tags, inf_df, y_val, models)

    write_csvs(tables)

    if "combined" in options.tests:
        run_combined()

    if "extreme" in options.tests:
        run_extreme()

    if "pairs" in options.tests:
        run_pair_dependence(full_classifier, train_tags, test_tags, inf_df, y_val, models)

    if "ablation" in options.tests:
        run_ablation(full_classifier, train_tags, test_tags, inf_df, y_val, models)


def parse_options():
    parser = argparse.ArgumentParser(description = "Detection evaluation test records: Brier, ECE MC null, C2ST, "
                                                   "pair dependence and feature ablation")
    parser.add_argument("--tests", nargs = "+", choices = TESTS, default = DEFAULT_TESTS,
                        help = "which tests to run (default brier ece c2st)")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_options())
