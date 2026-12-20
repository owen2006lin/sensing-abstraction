from src.data.load import load_class, group_split
from src.components.detection import FullClassifier
from src.evaluation.suites.detection_tests import (
    MODEL_PATH, cached_models, score_models, print_tables, ece_models, plot_mc_null,
    c2st_models, plot_c2st_null, plot_c2st_importance, detection_table
)
from pathlib import Path
import polars as pl

N_BINS = 15
N_BOOT = 1000
N_SIMS = 1000
N_NULL = 99     # p floor = 1 / (N_NULL + 1)
OUT_PATH = "results/detection"

# ---- Setup : held out group split and cached models ----
tags, labels, features = load_class()
[X, X_val, y, y_val, t, t_val] = group_split(tags, labels, features, return_tags = True)

train_df = pl.concat([X, y, t], how = "horizontal")
inf_df = pl.concat([X_val, t_val], how = "horizontal")
y_val = y_val.to_numpy().ravel()

full_classifier = FullClassifier.load(MODEL_PATH)
models = cached_models(full_classifier, train_df, inf_df)

# ---- Brier + Murphy decomposition, AUROC, noise floor, BSS vs constant rate, per branch with scene bootstrap CIs ----
scores = score_models(full_classifier, inf_df, y_val, models, n_bins = N_BINS, n_boot = N_BOOT, ref = "constant rate")
print_tables(scores)

# ---- MC null ECE per branch ----
ece_table, ece_results = ece_models(full_classifier, inf_df, y_val, models, n_bins = N_BINS, n_sims = N_SIMS)
print(ece_table)
for name, results in ece_results.items():
    plot_mc_null(*results["pooled"], n_bins = N_BINS).show()

# ---- C2ST : real vs synthetic discriminator, null from synthetic vs synthetic ----
c2st_table, c2st_results = c2st_models(full_classifier, inf_df, y_val, models, n_null = N_NULL)
print(c2st_table)
for name, (c2st, null_aucs, p_value) in c2st_results.items():
    plot_c2st_null(c2st, null_aucs, p_value, name).show()
    plot_c2st_importance(c2st, name).show()

# ---- Save ----
Path(OUT_PATH).mkdir(parents = True, exist_ok = True)
detection_table(scores, ece_table).write_csv(f"{OUT_PATH}/detection_table.csv")
scores.write_csv(f"{OUT_PATH}/brier_scores.csv")
ece_table.write_csv(f"{OUT_PATH}/ece_null.csv")
c2st_table.write_csv(f"{OUT_PATH}/c2st.csv")
