from src.data.load import load_pos, group_split
from src.components.position import FullPositionModel
from src.evaluation.baselines.position_classes import ERROR_COL
from src.evaluation.suites.positional_tests import MODEL_PATH, cached_models
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

# 3D position error CDF on the held out test set : ISAC ground truth vs pooled draws from each model
# Annotated with the number of test elements (targets) and drops (scenario_id, drop_id groups)

N_DRAWS = 50
PERCENTILES = [50, 67, 90, 95, 99]
OUT_PATH = "results/position"

# Truth in neutral ink, models in fixed categorical order (blue, orange, aqua)
STYLES = {
    "ISAC (truth)"   : dict(color = "#0b0b0b", lw = 2.0, ls = "-"),
    "position model" : dict(color = "#2a78d6", lw = 2.0, ls = "-"),
    "quantile regressor" : dict(color = "#eb6834", lw = 2.0, ls = "--"),
    "climatology"    : dict(color = "#1baf7a", lw = 2.0, ls = ":"),
}

def ecdf(x):
    x = np.sort(np.asarray(x).ravel())
    return x, np.arange(1, len(x) + 1) / len(x)

# ---- Setup : same held out group split as training ----
tags, labels, features = load_pos()
[X, X_val, y, y_val, t, t_val] = group_split(tags, labels, features, return_tags = True)

y_train = y[ERROR_COL].to_numpy()
y_true = y_val[ERROR_COL].to_numpy()

n_elements = len(t_val)
n_drops = t_val.select(["scenario_id", "drop_id"]).unique().height
n_scenarios = t_val["scenario_id"].n_unique()
print(f"Held out test set : {n_elements} elements, {n_drops} drops, {n_scenarios} scenarios")

rng = np.random.default_rng(seed = 42)
pos_model = FullPositionModel.load(MODEL_PATH)
models = cached_models(pos_model, X_val, y_train, N_DRAWS, rng)

# cached_models labels the quantile GBM "direct (B2)", relabel for the figures
RENAME = {"direct (B2)" : "quantile regressor"}
curves = {"ISAC (truth)" : y_true, **{RENAME.get(name, name) : draws.ravel() for name, draws in models.items()}}

# ---- Percentile table ----
table = pl.DataFrame([
    {"model" : name, **{f"p{p}" : float(np.percentile(v, p)) for p in PERCENTILES}, "n_samples" : len(v)}
    for name, v in curves.items()
])
print(table)

# ---- Plot ----
# Linear x axis, clipped at the largest 99.9th percentile so the far tail doesn't squash the bulk
X_MAX = max(np.percentile(v, 99.9) for v in curves.values())
SUBTITLE = (f"N = {n_elements:,} elements · {n_drops:,} drops · {n_scenarios} scenarios"
            f"  (models: {N_DRAWS} draws per element)")

def plot_cdf(names):
    fig, ax = plt.subplots(figsize = (7, 4.5))
    for name in names:
        xs, ps = ecdf(curves[name])
        ax.plot(xs, ps, label = name, **STYLES[name])

    ax.set_xlim(0, X_MAX)
    ax.set_ylim(0, 1)
    ax.set_xlabel("3D position error (m)")
    ax.set_ylabel("CDF")
    ax.set_title("3D position error CDF, held out test set", loc = "left", pad = 20)
    ax.text(0.0, 1.015, SUBTITLE, transform = ax.transAxes, fontsize = 9, color = "#52514e", va = "bottom")
    ax.grid(True, color = "#e4e3df", lw = 0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon = False, loc = "lower right")
    fig.tight_layout()
    return fig

# Raw ECDF points behind a figure, long format : one row per plotted point
def cdf_frame(names):
    frames = []
    for name in names:
        xs, ps = ecdf(curves[name])
        frames.append(pl.DataFrame({"model" : name, "error_3d_m" : xs, "cdf" : ps}))
    return pl.concat(frames)

FIGURES = {
    "cdf_3d_error_model" : ["ISAC (truth)", "position model"],
    "cdf_3d_error_all"   : list(STYLES),
}
figs = {name : plot_cdf(names) for name, names in FIGURES.items()}

# ---- Save ----
Path(OUT_PATH).mkdir(parents = True, exist_ok = True)
for name, fig in figs.items():
    fig.savefig(f"{OUT_PATH}/{name}.png", dpi = 200)
    fig.savefig(f"{OUT_PATH}/{name}.pdf")
    cdf_frame(FIGURES[name]).write_csv(f"{OUT_PATH}/{name}.csv")
table.write_csv(f"{OUT_PATH}/cdf_percentiles.csv")
plt.show()
