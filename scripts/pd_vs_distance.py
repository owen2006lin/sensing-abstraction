from src.data.load import load_class, group_split, load_raw, KEYS
from src.components.detection import FullClassifier
from src.evaluation.suites.detection_tests import MODEL_PATH, cached_models, marginal_preds
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

# Probability of detection vs 3D distance between targets on the held out test set (same axis as the 5G NR-AD Pd plot)
# x : 3D distance from each target to its nearest neighbour in the same drop (nearest_neighbor_xyz_distance_m, raw target.csv)
# Single target drops have no neighbour, so they're excluded. Models still predict on the full test frame
# (the pair model needs every target in the drop), the subset is only taken for binning
# ISAC : empirical detection rate per distance bin (Wilson 95% CI), models : mean predicted marginal P(detected) per bin

BIN_WIDTH = 20      # m
MIN_COUNT = 30      # bins with fewer targets are dropped
Z = 1.96
OUT_PATH = "results/detection"

# Truth in neutral ink, models in fixed categorical order (blue, orange, aqua)
STYLES = {
    "ISAC (truth)"    : dict(color = "#0b0b0b", lw = 2.0, ls = "-", marker = "o", ms = 4),
    "full classifier" : dict(color = "#2a78d6", lw = 2.0, ls = "-"),
    "MLP"             : dict(color = "#eb6834", lw = 2.0, ls = "--"),
    "constant rate"   : dict(color = "#1baf7a", lw = 2.0, ls = ":"),
}
RENAME = {"mlp" : "MLP"}

def wilson(k, n, z = Z):
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half

# ---- Setup : same held out group split as training ----
tags, labels, features = load_class()
[X, X_val, y, y_val, t, t_val] = group_split(tags, labels, features, return_tags = True)

train_df = pl.concat([X, y, t], how = "horizontal")
inf_df = pl.concat([X_val, t_val], how = "horizontal")
y_true = y_val.to_numpy().ravel()

# Nearest neighbour 3D distance, joined on the test tags (left join keeps t_val row order)
(target,) = load_raw(names = ["target"])
dist = (t_val
            .join(target.select(KEYS + ["nearest_neighbor_xyz_distance_m"]), on = KEYS, how = "left", maintain_order = "left")
            ["nearest_neighbor_xyz_distance_m"].to_numpy())
multi = ~np.isnan(dist)
print(f"Held out test set : {len(t_val)} elements, {multi.sum()} with a neighbour ({(~multi).sum()} single target excluded)")

t_multi = t_val.filter(pl.Series(multi))
n_elements = len(t_multi)
n_drops = t_multi.select(["scenario_id", "drop_id"]).unique().height
n_scenarios = t_multi["scenario_id"].n_unique()
print(f"Multi target subset : {n_elements} elements, {n_drops} drops, {n_scenarios} scenarios, Pd = {y_true[multi].mean():.3f}")

full_classifier = FullClassifier.load(MODEL_PATH)
models = cached_models(full_classifier, train_df, inf_df)

# Per target marginal P(detected), on the same rows as y_true
preds = {RENAME.get(name, name) : marginal_preds(full_classifier, inf_df, *p)[multi] for name, p in models.items()}
y_true, dist, t_bin = y_true[multi], dist[multi], t_multi

# ---- Binned Pd ----
lo, hi = np.percentile(dist, [0.5, 99.5])
edges = np.arange(np.floor(lo / BIN_WIDTH) * BIN_WIDTH, np.ceil(hi / BIN_WIDTH) * BIN_WIDTH + BIN_WIDTH, BIN_WIDTH)
idx = np.digitize(dist, edges) - 1

rows = []
for b in range(len(edges) - 1):
    mask = idx == b
    n = int(mask.sum())
    if n < MIN_COUNT:
        continue
    k = int(y_true[mask].sum())
    ci_lo, ci_hi = wilson(k, n)
    rows.append({
        "bin_lo" : edges[b], "bin_hi" : edges[b + 1], "dist_mean" : float(dist[mask].mean()), "n" : n,
        "n_drops" : t_bin.filter(pl.Series(mask)).select(["scenario_id", "drop_id"]).unique().height,
        "ISAC (truth)" : k / n, "ci_lo" : ci_lo, "ci_hi" : ci_hi,
        **{name : float(p[mask].mean()) for name, p in preds.items()},
    })
table = pl.DataFrame(rows)
with pl.Config(tbl_cols = -1, tbl_rows = -1):
    print(table)

# ---- Plot : Pd on top, targets per bin underneath ----
SUBTITLE = f"Multi target drops : N = {n_elements:,} elements · {n_drops:,} drops · {n_scenarios} scenarios  ({BIN_WIDTH} m bins, 95% Wilson CI)"
x = table["dist_mean"].to_numpy()
y_min = min(table.select(list(STYLES) + ["ci_lo"]).min().row(0))
Y_LO = np.floor((y_min - 0.02) * 20) / 20

def plot_pd(names):
    fig, (ax, ax_n) = plt.subplots(2, 1, figsize = (7, 5.2), sharex = True, height_ratios = [4, 1])

    ax.fill_between(x, table["ci_lo"], table["ci_hi"], color = "#0b0b0b", alpha = 0.12, lw = 0, label = "ISAC 95% CI")
    for name in names:
        ax.plot(x, table[name], label = name, **STYLES[name])

    ax.set_ylim(Y_LO, 1.0)
    ax.set_ylabel("Probability of detection")
    ax.set_title("Probability of detection vs 3D distance between targets, held out test set", loc = "left", pad = 20)
    ax.text(0.0, 1.015, SUBTITLE, transform = ax.transAxes, fontsize = 9, color = "#52514e", va = "bottom")
    ax.legend(frameon = False, loc = "lower right")

    ax_n.bar(table["bin_lo"], table["n"], width = BIN_WIDTH - 2, align = "edge", color = "#a8a7a2")
    ax_n.set_ylabel("targets", fontsize = 9)
    ax_n.set_xlabel("3D distance between targets (m)")
    ax_n.set_xlim(table["bin_lo"].min(), table["bin_hi"].max())

    for a in (ax, ax_n):
        a.grid(True, axis = "y", color = "#e4e3df", lw = 0.8)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    ax.grid(True, axis = "x", color = "#e4e3df", lw = 0.8)
    fig.tight_layout()
    return fig

figs = {
    "pd_vs_distance_model" : plot_pd(["ISAC (truth)", "full classifier"]),
    "pd_vs_distance_all"   : plot_pd(list(STYLES)),
}

# ---- Save ----
Path(OUT_PATH).mkdir(parents = True, exist_ok = True)
for name, fig in figs.items():
    fig.savefig(f"{OUT_PATH}/{name}.png", dpi = 200)
    fig.savefig(f"{OUT_PATH}/{name}.pdf")
table.write_csv(f"{OUT_PATH}/pd_vs_distance.csv")
plt.show()
