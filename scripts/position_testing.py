from src.data.load import load_pos, group_split
from src.components.position import FullPositionModel
from src.evaluation.baselines.position_classes import ERROR_COL
from src.evaluation.suites.error_metrics import scene_ids, score_models, print_table, plot_marginals, slice_metrics, plot_slices
from src.evaluation.suites.positional_tests import (
    MODEL_PATH, SLICE_FEATURES, cached_models, c2st_models, plot_c2st_null, plot_c2st_importance, position_table
)
from pathlib import Path
import numpy as np

N_NULL = 99         # C2ST p floor = 1 / (N_NULL + 1)
N_DRAWS = 199       # >= 2 * N_NULL + 1 so the C2ST null pairs come from the same draws, W1 null p floor = 1 / (N_DRAWS + 1)
N_BOOT = 1000
OUT_PATH = "results/position"

# ---- Setup : held out group split and cached models ----
tags, labels, features = load_pos()
[X, X_val, y, y_val, t, t_val] = group_split(tags, labels, features, return_tags = True)

y_train = y[ERROR_COL].to_numpy()
y_true = y_val[ERROR_COL].to_numpy()
scene = scene_ids(t_val)
rng = np.random.default_rng(seed = 42)

pos_model = FullPositionModel.load(MODEL_PATH)
models = cached_models(pos_model, X_val, y_train, N_DRAWS, rng)

# ---- Pooled W1, MC null p, CRPS + CRPSS vs climatology, scene bootstrap CIs ----
scores = score_models(y_true, scene, models, crps = True, ref = "climatology", n_boot = N_BOOT)
print_table(scores, "3D position error (m)")
plot_marginals(y_true, models, "3D position error marginal", "3D error (m)").show()

# ---- W1 / CRPS sliced by geometry and neighbor separation ----
slices = {feature : slice_metrics(X_val, y_true, models, feature, n_bins = 8, crps = True) for feature in SLICE_FEATURES}
for feature, s in slices.items():
    for fig in plot_slices(s, feature, "3D error").values():
        fig.show()

# ---- C2ST : real vs synthetic discriminator ----
c2st_table, c2st_results = c2st_models(X_val, y_true, scene, models, n_null = N_NULL)
print(c2st_table)
for name, (c2st, null_aucs, p_value) in c2st_results.items():
    plot_c2st_null(c2st, null_aucs, p_value, name).show()
    plot_c2st_importance(c2st, name).show()

# ---- Save ----
Path(OUT_PATH).mkdir(parents = True, exist_ok = True)
position_table(scores, c2st_table).write_csv(f"{OUT_PATH}/position_table.csv")
scores.write_csv(f"{OUT_PATH}/scores.csv")
c2st_table.write_csv(f"{OUT_PATH}/c2st.csv")
for feature, s in slices.items():
    s.write_csv(f"{OUT_PATH}/slices_{feature}.csv")
