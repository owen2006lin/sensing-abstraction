from src.data.load import load_class, load_pos, group_split, split_pairs, FEATURE_COLS, SHARED_FEATURES
from src.components.detection import FullClassifier, MATCH_COLS
from src.evaluation.baselines.detection_classes import ConstantClassifier, BranchRateClassifier, MLP, ERROR_COLS, MAX_FILL_COLS
from src.evaluation.suites.c2st_classes import C2ST
from src.data.features import IndepFeature
from src.feature_building.feature_selector import indep_mutual_split, process_pair_features
from sklearn.metrics import roc_auc_score
import re
import numpy as np
import polars as pl
import plotly.graph_objects as go


# Extreme fill (the agreed encoding) : feature cache rebuilt with isolated targets' neighbour features at their
# "infinitely far" values (src/feature_building/nn.py), and every model trained on it
EXTREME_CACHE_PATH = "data/feature_cache_extreme/"
EXTREME_MODEL_PATH = "models/extreme/full_classifier.joblib"
EXTREME_BRANCH_RATE_PATH = "src/evaluation/baselines/models/extreme/branch_rate.joblib"
EXTREME_MLP_PATH = "src/evaluation/baselines/models/extreme/MLP.joblib"

# Feature ablations of the full classifier on the extreme fill cache (groups : FEATURE_GROUPS in src/data/features.py),
# each trained by scripts/train.py --only detection --cache-dir data/feature_cache_extreme/ --out <its folder> <recipe>
# snr channel only : the SNR / channel block alone, no geometry and no neighbour features (_a / _b of it for pairs)
ABLATION_MODEL_PATHS = {
    "no snr channel" : "models/extreme/no_snr_channel/full_classifier.joblib",
    "no nn distance" : "models/extreme/no_nn_distance/full_classifier.joblib",
    "snr channel only" : "models/extreme/snr_channel_only/full_classifier.joblib",
}
ABLATION_RECIPES = {
    "no snr channel" : "--drop-features snr_channel",
    "no nn distance" : "--drop-features nn_distance",
    "snr channel only" : "--keep-features snr_channel --indep-metric binary_logloss",   # AUC stopping halts at 28 trees, squeezed probabilities
}

# Null cache (before 2026-12-19) : isolated targets' neighbour features were null (nn.py's fill was overwritten),
# MLPs mean imputed them with a missing flag. Kept so the earlier records stay reproducible (combined_detection)
NULL_CACHE_PATH = "data/feature_cache/"
NULL_MODEL_PATH = "models/full_classifier.joblib"
NULL_BRANCH_RATE_PATH = "src/evaluation/baselines/models/branch_rate.joblib"
NULL_MLP_PATH = "src/evaluation/baselines/models/MLP.joblib"
MLP_MAXFILL_PATH = "src/evaluation/baselines/models/MLP_maxfill.joblib"   # null cache MLP with separations max filled
CONSTANT_PATH = "src/evaluation/baselines/models/constant.joblib"          # B1, one pooled rate (not in cached_models)

# Detection defaults : the extreme fill cache and models. Detection only, the position pipeline keeps CACHE_PATH
DETECTION_CACHE_PATH = EXTREME_CACHE_PATH
MODEL_PATH = EXTREME_MODEL_PATH
BRANCH_RATE_PATH = EXTREME_BRANCH_RATE_PATH       # the paper's "Constant", per branch rates
MLP_PATH = EXTREME_MLP_PATH

tags, labels, features = load_class(path = DETECTION_CACHE_PATH)
[X, X_val, y, y_val, t, t_val] = group_split(tags, labels, features, return_tags = True)

full_classifier = FullClassifier.load(MODEL_PATH)
train_df = pl.concat([X, y, t], how = "horizontal")
inf_df = pl.concat([X_val, t_val], how = "horizontal")
indep_preds, pair_preds = full_classifier.predict_proba(inf_df)
y_val = y_val.to_numpy().ravel()


# (1) Expected calibration error (equal mass bins, same as indep_calibration_tests)

def ece(preds, labels, n_bins):
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    n = len(preds)

    order = np.argsort(preds)
    preds_sorted = preds[order]
    labels_sorted = labels[order]

    bin_edges = np.round(np.linspace(0, n, n_bins + 1)).astype(int)

    total_error = 0.0
    for i in range(n_bins):
        start, end = bin_edges[i], bin_edges[i + 1]
        if start == end:
            continue

        avg_confidence = preds_sorted[start:end].mean()
        avg_accuracy = labels_sorted[start:end].mean()
        bin_weight = (end - start) / n

        total_error += bin_weight * abs(avg_confidence - avg_accuracy)

    return total_error


# (2) Per target marginal P(detected)
# The pair model outputs a joint over 4 classes, so collapse it into P(a), P(b) using the same
# class -> target mapping as PairClassifier.sample(). Then reuse reassemble() so the probabilities
# land on the same rows as the sampled detections (and the ground truth in inf_df)

def marginal_preds(model : FullClassifier, X, indep_preds, pair_preds):
    pair_preds = np.asarray(pair_preds)
    pair_marginals = pl.DataFrame({
        "a_detected" : pair_preds[:, 2] + pair_preds[:, 3],
        "b_detected" : pair_preds[:, 1] + pair_preds[:, 3]
    })
    indep_marginals = pl.DataFrame({"detected" : np.asarray(indep_preds)})

    df = model.reassemble(X, indep_marginals, pair_marginals)
    return df["detected"].to_numpy()


# (3) Monte Carlo null test
# Assume the model is the true data generating process. Draw synthetic labels with sample() and compute
# the ECE of the model against its own samples. Any nonzero ECE here is purely finite sample noise
# p value = fraction of null ECEs at least as large as the ECE against the real labels

def mc_null_ece(model : FullClassifier, X, labels, indep_preds, pair_preds, n_bins : int, n_sims : int = 1000, seed : int = 42):
    rng = np.random.default_rng(seed = seed)
    preds = marginal_preds(model, X, indep_preds, pair_preds)
    observed = ece(preds, labels, n_bins)

    null_eces = []
    for _ in range(n_sims):
        indep_samples, pair_samples = model.sample(indep_preds, pair_preds, rng)
        sim = model.reassemble(X, indep_samples, pair_samples)
        sim_labels = sim["detected"].cast(pl.Int8).to_numpy()
        null_eces.append(ece(preds, sim_labels, n_bins))

    null_eces = np.array(null_eces)
    # +1 so p is never exactly 0 with a finite number of sims
    p_value = (1 + np.sum(null_eces >= observed)) / (1 + n_sims)

    return observed, null_eces, p_value


def plot_mc_null(observed, null_eces, p_value, n_bins):
    fig = go.Figure()
    fig.add_trace(go.Histogram(x = null_eces, nbinsx = 60, name = "ECE under null", opacity = 0.7))
    fig.add_vline(x = observed, line = dict(color = "firebrick", width = 2, dash = "dash"),
                  annotation_text = f"ISAC labels: {observed:.4f}", annotation_position = "top")
    fig.update_layout(
        title = f"MC Null ECE ({n_bins} bins, {len(null_eces)} sims) : p = {p_value:.4f}",
        xaxis_title = "ECE",
        yaxis_title = "count",
        template = "simple_white"
    )
    return fig

#--------------------------------------------------------------------------------------------------------------------#

# Example usage:
'''
observed, null_eces, p_value = mc_null_ece(full_classifier, inf_df, y_val, indep_preds, pair_preds, n_bins = 15)
plot_mc_null(observed, null_eces, p_value, n_bins = 15)
'''
#--------------------------------------------------------------------------------------------------------------------#



# (4) Branch lookup
# Same trick as marginal_preds: push integer codes through reassemble() instead of probabilities.
# Non mutual rows get -1, mutual rows get 2 * pair_index (target a) or 2 * pair_index + 1 (target b)
# so every row can be traced back to its row in pair_preds

def branch_codes(model : FullClassifier, X, n_indep : int, n_pairs : int):
    indep_codes = pl.DataFrame({"detected" : np.full(n_indep, -1)})
    pair_codes = pl.DataFrame({
        "a_detected" : 2 * np.arange(n_pairs),
        "b_detected" : 2 * np.arange(n_pairs) + 1
    })
    df = model.reassemble(X, indep_codes, pair_codes)
    return df["detected"].to_numpy()


# Bundle everything the metrics need, per point and per pair, along with scene ids for bootstrapping
# scene = (scenario_id, drop_id), same grouping as group_split

def build_eval(model : FullClassifier, X, labels, indep_preds, pair_preds):
    pair_preds = np.asarray(pair_preds)
    labels = np.asarray(labels).astype(int)
    codes = branch_codes(model, X, len(indep_preds), len(pair_preds))
    scene = X.select(pl.struct(["scenario_id", "drop_id"]).hash()).to_series().to_numpy()

    mutual = codes >= 0
    pair_idx = codes[mutual] // 2
    slot = codes[mutual] % 2

    y_a = np.zeros(len(pair_preds), dtype = int)
    y_b = np.zeros(len(pair_preds), dtype = int)
    y_a[pair_idx[slot == 0]] = labels[mutual][slot == 0]
    y_b[pair_idx[slot == 1]] = labels[mutual][slot == 1]

    # same encoding as load_pairs / split_pairs : score = 2a + b
    score = 2 * y_a + y_b
    scene_pair = np.zeros(len(pair_preds), dtype = scene.dtype)
    scene_pair[pair_idx[slot == 0]] = scene[mutual][slot == 0]

    return {
        "p_point" : marginal_preds(model, X, indep_preds, pair_preds),
        "y_point" : labels,
        "mutual" : mutual,
        "scene" : scene,
        "p_pair" : pair_preds,
        "y_pair" : np.eye(4)[score],
        "scene_pair" : scene_pair
    }


# (5) Brier score + Murphy's decomposition

def brier(preds, labels):
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    return np.mean((preds - labels)**2)

# Joint over (neither, only b, only a, both), sum over the 4 outcomes then average over pairs
def brier_multiclass(probs, onehot):
    return np.mean(np.sum((probs - onehot)**2, axis = 1))

# Equal mass bins, same as murphy_decomp in indep_calibration_tests
# rel - res + unc only approximates the brier score since within bin variance is dropped
def murphy_decomp(preds, labels, n_bins):
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    N = len(preds)

    order = np.argsort(preds)
    preds_sorted = preds[order]
    labels_sorted = labels[order]
    o = labels.mean()

    rel = 0
    res = 0
    unc = o * (1 - o)

    # equal mass bins, but tied predictions are forced into the same bin. Otherwise a constant predictor
    # gets split into arbitrary chunks and picks up fake reliability / resolution
    bin_edges = np.round(np.linspace(0, N, n_bins + 1)).astype(int)
    bin_of_pos = np.searchsorted(bin_edges, np.arange(N), side = "right") - 1
    _, first, inverse = np.unique(preds_sorted, return_index = True, return_inverse = True)
    bins = bin_of_pos[first][inverse]

    for i in np.unique(bins):
        mask = bins == i
        n = mask.sum()
        mean_p = preds_sorted[mask].mean()
        prob = labels_sorted[mask].mean()

        rel += n * (mean_p - prob)**2
        res += n * (prob - o)**2

    rel = rel / N
    res = res / N

    return {
        "brier_score" : brier(preds, labels),
        "reliability" : rel,
        "resolution" : res,
        "uncertainty" : unc,
        "reconstructed_brier" : rel - res + unc,  # should ≈ brier_score
    }


# (6) AUROC

def auroc(preds, labels):
    labels = np.asarray(labels)
    # undefined if a resample/bin only has one class
    if labels.min() == labels.max():
        return np.nan
    return roc_auc_score(labels, preds)


#--------------------------------------------------------------------------------------------------------------------#

# Branch metrics : non mutual points, mutual pairs (joint + per point marginals), and everything pooled
BRANCHES = ["non_mutual", "mutual", "pooled"]

def branch_metrics(ev, n_bins, point_idx = None, pair_idx = None):
    if point_idx is None:
        point_idx = np.arange(len(ev["p_point"]))
    if pair_idx is None:
        pair_idx = np.arange(len(ev["p_pair"]))

    p = ev["p_point"][point_idx]
    y = ev["y_point"][point_idx]
    mutual = ev["mutual"][point_idx]
    masks = {"non_mutual" : ~mutual, "mutual" : mutual, "pooled" : np.ones_like(mutual)}

    out = {}
    for branch, mask in masks.items():
        decomp = murphy_decomp(p[mask], y[mask], n_bins)
        out[(branch, "brier")] = decomp["brier_score"]
        out[(branch, "reliability")] = decomp["reliability"]
        out[(branch, "resolution")] = decomp["resolution"]
        out[(branch, "uncertainty")] = decomp["uncertainty"]
        out[(branch, "auroc")] = auroc(p[mask], y[mask])
        # noise floor : expected Brier if the model were the truth, mean p(1 - p)
        out[(branch, "noise_floor")] = np.mean(p[mask] * (1 - p[mask]))

    p_pair = ev["p_pair"][pair_idx]
    out[("mutual", "brier_joint")] = brier_multiclass(p_pair, ev["y_pair"][pair_idx])
    out[("mutual", "noise_floor_joint")] = np.mean(1 - (p_pair**2).sum(axis = 1))
    return out


# Bootstrap by scene : resample whole scenes with replacement, since points within a scene are correlated
# Same seed + same scenes for every model, so resample i picks the same scenes for every model (paired, used for BSS)
def scene_bootstrap(ev, n_bins, n_boot : int = 1000, alpha : float = 0.05, seed : int = 42, return_boots : bool = False):
    rng = np.random.default_rng(seed = seed)
    scenes = np.unique(ev["scene"])
    rows_by_scene = {s : np.flatnonzero(ev["scene"] == s) for s in scenes}
    pairs_by_scene = {s : np.flatnonzero(ev["scene_pair"] == s) for s in scenes}

    boots = []
    for _ in range(n_boot):
        chosen = rng.choice(scenes, size = len(scenes), replace = True)
        point_idx = np.concatenate([rows_by_scene[s] for s in chosen])
        pair_idx = np.concatenate([pairs_by_scene[s] for s in chosen])
        boots.append(branch_metrics(ev, n_bins, point_idx, pair_idx))

    keys = boots[0].keys()
    ci = {}
    for k in keys:
        vals = np.array([b[k] for b in boots])
        ci[k] = (np.nanquantile(vals, alpha / 2), np.nanquantile(vals, 1 - alpha / 2))
    if return_boots:
        return ci, boots
    return ci


# Constant rate baseline : per branch training detection rate for points, training class frequencies for pairs
def constant_preds(train_df, indep_preds, pair_preds):
    _, non_mutual = indep_mutual_split(train_df, MATCH_COLS)
    rate = non_mutual["detected"].mean()

    pairs = process_pair_features(train_df, MATCH_COLS)
    _, pair_labels, _ = split_pairs(pairs, FEATURE_COLS + SHARED_FEATURES)
    freqs = np.bincount(pair_labels["score"].to_numpy(), minlength = 4) / len(pair_labels)

    return np.full(len(indep_preds), rate), np.tile(freqs, (len(pair_preds), 1))


# models : {name : (indep_preds, pair_preds)}, so any extra baselines just need to output the same format
# ref : optional reference model for the Brier skill score, BSS = 1 - BS_model / BS_ref, per branch and for the pair joint
SKILL_KEYS = [("non_mutual", "brier"), ("mutual", "brier"), ("pooled", "brier"), ("mutual", "brier_joint")]

def score_models(model : FullClassifier, X, labels, models : dict, n_bins : int = 15, n_boot : int = 1000, seed : int = 42,
                 ref : str = None, alpha : float = 0.05):
    rows = []
    if ref is not None:
        ref_ev = build_eval(model, X, labels, *models[ref])
        ref_point = branch_metrics(ref_ev, n_bins)
        _, ref_boots = scene_bootstrap(ref_ev, n_bins, n_boot, alpha, seed, return_boots = True)

    for name, (i_preds, p_preds) in models.items():
        ev = build_eval(model, X, labels, i_preds, p_preds)
        point = branch_metrics(ev, n_bins)
        ci, boots = scene_bootstrap(ev, n_bins, n_boot, alpha, seed, return_boots = True)

        for (branch, metric), val in point.items():
            lo, hi = ci[(branch, metric)]
            rows.append({"model" : name, "branch" : branch, "metric" : metric, "value" : val, "lo" : lo, "hi" : hi})

        if ref is None:
            continue
        # paired resamples, so the CI reflects the model vs ref difference and not each model's own scene noise
        for (branch, metric) in SKILL_KEYS:
            skill = np.array([1 - b[(branch, metric)] / r[(branch, metric)] for b, r in zip(boots, ref_boots)])
            rows.append({
                "model" : name,
                "branch" : branch,
                "metric" : metric.replace("brier", "bss"),
                "value" : 1 - point[(branch, metric)] / ref_point[(branch, metric)],
                "lo" : np.nanquantile(skill, alpha / 2),
                "hi" : np.nanquantile(skill, 1 - alpha / 2)
            })

    return pl.DataFrame(rows)


# Wide table, one per metric : rows = models, columns = branches, cells = "value [lo, hi]"
def print_tables(scores : pl.DataFrame):
    scores = scores.with_columns(
        pl.format("{} [{}, {}]",
                  pl.col("value").round(4), pl.col("lo").round(4), pl.col("hi").round(4)).alias("cell")
    )
    for metric in scores["metric"].unique(maintain_order = True):
        table = (scores
                    .filter(pl.col("metric") == metric)
                    .pivot(on = "branch", index = "model", values = "cell"))
        print(f"\n{metric}")
        print(table)


# (7) Appendix : AUROC and Brier per bin of a covariate (pooled per point marginals)
SLICE_FEATURES = ["bistatic_range_m", "az_off_boresight"]

def slice_metrics(model : FullClassifier, X, labels, models : dict, feature : str, n_bins : int = 8):
    col = X[feature].to_numpy()
    valid = ~np.isnan(col)
    order = np.argsort(col[valid])
    chunks = np.array_split(np.flatnonzero(valid)[order], n_bins)

    rows = []
    for name, (i_preds, p_preds) in models.items():
        ev = build_eval(model, X, labels, i_preds, p_preds)
        for idx in chunks:
            p, y = ev["p_point"][idx], ev["y_point"][idx]
            rows.append({
                "model" : name,
                "f_mid" : col[idx].mean(),
                "n" : len(idx),
                "brier" : brier(p, y),
                "auroc" : auroc(p, y)
            })
    return pl.DataFrame(rows)


def plot_slices(slices : pl.DataFrame, feature : str):
    figs = {}
    for metric in ["auroc", "brier"]:
        fig = go.Figure()
        for name in slices["model"].unique(maintain_order = True):
            s = slices.filter(pl.col("model") == name)
            fig.add_trace(go.Scatter(x = s["f_mid"], y = s[metric], mode = "lines+markers", name = name))

        fig.update_layout(
            title = f"{metric} vs {feature}",
            xaxis_title = feature,
            yaxis_title = metric,
            template = "simple_white"
        )
        figs[metric] = fig
    return figs

#--------------------------------------------------------------------------------------------------------------------#

# (8) Baselines B1 (ConstantClassifier) and B4 (MLP) from src.evaluation.baselines.detection_classes
# Both output a per point P(detected) with no pair coupling, so convert them into the FullClassifier
# (indep_preds, pair_preds) format with the pair joint = product of marginals (independence)

def to_branch_preds(model : FullClassifier, X, point_preds, n_indep : int, n_pairs : int):
    point_preds = np.asarray(point_preds)
    codes = branch_codes(model, X, n_indep, n_pairs)
    mutual = codes >= 0
    pair_idx = codes[mutual] // 2
    slot = codes[mutual] % 2

    p_a = np.zeros(n_pairs)
    p_b = np.zeros(n_pairs)
    p_a[pair_idx[slot == 0]] = point_preds[mutual][slot == 0]
    p_b[pair_idx[slot == 1]] = point_preds[mutual][slot == 1]
    return point_preds[~mutual], product_of_marginals(p_a, p_b)


# 4 class joint of two independent targets, same encoding as split_pairs : 0 neither, 1 only b, 2 only a, 3 both
def product_of_marginals(p_a, p_b):
    p_a, p_b = np.asarray(p_a), np.asarray(p_b)
    return np.stack([(1 - p_a) * (1 - p_b), (1 - p_a) * p_b, p_a * (1 - p_b), p_a * p_b], axis = 1)


# A pair joint rebuilt as the product of its own marginals : same per target P(detected), correlation removed
def independent_pairs(pair_preds):
    pair_preds = np.asarray(pair_preds)
    return product_of_marginals(pair_preds[:, 2] + pair_preds[:, 3], pair_preds[:, 1] + pair_preds[:, 3])


# Baselines also learn the error distribution, so attach the load_pos() errors to the detection labels (null if missed)
def baseline_labels(labels, tags, error_cols = ERROR_COLS):
    pos_tags, pos_labels, _ = load_pos()
    errors = pl.concat([pos_tags, pos_labels.select(error_cols)], how = "horizontal")

    return (pl.concat([labels, tags], how = "horizontal")
              .join(errors, on = ["scenario_id", "drop_id", "target_id"], how = "left", maintain_order = "left")
              .select(["detected", *error_cols]))

#--------------------------------------------------------------------------------------------------------------------#

# (9) C2ST : classifier two sample test
# Real rows = (features, ISAC detected), synthetic rows = (same features, detected sampled from the model)
# nn_detected = the mutual partner's detected (null for non mutual points) so the discriminator can also catch
# a wrong joint, eg B4 / B1 treating mutual pairs as independent
# Null : train the same C2ST on two independent synthetic draws, AUC under "model is the truth"

C2ST_FEATURES = [f.value for f in IndepFeature]

# Row index of each point's mutual partner (-1 if non mutual), using the branch_codes lookup
def partner_index(model : FullClassifier, X, n_indep : int, n_pairs : int):
    codes = branch_codes(model, X, n_indep, n_pairs)
    mutual = np.flatnonzero(codes >= 0)

    row_of_code = np.zeros(2 * n_pairs, dtype = int)
    row_of_code[codes[mutual]] = mutual

    partner = np.full(len(codes), -1)
    partner[mutual] = row_of_code[codes[mutual] ^ 1]   # 2i <-> 2i + 1
    return partner


def c2st_frame(X, detected, partner, feature_cols = C2ST_FEATURES):
    detected = np.asarray(detected).astype(float)
    nn_detected = np.where(partner >= 0, detected[partner], np.nan)
    return X.select(feature_cols).with_columns(
        pl.Series("detected", detected),
        pl.Series("nn_detected", nn_detected).fill_nan(None)
    )


def sample_detected(model : FullClassifier, X, indep_preds, pair_preds, rng):
    indep_samples, pair_samples = model.sample(indep_preds, pair_preds, rng)
    sim = model.reassemble(X, indep_samples, pair_samples)
    return sim["detected"].cast(pl.Int8).to_numpy()


def run_c2st(model : FullClassifier, X, labels, indep_preds, pair_preds, n_null : int = 20, n_folds : int = 5, seed : int = 42):
    rng = np.random.default_rng(seed = seed)
    partner = partner_index(model, X, len(indep_preds), len(pair_preds))
    groups = X.select(pl.struct(["scenario_id", "drop_id"]).hash()).to_series().to_numpy()

    real = c2st_frame(X, labels, partner)
    synth = c2st_frame(X, sample_detected(model, X, indep_preds, pair_preds, rng), partner)
    c2st = C2ST(n_folds = n_folds).fit(real, synth, groups)

    null_aucs = []
    for _ in range(n_null):
        synth_a = c2st_frame(X, sample_detected(model, X, indep_preds, pair_preds, rng), partner)
        synth_b = c2st_frame(X, sample_detected(model, X, indep_preds, pair_preds, rng), partner)
        null_aucs.append(C2ST(n_folds = n_folds).fit(synth_a, synth_b, groups).auc)

    null_aucs = np.array(null_aucs)
    # +1 so p is never exactly 0 with a finite number of sims
    p_value = (1 + np.sum(null_aucs >= c2st.auc)) / (1 + n_null)
    return c2st, null_aucs, p_value


# models : {name : (indep_preds, pair_preds)}, same format as score_models
def c2st_models(model : FullClassifier, X, labels, models : dict, n_null : int = 20, n_folds : int = 5, seed : int = 42):
    rows = []
    results = {}
    for name, (i_preds, p_preds) in models.items():
        c2st, null_aucs, p_value = run_c2st(model, X, labels, i_preds, p_preds, n_null, n_folds, seed)
        results[name] = (c2st, null_aucs, p_value)
        print(f"C2ST {name} : auc {c2st.auc:.4f}, null mean {null_aucs.mean():.4f}, p = {p_value:.4f}")
        rows.append({
            "model" : name,
            "auc" : c2st.auc,
            "acc" : c2st.acc,
            "null_mean" : null_aucs.mean(),
            "null_95" : np.quantile(null_aucs, 0.95),
            "p_value" : p_value
        })
    return pl.DataFrame(rows), results


def plot_c2st_null(c2st : C2ST, null_aucs, p_value, name : str):
    fig = go.Figure()
    fig.add_trace(go.Histogram(x = null_aucs, nbinsx = 30, name = "AUC under null", opacity = 0.7))
    fig.add_vline(x = c2st.auc, line = dict(color = "firebrick", width = 2, dash = "dash"),
                  annotation_text = f"real vs {name}: {c2st.auc:.4f}", annotation_position = "top")
    fig.update_layout(
        title = f"C2ST {name} ({len(null_aucs)} null sims) : p = {p_value:.4f}",
        xaxis_title = "out of fold AUC",
        yaxis_title = "count",
        template = "simple_white"
    )
    return fig

# Which features the discriminator leans on, eg detected / nn_detected interactions point at the joint
def plot_c2st_importance(c2st : C2ST, name : str, top_k : int = 15):
    imp = c2st.importance.head(top_k)
    fig = go.Figure(data = [go.Bar(x = imp["gain"], y = imp["feature"], orientation = "h")])
    fig.update_layout(
        title = f"C2ST {name} feature importance (gain)",
        xaxis_title = "gain",
        yaxis = dict(autorange = "reversed"),
        template = "simple_white"
    )
    return fig

#--------------------------------------------------------------------------------------------------------------------#

# (10) MC null ECE per branch
# Same test as mc_null_ece, but every branch is scored on the same simulated label sets

def mc_null_ece_branches(model : FullClassifier, X, labels, indep_preds, pair_preds, n_bins : int, n_sims : int = 1000, seed : int = 42):
    rng = np.random.default_rng(seed = seed)
    ev = build_eval(model, X, labels, indep_preds, pair_preds)
    p, y, mutual = ev["p_point"], ev["y_point"], ev["mutual"]
    masks = {"non_mutual" : ~mutual, "mutual" : mutual, "pooled" : np.ones_like(mutual)}

    observed = {branch : ece(p[mask], y[mask], n_bins) for branch, mask in masks.items()}
    null_eces = {branch : [] for branch in masks}
    for _ in range(n_sims):
        sim_labels = sample_detected(model, X, indep_preds, pair_preds, rng)
        for branch, mask in masks.items():
            null_eces[branch].append(ece(p[mask], sim_labels[mask], n_bins))

    results = {}
    for branch in masks:
        null = np.array(null_eces[branch])
        # +1 so p is never exactly 0 with a finite number of sims
        p_value = (1 + np.sum(null >= observed[branch])) / (1 + n_sims)
        results[branch] = (observed[branch], null, p_value)
    return results


# models : {name : (indep_preds, pair_preds)}, same format as score_models
def ece_models(model : FullClassifier, X, labels, models : dict, n_bins : int = 15, n_sims : int = 1000, seed : int = 42):
    results = {}
    rows = []
    for name, (i_preds, p_preds) in models.items():
        results[name] = mc_null_ece_branches(model, X, labels, i_preds, p_preds, n_bins, n_sims, seed)

        for branch, (observed, null, p_value) in results[name].items():
            rows.append({
                "model" : name,
                "branch" : branch,
                "ece" : observed,
                "null_mean" : null.mean(),
                "null_95" : np.quantile(null, 0.95),
                "p_value" : p_value
            })
        print(f"MC null ECE {name} : pooled ece {results[name]['pooled'][0]:.4f}, p = {results[name]['pooled'][2]:.4f}")
    return pl.DataFrame(rows), results


# (10b) MC null Brier per branch
# Same idea as the MC null ECE: treat the model as the truth, draw label sets from its own samplers and score the
# model's fixed probabilities against each draw. The null mean is the noise floor, mean p(1 - p) (1 - sum p^2 for the joint)
# Two sided : a Brier above the null means the model is sharper than the outcomes allow (overconfident),
# below means the outcomes are more predictable than the model says (underconfident). Floor 2 / (n_sims + 1)

def two_sided_p(null, observed):
    n = len(null)
    upper = (1 + np.sum(null >= observed)) / (1 + n)
    lower = (1 + np.sum(null <= observed)) / (1 + n)
    return min(1.0, 2 * min(upper, lower))


def mc_null_brier_branches(model : FullClassifier, X, labels, indep_preds, pair_preds, n_sims : int = 1000, seed : int = 42):
    rng = np.random.default_rng(seed = seed)
    ev = build_eval(model, X, labels, indep_preds, pair_preds)
    p, mutual, p_pair = ev["p_point"], ev["mutual"], ev["p_pair"]
    masks = {"non_mutual" : ~mutual, "mutual" : mutual, "pooled" : np.ones_like(mutual)}

    # keys : (branch, metric), per target marginals on every branch plus the 4 class joint on mutual pairs
    observed = {(branch, "brier") : brier(p[mask], ev["y_point"][mask]) for branch, mask in masks.items()}
    observed[("mutual", "brier_joint")] = brier_multiclass(p_pair, ev["y_pair"])
    null = {key : [] for key in observed}

    for _ in range(n_sims):
        indep_samples, pair_samples = model.sample(indep_preds, pair_preds, rng)
        sim_labels = model.reassemble(X, indep_samples, pair_samples)["detected"].cast(pl.Int8).to_numpy()
        for branch, mask in masks.items():
            null[(branch, "brier")].append(brier(p[mask], sim_labels[mask]))

        # pair_samples is in pair order, same as p_pair. Same encoding as split_pairs : score = 2a + b
        score = 2 * pair_samples["a_detected"].cast(pl.Int8).to_numpy() + pair_samples["b_detected"].cast(pl.Int8).to_numpy()
        null[("mutual", "brier_joint")].append(brier_multiclass(p_pair, np.eye(4)[score]))

    return {key : (observed[key], np.array(null[key]), two_sided_p(np.array(null[key]), observed[key])) for key in observed}


# models : {name : (indep_preds, pair_preds)}, same format as score_models
# One row per (model, branch, metric) : observed Brier, null summary, excess = observed - null mean, z, two sided p
def brier_null_models(model : FullClassifier, X, labels, models : dict, n_sims : int = 1000, seed : int = 42):
    rows = []
    for name, (i_preds, p_preds) in models.items():
        results = mc_null_brier_branches(model, X, labels, i_preds, p_preds, n_sims, seed)
        for (branch, metric), (observed, null, p_value) in results.items():
            rows.append({
                "model" : name,
                "branch" : branch,
                "metric" : metric,
                "observed" : observed,
                "null_mean" : null.mean(),
                "null_sd" : null.std(ddof = 1),
                "null_lo" : np.quantile(null, 0.025),
                "null_hi" : np.quantile(null, 0.975),
                "excess" : observed - null.mean(),
                "z" : (observed - null.mean()) / null.std(ddof = 1),
                "p_value" : p_value
            })
        print(f"MC null Brier {name} : done ({n_sims} sims)")
    return pl.DataFrame(rows)


# (11) Cached models : the full classifier and baselines in (indep_preds, pair_preds) format, no refitting
# constant : B1, one training detection rate for every point, pairs as product of marginals (independence)
# mlp : B4, per point P(detected), pairs as product of marginals (independence)

def cached_models(model : FullClassifier, X, constant_path : str = BRANCH_RATE_PATH, mlp_path : str = MLP_PATH):
    indep_preds, pair_preds = model.predict_proba(X)
    n_indep, n_pairs = len(indep_preds), len(pair_preds)
    constant = BranchRateClassifier.load(constant_path)
    mlp = MLP.load(mlp_path)

    return {
        "constant" : constant.branch_preds(n_indep, n_pairs),
        "mlp" : to_branch_preds(model, X, mlp.predict_proba(X), n_indep, n_pairs),
        "full classifier" : (indep_preds, pair_preds)
    }


# (12) Paper table : one row per (model, branch), point estimates only (CIs stay in the long scores frame)

TABLE_COLS = ["model", "branch", "brier", "noise_floor", "bss", "ece", "ece_null_p",
              "brier_joint", "noise_floor_joint", "bss_joint", "auroc"]

def detection_table(scores : pl.DataFrame, ece_table : pl.DataFrame):
    wide = scores.pivot(on = "metric", index = ["model", "branch"], values = "value")
    ece_wide = ece_table.select(["model", "branch", "ece", pl.col("p_value").alias("ece_null_p")])
    return wide.join(ece_wide, on = ["model", "branch"], how = "left").select(TABLE_COLS)

#--------------------------------------------------------------------------------------------------------------------#

# (13) Pair dependence : how much of the joint Brier on mutual pairs comes from modelling their correlation
# Compares pair joints that share the same marginals but differ in coupling (e.g. Ours against Ours with the joint
# rebuilt by independent_pairs), overall and per quantile of a pair covariate (the neighbour separation)

# One value per mutual pair, in pair_preds order : the covariate of the pair's target a (shared features such as
# nn_norm_range_sep are the same for both targets, and process_pair_features takes them from a as well)
def pair_covariate(model : FullClassifier, X, n_indep : int, n_pairs : int, column : str):
    codes = branch_codes(model, X, n_indep, n_pairs)
    values = X[column].to_numpy()
    slot_a = (codes >= 0) & (codes % 2 == 0)
    out = np.full(n_pairs, np.nan)
    out[codes[slot_a] // 2] = values[slot_a]
    return out


# Model name -> column name part, "full classifier (independent pairs)" -> "full_classifier_independent_pairs"
def column_key(name : str) -> str:
    return re.sub(r"\W+", "_", name).strip("_")


# Pearson correlation of the two targets' detections (phi coefficient), nan when either side never varies
def detection_correlation(y_a, y_b):
    y_a, y_b = np.asarray(y_a, dtype = float), np.asarray(y_b, dtype = float)
    if len(y_a) < 2 or y_a.std() == 0 or y_b.std() == 0:
        return np.nan
    return float(np.corrcoef(y_a, y_b)[0, 1])


# Per pair correlation a 4 class joint implies, (p11 - pa pb) / sqrt(pa (1 - pa) pb (1 - pb))
def implied_correlation(pair_preds):
    pair_preds = np.asarray(pair_preds)
    p_a = pair_preds[:, 2] + pair_preds[:, 3]
    p_b = pair_preds[:, 1] + pair_preds[:, 3]
    spread = np.sqrt(p_a * (1 - p_a) * p_b * (1 - p_b))
    return np.where(spread > 0, (pair_preds[:, 3] - p_a * p_b) / np.where(spread > 0, spread, 1), np.nan)


# n_sims outcome draws per pair from a 4 class joint, (n_sims, n_pairs) class indices (0 neither, 1 only b, 2 only a, 3 both)
def sample_pair_outcomes(pair_preds, n_sims : int, rng):
    cumulative = np.cumsum(np.asarray(pair_preds), axis = 1)
    uniforms = rng.uniform(size = (n_sims, len(cumulative), 1))
    return np.minimum((uniforms > cumulative[None, :, :]).sum(axis = 2), 3)


# Quantile bin of each pair (0 = smallest covariate), edges from the evaluated pairs themselves
def quantile_bins(values, n_quantiles : int):
    edges = np.quantile(values, np.linspace(0, 1, n_quantiles + 1))
    return np.clip(np.searchsorted(edges, values, side = "right") - 1, 0, n_quantiles - 1), edges


def slice_summary(squared_errors : dict, y_a, y_b, pairs, ours : str, independent : str, reference : str):
    "Joint Brier per model, penalty, reference gap and real detection correlation on one set of pair indices"
    joint = {name : float(errors[pairs].mean()) for name, errors in squared_errors.items()}
    return {
        **{f"brier_joint_{column_key(name)}" : value for name, value in joint.items()},
        "penalty" : joint[independent] - joint[ours],
        "reference_gap" : joint[reference] - joint[ours],
        "rho_real" : detection_correlation(y_a[pairs], y_b[pairs]),
    }


# models : {name : (indep_preds, pair_preds)}, only the pair joints are used, all on the same pairs
# ours / independent : the coupled joint and the same marginals made independent, penalty = BS(independent) - BS(ours)
# reference : the model the penalty is compared against, reference_gap = BS(reference) - BS(ours)
# Scene bootstrap as in scene_bootstrap (whole scenes, default_rng(seed)), quantile edges fixed from the full test set
# rho_real pools pairs with different marginals, so it mixes within pair coupling with between pair heterogeneity.
# rho_sim_<model> is the same pooled statistic on labels drawn from that model's joint (mean over n_sims draws,
# default_rng(seed + 1)), so rho_real can be compared like for like with ours and with independent
def pair_dependence(model : FullClassifier, X, labels, models : dict, covariates : list[str], ours : str,
                    independent : str, reference : str, n_quantiles : int = 4, n_boot : int = 1000,
                    alpha : float = 0.05, seed : int = 42, n_sims : int = 200):
    indep_preds, pair_preds = models[ours]
    ev = build_eval(model, X, labels, indep_preds, pair_preds)
    score = ev["y_pair"].argmax(axis = 1)
    y_a, y_b = score // 2, score % 2
    squared_errors = {name : np.sum((np.asarray(p_preds) - ev["y_pair"])**2, axis = 1)
                      for name, (_, p_preds) in models.items()}
    implied = implied_correlation(pair_preds)

    # slices : ("all", "all") plus (covariate, quantile) for every covariate
    all_pairs = np.ones(len(score), dtype = bool)
    slices = {("all", "all") : (all_pairs, np.nan, np.nan)}
    for column in covariates:
        values = pair_covariate(model, X, len(indep_preds), len(pair_preds), column)
        bins, edges = quantile_bins(values, n_quantiles)
        for q in range(n_quantiles):
            slices[(column, f"q{q + 1}")] = (bins == q, edges[q], edges[q + 1])

    observed = {key : slice_summary(squared_errors, y_a, y_b, np.flatnonzero(mask), ours, independent, reference)
                for key, (mask, _, _) in slices.items()}

    sim_rng = np.random.default_rng(seed = seed + 1)
    simulated_rho = {}
    for name in [ours, independent]:
        outcomes = sample_pair_outcomes(models[name][1], n_sims, sim_rng)
        for key, (mask, _, _) in slices.items():
            draws = [detection_correlation(draw[mask] // 2, draw[mask] % 2) for draw in outcomes]
            simulated_rho[(name, key)] = float(np.nanmean(draws))

    rng = np.random.default_rng(seed = seed)
    scenes = np.unique(ev["scene"])
    pairs_by_scene = {s : np.flatnonzero(ev["scene_pair"] == s) for s in scenes}
    boots = {key : [] for key in slices}
    for _ in range(n_boot):
        chosen = np.concatenate([pairs_by_scene[s] for s in rng.choice(scenes, size = len(scenes), replace = True)])
        for key, (mask, _, _) in slices.items():
            picked = chosen[mask[chosen]]
            boots[key].append(slice_summary(squared_errors, y_a, y_b, picked, ours, independent, reference))

    rows = []
    for (column, slice_name), (mask, lower, upper) in slices.items():
        row = {"covariate" : column, "slice" : slice_name, "covariate_lo" : lower, "covariate_hi" : upper,
               "n_pairs" : int(mask.sum()), "rho_implied_mean" : float(np.nanmean(implied[mask])),
               **{f"rho_sim_{column_key(name)}" : simulated_rho[(name, (column, slice_name))]
                  for name in [ours, independent]}}
        for metric, value in observed[(column, slice_name)].items():
            draws = np.array([b[metric] for b in boots[(column, slice_name)]], dtype = float)
            row[metric] = value
            row[f"{metric}_lo"] = np.nanquantile(draws, alpha / 2)
            row[f"{metric}_hi"] = np.nanquantile(draws, 1 - alpha / 2)
        rows.append(row)
    return pl.DataFrame(rows)


#--------------------------------------------------------------------------------------------------------------------#

# (14) Paired differences against one reference model, for ablations : metric(model) - metric(ref) per branch with a
# paired scene bootstrap CI (same seed, so resample i picks the same scenes for every model, as in score_models)
def paired_deltas(model : FullClassifier, X, labels, models : dict, ref : str, keys : list[tuple[str, str]],
                  n_bins : int = 15, n_boot : int = 1000, alpha : float = 0.05, seed : int = 42):
    ref_ev = build_eval(model, X, labels, *models[ref])
    ref_point = branch_metrics(ref_ev, n_bins)
    _, ref_boots = scene_bootstrap(ref_ev, n_bins, n_boot, alpha, seed, return_boots = True)

    rows = []
    for name, (i_preds, p_preds) in models.items():
        if name == ref:
            continue
        ev = build_eval(model, X, labels, i_preds, p_preds)
        point = branch_metrics(ev, n_bins)
        _, boots = scene_bootstrap(ev, n_bins, n_boot, alpha, seed, return_boots = True)
        for (branch, metric) in keys:
            draws = np.array([b[(branch, metric)] - r[(branch, metric)] for b, r in zip(boots, ref_boots)])
            rows.append({"model" : name, "reference" : ref, "branch" : branch, "metric" : metric,
                         "delta" : point[(branch, metric)] - ref_point[(branch, metric)],
                         "lo" : np.nanquantile(draws, alpha / 2), "hi" : np.nanquantile(draws, 1 - alpha / 2)})
    return pl.DataFrame(rows)

#--------------------------------------------------------------------------------------------------------------------#

# Example usage (only when run directly, so importing this module doesn't refit / overwrite the cached baselines):
# Fit the constant (per branch rates) and B4 on one feature cache, with the same recipe as below : baseline labels,
# then an inner group split of the train side, fit on its first part
def fit_detection_baselines(cache_path : str, branch_rate_path : str, mlp_path : str):
    from pathlib import Path
    cache_tags, cache_labels, cache_features = load_class(path = cache_path)
    [X_train, _, y_train, _, t_train, _] = group_split(cache_tags, cache_labels, cache_features, return_tags = True)
    y_base = baseline_labels(y_train, t_train)
    [X_b4, X_b4_val, y_b4, y_b4_val, t_b4, _] = group_split(t_train, y_base, X_train, return_tags = True)

    Path(mlp_path).parent.mkdir(parents = True, exist_ok = True)
    mlp = MLP().fit(X_b4, y_b4, X_b4_val, y_b4_val)
    mlp.save(mlp_path)
    inner_fit_df = pl.concat([X_b4, y_b4.select("detected"), t_b4], how = "horizontal")
    constant = BranchRateClassifier().fit(inner_fit_df, MATCH_COLS)
    constant.save(branch_rate_path)
    return constant, mlp, len(X_b4)


if __name__ == "__main__":
    # Example usage:

    # ---- Setup : fit baselines B1, B4 and collect every model in (indep_preds, pair_preds) format ----
    y_base = baseline_labels(y, t)
    b1 = ConstantClassifier().fit(X, y_base)
    b1.save(CONSTANT_PATH)

    # inner group split of the train set for early stopping, so the eval set stays held out
    [X_b4, X_b4_val, y_b4, y_b4_val, t_b4, t_b4_val] = group_split(t, y_base, X, return_tags = True)
    b4 = MLP().fit(X_b4, y_b4, X_b4_val, y_b4_val)
    b4.save(MLP_PATH)

    # same recipe, but nn_norm_range_sep / nn_norm_ang_sep nulls (no neighbour) filled with their max over these rows
    MLP(max_fill_cols = MAX_FILL_COLS).fit(X_b4, y_b4, X_b4_val, y_b4_val).save(MLP_MAXFILL_PATH)

    # the paper's Constant : per branch training rates, fit on the same inner split rows as B4
    inner_fit_df = pl.concat([X_b4, y_b4.select("detected"), t_b4], how = "horizontal")
    BranchRateClassifier().fit(inner_fit_df, MATCH_COLS).save(BRANCH_RATE_PATH)

    b1_indep_preds, b1_pair_preds = to_branch_preds(full_classifier, inf_df, b1.predict_proba(inf_df), len(indep_preds), len(pair_preds))
    b4_indep_preds, b4_pair_preds = to_branch_preds(full_classifier, inf_df, b4.predict_proba(inf_df), len(indep_preds), len(pair_preds))

    models = {
        "constant rate" : constant_preds(train_df, indep_preds, pair_preds),
        "B1" : (b1_indep_preds, b1_pair_preds),
        "B4" : (b4_indep_preds, b4_pair_preds),
        "full classifier" : (indep_preds, pair_preds)
    }

    # ---- (5), (6) Brier + Murphy decomposition, AUROC, per branch with scene bootstrap CIs ----
    scores = score_models(full_classifier, inf_df, y_val, models, n_bins = 15, n_boot = 1000)
    print_tables(scores)

    # ---- (3) MC null ECE ----
    # MC null ECE for the baselines. full_classifier is only used for its samplers + reassemble(), which are generic
    # bernoulli / categorical draws, so sampling the independent joint is the same as B1 / B4 .sample()
    for name in ["B1", "B4", "full classifier"]:
        observed, null_eces, p_value = mc_null_ece(full_classifier, inf_df, y_val, *models[name], n_bins = 15)
        plot_mc_null(observed, null_eces, p_value, n_bins = 15)

    # ---- (7) Appendix : AUROC / Brier sliced by range and angle ----

    for feature in SLICE_FEATURES:
        slices = slice_metrics(full_classifier, inf_df, y_val, models, feature, n_bins = 8)
        plot_slices(slices, feature)


    # ---- (9) C2ST : real vs synthetic discriminator, null from synthetic vs synthetic ----
    '''
    c2st_table, c2st_results = c2st_models(full_classifier, inf_df, y_val, models, n_null = 20)
    print(c2st_table)
    for name, (c2st, null_aucs, p_value) in c2st_results.items():
        plot_c2st_null(c2st, null_aucs, p_value, name)
        plot_c2st_importance(c2st, name)
    '''
        #--------------------------------------------------------------------------------------------------------------------#


