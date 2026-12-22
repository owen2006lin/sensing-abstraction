"""
Where every trained model lives: scripts/train.py writes these files, and the evaluation scripts load them.

A plain constants module (no imports, no side effects), so train.py can use it without importing the evaluation
suites, which load their data and models at import time.

Every model here is trained on the extreme fill cache (src/data/load.py CACHE_PATH): isolated targets' neighbour
features take their "infinitely far" values (src/feature_building/nn.py).
"""

# Production models: the abstraction itself
DETECTION_MODEL_PATH = "models/extreme/full_classifier.joblib"    # FullClassifier (independent + pair model)
POSITION_MODEL_PATH = "models/position_model.joblib"              # FullPositionModel (range + angle model)

# Baselines the evaluation compares against
MLP_PATH = "src/evaluation/baselines/models/extreme/MLP.joblib"                 # B4, per target P(detected)
BRANCH_RATE_PATH = "src/evaluation/baselines/models/extreme/branch_rate.joblib" # the paper's "Constant"
QUANTILE_PATH = "src/evaluation/baselines/models/quantile.joblib"               # B2, quantile GBM on 3D error

# Feature ablations of the detection model (groups: FEATURE_GROUPS in src/data/features.py). Each recipe is the
# scripts/train.py flags that train it; scripts/train.py --only ablations trains all of them
# snr channel only: the SNR / channel block alone, no geometry and no neighbour features (_a / _b of it for pairs).
# Its independent model stops on binary_logloss: AUC stopping halts at 28 trees with squeezed probabilities
ABLATION_MODEL_PATHS = {
    "no snr channel" : "models/extreme/no_snr_channel/full_classifier.joblib",
    "no nn distance" : "models/extreme/no_nn_distance/full_classifier.joblib",
    "snr channel only" : "models/extreme/snr_channel_only/full_classifier.joblib",
}
ABLATION_RECIPES = {
    "no snr channel" : "--drop-features snr_channel",
    "no nn distance" : "--drop-features nn_distance",
    "snr channel only" : "--keep-features snr_channel --indep-metric binary_logloss",
}
