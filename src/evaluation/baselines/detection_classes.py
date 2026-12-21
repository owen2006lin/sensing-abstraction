from src.components.base import Component, describe_part
from src.data.features import IndepFeature
from src.data.load import split_pairs, FEATURE_COLS, SHARED_FEATURES
from src.feature_building.feature_selector import indep_mutual_split, process_pair_features
import numpy as np
import polars as pl
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# Measurement space errors the baselines sample for detected points (columns from load_pos())
ERROR_COLS = ["range_error_m", "rx_azimuth_error_deg", "rx_elevation_error_deg"]

#====================================Constant : per branch training rates (paper baseline)=======================#
# Ignores features. Non mutual targets get the training detection rate of non mutual targets; mutual pairs get the
# training frequencies of the 4 pair outcomes (0 neither, 1 only b, 2 only a, 3 both), so the pair joint keeps the
# training correlation. This is the "Constant" column of the paper's Table I.
# train_df : features + "detected" + tags (scenario_id, drop_id, target_id), the same frame FullClassifier.fit takes

class BranchRateClassifier(Component):
    def __init__(self, rate = None, pair_freqs = None, match_cols = None):
        self.rate = rate
        self.pair_freqs = pair_freqs
        self.match_cols = match_cols

    def describe(self):
        return {"settings" : {"match_cols" : self.match_cols},
                "fitted" : {"non_mutual_rate" : self.rate, "pair_freqs" : self.pair_freqs}}

    def fit(self, train_df, match_cols):
        self.match_cols = list(match_cols)
        _, non_mutual = indep_mutual_split(train_df, self.match_cols)
        self.rate = float(non_mutual["detected"].mean())

        pairs = process_pair_features(train_df, self.match_cols)
        _, pair_labels, _ = split_pairs(pairs, FEATURE_COLS + SHARED_FEATURES)
        counts = np.bincount(pair_labels["score"].to_numpy(), minlength = 4)
        self.pair_freqs = (counts / counts.sum()).tolist()
        return self

    # Same (indep_preds, pair_preds) format as FullClassifier.predict_proba
    def branch_preds(self, n_indep : int, n_pairs : int):
        return np.full(n_indep, self.rate), np.tile(np.asarray(self.pair_freqs), (n_pairs, 1))

    # Per target P(detected) for rows already split into branches : mutual rows get the pair marginal p2 + p3 (= p1 + p3)
    def predict_proba(self, X, mutual = None):
        mutual = np.zeros(len(X), dtype = bool) if mutual is None else np.asarray(mutual)
        freqs = np.asarray(self.pair_freqs)
        return np.where(mutual, freqs[2] + freqs[3], self.rate)

    # X : probs from predict_proba. Pairs are sampled jointly by FullClassifier.sample from branch_preds instead
    def sample(self, X, rng):
        X = np.asarray(X)
        return pl.DataFrame({"detected" : rng.uniform(size = X.shape) < X})



#====================================B1 : Constant Rate + Gaussian Error=======================#
# One detection rate for every point, errors drawn from a single multivariate gaussian fit on detected points
# y : DataFrame with "detected" and optionally error columns (null where missed)

class ConstantClassifier(Component):
    def __init__(self, rate = None, mean = None, cov = None, error_cols = None):
        self.rate = rate
        self.mean = mean
        self.cov = cov
        self.error_cols = error_cols if error_cols is not None else []

    def describe(self):
        return {"settings" : {"error_cols" : self.error_cols,
                              "sampling" : "Bernoulli(rate), errors ~ multivariate normal(mean, cov) of detected rows"},
                "fitted" : {"rate" : self.rate, "mean" : self.mean}}

    def fit(self, X, y, X_val = None, y_val = None, params = None, callbacks = None):
        self.rate = y["detected"].mean()

        self.error_cols = [c for c in y.columns if c != "detected"]
        if self.error_cols:
            errors = y.filter(pl.col("detected") == 1).select(self.error_cols).drop_nulls().to_numpy()
            self.mean = errors.mean(axis = 0)
            self.cov = np.cov(errors, rowvar = False)
        return self

    def predict_proba(self, X):
        return np.full(len(X), self.rate)

    def sample(self, X, rng, features = None):
        X = np.asarray(X)
        detected = rng.uniform(size = X.shape) < X
        df = pl.DataFrame({"detected" : detected})

        if self.error_cols:
            errors = rng.multivariate_normal(self.mean, self.cov, size = len(X))
            errors[~detected] = np.nan
            df = df.with_columns(pl.DataFrame(errors, schema = self.error_cols).fill_nan(None))
        return df



#====================================B4 : MLP Classifier=======================#
# sklearn MLP on IndepFeature columns with a sigmoid head for P(detected), no error model
# y : DataFrame with "detected" (any error columns are ignored)

MLP_PARAMS = {
    "hidden_layer_sizes" : (64, 64),
    "activation" : "tanh",
    "learning_rate_init" : 1e-3,
    "batch_size" : 512,
    "max_iter" : 200,
    "early_stopping" : True,      # holds out validation_fraction of the train rows (random, not grouped)
    "validation_fraction" : 0.1,
    "n_iter_no_change" : 20,
    "random_state" : 42,
}


# Neighbour separations are null when a target has no neighbour (single target drops). By default they are mean
# imputed with a missing indicator; MAX_FILL_COLS instead fills them with their training max ("very far away"),
# which is what the network would see for an isolated target
MAX_FILL_COLS = ["nn_norm_range_sep", "nn_norm_ang_sep"]

class MLP(Component):
    def __init__(self, params = MLP_PARAMS, max_fill_cols = None):
        self.params = params
        self.model = None
        self.feature_names = [f.value for f in IndepFeature]
        self.max_fill_cols = list(max_fill_cols) if max_fill_cols else []
        self.fill_values = {}

    def describe(self):
        settings = {"features" : self.feature_names}
        if getattr(self, "max_fill_cols", None):
            settings["max_fill_cols"] = self.max_fill_cols
        out = {"params" : self.params, "settings" : settings}
        if self.model is not None:
            out["fitted"] = {"pipeline" : describe_part(self.model)}
            if getattr(self, "fill_values", None):
                out["fitted"]["fill_values"] = self.fill_values
        return out

    # Feature matrix; nulls in max_fill_cols replaced by the training max (older pickles have no fill_values)
    def _matrix(self, X):
        X = X.select(self.feature_names)
        fill_values = getattr(self, "fill_values", None) or {}
        if fill_values:
            X = X.with_columns([pl.col(c).fill_null(v) for c, v in fill_values.items()])
        return X.to_numpy().astype(float)

    # X : features DataFrame (needs IndepFeature columns), y : "detected"
    # X_val / y_val unused, sklearn early stopping uses its own split of X
    def fit(self, X, y, X_val = None, y_val = None, params = None, callbacks = None):
        if params is not None:
            self.params = params
        self.fill_values = {c : float(X[c].max()) for c in self.max_fill_cols}

        # standardize, mean impute + missing indicator for any column with nulls left (eg nn_norm_range_sep with no
        # neighbor, unless it is in max_fill_cols)
        self.model = make_pipeline(
            SimpleImputer(add_indicator = True),
            StandardScaler(),
            MLPClassifier(**self.params)
        )
        self.model.fit(self._matrix(X), y["detected"].to_numpy().astype(int))
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(self._matrix(X))[:, 1]

    # X : probs from predict_proba
    def sample(self, X, rng, features = None):
        X = np.asarray(X)
        detected = rng.uniform(size = X.shape) < X
        return pl.DataFrame({"detected" : detected})
