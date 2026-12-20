from abc import ABC, abstractmethod
import joblib


# ---- describe() support : settings a model was built / trained with, reported in test records ----
# Shape of every describe() : any of
#   "params"   : hyperparameters passed to the underlying learner
#   "settings" : module constants / choices that change behaviour
#   "fitted"   : small facts about the fitted state (best iteration, features used, rows per region, ...)
#   "parts"    : {name : describe_part(sub_model)} for composite models
# Read with getattr(..., default) so models pickled before an attribute existed still describe themselves.

def class_name(obj) -> str:
    return f"{type(obj).__module__}.{type(obj).__qualname__}"


def describe_part(obj):
    "Describe a sub model: a Component / anything with describe(), a LightGBM Booster, or an sklearn estimator"
    if obj is None:
        return None
    out = {"class" : class_name(obj)}
    if hasattr(obj, "describe") and callable(obj.describe):
        out.update(obj.describe())
    elif hasattr(obj, "best_iteration") and hasattr(obj, "num_trees"):      # lgb.Booster (fitted)
        out["params"] = dict(obj.params)
        out["fitted"] = {"best_iteration" : obj.best_iteration, "num_trees" : obj.num_trees(),
                         "features" : obj.feature_name()}
    elif hasattr(obj, "steps"):                                             # sklearn Pipeline
        out["steps"] = {name : describe_part(step) for name, step in obj.steps}
    elif hasattr(obj, "get_params"):                                        # sklearn estimator / LGBMClassifier
        out["params"] = obj.get_params(deep = False)
        fitted = {k : getattr(obj, k) for k in ("coef_", "intercept_", "classes_", "n_features_in_") if hasattr(obj, k)}
        if fitted:
            out["fitted"] = fitted
    return out


def describe_callback(cb) -> dict:
    "LightGBM callbacks (early stopping, log evaluation) by type and their settings"
    keys = ("stopping_rounds", "first_metric_only", "min_delta", "period")
    return {"type" : type(cb).__name__.strip("_"), **{k : getattr(cb, k) for k in keys if hasattr(cb, k)}}


class Component(ABC):
    @abstractmethod
    def fit(self, X, y, X_val = None, y_val = None, params = None, callbacks = None):
        "Train on features X and labels y. Optional validation sets and parameters"

    @abstractmethod
    def predict_proba(self,X):
        "Return class probabilities, eg P(slip = 0, 1, 2) -> [0.5, 0.25, 0.25]"

    @abstractmethod
    def sample(self, X, rng):
        "Draw a random outcome using probs X"

    def describe(self) -> dict:
        "Settings this component was built / trained with (see the shape above). Override to add settings / parts"
        params = getattr(self, "params", None)
        return {"params" : params} if params is not None else {}

    def save(self, path):
        joblib.dump(self, path)

    @classmethod
    def load(cls, path):
        obj = joblib.load(path)
        assert isinstance(obj, cls)
        return obj
