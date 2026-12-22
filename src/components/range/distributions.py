from src.components.base import Component, describe_part
from src.data.load import load_pos, group_split
from src.components.range.jitter import jitter
from sklearn.linear_model import LinearRegression
import numpy as np
import polars as pl


REGION_NAMES = ["bulk", "sideband+", "sideband-", "far+", "far-", "near"]   # index = label 0..5
MASK_MAX_RANGE = 110       # BulkModel drops rows below this bistatic range ...
MASK_MAX_ERROR = 0.03      # ... whose |range error| is below this


def label_regime(errors):
    e = pl.col("range_error_m")
    labels = (
        errors.select("range_error_m")
        .with_columns(
            pl.when(e.is_between(-0.52, 0.82)).then(0)
            .when(e.is_between(1.40, 1.85)).then(1)
            .when(e.is_between(-2.25, -1.55)).then(2)
            .when(e > 1.85).then(3)
            .when(e < -2.25).then(4)
            .otherwise(5)
            .cast(pl.Int32)
            .alias("region")
        )
        .with_columns(pl.col("region").replace_strict(list(range(6)), REGION_NAMES).alias("region_txt"))
    )
    return labels

tags, labels, features = load_pos()
labels = label_regime(labels)
[X, X_val, y, y_val, t, t_val] = group_split(tags, labels, features, return_tags=True)



def sample_bulk_single(model, bistatic_range, distribution, rng):
    slope = model.coef_
    intercept = model.intercept_

    sampled_residual = rng.choice(distribution)

    p = intercept + slope*bistatic_range + sampled_residual 
    return p


class BulkModel(Component):
    def __init__ (self):
        self.model = LinearRegression()

    def describe(self):
        dist = getattr(self, "distribution", None)
        out = {"settings" : {"regression" : describe_part(self.model), "feature" : "bistatic_range_m",
                             "train_mask" : {"drop_below_range_m" : MASK_MAX_RANGE, "and_abs_error_below_m" : MASK_MAX_ERROR},
                             "sampling" : "linear prediction + resampled residual"}}
        if dist is not None:
            out["fitted"] = {"n_residuals" : dist.height}
        return out

    def fit(self, X, y):
        # Fit the model
        X = X.select("bistatic_range_m")
        y = y["range_error_m"]

        #some weird mask that interferes with training
        mask = ~((X[:, 0] < MASK_MAX_RANGE) & (np.abs(y) < MASK_MAX_ERROR))
        X = X.filter(mask)
        y = y.filter(mask)

        self.model.fit(X, y)

        # Build residual distribution
        preds = self.model.predict(X)
        residuals = y - preds
        self.distribution = residuals.alias("residual").to_frame()
        return self

    def predict_proba(self):
        print("No probabilities to predict")
        return
    
    def sample(self, X, rng):
        distribution = self.distribution
        outputs = X.with_columns(
            pl.col("bistatic_range_m")
                .map_elements(lambda r: float(np.ravel(sample_bulk_single(self.model, r, distribution, rng))[0]),
                            return_dtype=pl.Float64)
                .alias("sampled_error")
            ).select("sampled_error")
        
        return outputs

    
# far+ errors are resampled within quintiles of nn_norm_range_sep. Isolated targets (null separation) are given the
# largest separation in the far+ training pool, both when fitting and when sampling, so they land in the top quintile.
# The breaks are fixed at fit time and reused when sampling, so a target's quintile is assigned the same way as the
# pool's. Breaks are data points (nearest interpolation), deduplicated, and below the max, so no quintile is empty.
FAR_PLUS_QUANTILES = (0.2, 0.4, 0.6, 0.8)

def far_plus_breaks(separation : pl.Series) -> np.ndarray:
    breaks = np.unique([separation.quantile(p, interpolation = "nearest") for p in FAR_PLUS_QUANTILES])
    return breaks[breaks < separation.max()]


def far_plus_quintile(separation, breaks) -> np.ndarray:
    "1 + the number of breaks strictly below each separation: bins are (b[i-1], b[i]]"
    return 1 + np.searchsorted(breaks, separation, side = "left")


def legacy_far_plus_quintile(nn_dist, far_plus_pool : pl.DataFrame) -> int:
    "the pre-fix rule: breaks from the pool's non null separations, and NaN (no neighbour) beats no break, so 1"
    breaks = [far_plus_pool.get_column("nn_norm_range_sep").quantile(p) for p in FAR_PLUS_QUANTILES]
    return 1 + sum(nn_dist > b for b in breaks)


class NonBulkModel(Component):
    def __init__ (self, distributions = None):
        self.distributions = distributions
        self.far_plus_fill = None       # null nn_norm_range_sep in far+ is replaced by this (max of the far+ pool)
        self.far_plus_breaks = None

    # Models saved before the far+ fix (e.g. models/position_model.joblib, sha256 b732d71b..., behind the paper's
    # position results) have neither far_plus_fill nor far_plus_breaks. They keep sampling far+ the way they were
    # fit: see legacy_far_plus_quintile
    def is_legacy(self) -> bool:
        return getattr(self, "far_plus_breaks", None) is None

    def describe(self):
        if self.is_legacy():
            far_plus = ("far+ resampled within nn_norm_range_sep quintiles, legacy binning (model saved before the "
                        "far+ fix): breaks from the pool at sampling time, null separation falls in quintile 1")
        else:
            far_plus = "far+ resampled within nn_norm_range_sep quintiles, null separation set to the far+ pool's max"
        out = {"settings" : {"regions" : REGION_NAMES[1:],
                             "sampling" : "empirical resampling per region + jitter (src/components/range/jitter.py), "
                                          + far_plus}}
        if self.distributions is not None:
            out["fitted"] = {"rows_per_region" : {r : d.height for r, d in zip(REGION_NAMES[1:], self.distributions)}}
            if not self.is_legacy():
                out["fitted"]["far_plus_fill"] = self.far_plus_fill
                out["fitted"]["far_plus_breaks"] = [float(b) for b in self.far_plus_breaks]
        return out

    def fit(self, X, y, regions = REGION_NAMES[1:]):
        df = pl.concat([X,y], how = "horizontal")
        distributions = []

        for region in regions:
            distr = df.filter(
                pl.col("region_txt") == region
            )
            if region == "far+":
                separation = distr["nn_norm_range_sep"].cast(pl.Float64)
                self.far_plus_fill = separation.max()
                separation = separation.fill_null(self.far_plus_fill)
                self.far_plus_breaks = far_plus_breaks(separation)
                distr = distr.with_columns(
                    pl.Series("quintile", far_plus_quintile(separation.to_numpy(), self.far_plus_breaks)).cast(pl.Int8))
            distributions.append(distr)
        self.distributions = distributions
        return self

    def predict_proba(self):
        print("No probabilities to predict")
        return

    def sample(self, df, rng):
        distributions = self.distributions
        legacy = self.is_legacy()
        df = df.select(["nn_norm_range_sep", "region"]).to_numpy()
        ret = []
        for nn_dist, type in df:
            type = int(type)
            distr = distributions[type-1]
            if type == 3:
                if legacy:
                    q = legacy_far_plus_quintile(nn_dist, distr)
                else:
                    separation = self.far_plus_fill if np.isnan(nn_dist) else nn_dist
                    q = far_plus_quintile(separation, self.far_plus_breaks)
                quintile_df = distr.filter(pl.col("quintile") == q)
                error = rng.choice(quintile_df["range_error_m"].to_numpy().ravel())
            else:
                error = rng.choice(distr["range_error_m"].to_numpy().ravel())
                error = jitter(error, type, rng)
            ret.append(error)
        ret = pl.DataFrame({"sampled_error" : ret})

        return ret
