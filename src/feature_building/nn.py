import numpy as np
import polars as pl

# Isolated targets (no neighbour in the drop, e.g. single target drops) are treated as having the most separation:
# their nearest neighbour features get extreme "infinitely far" values, not a missing value. Design choice from
# July, before this repo: a target with no neighbour should look like one whose neighbour is as far away as possible,
# so a model sees isolation as the limit of large separation rather than as a separate category.
# load_raw() turns NaN into null before this runs, so fill both (fill_nan alone silently left nulls until 2026-12-19)
NN_RANGE_FILL_M = 1e4       # nn_dist, nn_range_sep (metres)
NN_ANGLE_FILL_DEG = 180.    # nn_az_sep, nn_el_sep (the largest possible separation)
NN_NORM_FILL = 1e3          # nn_norm_range_sep, nn_norm_ang_sep (dimensionless, far above any observed value)

# The separations the evaluation slices by. An isolated target carries its fill value there (null in the older
# null-encoded cache), so the slices leave it out: it has no neighbour to be close to or far from
ISOLATED_FILL = {"nn_norm_range_sep" : NN_NORM_FILL, "nn_norm_ang_sep" : NN_NORM_FILL}

def isolated_mask(values, column : str) -> np.ndarray:
    "True where a target has no neighbour: its separation is null / NaN or equals the column's fill value"
    values = np.asarray(pl.Series(values).cast(pl.Float64).fill_null(np.nan).to_numpy(), dtype = float)
    return np.isnan(values) | (values == ISOLATED_FILL[column])


def _fill(column : str, value : float) -> pl.Expr:
    return pl.col(column).fill_nan(value).fill_null(value)

def build_nn_features(df : pl.DataFrame) -> pl.DataFrame:
    nn_features = df.select(
        _fill("nearest_neighbor_xyz_distance_m", NN_RANGE_FILL_M).alias("nn_dist"),
        _fill("nearest_neighbor_bistatic_range_sep_m", NN_RANGE_FILL_M).abs().alias("nn_range_sep"),
        _fill("nearest_neighbor_rx_az_sep_deg", NN_ANGLE_FILL_DEG).abs().alias("nn_az_sep"),
        _fill("nearest_neighbor_rx_el_sep_deg", NN_ANGLE_FILL_DEG).abs().alias("nn_el_sep"),
        _fill("nearest_neighbor_norm_range_sep", NN_NORM_FILL).alias("nn_norm_range_sep"),
        _fill("nearest_neighbor_norm_rx_angle_sep", NN_NORM_FILL).alias("nn_norm_ang_sep"),
        pl.col("num_targets_in_sample").alias("n_targets")
    )
    return nn_features
