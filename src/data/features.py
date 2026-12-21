from enum import Enum, auto
class IndepFeature(str, Enum):
  # geometry
  BISTATIC_RANGE_M = "bistatic_range_m"
  LOG_R = "log_R"
  AZ_OFF_BORESIGHT = "az_off_boresight"
  RX_ELEVATION_DEG = "rx_elevation_deg"
  RADIAL_VELOCITY = "radial_velocity"
  ABS_BISTATIC_DOPPLER_HZ = "abs_bistatic_doppler_hz"
  SPEED = "speed"

  # quantization related
  ABS_FRAC_U = "abs_frac_u"
  ABS_FRAC_V = "abs_frac_v"

  # channel / snr
  N_MPC = "n_mpc"
  RSS_MAX = "rss_max"
  RSS_TOTAL_DB = "rss_total_db"
  K_FACTOR_DB = "k_factor_db"
  DOM_EXCESS_DELAY = "dom_excess_delay"
  RMS_DELAY_SPREAD = "rms_delay_spread"

  AOA_SPREAD_W = "aoa_spread_w"
  ZOA_SPREAD_W = "zoa_spread_w"
  FIRST_RSS_MINUS_DOM = "first_rss_minus_dom"

  # multi-target interference
  N_TARGETS = "n_targets"
  NN_NORM_RANGE_SEP = "nn_norm_range_sep"
  NN_NORM_ANG_SEP = "nn_norm_ang_sep"



class PairFeature(str, Enum):
    # geometry
  BISTATIC_RANGE_M = "bistatic_range_m"
  RX_ELEVATION_DEG = "rx_elevation_deg"
  LOG_R = "log_R"
  AZ_OFF_BORESIGHT = "az_off_boresight"
  RADIAL_VELOCITY = "radial_velocity"
  ABS_BISTATIC_DOPPLER_HZ = "abs_bistatic_doppler_hz"
  SPEED = "speed"

  # quantization related
  ABS_FRAC_U = "abs_frac_u"
  ABS_FRAC_V = "abs_frac_v"

  # channel / snr
  N_MPC = "n_mpc"
  RSS_MAX = "rss_max"
  RSS_TOTAL_DB = "rss_total_db"
  K_FACTOR_DB = "k_factor_db"
  DOM_EXCESS_DELAY = "dom_excess_delay"
  RMS_DELAY_SPREAD = "rms_delay_spread"

  AOA_SPREAD_W = "aoa_spread_w"
  ZOA_SPREAD_W = "zoa_spread_w"
  FIRST_RSS_MINUS_DOM = "first_rss_minus_dom"

  # multi-target interference
  N_TARGETS = "n_targets"
  NN_NORM_RANGE_SEP = "nn_norm_range_sep"
  NN_NORM_ANG_SEP = "nn_norm_ang_sep"



class PosFeature(str, Enum):
    # geometry
  BISTATIC_RANGE_M = "bistatic_range_m"
  ABS_BISTATIC_DOPPLER_HZ = "abs_bistatic_doppler_hz"
  LOG_R = "log_R"
  RX_ELEVATION_DEG = "rx_elevation_deg"
  RX_AZIMUTH_DEG = "rx_azimuth_deg"
  AZ_OFF_BORESIGHT = "az_off_boresight"


  # quantization related

  FRAC_U = "frac_u"
  FRAC_V = "frac_v"
  ABS_FRAC_U = "abs_frac_u"
  ABS_FRAC_V = "abs_frac_v"
  U_TRUE = "u_true"
  V_TRUE = "v_true"
  
  # Labels for slip training, NOT USED AS FEATURES
  #V_SLIP = "slip_v"
  #U_SLIP = "slip_u"


  # channel / snr
  N_MPC = "n_mpc"
  RSS_MAX = "rss_max"
  RSS_TOTAL_DB = "rss_total_db"
  K_FACTOR_DB = "k_factor_db"
  DOM_EXCESS_DELAY = "dom_excess_delay"
  RMS_DELAY_SPREAD = "rms_delay_spread"

  AOA_SPREAD_W = "aoa_spread_w"
  ZOA_SPREAD_W = "zoa_spread_w"
  FIRST_RSS_MINUS_DOM = "first_rss_minus_dom"

  # multi-target interference
  N_TARGETS = "n_targets"
  NN_NORM_RANGE_SEP = "nn_norm_range_sep"
  NN_NORM_ANG_SEP = "nn_norm_ang_sep"


Feature = Enum(
  "Feature",
    {member.name: member.value for member in [*IndepFeature, *PairFeature, *PosFeature]}
)



# Detection feature groups for ablations (FullClassifier(drop_features = ...), scripts/train.py --drop-features or
# --keep-features). Base names, so a group drops the column from the independent model and its _a / _b columns from
# the pair model. nn_distance keeps n_targets, it is the neighbour count and not a distance.
# snr_channel : every feature built from data/raw/snr.csv (build_snr_features), the per path received powers
FEATURE_GROUPS = {
  "snr_channel" : [IndepFeature.N_MPC.value, IndepFeature.RSS_MAX.value, IndepFeature.RSS_TOTAL_DB.value,
                   IndepFeature.K_FACTOR_DB.value, IndepFeature.DOM_EXCESS_DELAY.value,
                   IndepFeature.RMS_DELAY_SPREAD.value, IndepFeature.AOA_SPREAD_W.value,
                   IndepFeature.ZOA_SPREAD_W.value, IndepFeature.FIRST_RSS_MINUS_DOM.value],
  "nn_distance" : [IndepFeature.NN_NORM_RANGE_SEP.value, IndepFeature.NN_NORM_ANG_SEP.value],
}


def expand_feature_names(names : list[str]) -> list[str]:
  "Feature and group names -> the feature names they stand for, in order, without repeats"
  known = {f.value for f in IndepFeature}
  expanded = []
  for name in names:
    members = FEATURE_GROUPS.get(name, [name])
    unknown = [m for m in members if m not in known]
    if unknown:
      raise ValueError(f"unknown feature or group {name!r} (groups: {', '.join(FEATURE_GROUPS)})")
    expanded += [m for m in members if m not in expanded]
  return expanded


def complement_features(names : list[str]) -> list[str]:
  "Every IndepFeature not named (features or groups), in IndepFeature order : drop list for a keep list"
  kept = set(expand_feature_names(names))
  return [f.value for f in IndepFeature if f.value not in kept]
