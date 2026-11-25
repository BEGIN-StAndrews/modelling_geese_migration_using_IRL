# External libraries
import numpy as np
import pandas as pd
import os
import warnings
warnings.filterwarnings('ignore')
import pickle
import datetime
import json

# Local files (import all external files to reload at the same time)
import sys
sys.path.append(os.path.abspath(os.path.join('./support_package_data'))) # Use local external files
import irlVariables

MODES = ("feature", "reward", "feature_reward")

# Load json config
def load_config(json_path):
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Can not find json: {json_path}")
    with open(json_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    return config

#--------------------------------------------------
# 1 - Track points.
#--------------------------------------------------
# proj_bearing of each point to the next point of the same track (same as modelEvaluation.compute_bearingSpeed_metrics):
# -1 if the grid cell does not change (stay) and for the last point of a track
def _add_proj_bearing(df):
    def _per_track(group):
        dx = group['x_grid_index'].shift(-1) - group['x_grid_index']
        dy = group['y_grid_index'] - group['y_grid_index'].shift(-1) # y grid index increases from north
        bear = (np.degrees(np.arctan2(dx, dy)) + 360) % 360
        bear[(dx.fillna(0) == 0) & (dy.fillna(0) == 0)] = -1
        return bear
    df['proj_bearing'] = df.groupby('tag-local-identifier', sort=False, group_keys=False).apply(_per_track)
    return df

def load_track_points(csv_path):
    df = pd.read_csv(csv_path)
    required_cols = {"y_grid_index", "x_grid_index", "time_grid_index", "season_grid_index"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} misses columns: {missing}")
    if 'proj_bearing' not in df.columns:
        if 'tag-local-identifier' not in df.columns:
            raise ValueError(f"{csv_path} has neither proj_bearing nor tag-local-identifier.")
        df = _add_proj_bearing(df)
        print(f"proj_bearing computed for {csv_path}")
    bear = df['proj_bearing'].fillna(-1).to_numpy(dtype=float)
    idx = {
        "y": df['y_grid_index'].to_numpy(dtype=np.int64),
        "x": df['x_grid_index'].to_numpy(dtype=np.int64),
        "t": df['time_grid_index'].to_numpy(dtype=np.int64),
        "s": df['season_grid_index'].to_numpy(dtype=np.int64),
        "h": irlVariables.bearing_to_heading_index(bear).astype(np.int64),
    }
    return df, idx

# Feature value at each point; singleton grid dimensions (e.g. time of 2D features) are indexed at 0
def sample_feature(arr, idx):
    arr = np.asarray(arr)
    if arr.ndim not in (4, 5):
        raise ValueError(f"Unsupported feature shape {arr.shape}.")
    yy, xx, tt, ss = [idx[k] if arr.shape[i] > 1 else np.zeros_like(idx[k])
                      for i, k in enumerate(("y", "x", "t", "s"))]
    if arr.ndim == 5:
        return np.asarray(arr[yy, xx, tt, ss, idx["h"]], dtype=np.float64)
    return np.asarray(arr[yy, xx, tt, ss], dtype=np.float64)

# Reference value f_ref of each feature for the feature-specific reward, phi_k measured relative to it
# The reference only moves a constant into baseReward, so totalReward is the same for every choice.
REFERENCES = ("mixed", "zero", "mean", "min")
REFERENCE_BY_PREFIX = {"Geomagnetic": "zero"}   # Feature-name prefix (before the first "_") -> reference
REFERENCE_MIXED_OTHER = "min"

# Reference of each feature under the chosen option
def feature_reference_types(keys, reference="mixed"):
    if reference not in REFERENCES:
        raise ValueError(f"reference must be one of {REFERENCES}; got {reference}.")
    if reference != "mixed":
        return {k: reference for k in keys}
    return {k: REFERENCE_BY_PREFIX.get(k.split('_')[0], REFERENCE_MIXED_OTHER) for k in keys}

def feature_reference(features, keys, invalid_mask, reference="mixed"):
    types = feature_reference_types(keys, reference)
    valid = ~np.asarray(invalid_mask, dtype=bool)
    ref = {}
    for k in keys:
        if types[k] == "zero":
            ref[k] = 0.0
            continue
        stat = np.nanmin if types[k] == "min" else np.nanmean
        arr = np.asarray(features[k])
        if arr.ndim == 5:
            vals = arr[..., 1:][valid]                 # (n_valid_states, 8 movement headings)
        elif arr.shape[2] > 1:
            vals = arr[valid]
        else:
            vals = arr[:, :, 0, :][valid.any(axis=2)]  # 2D features: cells valid at any time step
        ref[k] = float(stat(vals))
    return ref, types

#--------------------------------------------------
# 2 - Models.
#--------------------------------------------------
# Order of omega entries in the linear model: state features, then heading-dependent features, both in
# dict order (irlStatic splits the feature dict this way), then the stay weight (if any)
def linear_feature_order(features, feature_list):
    s_keys = [k for k, v in features.items() if k in feature_list and v.ndim < 5]
    sa_keys = [k for k, v in features.items() if k in feature_list and v.ndim == 5]
    return s_keys + sa_keys

def load_model(config, features, feature_list):
    model_path = config["model_path"]

    keys = linear_feature_order(features, feature_list)
    omega = np.load(model_path).astype(np.float64)
    n_env = len(keys)
    if omega.ndim != 1:
        raise ValueError(f"omega must be 1D; got {omega.shape}.")
    if omega.shape[-1] not in (n_env, n_env + 1):
        raise ValueError(f"omega has {omega.shape[-1]} entries; feature_list gives {n_env} features.")
    return {"keys": keys, "omega": omega, "has_stay": omega.shape[-1] == n_env + 1}

# Per-point weights (n_points, n_features [+ stay]) of the linear model
def linear_point_weights(model, idx):
    omega = model["omega"]
    return np.broadcast_to(omega, (len(idx["y"]), omega.shape[0]))

# phi_k = w_k * (f_k - f_ref_k); baseReward = sum_k w_k * f_ref_k, so R = baseReward + sum phi (+ stay).
# Directional features take no part in R at stay points (heading 0).
def linear_feature_rewards(model, features, idx, ref):
    weights = linear_point_weights(model, idx)
    moving = idx["h"] != 0
    contrib = {}
    base = np.zeros(len(idx["y"]))
    for i, k in enumerate(model["keys"]):
        w = weights[:, i]
        phi = w * (sample_feature(features[k], idx) - ref[k])
        offset = w * ref[k]
        if features[k].ndim == 5:
            phi = np.where(moving, phi, 0.0)
            offset = np.where(moving, offset, 0.0)
        contrib[k] = phi
        base += offset
    extra = {"baseReward": base}
    if model["has_stay"]:
        extra["stay_reward"] = weights[:, len(model["keys"])] * (idx["h"] == 0)
    return contrib, extra

#--------------------------------------------------
# 3 - Annotation.
#--------------------------------------------------
def add_contribution_columns(df, contrib, extra, valid):
    keys = list(contrib)
    phi = np.column_stack([contrib[k] for k in keys])
    phi[~valid] = np.nan
    total = phi.sum(axis=1) + sum(v for v in extra.values())
    total[~valid] = np.nan

    abs_phi = np.abs(phi)
    abs_sum = abs_phi.sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        pct = np.where(abs_sum[:, None] > 0, abs_phi / abs_sum[:, None] * 100, 0.0)
    pct[~valid] = np.nan

    for i, k in enumerate(keys):
        df[f"{k}_reward"] = phi[:, i]
        df[f"{k}_contribution_pct"] = pct[:, i]
    for k, v in extra.items():
        v = np.asarray(v, dtype=np.float64).copy()
        v[~valid] = np.nan
        df[k] = v

    # Largest |phi| feature; dominant if it carries at least half of sum |phi|
    has_contrib = valid & (abs_sum > 0)
    arg = np.argmax(np.nan_to_num(abs_phi, nan=-1.0), axis=1)
    max_field = np.where(has_contrib, np.asarray(keys, dtype=object)[arg], 'none')
    share = np.where(has_contrib, abs_phi[np.arange(len(arg)), arg] / np.where(abs_sum > 0, abs_sum, 1), 0)
    df["max_contrib_field"] = max_field
    df["domi_contrib_field"] = np.where(has_contrib & (share >= 0.5), max_field, 'none')
    df["totalReward"] = total

def annotate_csv(csv_path, config, features, invalid_mask, model, train_feature_list, ref=None):
    mode = config["mode"]
    df, idx = load_track_points(csv_path)
    valid = ~np.asarray(invalid_mask[idx["y"], idx["x"], idx["t"], idx["s"]], dtype=bool)
    print(f"{csv_path}: {len(df)} points, {int((~valid).sum())} in invalid states")

    if mode == "feature":
        keys = train_feature_list or list(features)
        for k in keys:
            df[k] = sample_feature(features[k], idx)

    else:
        contrib, extra = linear_feature_rewards(model, features, idx,
                                                ref or {k: 0.0 for k in model["keys"]})
        if mode == "reward":
            total = np.sum([v for v in contrib.values()], axis=0) + sum(v for v in extra.values())
            total[~valid] = np.nan
            df["totalReward"] = total
        else:
            add_contribution_columns(df, contrib, extra, valid)

    suffix = config.get("output_suffix", "_" + mode)
    out_path = os.path.splitext(csv_path)[0] + suffix + ".csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {out_path}")

# Main function
def annotate(config):

    # ---Config basic parameters---
    mode = config.get("mode")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}; got {mode}.")
    csv_paths = config["csv_path"]
    if isinstance(csv_paths, str):
        csv_paths = [csv_paths]
    dict_features_path = config["dict_features_path"]
    invalid_mask_path = config.get("invalid_mask_path") or os.path.join(os.path.dirname(dict_features_path), "invalid_mask.npy")

    print(datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    print(f"Mode: {mode}")

    # ---Read global variables (full feature dict)---
    with open(dict_features_path, 'rb') as f:
        features = pickle.load(f)
    invalid_mask = np.load(invalid_mask_path)

    # ---Feature list: sub task features if given, else task features (as in run_savePolicy)---
    feature_list = config.get("feature_list")
    sub_feature_list = config.get("sub_feature_list")
    train_feature_list = sub_feature_list if sub_feature_list else feature_list
    if sub_feature_list:
        print(f"Sub task: {len(sub_feature_list)} of {len(feature_list) if feature_list else '?'} task features")
    if train_feature_list:
        missing = [k for k in train_feature_list if k not in features]
        if missing:
            raise KeyError(f"Features not in dict_features: {missing}")

    # ---Read model---
    model = None
    if mode != "feature":
        if not train_feature_list:
            raise ValueError("feature_list (or sub_feature_list for a sub task) is required for reward modes.")
        model = load_model(config, features, train_feature_list)
        print(f"Model: linear, {len(model['keys'])} features")

    # ---Reference values of the feature-specific reward (default: mixed, Geomagnetic zero / others min)---
    ref = None
    if mode == "feature_reward":
        reference = config.get("reference", "mixed")
        ref, ref_types = feature_reference(features, model["keys"], invalid_mask, reference)
        print(f"Reference ({reference}): " + ", ".join(f"{k} = {v:.4f} ({ref_types[k]})" for k, v in ref.items()))

    # ---Annotate every csv---
    for csv_path in csv_paths:
        annotate_csv(csv_path, config, features, invalid_mask, model, train_feature_list, ref)

    print(datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))

if __name__ == "__main__":

    # Load json config
    if len(sys.argv) != 2:
        print("Need json config")
        sys.exit(1)
    json_path = sys.argv[1]
    config = load_config(json_path)

    # Run the function based on the config
    annotate(config)
