#--------------------------------------------------
# This file achieve the following functions:
# 1 - Calculate feature expectation. 
# 2 - Make all nc features as numpy matrix format and return invalid mask.
# 3 - Get the longest track.
# 4 - Get the initial probability, SVF, start state, and terminal state.
# 5 - Calculate the state transition probability.
# 6 - Split the test set.
#--------------------------------------------------

# External libraries
import numpy as np
import pandas as pd
import xarray as xr
import os
import glob
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')
from scipy.sparse import coo_matrix, load_npz, save_npz
import json

# Local files
import encoder

#--------------------------------------------------
# 1 - Calculate feature expectation. 
#--------------------------------------------------
# ---Calculate feat exp for normalized features---
def get_featureExpectation_normalizedMatrix(csv_path, featMatrix):

    tracks_df = pd.read_csv(csv_path)
    tracks_group = tracks_df.groupby('tag-local-identifier')

    # ---Calculate feature exp of tracks---
    feature_exp = np.zeros(len(featMatrix))

    for id, track in tracks_group:
        # The last point has no action (see get_track_last_point_mask)
        for _, row in track.iloc[:-1].iterrows():
            x, y, time, season, bear = row['x_grid_index'], row['y_grid_index'], row['time_grid_index'], row['season_grid_index'], row['proj_bearing']
            current_index = 0
            for fea_prefix in featMatrix:
                if featMatrix[fea_prefix].shape[2] > 1:
                    if featMatrix[fea_prefix].ndim == 5:
                        # Stay (bear == -1) uses heading slot 0 of the stored (normalized) feature,
                        # i.e. exactly the value the model side multiplies with the stay occupancy.
                        feature_exp[current_index] += featMatrix[fea_prefix][y, x, time, season, int(bearing_to_heading_index(bear))]
                    else:
                        feature_exp[current_index] += featMatrix[fea_prefix][y, x, time, season]
                else:
                    feature_exp[current_index] += featMatrix[fea_prefix][y, x, 0, season]
                current_index += 1

    return feature_exp / len(tracks_group)

#--------------------------------------------------
# 2 - Make all nc features as numpy matrix format and return invalid mask.
#--------------------------------------------------
# Calculate wind features
def compute_tail_cross_wind_4features(U, V, action_vectors, mode):

    # --- 1. Wind direction unit vectors ---
    wind = np.stack([U, V], axis=-1)  # (y, x, t, 2)
    wind_speed = np.linalg.norm(wind, axis=-1, keepdims=True) + 1e-8
    wind_unit = wind / wind_speed  # (y, x, t, 2)

    # --- 2. Action unit vectors ---
    action_norm = np.linalg.norm(action_vectors, axis=-1, keepdims=True) + 1e-8
    action_unit = action_vectors / action_norm  # (n_angles, 2)

    # --- 3. Compute cos(theta) and sin(theta) ---
    # cosθ = wind · action
    cos_theta = np.sum(
        wind_unit[..., None, :] * action_unit[None, None, None, :, :], axis=-1
    )  # (y, x, t, n_angles)

    # sinθ = wind_x * action_y - wind_y * action_x
    sin_theta = (
        wind_unit[..., 0, None] * action_unit[None, None, None, :, 1]
        - wind_unit[..., 1, None] * action_unit[None, None, None, :, 0]
    )

    # --- 4. Select the directional component by mode ---
    if mode == 0:
        # Tailwind: wind assistance (cos(theta) > 0).
        out = np.clip(cos_theta, 0, None)
    elif mode == 1:
        # Headwind: opposing wind (cos(theta) < 0).
        out = np.clip(-cos_theta, 0, None)
    elif mode == 2:
        # Cross Left: crosswind from the left (sin(theta) < 0).
        out = np.clip(-sin_theta, 0, None)
    elif mode == 3:
        # Cross Right: crosswind from the right (sin(theta) > 0).
        out = np.clip(sin_theta, 0, None)
    else:
        raise ValueError("mode must be 0 (tailwind), 1 (headwind), 2 (cross_left), or 3 (cross_right)")

    # --- 5. Scale by wind speed to obtain velocity components ---
    out = out * wind_speed[..., 0, None]  # (y, x, t, n_angles)

    # --- 6. Set stay actions to zero ---
    stay_mask = np.linalg.norm(action_vectors, axis=1) < 1e-8
    if np.any(stay_mask):
        out[..., stay_mask] = 0.0

    # --- 7. Reshape ---
    out = out[..., None, :]  # (y, x, t, 1, n_angles)
    return out.astype(np.float32)

def get_abs_windSpeed(arrU, arrV):
    out = np.sqrt(arrU**2 + arrV**2)
    out = out[..., None]
    return out.astype(np.float32)

# Calculate geomagnetic features
def compute_geomagnetic_deltaFID(arr, action_vectors):

    dirIndex = 1

    Y, X, T = arr.shape
    n_angles = action_vectors.shape[0]

    # --- 1. Output array ---
    out = np.zeros((Y, X, T, n_angles), dtype=np.float32)

    # --- 2. Iterate over actions ---
    for a in range(n_angles):
        dx, dy = action_vectors[a]

        # Stay action: zero change.
        if abs(dx) < 1e-8 and abs(dy) < 1e-8:
            continue

        dy = int(np.rint(dy))
        dx = int(np.rint(dx))

        cur = arr

        # Neighbouring state at the same time
        nbr = np.full_like(cur, np.nan)

        row_offset = (-dy) * dirIndex
        col_offset = dx * dirIndex
        y_src = slice(max(0,  row_offset), min(Y, Y + row_offset))
        x_src = slice(max(0,  col_offset), min(X, X + col_offset))
        y_dst = slice(max(0, -row_offset), min(Y, Y - row_offset))
        x_dst = slice(max(0, -col_offset), min(X, X - col_offset))

        nbr[y_dst, x_dst, :] = arr[y_src, x_src, :]

        # For history, means current location minus last location
        out[..., a] = (nbr - cur) * dirIndex

    # --- 3. Reshape ---
    out = out[..., None, :]  # (y, x, t, 1, n_angles)

    return out.astype(np.float32)

# Heavy-tailed features that get a sign-preserving log1p before z-score normalization.
# Applied inside transform_nc_2_npMatrix so training and test use identical features.
# feature_minmax for these features then describes the log-transformed values.
LOG1P_FEATURES = set()  # empty by default

def transform_nc_2_npMatrix(nc_dir, time_str, feature_list, areaInfo, num_angles):

    # === 1. Scan and classify all NetCDF files ===
    nc_files = glob.glob(os.path.join(nc_dir, "*.nc"))

    file_3D_groups = defaultdict(list)
    file_2D_groups = defaultdict(list)

    for file in nc_files:

        filename = os.path.basename(file)
        parts = filename.split('_')

        if len(parts) != 2:
            continue

        for fea in feature_list:
            if parts[0] == (fea.split('_'))[0]:
                field_name = (fea.split('_'))[1]
                if (fea.split('_'))[2] == "3D":
                    timestamp = pd.to_datetime(parts[1][:8], format="%Y%m%d")
                    for currentSeason in range(len(time_str)):
                        start_time = pd.to_datetime(time_str[currentSeason][0], dayfirst=True)
                        end_time = pd.to_datetime(time_str[currentSeason][1], dayfirst=True)
                        if start_time <= timestamp <= end_time:
                            file_3D_groups[fea].append((timestamp, file, field_name, currentSeason))
                elif (fea.split('_'))[2] == "2D":
                    file_2D_groups[fea].append((file, field_name))

    # === 2. Construct heading vectors ===
    # Equally spaced over 0-360 degrees, clockwise from north by default.
    angles = np.linspace(0, 2 * np.pi, num_angles, endpoint=False)
    angle_vectors = np.stack([np.sin(angles), np.cos(angles)], axis=1).astype(np.float32) # Use (dx, dy), with NetCDF y increasing upwards and x to the right.
    # Put stay first; all directional features are zero for this heading (9 headings total).
    angle_vectors = np.vstack(([0, 0], angle_vectors))

    output_data = {}

    # === 3. Process 3D files ===
    for prefix, files in file_3D_groups.items():
        files.sort()

        season_groups = defaultdict(list)
        for timestamp, file, field_name, season in files:
            season_groups[season].append((timestamp, file, field_name))

        seasonal_arrays = []

        # Process in season order to keep ordering consistent.
        for season in range(len(time_str)):
            season_files = season_groups.get(season, [])
            season_files.sort()
            season_data = []
            for _, file, field_name in season_files:

                ds = xr.open_dataset(file)

                if '-' in field_name:
                    processType = (field_name.split('-'))[0]
                    realFieldName = (field_name.split('-'))[1]
                    if processType == "Tailwind":
                        fieldU, fieldV = (realFieldName.split('*'))[0], (realFieldName.split('*'))[1]
                        arrU = ds[fieldU].transpose("y", "x", "time").values
                        arrV = ds[fieldV].transpose("y", "x", "time").values
                        arr = compute_tail_cross_wind_4features(arrU, arrV, angle_vectors, 0)
                    elif processType == "Headwind":
                        fieldU, fieldV = (realFieldName.split('*'))[0], (realFieldName.split('*'))[1]
                        arrU = ds[fieldU].transpose("y", "x", "time").values
                        arrV = ds[fieldV].transpose("y", "x", "time").values
                        arr = compute_tail_cross_wind_4features(arrU, arrV, angle_vectors, 1)
                    elif processType == "CrosswindLeft":
                        fieldU, fieldV = (realFieldName.split('*'))[0], (realFieldName.split('*'))[1]
                        arrU = ds[fieldU].transpose("y", "x", "time").values
                        arrV = ds[fieldV].transpose("y", "x", "time").values
                        arr = compute_tail_cross_wind_4features(arrU, arrV, angle_vectors, 2)
                    elif processType == "CrosswindRight":
                        fieldU, fieldV = (realFieldName.split('*'))[0], (realFieldName.split('*'))[1]
                        arrU = ds[fieldU].transpose("y", "x", "time").values
                        arrV = ds[fieldV].transpose("y", "x", "time").values
                        arr = compute_tail_cross_wind_4features(arrU, arrV, angle_vectors, 3)
                    elif processType == "Windspeed":
                        fieldU, fieldV = (realFieldName.split('*'))[0], (realFieldName.split('*'))[1]
                        arrU = ds[fieldU].transpose("y", "x", "time").values
                        arrV = ds[fieldV].transpose("y", "x", "time").values
                        arr = get_abs_windSpeed(arrU, arrV) # Output as (y, x, t, 1)
                    elif processType == "DeltaF" or\
                        processType == "DeltaI" or \
                        processType == "DeltaD":
                        arrFrom = ds[realFieldName].transpose("y", "x", "time").values
                        arr = compute_geomagnetic_deltaFID(arrFrom, angle_vectors)
                    else:
                        arr = ds[realFieldName].transpose("y", "x", "time").values[..., np.newaxis]
                else:
                    arr = ds[field_name].transpose("y", "x", "time").values[..., np.newaxis] # Expand (y, x, t) to (y, x, t, 1)

                season_data.append(arr)

            if season_data:
                season_array = np.concatenate(season_data, axis=2)  # shape: (y, x, total_time_in_season, 1)
            else:
                # Fill with zeros when the season has no data.
                shape = (areaInfo[0], areaInfo[1], 1, 1)  # Keep at least one time step for consistent dimensions.
                season_array = np.zeros(shape, dtype=np.float32)

            seasonal_arrays.append(season_array)

        # Concatenate into (y, x, t, season).
        combined_array = np.concatenate(seasonal_arrays, axis=3) # shape: (y, x, total_time_in_season, total_seasons)

        output_data[prefix] = combined_array

    # === 4. Process 2D files ===
    # All layers share NaN boundaries after alignment to the 2D distance-to-coast grid.
    # Using the 2D layer as each seasonal invalid mask preserves these boundaries over time.
    for prefix, files in file_2D_groups.items():
        combined_data = []
        for file, field_name in files:
            ds = xr.open_dataset(file)
            combined_data.append(ds[field_name]
                                 .transpose("y", "x")
                                 .values)
        if combined_data:
            combined_array = np.concatenate(combined_data, axis=-1)
            output_data[prefix] = np.zeros((areaInfo[0], areaInfo[1], 1, areaInfo[3]))
            for seasonID in range(areaInfo[3]):
                output_data[prefix][:, :, 0, seasonID] = combined_array # 2D matrix (Expand to 4D as y,x,1,season)

    # === 5. Sort features and create invalid_mask ===
    sorted_output_data = {k: output_data[k] for k in feature_list if k in output_data}
    faeture_minmax = [] # Save min max value under feature list order

    # Create invalid mask for nan data
    invalid_mask = np.zeros((areaInfo[0], areaInfo[1], areaInfo[2], areaInfo[3]), dtype=bool)
    for key, v in sorted_output_data.items():
        if v.ndim == 5:
            invalid_mask |= np.isnan(v).any(axis=-1)
        else:
            invalid_mask |= np.isnan(v)

    # Sign-preserving log1p for heavy-tailed features (NaN stays NaN)
    for key in sorted_output_data:
        if key in LOG1P_FEATURES:
            v = sorted_output_data[key]
            sorted_output_data[key] = np.sign(v) * np.log1p(np.abs(v))
            print(f"Applied log1p transform to {key}")

    # === 6. Normalise all features ===
    # Make all invalid values as 0 and normalize all valid values
    for key, arr in sorted_output_data.items():

        if arr.ndim == 5:
            mask = np.broadcast_to(invalid_mask[..., None], arr.shape)
        elif arr.shape[2] > 1:
            mask = invalid_mask
        else:
            mask = invalid_mask[:, :, 0, :][:, :, None, :]

        # Directional features: heading slot 0 (no displacement) is not a movement direction.
        # Normalization statistics use movement headings only, and slot 0 is set to 0 afterwards,
        # so heading 0 contributes no directional reward in any model.
        if arr.ndim == 5:
            stay_slot = np.zeros(arr.shape[-1], dtype=bool)
            stay_slot[0] = True
            mask = mask | np.broadcast_to(stay_slot, arr.shape)

        valid_values = arr[~mask]

        if valid_values.size == 0:
            vmin, vmax, vmean, vstd = np.nan, np.nan, np.nan, np.nan
            norm = np.zeros_like(arr, dtype=np.float32)
        else:
            vmin = np.nanmin(valid_values)
            vmax = np.nanmax(valid_values)
            vmean = np.nanmean(valid_values)
            vstd = np.nanstd(valid_values)
            if np.isclose(vmin, vmax) or np.isnan(vmin) or np.isnan(vmax):
                norm = np.zeros_like(arr, dtype=np.float32)
            else:

                # 3D directional features
                if arr.ndim == 5:
                    if key in ['Geomagnetic_DeltaF-F_3D',
                               'Geomagnetic_DeltaI-I_3D']:
                        norm = (arr - vmean) / vstd
                    else:
                        norm = (arr - vmean) / vstd
                # Features without a 3D heading dimension
                else:
                    norm = (arr - vmean) / vstd

                norm = norm.astype(np.float32)
                # Mask invalid regions and heading 0 for directional features.
                norm[mask] = 0.0

        faeture_minmax.append([vmin, vmax, vmean, vstd])
        sorted_output_data[key] = norm

    return sorted_output_data, invalid_mask, faeture_minmax

def clip_csv(invalidMaxtrix, csv_path):

    track_df = pd.read_csv(csv_path)

    y_idx = track_df["y_grid_index"].values
    x_idx = track_df["x_grid_index"].values
    t_idx = track_df["time_grid_index"].values
    s_idx = track_df["season_grid_index"].values
    invalid_flags = invalidMaxtrix[y_idx, x_idx, t_idx, s_idx]

    # Only remain track points when invalid value is False
    valid_df = track_df[~invalid_flags].copy()

    valid_df.to_csv(csv_path, index=False)

def update_invalidMask(invalidMatrix, areaInfo, csv_path): 

    df = pd.read_csv(csv_path)
    time_indices = df['time_grid_index'].values
    season_indices = df['season_grid_index'].values
    _, _, _, season_range = areaInfo

    # Set t_min and t_max for each season
    season_time_ranges = {}

    mask = np.zeros_like(invalidMatrix, dtype=bool)

    for season_index in range(areaInfo[3]):
        season_times = time_indices[season_indices == season_index]
        if len(season_times) == 0:
            season_time_ranges[season_index] = [0, 0]
            continue

        t_min = season_times.min()
        t_max = season_times.max()
        season_time_ranges[season_index] = [t_min, t_max]

        # Invalid for time outside [t_min, t_max]
        time_mask = np.ones(areaInfo[2], dtype=bool)
        time_mask[t_min:t_max+1] = False
        mask[:, :, time_mask, season_index] = True

    invalidMatrix[mask] = True

    return invalidMatrix, season_time_ranges


#--------------------------------------------------
# 3 - Get the longest track.
#--------------------------------------------------
def get_longestTrack_from_trajectories(csv_path, startPoint=None, seasonCount=None):

    df = pd.read_csv(csv_path)
    longestTrack = 0
    season_counts = {}

    grouped = df.groupby('tag-local-identifier')
    for id, group in grouped:

        # Use the first point to identify the season shared by the entire trajectory.
        current_season = group.iloc[0]['season_grid_index']

        # If startPoint is none, find the longest track globally
        if startPoint is None:
            track_len = len(group['x_grid_index'])
            if track_len > longestTrack:
                longestTrack = track_len

            season_counts[current_season] = season_counts.get(current_season, 0) + 1

        # Else find the longest track start from startPoint
        else:
            first = group.iloc[0]
            if (first['y_grid_index'] == startPoint[0] and 
                first['x_grid_index'] == startPoint[1] and 
                first['time_grid_index'] == startPoint[2] and 
                first['season_grid_index'] == startPoint[3]):
                track_len = len(group)
                if track_len > longestTrack:
                    longestTrack = track_len

                season_counts[current_season] = season_counts.get(current_season, 0) + 1

    if seasonCount is not None:
        return longestTrack, season_counts
    else:
        return longestTrack

#--------------------------------------------------
# 4 - Get the initial probability, SVF, start state, and terminal state.
#--------------------------------------------------
def get_initProb_terState_from_trajectories(csv_path, areaInfo, invalid_mask):

    p_init = np.zeros((areaInfo[0], areaInfo[1], areaInfo[2], areaInfo[3]), dtype=np.float32)
    list_terState = []
    list_startState = []

    df = pd.read_csv(csv_path)
    grouped = df.groupby('tag-local-identifier')
    for id, group in grouped:
        # Create initial distribution and start state list
        time_id = group['time_grid_index'].values[0]
        season_id = group['season_grid_index'].values[0]
        x_id = group['x_grid_index'].values[0]
        y_id = group['y_grid_index'].values[0]
        p_init[y_id][x_id][time_id][season_id] += 1.0
        list_startState += [(y_id, x_id, time_id, season_id)]
        # Create terminal state list
        time_id = group['time_grid_index'].values[-1]
        season_id = group['season_grid_index'].values[-1]
        x_id = group['x_grid_index'].values[-1]
        y_id = group['y_grid_index'].values[-1]
        list_terState += [(y_id, x_id, time_id, season_id)]

    p_init_nor = p_init / len(grouped)
    p_init_nor[invalid_mask] = 0
    total = p_init_nor.sum()
    if total > 0:
        p_init_nor /= total
    start_clean = [(y, x, t, season) for (y, x, t, season) in list_startState if not invalid_mask[y, x, t, season]]
    terminal_clean = [(y, x, t, season) for (y, x, t, season) in list_terState if not invalid_mask[y, x, t, season]]

    return p_init_nor, start_clean, terminal_clean

def bearing_to_heading_index(bear):
    """Map projected bearing to heading bin (0 = stay, 1..8 = movement headings).

    Shared by expert occupancy and the log-likelihood so both use the same binning.
    """
    bear = np.asarray(bear)
    return np.where(bear != -1, (bear / 45).astype(int) + 1, 0)

def get_track_last_point_mask(df):
    """True for the last point of each track (file order = time order).

    The last point has no successor, so its proj_bearing (-1) is not an observed action;
    it is excluded wherever expert points are used as (state, heading) actions.
    """
    return ~df.duplicated('tag-local-identifier', keep='last').values

def _expert_action_table(csv_path, invalid_mask, verbose=True):
    """Per-point arrays of the expert tracks. keep: in a valid state and not the last point of its track;
    dt: time-index step to the next point of the track (-1 for the last)."""
    df = pd.read_csv(csv_path)
    tab = {
        "y": df['y_grid_index'].values.astype(np.int64),
        "x": df['x_grid_index'].values.astype(np.int64),
        "t": df['time_grid_index'].values.astype(np.int64),
        "s": df['season_grid_index'].values.astype(np.int64),
        "h": bearing_to_heading_index(df['proj_bearing'].values).astype(np.int64),
        "track": df['tag-local-identifier'].values,
    }
    nxt = df.groupby('tag-local-identifier', sort=False)[['y_grid_index', 'x_grid_index', 'time_grid_index']].shift(-1)
    has_next = nxt['time_grid_index'].notna().values
    for k, col in [("y_next", 'y_grid_index'), ("x_next", 'x_grid_index'), ("t_next", 'time_grid_index')]:
        tab[k] = np.where(has_next, nxt[col].fillna(0).values, -1).astype(np.int64)
    tab["dt"] = np.where(has_next, tab["t_next"] - tab["t"], -1).astype(np.int64)

    valid = ~np.asarray(invalid_mask, dtype=bool)[tab["y"], tab["x"], tab["t"], tab["s"]]
    last = get_track_last_point_mask(df)
    if verbose and not valid[~last].all():
        print(f"[Expert pairs] {os.path.basename(csv_path)}: dropped {int((~valid[~last]).sum())} of "
              f"{int((~last).sum())} actions in invalid states")
    tab["keep"] = valid & ~last
    return tab

def load_expert_state_action_pairs(csv_path, areaInfo, invalid_mask, actions):
    """Expert actions per season: dict season -> (flat_idx, heading_idx, action_idx, next_flat_idx).

    Flat indices are t * H * W + y * W + x; next_flat_idx is the next point of the track. action_idx is matched by
    heading and time step (-1 if not in actions). Last points and points in invalid states are dropped.
    """
    H, W, T, S = areaInfo
    tab = _expert_action_table(csv_path, invalid_mask, verbose=False)
    heading_of = encoder.action_heading_map(actions)
    lookup = {(heading_of[a], int(act[2])): a for a, act in enumerate(actions)}
    action = np.array([lookup.get((int(h), int(dt)), -1) for h, dt in zip(tab["h"], tab["dt"])], dtype=np.int64)

    keep, s = tab["keep"], tab["s"]
    n_unmatched = int((action[keep] < 0).sum())
    if n_unmatched:
        print(f"[Expert actions] {os.path.basename(csv_path)}: {n_unmatched} actions not in the action list "
              f"(excluded from the action likelihood)")
    pairs = {}
    for season in np.unique(s[keep]):
        m = keep & (s == season)
        pairs[int(season)] = (tab["t"][m] * H * W + tab["y"][m] * W + tab["x"][m], tab["h"][m], action[m],
                              tab["t_next"][m] * H * W + tab["y_next"][m] * W + tab["x_next"][m])
    return pairs

def get_track_count(csv_path):
    return int(pd.read_csv(csv_path, usecols=['tag-local-identifier'])['tag-local-identifier'].nunique())

# Planning horizon (soft value iteration / forward steps), fixed in training and reused when the policy is saved.
# With gamma < 1 it stops where gamma^k falls below DISCOUNT_HORIZON_TOL.
DISCOUNT_HORIZON_TOL = 0.01

def compute_planning_horizon(longest_track, time_step_max, gamma):
    k = int(longest_track * time_step_max)
    if gamma < 1:
        k = min(k, int(np.ceil(np.log(DISCOUNT_HORIZON_TOL) / np.log(gamma))))
    return max(k, 1)

def save_planning_horizon(output_dir, planning_horizon, longest_track, time_step_max, gamma=None):
    with open(os.path.join(output_dir, "train", "planning_horizon.json"), "w", encoding="utf-8") as f:
        json.dump({"planning_horizon": int(planning_horizon), "longest_train_track": int(longest_track),
                   "timeStep_max": time_step_max, "svf_gamma": gamma}, f, indent=2)

def load_planning_horizon(output_dir):
    path = os.path.join(output_dir, "train", "planning_horizon.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return int(json.load(f)["planning_horizon"])


def action_heading_matrix(actions, n_headings=9):
    """(n_actions, n_headings) 0/1 matrix: pi(h|s) = pi(a|s) @ matrix."""
    heading_of = encoder.action_heading_map(actions)
    m = np.zeros((len(actions), n_headings), dtype=np.float32)
    for a, h in heading_of.items():
        m[a, h] = 1.0
    return m

def expert_nll_terms(query_action_policy, heading, action, heading_matrix):
    """NLL sums of expert actions under pi(a|s); NaN rows have no policy, action index -1 is left out.

    Returns (action NLL sum, n actions used, heading NLL sum, n headings used, n actions without a policy).
    """
    qp = np.asarray(query_action_policy)
    has_policy = np.isfinite(qp).all(axis=1)
    ok_a = (action >= 0) & has_policy
    p_a = qp[np.flatnonzero(ok_a), action[ok_a]].astype(np.float64)
    ph = qp @ heading_matrix
    ok_h = np.isfinite(ph).all(axis=1)
    p_h = ph[np.flatnonzero(ok_h), heading[ok_h]].astype(np.float64)
    return (float(-np.sum(np.log(np.clip(p_a, 1e-12, None)))), int(ok_a.sum()),
            float(-np.sum(np.log(np.clip(p_h, 1e-12, None)))), int(ok_h.sum()), int((~has_policy).sum()))


#--------------------------------------------------
# 5 - Calculate the state transition probability.
#--------------------------------------------------
def get_stateTranTemplate(areaInfo, invalid_mask, actions, output_dir, block_size=500_000): 

    H, W, T, S = areaInfo
    num_actions = len(actions)

    # Get a segment from flat invalid_mask
    def get_flattened_slice(matrix, T0, S0, T1, S1):
        flattened = encoder.flatten_reward(matrix)
        start = (S0 * T + T0) * H * W
        end   = (S1 * T + T1) * H * W   # No include T1 and S1 self
        return flattened[start:end]

    season_valid_states = {}

    for s in range(S):

        # Set template base on valid state in t=0 and t=1
        base_valid_states = np.where(~get_flattened_slice(invalid_mask, 0, s, 2, s))[0]
        n_valid = len(base_valid_states)

        # Map global IDs to local IDs for this season.
        full_to_valid_xyt = -np.ones(H * W * 2, dtype=np.int64)
        full_to_valid_xyt[base_valid_states] = np.arange(n_valid, dtype=np.int64)

        # Decode base valid states to (y,x,t)
        valid_coords = []
        for i in base_valid_states:
            y, x, t = encoder.stateDecode3D(i, H, W)
            valid_coords.append((y, x, t))

        for a_idx, (dy, dx, dt, dseason) in enumerate(actions):
            rows, cols, data = [], [], []

            for start in range(0, n_valid, block_size):
                end = min(start + block_size, n_valid)
                block_coords = valid_coords[start:end]
                block_ids = base_valid_states[start:end]

                for (y, x, t), s_flat in zip(block_coords, block_ids):

                    if t == 1 and dt > 0:
                        continue

                    valid_src = full_to_valid_xyt[s_flat]
                    temp_targets = defaultdict(float)

                    ady, adx, adt, _ = actions[a_idx]
                    ny, nx, nt = y + ady, x + adx, t + adt

                    if 0 <= ny < H and 0 <= nx < W and 0 <= nt < 2:
                        if not invalid_mask[ny, nx, nt, s]:
                            s_next_flat = encoder.stateEncode3D(ny, nx, nt, H, W)
                            valid_dst = full_to_valid_xyt[s_next_flat]
                            if valid_dst >= 0:
                                temp_targets[valid_dst] = 1.0
                    else:
                        # Out of bounds: stay.
                        temp_targets[valid_src] = 1.0

                    total = sum(temp_targets.values())
                    if total > 0:
                        inv_total = 1.0 / total
                        for dst, p in temp_targets.items():
                            rows.append(valid_src)
                            cols.append(dst)
                            data.append(p * inv_total)

            mat = coo_matrix(
                (np.array(data, dtype=np.float32),
                 (np.array(rows, dtype=np.int64),
                  np.array(cols, dtype=np.int64))),
                shape=(n_valid, n_valid)
            ).tocsr()
            save_npz(os.path.join(output_dir, f"transition_template_action_{a_idx}_season_{s}.npz"), mat)

        season_valid_states[s] = base_valid_states

    return season_valid_states

def expand_stateTranTemplate_to_seasonBlocks(areaInfo, invalid_mask, actions, output_dir, season_valid_states, validTimeRange, block_rows): 

    H, W, T, S = areaInfo
    os.makedirs(os.path.join(output_dir, "transMatrixBlocks"), exist_ok=True)

    # Remove blocks of an earlier build: blocks are not always rewritten (e.g. fewer actions or a
    # different block size), and leftovers would be loaded together with the new ones
    stale = glob.glob(os.path.join(output_dir, "transMatrixBlocks", "transition_action_*_season_*_block_*.npz"))
    for f in stale:
        os.remove(f)
    if stale:
        print(f"Removed {len(stale)} transition blocks of an earlier build")

    for season in range(S):

        currentS = 1

        valid_mask = ~encoder.flatten_reward(invalid_mask[:,:,:,season:season+1])
        valid_states = np.where(valid_mask)[0]
        n_valid = len(valid_states)

        y, x, t, s = encoder.arrayDecode(valid_states, H, W, T)
        coords = np.stack([y, x, t, s], axis=1)

        full_to_valid = -np.ones(H * W * T * currentS, dtype=np.int64)
        full_to_valid[valid_states] = np.arange(n_valid, dtype=np.int64)

        for a_idx, (dy, dx, dt, dseason) in enumerate(actions):
            print(f"Expanding action {season} - {a_idx}")
            num_blocks = (n_valid + block_rows - 1) // block_rows

            # Transitions (rows local to the block, valid-state columns, probabilities) of one block.
            # A block without any transition for this action still gets an (empty) file below, so every
            # action has the same block list and no state silently loses its policy.
            def block_transitions(row_start, row_end):

                empty = (np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float32))
                block_coords = coords[row_start:row_end]
                ys, xs, ts, ss = block_coords[:, 0], block_coords[:, 1], block_coords[:, 2], block_coords[:, 3]

                season_mask = ss == 0
                if not np.any(season_mask):
                    return empty

                base_valid_states = season_valid_states[season]
                t_min, t_max = validTimeRange[season]
                if t_min == t_max:
                    return empty
                template = load_npz(os.path.join(output_dir, 
                                                 f"transition_template_action_{a_idx}_season_{season}.npz")).tocsr()

                valid_xy_to_full = np.array(base_valid_states, dtype=np.int64)
                full_to_valid_xy = -np.ones(H * W * 2, dtype=np.int64)
                full_to_valid_xy[base_valid_states] = np.arange(len(base_valid_states), dtype=np.int64)

                ys_s, xs_s, ts_s, ss_s = ys[season_mask], xs[season_mask], ts[season_mask], ss[season_mask]
                local_idx_s = np.nonzero(season_mask)[0]

                src_xy = np.where(
                    ts_s < t_max,
                    full_to_valid_xy[encoder.arrayEncode3D(ys_s, xs_s, np.zeros_like(ts_s), H, W)],
                    full_to_valid_xy[encoder.arrayEncode3D(ys_s, xs_s, np.ones_like(ts_s), H, W)]
                )

                valid_src_mask = src_xy >= 0
                if not np.any(valid_src_mask):
                    return empty

                valid_src_xy = src_xy[valid_src_mask]
                valid_local_idx = local_idx_s[valid_src_mask]
                valid_tgt_t = ts_s[valid_src_mask] + dt
                valid_tgt_s = ss_s[valid_src_mask] + dseason

                # Filter out-of-bounds entries.
                time_ok = (0 <= valid_tgt_t) & (valid_tgt_t < T)
                season_ok = (0 <= valid_tgt_s) & (valid_tgt_s < currentS)
                ok_mask = time_ok & season_ok
                if not np.any(ok_mask):
                    return empty

                valid_src_xy = valid_src_xy[ok_mask]
                valid_local_idx = valid_local_idx[ok_mask]
                valid_tgt_t = valid_tgt_t[ok_mask]
                valid_tgt_s = valid_tgt_s[ok_mask]

                row0 = template.indptr[valid_src_xy]
                row1 = template.indptr[valid_src_xy + 1]
                lengths = row1 - row0
                all_dst_indices = np.concatenate([template.indices[r0:r1] for r0, r1 in zip(row0, row1)])
                all_dst_probs = np.concatenate([template.data[r0:r1] for r0, r1 in zip(row0, row1)])
                all_rows = np.repeat(valid_local_idx, lengths)

                dst_flat_base = valid_xy_to_full[all_dst_indices]
                ny, nx, _ = encoder.arrayDecode3D(dst_flat_base, H, W)

                tgt_t_full = np.repeat(valid_tgt_t, lengths)
                tgt_s_full = np.repeat(valid_tgt_s, lengths)

                nid_full = encoder.arrayEncode(ny, nx, tgt_t_full, tgt_s_full, H, W, T)

                # Filter invalid states.
                # tgt_s_full is the local season index of this block (0); invalid_mask covers all S seasons,
                # so offset by the current season
                mask = (
                    (nid_full >= 0) & (nid_full < H * W * T * currentS) &
                    (~invalid_mask[ny, nx, tgt_t_full, season + tgt_s_full])
                )
                if not np.any(mask):
                    return empty

                dst_valid = full_to_valid[nid_full[mask]]
                good = dst_valid >= 0
                if not np.any(good):
                    return empty

                return all_rows[mask][good], dst_valid[good], all_dst_probs[mask][good].astype(np.float32)

            for b in range(num_blocks):
                row_start = b * block_rows
                row_end = min((b + 1) * block_rows, n_valid)

                rows_arr, cols_arr, data_arr = block_transitions(row_start, row_end)

                coo = coo_matrix((data_arr, (rows_arr, cols_arr)), shape=(row_end - row_start, n_valid)).tocsr()
                indptr = coo.indptr.astype(np.int64)
                indices = coo.indices.astype(np.int64)
                data_arr = coo.data.astype(np.float32)

                out_path = os.path.join(output_dir, "transMatrixBlocks",
                                        f"transition_action_{a_idx}_season_{season}_block_{b}.npz")
                np.savez_compressed(
                    out_path,
                    indptr=indptr, indices=indices, data=data_arr,
                    row_start=np.int64(row_start), row_end=np.int64(row_end),
                    ncols=np.int64(n_valid)
                )

#--------------------------------------------------
# 6 - Split the test set.
#--------------------------------------------------
def split_trainingSet_testSet(csv_path, root_dir, testSize, mode = None, seed = 42):

    # Split the data based on segment or individual (default)
    if mode is not None and mode == "segment":
        fieldName = 'tag-local-identifier'
    else:
        fieldName = 'individual-local-identifier'

    df = pd.read_csv(csv_path)
    traj_ids = df[fieldName].unique()

    # Fix the random seed to make sure the result can replicate
    rng = np.random.default_rng(seed)
    shuffled_ids = rng.permutation(traj_ids)

    # Split training and test set
    n_test = int(len(shuffled_ids) * testSize)
    test_ids = shuffled_ids[:n_test]
    train_ids = shuffled_ids[n_test:]
    test_df = df[df[fieldName].isin(test_ids)]
    train_df = df[df[fieldName].isin(train_ids)]

    train_dir = root_dir + "/train"
    test_dir = root_dir + "/test"
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    train_df.to_csv(os.path.join(train_dir, "train.csv"), index=False)
    test_df.to_csv(os.path.join(test_dir, "test.csv"), index=False)

# Split a validation set out of train.csv (by individual) into root_dir/val; call after split_trainingSet_testSet.
# With valSize None / 0 a stale val.csv is removed to avoid leakage from train.csv.
def split_trainingSet_validationSet(root_dir, valSize, mode = None, seed = 42):

    val_path = os.path.join(root_dir + "/val", "val.csv")
    if valSize is None or valSize <= 0:
        if os.path.exists(val_path):
            os.remove(val_path)
            print(f"Removed stale validation set: {val_path}")
        return

    if mode is not None and mode == "segment":
        fieldName = 'tag-local-identifier'
    else:
        fieldName = 'individual-local-identifier'

    train_path = os.path.join(root_dir + "/train", "train.csv")
    df = pd.read_csv(train_path)
    traj_ids = df[fieldName].unique()

    rng = np.random.default_rng(seed)
    shuffled_ids = rng.permutation(traj_ids)

    n_val = int(len(shuffled_ids) * valSize)
    val_ids = shuffled_ids[:n_val]
    train_ids = shuffled_ids[n_val:]
    val_df = df[df[fieldName].isin(val_ids)]
    train_df = df[df[fieldName].isin(train_ids)]

    val_dir = root_dir + "/val"
    os.makedirs(val_dir, exist_ok=True)
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(os.path.join(val_dir, "val.csv"), index=False)


#--------------------------------------------------
# Output layout of one task
#--------------------------------------------------
# Shared variables: <task>/maxEnt; results: <task>/maxEnt/model and <task>/maxEnt/model/<sub task>
SHARED_VARIABLE_NAMES = ["dict_features", "invalid_mask.npy", "feature_minmax.npy", "transMatrixBlocks"]
# Config keys the shared variables (and the train / test / val split) depend on
SHARED_CONFIG_KEYS = ["data_name", "dataset", "areaInfo", "time_str", "feature_list",
                      "actions", "angleNum", "stateTrans_block", "testSize", "valSize"]

def get_output_dirs(modelOutput_root_dir, task_name, irl_methodName, sub_task_name="", allow_legacy=True):

    # Return (shared_dir, method_dir, output_dir)
    # e.g. irl_methodName "/maxEnt/model" -> shared_dir <task>/maxEnt; without a parent folder ("/maxEnt") everything is in one folder
    method_dir = modelOutput_root_dir + task_name + irl_methodName
    output_dir = method_dir + (sub_task_name or "")
    method_parent = irl_methodName.rstrip("/").rsplit("/", 1)[0]
    shared_dir = modelOutput_root_dir + task_name + method_parent if method_parent else method_dir

    # Legacy layout: shared variables stored as real files inside the method folder
    if allow_legacy and shared_dir != method_dir:
        legacy_feat = os.path.join(method_dir, "dict_features")
        if (not os.path.exists(os.path.join(shared_dir, "dict_features"))
                and os.path.isfile(legacy_feat) and not os.path.islink(legacy_feat)):
            shared_dir = method_dir

    return shared_dir, method_dir, output_dir

def _shared_config_subset(config):
    # JSON round trip so tuples / lists and int / float compare the same as the saved file
    return json.loads(json.dumps({k: config.get(k) for k in SHARED_CONFIG_KEYS}))

def shared_variables_ready(shared_dir, config):

    # True if the shared variables exist and were built from the same config;
    # raise if they were built from a different one (existing results depend on them)
    cfg_path = os.path.join(shared_dir, "shared_config.json")
    if not os.path.exists(cfg_path):
        return False
    if not all(os.path.exists(os.path.join(shared_dir, name)) for name in SHARED_VARIABLE_NAMES):
        return False

    with open(cfg_path, "r", encoding="utf-8") as f:
        saved = json.load(f)
    current = _shared_config_subset(config)
    diff = [k for k in SHARED_CONFIG_KEYS if saved.get(k) != current.get(k)]
    if diff:
        raise ValueError(f"Shared variables in {shared_dir} were built with a different config ({', '.join(diff)}). "
                         f"Use another task_name, or set \"rebuild_shared\": 1 and re-create the variables of every method.")
    return True

def save_shared_config(shared_dir, config):

    with open(os.path.join(shared_dir, "shared_config.json"), "w", encoding="utf-8") as f:
        json.dump(_shared_config_subset(config), f, indent=2)

def get_checkpoint_path(output_dir):

    # Checkpoints live in <output_dir>/train; move one left by older versions (directly in output_dir)
    ckpt_dir = os.path.join(output_dir, "train")
    ckpt_path = os.path.join(ckpt_dir, "irl_checkpoint.pkl")
    legacy_path = os.path.join(output_dir, "irl_checkpoint.pkl")
    if not os.path.exists(ckpt_path) and os.path.exists(legacy_path):
        os.makedirs(ckpt_dir, exist_ok=True)
        os.replace(legacy_path, ckpt_path)
        print(f"[Checkpoint] Moved old checkpoint {legacy_path} -> {ckpt_path}")
    return ckpt_path
