#--------------------------------------------------
# This file achieve the following functions:
# 1 - Track data cleaning. 
# 2 - Extract stay poins.
# 3 - Split flight segment based on stopovers.
# 4 - Extract specific time period.
# 5 - Temporal resampling.
# 6 - Spatial discritization.
#--------------------------------------------------

# External libraries
import pandas as pd
import numpy as np
from pyproj import Transformer
from scipy.interpolate import interp1d
from scipy.spatial import cKDTree
import warnings
warnings.filterwarnings('ignore')
import xarray as xr
import subprocess
import platform
from geopy.distance import geodesic

#--------------------------------------------------
# 1 - Track data cleaning.
#--------------------------------------------------
# Remove points with low GPS satellite count
def remove_low_satelliteCounts(df):
    df = df[(df['gps-satellite-count'] > 3) | (df['gps-satellite-count'].isna())]
    df = df.drop_duplicates(subset=['tag-local-identifier', 'timestamp'])
    return df

# Filter GPS bursts for each track. Keep data with time difference greater than timeDiff.
def filter_gps_bursts(df, timeDiff):
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    df['time_diff'] = df.groupby('tag-local-identifier')['timestamp'].diff().dt.total_seconds()
    df = df[(df['time_diff'].isna()) | (df['time_diff'] > timeDiff)] # The first point is na

    df = df.reset_index(drop=True)

    return df

# Remove outlier locations
def remove_outlier_locations(df, minlon, minlat, maxlon, maxlat):
    return df[(df['location-long'] >= minlon) & (df['location-long'] <= maxlon) &
              (df['location-lat'] >= minlat) & (df['location-lat'] <= maxlat)]


# Filter tracks by flight speed
EARTH_RADIUS_M = 6_371_008.8

def haversine_m(lon1, lat1, lon2, lat2):
    """Scalar or array-wise Haversine distance in metres."""
    lon1, lat1, lon2, lat2 = map(np.asarray, (lon1, lat1, lon2, lat2))
    dlon = np.radians(lon2 - lon1)
    dlat = np.radians(lat2 - lat1)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))

def filter_by_flight_speed(flight_df, cutValue):

    df = flight_df.sort_values(["tag-local-identifier", "timestamp"]).copy()

    # Get next points
    df["lat_next"] = df.groupby("tag-local-identifier")["location-lat"].shift(-1)
    df["lon_next"] = df.groupby("tag-local-identifier")["location-long"].shift(-1)
    df["time_next"] = df.groupby("tag-local-identifier")["timestamp"].shift(-1)

    # Get time gap and displacement
    dt_s = (df["time_next"] - df["timestamp"]) / np.timedelta64(1, "s")
    lat1 = np.radians(df["location-lat"].values)
    lon1 = np.radians(df["location-long"].values)
    lat2 = np.radians(df["lat_next"].values)
    lon2 = np.radians(df["lon_next"].values)
    dist_m = haversine_m(lon1, lat1, lon2, lat2)

    # Calculate and filter flight speed
    speed = dist_m / dt_s
    speed[(dt_s <= 0) | np.isnan(dt_s)] = np.nan
    df["calSpeed"] = speed
    df = df[(df["calSpeed"] < cutValue) | (df["calSpeed"].isna())]

    # Remove temporary columns
    df = df.drop(columns=["lat_next", "lon_next", "time_next"])

    return df

# Remove cross population individuals
def remove_crossPopulationIDs(df):

    crossPopulationIDs = ["GWFG_2015_424", "X85_KOL_F", "X70_Janika_F", "GWFG_2018_473"]
    remove_ids = crossPopulationIDs
    mask = df['individual-local-identifier'].isin(remove_ids)
    df_keep = df[~mask].copy()
    df_remove = df[mask].copy()

    return df_keep, df_remove

# Remove overlap segments
def remove_overlapSegments(df):

    # Segments that overlap with other segments

    overlapIDs = ['GWFG_2018_464-1','GWFG_2018_464-5','GWFG_2018_464-9',
                  'X468_KOL_M-6','GWFG_2018_477-3','GWFG_2018_477-6',
                  'GWFG_2018_477-1','GWFG_2018_453-2','GWFG_2018_453-1',
                  'GWFG_2018_477-2','GWFG_2015_429-2','GWFG_2018_464-8','GWFG_2018_477-4']
    remove_ids = overlapIDs
    mask = df['tag-local-identifier'].isin(remove_ids)
    df_keep = df[~mask].copy()
    df_remove = df[mask].copy()

    return df_keep, df_remove

# Define the minimum time scale as seconds
def filter_time_to_second(df):
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['timestamp'] = df['timestamp'].dt.floor('S')
    return df

# Make raw data to standard dataset
def make_rawData_2_standardFormat(input_csv, currentFile):

    # Map for remove and rename fileds
    if currentFile == 0:
        field_map = {
            'timestamp':'event-id',
            'sensor_type_id':'individual-local-identifier',
            'gps_fix_type':'gps-maximum-signal-strength',
            'gps_maximum_signal_strength':'gps-satellite-count',
            'gps_satellite_count':'gps-time-to-fix',
            'gps_time_to_fix':'ground-speed',
            'ground_speed':'heading',
            'heading':'height-above-msl',
            'import_marked_outlier':'location-error-numerical',
            'manually_marked_outlier':'timestamp',
            'visible':'location-long',
            'geometry':'location-lat'
            }
    elif currentFile == 1:
        field_map = {
            'timestamp':'event-id',
            'sensor_type_id':'individual-local-identifier',
            'gps_hdop':'gps-maximum-signal-strength',
            'gps_maximum_signal_strength':'gps-satellite-count',
            'gps_satellite_count':'gps-time-to-fix',
            'gps_time_to_fix':'ground-speed',
            'ground_speed':'heading',
            'heading':'height-above-msl',
            'light_level':'location-error-numerical',
            'tag_voltage':'timestamp',
            'visible':'location-long',
            'geometry':'location-lat'
            }
    elif currentFile == 2:
        field_map = {
            'timestamp':'event-id',
            'sensor_type_id':'individual-local-identifier',
            'gps_fix_type':'gps-maximum-signal-strength',
            'gps_maximum_signal_strength':'gps-satellite-count',
            'gps_satellite_count':'gps-time-to-fix',
            'gps_time_to_fix':'ground-speed',
            'ground_speed':'heading',
            'heading':'height-above-msl',
            'import_marked_outlier':'location-error-numerical',
            'location_error_numerical':'timestamp',
            'visible':'location-long',
            'geometry':'location-lat'
            }

    dfs = []
    for chunk in pd.read_csv(input_csv, chunksize=200_000, encoding="utf-8"):

        # ---Remove redundant fileds---
        cols_to_keep = [c for c in field_map if c in chunk.columns]
        chunk = chunk[cols_to_keep]

        # ---Rename fiedls---
        chunk = chunk.rename(columns=field_map)

        # ---Clean lon lat fields---
        if "location-long" in chunk.columns:
            chunk["location-long"] = (
                chunk["location-long"]
                .astype(str)
                .str.removeprefix("c(")
            )

        if "location-lat" in chunk.columns:
            chunk["location-lat"] = (
                chunk["location-lat"]
                .astype(str)
                .str.removesuffix(")")
            )

        # ---Remove point with missing / wrong time format---
        chunk["timestamp"] = pd.to_datetime(chunk["timestamp"], errors="coerce")
        chunk["timestamp"] = chunk["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")

        # Delete error point
        chunk = chunk.dropna(subset=["timestamp"])

        dfs.append(chunk)

    df = pd.concat(dfs, ignore_index=True)

    # ---Add tag-local-identifier field---
    df["tag-local-identifier"] = df["individual-local-identifier"]

    return df

def make_rawData_2_standardDataset(input_csv_list):

    all_dfs = []

    for i, input_csv in enumerate(input_csv_list):
        df = make_rawData_2_standardFormat(input_csv, i)
        all_dfs.append(df)

    merged_df = pd.concat(all_dfs, ignore_index=True)

    return merged_df

#--------------------------------------------------
# 2 - Extract stay poins.
#--------------------------------------------------
# Core geometry helpers  (mirrors R's geosphere::distHaversine & robustCircle95)
def robust_circle(lon_arr, lat_arr, coverage=0.95):
    """
    Port of R's robustCircle95.
    Returns dict with centerLon, centerLat, radius (m), inlier_mask (bool array).
    """
    n = len(lon_arr)
    if n == 0:
        return None
    if n == 1:
        return dict(centerLon=lon_arr[0], centerLat=lat_arr[0],
                    radius=0.0, inlier_mask=np.array([True]))

    # First-pass centre: median of all points
    c0_lon = np.median(lon_arr)
    c0_lat = np.median(lat_arr)

    dists = haversine_m(c0_lon, c0_lat, lon_arr, lat_arr)

    # Keep the closest `coverage` fraction
    keep_n = max(1, int(np.floor(coverage * n)))
    sorted_idx = np.argsort(dists)
    inlier_idx = sorted_idx[:keep_n]

    # Second-pass centre: median of inliers
    c_lon = np.median(lon_arr[inlier_idx])
    c_lat = np.median(lat_arr[inlier_idx])

    final_dists = haversine_m(c_lon, c_lat,
                               lon_arr[inlier_idx], lat_arr[inlier_idx])

    inlier_mask = np.zeros(n, dtype=bool)
    inlier_mask[inlier_idx] = True

    return dict(centerLon=c_lon, centerLat=c_lat,
                radius=float(np.max(final_dists)),
                inlier_mask=inlier_mask)

# Validity check for slide window method
def _is_valid_stop(i, j, lon, lat, ts_num, min_time_s, max_radius_m, coverage):
    """Return True if points [i..j] (inclusive) form a valid stopover."""
    if j <= i or j >= len(lon):
        return False
    if (ts_num[j] - ts_num[i]) < min_time_s:
        return False

    circle = robust_circle(lon[i:j + 1], lat[i:j + 1], coverage)
    if circle is None or circle["radius"] > max_radius_m:
        return False

    # Last point must also be within the circle
    last_dist = haversine_m(circle["centerLon"], circle["centerLat"],
                             lon[j], lat[j])
    return last_dist <= max_radius_m

# Stopover detection
def detect_stopovers(lon, lat, timestamp,
                     min_time_s, max_radius_m, coverage=0.95, step_size=1):

    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    timestamp = np.asarray(timestamp)
    ts_num = timestamp.astype("int64") / 1e9  # → seconds since epoch

    n = len(lon)
    stopovers = []
    i = 0

    while i < n - 1:
        # Advance jLow until time span >= min_time_s
        jLow = i + 1
        while jLow < n and (ts_num[jLow] - ts_num[i]) < min_time_s:
            jLow += step_size
        if jLow >= n:
            break

        # Quick spatial pre-filter (mirrors R's 2*max_radius guard)
        if haversine_m(lon[i], lat[i], lon[jLow], lat[jLow]) > 2 * max_radius_m:
            i += 1
            continue

        # Binary search for the furthest valid j
        valid_j = -1
        lo, hi = jLow, n - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if _is_valid_stop(i, mid, lon, lat, ts_num,
                               min_time_s, max_radius_m, coverage):
                valid_j = mid
                lo = mid + 1
            else:
                hi = mid - 1

        if valid_j > i:
            sub_lon = lon[i:valid_j + 1]
            sub_lat = lat[i:valid_j + 1]
            circle = robust_circle(sub_lon, sub_lat, coverage)

            # Global indices of inliers
            global_inlier_idx = np.where(circle["inlier_mask"])[0] + i
            start_idx = int(global_inlier_idx.min())

            stopovers.append({
                "timestamp.arrival":   timestamp[start_idx],
                "timestamp.departure": timestamp[valid_j],
                "duration":            (ts_num[valid_j] - ts_num[start_idx]) / 86400,  # days
                "location-lat":        circle["centerLat"],
                "location-long":       circle["centerLon"],
                "radius":              circle["radius"],
                "n_points":            int(circle["inlier_mask"].sum()),
            })
            i = valid_j + 1
        else:
            i += 1

    return pd.DataFrame(stopovers)

# Time-range filter
def in_time_ranges(dt, time_ranges):

    m, d = dt.month, dt.day
    for m1, d1, m2, d2 in time_ranges:
        if (m > m1 or (m == m1 and d >= d1)) and \
           (m < m2 or (m == m2 and d <= d2)):
            return True
    return False

def remove_overlapping_short_stopovers(stay_result: pd.DataFrame) -> pd.DataFrame:
    if stay_result.empty:
        return stay_result

    stopovers   = stay_result[stay_result["stop.type"] == "Stopover"]
    short_stops = stay_result[stay_result["stop.type"] == "Short_Stopover"]

    if stopovers.empty or short_stops.empty:
        return stay_result

    # Check overlaps with vectorized operations after forming the Cartesian product.
    ss = short_stops[["timestamp.arrival", "timestamp.departure"]].copy()
    so = stopovers [["timestamp.arrival", "timestamp.departure"]].copy()

    ss["_key"] = 1
    so["_key"] = 1
    cross = ss.merge(so, on="_key", suffixes=("_ss", "_so")).drop(columns="_key")

    overlap_mask = (
        (cross["timestamp.arrival_ss"]  <= cross["timestamp.departure_so"]) &
        (cross["timestamp.departure_ss"] >= cross["timestamp.arrival_so"])
    )
    overlapping_arrivals = set(cross.loc[overlap_mask, "timestamp.arrival_ss"])

    idx_to_drop = short_stops[
        short_stops["timestamp.arrival"].isin(overlapping_arrivals)
    ].index

    return stay_result.drop(index=idx_to_drop).reset_index(drop=True)

# Per-bird stopover extraction
def detect_stayPoints_and_filter_segments(df, rules):

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    all_stays = []
    used_index = set()

    for stay_type, rule in rules.items():
        duration_days = rule["duration"]
        min_time_s    = duration_days * 86400 # convert days → seconds
        max_radius_m  = rule["radius"]
        time_ranges   = rule["timeRange"]
        coverage      = rule.get("coverage", 0.95)
        step_size     = rule.get("step_size", 1)

        # --Temporal filter--
        mask = df["timestamp"].apply(lambda x: in_time_ranges(x, time_ranges))
        df_time = df[mask].sort_values("timestamp").reset_index(drop=False)
        if len(df_time) == 0:
            continue

        # --Sliding-window detection--
        stay_df_raw = detect_stopovers(
            lon        = df_time["location-long"].values,
            lat        = df_time["location-lat"].values,
            timestamp  = df_time["timestamp"].values,
            min_time_s = min_time_s,
            max_radius_m = max_radius_m,
            coverage   = coverage,
            step_size  = step_size,
        )

        if stay_df_raw.empty:
            continue

        # --Get stay points--
        for _, stay_row in stay_df_raw.iterrows():
            # Find original df rows that fall within this stopover's time window
            in_stop = df_time[
                (df_time["timestamp"] >= stay_row["timestamp.arrival"]) &
                (df_time["timestamp"] <= stay_row["timestamp.departure"])
            ]
            used_index.update(in_stop["index"].tolist())  # 'index' = original df index

            all_stays.append({
                "stop.type":            stay_type,
                "timestamp.arrival":    stay_row["timestamp.arrival"],
                "timestamp.departure":  stay_row["timestamp.departure"],
                "duration":             stay_row["duration"],
                "location-lat":         stay_row["location-lat"],
                "location-long":        stay_row["location-long"],
                "n_points":             stay_row["n_points"],
            })

    stay_result = pd.DataFrame(all_stays)

    # Remove overlap part
    stay_result = remove_overlapping_short_stopovers(stay_result)

    # --Get flight segments (points not in any stopover)--
    flight_df = df.loc[~df.index.isin(used_index)].copy()

    return flight_df, stay_result

# Main function
def extract_stayPoints(csv_path):

    df = pd.read_csv(csv_path)

    # ── Define stop rules (time ranges & ecological thresholds unchanged) ──────
    rules = {
        # ≥ 2 days within 30 km radius, during spring & autumn migration
        "Stopover": {
            "duration":  2,
            "radius":    30_000,
            "timeRange": [[3, 1, 6, 1], [8, 15, 11, 15]],
            "coverage":  0.95,
            "step_size": 1,
        },
        # Short stopover
        "Short_Stopover": {
            "duration":  1 / 6,
            "radius":    10_000,
            "timeRange": [[3, 1, 6, 1], [8, 15, 11, 15]],
            "coverage":  0.95,
            "step_size": 1,
        }
    }

    all_stay_results   = []
    all_flight_results = []

    for bird_id, sub_df in df.groupby("tag-local-identifier"):
        flight_df, stay_df = detect_stayPoints_and_filter_segments(sub_df, rules)

        stay_df["tag-local-identifier"]   = bird_id
        flight_df["tag-local-identifier"] = bird_id

        all_stay_results.append(stay_df)
        all_flight_results.append(flight_df)

    stay_result   = pd.concat(all_stay_results,   ignore_index=True)
    flight_result = pd.concat(all_flight_results, ignore_index=True)

    return flight_result, stay_result

#--------------------------------------------------
# 3 - Split flight segment based on stayPoints + NSD.
#--------------------------------------------------
# --- For stopover segmentation ---
def _apply_stopover_segmentation(df_flight, stopoverFile):

    df_stopover = pd.read_csv(stopoverFile)
    df_stopover['timestamp.departure'] = pd.to_datetime(df_stopover['timestamp.departure'])

    new_segment_ids = []

    for bird_id, flight_sub in df_flight.groupby('tag-local-identifier'):
        flight_sub = flight_sub.sort_values('timestamp')
        stop_sub = df_stopover[df_stopover['tag-local-identifier'] == bird_id]

        if stop_sub.empty:
            segment_index = np.ones(len(flight_sub), dtype=int)
        else:
            split_times = stop_sub['timestamp.departure'].dropna().sort_values().values
            tmin, tmax = flight_sub['timestamp'].min(), flight_sub['timestamp'].max()
            split_times = split_times[(split_times > tmin) & (split_times < tmax)]

            if len(split_times) == 0:
                segment_index = np.ones(len(flight_sub), dtype=int)
            else:
                segment_index = np.searchsorted(
                    split_times, 
                    flight_sub['timestamp'].values, 
                    side='right'
                ) + 1

        new_segment_ids.extend([f"{bird_id}-S{i}" for i in segment_index])

    df_flight['segment_id'] = new_segment_ids
    return df_flight

def _check_time_gap(seg_df, time_gap_cutoff, distance_cutoff):

    # return True: Remain the segment
    # return False: Remove the segment

    # Remove first and last points
    if len(seg_df) < 4:
        return False  # For too short segments
    inner_df = seg_df.iloc[1:-1].copy().reset_index(drop=True)
    n = len(inner_df)

    # Get time gap and displacement between two consecutive points
    time_diffs_min = inner_df['timestamp'].diff().dt.total_seconds().iloc[1:] / 60

    distances_km = []
    for i in range(1, n):
        prev = (inner_df['location-lat'].iloc[i-1], inner_df['location-long'].iloc[i-1])
        curr = (inner_df['location-lat'].iloc[i],   inner_df['location-long'].iloc[i])
        distances_km.append(geodesic(prev, curr).km)

    time_diffs_min = np.array(time_diffs_min)
    distances_km   = np.array(distances_km)

    max_time_interval = np.max(time_diffs_min)

    # Situation 1: max_time_interval < time_gap_cutoff, remain
    if max_time_interval <= time_gap_cutoff:
        return True

    # If max_time_interval > time_gap_cutoff
    long_gap_mask          = time_diffs_min > time_gap_cutoff
    long_gap_and_dist_mask = long_gap_mask & (distances_km > distance_cutoff)

    # Situation 2: max_time_interval > time_gap_cutoff and distances_km < distance_cutoff, remain
    if not np.any(long_gap_and_dist_mask):
        return True

    # Situation 3: max_time_interval > time_gap_cutoff and distances_km > distance_cutoff, remove
    time_gap_for_long_displacement = np.max(time_diffs_min[long_gap_and_dist_mask])

    if time_gap_for_long_displacement < time_gap_cutoff:
        return True
    else:
        return False

# --- For NSD segmentation ---
def _apply_nsd_filtering(df_flight, net_displacement, time_gap, time_gap_displacement):

    valid_segments = []

    for seg_id, seg_df in df_flight.groupby('segment_id'):

        # Only process flight segments
        if 'is_flight' in seg_df.columns and not seg_df['is_flight'].iloc[0]:
            continue

        # ---Filter segments based on time gap between two consecutive points---
        if not _check_time_gap(seg_df, time_gap, time_gap_displacement):
            continue

        # ---Filter segments based on net displacement---
        # Calculate net displacement
        start = (seg_df.iloc[0]['location-lat'], 
                 seg_df.iloc[0]['location-long'])
        end = (seg_df.iloc[-1]['location-lat'], 
               seg_df.iloc[-1]['location-long'])
        net_disp_km = geodesic(start, end).km
        if not (net_disp_km >= net_displacement):
            continue

        valid_segments.append(seg_df.copy())

    if len(valid_segments) == 0:
        return pd.DataFrame(columns=df_flight.columns)

    df_result = pd.concat(valid_segments, ignore_index=True)
    df_result = df_result.sort_values(['segment_id', 'timestamp']).reset_index(drop=True)

    return df_result

# -- Re ID --
def _reassign_segment_ids(df_flight):

    if len(df_flight) == 0:
        return df_flight

    # Classify use original bird_id
    result_dfs = []

    # Extract original bird_id (Remove segment suffix)
    df_flight['original_bird_id'] = df_flight['segment_id'].str.split('-').str[0]

    for bird_id, bird_df in df_flight.groupby('original_bird_id'):

        seg_count = 1
        for seg_id, seg_df in bird_df.groupby('segment_id'):
            seg_df = seg_df.copy()
            seg_df['tag-local-identifier'] = f"{bird_id}-{seg_count}"
            seg_count += 1
            result_dfs.append(seg_df)

    df_result = pd.concat(result_dfs, ignore_index=True)
    df_result = df_result.sort_values(
        ['tag-local-identifier', 'timestamp']
    ).reset_index(drop=True)

    # Clean temporary column
    df_result = df_result.drop(columns=['segment_id', 'original_bird_id'], errors='ignore')

    return df_result

# -- Main function --
def split_flight_segment(flightFile, stopoverFile):

    # CSV input
    df_flight = pd.read_csv(flightFile)
    df_flight['timestamp'] = pd.to_datetime(df_flight['timestamp'])
    df_flight = df_flight.sort_values(['tag-local-identifier', 'timestamp']).reset_index(drop=True)

    # Index for each new segment
    df_flight['segment_id'] = df_flight['tag-local-identifier']

    # Split based on stopovers
    df_flight = _apply_stopover_segmentation(df_flight, stopoverFile)

    # Split based on NSD
    net_displacement = 150 # Total displacement
    time_gap = 2 * 60 # 2 hours threshold
    time_gap_displacement = 30 # 30 km limit (Remove segment only when gap > 2h and displacement > 30km)
    df_flight = _apply_nsd_filtering(df_flight,
                                     net_displacement, time_gap, time_gap_displacement)

    # Re index all segments
    df_flight = _reassign_segment_ids(df_flight)

    return df_flight


#--------------------------------------------------
# 4 - Extract specific time period.
#--------------------------------------------------
# Extract specific discrete time range
def extract_specific_time_data(flightPath, 
                               task_temporalRange,
                               springRange, autumnRange):

    tracking_data = pd.read_csv(flightPath)

    tracking_data['timestamp'] = pd.to_datetime(tracking_data['timestamp'])

    # ---Filter spring and autumn seasons---
    specific_season_data = tracking_data[
            (((tracking_data['timestamp'].dt.month == springRange[0]) & (tracking_data['timestamp'].dt.day >= springRange[1])) |
             ((tracking_data['timestamp'].dt.month > springRange[0]) & (tracking_data['timestamp'].dt.month < springRange[2])) |
             ((tracking_data['timestamp'].dt.month == springRange[2]) & (tracking_data['timestamp'].dt.day <= springRange[3]))) 
             |
            (((tracking_data['timestamp'].dt.month == autumnRange[0]) & (tracking_data['timestamp'].dt.day >= autumnRange[1])) |
             ((tracking_data['timestamp'].dt.month > autumnRange[0]) & (tracking_data['timestamp'].dt.month < autumnRange[2])) |
             ((tracking_data['timestamp'].dt.month == autumnRange[2]) & (tracking_data['timestamp'].dt.day <= autumnRange[3])))
             ]

    # ---Filter task temporal range---
    # Process multi temporal ranges
    temporal_ranges = [
        (pd.to_datetime(start, dayfirst=True), pd.to_datetime(end, dayfirst=True))
        for start, end in task_temporalRange
    ]

    # Create mask for multi ranges
    mask = pd.Series(False, index=specific_season_data.index)
    for startDate, endDate in temporal_ranges:
        mask |= (specific_season_data['timestamp'] >= startDate) & (specific_season_data['timestamp'] <= endDate)

    specific_tracking_data = specific_season_data[mask]

    return specific_tracking_data

#--------------------------------------------------
# 5 - Temporal resampling.
#--------------------------------------------------
def round_to_nearestFreqHour(timestamp, freq):

    # Define standard hours
    standard_hours = list(range(0, 24, int(freq.replace('H', ''))))

    # Get current actual hour
    current_hour = timestamp.hour

    # Find the nearest standard hour
    nearest_hour = min(standard_hours, key=lambda x: abs(x - current_hour))
    if abs(current_hour - nearest_hour) >= 2 and current_hour > nearest_hour:
        next_hours = [h for h in standard_hours if h > current_hour]
        if next_hours:
            nearest_hour = min(next_hours)
        else:
            nearest_hour = 0
            timestamp = timestamp + pd.Timedelta(days=1)

    # Create new timestamp
    rounded_time = timestamp.replace(hour=nearest_hour, minute=0, second=0, microsecond=0)

    return rounded_time

# Discrete timestamp to time_freq scale
def temporal_resampling(flightPath, time_str, springRange, autumnRange, time_freq):

    # ---File preparation---
    # Read flight segment CSV
    df = pd.read_csv(flightPath)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    grouped = df.groupby('tag-local-identifier')
    resampled_data = []

    # ---Lon lat alt resampling---
    # Interpolate lon lat alt in 1h scale
    for id, group in grouped:

        # Only choose points more than 1
        if len(group) <= 1:
            continue

        individual_id = group['individual-local-identifier'].iloc[0]

        group = group.sort_values('timestamp')
        min_time = round_to_nearestFreqHour(group['timestamp'].min(), time_freq)
        max_time = round_to_nearestFreqHour(group['timestamp'].max(), time_freq)
        new_index = pd.date_range(start=min_time, end=max_time, freq=time_freq)

        # Transform time to num value
        time_numeric = group['timestamp'].astype(np.int64)
        new_time_numeric = new_index.astype(np.int64)

        # Linear interpolation of lon lat alt
        interp_lon = interp1d(time_numeric, group['location-long'], kind='linear', fill_value='extrapolate')
        interp_lat = interp1d(time_numeric, group['location-lat'], kind='linear', fill_value='extrapolate')
        interp_alt = interp1d(time_numeric, group['height-above-msl'], kind='linear', fill_value='extrapolate')
        new_lon = interp_lon(new_time_numeric)
        new_lat = interp_lat(new_time_numeric)
        new_alt = interp_alt(new_time_numeric)

        temp_df = pd.DataFrame({
            'tag-local-identifier': id,
            'individual-local-identifier': individual_id,
            'time_grid': new_index,
            'location-long': new_lon,
            'location-lat': new_lat,
            'height-above-msl': new_alt
        })

        resampled_data.append(temp_df)

    result = pd.concat(resampled_data, ignore_index=True) if resampled_data else pd.DataFrame()

    # Create season grid
    def assign_season_id(dt):
        year_offset = dt.year % 100
        if dt.month >= autumnRange[0]:
            return year_offset * 10 + 2
        elif dt.month >= springRange[0]:
            return year_offset * 10 + 1
        else:
            return pd.NA
    result['season_grid'] = result['time_grid'].apply(assign_season_id)

    all_season_grid = []
    for i in range(len(time_str)):
        single_season = pd.to_datetime(time_str[i][0], dayfirst=True)
        single_season_grid = assign_season_id(single_season)
        all_season_grid.append(single_season_grid)

    # Create index for season grid based on time_str (To avoid season with no data in time_str)
    unique_sorted = sorted(set(all_season_grid))
    value_map = {val: i for i, val in enumerate(unique_sorted)}
    result['season_grid_index'] = result['season_grid'].map(value_map)

    # Create index for each resample timestamp
    def find_nearest_index(array, value):
        array = pd.to_datetime(array)  # Make sure the array is pandas time array
        value = pd.to_datetime(value)  # Make sure the value is Timestamp
        time_deltas = np.abs((array - value) / np.timedelta64(1, 's'))  # Convert to second
        return time_deltas.argmin()
    def get_time_index(row):
        x = int(row['season_grid_index'])
        start_time = pd.to_datetime(time_str[x][0], dayfirst=True)
        end_time = pd.to_datetime(time_str[x][1], dayfirst=True)
        time_vals = pd.date_range(start=start_time, end=end_time, freq=time_freq)
        return find_nearest_index(time_vals, pd.to_datetime(row['time_grid']))
    result['time_grid_index'] = result.apply(get_time_index, axis=1)

    return result


#--------------------------------------------------
# 6 - Spatial discritization.
#--------------------------------------------------
# Discrete tracks to specific res grid, and set each track grid a timestamp.
def open_csv_in_excel(input_path):
    if platform.system() == 'Windows':
        try:
            subprocess.Popen(['start', 'excel', input_path], shell=True)
        except FileNotFoundError:
            print("Can not find excel")
    else:
        print("Can not find excel")

def compute_bearingSpeed_metrics(group):

    group = group.reset_index(drop=True)

    # --Movement direction under proj xy--
    dx = group['x_grid_index'].shift(-1) - group['x_grid_index']
    dy = group['y_grid_index'] - group['y_grid_index'].shift(-1) # y grid index increases from north
    proj_bearing = np.degrees(np.arctan2(dx, dy))  # atan2(Δx, Δy)
    proj_bearing = (proj_bearing + 360) % 360 # Transform to 0-360

    # If dx and dy all 0, set as -1
    same_pos_mask = (dx.fillna(0) == 0) & (dy.fillna(0) == 0)
    proj_bearing[same_pos_mask] = -1

    # --Movement direction under lon lat--
    def calc_geo_bearing(lat1, lon1, lat2, lon2):
        # Degree to rad
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        dlon = lon2 - lon1
        x = np.sin(dlon) * np.cos(lat2)
        y = np.cos(lat1)*np.sin(lat2) - np.sin(lat1)*np.cos(lat2)*np.cos(dlon)
        bearing = np.degrees(np.arctan2(x, y))
        return (bearing + 360) % 360

    geo_bearing = []
    for i in range(len(group)):
        if i < len(group) - 1:
            lat1, lon1 = group.loc[i, ['location-lat', 'location-long']]
            lat2, lon2 = group.loc[i+1, ['location-lat', 'location-long']]
            # If dlon and dlat all 0, set as -1
            if np.isclose(lat1, lat2) and np.isclose(lon1, lon2):
                geo_bearing.append(-1)
            else:
                geo_bearing.append(calc_geo_bearing(lat1, lon1, lat2, lon2))
        else:
            geo_bearing.append(-1)

    # --Speed under lon lat time--
    speed = []
    for i in range(len(group)):
        if i < len(group)-1:
            coord1 = (group.loc[i,'location-lat'], group.loc[i,'location-long'])
            coord2 = (group.loc[i+1,'location-lat'], group.loc[i+1,'location-long'])
            dist_m = geodesic(coord1, coord2).meters
            dt = (group.loc[i+1,'time_interp'] - group.loc[i,'time_interp']).total_seconds()
            spd = dist_m / dt if dt > 0 else np.nan
            speed.append(spd)
        else:
            speed.append(0)

    group['proj_bearing'] = proj_bearing
    group['geo_bearing'] = geo_bearing
    group['speed'] = speed


    return group

# Main processing
def spatialDiscrete(track_csv, ref_nc, spatialRes):

    # Read the track original csv , format = '%d/%m/%Y %H:%M'
    traj_df = pd.read_csv(track_csv)
    traj_df['time_grid'] = pd.to_datetime(traj_df['time_grid'])

    # Create another column to fill interpolated time
    traj_df['time_interp'] = traj_df['time_grid']

    env_ds = xr.open_dataset(ref_nc)
    x_coords = env_ds['x'].values
    y_coords = env_ds['y'].values
    grid_x, grid_y = np.meshgrid(x_coords, y_coords)
    grid_points = np.vstack([grid_x.ravel(), grid_y.ravel()]).T
    grid_tree = cKDTree(grid_points)

    # Define target crs
    target_crs = "+proj=lcc +lat_1=75 +lat_2=50 +lat_0=61 +lon_0=57.5 +x_0=5000000 " \
    "+y_0=5000000 +ellps=GRS80 +towgs84=0,0,0,0,0,0,0 +units=m +no_defs"
    # Transform track's wgs84 coordinates to target crs
    transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
    traj_df[['x', 'y']] = traj_df.apply(lambda row: pd.Series(transformer.transform(row['location-long'], row['location-lat'])), axis=1)

    # ---Discrete track points to the nearest grid points---
    def find_nearest_grid_idx(x, y):
         dist, idx = grid_tree.query([x, y])
         return grid_points[idx][0], grid_points[idx][1]
    traj_df[['x_grid', 'y_grid']] = traj_df.apply(lambda row: pd.Series(find_nearest_grid_idx(row['x'], row['y'])), axis=1)

    # ---Interpolate tracks to fill grids between original points---
    def interpolate_trajectory(group, spatialRes = spatialRes):
        new_rows = []
        group = group.sort_values('time_grid').reset_index(drop=True)
        for i in range(len(group) - 1):
            p1, p2 = group.iloc[i], group.iloc[i+1]

            dx = p2['x_grid'] - p1['x_grid']
            dy = p2['y_grid'] - p1['y_grid']
            grid_dist = np.sqrt(dx**2 + dy**2) # Use Euclidean dis to split fill points
            grid_jump = max(abs(dx), abs(dy)) # Use manhattan dis to check whether multi steps is needed
            steps = int(np.ceil(grid_dist / spatialRes))

            # Check whether current track points need interpolation
            if grid_jump > spatialRes:
                for j in range(1, steps):
                    frac = j / steps
                    interp_time = p1['time_grid'] + frac * (p2['time_grid'] - p1['time_grid'])
                    # Set a grid time for current interped point 
                    if frac < 0.5:
                        grid_time = p1['time_grid']
                        grid_time_index = p1['time_grid_index']
                        season_grid = p1['season_grid']
                        season_grid_index = p1['season_grid_index']
                    else:
                        grid_time = p2['time_grid']
                        grid_time_index = p2['time_grid_index']
                        season_grid = p2['season_grid']
                        season_grid_index = p2['season_grid_index']

                    interp_height = p1['height-above-msl'] + frac * (p2['height-above-msl'] - p1['height-above-msl'])
                    interp_x = p1['x'] + frac * dx
                    interp_y = p1['y'] + frac * dy
                    xg, yg = find_nearest_grid_idx(interp_x, interp_y)
                    new_rows.append({
                        'tag-local-identifier': p1['tag-local-identifier'],
                        'individual-local-identifier': p1['individual-local-identifier'],
                        'time_interp': interp_time,
                        'time_grid': grid_time,
                        'time_grid_index': grid_time_index,
                        'season_grid': season_grid,
                        'season_grid_index': season_grid_index,
                        'height-above-msl': interp_height,
                        'x': interp_x,
                        'y': interp_y,
                        'x_grid': xg,
                        'y_grid': yg,
                        'interpolated': True
                    })
        return pd.concat([group, pd.DataFrame(new_rows)], ignore_index=True).sort_values('time_interp')
    traj_df['interpolated'] = False
    valid_df = traj_df.groupby('tag-local-identifier').filter(lambda g: len(g) >= 2) # Remove tracks with only 1 point
    result_df = valid_df.groupby('tag-local-identifier').apply(interpolate_trajectory).reset_index(drop=True)

    # Make sure all interpolated time have a standard time format (remove ns)
    time_series_int = pd.Series(pd.to_datetime(result_df['time_interp']))
    result_df['time_interp'] = time_series_int.apply(lambda x: x.strftime('%d/%m/%Y  %H:%M:%S'))
    result_df['time_interp'] = pd.to_datetime(result_df['time_interp'], format = '%d/%m/%Y  %H:%M:%S')
    time_series_grid = pd.Series(pd.to_datetime(result_df['time_grid']))
    result_df['time_grid'] = time_series_grid.apply(lambda x: x.strftime('%d/%m/%Y  %H:%M:%S'))
    result_df['time_grid'] = pd.to_datetime(result_df['time_grid'], format = '%d/%m/%Y  %H:%M:%S')

    # ---Create index for each xy grid---
    def find_nearest_index(array, value):
        array = np.asarray(array)
        idx = (np.abs(array - value)).argmin()
        return idx
    result_df['x_grid_index'] = result_df['x_grid'].apply(lambda x: find_nearest_index(x_coords, x))
    result_df['y_grid_index'] = result_df['y_grid'].apply(lambda y: find_nearest_index(y_coords, y))

    # ---Calculate bearing and speed for each trajectory---
    # Transform fill points' coordinates to wgs84 (for angle calculation)
    transformer = Transformer.from_crs(target_crs, "EPSG:4326", always_xy=True)
    result_df[['location-long', 'location-lat']] = result_df.apply(lambda row: pd.Series(transformer.transform(row['x'], row['y'])), axis=1)

    # Execute calculation
    result_df = result_df.groupby('tag-local-identifier', group_keys=False).apply(compute_bearingSpeed_metrics)

    # ---Remove overlap dependent segments---
    keep_df, remove_df = remove_overlapSegments(result_df)

    # ---Save result as csv file---
    keep_df.sort_values(['tag-local-identifier', 'time_interp'], inplace=True)
    remove_df.sort_values(['tag-local-identifier', 'time_interp'], inplace=True)

    return keep_df, remove_df
