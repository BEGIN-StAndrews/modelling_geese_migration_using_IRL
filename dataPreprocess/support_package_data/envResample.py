#--------------------------------------------------
# This file achieve the following functions:
# 1 - Wind resampling.
# 2 - Geomagnetic annotation.
# 3 - Distance resampling.
# 4 - DEM and land-sea mask resampling.
# 5 - Distance to inland water creation.
# 6 - Data aggregation and post-processing.
# 7 - Buffer creation.
#--------------------------------------------------

# External libraries
import xarray as xr
import numpy as np
import pandas as pd
from pyproj import Transformer
import os
import re
from collections import defaultdict
import gc
import warnings
warnings.filterwarnings('ignore')
import pyproj
import geopandas as gpd
from rasterio import features
from rasterio.transform import from_origin
from pyproj import CRS
from datetime import datetime
from rasterio.warp import Resampling
from matplotlib.path import Path
from sklearn.neighbors import BallTree
import rioxarray

#--------------------------------------------------
# 1 - Wind resampling.
#--------------------------------------------------
def reproject_var(da, target_crs, target_resolution):
    return (
        da.rio.reproject(
            target_crs,
            resolution=target_resolution,
            resampling=Resampling.bilinear,
            nodata=np.nan
        )
    )

# Spatial-temporal resampling of wind data
def windResampling(file_path, output_dir, task_spatialRange, spatialRes, temporalRes, 
                   raw_interval_hours, # Time intervel of raw nc data (hour)
                   next_file_path=None):  # If next month file exists

    minlon = task_spatialRange[0]
    minlat = task_spatialRange[1]
    maxlon = task_spatialRange[2]
    maxlat = task_spatialRange[3]

    dataScale = "24H"

    ds = xr.open_dataset(file_path, chunks={"valid_time": int(dataScale.replace("H", ""))})
    ds = ds.rename({"valid_time": "time"})
    ds = ds.where(
        (ds.longitude >= minlon) & (ds.longitude <= maxlon) &
        (ds.latitude >= minlat) & (ds.latitude <= maxlat),
        drop=True
    )
    ds = ds.rio.write_crs("EPSG:4326")

    # Next month file for interpolation cross files
    ds_next_file = None
    if next_file_path is not None and os.path.exists(next_file_path):
        ds_next_file = xr.open_dataset(next_file_path, chunks={"valid_time": 1})
        ds_next_file = ds_next_file.rename({"valid_time": "time"})
        ds_next_file = ds_next_file.where(
            (ds_next_file.longitude >= minlon) & (ds_next_file.longitude <= maxlon) &
            (ds_next_file.latitude >= minlat) & (ds_next_file.latitude <= maxlat),
            drop=True
        )
        ds_next_file = ds_next_file.rio.write_crs("EPSG:4326")

    target_crs = "+proj=lcc +lat_1=75 +lat_2=50 +lat_0=61 +lon_0=57.5 +x_0=5000000 +y_0=5000000 +ellps=GRS80 +towgs84=0,0,0,0,0,0,0 +units=m +no_defs"
    target_resolution = spatialRes

    all_times  = pd.DatetimeIndex(ds["time"].values)
    time_chunks = sorted(set(all_times.normalize()))

    transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
    def rotate_uv(lon, lat, u_east, v_north):
        lon2 = lon + 0.1
        x1, y1 = transformer.transform(lon, lat)
        x2, y2 = transformer.transform(lon2, lat)
        theta = np.arctan2(y2 - y1, x2 - x1)
        theta = theta[..., np.newaxis]
        u_x = u_east * np.cos(theta) - v_north * np.sin(theta)
        v_y = u_east * np.sin(theta) + v_north * np.cos(theta)
        return u_x, v_y

    resample_hours = pd.tseries.frequencies.to_offset(temporalRes).nanos // int(3_600 * 1e9)
    need_boundary = resample_hours < raw_interval_hours

    for i, t_start in enumerate(time_chunks):
        t_end    = t_start + pd.Timedelta(hours=int(dataScale.replace("H", "")) - 1)
        time_str = t_start.strftime("%Y%m%d")
        output_path = f"{output_dir}/Wind_{time_str}.nc"

        is_last_day = (i == len(time_chunks) - 1)

        # Find consecutive from next date in the current file or the next month file
        if not is_last_day:
            next_t_start = time_chunks[i + 1]
            is_next_consecutive = (next_t_start - t_start == pd.Timedelta(days=1))
            anchor_in_next_file = False  # In current file
        else:
            # Try to get next date from next month
            if ds_next_file is not None:
                next_file_times = pd.DatetimeIndex(ds_next_file["time"].values)
                next_t_start = next_file_times.normalize().min()
                is_next_consecutive = (next_t_start - t_start == pd.Timedelta(days=1))
                anchor_in_next_file = True
            else:
                is_next_consecutive = False
                anchor_in_next_file = False

        try:
            ds_chunk = ds.sel(time=slice(t_start, t_end))

            # If targeted resolution is not better than raw data
            if not need_boundary:
                ds_chunk = ds_chunk.resample(time=temporalRes).interpolate("linear")

            # Interpolate from current file or the next month file
            elif is_next_consecutive:
                if anchor_in_next_file:
                    ds_anchor = ds_next_file.sel(time=slice(next_t_start, next_t_start))
                else:
                    ds_anchor = ds.sel(time=slice(next_t_start, next_t_start))

                ds_extended = xr.concat([ds_chunk, ds_anchor], dim="time")
                ds_extended = ds_extended.resample(time=temporalRes).interpolate("linear")
                ds_chunk = ds_extended.sel(time=slice(t_start, t_end))

            # Extrapolate if current date is the last and the next month does not exist
            else:
                ds_chunk_interp = ds_chunk.resample(time=temporalRes).interpolate("linear")

                last_time = pd.Timestamp(ds_chunk_interp.time.values[-1])
                extrap_times = pd.date_range(
                    start=last_time + pd.Timedelta(hours=1),
                    end=t_start + pd.Timedelta(hours=23),
                    freq=temporalRes
                )

                if len(extrap_times) > 0:
                    t_last = ds_chunk_interp.isel(time=-1)
                    t_prev = ds_chunk_interp.isel(time=-2)
                    slope  = t_last - t_prev

                    extrap_list = []
                    for step, t in enumerate(extrap_times, start=1):
                        extrap_step = (t_last + slope * step).expand_dims(time=[t.to_datetime64()])
                        extrap_list.append(extrap_step)

                    ds_chunk = xr.concat([ds_chunk_interp, xr.concat(extrap_list, dim="time")], dim="time")
                else:
                    ds_chunk = ds_chunk_interp

            # Generate UV in proj direction
            u_proj = reproject_var(ds_chunk["u100"], target_crs, target_resolution)
            v_proj = reproject_var(ds_chunk["v100"], target_crs, target_resolution)

            lon2d, lat2d = np.meshgrid(u_proj.x.values, u_proj.y.values)
            lon_ll, lat_ll = transformer.transform(lon2d, lat2d, direction=pyproj.enums.TransformDirection.INVERSE)
            u_rot, v_rot = xr.apply_ufunc(
                rotate_uv,
                xr.DataArray(lon_ll, dims=("y", "x")),
                xr.DataArray(lat_ll, dims=("y", "x")),
                u_proj,
                v_proj,
                input_core_dims=[["y","x"],["y","x"],["y","x","time"],["y","x","time"]],
                output_core_dims=[["y","x","time"],["y","x","time"]],
                vectorize=True
            )

            ds_proj = xr.Dataset({"u100E": u_proj, "v100N": v_proj, "u100": u_rot, "v100": v_rot})
            ds_proj = ds_proj.transpose("time", "y", "x")
            ds_proj = ds_proj.rio.write_crs(target_crs)
            ds_proj.to_netcdf(output_path)

        except Exception as e:
            continue


#--------------------------------------------------
# 2 - Geomagnetic annotation.
#--------------------------------------------------
# Generate the public grid based on resampled wind NC for MagGeo annotation.
# From original wind nc in lon-lat crs
def createPublicGrid_singleFile(file_path, output_3d_path,
                                output_2d_path = None, spatialSparse = None, temporalSparse=None):

    # Load the resampled wind NC data
    ds = xr.open_dataset(file_path)

    lon_ori = ds["longitude"].values
    lat_ori = ds["latitude"].values

    # Create grid
    if spatialSparse is None:
        lon_grid, lat_grid = np.meshgrid(lon_ori, lat_ori)
    # Sparse the grid to save maggeo running time
    else:
        lon_sparse = lon_ori[::spatialSparse]
        lat_sparse = lat_ori[::spatialSparse]
        lon_grid, lat_grid = np.meshgrid(lon_sparse, lat_sparse)

    # Process the time field
    times = ds["valid_time"].values

    # Sparse the time dimension
    if temporalSparse is not None:
        # Resample to get evenly spaced time steps (take first value in each bin)
        time_series = pd.Series(times, index=times)
        times = time_series.resample(temporalSparse).first().dropna().index

    times_formatted = [pd.to_datetime(t).strftime("%d/%m/%Y %H:%M:%S") for t in times]

    # Build public grid for 2D (x,y) env data resampling
    # Only process when output_2d_path is not None
    if output_2d_path is not None:
        df_2d = pd.DataFrame({
            "lon": lon_grid.ravel(),
            "lat": lat_grid.ravel(),
            "alt": 100 # Default elevation
        })
        df_2d.to_csv(output_2d_path, index=False)

    # Build public grid for 3D (x,y,t) env data resampling
    dfs = []
    for i, time_str in enumerate(times_formatted):
        df_time = pd.DataFrame({
            "time": time_str,
            "lon": lon_grid.ravel(),
            "lat": lat_grid.ravel(),
            "alt": 100
        })
        dfs.append(df_time)

    # Merge all time steps
    df_3d = pd.concat(dfs, ignore_index=True)
    df_3d.to_csv(output_3d_path, index=False)


# Convert MagGeo annotation results into NC files.
# To prevent mismath due to float precision
def find_nearest_idx(array, value):
    return (np.abs(array - value)).argmin()

# Create temp mag nc files for all data
def createTempMagNCFiles(input_csv, ref_nc, output_nc, temp_dir, spatialRes, 
                         spatialSparse=None, temporalSparse=None):

    os.makedirs(temp_dir, exist_ok=True)
    os.makedirs(output_nc, exist_ok=True)

    df = pd.read_csv(input_csv)
    df["time_raw"] = df["time"]
    df['time'] = pd.to_datetime(df['time'], format='%d/%m/%Y %H:%M:%S', errors='coerce', dayfirst=True)
    mask = df['time'].isna()
    if mask.any(): 
        df.loc[mask, "time"] = pd.to_datetime(df.loc[mask, "time_raw"])

    proj_crs = "+proj=lcc +lat_1=75 +lat_2=50 +lat_0=61 +lon_0=57.5 +x_0=5000000 +y_0=5000000 +ellps=GRS80 +towgs84=0,0,0,0,0,0,0 +units=m +no_defs"
    wgs84_crs = "EPSG:4326"

    # Get sparse times from csv (annotated results)
    sparse_times = np.sort(df['time'].unique())

    # Use the coordinates at the first timestamp as the standard values
    df_time_first = df[df['time'] == sparse_times[0]]
    std_lon, std_lat = df_time_first['lon'].values, df_time_first['lat'].values

    # Open ref_nc to get the FULL time series and grid
    ds_ref = xr.open_dataset(ref_nc)
    lon_ori = ds_ref["longitude"].values
    lat_ori = ds_ref["latitude"].values
    # Full time series from ref_nc (restore temporal dimension)
    full_times = pd.to_datetime(ds_ref["valid_time"].values)

    if spatialSparse is None:
        unique_lon = np.sort(lon_ori)
        unique_lat = np.sort(lat_ori)
    else:
        unique_lon = np.sort(lon_ori[::spatialSparse])
        unique_lat = np.sort(lat_ori[::spatialSparse])

    shape = (1, len(unique_lat), len(unique_lon))

    # Build a lookup: sparse_time -> (I_grid, D_grid, F_grid)
    sparse_grids = {}
    for time in sparse_times:
        I_data = np.full(shape, np.nan)
        D_data = np.full(shape, np.nan)
        F_data = np.full(shape, np.nan)

        df_time = df[df['time'] == time]
        for index, row in df_time.reset_index(drop=True).iterrows():
            lon_idx = find_nearest_idx(unique_lon, std_lon[index])
            lat_idx = find_nearest_idx(unique_lat, std_lat[index])
            I_data[0, lat_idx, lon_idx] = row['I']
            D_data[0, lat_idx, lon_idx] = row['D']
            F_data[0, lat_idx, lon_idx] = row['F']

        sparse_grids[pd.Timestamp(time)] = (I_data, D_data, F_data)

    sparse_ts = sorted(sparse_grids.keys())

    temp_files = []
    for time in full_times:

        time_str = time.strftime('%Y%m%dT%H')
        temp_file = os.path.join(temp_dir, f'time_{time_str}.nc')
        temp_files.append(temp_file)

        # Temporal restore: find surrounding sparse timestamps and interpolate
        if time in sparse_grids:
            I_data, D_data, F_data = sparse_grids[time]
        elif temporalSparse is not None:
            # Find nearest previous and next sparse timestamps
            prev_ts = [t for t in sparse_ts if t <= time]
            next_ts = [t for t in sparse_ts if t >= time]

            if prev_ts and next_ts:
                t0, t1 = prev_ts[-1], next_ts[0]
                if t0 == t1:
                    I_data, D_data, F_data = sparse_grids[t0]
                else:
                    # Linear interpolation by time weight
                    w = (time - t0).total_seconds() / (t1 - t0).total_seconds()
                    I0, D0, F0 = sparse_grids[t0]
                    I1, D1, F1 = sparse_grids[t1]
                    I_data = I0 + w * (I1 - I0)
                    D_data = D0 + w * (D1 - D0)
                    F_data = F0 + w * (F1 - F0)
            elif prev_ts:
                I_data, D_data, F_data = sparse_grids[prev_ts[-1]]
            else:
                I_data, D_data, F_data = sparse_grids[next_ts[0]]
        else:
            I_data = np.full(shape, np.nan)
            D_data = np.full(shape, np.nan)
            F_data = np.full(shape, np.nan)

        ds = xr.Dataset(
            {
                "I": (["time", "y", "x"], I_data),
                "D": (["time", "y", "x"], D_data),
                "F": (["time", "y", "x"], F_data)
            },
            coords={
                "time": [time],
                "y": unique_lat,
                "x": unique_lon
            }
        )

        ds = ds.rio.write_crs(wgs84_crs)
        ds = ds.rio.reproject(
            proj_crs,
            resolution=spatialRes,
            resampling=Resampling.bilinear,
            nodata=np.nan
        )

        ds.to_netcdf(temp_file)

    return temp_files

# Main processing
def createMagneticNC(file_paths, ref_ncs, output_nc, temp_dir,
                     spatialRes, temporalRes, 
                     spatialSparse = None, temporalSparse = None):

    # Create temp mag nc files for all data
    temp_files = []
    for i in range(len(file_paths)):
        temp_files += createTempMagNCFiles(file_paths[i], ref_ncs[i], output_nc, temp_dir, spatialRes, spatialSparse, temporalSparse)

    # For grouping by date
    files_by_date = defaultdict(list)
    # Extract date through regular expression (e.g. 20240501)
    date_pattern = re.compile(r"time_(\d{8})T\d{2}\.nc")
    for file_path in temp_files:
        match = date_pattern.search(file_path)
        if match:
            date_str = match.group(1)  # '20240501'
            files_by_date[date_str].append(file_path)

    # Further consider temporal interpolation cross dates
    sorted_dates = sorted(files_by_date.keys())  # Date sequence
    for i, date_str in enumerate(sorted_dates):
        files = files_by_date[date_str]

        is_last_day = (i == len(sorted_dates) - 1)
        if not is_last_day:
            next_date_str = sorted_dates[i + 1]
            current_date  = pd.Timestamp(date_str)
            next_date     = pd.Timestamp(next_date_str)
            # Whether next temp file is next date
            is_next_consecutive = (next_date - current_date == pd.Timedelta(days=1))
        else:
            is_next_consecutive = False

        # The next day exist, interpolate
        if not is_last_day and is_next_consecutive:
            # Extract T00 next day and combine with today's time
            next_day_files = sorted(files_by_date[next_date_str])
            anchor_files = [next_day_files[0]]
            extended = xr.open_mfdataset(files + anchor_files, combine='by_coords')

            # Interpolate
            extended_resampled = extended.resample(time=temporalRes).interpolate("linear")

            # Time clip (Exclude T00 next day)
            date_start = pd.Timestamp(date_str)
            date_end   = date_start + pd.Timedelta(days=1) - pd.Timedelta(hours=1)
            combined   = extended_resampled.sel(time=slice(date_start, date_end))

        # Now is the last day or discontinus day, extrapolate
        else:
            combined_raw = xr.open_mfdataset(files, combine='by_coords')

            # Interpolate existing time
            combined_interp = combined_raw.resample(time=temporalRes).interpolate("linear")

            # Extrapolate time beyond existing time (Using last two time steps)
            last_time = pd.Timestamp(combined_interp.time.values[-1])
            extrap_times = pd.date_range(
                start=last_time + pd.Timedelta(hours=1),
                end=pd.Timestamp(date_str) + pd.Timedelta(hours=23),
                freq=temporalRes
            )

            if len(extrap_times) > 0:
                t_last  = combined_interp.isel(time=-1)
                t_prev  = combined_interp.isel(time=-2)
                slope   = t_last - t_prev

                extrap_list = []
                for step, t in enumerate(extrap_times, start=1):
                    extrap_step = t_last + slope * step
                    extrap_step = extrap_step.expand_dims(time=[t.to_datetime64()])
                    extrap_list.append(extrap_step)

                extrap_ds = xr.concat(extrap_list, dim="time")
                combined  = xr.concat([combined_interp, extrap_ds], dim="time")
            else:
                combined = combined_interp

        proj_crs = "+proj=lcc +lat_1=75 +lat_2=50 +lat_0=61 +lon_0=57.5 +x_0=5000000 +y_0=5000000 +ellps=GRS80 +towgs84=0,0,0,0,0,0,0 +units=m +no_defs"
        combined = combined.rio.write_crs(proj_crs)
        combined.to_netcdf(output_nc + "/Geomagnetic_" + date_str + ".nc")

#--------------------------------------------------
# 3 - Distance resampling.
#--------------------------------------------------
def createDistanceNCandResampling(file_path, output_path, task_spatialRange, spatialRes,
                                  ignore_polygon=None, coastline_dist_thresh=None):

    EARTH_RADIUS_KM = 6371.0
    DEG_RES = 0.04 # Resolution of raw txt file

    minlon, minlat, maxlon, maxlat = task_spatialRange

    df = pd.read_csv(
        file_path,
        delim_whitespace=True,
        names=["longitude", "latitude", "distance"])

    # Filter data points within the target range
    df = df[
        (df["longitude"] >= minlon) & (df["longitude"] <= maxlon) &
        (df["latitude"]  >= minlat) & (df["latitude"]  <= maxlat)
    ].reset_index(drop=True)

    # Extract coastline pixel
    if coastline_dist_thresh is None:
        coastline_dist_thresh = DEG_RES * np.sqrt(2) / 2 * 111.0  # ≈ 3.14 km

    coastline_mask = df["distance"] <= coastline_dist_thresh
    coastline_df   = df[coastline_mask].copy()

    if len(coastline_df) == 0:
        raise ValueError(f"Can not find coast with distance <= {coastline_dist_thresh:.2f}")

    # Create raw coast distance grid
    lon_orig = np.sort(df["longitude"].unique())
    lat_orig = np.sort(df["latitude"].unique())

    distance_grid = np.full((len(lat_orig), len(lon_orig)), np.nan)
    for _, row in df.iterrows():
        lat_idx = np.where(lat_orig == row["latitude"])[0][0]
        lon_idx = np.where(lon_orig == row["longitude"])[0][0]
        distance_grid[lat_idx, lon_idx] = row["distance"]

    # Exclude polygon and recalculate coast dis
    distanceN_grid = None  # Do not generate this variable unless ignore_polygon is provided.

    if ignore_polygon is not None:
        poly_coords = np.array(ignore_polygon)  # (N, 2) [lon, lat]
        poly_path   = Path(poly_coords)

        # Exclude coast in polygon
        coast_lonlat  = coastline_df[["longitude", "latitude"]].values
        outside_coast = ~poly_path.contains_points(coast_lonlat)
        valid_coast_df = coastline_df[outside_coast].reset_index(drop=True)

        if len(valid_coast_df) == 0:
            raise ValueError("Polygon include all coast pixels")

        # Recalculate coast dis for all pixels
        coast_rad         = np.radians(valid_coast_df[["latitude", "longitude"]].values)
        tree              = BallTree(coast_rad, metric="haversine")
        all_pts_rad       = np.radians(df[["latitude", "longitude"]].values)
        dist_rad, _       = tree.query(all_pts_rad, k=1)
        df["distanceN"]   = dist_rad[:, 0] * EARTH_RADIUS_KM

        # Set as distanceN grid
        distanceN_grid = np.full((len(lat_orig), len(lon_orig)), np.nan)
        for _, row in df.iterrows():
            lat_idx = np.where(lat_orig == row["latitude"])[0][0]
            lon_idx = np.where(lon_orig == row["longitude"])[0][0]
            distanceN_grid[lat_idx, lon_idx] = row["distanceN"]

    data_vars = {
        "distance": (["latitude", "longitude"], distance_grid)}
    if distanceN_grid is not None:
        data_vars["distanceN"] = (["latitude", "longitude"], distanceN_grid)
    ds = xr.Dataset(
        data_vars,
        coords={"latitude": lat_orig, "longitude": lon_orig})

    # Config the current coordinate system
    ds = ds.rio.write_crs("EPSG:4326")

    # Resample
    target_crs = (
        "+proj=lcc +lat_1=75 +lat_2=50 +lat_0=61 +lon_0=57.5 "
        "+x_0=5000000 +y_0=5000000 +ellps=GRS80 "
        "+towgs84=0,0,0,0,0,0,0 +units=m +no_defs")
    ds_spatialRes = ds.rio.reproject(
        target_crs,
        resolution=spatialRes,
        resampling=Resampling.bilinear,
        nodata=np.nan)
    ds_spatialRes = ds_spatialRes.rio.write_crs(target_crs)
    ds_spatialRes.to_netcdf(output_path)


#--------------------------------------------------
# 4 - DEM and land-sea mask resampling.
#--------------------------------------------------
def static_nc_resampling(nc_path, task_spatialRange, spatialRes, output_path, field_name):

    # Read DEM
    ds = xr.open_dataset(nc_path)[field_name]

    # For inland water cover
    if "cl" in field_name:
        ds = ds.squeeze('valid_time')

        # For lon range is [0,359]
        lon = ds.longitude
        lon_new = ((lon + 180) % 360) - 180
        # Update coordinates and sort
        ds = ds.assign_coords(longitude=lon_new)
        ds = ds.sortby('longitude')

    # For land-sea mask
    if "landseamask" in field_name:
        ds = ds.rename({
        'lon': 'longitude',
        'lat': 'latitude'
        })

        # For lon range is [0,359]
        lon = ds.longitude
        lon_new = ((lon + 180) % 360) - 180
        # Update coordinates and sort
        ds = ds.assign_coords(longitude=lon_new)
        ds = ds.sortby('longitude')

    # For distance to water
    if "distance_to_water" in field_name:
        ds.name = 'dis2water' # Change the name of whole dataArray (Dut to xr.open field rather than xr.open path)

    # Set geo coordinates
    ds = ds.rio.write_crs("EPSG:4326", inplace=False)
    # Clip based on lon-lat range
    ds_clipped = ds.rio.clip_box(minx=task_spatialRange[0], 
                                 miny=task_spatialRange[1], 
                                 maxx=task_spatialRange[2], 
                                 maxy=task_spatialRange[3])

    ds_clipped = ds_clipped.astype(np.float32)
    ds_clipped = ds_clipped.rio.write_nodata(np.nan)

    # Reproject and resampling
    target_crs = "+proj=lcc +lat_1=75 +lat_2=50 +lat_0=61 +lon_0=57.5 +x_0=5000000 +y_0=5000000 +ellps=GRS80 +towgs84=0,0,0,0,0,0,0 +units=m +no_defs"
    ds_reprojected = ds_clipped.rio.reproject(
        target_crs,
        resolution=spatialRes,
        resampling=Resampling.bilinear,
        nodata=np.nan
    )

    ds_reprojected = ds_reprojected.rio.write_crs(target_crs)
    ds_reprojected.to_netcdf(output_path)

#--------------------------------------------------
# 5 - Distance to inland water creation.
#--------------------------------------------------
def static_nc_clip(nc_path, task_spatialRange, output_path, field_name):

    # Read DEM
    ds = xr.open_dataset(nc_path)[field_name]

    if field_name is not None and "landseamask" in field_name:
        ds = ds.rename({
        'lon': 'longitude',
        'lat': 'latitude'
        })

        # For lon range is [0,359]
        lon = ds.longitude
        lon_new = ((lon + 180) % 360) - 180
        # Update coordinates and sort
        ds = ds.assign_coords(longitude=lon_new)
        ds = ds.sortby('longitude')

    # Change the name of whole dataArray (Due to xr.open field rather than xr.open path)
    if "distance_to_water" in field_name:
        ds.name = 'dis2water'
    if "WB_ID" in field_name:
        ds.name = 'inlandWaterID'

    # Set geo coordinates
    ds = ds.rio.write_crs("EPSG:4326", inplace=False)
    # Clip based on lon-lat range
    ds_clipped = ds.rio.clip_box(minx=task_spatialRange[0], 
                                 miny=task_spatialRange[1], 
                                 maxx=task_spatialRange[2], 
                                 maxy=task_spatialRange[3])

    ds_clipped = ds_clipped.astype(np.float32)
    ds_clipped = ds_clipped.rio.write_nodata(np.nan)
    ds_clipped.to_netcdf(output_path)

def get_distance_2_inlandWater(dist_water_path, lake_id_path, output_path, chunk_size=1_000_000):

    EARTH_RADIUS_KM = 6371.0

    ds_dist = xr.open_dataset(dist_water_path)
    ds_lake = xr.open_dataset(lake_id_path)

    dist_vals = ds_dist["dis2water"].values
    lake_vals = ds_lake["inlandWaterID"].values
    lat = ds_dist["lat"].values
    lon = ds_dist["lon"].values

    # Create inland water mask
    lake_mask = (dist_vals == 0) & (lake_vals > 0)
    if not lake_mask.any():
        raise ValueError("Can not find inland water pixels with dis2water == 0 and inlandWaterID > 0")

    # Recalculate inland water dis for all pixels (consistent with createDistanceNCandResampling)
    lake_r, lake_c = np.nonzero(lake_mask)
    lake_rad = np.radians(np.column_stack([lat[lake_r], lon[lake_c]]))
    tree     = BallTree(lake_rad, metric="haversine")

    # Inland water pixels keep distance 0; query the others in chunks to limit memory
    result      = np.zeros(dist_vals.shape, dtype=np.float64)
    query_idx   = np.flatnonzero(~lake_mask)
    result_flat = result.reshape(-1)
    for start in range(0, len(query_idx), chunk_size):
        idx         = query_idx[start:start + chunk_size]
        r, c        = np.unravel_index(idx, dist_vals.shape)
        pts_rad     = np.radians(np.column_stack([lat[r], lon[c]]))
        dist_rad, _ = tree.query(pts_rad, k=1)
        result_flat[idx] = dist_rad[:, 0] * EARTH_RADIUS_KM

    ds_out = xr.Dataset(
        {"dis2landWater": (["lat", "lon"], result.astype(np.float32),
                               {"units": "km", "long_name": "Distance to nearest inland water"})},
        coords={"lat": ds_dist["lat"], "lon": ds_dist["lon"]},
    )
    ds_out.to_netcdf(output_path, encoding={"dis2landWater": {"zlib": True, "complevel": 4}})
    ds_dist.close()
    ds_lake.close()

#--------------------------------------------------
# 6 - Data aggregation and post-processing.
#--------------------------------------------------
def dataAlighAggregate(template_file, files_to_process, nanField):

    target_crs = "+proj=lcc +lat_1=75 +lat_2=50 +lat_0=61 +lon_0=57.5 +x_0=5000000 +y_0=5000000 +ellps=GRS80 +towgs84=0,0,0,0,0,0,0 +units=m +no_defs"

    template = xr.open_dataset(template_file).rio.write_crs(target_crs)

    # Batch processing file list
    for file_path in files_to_process:

        gc.collect() # Clear memory for file operation

        try:
            ds = xr.open_dataset(file_path).rio.write_crs(target_crs)

            # Align to template grid
            ds_aligned = ds.rio.reproject_match(template)

            # Set missing values
            ds_filled = ds_aligned.reindex_like(template, fill_value=np.nan)

            # If template is nan, then files set nan
            for var in ds_filled.data_vars:
                ds_filled[var] = ds_filled[var].where(~np.isnan(template[nanField]))

            # Save to cover the original file
            ds_filled = ds_filled.rio.write_crs(target_crs)
            ds_filled.to_netcdf(file_path)

        except Exception as e:
            print(f"Process {file_path} error: {str(e)}")
            continue

def dataAlighAggregate_bufferClip(template_file, files_to_process, timeList):

    target_crs = "+proj=lcc +lat_1=75 +lat_2=50 +lat_0=61 +lon_0=57.5 +x_0=5000000 +y_0=5000000 +ellps=GRS80 +towgs84=0,0,0,0,0,0,0 +units=m +no_defs"

    template = xr.open_dataset(template_file).rio.write_crs(target_crs)

    # Convert timeList to datetime ranges.
    parsed_ranges = []
    for rng in timeList:
        start = datetime.strptime(rng[0], "%d/%m/%Y %H:%M:%S")
        end = datetime.strptime(rng[1], "%d/%m/%Y %H:%M:%S")
        parsed_ranges.append((start, end))

    # Batch processing file list
    for file_path in files_to_process:
        gc.collect()

        try:
            fname = os.path.basename(file_path)

            # Select nanField.
            if fname.endswith("_2D.nc"):
                nanField = "buffer_mask"
            else:
                # Extract the date from the filename (e.g. Geomagnetic_20160815.nc).
                match = re.search(r"_(\d{8})", fname)
                if match:
                    date_str = match.group(1)  # 20160815
                    file_date = datetime.strptime(date_str, "%Y%m%d")

                    # Determine which date range contains the file date.
                    nanField = None
                    for idx, (start, end) in enumerate(parsed_ranges):
                        if start <= file_date <= end:
                            nanField = "buffer_mask" # All years use the same union buffer
                            break

                    if nanField is None:
                        print(f"{fname} no belong to any buffer")
                        continue
                else:
                    print(f"{fname} no belong to any buffer")
                    continue

            ds = xr.open_dataset(file_path).rio.write_crs(target_crs)

            # Align to template grid
            ds_aligned = ds.rio.reproject_match(template)

            # Set missing values
            ds_filled = ds_aligned.reindex_like(template, fill_value=np.nan)

            # If template is nan, then files set nan
            for var in ds_filled.data_vars:
                ds_filled[var] = ds_filled[var].where(~np.isnan(template[nanField]))

            # Save to cover the original file
            ds_filled = ds_filled.rio.write_crs(target_crs)
            ds_filled.to_netcdf(file_path)

        except Exception as e:
            print(f"Process {file_path} error: {str(e)}")
            continue

#--------------------------------------------------
# 7 - Buffer creation.
#--------------------------------------------------
def createTracksBuffer(ref_nc, input_csv, output_path, buffer_distance): 
    # ==== 1. Read A and obtain grid information ====
    dsA = xr.open_dataset(ref_nc)
    x = dsA['x'].values
    y = dsA['y'].values
    res_x = abs(x[1] - x[0])  # Assume a regular grid.
    res_y = abs(y[1] - y[0])

    target_crs = "+proj=lcc +lat_1=75 +lat_2=50 +lat_0=61 +lon_0=57.5 +x_0=5000000 +y_0=5000000 +ellps=GRS80 +towgs84=0,0,0,0,0,0,0 +units=m +no_defs"

    # ==== 2. Read CSV ====
    dfB = pd.read_csv(input_csv)

    # ==== 3. Store results ====
    season_data = {}
    union_geoms = []  # Store union results for all seasons.

    # ==== 4. Group by season_grid ====
    for season, df_group in dfB.groupby("season_grid_index"):
        gdf_points = gpd.GeoDataFrame(
            df_group,
            geometry=gpd.points_from_xy(df_group['x_grid'], df_group['y_grid']),
            crs=CRS.from_proj4(target_crs)
        )
        gdf_union = gdf_points.buffer(buffer_distance).union_all()
        union_geoms.append(gdf_union)

        # ==== 5. Rasterize ====
        transform = from_origin(x.min() - res_x/2, y.max() + res_y/2, res_x, res_y)
        out_shape = (len(y), len(x))
        mask = features.rasterize(
            [(gdf_union, 1)],
            out_shape=out_shape,
            transform=transform,
            fill=0,
            dtype="float32"
        )
        mask = np.where(mask == 1, 1.0, np.nan)

        var_name = f"buffer_mask_{season}"
        season_data[var_name] = xr.DataArray(
            mask,
            coords=[("y", y), ("x", x)],
            name=var_name
        )

    # ==== 6. Compute the union across all seasons ====
    all_union = gpd.GeoSeries(union_geoms).union_all()
    transform = from_origin(x.min() - res_x/2, y.max() + res_y/2, res_x, res_y)
    out_shape = (len(y), len(x))
    mask_all = features.rasterize(
        [(all_union, 1)],
        out_shape=out_shape,
        transform=transform,
        fill=0,
        dtype="float32"
    )
    mask_all = np.where(mask_all == 1, 1.0, np.nan)

    season_data["buffer_mask"] = xr.DataArray(
        mask_all,
        coords=[("y", y), ("x", x)],
        name="buffer_mask"
    )

    # ==== 7. Combine and save as Dataset ====
    ds_out = xr.Dataset(season_data)
    ds_out.to_netcdf(output_path)

