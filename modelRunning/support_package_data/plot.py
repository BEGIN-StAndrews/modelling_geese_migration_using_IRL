#--------------------------------------------------
# This file achieve the following functions:
# 1 - Plot maps.
# 2 - Plot tracks.
#--------------------------------------------------

# External libraries
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.ticker import FuncFormatter
from matplotlib.cm import get_cmap
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.collections import LineCollection
import matplotlib as mpl
from matplotlib.ticker import LinearLocator
from matplotlib.colors import TwoSlopeNorm

#--------------------------------------------------
# 1 - Plot maps.
#--------------------------------------------------
def make_transparent_cmap(cmap_name, alpha_start=0, alpha_end=1):
    cmap = plt.cm.get_cmap(cmap_name)
    colors = cmap(np.linspace(0, 1, 256))
    alpha_values = np.linspace(alpha_start, alpha_end, 256)
    colors[:, 3] = alpha_values

    return LinearSegmentedColormap.from_list('transparent_' + cmap_name, colors)

# Label projected ticks with lon/lat: longitude along the view centre line, latitude along the central meridian
# (or the view centre line if it is out of view). Computed at draw time, so later extent / tick changes apply.
def set_lonlat_tick_formatters(ax, crs_proj):
    geo = ccrs.PlateCarree()
    x_cm, _ = crs_proj.transform_point(crs_proj.proj4_params['lon_0'],
                                       crs_proj.proj4_params['lat_0'], geo)

    def fmt_lon(x, pos):
        y_ref = np.mean(ax.get_ylim())
        lon = geo.transform_point(x, y_ref, crs_proj)[0]
        return f"{abs(lon):.2f}°{'E' if lon >= 0 else 'W'}"

    def fmt_lat(y, pos):
        x0, x1 = ax.get_xlim()
        x_ref = x_cm if min(x0, x1) <= x_cm <= max(x0, x1) else (x0 + x1) / 2
        lat = geo.transform_point(x_ref, y, crs_proj)[1]
        return f"{abs(lat):.2f}°{'N' if lat >= 0 else 'S'}"

    ax.xaxis.set_major_formatter(FuncFormatter(fmt_lon))
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_lat))

def plot_basemap(matrix, proj_extent,
                 fig = None, subplotID = None, savePath = None, saveFileName = None, cbarUnit = None, transCmap = None,
                 valueRange = None):

    # Pcolormesh plots from low left, which is inconsistent with numpy (up left)
    matrix = np.flipud(matrix)

    # If vmin/vmax not provided, fall back to matrix's own min/max
    if valueRange is not None:
        vmin, vmax = valueRange
    else:
        vmin = np.min(matrix)
        vmax = np.max(matrix)

    crs_proj = ccrs.LambertConformal(
        central_longitude=57.5, central_latitude=61,
        standard_parallels=(75, 50),
        false_easting=5_000_000, false_northing=5_000_000
    )

    # Generate single plot
    if fig is None or subplotID is None:
        fig, ax = plt.subplots(subplot_kw={'projection': crs_proj})
    else:
        ax = fig.add_subplot(subplotID[0], subplotID[1], subplotID[2], projection=crs_proj)

    # Create proj grid
    xmin, xmax, ymin, ymax = proj_extent
    x_lin = np.linspace(xmin, xmax, matrix.shape[1])
    y_lin = np.linspace(ymin, ymax, matrix.shape[0])
    x_proj, y_proj = np.meshgrid(x_lin, y_lin)

    # Clip matrix to valid area for plot
    valid_y, valid_x = np.where(~matrix.mask)
    if valid_y.size > 0 and valid_x.size > 0:

        row_min, row_max = max(int(valid_y.min() - (valid_y.max() - valid_y.min()) * 0.1), 0), min(int(valid_y.max() + (valid_y.max() - valid_y.min()) * 0.1), matrix.shape[0])
        col_min, col_max = max(int(valid_x.min() - (valid_x.max() - valid_x.min()) * 0.1), 0), min(int(valid_x.max() + (valid_x.max() - valid_x.min()) * 0.1), matrix.shape[1])

        matrix = matrix[row_min:row_max+1, col_min:col_max+1]
        x_proj = x_proj[row_min:row_max+1, col_min:col_max+1]
        y_proj = y_proj[row_min:row_max+1, col_min:col_max+1]

        # Update plot extent
        ax.set_extent([x_proj.min(), x_proj.max(), y_proj.min(), y_proj.max()], crs=crs_proj)
    else:
        # If all grid in matrix is nan, use original extent
        ax.set_extent(proj_extent, crs=crs_proj)

    # Set basemap
    coastline_hires = cfeature.NaturalEarthFeature(
        'physical', 'coastline', '50m',
        edgecolor='black', facecolor='none'
    )
    ax.add_feature(coastline_hires, linewidth=0.3)
    ax.add_feature(cfeature.LAND, facecolor=(0.85, 0.90, 0.80, 0.3))
    ax.add_feature(cfeature.OCEAN, facecolor=(0.80, 0.88, 0.95, 0.5))

    # Plot based on specific proj system
    if transCmap is not None:        
        cmap = make_transparent_cmap('winter')
    else:
        cmap = 'viridis'
    cs = ax.pcolormesh(x_proj, y_proj, matrix, transform=crs_proj, cmap=cmap, shading='auto',
                        vmin=vmin, vmax=vmax)

    # X/Y ticks
    xticks = np.linspace(x_proj.min(), x_proj.max(), 3)
    yticks = np.linspace(ymin + (ymax - ymin)/2, ymax, 2)
    ax.set_xticks(xticks, crs=crs_proj)
    ax.set_yticks(yticks, crs=crs_proj)
    ax.tick_params(labelsize=17)
    ax.yaxis.set_tick_params(rotation=90)
    set_lonlat_tick_formatters(ax, crs_proj)
    ax.set_xlabel("Longitude", fontsize=18)
    ax.set_ylabel("Latitude", fontsize=18)

    # Save/show
    if fig is None or subplotID is None:
        if savePath is not None and saveFileName is not None:
            for i in savePath:
                plt.savefig(i + "/fig_" + saveFileName + ".png", dpi=1000, bbox_inches="tight")
        plt.show()
    else:
        return fig

def plot_colorbar(valueRange, 
                  orientation, 
                  label = None,
                  cmap = None,
                  savePath=None,
                  saveFileName=None):

    width=0.4
    length=6
    if orientation == 'vertical':
        figsize = (width, length)
    else:
        figsize = (length, width)

    fig, ax = plt.subplots(figsize=figsize)

    vmin, vmax = valueRange
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    if cmap is None:
        sm = mpl.cm.ScalarMappable(norm=norm, cmap='viridis')
    else:
        sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])

    cbar = fig.colorbar(sm, cax=ax, orientation=orientation)

    ticks = np.linspace(vmin, vmax, 5)
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([f"{t:.{2}f}" for t in ticks])
    cbar.ax.tick_params(labelsize=17)

    if label is not None:
        cbar.set_label(label, fontsize=18)

    if savePath is not None and saveFileName is not None:
        for p in savePath:
            plt.savefig(p + "/cbar_" + saveFileName + ".png", bbox_inches="tight", dpi=1000)

    plt.show()


#--------------------------------------------------
# 2 - Plot tracks.
#--------------------------------------------------
# Shared parts of the 2D track maps (plot_tracks_singleFig / plot_trackReward use the same style)
def _track_crs():
    return ccrs.LambertConformal(
        central_longitude=57.5, central_latitude=61,
        standard_parallels=(75, 50),
        false_easting=5_000_000, false_northing=5_000_000
    )

def _create_track_ax(fig, subplotID, crs_proj):
    # Generate single plot
    if fig is None or subplotID is None:
        fig, ax = plt.subplots(subplot_kw={'projection': crs_proj})
    # Generate sub plots
    else:
        ax = fig.add_subplot(subplotID[0], subplotID[1], subplotID[2], projection=crs_proj)

    # Set basemap
    ax.add_feature(cfeature.COASTLINE, linewidth=0.3)
    ax.add_feature(cfeature.LAND, facecolor=(0.85, 0.90, 0.80, 0.3))
    ax.add_feature(cfeature.OCEAN, facecolor=(0.80, 0.88, 0.95, 0.5))
    return fig, ax

# Grid cell centres of one track in proj coords
def _track_grid_to_proj(sub_df, proj_extent, areaInfo):
    x_proj_min, x_proj_max, y_proj_min, y_proj_max = proj_extent
    x_scale = (x_proj_max - x_proj_min) / areaInfo[1]
    y_scale = (y_proj_max - y_proj_min) / areaInfo[0]
    x = sub_df['x_grid_index'].values + 0.5
    y = sub_df['y_grid_index'].values + 0.5
    return x_proj_min + x * x_scale, y_proj_max - y * y_scale  # Flip y axis

def _make_interpolated_segments(x_proj, y_proj, key_vals, n_interp=50):

    all_segments = []
    all_vals = []
    for j in range(len(x_proj) - 1):
        xs = np.linspace(x_proj[j], x_proj[j+1], n_interp + 1)
        ys = np.linspace(y_proj[j], y_proj[j+1], n_interp + 1)
        vs = np.linspace(key_vals[j], key_vals[j+1], n_interp + 1)
        pts = np.array([xs, ys]).T.reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        all_segments.append(segs)
        all_vals.append(vs[:-1])
    if not all_segments:
        return np.empty((0, 2, 2)), np.empty(0)
    return np.concatenate(all_segments), np.concatenate(all_vals)

# Track coloured by its point values (interpolated along each segment)
def _draw_value_track(ax, crs_proj, x_proj, y_proj, key_vals, key_cmap, key_norm):
    segments, seg_vals = _make_interpolated_segments(x_proj, y_proj, key_vals)
    if len(segments) == 0:
        return
    lc = LineCollection(segments, cmap=key_cmap, norm=key_norm,
                        linewidth=0.9, zorder=10,
                        transform=crs_proj,
                        capstyle='round', joinstyle='round')
    lc.set_array(seg_vals)
    lc.set_label('_nolegend_')
    ax.add_collection(lc)

# Turbo-based colormaps: diverging (blue - neutral - red), positive (red side), negative (blue side)
def _turbo_diverging_cmap():

    turbo = plt.get_cmap("turbo")

    neg = turbo(np.linspace(0, 0.3, 128))
    pos = turbo(np.linspace(0.7, 1, 128))

    neutral = np.array([0.97, 0.97, 0.97, 1.0])
    n_blend = 24

    for i in range(n_blend):
        alpha = (i + 1) / n_blend
        neg[-n_blend + i] = (
            (1 - alpha) * neg[-n_blend + i] + alpha * neutral
        )
        pos[n_blend - 1 - i] = (
            (1 - alpha) * pos[n_blend - 1 - i] + alpha * neutral
        )

    colors = np.vstack([neg, pos])

    return LinearSegmentedColormap.from_list("turbo_diverging", colors, N=256)

def _turbo_positive_cmap():
    base = plt.get_cmap('turbo')
    return LinearSegmentedColormap.from_list('reds_trimmed', base(np.linspace(0.7, 1, 256)))

def _turbo_negative_cmap():
    '''
    base = plt.get_cmap('turbo')
    return LinearSegmentedColormap.from_list('blues_trimmed', base(np.linspace(0, 0.3, 256)))
    '''
    turbo = plt.get_cmap('turbo')
    gamma = 1.7
    x = np.linspace(0, 1, 256)
    return ListedColormap(turbo(0.3 * x**gamma))

# Colormap and norm of a numeric key, scaled to the data range
def _value_cmap_norm(key, vals):
    vmin, vmax = np.nanmin(vals), np.nanmax(vals)
    # To avoid all values are the same
    if vmin == vmax:
        vmax = vmin + 1

    if "_contribution_pct" in key:
        return get_cmap('Blues'), plt.Normalize(vmin=0, vmax=100)
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    if vmin >= 0:
        return _turbo_positive_cmap(), norm
    if vmax <= 0:
        return _turbo_negative_cmap(), norm
    if key == "totalReward":
        return get_cmap('viridis'), norm
    return _turbo_diverging_cmap(), TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax) # Force 0 as cbar center

# Decimals of colorbar tick labels: 2, or more when the tick step is below 0.01, so that the first significant
# digit of the step is shown and neighbouring ticks never print the same label
def _tick_decimals(vmin, vmax, numticks=5):
    step = abs(vmax - vmin) / (numticks - 1)
    if not np.isfinite(step) or step <= 0:
        return 2
    return int(max(2, -np.floor(np.log10(step))))

def _add_track_colorbar(ax, key_cmap, key_norm, label=None):
    sm = plt.cm.ScalarMappable(cmap=key_cmap, norm=key_norm)
    sm.set_array([])
    cbar = ax.figure.colorbar(sm, ax=ax, orientation='vertical',
                              fraction=0.03, pad=0.04, shrink=0.7)
    cbar.locator = LinearLocator(numticks=5)
    dec = _tick_decimals(key_norm.vmin, key_norm.vmax)
    cbar.formatter = FuncFormatter(lambda v, pos: f"{round(v, dec) + 0.0:.{dec}f}")  # + 0.0: no "-0.00"
    cbar.update_ticks()
    if label is not None:
        cbar.set_label(label, fontsize=16)
    cbar.ax.tick_params(labelsize=15)
    return cbar

def _set_track_axes(ax, crs_proj, proj_extent):
    ax.set_extent(proj_extent, crs=crs_proj)

    # Set X/Y tick
    x_proj_min, x_proj_max, y_proj_min, y_proj_max = proj_extent
    xticks = np.linspace(x_proj_min, x_proj_max, 3)
    yticks = np.linspace(y_proj_min + (y_proj_max - y_proj_min)/2, y_proj_max, 2)
    ax.set_xticks(xticks, crs=crs_proj)
    ax.set_yticks(yticks, crs=crs_proj)
    ax.tick_params(labelsize=15)
    ax.yaxis.set_tick_params(rotation=90)
    set_lonlat_tick_formatters(ax, crs_proj)
    ax.set_xlabel("Longitude", fontsize=16)
    ax.set_ylabel("Latitude", fontsize=16)

def _set_track_title(ax, plotTitle):
    if plotTitle is not None:
        ax.set_title(plotTitle, fontsize=19)

# Zoom the view to the tracks in df (keeps the aspect ratio of proj_extent)
def _zoom_to_tracks(ax, crs_proj, df, proj_extent, areaInfo):
    x_proj_min, x_proj_max, y_proj_min, y_proj_max = proj_extent
    x_scale = (x_proj_max - x_proj_min) / areaInfo[1]
    y_scale = (y_proj_max - y_proj_min) / areaInfo[0]
    r = (x_proj_max - x_proj_min) / (y_proj_max - y_proj_min)

    xmin_idx = df['x_grid_index'].min()
    xmax_idx = df['x_grid_index'].max()
    ymin_idx = df['y_grid_index'].min()
    ymax_idx = df['y_grid_index'].max()

    # Width and height in projected units
    Wt = (xmax_idx - xmin_idx) * x_scale
    Ht = (ymax_idx - ymin_idx) * y_scale
    rt = Wt / Ht

    x_center = x_proj_min + 0.5 * (xmin_idx + xmax_idx) * x_scale
    y_center = y_proj_max - 0.5 * (ymin_idx + ymax_idx) * y_scale

    if rt < r:
        H_new = Ht;  W_new = r * H_new
    else:
        W_new = Wt;  H_new = W_new / r

    # Set zoom to track size
    # Smaller -> Closer to track
    W_new *= 1.5;  H_new *= 1.5

    Xmin_new = x_center - W_new/2;  Xmax_new = x_center + W_new/2
    Ymin_new = y_center - H_new/2;  Ymax_new = y_center + H_new/2

    # Reset xy ticks to suit matrix
    ax.set_extent([Xmin_new, Xmax_new, Ymin_new, Ymax_new], crs=crs_proj)
    xticks = np.linspace(Xmin_new, Xmin_new + (Xmax_new - Xmin_new)/2, 2)
    yticks = np.linspace(Ymin_new + (Ymax_new - Ymin_new)/2, Ymax_new, 2)
    ax.set_xticks(xticks, crs=crs_proj)
    ax.set_yticks(yticks, crs=crs_proj)

# For single plot, save and show; for sub plots, return the figure
def _show_or_return_track_fig(fig, single, savePath, saveFileName):
    if single:
        if savePath is not None:
            if "*" in saveFileName:
                saveFileName = saveFileName.replace("*","")
            for i in savePath:
                plt.savefig(i + "/fig_" + saveFileName + ".png", dpi=1000, bbox_inches="tight")
        plt.show()
    else:
        return fig

# Plot trajectory-level rewards written by run_annotate at single figure (2D)
# key: "totalReward" or f"{feaName}_reward" (phi_k = w_k * (f_k - f_ref_k)). Feature rewards of a single sign
# are anchored at 0; mixed signs use a diverging colormap with the neutral colour at 0.
REWARD_COLORBAR_LABEL = "Rewards"
REWARD_CLIP_PCT = (2, 98)    # Colour range of reference "mean" columns (percentiles of the plotted values)
REWARD_NEUTRAL_BLEND = 4     # Steps (of 128 per side) fading to the neutral colour next to 0
# Bright blues / reds; the red side ends in a bright vermilion (no dark / blood red at high rewards)
REWARD_NEG_COLORS = ["#00245e", "#0067f7", "#23ead3"]   # Strong -> weak penalty
REWARD_POS_COLORS = ["#ffc2a8", "#f77750", "#e03711"]   # Weak -> strong reward
REWARD_NEUTRAL = [0.97, 0.97, 0.97, 1.0]

def is_reward_key(key):
    return key == "totalReward" or key.endswith("_reward")

def _soft_side_colors(colors, n=128):
    return LinearSegmentedColormap.from_list("", colors)(np.linspace(0, 1, n))

def _soft_positive_cmap():
    return ListedColormap(_soft_side_colors(REWARD_POS_COLORS, 256))

def _soft_negative_cmap():
    return ListedColormap(_soft_side_colors(REWARD_NEG_COLORS, 256))

# Soft blue - neutral - red, only n_blend steps (of 128 per side) next to the centre fade to the neutral colour
def _soft_diverging_cmap(n_blend=REWARD_NEUTRAL_BLEND):
    neg = _soft_side_colors(REWARD_NEG_COLORS)
    pos = _soft_side_colors(REWARD_POS_COLORS)
    neutral = np.array(REWARD_NEUTRAL)
    for i in range(n_blend):
        alpha = (i + 1) / n_blend
        neg[-n_blend + i] = (1 - alpha) * neg[-n_blend + i] + alpha * neutral
        pos[n_blend - 1 - i] = (1 - alpha) * pos[n_blend - 1 - i] + alpha * neutral
    return ListedColormap(np.vstack([neg, pos]))

def _reward_cmap_norm(key, vals, eps=1e-12):
    if key == "totalReward":
        return _value_cmap_norm(key, vals)

    vmin, vmax = np.nanmin(vals), np.nanmax(vals)
    # No contribution anywhere (or no valid point)
    if not (np.isfinite(vmin) and np.isfinite(vmax)) or (abs(vmin) <= eps and abs(vmax) <= eps):
        return _soft_diverging_cmap(), plt.Normalize(vmin=-1, vmax=1)
    # Reference "min": rewarded feature
    if vmin >= -eps:
        return _soft_positive_cmap(), plt.Normalize(vmin=0, vmax=vmax)
    # Reference "min": penalized feature
    if vmax <= eps:
        return _soft_negative_cmap(), plt.Normalize(vmin=vmin, vmax=0)

    # Reference "mean": both signs. Linear scale over the percentile range (equally spaced ticks, 0 not
    # centred), so a few extreme points do not squeeze most of the track into the pale middle of the scale.
    # Values beyond the range take the end colours.
    cmin, cmax = np.nanpercentile(vals, REWARD_CLIP_PCT)
    if not cmin < cmax:
        cmin, cmax = vmin, vmax
    # Diverging colormap cropped to the colour range: the neutral colour stays at 0 and equal |phi_k| gets the
    # same colour intensity on both sides.
    m = max(abs(cmin), abs(cmax))
    lo, hi = 0.5 + 0.5 * cmin / m, 0.5 + 0.5 * cmax / m
    cmap = ListedColormap(_soft_diverging_cmap()(np.linspace(lo, hi, 256)))
    return cmap, plt.Normalize(vmin=cmin, vmax=cmax)

def plot_trackReward(df, unique_ids, proj_extent, areaInfo, key,
                     plotTitle=None, fig=None, subplotID=None,
                     savePath=None, saveFileName=None, otherAttribute=None):

    # otherAttribute command includes:
    # zoom2Track

    if key not in df.columns:
        raise KeyError(f"{key} not in the csv; run run_annotate in 'reward' / 'feature_reward' mode first.")

    single = fig is None or subplotID is None
    crs_proj = _track_crs()
    fig, ax = _create_track_ax(fig, subplotID, crs_proj)

    # Same colour scale for all tracks in df
    key_cmap, key_norm = _reward_cmap_norm(key, df[key].to_numpy(dtype=float))

    for id in unique_ids:
        sub_df = df[df['tag-local-identifier'] == id]
        x_proj, y_proj = _track_grid_to_proj(sub_df, proj_extent, areaInfo)
        _draw_value_track(ax, crs_proj, x_proj, y_proj, sub_df[key].to_numpy(dtype=float), key_cmap, key_norm)

    _add_track_colorbar(ax, key_cmap, key_norm, REWARD_COLORBAR_LABEL)
    _set_track_axes(ax, crs_proj, proj_extent)
    _set_track_title(ax, plotTitle)

    if otherAttribute is not None and "zoom2Track" in otherAttribute:
        _zoom_to_tracks(ax, crs_proj, df, proj_extent, areaInfo)

    return _show_or_return_track_fig(fig, single, savePath, saveFileName)

# Plot tracks at single figure
# 2D
def plot_tracks_singleFig(df, unique_ids, proj_extent, areaInfo,
                          plotTitle=None, matrix=None, fig=None, subplotID=None,
                          savePath=None, saveFileName=None, otherAttribute=None,
                          key=None, featureName=None):

    # otherAttribute command includes:
    # highlightExpert keepTitle asBuffer zoom2Track

    # Trajectory-level rewards (totalReward / feature-specific rewards) have their own function, same style
    if key is not None and is_reward_key(key):
        return plot_trackReward(df, unique_ids, proj_extent, areaInfo, key,
                                plotTitle=plotTitle, fig=fig, subplotID=subplotID,
                                savePath=savePath, saveFileName=saveFileName, otherAttribute=otherAttribute)

    # Plot based on specific proj system
    single = fig is None or subplotID is None
    crs_proj = _track_crs()
    fig, ax = _create_track_ax(fig, subplotID, crs_proj)

    cmap = get_cmap('Dark2', len(unique_ids))
    x_proj_min, x_proj_max, y_proj_min, y_proj_max = proj_extent

    # For key only need plot single feature
    if key is not None:
        if "+" in key:
            singlePlotFea = key.split("+")[1]
            key = key.split("+")[0]
        else:
            singlePlotFea = None

    # Set colormap for values in key field
    if key is not None:

        key_vals_all = df[key].values

        # If key is link to categories
        is_categorical = (not np.issubdtype(key_vals_all.dtype, np.number))
        if is_categorical:
            unique_cats = pd.unique(key_vals_all)
            unique_cats = unique_cats[pd.notnull(unique_cats)]
            n_cats = len(unique_cats)
            cat_to_idx = {c: i for i, c in enumerate(unique_cats)}

           # Define similar colors for the same type of features
            def cat_to_color(cat, onlyKey=None):
                s = str(cat)
                if onlyKey is not None:
                    if onlyKey == s:
                        return plt.cm.Blues(0.65)
                    else:
                        return (1.0, 1.0, 1.0, 0.0)
                else:
                    # For wind, blue
                    if s.startswith('Wind'):
                        group = [c for c in unique_cats if str(c).startswith('Wind')]
                        t = group.index(cat) / max(len(group) - 1, 1)
                        return (1.0, 1.0, 1.0, 0.0)
                    # For magnetic, red
                    elif s.startswith('Geomagnetic'):
                        group = [c for c in unique_cats if str(c).startswith('Geomagnetic')]
                        t = group.index(cat) / max(len(group) - 1, 1)
                        return plt.cm.Reds(0.65 + t * 0.30)
                    # For landmark, green
                    elif s.startswith('Landmark'):
                        group = [c for c in unique_cats if not str(c).startswith('Wind')
                                                        and not str(c).startswith('Geomagnetic')]
                        t = group.index(cat) / max(len(group) - 1, 1)
                        return plt.cm.Reds(0.5 + t * 0.30)
                    else:
                        return (1.0, 1.0, 1.0, 0.0)

            cat_colors = {cat: cat_to_color(cat, singlePlotFea) for cat in unique_cats}

            # Create ListedColormap and related norm
            color_list = [cat_colors[cat] for cat in unique_cats]
            key_cmap = ListedColormap(color_list)
            key_norm = plt.Normalize(vmin=0, vmax=max(n_cats - 1, 1))
        # If key is num field
        else:
            key_cmap, key_norm = _value_cmap_norm(key, key_vals_all.astype(float))

    for i, id in enumerate(unique_ids):
        sub_df = df[df['tag-local-identifier'] == id]
        x_proj, y_proj = _track_grid_to_proj(sub_df, proj_extent, areaInfo)

        # Color the segment based on key
        if key is not None:
            raw_vals = sub_df[key].values
            if is_categorical:
                key_vals = np.array([cat_to_idx.get(v, 0) for v in raw_vals], dtype=float)
            else:
                key_vals = raw_vals.astype(float)

            _draw_value_track(ax, crs_proj, x_proj, y_proj, key_vals, key_cmap, key_norm)

        elif otherAttribute is not None and "highlightExpert" in otherAttribute:
            if i == 0:
                ax.plot(
                    x_proj, y_proj, transform=crs_proj,
                    marker='o', markersize=0.05, linewidth=2,
                    color='red', label=f'ID {id}',
                    zorder=100
                )
            else:
                labelText = ''
                if 'simu' in id:
                    labelText = f'simu {i}'
                elif 'bear' in id:
                    labelText = 'bearing'
                elif 'gcEnd' in id:
                    labelText = 'gc SE'
                elif 'gc' in id:
                    labelText = 'gc S'
                elif 'ran' in id:
                    labelText = f'random {i}'

                ax.plot(
                    x_proj, y_proj, transform=crs_proj,
                    marker='o', markersize=0.05, linewidth=0.9,
                    color=cmap(i), label=labelText,
                    zorder=10
                )
        else:
            ax.plot(
                x_proj, y_proj, transform=crs_proj,
                marker='o', markersize=0.05, linewidth=0.9,
                color=cmap(i), label=f'ID {id}'
            )

    # Add colorbar for key field
    replacements = {
        'coastDistance_distanceN_2D':'Distance to coastline', 'waterDistance_dis2landWater_2D':'Distance to inland water', 'DEM_elevation_2D':'Elevation',
        'Wind_Tailwind-u100*v100_3D':'Tailwind','Wind_Headwind-u100*v100_3D':'Headwind',
        'Wind_CrosswindLeft-u100*v100_3D':'Left crosswind','Wind_CrosswindRight-u100*v100_3D':'Right crosswind',
        'Geomagnetic_DeltaF-F_3D':'Delta intensity','Geomagnetic_DeltaI-I_3D':'Delta inclination','Geomagnetic_AppDeltaI-I*D_3D':'Delta apparent inclination'
        }
    if key is not None:
        if is_categorical:
            plotTitle = replacements[singlePlotFea]
        else:
            # Keep the raw colorbar
            _add_track_colorbar(ax, key_cmap, key_norm, "%" if "_contribution_pct" in key else None)

    _set_track_axes(ax, crs_proj, proj_extent)

    # Set title
    _set_track_title(ax, plotTitle)

    # Plot matrix if necessary
    if matrix is not None:
        # Pcolormesh plots from low left, which is incosistent with numpy (up left)
        matrix = np.flipud(matrix)
        # Create proj grid
        x_lin = np.linspace(x_proj_min, x_proj_max, matrix.shape[1])
        y_lin = np.linspace(y_proj_min, y_proj_max, matrix.shape[0])
        x_proj_grid, y_proj_grid = np.meshgrid(x_lin, y_lin)

        # Clip matrix to valid area for plot
        valid_y, valid_x = np.where(~matrix.mask)
        if valid_y.size > 0 and valid_x.size > 0:
            row_min = max(int(valid_y.min() - (valid_y.max() - valid_y.min()) * 0.1), 0)
            row_max = min(int(valid_y.max() + (valid_y.max() - valid_y.min()) * 0.1), matrix.shape[0])
            col_min = max(int(valid_x.min() - (valid_x.max() - valid_x.min()) * 0.1), 0)
            col_max = min(int(valid_x.max() + (valid_x.max() - valid_x.min()) * 0.1), matrix.shape[1])

            matrix  = matrix[row_min:row_max+1, col_min:col_max+1]
            x_proj_grid = x_proj_grid[row_min:row_max+1, col_min:col_max+1]
            y_proj_grid = y_proj_grid[row_min:row_max+1, col_min:col_max+1]

            # Reset plot extent
            ax.set_extent([x_proj_grid.min(), x_proj_grid.max(),
                           y_proj_grid.min(), y_proj_grid.max()], crs=crs_proj)
            # Reset xy ticks to suit matrix
            xticks = np.linspace(x_proj_grid.min(), x_proj_grid.max(), 3)
            yticks = np.linspace(y_proj_grid.min() + (y_proj_grid.max() - y_proj_grid.min())/2,
                                 y_proj_grid.max(), 2)
            ax.set_xticks(xticks, crs=crs_proj)
            ax.set_yticks(yticks, crs=crs_proj)
        else:
            # If all grid in matrix is nan, use original extent
            ax.set_extent(proj_extent, crs=crs_proj)

        # Plot based on specific proj system
        if otherAttribute is not None and "asBuffer" in otherAttribute:
            # In this mode, only plot tracks but no matrix
            ax.pcolormesh(x_proj_grid, y_proj_grid, matrix,
                          transform=crs_proj, cmap='viridis', shading='auto', alpha=0)
        else:
            ax.pcolormesh(x_proj_grid, y_proj_grid, matrix,
                          transform=crs_proj, cmap='viridis', shading='auto')

    if otherAttribute is not None and "zoom2Track" in otherAttribute:
        _zoom_to_tracks(ax, crs_proj, df, proj_extent, areaInfo)

    return _show_or_return_track_fig(fig, single, savePath, saveFileName)

# 3D
def plot_tracks_singleFig_3d(df, unique_ids, proj_extent, areaInfo, timeGap_3D, 
                             plotTitle = None, fig = None, subplotID = None, savePath = None, saveFileName = None, otherAttribute = None):

    # Create figure and axes
    if fig is None or subplotID is None:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
    else:
        ax = fig.add_subplot(subplotID[0], subplotID[1], subplotID[2], projection='3d')

    # Calculate projection ratio
    x_proj_min, x_proj_max, y_proj_min, y_proj_max = proj_extent
    x_scale = (x_proj_max - x_proj_min) / areaInfo[1]
    y_scale = (y_proj_max - y_proj_min) / areaInfo[0]

    # Set color
    cmap = get_cmap('Dark2', len(unique_ids))

    # Plot trajectories
    z_min = 0 # Set time axis range 
    z_max = 0
    for i, id in enumerate(unique_ids):
        sub_df = df[df['tag-local-identifier'] == id]
        x = sub_df['x_grid_index'].values + 0.5
        y = sub_df['y_grid_index'].values + 0.5
        x_proj = x_proj_min + x * x_scale
        y_proj = y_proj_max - y * y_scale  # Reverse y axis
        color = cmap(i)
        z = sub_df['time_grid_index'].values
        z = z * timeGap_3D

        # Get the longest time period
        if i == 0:
            z_min = z.min()
            z_max = z.max()
        else:
            if z.min() < z_min:
                z_min = z.min()
            if z.max() > z_max:
                z_max = z.max()
        # Set time axis
        if i == len(unique_ids) - 1:
            z_ticks = np.arange(z_min, z_max + 1, timeGap_3D)
            if len(z_ticks) > 5:
                step = len(z_ticks) // 5
                z_ticks = z_ticks[::step]
            ax.set_zticks(z_ticks)

        if otherAttribute is not None and "highlightExpert" in otherAttribute:
            if i == 0:
                ax.plot(x_proj, y_proj, z, marker='o', markersize=1.5, linewidth=3.7, color='red', label=f'ID {id}')
            else:
                ax.plot(x_proj, y_proj, z, marker='o', markersize=1.5, linewidth=2.2, color=color, label=f'Simu {i}')
        else:
            ax.plot(x_proj, y_proj, z, marker='o', markersize=1.5, linewidth=2.2, color=color, label=f'ID {id}')

    # Set label and legend
    # Few ticks: lon/lat labels are long and overlap with 5 ticks.
    # x: edges + centre; y: centre + top, so the x-end and y-start labels do not collide at the corner
    xticks = np.linspace(x_proj_min, x_proj_max, 3)
    yticks = np.linspace(y_proj_min + (y_proj_max - y_proj_min) / 2, y_proj_max, 2)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    # Fix x/y limits to the full extent so the ticks above sit at edges / centre
    ax.set_xlim(x_proj_min, x_proj_max)
    ax.set_ylim(y_proj_min, y_proj_max)
    ax.tick_params(axis='y', pad=12, labelsize=19)
    ax.tick_params(axis='z', pad=10, labelsize=19)
    ax.tick_params(axis='x', pad=3, labelsize=19)

    if plotTitle is not None:
        if fig is None or subplotID is None:
            plt.title(plotTitle, fontsize=15)
        else:
            ax.set_title(plotTitle, fontsize=15)

    if otherAttribute is not None and "zoom2Track" in otherAttribute:

        # ---Set ratio of XY canvas---
        r = (x_proj_max - x_proj_min) / (y_proj_max - y_proj_min)

        # ---Get spatial range of trajectories---
        xmin_idx = df['x_grid_index'].min()
        xmax_idx = df['x_grid_index'].max()
        ymin_idx = df['y_grid_index'].min()
        ymax_idx = df['y_grid_index'].max()

        # ---Convert to proj coordinates---
        Wt = (xmax_idx - xmin_idx) * x_scale
        Ht = (ymax_idx - ymin_idx) * y_scale
        rt = Wt / Ht

        x_center = x_proj_min + 0.5 * (xmin_idx + xmax_idx) * x_scale
        y_center = y_proj_max - 0.5 * (ymin_idx + ymax_idx) * y_scale  # Reverse y axis

        # ---Set canvas ratio---
        if rt < r:
            H_new = Ht
            W_new = r * H_new
        else:
            W_new = Wt
            H_new = W_new / r

        # Zoom in ratio
        W_new *= 1.2
        H_new *= 1.2

        # ---Set range for axes---
        # For spatial axes
        ax.set_xlim(x_center - W_new / 2, x_center + W_new / 2)
        ax.set_ylim(y_center - H_new / 2, y_center + H_new / 2)
        # For time axes
        ax.set_zlim(z_min, z_max)

        xticks = np.linspace(x_center - W_new / 2, x_center + W_new / 2, 3)
        yticks = np.linspace(y_center, y_center + H_new / 2, 2)
        ax.set_xticks(xticks)
        ax.set_yticks(yticks)

    # Label x/y ticks with lon/lat (tick positions unchanged; same LCC as the 2D maps)
    crs_proj = ccrs.LambertConformal(
        central_longitude=57.5, central_latitude=61,
        standard_parallels=(75, 50),
        false_easting=5_000_000, false_northing=5_000_000
    )
    set_lonlat_tick_formatters(ax, crs_proj)

    if fig is None or subplotID is None:
        if savePath is not None:
            for i in savePath:
                plt.savefig(i + "/fig_" + saveFileName + ".png", dpi = 1000, bbox_inches = "tight")
        plt.show()
    else:
        return fig

# Main processing
def plot_tracks(csv_path, proj_extent, areaInfo, mode, 
                plotTitle = None, 
                matrix = None, # Can use matrix as background
                subplotInfo = None, timeGap_3D = None, savePath = None, saveFileName = None, otherAttribute = None, timeBefore = None, # Plot setting
                trackNum = None, # How many tracks we would like to plot
                specificID = None, # Plot specific individuals only
                key = None, featureName = None
                ): 

    # Mode 0: Read single csv file and plot
    if mode == 0:
        df = pd.read_csv(csv_path)
        if timeBefore is not None:
            df = df[df['time_grid_index'] < timeBefore]
        unique_ids = df['tag-local-identifier'].unique()
        if timeGap_3D is not None:
            plot_tracks_singleFig_3d(df, unique_ids, proj_extent, areaInfo, timeGap_3D,
                                     plotTitle = plotTitle, savePath = savePath, saveFileName = saveFileName, otherAttribute = otherAttribute)
        else:
            plot_tracks_singleFig(df, unique_ids, proj_extent, areaInfo,
                                  plotTitle = plotTitle, matrix = matrix, savePath = savePath, saveFileName = saveFileName, 
                                  otherAttribute = otherAttribute, key = key, featureName = featureName)

    # Mode 1: Read csv files list and plot all exp and simu tracks in one figrue
    elif mode == 1:
        df_multi = []
        for file in csv_path:
            df_single = pd.read_csv(file)
            df_multi.append(df_single)
        df = pd.concat(df_multi, ignore_index=True)
        unique_ids = df['tag-local-identifier'].unique()
        if timeGap_3D is not None:
            plot_tracks_singleFig_3d(df, unique_ids, proj_extent, areaInfo, timeGap_3D,
                                     title = plotTitle, savePath = savePath, saveFileName = saveFileName, otherAttribute = otherAttribute)
        else:
            plot_tracks_singleFig(df, unique_ids, proj_extent, areaInfo,
                                  title = plotTitle, matrix = matrix, savePath = savePath, saveFileName = saveFileName, otherAttribute = otherAttribute)

    # Mode 2: Plot exp and simu tracks that start from same point (in each single plot format)
    elif mode == 2:
        df_multi = []
        for file in csv_path:
            df_single = pd.read_csv(file)

            # For plot specific ID only
            if specificID is not None:
                # For expert tracks
                if 'individual-local-identifier' in df_single.columns:
                    df_single = df_single[df_single['individual-local-identifier'].isin(specificID)]
                # For simulated tracks
                else:
                    df_single = df_single[df_single['belong_expert'].apply(lambda x: x.split('-')[0]).isin(specificID)]

            df_multi.append(df_single)
        df_all = pd.concat(df_multi, ignore_index=True)
        # Extract start point of each track
        df_all['start_x'] = df_all.groupby('tag-local-identifier')['x_grid_index'].transform('first')
        df_all['start_y'] = df_all.groupby('tag-local-identifier')['y_grid_index'].transform('first')
        df_all['start_time'] = df_all.groupby('tag-local-identifier')['time_grid_index'].transform('first')
        df_all['start_point'] = list(zip(df_all['start_y'], df_all['start_x'], df_all['start_time']))
        # Group by start points, one start point one plot
        grouped = df_all.groupby('start_point')
        for i, (start_point, group_df) in enumerate(grouped):

            #---How many tracks we would like to plot---
            if trackNum is not None:
                all_unique_ids = group_df['tag-local-identifier'].unique()
                unique_ids = sorted(all_unique_ids)[:trackNum]
                group_df = group_df[group_df['tag-local-identifier'].isin(unique_ids)]
            else:
                unique_ids = group_df['tag-local-identifier'].unique()

            title = f"{unique_ids[0]}"
            if timeGap_3D is not None:
                plot_tracks_singleFig_3d(group_df, unique_ids, proj_extent, areaInfo, timeGap_3D,
                                         plotTitle = title, savePath = savePath, saveFileName = saveFileName, otherAttribute = otherAttribute)
            else:
                plot_tracks_singleFig(group_df, unique_ids, proj_extent, areaInfo,
                                      plotTitle = title, savePath = savePath, saveFileName = saveFileName, otherAttribute = otherAttribute)

    # Mode 3: Plot exp and simu tracks that start from same point (in subplot format)
    elif mode == 3 and subplotInfo is not None:
        df_multi = []
        for i, file in enumerate(csv_path):
            df_single = pd.read_csv(file)
            df_single['source_file'] = f'file_{i+1}'  # Tag file source for each track

            # For plot specific ID only
            if specificID is not None:
                # For expert tracks
                if 'individual-local-identifier' in df_single.columns:
                    if "segment" in specificID[1]:
                        df_single = df_single[df_single['tag-local-identifier'].isin(specificID[0])]
                    else:
                        df_single = df_single[df_single['individual-local-identifier'].isin(specificID[0])]
                # For simulated tracks
                else:
                    if "segment" in specificID[1]:
                        df_single = df_single[df_single['belong_expert'].isin(specificID[0])]
                    else:
                        df_single = df_single[df_single['belong_expert'].apply(lambda x: x.split('-')[0]).isin(specificID[0])]

            df_multi.append(df_single)
        df_all = pd.concat(df_multi, ignore_index=True)
        # Extract start point of each track
        df_all['start_x'] = df_all.groupby('tag-local-identifier')['x_grid_index'].transform('first')
        df_all['start_y'] = df_all.groupby('tag-local-identifier')['y_grid_index'].transform('first')
        df_all['start_time'] = df_all.groupby('tag-local-identifier')['time_grid_index'].transform('first')
        df_all['start_point'] = list(zip(df_all['start_y'], df_all['start_x'], df_all['start_time']))

        # For plot specific ID only
        if specificID is not None:
            subplotInfo[0] = df_all['belong_expert'].nunique() # Change subplot num

        # Get first row for each track
        first_rows = df_all.groupby('tag-local-identifier').first().reset_index()
        # Calculate num of file sources for each start point
        start_point_file_counts = (
            first_rows.groupby('start_point')['source_file']
            .nunique()
            .to_dict()
        )
        # Group by start_point, one start point one plot
        grouped = df_all.groupby('start_point')
        n_rows = (subplotInfo[0] + 2) // 3
        n_columns = 3
        if timeGap_3D is not None:
            fig = plt.figure(figsize=(subplotInfo[2][0]*subplotInfo[2][2], subplotInfo[2][1]*subplotInfo[2][2]*n_rows))
        else:
            fig = plt.figure(figsize=(subplotInfo[1][0]*subplotInfo[1][2], subplotInfo[1][1]*subplotInfo[1][2]*n_rows))
        currentIndex = 1
        for start_point, group_df in grouped:
            file_count = start_point_file_counts.get(start_point, 0)
            if file_count > 1:
                subplotID = [n_rows, n_columns, currentIndex]
                currentIndex += 1

                #---How many tracks we would like to plot---
                if trackNum is not None:
                    all_unique_ids = group_df['tag-local-identifier'].unique()
                    unique_ids = sorted(all_unique_ids)[:trackNum]
                    group_df = group_df[group_df['tag-local-identifier'].isin(unique_ids)]
                else:
                    unique_ids = group_df['tag-local-identifier'].unique()

                if timeGap_3D is not None:
                    plot_tracks_singleFig_3d(group_df, unique_ids, proj_extent, areaInfo, timeGap_3D, 
                                             plotTitle = plotTitle, fig = fig, subplotID = subplotID, otherAttribute = otherAttribute)
                else:
                    plot_tracks_singleFig(group_df, unique_ids, proj_extent, areaInfo, 
                                          plotTitle = plotTitle, fig = fig, subplotID = subplotID, otherAttribute = otherAttribute)
        plt.tight_layout()
        if savePath is not None:
            for i in savePath:
                plt.savefig(i + "/fig_" + saveFileName + ".png", dpi = 1000, bbox_inches = "tight")
        plt.show()

    elif mode == 4:
        df = pd.read_csv(csv_path)
        if timeBefore is not None:
            df = df[df['time_grid_index'] < timeBefore]
        unique_ids = df['tag-local-identifier'].unique()
        plot_trackReward(df, unique_ids, proj_extent, areaInfo,
                        plotTitle = plotTitle,savePath = savePath, saveFileName = saveFileName, 
                        otherAttribute = otherAttribute, key = key)
