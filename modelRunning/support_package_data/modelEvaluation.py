#--------------------------------------------------
# This file achieve the following functions:
# 1 - Geometric similarity evaluation.
# 2 - Feature matching evaluation.
# 3 - Evaluate temporal variation based on simulations.
#--------------------------------------------------

# External libraries
from __future__ import annotations
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.multitest import multipletests
from scipy.stats import gaussian_kde
import matplotlib.ticker as mticker
import random
from scipy.stats import wasserstein_distance
from scipy.stats import ks_2samp
import os
from typing import Dict, List
from itertools import combinations

#--------------------------------------------------
# 1 - Geometric similarity evaluation.
#--------------------------------------------------
# ----------------- 1-1 Similarity calculation -----------------
def load_real_trajectories(csv_path):

    df = pd.read_csv(csv_path, dtype={"tag-local-identifier": str})
    trajectories = {}
    for traj_id, group in df.groupby("tag-local-identifier", sort=False):
        group_sorted = group.sort_values("time_grid_index")
        trajectories[traj_id] = group_sorted[["y_grid_index", "x_grid_index", "time_grid_index"]].to_numpy(dtype=float)
    return trajectories

def load_sim_trajectories(csv_path):

    df = pd.read_csv(csv_path, dtype={"tag-local-identifier": str, "belong_expert": str})
    sim_groups = {}
    for real_id, outer_group in df.groupby("belong_expert", sort=False):
        sim_groups[real_id] = {}
        for sim_id, inner_group in outer_group.groupby("tag-local-identifier", sort=False):
            inner_sorted = inner_group.sort_values("time_grid_index")
            sim_groups[real_id][sim_id] = inner_sorted[["y_grid_index", "x_grid_index", "time_grid_index"]].to_numpy(dtype=float)
    return sim_groups

# Similarity evaluation
# Spatial
def owd_distance(traj_a, traj_b):

    A = traj_a[:, :2]  # Select only y, x.
    B = traj_b[:, :2]

    total_dist = 0.0

    for a in A:
        # Compute distances from this point to all points in B.
        dists = np.sqrt(np.sum((B - a) ** 2, axis=1))
        total_dist += np.min(dists)

    return total_dist / len(A)

def owd_symmetric(traj_a, traj_b):
    d_ab = owd_distance(traj_a, traj_b)
    d_ba = owd_distance(traj_b, traj_a)
    return 0.5 * (d_ab + d_ba)

# Spatial-temporal
def dtw_similarity(traj_a, traj_b, weights=(1.0, 1.0, 0)):

    w = np.array(weights, dtype=float)
    n, m = len(traj_a), len(traj_b)

    cost = np.full((n, m), np.inf)
    length = np.zeros((n, m))  # path length

    cost[0, 0] = np.sqrt(np.sum(w * (traj_a[0] - traj_b[0]) ** 2))
    length[0, 0] = 1

    for j in range(1, m):
        dist = np.sqrt(np.sum(w * (traj_a[0] - traj_b[j]) ** 2))
        cost[0, j] = cost[0, j - 1] + dist
        length[0, j] = length[0, j - 1] + 1

    for i in range(1, n):
        dist = np.sqrt(np.sum(w * (traj_a[i] - traj_b[0]) ** 2))
        cost[i, 0] = cost[i - 1, 0] + dist
        length[i, 0] = length[i - 1, 0] + 1

    for i in range(1, n):
        for j in range(1, m):
            dist = np.sqrt(np.sum(w * (traj_a[i] - traj_b[j]) ** 2))

            choices = [
                (cost[i - 1, j], length[i - 1, j]),
                (cost[i, j - 1], length[i, j - 1]),
                (cost[i - 1, j - 1], length[i - 1, j - 1])
            ]

            min_cost, min_len = min(choices, key=lambda x: x[0])

            cost[i, j] = dist + min_cost
            length[i, j] = min_len + 1

    return float(cost[n - 1, m - 1]) / length[n - 1, m - 1] # Consider as mean DTW error for track with different length

# Heading
def compute_headings(traj):

    coords = traj[:, :2]  # Select only (y, x).

    # Displacement vectors
    delta = np.diff(coords, axis=0)

    # Remove zero movements to avoid NaN.
    mask = np.linalg.norm(delta, axis=1) > 0
    delta = delta[mask]

    headings = np.arctan2(delta[:, 0], delta[:, 1])  # Note the y,x order.

    return headings

def directional_similarity_cosine(traj_a, traj_b):

    h1 = compute_headings(traj_a)
    h2 = compute_headings(traj_b)

    if len(h1) == 0 or len(h2) == 0:
        return np.nan

    v1 = np.array([np.mean(np.cos(h1)), np.mean(np.sin(h1))])
    v2 = np.array([np.mean(np.cos(h2)), np.mean(np.sin(h2))])

    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)

    if norm1 == 0 or norm2 == 0:
        return np.nan

    cos_sim = np.dot(v1, v2) / (norm1 * norm2)

    return cos_sim  # [-1,1]; larger values indicate greater similarity.

# Main processing
def compute_trajectory_similarities(real_csv, sim_csv, mode):

    real_trajs = load_real_trajectories(real_csv)
    sim_trajs  = load_sim_trajectories(sim_csv)

    results = {}

    for real_id, real_arr in real_trajs.items():
        if real_id not in sim_trajs:
            # For current track, can not find simulated tracks
            results[real_id] = {}
            continue

        sim_dict = sim_trajs[real_id]
        scores = {}

        # Evaluate similarity
        for sim_id, sim_arr in sim_dict.items():

            if mode == "spatial":
                score = owd_symmetric(real_arr, sim_arr)
            elif mode == "spatial-temporal":
                score = dtw_similarity(real_arr, sim_arr)
            elif mode == "heading":
                score = directional_similarity_cosine(real_arr, sim_arr)
            else:
                exit(0)
            scores[sim_id] = score

        results[real_id] = scores

    return results

# Save similarity results as CSV (and reverse)
def similarityResults_to_CSV(data, csv_filepath):

    records = []
    for outer_key, inner_dict in data.items():
        for inner_key, value in inner_dict.items():
            records.append({
                'trackID': outer_key,
                'simuID': inner_key,
                'similarity': value
            })

    df = pd.DataFrame(records)
    df.to_csv(csv_filepath, index=False)

def CSV_to_similarityResults(csv_filepath):

    df = pd.read_csv(csv_filepath)

    data = {}
    for outer_key, group in df.groupby('trackID'):
        data[outer_key] = dict(zip(group['simuID'], group['similarity']))

    return data


# ----------------- 1-2 Evaluate similarity results -----------------
def get_similarityStats(models_dict, outputFile):
    """
    Two-level aggregation:
    Level 1: Average 100 simulations per bird to represent that bird's performance.
    Level 2: Compute distribution statistics across all birds.
    """

    # Transform similarity dict to dataFrame
    records = []
    for model_name, model_dict in models_dict.items():
        for bird_id, simus in model_dict.items():
            for simu_id, sim_val in simus.items():
                records.append({
                    'real_id':    bird_id,
                    'model':      model_name,
                    'simu_id':    simu_id,
                    'similarity': sim_val
                })
    df_long = pd.DataFrame(records)

    # Level 1: Average per bird × model to reduce simulation randomness.
    bird_mean = (df_long
                 .groupby(['model', 'real_id'])['similarity']
                 .mean()
                 .reset_index()
                 .rename(columns={'similarity': 'mean_similarity'}))

    # Level 2: Statistics across birds
    stats_summary = (bird_mean
                     .groupby('model')['mean_similarity']
                     .agg(
                         mean='mean',
                         median='median',
                         std='std',
                         q25=lambda x: x.quantile(0.25),
                         q75=lambda x: x.quantile(0.75),
                     )
                     .reset_index())

    stats_summary['iqr'] = stats_summary['q75'] - stats_summary['q25']

    # Export statistics across birds.
    stats_summary.to_csv(outputFile, index=False)

    return bird_mean

def get_similaritySignificance_amongBaselines(bird_mean_df, main_model_name, mode, outputFile):
    """
    Main model vs each baseline: paired Wilcoxon tests with Bonferroni correction.
    Pair observations from the same bird (bird_id).
    """
    # Convert to wide format: rows=bird_id, columns=model.
    wide = bird_mean_df.pivot(index='real_id', 
                              columns='model', 
                              values='mean_similarity')

    baselines = [col for col in wide.columns if col != main_model_name]

    raw_results = []
    p_values    = []

    for baseline in baselines:
        # Keep complete pairs with data for the same bird in both models.
        paired = wide[[main_model_name, baseline]].dropna()
        main_scores     = paired[main_model_name].values
        baseline_scores = paired[baseline].values

        if mode == "heading":
            stat, p = stats.wilcoxon(main_scores, baseline_scores, alternative='greater')
        else:
            stat, p = stats.wilcoxon(main_scores, baseline_scores, alternative='less') # Lower similarity scores for the main model indicate greater similarity.

        # Effect size: rank-biserial correlation
        n = len(main_scores)
        effect_r = 1 - (2 * stat) / (n * (n + 1) / 2)

        raw_results.append({
            'comparison':    f'{main_model_name} vs {baseline}',
            'main_median':   np.median(main_scores),
            'base_median':   np.median(baseline_scores),
            'wilcoxon_stat': stat,
            'p_raw':         p,
            'effect_size_r': effect_r
        })
        p_values.append(p)

    # Bonferroni correction for multiple comparisons
    _, p_corrected, _, _ = multipletests(p_values, method='bonferroni')

    result_df = pd.DataFrame(raw_results)
    result_df['p_corrected'] = p_corrected
    result_df['significant'] = result_df['p_corrected'] < 0.05

    result_df.to_csv(outputFile, index=False)

def plot_similarity_ridge(bird_mean_df, mode, 
                          savePath = None, saveFileName = None,
                          show_box=True, show_scatter=True, ridge_min=None,
                          figsize=(10, 5), fontsize=20):
    # Fixed figsize and margins without bbox_inches="tight"
    # Keep spatial / spatial-temporal / heading plots identical in size and axes position for vertical alignment in the paper.

    _RC = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#000000",
        "axes.linewidth": 1.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "axes.labelcolor": "#000000",
        "text.color": "#000000",
    }

    model_order = ['Main', 'Geomagnetic', 'Landmark', 'Wind']
    palette     = {'Main': "#FF0000", 'Geomagnetic': "#E69F00", 'Landmark': "#009E73", 'Wind': "#56B4E9"}

    RIDGE_HEIGHT   = 0.75
    ROW_STEP       = 1.6
    BOX_OFFSET     = 0.17
    SCATTER_OFFSET = 0.50
    BOX_HALF       = 0.3

    n = len(model_order)
    # The first entry in model_order is at the top (largest y).
    y_pos = {m: (n - 1 - i) * ROW_STEP for i, m in enumerate(model_order)}

    all_vals = bird_mean_df['mean_similarity'].dropna().values
    x_pad    = (all_vals.ptp() or 1) * 0.08

    if mode == "heading":
        x_left, x_right = -1, 1
    else:
        x_left  = ridge_min if ridge_min is not None \
                  else max(0, all_vals.min() - x_pad)
        x_right = all_vals.max() + x_pad

    x_grid = np.linspace(x_left, x_right, 512)

    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=figsize)
        rng = np.random.default_rng(42)

        for model in model_order:
            subset = bird_mean_df.loc[
                bird_mean_df['model'] == model, 'mean_similarity'
            ].dropna().values
            color  = palette[model]
            base_y = y_pos[model]

            # KDE ridges
            if len(subset) >= 2:
                kde = gaussian_kde(subset, bw_method='scott')
                y_kde = kde(x_grid)
                y_kde = y_kde / y_kde.max() * RIDGE_HEIGHT

                # Set a density threshold, e.g. 1% of the maximum density.
                density_threshold = 0.01  # Retain only regions above 1% of the maximum density.
                mask = y_kde > density_threshold

                # Also apply ridge_min if specified.
                if ridge_min is not None:
                    mask = mask & (x_grid >= ridge_min)

                xplot = x_grid[mask]
                yplot = y_kde[mask]

                if len(xplot) > 1:
                    ax.fill_between(xplot, base_y, base_y + yplot,
                                    color=color, alpha=0.35, linewidth=0)
                    ax.plot(xplot, base_y + yplot,
                            color="#000000", linewidth=1.0, alpha=0.90)

            # Boxplot (optional)
            if show_box and len(subset) >= 1:
                box_y = base_y - BOX_OFFSET

                # Use matplotlib's built-in horizontal boxplot.
                bp = ax.boxplot(subset, 
                                positions=[box_y],
                                widths=BOX_HALF,
                                vert=False,
                                patch_artist=True,
                                showfliers=False)

                bp['boxes'][0].set_facecolor(color)
                bp['boxes'][0].set_alpha(0.78)
                bp['boxes'][0].set_edgecolor('#000000')
                bp['boxes'][0].set_linewidth(1.0)

                bp['medians'][0].set_color('#000000')
                bp['medians'][0].set_linewidth(1.8)

                for whisker in bp['whiskers']:
                    whisker.set_color('#000000')
                    whisker.set_linewidth(1.0)

                for cap in bp['caps']:
                    cap.set_color('#000000')
                    cap.set_linewidth(1.0)

            # Scatter jitter (optional)
            if show_scatter and len(subset) > 0:
                jitter = rng.uniform(-0.03, 0.03, size=len(subset))
                ax.scatter(
                    subset,
                    base_y - SCATTER_OFFSET + jitter,
                    color=color, s=30, alpha=0.72, zorder=3,
                    linewidths=0.4, edgecolors="#000000",
                )

            # Model labels to the left of the y axis
            ax.text(-0.01, base_y, model,
                    transform=ax.get_yaxis_transform(),
                    ha='right', va='bottom', fontsize=fontsize,
                    color="#000000")

        # Decorations
        ax.set_xlim(x_left, x_right)
        ax.set_ylim(
            min(y_pos.values()) - SCATTER_OFFSET - 0.2,
            max(y_pos.values()) + RIDGE_HEIGHT + 0.1,
        )
        ax.set_yticks([])

        if mode == "spatial":
            metric = "OWD"
        elif mode == "spatial-temporal":
            metric = "DTW"
        else:
            metric = "Cosine"
        ax.set_xlabel(f'{metric} value', fontsize=fontsize, labelpad=4)
        ax.tick_params(labelsize=fontsize)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=6))

        if mode == "heading":
            ax.invert_xaxis()

        # Fix margins to align axes positions vertically across all three modes.
        fig.subplots_adjust(left=0.20, right=0.97, bottom=0.22, top=0.98)

        if savePath is not None:
            for i in savePath:
                plt.savefig(i + "/fig_" + saveFileName + ".png", dpi = 1000)

        plt.show()


#--------------------------------------------------
# 2 - Feature matching evaluation.
#--------------------------------------------------
# ---Calculate proj bearing for simulated results---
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

    group['proj_bearing'] = proj_bearing

    return group


# n equally spaced ticks that cover [lo, hi] and include 0, with the smallest step (sig_digits significant digits).
# Excursions past 0 below tol of the data span get no tick. Returns (ticks, decimals of the tick labels).
def _ticks_with_zero(lo, hi, n=5, tol=0.12, sig_digits=2):
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi - lo <= 0:   # No data / all values 0
        lo, hi = -1.0, 1.0
    span = hi - lo
    if -lo < tol * span:
        lo = 0.0
    elif hi < tol * span:
        hi = 0.0

    best = None
    for j in range(n):
        below, above = j, n - 1 - j                 # steps below / above 0
        if (lo < 0 and below == 0) or (hi > 0 and above == 0):
            continue
        need = max(-lo / below if below else 0.0, hi / above if above else 0.0)
        if best is None or need < best[0]:
            best = (need, j)
    need, j = best
    # Round the step up to sig_digits significant digits
    unit = 10.0 ** (np.floor(np.log10(need)) - (sig_digits - 1))
    step = np.ceil(need / unit * (1 - 1e-9)) * unit
    decimals = int(max(0, -np.floor(np.log10(unit) + 1e-9)))
    return (np.arange(n) - j) * step, decimals

def _format_tick(v, decimals):
    return f"{round(v, decimals) + 0.0:.{decimals}f}"   # + 0.0: no "-0"

# Y axis of a feature panel: 5 equally spaced ticks including 0, in the units of the tick labels
# (physical units when minmaxArr = [vmin, vmax, vmean, vstd] of the z-scored feature is given)
def _set_feature_yticks(ax, minmaxArr=None, n=5, pad=0.03):
    z_lo, z_hi = ax.dataLim.intervaly
    if minmaxArr is not None:
        mean, std = float(minmaxArr[2]), float(minmaxArr[3])
        to_label, to_z = (lambda z: std * z + mean), (lambda v: (v - mean) / std)
    else:
        to_label = to_z = (lambda v: v)
    ticks, decimals = _ticks_with_zero(to_label(z_lo), to_label(z_hi), n)
    z_ticks = to_z(ticks)
    span = z_ticks[-1] - z_ticks[0]
    # Limits span the ticks and all data (a small excursion past 0 may lie outside the ticks)
    ax.set_ylim(min(z_ticks[0], z_lo) - pad * span, max(z_ticks[-1], z_hi) + pad * span)
    ax.set_yticks(z_ticks)
    ax.set_yticklabels([_format_tick(v, decimals) for v in ticks])

# Axes size of each panel and figure margins / gaps (inches: left, right, bottom, top, horizontal, vertical).
# Fixed because the figure is saved without cropping; widen left for longer y labels.
FEATURE_VISITED_AX_SIZE = (5.6, 3.0)
FEATURE_VISITED_MARGINS = (1.05, 0.15, 0.8, 0.1, 1.55, 0.9)

# ---Compare visited feature values under single expert---
def plot_trackFeature_visited(expert_csv, sim_csv, feature_key, n_sim_trajs, 
                              savePath = None, saveFileName = None, expert_list = None, minmaxArr = None):

    # Use local rc settings without affecting global settings.
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#000000",
        "axes.linewidth": 0.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "axes.labelcolor": "#000000",
        "text.color": "#000000",
        "axes.grid": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "legend.edgecolor": "#cccccc",
        "legend.facecolor": "white",
        "legend.fontsize": 8,
    }

    featureNameReplace = {
        'coastDistance_distanceN_2D':'DistCoast (km)',
        'waterDistance_dis2landWater_2D':'DistWater (km)',
        'DEM_elevation_2D':'Elev (m)',
        'Wind_Tailwind-u100*v100_3D':'TW (m/s)','Wind_Headwind-u100*v100_3D':'HW (m/s)',
        'Wind_CrosswindLeft-u100*v100_3D':'LCW (m/s)','Wind_CrosswindRight-u100*v100_3D':'RCW (m/s)',
        'Geomagnetic_DeltaF-F_3D':'ΔF (nT)','Geomagnetic_DeltaI-I_3D':'ΔI (°)',
        'Geomagnetic_AppDeltaI-I*D_3D':'Delta Apparent Inclination (°)'
        }

    # Helper: aggregate a single trajectory by time_grid_index using means.
    def _agg_traj(sub_df: pd.DataFrame) -> pd.Series:
        return sub_df.groupby("time_grid_index")[feature_key].mean().sort_index()

    # Helper: average each trajectory over time, then compute mean/std across trajectories.
    def _agg_group(group_df: pd.DataFrame, traj_ids: list):
        per_traj = [_agg_traj(group_df[group_df[id_col] == tid]) for tid in traj_ids]
        combined = pd.concat(per_traj, axis=1)          # index = time, cols = trajs
        times  = combined.index.to_numpy()
        mean_v = combined.mean(axis=1).to_numpy()
        std_v  = combined.std(axis=1, ddof=1).fillna(0).to_numpy()
        return times, mean_v, std_v

    exp_df = pd.read_csv(expert_csv)
    sim_df = pd.read_csv(sim_csv)

    id_col = "tag-local-identifier"
    belong_col = "belong_expert"

    # Determine the expert list.
    all_experts = exp_df[id_col].unique().tolist()
    if expert_list:
        target_experts = [e for e in expert_list if e in all_experts]
        missing = set(str(e) for e in expert_list) - set(str(e) for e in target_experts)
        if missing:
            print(f"[Warning] Expert IDs not found; ignored: {missing}")
    else:
        target_experts = all_experts

    if not target_experts:
        raise ValueError("No experts to plot; check the expert_list parameter.")

    n_experts = len(target_experts)

    # Layout
    ncols = min(n_experts, 3)
    nrows = int(np.ceil(n_experts / ncols))

    with plt.rc_context(rc):
        # Fixed inner plot area and fixed figure size: every panel has the same axes size (inches) whatever its
        # tick labels, and the figure is saved uncropped
        ax_w, ax_h = FEATURE_VISITED_AX_SIZE
        left, right, bottom, top, wspace, hspace = FEATURE_VISITED_MARGINS
        fig_w = left + ncols * ax_w + (ncols - 1) * wspace + right
        fig_h = bottom + nrows * ax_h + (nrows - 1) * hspace + top
        fig = plt.figure(figsize=(fig_w, fig_h))
        flat_axes = []
        for i in range(n_experts):
            r, c = divmod(i, ncols)
            x0 = left + c * (ax_w + wspace)
            y0 = fig_h - top - (r + 1) * ax_h - r * hspace
            flat_axes.append(fig.add_axes([x0 / fig_w, y0 / fig_h, ax_w / fig_w, ax_h / fig_h]))

        for idx, expert_id in enumerate(target_experts):
            ax = flat_axes[idx]

            # Expert mean curve
            exp_agg = _agg_traj(exp_df[exp_df[id_col] == expert_id])
            ax.plot(exp_agg.index, exp_agg.values,
                    color="#F39B7F", linewidth=2, linestyle="-",
                    zorder=5, label="Expert")

            # Sim: thin individual lines (solid, low opacity), dashed mean, and ±1 std shading.
            sim_group = sim_df[sim_df[belong_col] == expert_id]
            sim_ids   = sim_group[id_col].unique().tolist()

            if sim_ids:

                # Layer 1: individual sim trajectories (solid, low opacity), randomly sampling n_sim_trajs.
                if len(sim_ids) > n_sim_trajs:
                    sim_sample_ids = random.Random(42).sample(sim_ids, n_sim_trajs)
                else:
                    sim_sample_ids = sim_ids
                for i, sid in enumerate(sim_sample_ids):
                    agg = _agg_traj(sim_group[sim_group[id_col] == sid])
                    ax.plot(agg.index, agg.values,
                            color="#4DBBD5", linewidth=1, linestyle="-",
                            alpha=0.30, zorder=2,
                            label="Simulated (individual)" if i == 0 else "_nolegend_")

                # Layer 2: mean ± std across trajectories (dashed line and shading).
                t_sim, m_sim, s_sim = _agg_group(sim_group, sim_ids)

                ax.fill_between(t_sim, m_sim - s_sim, m_sim + s_sim,
                                color="#4DBBD5", alpha=0.12, zorder=3, linewidth=0)
                ax.plot(t_sim, m_sim,
                        color="#4DBBD5", linewidth=2, linestyle="--",
                        zorder=4, label=f"Simulated mean (n={len(sim_ids)})")

            ax.set_xlabel("Hours", fontsize=20, labelpad=5)
            ax.set_ylabel(featureNameReplace[feature_key], fontsize=20, labelpad=5)
            ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=6))
            ax.tick_params(labelsize=19)
            # 5 equally spaced y ticks including 0 (labels in physical units when minmaxArr is given)
            _set_feature_yticks(ax, minmaxArr)
            ax.margins(x=0)


        if savePath is not None:
            if "*" in saveFileName:
                saveFileName = saveFileName.replace("*", "")
            for i in savePath:
                plt.savefig(i + "/fig_" + saveFileName + ".png", dpi = 1000, )

        plt.show()

# ---Compare visited feature values in global level---
# Get feature exp diff distribution
def _distribution_metrics(exp_vals, sim_vals):

    exp_vals = exp_vals[np.isfinite(exp_vals)]
    sim_vals = sim_vals[np.isfinite(sim_vals)]

    if len(exp_vals) == 0 or len(sim_vals) == 0:
        return dict(mean_diff=np.nan, sign_mean_diff=np.nan,
                    std_diff=np.nan,  sign_std_diff=np.nan)

    mean_diff = float(abs(exp_vals.mean() - sim_vals.mean()))

    return dict(mean_diff=mean_diff)

def _per_expert_wasserstein(exp_vals, sim_vals):

    exp_vals = exp_vals[np.isfinite(exp_vals)]
    sim_vals = sim_vals[np.isfinite(sim_vals)]

    if len(exp_vals) == 0 or len(sim_vals) == 0:
        return dict(wass=np.nan)

    wass = wasserstein_distance(exp_vals, sim_vals)
    return dict(wass=float(wass))

# Kolmogorov-Smirnov test
def _per_expert_ks(exp_vals, sim_vals):

    exp_vals = exp_vals[np.isfinite(exp_vals)]
    sim_vals = sim_vals[np.isfinite(sim_vals)]

    if len(exp_vals) == 0 or len(sim_vals) == 0:
        return dict(ks_d=np.nan, ks_p=np.nan)

    d, p = ks_2samp(exp_vals, sim_vals)
    return dict(ks_d=float(d))

# Main function
# MD and WD are converted from z-score to min-max units with minmaxArr (rows [vmin, vmax, vmean, vstd] in
# feature_keys order); KS is unaffected by this transform.
def compute_feature_similarity(expert_csv, sim_csv, feature_keys, outputPath, minmaxArr,
                               savePath = None, saveFileName = None,
                               expert_list=None, n_bootstrap=500, subsample_size=None,
                               ):

    exp_df = pd.read_csv(expert_csv)
    sim_df = pd.read_csv(sim_csv)

    id_col = "tag-local-identifier"
    belong_col = "belong_expert"
    records = []

    # Determine the expert list.
    all_experts = exp_df[id_col].unique().tolist()
    if expert_list is not None:
        target_experts = [e for e in expert_list if e in all_experts]
        missing = set(str(e) for e in expert_list) - set(str(e) for e in target_experts)
        if missing:
            print(f"Expert no exist: {missing}")
    else:
        target_experts = all_experts

    # Compute for each expert.
    for expert_id in target_experts:

        exp_sub = exp_df[exp_df[id_col] == expert_id]
        sim_sub = sim_df[sim_df[belong_col] == expert_id]

        sim_ids = sim_sub[id_col].unique()
        if len(sim_ids) == 0:
            continue

        for feat in feature_keys:
            if feat not in exp_df.columns or feat not in sim_df.columns:
                print(f"No feature named {feat}")
                continue

            exp_vals = exp_sub[feat].dropna().values
            sim_vals = sim_sub[feat].dropna().values

            distributional = _distribution_metrics(exp_vals, sim_vals)
            ks_per = _per_expert_ks(exp_vals, sim_vals)
            wass_per = _per_expert_wasserstein(exp_vals, sim_vals)
            records.append({"Expert": expert_id, 
                            "Feature": feat, 
                            **distributional,
                            **wass_per,
                            **ks_per})

    if not records:
        raise ValueError("No valid calculation results; check the input data.")

    result_df = pd.DataFrame(records).set_index(["Expert", "Feature"])

    # Convert MD / WD from z-score units to min-max units (fraction of feature range).
    minmaxArr = np.asarray(minmaxArr, dtype=float)
    if len(minmaxArr) != len(feature_keys):
        raise ValueError(f"minmaxArr has {len(minmaxArr)} rows but feature_keys has {len(feature_keys)}; "
                         "they must be aligned (feature_list order of feature_minmax.npy).")
    vrange = minmaxArr[:, 1] - minmaxArr[:, 0]
    scale_by_feat = dict(zip(feature_keys,
                             np.where(vrange > 0, minmaxArr[:, 3] / np.where(vrange > 0, vrange, 1.0), np.nan)))
    row_scale = result_df.index.get_level_values("Feature").map(scale_by_feat).to_numpy(dtype=float)
    result_df["mean_diff"] = result_df["mean_diff"] * row_scale
    result_df["wass"] = result_df["wass"] * row_scale

    # Summarize per-expert results by feature.
    summary_dfs_list = []
    for feature_name in feature_keys:
        filtered_df = result_df.xs(feature_name, level='Feature')
        numeric_cols = filtered_df.select_dtypes(include=np.number).columns
        summary_mean = filtered_df[numeric_cols].mean().rename(f"{feature_name}_mean")
        summary_median = filtered_df[numeric_cols].median().rename(f"{feature_name}_median")
        summary_std = filtered_df[numeric_cols].std().rename(f"{feature_name}_std")
        summary_q3 = filtered_df[numeric_cols].agg(lambda x: x.quantile(0.75)).rename(f"{feature_name}_q3")
        summary_q1 = filtered_df[numeric_cols].agg(lambda x: x.quantile(0.25)).rename(f"{feature_name}_q1")
        summary_iqr = filtered_df[numeric_cols].agg(lambda x: x.quantile(0.75) - x.quantile(0.25)).rename(f"{feature_name}_iqr")
        summary_df_feature = pd.DataFrame([summary_mean, summary_median, summary_std, summary_q1, summary_q3, summary_iqr])
        summary_df_feature.index = pd.MultiIndex.from_tuples(
            [(feature_name, "mean"), ("", "median"), ("", "std"), ("", "q1"), ("", "q3"), ("", "iqr")], 
            names=["Feature", "Statistic"]
        )
        summary_dfs_list.append(summary_df_feature)

    # Summarize per-expert results globally.
    numeric_cols = result_df.select_dtypes(include=np.number).columns
    summary_mean = result_df[numeric_cols].mean().rename("ALL_mean")
    summary_median = result_df[numeric_cols].median().rename("ALL_median")
    summary_std  = result_df[numeric_cols].std().rename("ALL_std")
    summary_df   = pd.DataFrame([summary_mean, summary_median, summary_std])
    summary_df.index = pd.MultiIndex.from_tuples(
        [("ALL", "mean"), ("ALL", "median"), ("ALL", "std")], names=["Expert", "Feature"]
    )

    summary_dfs = pd.concat(summary_dfs_list)
    result_df.to_csv(outputPath + "featureMatching_perExp.csv", index=True)
    summary_dfs.to_csv(outputPath + "featureMatching_perFea.csv", index=True)
    summary_df.to_csv(outputPath + "featureMatching_all.csv", index=True)

    # Visualization
    metircs = ['mean_diff', 'wass', 'ks_d']
    for metric in metircs:
        _plot_mean_diff_ridge(result_df, feature_keys, metric, savePath, saveFileName)

def _plot_mean_diff_ridge(result_df, feature_keys_ori, metirc,
                          savePath = None, saveFileName = None,
                          show_box=True, show_scatter=True,
                          ridge_min=0):

    feature_keys = [item for item in feature_keys_ori if item != "Geomagnetic_AppDeltaI-I*D_3D"]

    _RC = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 1.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "axes.labelcolor": "#333333",
        "text.color": "#333333",
    }

    _COLOR     = "#4DBBD5"
    _ALPHA_KDE = 0.30

    RIDGE_HEIGHT   = 0.85
    ROW_STEP       = 2.5
    BOX_OFFSET     = 0.30
    SCATTER_OFFSET = 0.80

    replacements = {
        'coastDistance_distanceN_2D':'DistCoast', 'waterDistance_dis2landWater_2D':'DistWater', 'DEM_elevation_2D':'Elev',
        'Wind_Tailwind-u100*v100_3D':'TW','Wind_Headwind-u100*v100_3D':'HW',
        'Wind_CrosswindLeft-u100*v100_3D':'LCW','Wind_CrosswindRight-u100*v100_3D':'RCW',
        'Geomagnetic_DeltaF-F_3D':'ΔF','Geomagnetic_DeltaI-I_3D':'ΔI','Geomagnetic_AppDeltaI-I*D_3D':'Delta apparent inclination'
        }
    data, labels = [], []
    for feat in feature_keys:
        if feat not in result_df.index.get_level_values("Feature"):
            data.append(np.array([]))
        else:
            vals = result_df.xs(feat, level="Feature")[metirc].dropna().values
            data.append(vals)

    labels = [replacements.get(x, x) for x in feature_keys]
    n_feat = len(feature_keys)

    # x axis range (ridge_min affects the left boundary)
    all_vals = np.concatenate([d for d in data if len(d) > 0])
    x_pad    = (all_vals.ptp() or 1) * 0.15
    x_left   = (ridge_min if ridge_min is not None
                else all_vals.min() - x_pad)
    x_right  = all_vals.max() + x_pad
    x_grid   = np.linspace(x_left, x_right, 512)

    fig_h = max(4.0, n_feat * 1.6 + 1.2)

    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(10, fig_h))
        rng = np.random.default_rng(0)

        for i, (d, label) in enumerate(zip(data, labels)):
            base_y = (n_feat - 1 - i) * ROW_STEP

            # KDE ridges
            if len(d) >= 2:
                kde = gaussian_kde(d, bw_method="scott")
                y_kde = kde(x_grid)
                y_kde = y_kde / y_kde.max() * RIDGE_HEIGHT

                # Apply a density threshold to prevent long tails.
                density_threshold = 0.01  # Retain only regions above 1% of the maximum density.
                mask_density = y_kde > density_threshold

                # Clip at ridge_min.
                if ridge_min is not None:
                    mask_ridge = x_grid >= ridge_min
                    mask = mask_density & mask_ridge
                else:
                    mask = mask_density

                # Fill gaps to keep the clipped curve continuous.
                if np.sum(mask) > 0:
                    indices = np.where(mask)[0]
                    mask[indices[0]:indices[-1]+1] = True

                xplot = x_grid[mask]
                yplot = y_kde[mask]

                if len(xplot) > 1:
                    ax.fill_between(xplot, base_y, base_y + yplot,
                                    color=_COLOR, alpha=_ALPHA_KDE, linewidth=0)
                    ax.plot(xplot, base_y + yplot,
                            color="#333333", linewidth=0.9)

                    # If clipped, add a vertical closing line at x=ridge_min.
                    if ridge_min is not None and xplot[0] <= ridge_min <= xplot[-1]:
                        # Interpolate the y value at ridge_min.
                        y_at_ridge = np.interp(ridge_min, xplot, yplot)
                        ax.vlines(ridge_min, base_y, base_y + y_at_ridge,
                                  color="#333333", linewidth=0.9)

            elif len(d) == 1 and (ridge_min is None or d[0] >= ridge_min):
                ax.vlines(d[0], base_y, base_y + RIDGE_HEIGHT * 0.6,
                        color=_COLOR, linewidth=1.5, alpha=0.7)

            # Boxplot (optional)
            if show_box and len(d) >= 1:
                bp = ax.boxplot(
                    d,
                    positions=[base_y - BOX_OFFSET],
                    vert=False,
                    widths=0.50,
                    patch_artist=True,
                    showfliers=False,
                    medianprops=dict(color="#333333", linewidth=1.8),
                    whiskerprops=dict(linewidth=0.9, color="#555555"),
                    capprops=dict(linewidth=0.9, color="#555555"),
                    manage_ticks=False,
                )
                for patch in bp["boxes"]:
                    patch.set_facecolor(_COLOR)
                    patch.set_alpha(0.72)
                    patch.set_linewidth(0.8)

            # Scatter jitter (optional)
            if show_scatter and len(d) > 0:
                jitter = rng.uniform(-0.04, 0.04, size=len(d))
                ax.scatter(
                    d,
                    base_y - SCATTER_OFFSET + jitter,
                    color=_COLOR,
                    s=80, 
                    alpha=0.72, 
                    zorder=5,
                    linewidths=0.4, edgecolors="#333333",
                )

            ax.text(-0.01, base_y, label,
                    transform=ax.get_yaxis_transform(),
                    ha="right", va="bottom", fontsize=29)

        # Reference line at x=0, only if 0 is within the visible range.
        if x_left <= 0:
            ax.axvline(0, color="#333333", linewidth=0.8, zorder=1)

        ax.set_xlim(x_left, x_right)
        ax.set_ylim(
            -SCATTER_OFFSET - 0.3,
            (n_feat - 1) * ROW_STEP + RIDGE_HEIGHT + 0.2
        )
        ax.set_yticks([])

        if metirc == "mean_diff":
            xlabel = 'MD value'
        elif metirc == 'ks_d':
            xlabel = 'KS value'
        else:
            xlabel = 'WD value'
        ax.set_xlabel(xlabel, fontsize=29, labelpad=4)
        ax.tick_params(labelsize=29)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=6))

        fig.tight_layout()

        if savePath is not None:
            for i in savePath:
                plt.savefig(i + "/fig_" + saveFileName + "_" + metirc + ".png", dpi = 1000, bbox_inches = "tight")

        plt.show()


#--------------------------------------------------
# 3 - Evaluate temporal variation based on simulations.
#--------------------------------------------------
def _pooled_pairwise_abs_diff(groups):
    """Pool |v_i - v_j| over all unique pairs within each group (observations of one goose or year)."""
    diffs: List[float] = []
    for g in groups:
        for v1, v2 in combinations(g, 2):
            diffs.append(abs(float(v1) - float(v2)))
    diffs_arr = np.array(diffs)
    if len(diffs_arr) == 0:
        return dict(n_pairs=0, mean=np.nan, median=np.nan, diffs=diffs_arr)
    return dict(
        n_pairs=len(diffs_arr),
        mean=float(diffs_arr.mean()),
        median=float(np.median(diffs_arr)),
        std=float(np.std(diffs_arr)),
        q1=float(np.percentile(diffs_arr, 25)),
        q3=float(np.percentile(diffs_arr, 75)),
        diffs=diffs_arr,
    )

def _compute_within_between_stats(
    df,
    repeated_geese,
    stat= "mean"):

    within_groups = [
        g["value"].values
        for _, g in df[df["goose"].isin(repeated_geese)].groupby("goose")
        if len(g) >= 2
    ]
    between_groups = [
        g["value"].values for _, g in df.groupby("year") if len(g) >= 2
    ]
    w = _pooled_pairwise_abs_diff(within_groups)[stat]
    b = _pooled_pairwise_abs_diff(between_groups)[stat]
    return w, b

def permutation_test_within_vs_between(
    goose_year_valid,
    repeated_geese,
    stat = "mean",
    n_permutations = 2000,
    random_state = 0):

    rng = np.random.default_rng(random_state)
    df = goose_year_valid[["goose", "year", "value"]].copy()
    vals = df["value"].to_numpy()

    within_obs, between_obs = _compute_within_between_stats(df, repeated_geese, stat)
    diff_obs = between_obs - within_obs

    null_diffs = np.empty(n_permutations)
    for i in range(n_permutations):
        df["value"] = rng.permutation(vals)
        w_p, b_p = _compute_within_between_stats(df, repeated_geese, stat)
        null_diffs[i] = b_p - w_p
    df["value"] = vals  # Restore original values to avoid side effects.

    valid_null = null_diffs[~np.isnan(null_diffs)]
    if len(valid_null) == 0 or np.isnan(diff_obs):
        p_value = np.nan
    else:
        p_value = (1 + np.sum(np.abs(valid_null) >= abs(diff_obs))) / (
            len(valid_null) + 1
        )

    return dict(
        within_obs=within_obs,
        between_obs=between_obs,
        diff_obs=diff_obs,
        p_value=p_value,
        n_permutations=n_permutations,
        stat=stat,
        null_diffs=null_diffs,
    )

def evaluate_individual_temporal_variation(similarity_csv, track_csv, output_dir, similarityMode,
                                           savePath = None):

    # ---Define field name and metric---
    seg_id_col = "trackID"
    metric = "similarity"
    track_seg_id_col = "tag-local-identifier"
    goose_id_col = "individual-local-identifier"
    year_col = "season_grid_index"
    segment_agg_stat = "mean"

    min_years_for_range = 2
    min_segments_per_year = 2
    assess_variance_decomposition = True

    # ---Read csv---
    sim_df = pd.read_csv(similarity_csv)
    track_df = pd.read_csv(track_csv)
    needed_track_cols = {track_seg_id_col, goose_id_col, year_col}
    seg_meta = track_df[list(needed_track_cols)].drop_duplicates(subset=[track_seg_id_col])
    merged = sim_df.merge(seg_meta, left_on=seg_id_col, right_on=track_seg_id_col, how="left")
    merged = merged.dropna(subset=[year_col, goose_id_col]).copy()
    merged[year_col] = merged[year_col].astype(int)

    # ---Get goose-year similarity value (100 simulations -> segment -> goose)---
    seg_level = (
        merged.groupby([goose_id_col, year_col, seg_id_col])[metric]
        .agg(seg_value=np.median if segment_agg_stat == "median" else np.mean)
        .reset_index()
    )
    # Get seg-level global similarity max and min values (For plot only)
    global_max_val = seg_level['seg_value'].max()
    global_min_val = seg_level['seg_value'].min()

    def _goose_year_agg(g: pd.DataFrame) -> pd.Series:
        return pd.Series(
            {"value": float(g["seg_value"].mean()), "n_segments": len(g)}
        )

    goose_year = (
        seg_level.groupby([goose_id_col, year_col])
        .apply(_goose_year_agg, include_groups=False)
        .reset_index()
        .rename(columns={goose_id_col: "goose", year_col: "year"})
        .sort_values(["goose", "year"])
        .reset_index(drop=True)
    )
    goose_year["n_segments"] = goose_year["n_segments"].astype(int)

    # ---------- 4. Eligible year filtering + individual-level interannual variation ----------
    goose_year["year_qualified"] = goose_year["n_segments"] >= min_segments_per_year
    goose_year_valid = goose_year[goose_year["year_qualified"]].copy()

    var_rows = []
    for goose, g_all in goose_year.groupby("goose"):
        g_valid = goose_year_valid[goose_year_valid["goose"] == goose].sort_values(
            "year"
        )
        n_years_total = len(g_all)
        n_years_valid = len(g_valid)
        values_by_year = dict(zip(g_valid["year"], g_valid["value"]))
        if n_years_valid >= min_years_for_range:
            rng_g = float(g_valid["value"].max() - g_valid["value"].min())
            sd_g = float(g_valid["value"].std(ddof=1))
            included = True
        else:
            rng_g, sd_g = np.nan, np.nan
            included = False
        var_rows.append(
            dict(
                goose=goose,
                n_years_total=n_years_total,
                n_years_valid=n_years_valid,
                included=included,
                range=rng_g,
                sd=sd_g,
                values_by_year=values_by_year,
            )
        )
    individual_variation = pd.DataFrame(var_rows).sort_values(
        "n_years_valid", ascending=False
    ).reset_index(drop=True)

    repeated = individual_variation[individual_variation["included"]]
    n_repeated = len(repeated)

    # ---------- 4b. Within- vs between-individual differences (unique-pair absolute differences) ----------
    # within: same goose across years; between: different geese in the same year
    variance_components = None
    within_resid = np.array([])        # Pooled within absolute differences
    within_resid_goose = np.array([])   # Goose label for each difference
    between_resid = np.array([])        # Pooled between absolute differences
    between_resid_year = np.array([])   # Year label for each difference
    goose_order_for_plot: List = []

    if assess_variance_decomposition and n_repeated >= 2:
        goose_ids = repeated["goose"].tolist()

        # --- within-individual: group by goose using values from its eligible years;
        #     compute absolute differences for unique pairs. ---
        groups_by_goose = [
            np.array(list(row["values_by_year"].values()))
            for _, row in repeated.iterrows()
        ]
        within_stats = _pooled_pairwise_abs_diff(groups_by_goose)

        within_diff_by_goose = []
        for gid, g in zip(goose_ids, groups_by_goose):
            pair_diffs = [abs(v1 - v2) for v1, v2 in combinations(g, 2)]
            if pair_diffs:
                within_diff_by_goose.append(
                    dict(goose=gid, n_pairs=len(pair_diffs),
                         sum_diff=float(np.sum(pair_diffs)),
                         mean_diff=float(np.mean(pair_diffs)))
                )
        total_within_sum = sum(d["sum_diff"] for d in within_diff_by_goose) or np.nan
        for d in within_diff_by_goose:
            d["pct_of_total"] = (
                d["sum_diff"] / total_within_sum * 100
                if total_within_sum and not np.isnan(total_within_sum)
                else np.nan
            )
        within_diff_by_goose.sort(key=lambda d: d["sum_diff"], reverse=True)

        within_resid_list, within_resid_goose_list = [], []
        for gid, g in zip(goose_ids, groups_by_goose):
            for v1, v2 in combinations(g, 2):
                within_resid_list.append(abs(v1 - v2))
                within_resid_goose_list.append(gid)
        within_resid = np.array(within_resid_list)
        within_resid_goose = np.array(within_resid_goose_list)
        goose_order_for_plot = goose_ids

        # --- between-individual: unique-pair differences among all eligible geese of each year,
        #     not only the repeated geese used for within-individual analysis ---
        year_to_records: Dict[int, List[float]] = {}
        for _, row in goose_year_valid.iterrows():
            year_to_records.setdefault(row["year"], []).append(row["value"])
        # Pairwise comparisons require >=2 geese tracked in the same year, without requiring tracking across years.
        groups_by_year = {
            yr: np.array(vals) for yr, vals in year_to_records.items()
            if len(vals) >= 2
        }
        n_years_excluded_from_between = len(year_to_records) - len(groups_by_year)

        between_stats = _pooled_pairwise_abs_diff(list(groups_by_year.values()))

        between_diff_by_year = []
        for yr, g in groups_by_year.items():
            pair_diffs = [abs(v1 - v2) for v1, v2 in combinations(g, 2)]
            if pair_diffs:
                between_diff_by_year.append(
                    dict(year=yr, n_pairs=len(pair_diffs),
                         sum_diff=float(np.sum(pair_diffs)),
                         mean_diff=float(np.mean(pair_diffs)))
                )
        total_between_sum = sum(d["sum_diff"] for d in between_diff_by_year) or np.nan
        for d in between_diff_by_year:
            d["pct_of_total"] = (
                d["sum_diff"] / total_between_sum * 100
                if total_between_sum and not np.isnan(total_between_sum)
                else np.nan
            )
        between_diff_by_year.sort(key=lambda d: d["sum_diff"], reverse=True)

        between_resid_list, between_resid_year_list = [], []
        for yr, g in groups_by_year.items():
            for v1, v2 in combinations(g, 2):
                between_resid_list.append(abs(v1 - v2))
                between_resid_year_list.append(yr)
        between_resid = np.array(between_resid_list)
        between_resid_year = np.array(between_resid_year_list)

        variance_components = dict(
            mean_abs_diff_within=within_stats["mean"],
            median_abs_diff_within=within_stats["median"],
            std_abs_diff_within=within_stats["std"],
            q1_abs_diff_within=within_stats["q1"],
            q3_abs_diff_within=within_stats["q3"],
            n_pairs_within=within_stats["n_pairs"],
            mean_abs_diff_between=between_stats["mean"],
            median_abs_diff_between=between_stats["median"],
            std_abs_diff_between=between_stats["std"],
            q1_abs_diff_between=between_stats["q1"],
            q3_abs_diff_between=between_stats["q3"],
            n_pairs_between=between_stats["n_pairs"],
            within_diff_by_goose=within_diff_by_goose,
            between_diff_by_year=between_diff_by_year,
            n_years_excluded_from_between=n_years_excluded_from_between,
        )

        if n_years_excluded_from_between > 0:
            print(
                f"[Info] Excluded {n_years_excluded_from_between} years with fewer than "
                "2 tracked geese (tracking across years is not required), so pairwise "
                "between-individual differences could not be computed for those years."
            )

        # ---------- 4c. within vs between significance testing (permutation test) ----------
        assess_permutation_test = True
        n_permutations = 2000
        if assess_permutation_test:
            perm_result = permutation_test_within_vs_between(
                goose_year_valid, goose_ids, stat="mean",
                n_permutations=n_permutations, random_state=0,
            )
            variance_components["permutation_test"] = perm_result
            p = perm_result["p_value"]
            sig_note = (
                "no significant difference" if (not np.isnan(p) and p >= 0.05)
                else ("significant difference" if not np.isnan(p) else "NA")
            )
            print(
                f"[Permutation test] within mean={perm_result['within_obs']:.4f}, "
                f"between mean={perm_result['between_obs']:.4f}, "
                f"diff={perm_result['diff_obs']:.4f}, "
                f"p={p:.4f} ({perm_result['n_permutations']} permutations) "
                f"-> {sig_note} between within- and between-individual "
                "pairwise absolute difference."
            )

    # ---------- 5b. forest plot (separate figure) ----------
    if assess_variance_decomposition and n_repeated >= 2 and variance_components is not None:
        fig_forest_range, rax = plt.subplots(1, 1, figsize=(6, 5))

        from matplotlib.colors import Normalize
        # Create the colormap outside the loop.
        cmap = plt.cm.Blues
        norm = Normalize(vmin=global_min_val, vmax=global_max_val)

        # Overview of annual ranges for all repeated geese (forest plot)
        goose_val_pairs = [
            (row["goose"], np.array(list(row["values_by_year"].values())),
             row["n_years_valid"])
            for _, row in repeated.iterrows()
        ]

        goose_val_pairs.sort(key=lambda t: (-t[2], str(t[0])))
        for row_i, (goose, vals, n_yrs) in enumerate(goose_val_pairs):
            rax.plot(
                [vals.min(), vals.max()], [row_i, row_i],
                color="#9a9ea0", linewidth=3, alpha=0.7, zorder=1,
            )

            colors = vals
            if similarityMode == "heading":
                cmap = 'Blues'
            else:
                cmap = 'Blues_r'
            rax.scatter(
                vals, 
                np.full(len(vals), row_i), 
                c=colors,
                cmap=cmap,
                norm=norm,
                s=100, 
                zorder=2,
                edgecolors='black',
                linewidth=1
            )

        rax.set_yticks(range(len(goose_val_pairs)))
        rax.set_yticklabels(
            [f"{g}" for g, _, _ in goose_val_pairs], fontsize=13
        )
        rax.tick_params(axis='x', labelsize=15)

        if similarityMode == "spatial":
            rax.set_xlabel("OWD value", fontsize=15)
        elif similarityMode == "spatial-temporal":
            rax.set_xlabel("DTW value", fontsize=15)
        elif similarityMode == "heading":
            rax.set_xlabel("Cosine value", fontsize=15)

        if similarityMode == "heading":
            rax.set_xlim(global_max_val, global_min_val)
        elif similarityMode == "spatial":
            rax.set_xlim(0, 10)
        else:
            rax.set_xlim(0, 15)

        fig_forest_range.tight_layout()

        # ---------- 5c. Within- vs between-individual difference comparison (separate figure) ----------
        fig_within_between, rax = plt.subplots(1, 1, figsize=(5, 5))
        rax.boxplot(
            [within_resid, between_resid],
            vert=True, widths=0.5, showmeans=False,
            labels=["Within", "Between"]
        )
        if similarityMode == "spatial":
            rax.set_ylabel(f"Absolute difference in OWD", fontsize=15)
        elif similarityMode == "spatial-temporal":
            rax.set_ylabel(f"Absolute difference in DTW", fontsize=15)
        elif similarityMode == "heading":
            rax.set_ylabel(f"Absolute difference in Cosine", fontsize=15)

        rax.tick_params(axis='x', labelsize=15)
        rax.tick_params(axis='y', labelsize=15)
        fig_within_between.tight_layout(rect=[0, 0, 1, 0.86])

    # ---------- 6. Save outputs ----------
    if savePath is not None:
        for i in savePath:
            fig_forest_range.savefig(os.path.join(i, f"timeVari_{similarityMode}_individualRange.png"), dpi=1000)
            fig_within_between.savefig(os.path.join(i, f"timeVari_{similarityMode}_individualWithinBetween.png"), dpi=1000)

    goose_year.to_csv(os.path.join(output_dir, f"timeVari_{similarityMode}_individualYearSimilarity.csv"),index=False)

    individual_variation.drop(columns=["values_by_year"]).to_csv(os.path.join(output_dir, f"timeVari_{similarityMode}_individualYearRange.csv"),
                                                                 index=False)

    if variance_components is not None:
        vc_flat = {
            "mean_abs_diff_within": variance_components["mean_abs_diff_within"],
            "median_abs_diff_within": variance_components["median_abs_diff_within"],
            "n_pairs_within": variance_components["n_pairs_within"],
            "std_abs_diff_within": variance_components["std_abs_diff_within"],
            "q1_abs_diff_within": variance_components["q1_abs_diff_within"],
            "q3_abs_diff_within": variance_components["q3_abs_diff_within"],

            "mean_abs_diff_between": variance_components["mean_abs_diff_between"],
            "median_abs_diff_between": variance_components["median_abs_diff_between"],
            "n_pairs_between": variance_components["n_pairs_between"],
            "std_abs_diff_between": variance_components["std_abs_diff_between"],
            "q1_abs_diff_between": variance_components["q1_abs_diff_between"],
            "q3_abs_diff_between": variance_components["q3_abs_diff_between"],
            "n_years_excluded_from_between": variance_components["n_years_excluded_from_between"]
        }
        pd.DataFrame([vc_flat]).to_csv(
            os.path.join(output_dir, f"timeVari_{similarityMode}_varianceComponents.csv"),
            index=False,
        )

    plt.show()

def _diff_stats_from_array(diffs: np.ndarray):

    d = diffs[~np.isnan(diffs)] if len(diffs) else diffs
    if len(d) == 0:
        return dict(n=0, mean=np.nan, median=np.nan, sd=np.nan,
                    q1=np.nan, q3=np.nan, iqr=np.nan)
    q1 = float(np.percentile(d, 25))
    q3 = float(np.percentile(d, 75))
    return dict(
        n=len(d),
        mean=float(d.mean()),
        median=float(np.median(d)),
        sd=float(d.std(ddof=1)) if len(d) > 1 else np.nan,
        q1=q1,
        q3=q3,
        iqr=q3 - q1,
    )

def _build_goose_year_tables(
    similarity_csv: str,
    track_csv: str,
    min_years_for_range = 2,
    min_segments_per_year = 2,
    segment_agg_stat: str = "mean",
):
    """
    Aggregate simulations to segments and goose-year records for one metric, and identify repeated geese.

    Returns (goose_year_valid, individual_variation, repeated): eligible goose-year records, interannual
    statistics per goose, and the geese with included=True.
    """
    seg_id_col = "trackID"
    metric = "similarity"
    track_seg_id_col = "tag-local-identifier"
    goose_id_col = "individual-local-identifier"
    year_col = "season_grid_index"

    sim_df = pd.read_csv(similarity_csv)
    track_df = pd.read_csv(track_csv)
    needed_track_cols = {track_seg_id_col, goose_id_col, year_col}
    seg_meta = track_df[list(needed_track_cols)].drop_duplicates(subset=[track_seg_id_col])
    merged = sim_df.merge(seg_meta, left_on=seg_id_col, right_on=track_seg_id_col, how="left")
    merged = merged.dropna(subset=[year_col, goose_id_col]).copy()
    merged[year_col] = merged[year_col].astype(int)

    seg_level = (
        merged.groupby([goose_id_col, year_col, seg_id_col])[metric]
        .agg(seg_value=np.median if segment_agg_stat == "median" else np.mean)
        .reset_index()
    )

    def _goose_year_agg(g: pd.DataFrame) -> pd.Series:
        return pd.Series({"value": float(g["seg_value"].mean()), "n_segments": len(g)})

    goose_year = (
        seg_level.groupby([goose_id_col, year_col])
        .apply(_goose_year_agg, include_groups=False)
        .reset_index()
        .rename(columns={goose_id_col: "goose", year_col: "year"})
        .sort_values(["goose", "year"])
        .reset_index(drop=True)
    )
    goose_year["n_segments"] = goose_year["n_segments"].astype(int)
    goose_year["year_qualified"] = goose_year["n_segments"] >= min_segments_per_year
    goose_year_valid = goose_year[goose_year["year_qualified"]].copy()

    var_rows = []
    for goose, g_all in goose_year.groupby("goose"):
        g_valid = goose_year_valid[goose_year_valid["goose"] == goose].sort_values("year")
        n_years_total = len(g_all)
        n_years_valid = len(g_valid)
        values_by_year = dict(zip(g_valid["year"], g_valid["value"]))
        if n_years_valid >= min_years_for_range:
            rng_g = float(g_valid["value"].max() - g_valid["value"].min())
            sd_g = float(g_valid["value"].std(ddof=1))
            included = True
        else:
            rng_g, sd_g = np.nan, np.nan
            included = False
        var_rows.append(
            dict(goose=goose, n_years_total=n_years_total, n_years_valid=n_years_valid,
                 included=included, range=rng_g, sd=sd_g, values_by_year=values_by_year)
        )
    individual_variation = pd.DataFrame(var_rows).sort_values(
        "n_years_valid", ascending=False
    ).reset_index(drop=True)

    repeated = individual_variation[individual_variation["included"]]
    return goose_year_valid, individual_variation, repeated

def export_temporal_variation_tables(metric_csvs, track_csv, output_dir):

    min_years_for_range = 2
    min_segments_per_year = 2

    os.makedirs(output_dir, exist_ok=True)

    per_metric = {}  # metric_name -> dict(goose_year_valid, individual_variation, repeated)
    for metric_name, sim_csv in metric_csvs.items():
        gyv, indiv_var, repeated = _build_goose_year_tables(
            sim_csv, track_csv,
            min_years_for_range=min_years_for_range,
            min_segments_per_year=min_segments_per_year,
        )
        per_metric[metric_name] = dict(
            goose_year_valid=gyv, individual_variation=indiv_var, repeated=repeated
        )

    # Consistency check: the three metrics should yield identical repeated geese sets because
    # these depend only on track_csv segment structure, not on similarity values.
    repeated_sets = {m: set(d["repeated"]["goose"]) for m, d in per_metric.items()}
    all_same = len(set(map(frozenset, repeated_sets.values()))) == 1
    if not all_same:
        print(
            "[Warning] The three metrics yield inconsistent repeated geese sets; check "
            f"whether the three similarity_csv files share the same track_csv/segment structure."
            f" Number of repeated geese per metric: "
            f"{ {m: len(s) for m, s in repeated_sets.items()} }"
        )

    # ========== Table S1: Multiple metrics and segment counts for repeated geese in each year ==========
    table_s1 = None
    for metric_name, d in per_metric.items():
        gyv = d["goose_year_valid"]
        repeated_geese = set(d["repeated"]["goose"])
        sub = gyv[gyv["goose"].isin(repeated_geese)][["goose", "year", "n_segments", "value"]]
        sub = sub.rename(columns={"value": metric_name})
        if table_s1 is None:
            table_s1 = sub
        else:
            table_s1 = table_s1.merge(
                sub.drop(columns=["n_segments"]), on=["goose", "year"], how="outer"
            )
    table_s1 = table_s1.sort_values(["goose", "year"]).reset_index(drop=True)

    # ========== Table S3: Interannual ranges and pairwise diff for each repeated goose ==========
    table_s3 = None
    for metric_name, d in per_metric.items():
        rows = []
        for _, row in d["repeated"].iterrows():
            vals = np.array(list(row["values_by_year"].values()))
            pair_diffs = [abs(v1 - v2) for v1, v2 in combinations(vals, 2)]
            rows.append(dict(
                goose=row["goose"],
                n_years_valid=row["n_years_valid"],
                **{
                    f"{metric_name}_range": row["range"],
                    f"{metric_name}_mean_pairwiseDiff": float(np.mean(pair_diffs)) if pair_diffs else np.nan,
                    f"{metric_name}_median_pairwiseDiff": float(np.median(pair_diffs)) if pair_diffs else np.nan
                }
            ))
        sub = pd.DataFrame(rows)
        if table_s3 is None:
            table_s3 = sub
        else:
            table_s3 = table_s3.merge(
                sub.drop(columns=["n_years_valid"]), on="goose", how="outer"
            )
    table_s3 = table_s3.sort_values("goose").reset_index(drop=True)

    # ========== Table S4: between-individual variation by migration year ==========
    table_s4 = None
    for metric_name, d in per_metric.items():
        gyv = d["goose_year_valid"]
        rows = []
        for yr, g in gyv.groupby("year"):
            if len(g) < 2:
                continue
            pair_diffs = np.array(
                [abs(v1 - v2) for v1, v2 in combinations(g["value"].values, 2)]
            )
            s = _diff_stats_from_array(pair_diffs)
            rows.append(dict(
                year=yr, n_geese=len(g), n_pairwise_comparisons=s["n"],
                **{
                    f"{metric_name}_median": s["median"],
                    f"{metric_name}_Q1": s["q1"],
                    f"{metric_name}_Q3": s["q3"]
                }
            ))
        sub = pd.DataFrame(rows)
        if table_s4 is None:
            table_s4 = sub
        else:
            table_s4 = table_s4.merge(
                sub.drop(columns=["n_geese", "n_pairwise_comparisons"]),
                on="year", how="outer",
            )
    if table_s4 is not None:
        table_s4 = table_s4.sort_values("year").reset_index(drop=True)

    outputs = {
        "S1_repeated_goose_year": table_s1,
        "S3_individual_interannual_variation": table_s3,
        "S4_between_individual_by_year": table_s4,
    }
    filenames = {
        "S1_repeated_goose_year": "timeVari_repeatedGooseYearData.csv",
        "S3_individual_interannual_variation": "timeVari_individualInterannual.csv",
        "S4_between_individual_by_year": "timeVari_betweenIndividualByYear.csv",
    }

    for key, df in outputs.items():
        if df is None:
            continue
        path = os.path.join(output_dir, filenames[key])
        df.to_csv(path, index=False)
