#--------------------------------------------------
# This file achieve the following functions:
# 1 - Get IRL variables.
# 2 - Run specific IRL model.
#--------------------------------------------------

# External libraries
import numpy as np
import warnings
warnings.filterwarnings('ignore')
import torch
import gc
import os
import pickle
import shutil
import pandas as pd

# Local files
import irlVariables
import irlStaticRun

#--------------------------------------------------
# 1 - Get IRL variables.
#--------------------------------------------------
def create_variables_IRL_global(csv_path, nc_dir, transition_outputDir,
                                time_str, areaInfo, feature_list, actions, angleNum, stateTrans_block):

    # ---Get features matrix and invalid mask, clip csv path---
    # Create feature matrix and invalid mask
    features, invalid_mask, feature_minmax = irlVariables.transform_nc_2_npMatrix(nc_dir, time_str, feature_list, areaInfo, angleNum - 1)
    # Clip tracks that beyond invalid mask
    irlVariables.clip_csv(invalid_mask, csv_path)
    print("Finish csv clip and fea mat + invalid mask creation")

    # ---Get state transition matrix---
    # Generate template matrix
    base_valid_states = irlVariables.get_stateTranTemplate(areaInfo, invalid_mask, actions, transition_outputDir)
    # Update mask for time with no track (Must before full mat but after template mat)
    invalid_mask, season_timeRange = irlVariables.update_invalidMask(invalid_mask, areaInfo, csv_path)
    # Use template to generate full matrix blocks
    irlVariables.expand_stateTranTemplate_to_seasonBlocks(areaInfo, invalid_mask, actions, transition_outputDir, base_valid_states, season_timeRange, stateTrans_block)
    gc.collect()
    print("Finish state trans mat creation")

    return features, invalid_mask, feature_minmax

def create_variables_IRL_localSet(csv_path, areaInfo, invalid_mask, features):

    # ---Get the initial probability distribution and start / terminal state list---
    p_initial, startState, terState = irlVariables.get_initProb_terState_from_trajectories(csv_path, areaInfo, invalid_mask)

    # ---Get faet exps from feat matrix---
    e_features_arr_eachSet = irlVariables.get_featureExpectation_normalizedMatrix(csv_path, features)

    return e_features_arr_eachSet, p_initial, startState, terState


#--------------------------------------------------
# 2 - Run specific IRL model.
#--------------------------------------------------
# For max entropy IRL
# Number of heading slots in R(s, h): 8 movement headings + stay (index 0)
N_ANGLE = 9

def compute_clean_reward(features_s, features_sa, omega_tr, invalid_mask, add_stay_indicator=False):
    # omega_tr = [static weights..., heading-dependent weights..., (stay weight)].
    # The stay weight is a learned reward offset for heading 0, so the stay cost is not tied to the (constant) normalized
    # value that directional features take at the stay slot.

    dtype = torch.float32

    # --- For reward(state) ---
    reward_s = 0.0
    if features_s is not None:
        n_s = len(features_s)
        if n_s > 0:
            for i, key in enumerate(features_s):
                f = torch.tensor(features_s[key], dtype=dtype)
                reward_s = reward_s + omega_tr[i] * f
            reward_s = reward_s.unsqueeze(-1) # Expand (y,x,t,s) to (y,x,t,s,angle)
        else:
            n_s = 0
    else:
        n_s = 0

    # --- For reward(state, action) ---
    reward_sa = 0.0
    if features_sa is not None:
        n_sa = len(features_sa)
        if n_sa > 0:
            for j, key in enumerate(features_sa):
                f = torch.tensor(features_sa[key], dtype=dtype)
                reward_sa = reward_sa + omega_tr[n_s + j] * f

    # --- Final reward ---
    reward_tensor = reward_s + reward_sa  # (y,x,t,s,angle)

    # --- Stay indicator: + omega_stay at heading 0 ---
    if add_stay_indicator:
        n_sa = len(features_sa) if features_sa is not None else 0
        if reward_tensor.shape[-1] == 1:
            # Static-only model: give R(s,h) its 9 heading slots so stay can differ
            reward_tensor = reward_tensor.expand(*reward_tensor.shape[:-1], N_ANGLE)
        stay = torch.zeros(N_ANGLE, dtype=dtype)
        stay[0] = 1.0
        reward_tensor = reward_tensor + omega_tr[n_s + n_sa] * stay

    # --- For invalid area ---
    inf_mask = torch.tensor(invalid_mask, dtype=torch.bool)
    reward_tensor = torch.where(inf_mask.unsqueeze(-1),
                                torch.tensor(-float('inf'), dtype=dtype),
                                reward_tensor)

    return reward_tensor


def _expert_feature_counts(features_s, features_sa, flat, heading, season, H, W, add_stay_indicator=False):
    """Sum of the features of expert actions (flat state index of a season block, heading), in omega order."""
    t, rem = np.divmod(np.asarray(flat), H * W)
    y, x = np.divmod(rem, W)
    sums = []
    if features_s is not None:
        for key in features_s:
            f = features_s[key]
            tt = t if f.shape[2] > 1 else 0
            sums.append(np.sum(f[y, x, tt, season], dtype=np.float64))
    if features_sa is not None:
        for key in features_sa:
            sums.append(np.sum(features_sa[key][y, x, t, season, heading], dtype=np.float64))
    if add_stay_indicator:
        sums.append(float(np.sum(heading == 0)))
    return np.asarray(sums, dtype=np.float64)


#--------------------------------------------------
# Linear MaxEnt IRL: objective and L-BFGS fit
#--------------------------------------------------
# Default L2 strength (per track, i.e. on the same scale as the per-track negative log-likelihood)
DEFAULT_REG_LAMBDA = 0.1
# L-BFGS stops when an iteration lowers the objective by less than this share of it
OBJ_REL_TOL = 1e-6

def _as_list(v):
    return list(v) if isinstance(v, (list, tuple, np.ndarray)) else [v]

def _model_feature_counts(features_s, features_sa, rho, season, add_stay_indicator=False):
    """Model feature counts sum_{s,h} rho(s,h) f(s,h) of one season, in omega order; rho: (H, W, T, 1, angle)."""
    rho = np.asarray(rho)[:, :, :, 0, :]
    rho_state = np.nansum(rho, axis=-1)
    counts = []
    # Static features
    if features_s is not None:
        for key in features_s:
            f_s = features_s[key][:, :, :, season]          # (H, W, T) or (H, W, 1)
            counts.append(np.nansum(f_s * rho_state, dtype=np.float64))
    # State-heading features
    if features_sa is not None:
        for key in features_sa:
            counts.append(np.nansum(features_sa[key][:, :, :, season, :] * rho, dtype=np.float64))
    # Stay indicator: occupancy at heading 0.
    if add_stay_indicator:
        counts.append(np.nansum(rho[..., 0], dtype=np.float64))
    return np.asarray(counts, dtype=np.float64)

def build_linear_objective(csv_path, val_csv_path, areaInfo, invalid_mask, p_initial, actions,
                           svf_gamma, svf_eps, planning_horizon, root_dir, work_dir, stateTrans_block,
                           solver, reward_fn, model_counts_fn, expert_counts_fn):
    """MaxEnt IRL objective of a linear reward: per-track NLL of the expert actions and its exact gradient.

    obj  = -(1/N) sum_t log pi_k(a_t|s_t)                          N = training tracks, k = planning_horizon
    grad = (sum_season F(rho_season) - expert feature counts) / N  rho: see compute_expected_svf_195

    reward_fn(omega) returns the reward (H, W, T, S, angle); model_counts_fn(rho, season) and
    expert_counts_fn(season, flat_idx, heading) return counts shaped like omega.
    Expert actions not in the action list are left out. The returned dict also holds train / val NLL.
    """
    H, W, T, S = areaInfo
    heading_matrix = irlVariables.action_heading_matrix(actions, N_ANGLE)
    n_total = irlVariables.get_track_count(csv_path)
    train_pairs = irlVariables.load_expert_state_action_pairs(csv_path, areaInfo, invalid_mask, actions)
    train_pairs = {s: tuple(v[v_i][v[2] >= 0] for v_i in range(4)) for s, v in train_pairs.items()}
    train_pairs = {s: v for s, v in train_pairs.items() if len(v[0])}
    expert_sums = sum(expert_counts_fn(s, v[0], v[1]) for s, v in train_pairs.items())
    val_pairs = {}
    if val_csv_path is not None:
        if os.path.exists(val_csv_path):
            val_pairs = irlVariables.load_expert_state_action_pairs(val_csv_path, areaInfo, invalid_mask, actions)
        else:
            print(f"[Warning] Validation csv not found: {val_csv_path}")
    # Seasons with training actions contribute to the gradient; val-only seasons are solved for the val NLL
    train_seasons = set(train_pairs)
    seasons = sorted(train_seasons | set(val_pairs))
    empty = tuple(np.empty(0, np.int64) for _ in range(4))
    print(f"Linear MaxEnt objective: {n_total} training tracks, planning horizon {planning_horizon}, "
          f"expert actions train = {sum(len(v[0]) for v in train_pairs.values())}, "
          f"val = {sum(len(v[0]) for v in val_pairs.values())}")

    def evaluate(omega):
        reward = reward_fn(omega)
        model_counts = np.zeros(np.shape(expert_sums), dtype=np.float64)
        acc = {k: np.zeros(5) for k in ("train", "val")}
        for season in seasons:
            tr = train_pairs.get(season, empty)
            va = val_pairs.get(season, empty)
            has_train = season in train_seasons
            _, rho, qp = solver.compute_expected_svf_195(
                root_dir, work_dir,
                p_initial[:, :, :, season:season+1], reward[:, :, :, season:season+1, :],
                actions, [H, W, T, 1], planning_horizon,
                svf_gamma, svf_eps, stateTrans_block,
                0, season, None,
                query_states=np.concatenate([tr[0], va[0]]), query_level="action",
                expert_states=tr[0] if has_train else None,
                expert_next_states=tr[3] if has_train else None)
            acc["train"] += irlVariables.expert_nll_terms(qp[:len(tr[0])], tr[1], tr[2], heading_matrix)
            acc["val"] += irlVariables.expert_nll_terms(qp[len(tr[0]):], va[1], va[2], heading_matrix)
            if has_train:
                model_counts += model_counts_fn(rho, season)
            del rho, qp
        gc.collect()

        out = {"obj": acc["train"][0] / n_total, "grad": (model_counts - expert_sums) / n_total}
        for split in ("train", "val"):
            a_sum, a_n, h_sum, h_n, skipped = acc[split]
            out[f"{split}_nll_action"] = a_sum / a_n if a_n > 0 else float("nan")
            out[f"{split}_nll"] = h_sum / h_n if h_n > 0 else float("nan")
            out[f"{split}_nll_skipped"] = int(skipped)
        return out

    return evaluate

def _save_lbfgs_checkpoint(output_dir, state):
    ckpt_path = irlVariables.get_checkpoint_path(output_dir)
    tmp_path = ckpt_path + ".tmp"
    with open(tmp_path, "wb") as f:
        pickle.dump(dict(state, fit_type="lbfgs"), f)
    os.replace(tmp_path, ckpt_path)

def _load_lbfgs_checkpoint(output_dir):
    ckpt_path = irlVariables.get_checkpoint_path(output_dir)
    if not os.path.exists(ckpt_path):
        return None
    with open(ckpt_path, "rb") as f:
        ckpt = pickle.load(f)
    if ckpt.get("fit_type") != "lbfgs":
        print("[Checkpoint] Found a checkpoint of the earlier Adam training; starting the L-BFGS fit fresh.")
        return None
    shutil.copy2(ckpt_path, os.path.join(os.path.dirname(ckpt_path), f"irl_checkpoint_iter{ckpt['iteration']}.pkl"))
    print(f"[Checkpoint] Resuming L-BFGS fit at grid point {ckpt['grid_index']}, iteration {ckpt['iteration']}")
    return ckpt

def fit_linear_maxent(evaluate, grid, omega_init, opt_maxIter, opt_eps, output_dir,
                      checkpoint_interval=1, checkpoint_require=None):
    """Fit a linear MaxEnt reward with L-BFGS for each regularization setting (label dict, penalty_fn) of the grid.

    Fits are warm-started in grid order; the lowest validation NLL per action (or training objective) is selected.
    Stops on opt_eps (max |omega change|), OBJ_REL_TOL or opt_maxIter. Returns (omega, grid result DataFrame).
    """
    history_path = os.path.join(output_dir, "train", "training_history.csv")
    cache = {}
    n_evals = [0]

    def eval_cached(omega_np):
        key = np.ascontiguousarray(omega_np, dtype=np.float64).tobytes()
        if key not in cache:
            if len(cache) >= 8:
                cache.pop(next(iter(cache)))
            cache[key] = evaluate(omega_np)
            n_evals[0] += 1
        return cache[key]

    # Resume (HPC time limits)
    ckpt = _load_lbfgs_checkpoint(output_dir) if checkpoint_require is not None else None
    start_grid = ckpt["grid_index"] if ckpt else 0
    results = ckpt["results"] if ckpt else []
    history = ckpt["history"] if ckpt else []
    omega_start = np.asarray(ckpt["omega"] if ckpt else omega_init, dtype=np.float64)

    for g in range(start_grid, len(grid)):
        label, penalty_fn = grid[g]
        omega = torch.tensor(omega_start, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.LBFGS([omega], lr=1.0, max_iter=1, history_size=10,
                                      tolerance_grad=1e-7, tolerance_change=1e-10,
                                      line_search_fn="strong_wolfe")
        start_it, best = 0, None
        if ckpt and ckpt["grid_index"] == g:
            optimizer.load_state_dict(ckpt["optimizer"])
            start_it, best = ckpt["iteration"] + 1, ckpt["best"]
        ckpt = None

        def closure():
            optimizer.zero_grad()
            ev = eval_cached(omega.detach().numpy())
            penalty = penalty_fn(omega)
            penalty.backward()
            omega.grad += torch.as_tensor(ev["grad"], dtype=torch.float64)
            return torch.tensor(ev["obj"] + penalty.item(), dtype=torch.float64)

        print(f"--- Fit {g + 1}/{len(grid)}: {label}")
        converged = False
        for it in range(start_it, opt_maxIter):
            omega_prev = omega.detach().clone()
            optimizer.step(closure)
            obj = float(closure())
            ev = eval_cached(omega.detach().numpy())
            delta = torch.max(torch.abs(omega.detach() - omega_prev)).item()
            grad_norm = float(torch.linalg.norm(omega.grad).item())
            prev_obj = None if best is None else best["obj"]
            improved = best is None or obj < best["obj"] - 1e-12
            if improved:
                best = {"obj": obj, "omega": omega.detach().numpy().copy(),
                        "eval": {("nll_obj" if k == "obj" else k): v for k, v in ev.items() if k != "grad"}}

            print(f"Iter {it}, obj = {obj:.6f}, |grad| = {grad_norm:.3e}, delta = {delta:.6f}, "
                  f"train NLL action/heading = {ev['train_nll_action']:.6f}/{ev['train_nll']:.6f}, "
                  f"val NLL action/heading = {ev['val_nll_action']:.6f}/{ev['val_nll']:.6f}, evals = {n_evals[0]}")
            if ev["train_nll_skipped"] or ev["val_nll_skipped"]:
                print(f"[Warning] Iter {it}: expert actions without a policy / not in the action list, excluded "
                      f"from NLL: train {ev['train_nll_skipped']}, val {ev['val_nll_skipped']}")
            history.append(dict(label, iteration=it, obj=obj, nll_obj=ev["obj"], grad_norm=grad_norm, delta=delta,
                                train_nll=ev["train_nll"], val_nll=ev["val_nll"],
                                train_nll_action=ev["train_nll_action"], val_nll_action=ev["val_nll_action"],
                                train_nll_skipped=ev["train_nll_skipped"], val_nll_skipped=ev["val_nll_skipped"],
                                evaluations=n_evals[0]))
            pd.DataFrame(history).to_csv(history_path, index=False)

            if checkpoint_require is not None and ((it + 1) % checkpoint_interval == 0 or it == opt_maxIter - 1):
                _save_lbfgs_checkpoint(output_dir, {"grid_index": g, "iteration": it, "omega": omega.detach().numpy(),
                                                    "optimizer": optimizer.state_dict(), "best": best,
                                                    "results": results, "history": history})
            if delta < opt_eps:
                converged = True
                print(f"[Converged] delta = {delta:.6f} < opt_eps = {opt_eps} at iteration {it}.")
                break
            # Weights in flat directions (many stage weights) can keep drifting while the objective is flat
            if prev_obj is not None and prev_obj - obj < OBJ_REL_TOL * max(1.0, abs(obj)):
                converged = True
                print(f"[Converged] relative objective decrease {(prev_obj - obj) / max(1.0, abs(obj)):.2e} "
                      f"< {OBJ_REL_TOL:.0e} at iteration {it}.")
                break
            if not improved:
                converged = True
                print(f"[Converged] no further decrease of the objective at iteration {it}.")
                break
        if not converged:
            print(f"[Warning] Fit {label} stopped at opt_maxIter = {opt_maxIter} without converging.")

        results.append(dict(label, obj=best["obj"], converged=converged, iterations=it + 1, **best["eval"],
                            omega=best["omega"]))
        omega_start = best["omega"]

    table = pd.DataFrame(results)
    has_val = table["val_nll_action"].notna().all()
    sel = int(table["val_nll_action"].idxmin() if has_val else table["obj"].idxmin())
    print(f"[Selected] {dict((k, table.loc[sel, k]) for k in grid[sel][0])} by "
          f"{'val NLL per action' if has_val else 'training objective'}: "
          f"val NLL action = {table.loc[sel, 'val_nll_action']:.6f}")
    table["selected"] = np.arange(len(table)) == sel

    # Remove the checkpoint after training to prevent unintended restoration.
    ckpt_path = irlVariables.get_checkpoint_path(output_dir)
    if os.path.exists(ckpt_path):
        shutil.copy2(ckpt_path, os.path.join(os.path.dirname(ckpt_path), "irl_checkpoint_final.pkl"))
        os.remove(ckpt_path)
        print("[Checkpoint] Removed checkpoint file after successful completion.")
    return np.asarray(table.loc[sel, "omega"]), table

def train_maxEnt_IRL(csv_path, areaInfo,
                     features, feature_list,
                     invalid_mask, e_features_arr,
                     p_initial, actions,
                     opt_eps, opt_maxIter, opt_lr,
                     svf_gamma, svf_eps,
                     max_step,
                     root_dir, output_dir,
                     stateTrans_block,
                     omega_init=None,
                     checkpoint_interval=1, checkpoint_require=None,
                     val_csv_path=None, reg_lambda=None, add_stay_indicator=False):
    # Fit linear MaxEnt IRL with L-BFGS. max_step: planning horizon as a multiple of the longest training track.
    # reg_lambda: L2 strength per track, a value or a grid to select from; the stay weight is not penalized.
    # opt_lr and e_features_arr are unused, kept for callers.

    longestTrack = irlVariables.get_longestTrack_from_trajectories(csv_path)
    planning_horizon = irlVariables.compute_planning_horizon(longestTrack, max_step, svf_gamma)
    irlVariables.save_planning_horizon(output_dir, planning_horizon, longestTrack, max_step, svf_gamma)

    # Divide features into features_s and features_sa
    features_sa = {k: v for k, v in features.items() if k in feature_list and v.ndim == 5}
    features_s  = {k: v for k, v in features.items() if k in feature_list and v.ndim < 5}
    if not features_s:
        features_s = None
    if not features_sa:
        features_sa = None

    n_env_features = len(feature_list)
    n_features = n_env_features + (1 if add_stay_indicator else 0)
    omega0 = np.zeros(n_features) if omega_init is None else np.asarray(omega_init, dtype=np.float64)
    if add_stay_indicator and omega0.shape == (n_env_features,):
        omega0 = np.append(omega0, 0.0)
    if omega0.shape != (n_features,):
        raise ValueError(f"omega_init has shape {omega0.shape}; expected ({n_features},).")

    H, W = areaInfo[0], areaInfo[1]
    evaluate = build_linear_objective(
        csv_path, val_csv_path, areaInfo, invalid_mask, p_initial, actions,
        svf_gamma, svf_eps, planning_horizon, root_dir, output_dir + "/train", stateTrans_block,
        irlStaticRun,
        reward_fn=lambda w: compute_clean_reward(features_s, features_sa, torch.as_tensor(w, dtype=torch.float32),
                                                 invalid_mask, add_stay_indicator).numpy(),
        model_counts_fn=lambda rho, season: _model_feature_counts(features_s, features_sa, rho, season,
                                                                  add_stay_indicator),
        expert_counts_fn=lambda season, flat, heading: _expert_feature_counts(features_s, features_sa, flat, heading,
                                                                              season, H, W, add_stay_indicator))

    # Regularization path: strongest first, each fit warm-started from the previous one.
    # L2 on the environmental weights only (the stay weight is an intercept).
    lambdas = sorted(_as_list(DEFAULT_REG_LAMBDA if reg_lambda is None else reg_lambda), reverse=True)
    grid = [({"reg_lambda": lam}, (lambda w, lam=lam: lam * torch.sum(w[:n_env_features] ** 2))) for lam in lambdas]
    omega_best, table = fit_linear_maxent(evaluate, grid, omega0, opt_maxIter, opt_eps, output_dir,
                                          checkpoint_interval, checkpoint_require)
    table.drop(columns="omega").to_csv(os.path.join(output_dir, "train", "regularization_grid.csv"), index=False)
    print(f"[Final omega] {np.round(omega_best, 4)}")

    reward = compute_clean_reward(features_s, features_sa, torch.as_tensor(omega_best, dtype=torch.float32),
                                  invalid_mask, add_stay_indicator).numpy()
    return reward, omega_best.astype(np.float32)

def save_IRL_policy(csv_path, areaInfo,
                    features, feature_list,
                    invalid_mask,
                    p_initial, actions,
                    svf_gamma, svf_eps,
                    max_step,
                    root_dir, output_dir, 
                    stateTrans_block,
                    omega_init):

    # Get the longest track length
    longestTrack, seasonTrackCount_dict = irlVariables.get_longestTrack_from_trajectories(csv_path, seasonCount=True)

    # Divide features into features_s and features_sa
    features_sa = {k: v for k, v in features.items() if k in feature_list and v.ndim == 5}
    features_s  = {k: v for k, v in features.items() if k in feature_list and v.ndim < 5}
    if not features_s:
        features_s = None
    if not features_sa:
        features_sa = None

    # Planning horizon of the training run (same policy as in training); older runs: longest track of csv_path
    planning_horizon = irlVariables.load_planning_horizon(output_dir)
    if planning_horizon is None:
        planning_horizon = int(longestTrack * max_step)

    # Initialize omega; a trailing extra entry is the stay weight (see train_maxEnt_IRL)
    omega_tr = torch.tensor(omega_init, dtype=torch.float32, requires_grad=True)
    if len(omega_init) == len(feature_list) + 1:
        add_stay_indicator = True
    elif len(omega_init) == len(feature_list):
        add_stay_indicator = False
    else:
        raise ValueError(f"omega has {len(omega_init)} entries for {len(feature_list)} features.")

    # ---Start training---
    # Construct reward with PyTorch to retain the computation graph.
    reward_tensor = compute_clean_reward(features_s, features_sa, omega_tr, invalid_mask, add_stay_indicator)

    # Detach for NumPy-based IRL computation.
    reward = reward_tensor.detach().numpy()

    # --Compute SVF for each season--
    H, W, T, S = areaInfo
    e_svf_s_all = [] # Collect SVFs from all seasons.
    for currentSeason in range(S):

        # If no track in current season
        noData = None
        if (currentSeason not in seasonTrackCount_dict) or (seasonTrackCount_dict[currentSeason] == 0) :
            noData = True
            seasonTrackCount_dict[currentSeason] = 0 # For weight calculation

        e_svf_s, _ = irlStaticRun.compute_expected_svf_195(root_dir, output_dir + "/test",
                                                           p_initial[:, :, :, currentSeason:currentSeason+1], reward[:, :, :, currentSeason:currentSeason+1, :], # p_init is renormalised within SVF.
                                                           actions, [H, W, T, 1], planning_horizon,
                                                           svf_gamma, svf_eps, stateTrans_block,
                                                           1, currentSeason, noData)

        # Combine all SVF only when we ready to output the result
        e_svf_s_all.append(e_svf_s)

    # Combine seasonal SVFs (Only when we ready to output the result)
    e_svf_sa_combined = np.concatenate(e_svf_s_all, axis=3)

    return e_svf_sa_combined
