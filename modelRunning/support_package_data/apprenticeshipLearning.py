#--------------------------------------------------
# This file achieve the following functions:
# 1 - Generate near expert trajectories and their related baselines.
# (Based on the policy, initial state prob, and trans prob)
#--------------------------------------------------

# External libraries
import numpy as np
import warnings
warnings.filterwarnings('ignore')
import pandas as pd

# Local files
import encoder
import irlVariables
import irlStaticRun

#--------------------------------------------------
# 1 - Generate near expert trajectories and their related baselines.
# (Based on the policy, initial state prob, and trans prob)
#--------------------------------------------------
# ---For near expert tracks and random baseline---
# For large dataset with block state trans
def get_row_from_blockstore(block_store, state_id, action):

    # 1. Find the block containing the state.
    bidx = None
    local_row = None
    for i, (row_start, row_end) in enumerate(block_store.block_row_ranges):
        if row_start <= state_id < row_end:
            bidx = i
            local_row = state_id - row_start
            break
    if bidx is None:
        return None, None

    # 2. Load the block (returns a CSR tensor).
    action_block_pairs = block_store.load_block_cached_all_actions(
        bidx, device="cpu", create_transpose=False
    )
    P, _, row_start, row_end = action_block_pairs[action]

    if P is None or P._nnz() == 0:
        return None, None

    # 3. Extract the row using CSR row pointers.
    #    crow_indices has length nrows+1; nonzero entries in row r occupy
    #    the interval [crow[r], crow[r+1]).
    crow = P.crow_indices()  # shape: (nrows + 1,)
    col  = P.col_indices()   # shape: (nnz,)
    vals = P.values()        # shape: (nnz,)

    row_start_ptr = int(crow[local_row].item())
    row_end_ptr   = int(crow[local_row + 1].item())

    if row_start_ptr == row_end_ptr:   # The row is all zeros.
        return None, None

    col_indices = col[row_start_ptr:row_end_ptr].cpu().numpy()
    probs       = vals[row_start_ptr:row_end_ptr].cpu().numpy().astype(float)
    probs      /= probs.sum()          # Normalise to account for floating-point error.

    return col_indices, probs

def load_expert_trajectories(csv_path, currentSeason = None):

    df = pd.read_csv(csv_path)
    # Extract seasonal tracks
    if currentSeason is not None:
        df = df[df['season_grid_index'] == currentSeason]
        df['season_grid_index'] = 0

    trajs = {}

    for tid, g in df.groupby("tag-local-identifier"):
        trajs[tid] = list(zip(g["y_grid_index"], g["x_grid_index"], g["time_grid_index"], g["season_grid_index"]))

    return trajs

def _rollout_blocked(block_store, start_vid, valid_states, H, W, T, max_steps, terminal_time,
                     action_probs_fn, rng, dt_positive=None, max_steps_in_t=None):

    s = start_vid
    current_coord = encoder.stateDecode(valid_states[s], H, W, T)
    traj_coords = [current_coord]
    current_t = current_coord[2]
    steps_in_current_t = 0

    for _ in range(max_steps):
        p = np.asarray(action_probs_fn(s), dtype=np.float64)
        if not np.all(np.isfinite(p)) or p.sum() <= 0:
            break
        # Optional cap: once reached, condition on actions that advance time
        if max_steps_in_t is not None and steps_in_current_t >= max_steps_in_t:
            p = p * dt_positive
            if p.sum() <= 0:
                break
        p = p / p.sum()

        a = rng.choice(len(p), p=p)
        s_nexts, probs = get_row_from_blockstore(block_store, s, a)
        if s_nexts is None:
            break  # Action without successor ends the track (as in the model)

        s_next = s_nexts[rng.choice(len(s_nexts), p=probs)] if len(s_nexts) > 1 else s_nexts[0]
        next_coord = encoder.stateDecode(valid_states[s_next], H, W, T)
        t_next = next_coord[2]
        if t_next > terminal_time:
            break

        if t_next == current_t:
            steps_in_current_t += 1
        else:
            current_t = t_next
            steps_in_current_t = 0

        traj_coords.append(next_coord)
        s = s_next

    return traj_coords

def simulateTrajectories_from_seasonalPolicy_blocked_modelConsistent(policy_memmap_path, blocks_dir,
                                                                     invalid_mask,
                                                                     areaInfo,
                                                                     simuNum, simuMaxStep,
                                                                     csv_path, n_actions, sub_task_name,
                                                                     currentSeason,
                                                                     seed=42, max_steps_in_t=None, actions=None):

    rng = np.random.default_rng([seed, currentSeason])
    dt_positive = None
    if max_steps_in_t is not None:
        if actions is None or len(actions) != n_actions:
            raise ValueError("max_steps_in_t needs the action list (actions) to know which actions advance time.")
        dt_positive = np.array([act[2] > 0 for act in actions], dtype=np.float64)

    expert_trajs = load_expert_trajectories(csv_path, currentSeason)

    block_store = irlStaticRun.NPZBlockSparseStore_CSR_Parallel_195(blocks_dir, n_actions, currentSeason, device="cuda")
    H, W, T, _ = areaInfo

    valid_states = np.where(~encoder.flatten_reward(invalid_mask))[0]
    n_valid = len(valid_states)
    policy_memmap = np.memmap(policy_memmap_path, dtype=np.float32, mode="r", shape=(n_valid, n_actions))

    full_to_valid = -np.ones(H * W * T * 1, dtype=np.int64)
    full_to_valid[valid_states] = np.arange(n_valid)

    uniform = np.full(n_actions, 1.0 / n_actions)
    trajectories_coords, trajectories_coords_random, belong_expert = [], [], []

    for id, traj in expert_trajs.items():
        if len(traj) == 0:
            continue
        y, x, t, s = traj[0]
        start_vid = full_to_valid[encoder.stateEncode(y, x, t, s, H, W, T)]
        if start_vid < 0:
            continue

        terminal_time = traj[-1][2]
        max_steps = int(len(traj) * simuMaxStep)

        for _ in range(simuNum):
            trajectories_coords.append(_rollout_blocked(
                block_store, start_vid, valid_states, H, W, T, max_steps, terminal_time,
                lambda v: policy_memmap[v], rng, dt_positive, max_steps_in_t))
            # Random walk baseline from the same start, same stopping rules
            trajectories_coords_random.append(_rollout_blocked(
                block_store, start_vid, valid_states, H, W, T, max_steps, terminal_time,
                lambda v: uniform, rng, dt_positive, max_steps_in_t))
            belong_expert.append(id)

    if sub_task_name != "":
        sub_task_name = sub_task_name.replace('/', '') + " "

    def to_df(sequences, prefix):
        rows = []
        for seq_id, sequence in enumerate(sequences):
            # If the test segment is beyond the inference area of the training set
            if len(sequence) == 1:
                continue
            for y, x, time_val, _ in sequence:
                rows.append({
                    'tag-local-identifier': sub_task_name + f'{prefix} {currentSeason}-{seq_id}',
                    'y_grid_index': y,
                    'x_grid_index': x,
                    'time_grid_index': time_val,
                    'season_grid_index': currentSeason,
                    'belong_expert': belong_expert[seq_id]
                })
        return pd.DataFrame(rows)

    return to_df(trajectories_coords, "simu"), to_df(trajectories_coords_random, "ran")

# Same call as simulateTrajectories(..., basedOnSeason=True), plus seed / max_steps_in_t / actions
def simulateTrajectories_modelConsistent(policy_memmap_path, blocks_dir, invalid_mask, areaInfo,
                                         simuNum, simuMaxStep, csv_path, n_actions, sub_task_name,
                                         seed=42, max_steps_in_t=None, actions=None):

    simu_list, random_list = [], []
    _, seasonTrackCount_dict = irlVariables.get_longestTrack_from_trajectories(csv_path, seasonCount=True)

    for currentSeason in range(areaInfo[3]):
        if currentSeason in seasonTrackCount_dict:
            df_simu, df_random = simulateTrajectories_from_seasonalPolicy_blocked_modelConsistent(
                policy_memmap_path + f"/policy_season{currentSeason}.dat", blocks_dir,
                invalid_mask[:, :, :, currentSeason:currentSeason+1],
                areaInfo, simuNum, simuMaxStep,
                csv_path, n_actions, sub_task_name, currentSeason,
                seed=seed, max_steps_in_t=max_steps_in_t, actions=actions)
            simu_list.append(df_simu)
            random_list.append(df_random)

    return pd.concat(simu_list, ignore_index=True), pd.concat(random_list, ignore_index=True)
