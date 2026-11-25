#--------------------------------------------------
# This file achieve the following functions:
# 1 - Enconde and decode states
#--------------------------------------------------

# External libraries
import numpy as np

#--------------------------------------------------
# 1 - Enconde and decode states
#--------------------------------------------------
# Encode from y,x,t,season to flat format
# Expand in the order of (H, W, T, S)
# For 4D single state
def stateEncode(y, x, t, s, H, W, T):
    return (s * T * H * W) + (t * H * W) + (y * W) + x 
# For 4D state array
def arrayEncode(y, x, t, s, H, W, T):
    y = np.asarray(y, dtype=np.int64)
    x = np.asarray(x, dtype=np.int64)
    t = np.asarray(t, dtype=np.int64)
    s = np.asarray(s, dtype=np.int64)
    return (s * T * H * W) + (t * H * W) + (y * W) + x
# For 3D single state
def stateEncode3D(y, x, t, H, W):
    return (t * H * W) + (y * W) + x
# For 3D state array
def arrayEncode3D(y, x, t, H, W):
    y = np.asarray(y, dtype=np.int64)
    x = np.asarray(x, dtype=np.int64)
    t = np.asarray(t, dtype=np.int64)
    return (t * H * W) + (y * W) + x

# Decode from flat point to y,x,t,season
# For 4D single state
def stateDecode(index, H, W, T):

    HW = H * W
    T_HW = T * HW

    s = index // T_HW
    index %= T_HW

    t = index // HW
    index %= HW

    y = index // W
    x = index % W

    return y, x, t, s
# For 4D state array
def arrayDecode(array, H, W, T):

    HW = H * W
    T_HW = T * HW

    s = array // T_HW
    rem = array % T_HW

    t = rem // HW
    rem = rem % HW

    y = rem // W
    x = rem % W

    # np.stack([y, x, t, s], axis=1)
    return y, x, t, s
# For 3D state
def stateDecode3D(index, H, W):

    HW = H * W

    t = index // HW
    index %= HW

    y = index // W
    x = index % W

    return y, x, t
# For 3D state array
def arrayDecode3D(array, H, W):

    HW = H * W

    t = array // HW
    rem = array % HW

    y = rem // W
    x = rem % W

    return y, x, t

# Encode whole matrix from H*W*T*S size to (n_state,)
def flatten_reward(reward):
    return reward.transpose(3, 2, 0, 1).reshape(-1)

# Encode whole matrix from H*W*T*S (State) * Angle size to (n_state, n_angle)
def flatten_reward_sa(reward):
    H, W, T, S, A = reward.shape
    reward_flat = reward.transpose(3, 2, 0, 1, 4).reshape(H * W * T * S, A)
    return reward_flat


# Decode whole matrix from (n_state,) to H*W*T*S size
def unflatten_reward(reward_flat, H, W, T, S):
    return reward_flat.reshape((S, T, H, W)).transpose(2, 3, 1, 0)

# Decode whole matrix from (n_state, n_angle) to H*W*T*S*Angle size
def unflatten_reward_sa(reward_flat, H, W, T, S, A):
    reward = reward_flat.reshape((S, T, H, W, A)).transpose(2, 3, 1, 0, 4)
    return reward

# Heading slot of R(s, h) for each action: 0 = stay, 1..8 = 45-degree sectors clockwise from grid north
# (y index increases southwards; same binning as irlVariables.bearing_to_heading_index)
def action_heading_map(actions):
    heading = {}
    for a, (dy, dx, _, _) in enumerate(actions):
        if dy == 0 and dx == 0:
            heading[a] = 0
        else:
            bearing = np.rint(np.degrees(np.arctan2(dx, -dy))) % 360
            heading[a] = int(bearing // 45) + 1
    return heading
