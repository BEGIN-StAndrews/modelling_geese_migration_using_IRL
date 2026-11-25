#--------------------------------------------------
# This file achieve the following functions:
# 1 - Run IRL model based on state trans blocks.
#--------------------------------------------------

# External libraries
import numpy as np
import os
import glob
import warnings
warnings.filterwarnings('ignore')
import torch
import collections
import gc
from scipy.sparse import coo_matrix
import threading
from queue import Queue
import re
import ctypes

# Local files
import encoder

class NPZBlockSparseStore_CSR_Parallel_195:
    def __init__(self, blocks_dir, n_actions, season, device='cpu', 
                 max_cpu_cache_bytes=48*(1024**3), pin_memory=True,
                 cache_buffer_ratio=0.8, use_mixed_precision=True,
                 num_prefetch_threads=2):

        self.blocks_dir = blocks_dir
        self.n_actions = n_actions
        self.season = season
        self.device = device
        self.pin_memory = pin_memory
        self.cache_buffer_ratio = cache_buffer_ratio
        self.use_mixed_precision = use_mixed_precision
        self.num_prefetch_threads = num_prefetch_threads

        # Numeric sorting and continuity checks.
        self.action_blocks = {}
        for a in range(n_actions):
            pattern = os.path.join(blocks_dir, f"transition_action_{a}_season_{season}_block_*.npz")
            fl = glob.glob(pattern)
            if not fl:
                raise ValueError(f"No blocks found for action {a}")

            # Sort by numeric block index so block_10 follows block_2.
            fl = sorted(fl, key=lambda x: int(re.search(r'block_(\d+)\.npz', x).group(1)))

            self.action_blocks[a] = fl

        # Blocks built for a longer action list (e.g. before an action was removed from the config)
        # would pair transitions with the wrong action index
        if glob.glob(os.path.join(blocks_dir, f"transition_action_{n_actions}_season_{season}_block_*.npz")):
            raise ValueError(f"Transition blocks in {blocks_dir} contain more than {n_actions} actions; "
                             f"regenerate transMatrixBlocks for the current action list.")

        self.num_blocks = len(self.action_blocks[0])
        self._load_meta()

        self.sparse_cpu_cache = collections.OrderedDict()
        self.cache_bytes = 0
        self.max_cpu_cache_bytes = int(max_cpu_cache_bytes)
        self.target_cache_bytes = int(self.max_cpu_cache_bytes * self.cache_buffer_ratio)

        # Lock protecting sparse_cpu_cache and cache_bytes.
        self.cache_lock = threading.Lock()

        self.cache_hits = 0
        self.cache_misses = 0
        self.eviction_count = 0

        # Prefetch queue
        self.prefetch_queue = Queue(maxsize=4)
        self.prefetch_threads = []
        self.stop_prefetch = threading.Event()

    def _load_meta(self):
        self.block_row_ranges = []
        self.ncols = None
        for b in range(self.num_blocks):
            p0 = self.action_blocks[0][b]
            meta = np.load(p0)
            row_start = int(meta['row_start'])
            row_end = int(meta['row_end'])
            ncols = int(meta['ncols'])
            if self.ncols is None:
                self.ncols = ncols
            elif self.ncols != ncols:
                raise ValueError("ncols mismatch")
            self.block_row_ranges.append((row_start, row_end))
        # States in rows no block covers get no transitions and no policy
        covered = sum(re_ - rs for rs, re_ in self.block_row_ranges)
        if covered != self.ncols:
            print(f"[Warning] Season {self.season}: transition blocks cover {covered} of {self.ncols} states; "
                  f"regenerate transMatrixBlocks.")

    def get_num_actions(self): return self.n_actions
    def get_num_blocks(self): return self.num_blocks
    def get_block_row_range(self, bidx): return self.block_row_ranges[bidx]


    def _npz_to_coo_arrays(self, fn):
        meta = np.load(fn)
        indptr, indices, data = meta['indptr'], meta['indices'], meta['data']
        row_start, row_end = int(meta['row_start']), int(meta['row_end'])
        nrows, ncols = row_end - row_start, int(meta['ncols'])

        if data.size == 0:
            return (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), 
                    np.empty(0, dtype=np.float32), row_start, row_end, ncols)

        counts = np.diff(indptr).astype(np.int64)
        row_ids = np.repeat(np.arange(nrows, dtype=np.int64), counts)
        return (row_ids, indices.astype(np.int64), data.astype(np.float32), 
                row_start, row_end, ncols)

    def _estimate_torch_sparse_bytes(self, t):
        if t is None: return 0
        if isinstance(t, (tuple, list)): 
            return sum(self._estimate_torch_sparse_bytes(x) for x in t)
        if not isinstance(t, torch.Tensor): return 0

        try:
            if hasattr(t, 'is_sparse_csr') and t.is_sparse_csr:
                return (t.crow_indices().numel() * 8 + t.col_indices().numel() * 8 + 
                        t.values().numel() * 4)
            elif hasattr(t, 'is_sparse') and t.is_sparse:
                return t._indices().numel() * 8 + t._values().numel() * 4
            else:
                return t.element_size() * t.numel()
        except:
            return 0

    def _evict_if_needed(self, extra_bytes=0):
        # The caller must already hold cache_lock.
        if self.cache_bytes + extra_bytes <= self.target_cache_bytes:
            return

        to_evict = []
        bytes_to_free = (self.cache_bytes + extra_bytes) - self.target_cache_bytes
        freed = 0

        # Snapshot keys to avoid RuntimeError from concurrent dictionary updates.
        for k in list(self.sparse_cpu_cache.keys()):
            if freed >= bytes_to_free:
                break
            v = self.sparse_cpu_cache.get(k)
            if v is None:
                continue
            est = self._estimate_torch_sparse_bytes(v[1]) if isinstance(v, tuple) else 0
            to_evict.append((k, est))
            freed += est

        for k, est in to_evict:
            self.sparse_cpu_cache.pop(k, None)
            self.cache_bytes = max(0, self.cache_bytes - est)
            self.eviction_count += 1

        if len(to_evict) > 10:
            gc.collect()

    def _make_torch_sparse_csr(self, coo_row, coo_col, coo_data, shape, create_transpose=True):
        if coo_row.size == 0:
            crow = torch.zeros(shape[0] + 1, dtype=torch.int64)
            col = torch.empty(0, dtype=torch.int64)
            vals = torch.empty(0, dtype=torch.float32)
            t = torch.sparse_csr_tensor(crow, col, vals, size=shape)
            tT = torch.sparse_csr_tensor(torch.zeros(shape[1]+1, dtype=torch.int64), 
                                         col, vals, size=(shape[1],shape[0])) if create_transpose else None
            return t, tT

        try:
            coo = coo_matrix((coo_data, (coo_row, coo_col)), shape=shape)
            csr = coo.tocsr()

            crow = torch.from_numpy(csr.indptr.astype(np.int64))
            col = torch.from_numpy(csr.indices.astype(np.int64))
            vals = torch.from_numpy(csr.data.astype(np.float32))

            if self.pin_memory:
                crow = crow.pin_memory()
                col = col.pin_memory()
                vals = vals.pin_memory()

            t = torch.sparse_csr_tensor(crow, col, vals, size=shape)

            tT = None
            if create_transpose:
                try:
                    csr_T = csr.T.tocsr()
                    crow_T = torch.from_numpy(csr_T.indptr.astype(np.int64))
                    col_T = torch.from_numpy(csr_T.indices.astype(np.int64))
                    vals_T = torch.from_numpy(csr_T.data.astype(np.float32))

                    if self.pin_memory:
                        crow_T = crow_T.pin_memory()
                        col_T = col_T.pin_memory()
                        vals_T = vals_T.pin_memory()

                    tT = torch.sparse_csr_tensor(crow_T, col_T, vals_T, size=(shape[1], shape[0]))
                except:
                    pass

            return t, tT
        except Exception as e:
            print(f"CSR creation error: {e}")
            return self._make_torch_sparse_csr(np.array([]), np.array([]), np.array([]), shape, create_transpose)

    # Prefetch process
    def _prefetch_worker(self, block_indices):
        for block_idx in block_indices:
            if self.stop_prefetch.is_set():
                break

            row_start, row_end = self.get_block_row_range(block_idx)
            rows = row_end - row_start

            batch_data = []
            for a in range(self.n_actions):
                key = (block_idx, a)

                # Check cache membership under the lock.
                with self.cache_lock:
                    already_cached = key in self.sparse_cpu_cache

                if not already_cached:
                    # Perform disk I/O and tensor construction outside the lock.
                    coo_row, coo_col, coo_data, _, _, ncols = self._npz_to_coo_arrays(
                        self.action_blocks[a][block_idx])

                    t_cpu, tT_cpu = self._make_torch_sparse_csr(
                        coo_row, coo_col, coo_data, (rows, ncols), True)

                    est = self._estimate_torch_sparse_bytes((t_cpu, tT_cpu))

                    # Lock cache writes; _evict_if_needed relies on this protection.
                    with self.cache_lock:
                        # double-check: Check again under the lock to avoid duplicate writes.
                        if key not in self.sparse_cpu_cache:
                            self._evict_if_needed(est)
                            self.sparse_cpu_cache[key] = ('csr', (t_cpu, tT_cpu))
                            self.cache_bytes += est

                batch_data.append(key)

            self.prefetch_queue.put((block_idx, batch_data))

    # Start prefetch thread
    def start_prefetch(self, block_indices):
        self.stop_prefetch.clear()

        chunk_size = len(block_indices) // self.num_prefetch_threads + 1
        for i in range(self.num_prefetch_threads):
            start_idx = i * chunk_size
            end_idx = min((i + 1) * chunk_size, len(block_indices))
            if start_idx >= end_idx:
                break

            thread = threading.Thread(
                target=self._prefetch_worker,
                args=(block_indices[start_idx:end_idx],)
            )
            thread.start()
            self.prefetch_threads.append(thread)

    # Stop prefetch thread
    def stop_prefetch_threads(self):
        self.stop_prefetch.set()
        # Drain the queue so a full queue cannot prevent the prefetch thread from stopping.
        while not self.prefetch_queue.empty():
            try:
                self.prefetch_queue.get_nowait()
            except:
                break
        for thread in self.prefetch_threads:
            thread.join(timeout=5)  # Use a timeout to avoid blocking indefinitely.
        self.prefetch_threads = []

    def load_block_cached_all_actions(self, block_idx, device=None, create_transpose=False):
        if device is None: 
            device = self.device
        res = []
        row_start, row_end = self.get_block_row_range(block_idx)

        for a in range(self.n_actions):
            key = (block_idx, a)

            # Lock all reads and writes to sparse_cpu_cache.
            with self.cache_lock:
                if key in self.sparse_cpu_cache:
                    self.cache_hits += 1
                    kind, payload = self.sparse_cpu_cache.pop(key)
                    t_cpu, tT_cpu = payload

                    if create_transpose and tT_cpu is None:
                        try:
                            if hasattr(t_cpu, 'transpose'):
                                tT_cpu = t_cpu.transpose(0, 1)
                            else:
                                coo_row, coo_col, coo_data, _, _, ncols = self._npz_to_coo_arrays(
                                    self.action_blocks[a][block_idx])
                                rows = row_end - row_start
                                _, tT_cpu = self._make_torch_sparse_csr(
                                    coo_row, coo_col, coo_data, (rows, ncols), True)

                            est_new = self._estimate_torch_sparse_bytes(tT_cpu)
                            self._evict_if_needed(est_new)
                            self.cache_bytes += est_new
                            payload = (t_cpu, tT_cpu)
                        except Exception as e:
                            print(f"Failed to create transpose: {e}")

                    self.sparse_cpu_cache[key] = (kind, payload)
                    t_cpu, tT_cpu = payload
                    cached = True
                else:
                    cached = False

            if not cached:
                # Perform expensive operations outside the lock.
                coo_row, coo_col, coo_data, _, _, ncols = self._npz_to_coo_arrays(
                    self.action_blocks[a][block_idx])

                rows = row_end - row_start
                t_cpu, tT_cpu = self._make_torch_sparse_csr(
                    coo_row, coo_col, coo_data, (rows, ncols), create_transpose)

                est = self._estimate_torch_sparse_bytes((t_cpu, tT_cpu))

                with self.cache_lock:
                    self.cache_misses += 1
                    self._evict_if_needed(est)
                    self.sparse_cpu_cache[key] = ('csr', (t_cpu, tT_cpu))
                    self.cache_bytes += est

            if device == 'cpu':
                P = t_cpu
                P_T = tT_cpu
            else:
                P = t_cpu.to(device=device, non_blocking=True) if t_cpu is not None else None
                P_T = tT_cpu.to(device=device, non_blocking=True) if tT_cpu is not None else None

            res.append((P, P_T, row_start, row_end))

        return res

def compute_softmax_policy_stable_195(Q_batch):
    Q_max = Q_batch.max(dim=1, keepdim=True)[0]
    exp_Q = torch.exp(Q_batch - Q_max)
    return exp_Q / (exp_Q.sum(dim=1, keepdim=True) + 1e-10)

# ---Soft value iteration with prefetch---
def blocked_soft_vi_optimized_parallel_195(block_store, reward_valid, gamma, eps, max_step,
                                           action_to_angle, block_batch_size, device='cuda',
                                           store_iterates=False):
    """
    Soft value iteration for R(s,a) = R(s, h(a)); reward_valid: [n_valid, n_headings].

    Returns V [n_valid]. With store_iterates, runs exactly max_step Jacobi sweeps and returns
    (V, [V_0 = 0, V_1, ..., V_max_step]), where V_j is the j-step soft value.
    """
    dtype = torch.float32

    # No reward centering: with a finite planning horizon a constant shift is not policy-neutral
    # (states with fewer future steps), and the IRL gradient assumes R exactly as given.
    reward_valid = reward_valid.to(device=device, dtype=dtype)

    n_valid, n_headings = reward_valid.shape
    n_actions = block_store.get_num_actions()
    num_blocks = block_store.get_num_blocks()

    if action_to_angle is None:
        if n_headings != 1:
            raise ValueError("action_to_angle cannot be None when reward has multiple headings")
        action_to_angle = {a: 0 for a in range(n_actions)}

    # Value is defined on physical states only.
    V = torch.zeros(n_valid, device=device, dtype=dtype)
    iterates = [V.clone()] if store_iterates else None

    compute_stream = torch.cuda.Stream()
    transfer_stream = torch.cuda.Stream()

    for it in range(max_step):
        diff_max = 0.0
        # Jacobi sweep when the iterates are kept, in-place (Gauss-Seidel across blocks) otherwise
        V_src = V.clone() if store_iterates else V

        for bidx in range(num_blocks):
            row_start, row_end = block_store.get_block_row_range(bidx)
            if row_start >= row_end:
                continue

            action_pairs_cpu = block_store.load_block_cached_all_actions(
                bidx, 'cpu', False
            )

            with torch.cuda.stream(transfer_stream):
                action_pairs_gpu = [
                    (P.to(device, non_blocking=True) if P is not None else None,
                     None, rs, re)
                    for P, _, rs, re in action_pairs_cpu
                ]
            compute_stream.wait_stream(transfer_stream)

            for batch_start in range(row_start, row_end, block_batch_size):
                batch_end = min(batch_start + block_batch_size, row_end)
                batch_rows = batch_end - batch_start
                if batch_rows <= 0:
                    continue

                row_offset = batch_start - row_start

                with torch.cuda.stream(compute_stream):
                    Q_list = []

                    for a, (P, _, _, _) in enumerate(action_pairs_gpu):
                        heading = action_to_angle[a]
                        r_block = reward_valid[batch_start:batch_end, heading]

                        if P is None or P._nnz() == 0:
                            # Empty
                            # transition rows/blocks: only immediate reward.
                            q_sub = r_block
                        else:
                            q_full = torch.sparse.mm(
                                P, V_src.view(-1, 1)
                            ).squeeze(1)
                            q_future = q_full[
                                row_offset:row_offset + batch_rows
                            ]
                            q_sub = r_block + gamma * q_future

                        Q_list.append(q_sub)

                    Q_all = torch.stack(Q_list, dim=1)  # [batch_rows, n_actions]
                    V_new_batch = torch.logsumexp(Q_all, dim=1)

                    V_old = V[batch_start:batch_end]
                    diff = torch.max(torch.abs(V_new_batch - V_old)).item()
                    diff_max = max(diff_max, diff)

                    # In-place (Gauss-Seidel) update.
                    V[batch_start:batch_end] = V_new_batch

                    del Q_all, Q_list, V_new_batch

            # Ensure all kernels on compute_stream have finished using the
            # sparse tensors copied for this block before Python references are
            # released / allocator cache is touched.
            compute_stream.synchronize()
            del action_pairs_gpu
            torch.cuda.empty_cache()

        torch.cuda.synchronize()

        if store_iterates:
            iterates.append(V.clone())
            continue
        if diff_max < eps:
            break

    if store_iterates:
        return V, iterates
    return V

# ---Policy writer for explicit pi(a|s)---
def assemble_policy_memmap(policy_blocks, num_actions, valid_states, policy_path):
    """Assemble the policy as pi(a|s), shape [n_valid, n_actions]."""
    n_valid = len(valid_states)
    policy_memmap = np.memmap(
        policy_path,
        dtype=np.float32,
        mode='w+',
        shape=(n_valid, num_actions)
    )
    policy_memmap[:] = 0.0

    for key, pi_block in policy_blocks.items():
        _, batch_start, batch_end = key
        if isinstance(pi_block, torch.Tensor):
            pi_block_cpu = pi_block.detach().cpu().numpy().astype(np.float32, copy=False)
        else:
            pi_block_cpu = np.asarray(pi_block, dtype=np.float32)
        policy_memmap[batch_start:batch_end, :] = pi_block_cpu

    policy_memmap.flush()
    del policy_memmap

# ---Forward pass to generate state SVF, heading occupancy and policy---
def blocked_forward_svf_optimized_parallel_1955_0506(
        block_store, p_init_valid, V_valid, reward_valid, gamma, max_step,
        action_to_angle, block_batch_size, savePolicy, num_actions,
        valid_states, policy_path, device='cuda', query_valid_idx=None,
        query_level="heading", V_iterates=None, inject_next=None):
    """
    Forward propagation of the state SVF D(s) [n_valid] and heading occupancy rho(s,h) [n_valid, n_headings].

    query_valid_idx: sorted unique valid-state indices whose policy is also returned (by heading or action).
    V_iterates, inject_next: exact-gradient mode. Step t uses the policy of horizon k - t and is weighted by gamma^t;
        p_init_valid is used as given (signed), and inject_next is subtracted after step 0.
    """
    dtype = torch.float32

    n_valid = V_valid.shape[0]
    n_actions = block_store.get_num_actions()
    num_blocks = block_store.get_num_blocks()
    n_headings = reward_valid.shape[1]

    if action_to_angle is None:
        if n_headings != 1:
            raise ValueError("action_to_angle cannot be None when reward has multiple headings")
        action_to_angle = {a: 0 for a in range(n_actions)}

    # State occupancy is defined on physical states only.
    D_t = p_init_valid.clone().to(device=device, dtype=dtype)
    if V_iterates is None:
        if D_t.sum() > 0:
            D_t /= D_t.sum()
        n_steps = max_step - 1
    else:
        n_steps = len(V_iterates)
        if inject_next is not None:
            inject_next = inject_next.to(device=device, dtype=dtype)
    state_svf_accum = D_t.clone()
    heading_occupancy_accum = torch.zeros(
        (n_valid, n_headings), device=device, dtype=dtype
    )

    reward_valid = reward_valid.to(device=device, dtype=dtype)
    V_valid = V_valid.to(device=device, dtype=dtype)

    transpose_cache = {}
    policy_blocks = {}

    # The policy of the planning horizon is the one of the t = 0 sweep: it is saved / queried there.
    query_heading_policy = None
    if query_valid_idx is not None:
        query_valid_np = query_valid_idx.cpu().numpy()  # CPU copy for per-batch range lookup
        query_valid_idx = query_valid_idx.to(device=device, dtype=torch.long)
        query_heading_policy = torch.full(
            (query_valid_idx.numel(), n_actions if query_level == "action" else n_headings), float('nan'),
            device=device, dtype=torch.float32
        )

    compute_stream = torch.cuda.Stream()
    transfer_stream = torch.cuda.Stream()

    for t in range(n_steps):
        # Keep the t = 0 sweep when a policy (query / saved policy) is requested, even if p_init is empty.
        if torch.abs(D_t).sum() < 1e-6 and (t > 0 or (query_heading_policy is None and savePolicy != 1)):
            break

        V_use = V_valid if V_iterates is None else V_iterates[len(V_iterates) - 1 - t]
        # Discount weight of this step's occupancy (exact-gradient mode only)
        w_t = 1.0 if V_iterates is None else float(gamma) ** t

        next_D = torch.zeros_like(D_t)

        for bidx in range(num_blocks):
            row_start, row_end = block_store.get_block_row_range(bidx)
            if row_start >= row_end:
                continue

            action_pairs_cpu = block_store.load_block_cached_all_actions(
                bidx, 'cpu', True
            )

            with torch.cuda.stream(transfer_stream):
                action_pairs_gpu = []
                for P, PT, rs, re in action_pairs_cpu:
                    P_gpu = P.to(device, non_blocking=True) if P is not None else None
                    PT_gpu = PT.to(device, non_blocking=True) if PT is not None else None
                    action_pairs_gpu.append((P_gpu, PT_gpu, rs, re))
            compute_stream.wait_stream(transfer_stream)

            for batch_start in range(row_start, row_end, block_batch_size):
                batch_end = min(batch_start + block_batch_size, row_end)
                batch_rows = batch_end - batch_start
                if batch_rows <= 0:
                    continue

                row_offset = batch_start - row_start

                with torch.cuda.stream(compute_stream):
                    # 1. Compute one policy pi(a|s) for each physical state.
                    Q_b = torch.zeros(
                        (batch_rows, n_actions),
                        device=device,
                        dtype=torch.float32
                    )

                    for a, (P, _, _, _) in enumerate(action_pairs_gpu):
                        heading = action_to_angle[a]
                        r = reward_valid[batch_start:batch_end, heading]

                        if P is None or P._nnz() == 0:
                            Q_b[:, a] = r
                        else:
                            q_full = torch.sparse.mm(
                                P, V_use.view(-1, 1)
                            ).squeeze(1)
                            q_future = q_full[
                                row_offset:row_offset + batch_rows
                            ]
                            Q_b[:, a] = r + gamma * q_future

                    pi_block = compute_softmax_policy_stable_195(Q_b)

                    if savePolicy == 1 and t == 0:
                        policy_blocks[(bidx, batch_start, batch_end)] = pi_block.detach().cpu()

                    if query_heading_policy is not None and t == 0:
                        q_lo = int(np.searchsorted(query_valid_np, batch_start))
                        q_hi = int(np.searchsorted(query_valid_np, batch_end))
                        if q_hi > q_lo:
                            q_rows = query_valid_idx[q_lo:q_hi] - batch_start
                            if query_level == "action":
                                query_heading_policy[q_lo:q_hi] = pi_block[q_rows, :]
                            else:
                                pi_h = torch.zeros(
                                    (q_hi - q_lo, n_headings), device=device, dtype=torch.float32
                                )
                                for a in range(n_actions):
                                    pi_h[:, action_to_angle[a]] += pi_block[q_rows, a]
                                query_heading_policy[q_lo:q_hi] = pi_h

                    # 2. Current-state action / heading occupancy.
                    D_rows = D_t[batch_start:batch_end]
                    if D_rows.numel() == 0:
                        del Q_b, pi_block
                        continue

                    for a, (P, PT_gpu, _, _) in enumerate(action_pairs_gpu):
                        heading = action_to_angle[a]

                        # rho_t(s,a) = D_t(s) * pi(a|s)
                        flow = (D_rows * pi_block[:, a]).to(torch.float32)

                        # Aggregate the two dt variants (where applicable) into
                        # the common heading occupancy rho(s,h).
                        heading_occupancy_accum[
                            batch_start:batch_end, heading
                        ] += flow * w_t

                        # 3. Propagate state occupancy using P(s'|s,a).
                        if P is None or (PT_gpu is None and P._nnz() == 0):
                            # Fallback for empty blocks.
                            next_D[batch_start:batch_end] += flow.to(dtype)
                            continue

                        if PT_gpu is None:
                            key = (bidx, a)
                            if key not in transpose_cache:
                                try:
                                    transpose_cache[key] = P.transpose(0, 1)
                                except Exception:
                                    P_coo = P.to_sparse() if hasattr(P, 'to_sparse') else P
                                    transpose_cache[key] = P_coo.transpose(0, 1).coalesce()
                            PT_gpu = transpose_cache[key]

                        contrib = torch.sparse.mm(
                            PT_gpu, flow.unsqueeze(1)
                        ).squeeze(1)
                        next_D += contrib.to(dtype)

                    del Q_b, pi_block

            # Ensure all kernels on compute_stream have finished using the
            # sparse tensors copied for this block before Python references are
            # released / allocator cache is touched.
            compute_stream.synchronize()
            del action_pairs_gpu
            torch.cuda.empty_cache()

        torch.cuda.synchronize()
        if inject_next is not None and t == 0:
            # Signed distribution: occupancy(expert states, k steps) - occupancy(expert successors, k-1 steps)
            next_D -= inject_next
        state_svf_accum += next_D * (1.0 if V_iterates is None else float(gamma) ** (t + 1))
        D_t = next_D

    if savePolicy == 1:
        assemble_policy_memmap(
            policy_blocks, num_actions, valid_states, policy_path
        )

    del policy_blocks
    torch.cuda.empty_cache()
    gc.collect()

    if query_heading_policy is not None:
        return state_svf_accum, heading_occupancy_accum, query_heading_policy
    return state_svf_accum, heading_occupancy_accum

# ---Main processing: explicit linear-static R(s,a)---
def compute_expected_svf_195(root_dir, output_dir, p_initial, reward,
                             actions, areaInfo, max_step, gamma,
                             eps, block_batch_size, savePolicy, currentSeason,
                             noData=None, query_states=None,
                             query_level="heading", expert_states=None, expert_next_states=None):
    """
    Expected state SVF D(s) and heading occupancy rho(s,h) for reward [H, W, T, S, Hdg].

    query_states: flat state indices (t * H * W + y * W + x when S == 1) whose policy is returned third
        (pi(h|s) or pi(a|s), by query_level; NaN for invalid states).
    expert_states, expert_next_states: exact-gradient mode (p_initial ignored). rho is the occupancy from s_t
        (k = max_step steps) minus that from s_{t+1} (k - 1 steps), so that the expert feature counts minus
        those of rho are the exact gradient of sum_t log pi_k(a_t|s_t) for a linear reward.
    """
    H, W, T, S = areaInfo
    n_headings = reward.shape[4]

    # If no data in current season, return zero occupancies with the new shapes.
    if noData is not None:
        svf_global = np.zeros(H * W * T * S, dtype=np.float32)
        heading_global = np.zeros(
            (H * W * T * S, n_headings), dtype=np.float32
        )

        # Prefer the project's encoder helpers so axis ordering remains exactly
        # consistent with the current framework; fall back to C-order reshape
        # only if a state-only unflatten helper is not defined.
        expected_svf = encoder.unflatten_reward(svf_global, H, W, T, S)
        expected_heading_occupancy = encoder.unflatten_reward_sa(
            heading_global, H, W, T, S, A=n_headings
        )
        if query_states is not None:
            n_cols = len(actions) if query_level == "action" else n_headings
            query_policy = np.full((len(query_states), n_cols), np.nan, dtype=np.float32)
            return expected_svf, expected_heading_occupancy, query_policy
        return expected_svf, expected_heading_occupancy

    # Map transition actions to the 9 heading categories of R(s, h), derived from the
    # action list (actions with the same displacement but a different dt share a heading).
    if n_headings > 1:
        action_to_angle = encoder.action_heading_map(actions)
    else:
        action_to_angle = {a: 0 for a in range(len(actions))}

    # Initialize transition block store, indexed by action (order of the config
    # action list) and physical state ids.
    blocks_dir = os.path.join(root_dir, 'transMatrixBlocks')
    store = NPZBlockSparseStore_CSR_Parallel_195(
        blocks_dir,
        n_actions=len(actions),
        season=currentSeason,
        device='cuda',
        use_mixed_precision=True,
        num_prefetch_threads=8,
        pin_memory=True
    )

    # reward_flat: [N_physical_state, n_headings]; p_init_flat: [N_physical_state]
    reward_flat = encoder.flatten_reward_sa(reward).astype('float32')

    valid_mask = np.isfinite(reward_flat).any(axis=1)
    valid_states = np.where(valid_mask)[0]

    reward_valid = torch.from_numpy(
        reward_flat[valid_states, :]
    ).to('cuda')
    del reward_flat

    gradient_mode = expert_states is not None
    inject_next = None
    if gradient_mode:
        # Expert state / successor counts on valid states (states outside the valid set have no policy)
        def counts(idx):
            idx = np.asarray(idx, dtype=np.int64)
            pos = np.searchsorted(valid_states, idx)
            pos_c = np.minimum(pos, len(valid_states) - 1)
            ok = (pos < len(valid_states)) & (valid_states[pos_c] == idx)
            return torch.from_numpy(np.bincount(pos[ok], minlength=len(valid_states)).astype(np.float32)).to('cuda')
        p_init_valid = counts(expert_states)
        inject_next = counts(expert_next_states)
    else:
        p_init_flat = encoder.flatten_reward(p_initial).astype('float32')
        p_init_valid = torch.from_numpy(
            p_init_flat[valid_states]
        ).to('cuda')
        del p_init_flat
        if p_init_valid.sum() > 0:
            p_init_valid /= p_init_valid.sum()
    gc.collect()

    # Map queried global state indices to valid-state indices.
    query_valid_t = None
    if query_states is not None:
        query_states = np.asarray(query_states, dtype=np.int64)
        q_pos = np.searchsorted(valid_states, query_states)
        q_pos_clip = np.minimum(q_pos, len(valid_states) - 1)
        q_found = (q_pos < len(valid_states)) & (valid_states[q_pos_clip] == query_states)
        q_unique, q_inverse = np.unique(q_pos[q_found], return_inverse=True)
        query_valid_t = torch.from_numpy(q_unique.astype(np.int64))

    num_blocks = store.get_num_blocks()
    store.start_prefetch(list(range(num_blocks)))

    # Soft value iteration: V(s) = logsumexp_a [R(s,h(a)) + gamma E[V(s')]]
    # The policy of horizon k = max_step is softmax_a [R + gamma P V_{k-1}], hence k - 1 sweeps.
    V_valid = blocked_soft_vi_optimized_parallel_195(
        store,
        reward_valid,
        gamma,
        eps,
        max(max_step - 1, 0),
        action_to_angle,
        block_batch_size,
        store_iterates=gradient_mode
    )
    V_iterates = None
    if gradient_mode:
        V_valid, V_iterates = V_valid

    # Forward pass: state SVF D(s) and heading occupancy rho(s,h).
    forward_out = \
        blocked_forward_svf_optimized_parallel_1955_0506(
            store,
            p_init_valid,
            V_valid,
            reward_valid,
            gamma,
            max_step,
            action_to_angle,
            block_batch_size,
            savePolicy,
            len(actions),
            valid_states,
            output_dir + f'/policy_season{currentSeason}.dat',
            query_valid_idx=query_valid_t,
            query_level=query_level,
            V_iterates=V_iterates,
            inject_next=inject_next
        )
    if query_valid_t is not None:
        state_svf_accum, heading_occ_accum, query_policy_t = forward_out
        query_policy = np.full((len(query_states), query_policy_t.shape[1]), np.nan, dtype=np.float32)
        query_policy[q_found] = query_policy_t.detach().cpu().numpy()[q_inverse]
        del query_policy_t
    else:
        state_svf_accum, heading_occ_accum = forward_out
    del forward_out

    store.stop_prefetch_threads()
    with store.cache_lock:
        store.sparse_cpu_cache.clear()
        store.cache_bytes = 0
    del store
    torch.cuda.empty_cache()
    gc.collect()

    # Convert valid-state occupancies back to global grid shapes.
    state_svf_np = state_svf_accum.detach().cpu().float().numpy()
    heading_occ_np = heading_occ_accum.detach().cpu().float().numpy()

    del state_svf_accum, heading_occ_accum
    torch.cuda.empty_cache()

    svf_global = np.zeros(H * W * T * S, dtype=np.float32)
    svf_global[valid_states] = state_svf_np

    heading_global = np.zeros(
        (H * W * T * S, n_headings), dtype=np.float32
    )
    heading_global[valid_states, :] = heading_occ_np

    del state_svf_np, heading_occ_np

    # Same axis ordering as the encoder.
    expected_svf = encoder.unflatten_reward(svf_global, H, W, T, S)
    expected_heading_occupancy = encoder.unflatten_reward_sa(
        heading_global, H, W, T, S, A=n_headings
    )

    del svf_global, heading_global
    gc.collect()

    del V_valid, V_iterates, inject_next, reward_valid, p_init_valid
    torch.cuda.empty_cache()
    gc.collect()

    def force_os_memory_release():
        # Linux HPC: return unused glibc heap pages to the OS where possible.
        try:
            ctypes.CDLL('libc.so.6').malloc_trim(0)
        except Exception:
            pass
    force_os_memory_release()

    if query_states is not None:
        return expected_svf, expected_heading_occupancy, query_policy
    return expected_svf, expected_heading_occupancy
