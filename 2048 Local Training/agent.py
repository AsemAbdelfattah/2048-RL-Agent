"""
DQN Agent — replay buffer, action selection, and training logic.

Key concepts
------------
1. **Replay Buffer**: Stores (state, action, reward, next_state, done) tuples.
   During training we sample random mini-batches from this buffer instead of
   learning from consecutive experiences.  This breaks temporal correlations
   and stabilises learning.

2. **NoisyNets Exploration**: Instead of ε-greedy (random actions with
   probability ε), the network's FC layers have learned noise parameters.
   During training, weights are perturbed: w = μ + σ·ε.  The network
   explores more in unfamiliar states (σ stays large) and less in
   well-known states (gradients shrink σ).  In eval mode, noise is off.

3. **Target Network**: A frozen copy of the Q-network that provides stable
   targets for the Bellman equation.  We periodically copy the online
   network's weights into the target network.

4. **Illegal Move Masking**: Before choosing the best action, we set Q-values
   of illegal moves to -∞.  The agent can only pick valid moves.

5. **Double DQN**: The *online* network picks which action is best in the next
   state, but the *target* network evaluates how good that action is.
   This prevents the overestimation bias of vanilla DQN, where using the
   same network to both pick and evaluate causes a systematic upward bias
   in Q-values (because max of noisy estimates > true max).

6. **N-step Returns**: Instead of learning from single-step transitions
   (r + γ·Q(s')), we accumulate n consecutive rewards:
   R = r₁ + γ·r₂ + γ²·r₃ + γ³·Q(s₃). This propagates reward information
   faster — the agent learns sooner that *setting up* a merge is valuable.

7. **QR-DQN (Quantile Regression)**: Instead of learning E[Q(s,a)], the
   network learns N quantiles of the return distribution.  This captures
   multi-modal outcomes (e.g. "50% chance of reaching 1024, 50% chance
   of collapse") and gives richer gradient signals for rare transitions.

8. **Reward Shaping**: Beyond merge rewards, the agent receives a
   potential-based shaping bonus Φ(s') − Φ(s) that encourages the
   "snake" strategy: keeping the max tile in a corner with tiles
   arranged in monotonically decreasing order.  This doesn't change
   the theoretically optimal policy but makes it dramatically easier
   for the agent to discover good spatial strategies.

9. **Board Symmetry Augmentation**: The 2048 board has 8 symmetries
   (4 rotations × 2 reflections — the *dihedral group D4*).  If moving UP
   on a board is optimal, then moving RIGHT on the 90°-rotated board is
   equally optimal.  During training we apply a random symmetry to each
   sampled transition, effectively giving the agent 8× more diverse
   training data for free — no extra game interaction required.
"""

import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR

from config import Config
from model import DQN, encode_board, encode_boards_batch, encode_boards_batch_fast, encode_boards_gpu, encode_boards_gpu_log2, _get_gpu_log2_table, _LOG2_TABLE


# ── Board Symmetry (D4 group) ────────────────────────────────────────

def _build_symmetry_tables():
    """
    Pre-compute board permutations and action remappings for D4 symmetries.

    The 4×4 board is flattened to 16 elements.  For each of the 8 symmetries
    we store a permutation array: new_flat[i] = old_flat[perm[i]].

    Actions (UP=0, RIGHT=1, DOWN=2, LEFT=3) are remapped to match.

    The 8 symmetries are:
        0: identity
        1: 90° CCW rotation
        2: 180° rotation
        3: 270° CCW rotation
        4: horizontal flip (left↔right)
        5: horizontal flip + 90° CCW  (= transpose)
        6: horizontal flip + 180°     (= vertical flip)
        7: horizontal flip + 270° CCW (= anti-transpose)
    """
    perms = np.zeros((8, 16), dtype=np.int64)
    act_map = np.zeros((8, 4), dtype=np.int64)
    flip = [0, 3, 2, 1]  # action remap for horizontal flip: LEFT↔RIGHT

    for i in range(4):
        for j in range(4):
            f = i * 4 + j
            perms[0, f] = f                           # identity
            perms[1, f] = j * 4 + (3 - i)             # rot90 CCW
            perms[2, f] = (3 - i) * 4 + (3 - j)       # rot180
            perms[3, f] = (3 - j) * 4 + i             # rot270 CCW
            perms[4, f] = i * 4 + (3 - j)             # flip LR
            perms[5, f] = j * 4 + i                    # flip LR + rot90  (transpose)
            perms[6, f] = (3 - i) * 4 + j             # flip LR + rot180 (flip UD)
            perms[7, f] = (3 - j) * 4 + (3 - i)       # flip LR + rot270

    for a in range(4):
        act_map[0, a] = a
        act_map[1, a] = (a - 1) % 4
        act_map[2, a] = (a + 2) % 4
        act_map[3, a] = (a + 1) % 4
        act_map[4, a] = flip[a]
        act_map[5, a] = (flip[a] - 1) % 4
        act_map[6, a] = (flip[a] + 2) % 4
        act_map[7, a] = (flip[a] + 1) % 4

    return perms, act_map


_SYMMETRY_PERMS, _SYMMETRY_ACTIONS = _build_symmetry_tables()


def _augment_symmetry(
    states: np.ndarray,
    next_states: np.ndarray,
    actions: np.ndarray,
    next_legal_masks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply a random D4 symmetry to each sample in the batch (vectorized).

    Parameters
    ----------
    states           : (batch, 4, 4) int64    — raw board states
    next_states      : (batch, 4, 4) int64    — raw next-board states
    actions          : (batch,)      int64    — action indices
    next_legal_masks : (batch, 4)    float32  — 1.0 if action is legal in next_state

    Returns
    -------
    Augmented copies of (states, next_states, actions, next_legal_masks).
    """
    batch_size = states.shape[0]

    # Pick a random symmetry (0–7) for each sample
    sym_ids = np.random.randint(0, 8, size=batch_size)

    # Flatten boards to (batch, 16) for permutation indexing
    flat_s = states.reshape(batch_size, 16)
    flat_ns = next_states.reshape(batch_size, 16)

    # Look up per-sample permutations: (batch, 16)
    perms = _SYMMETRY_PERMS[sym_ids]

    # Apply permutations via advanced indexing (fully vectorized)
    batch_idx = np.arange(batch_size)[:, None]
    aug_s = flat_s[batch_idx, perms].reshape(batch_size, 4, 4)
    aug_ns = flat_ns[batch_idx, perms].reshape(batch_size, 4, 4)

    # Remap actions to match the transformed boards
    aug_a = _SYMMETRY_ACTIONS[sym_ids, actions]

    # Remap legal action masks: if old action a was legal, then new action
    # _SYMMETRY_ACTIONS[sym, a] should be legal in the transformed board.
    action_perms = _SYMMETRY_ACTIONS[sym_ids]  # (batch, 4)
    aug_mask = np.zeros_like(next_legal_masks)
    aug_mask[batch_idx, action_perms] = next_legal_masks

    return aug_s, aug_ns, aug_a, aug_mask


# ── Board Quality Potential (for Reward Shaping) ─────────────────────

# Lookup table: tile value → log₂  (avoids np.log2 per call).
# Index 0 → 0.0, 2 → 1.0, 4 → 2.0, …, 32768 → 15.0
_LOG2_LUT = np.zeros(32769, dtype=np.float64)
for _v in range(1, 16):
    _LOG2_LUT[1 << _v] = float(_v)


def board_quality(board: np.ndarray, cfg) -> float:
    """
    Board quality potential Φ(board) for reward shaping.

    Combines three metrics that encourage the top-row strategy:

    1. **Top-row ordering** — the top row should be monotonically
       non-decreasing from left to right so that the largest tile
       sits at the top-right corner [0,3].  Penalises adjacent
       pairs (skipping empties) that violate this.  Score ≤ 0.

    2. **Corner max** — is the largest tile at [0,3] (top-right)?
       Bonus = +log₂(max) when it is; penalty = −log₂(max) when
       max ≥ 128 and it is not.

    3. **Top-row dominance** — the top row should hold the board's
       highest tiles.  Penalises every tile below row 0 whose
       log₂ value exceeds the smallest *significant* tile (≥ 8) in
       row 0.  Ignores freshly spawned 2s/4s to avoid reward noise.

    Returns Φ = w_order·order + w_corner·corner + w_dom·dominance.
    """
    # Log₂ via lookup table (zero-alloc for the board itself)
    log_board = _LOG2_LUT[board]

    # ── Top-row ordering ─────────────────────────────────────
    # Non-decreasing L→R: [0,0] ≤ [0,1] ≤ [0,2] ≤ [0,3].
    # Walk non-zero tiles left to right; penalise any decrease.
    t0, t1, t2, t3 = log_board[0, 0], log_board[0, 1], log_board[0, 2], log_board[0, 3]
    order = 0.0
    prev = 0.0
    for v in (t0, t1, t2, t3):
        if v > 0.0:
            if prev > v:
                order -= (prev - v)
            prev = v

    # ── Corner max at [0,3] ──────────────────────────────────
    # Penalty uses -(log₂ + 1) so the minimum at 128 is -4.0 pts.
    max_val = board.max()
    log_max = _LOG2_LUT[max_val]
    if board[0, 3] == max_val and max_val > 0:
        corner = log_max                          # positive reward
    elif max_val >= 128:
        corner = -(log_max + 1.0)                 # -4.0 at 128, -4.5 at 256, …
    else:
        corner = 0.0                              # too early to care

    # ── Top-row dominance ────────────────────────────────────
    # Penalise tiles below row 0 that exceed the smallest significant
    # tile in the top row.  Only tiles ≥ 8 (log₂ ≥ 3) count —
    # freshly spawned 2s/4s are ignored so they don't collapse the
    # threshold and create massive reward noise.
    top = log_board[0, :]
    top_significant = top[top >= 3.0]  # tiles with value ≥ 8
    if len(top_significant) > 0:
        top_threshold = top_significant.min()
        below = log_board[1:, :]
        violations = below[below > top_threshold] - top_threshold
        dominance = -violations.sum() if len(violations) > 0 else 0.0
    else:
        dominance = 0.0  # too early for dominance to matter

    return (cfg.shape_order_weight * order +
            cfg.shape_corner_weight * corner +
            cfg.shape_dominance_weight * dominance)


# ── Batched Board Quality (GPU) ──────────────────────────────────────

def board_quality_batch(boards_log2: torch.Tensor, cfg) -> torch.Tensor:
    """
    GPU-vectorized board quality potential Φ(board) for reward shaping.

    Mirrors board_quality() but operates on (N, 4, 4) log2 boards on GPU,
    returning (N,) float tensor on GPU.

    Parameters
    ----------
    boards_log2 : (N, 4, 4) long tensor on GPU, log2 representation
    cfg         : Config with shape_*_weight attributes
    """
    N = boards_log2.shape[0]
    device = boards_log2.device
    b = boards_log2.float()  # (N, 4, 4) — log2 values as float

    # ── Top-row ordering (non-decreasing L→R, skipping empties) ────
    top = b[:, 0, :]  # (N, 4)
    order = torch.zeros(N, device=device)
    prev = torch.zeros(N, device=device)
    for c in range(4):
        v = top[:, c]  # (N,)
        nonzero = v > 0
        # Where v > 0 and prev > v, penalize
        violation = nonzero & (prev > v)
        order = order - torch.where(violation, prev - v, torch.zeros_like(v))
        # Update prev where v > 0
        prev = torch.where(nonzero, v, prev)

    # ── Corner max at [0,3] ────────────────────────────────────────
    flat = b.reshape(N, 16)
    max_vals, _ = flat.max(dim=1)  # (N,) — log2 of max tile
    corner_vals = b[:, 0, 3]       # (N,) — log2 of tile at [0,3]

    # Positive reward when corner == max and max > 0
    is_corner_max = (corner_vals == max_vals) & (max_vals > 0)
    # Negative penalty when max >= 7 (tile 128) and not at corner
    is_big_not_corner = (~is_corner_max) & (max_vals >= 7)  # log2(128)=7

    corner = torch.where(is_corner_max, max_vals,
             torch.where(is_big_not_corner, -(max_vals + 1.0),
             torch.zeros(N, device=device)))

    # ── Top-row dominance ──────────────────────────────────────────
    # Penalise tiles below row 0 whose log2 exceeds the smallest
    # significant (>= 3, i.e. tile >= 8) tile in the top row.
    top_sig = top.clone()
    top_sig[top_sig < 3.0] = 99.0  # sentinel: insignificant tiles won't be min
    top_threshold, _ = top_sig.min(dim=1)  # (N,)
    # If no significant tiles, threshold = 99 → no violations possible

    below = b[:, 1:, :]  # (N, 3, 4)
    # Violations: tiles below that exceed threshold
    excess = (below - top_threshold.view(N, 1, 1)).clamp(min=0)
    dominance = -excess.sum(dim=(1, 2))  # (N,)

    return (cfg.shape_order_weight * order +
            cfg.shape_corner_weight * corner +
            cfg.shape_dominance_weight * dominance)


# ── Sum Tree (for Prioritized Experience Replay) ─────────────────────

class SumTree:
    """
    Binary tree where each leaf holds a priority and each internal node
    holds the sum of its children.  Supports O(log n) proportional sampling
    and O(log n) priority updates.

    Layout:  tree[0] is the root.  For node at index i:
        left child  = 2*i + 1
        right child = 2*i + 2
        parent      = (i - 1) // 2
    Leaves start at index (capacity - 1).
    """

    def __init__(self, capacity: int):
        # Round up to next power of 2 for a perfect binary tree
        # (required for vectorized batch traversal where all paths have equal depth)
        self.capacity = 1
        while self.capacity < capacity:
            self.capacity <<= 1
        self.tree = np.zeros(2 * self.capacity - 1, dtype=np.float64)

    def update(self, leaf_idx: int, priority: float):
        """Set priority for a leaf and propagate the change up."""
        tree_idx = leaf_idx + self.capacity - 1
        self.tree[tree_idx] = priority
        while tree_idx > 0:
            tree_idx = (tree_idx - 1) // 2
            left = 2 * tree_idx + 1
            right = 2 * tree_idx + 2
            self.tree[tree_idx] = self.tree[left] + self.tree[right]

    def batch_update(self, leaf_indices: np.ndarray, priorities: np.ndarray):
        """Update multiple leaves and propagate changes up level by level.

        Much faster than calling update() in a loop because it uses
        vectorized numpy ops at each tree level (~17 iterations for 500K capacity).
        """
        tree_indices = leaf_indices.astype(np.int64) + self.capacity - 1
        self.tree[tree_indices] = priorities

        # Propagate up level by level
        current = np.unique(tree_indices)
        while True:
            parents = np.unique((current - 1) // 2)
            if len(parents) == 0:
                break
            lefts = 2 * parents + 1
            rights = 2 * parents + 2
            self.tree[parents] = self.tree[lefts] + self.tree[rights]
            if parents[0] == 0:
                break  # reached root
            current = parents

    def batch_sample(self, values: np.ndarray) -> np.ndarray:
        """Sample multiple leaves at once (vectorized tree traversal).

        All queries traverse in lockstep since the tree is complete,
        giving O(log n) iterations with O(batch) numpy ops per level.
        """
        n = len(values)
        indices = np.zeros(n, dtype=np.int64)  # all start at root
        values = values.copy()

        tree_len = len(self.tree)
        while True:
            left = 2 * indices + 1
            if left[0] >= tree_len:
                break  # all reached leaves (complete tree = same depth)
            left_sums = self.tree[left]
            go_left = values <= left_sums
            values = np.where(go_left, values, values - left_sums)
            indices = np.where(go_left, left, left + 1)

        return indices - (self.capacity - 1)

    @property
    def total(self) -> float:
        return self.tree[0]


# ── Prioritized Replay Buffer ────────────────────────────────────────

class ReplayBuffer:
    """
    Prioritized Experience Replay buffer backed by a SumTree.

    Transitions with higher TD error are sampled more frequently.
    Importance sampling weights correct for the non-uniform sampling bias.

    Falls back to near-uniform sampling when all priorities are equal
    (e.g. at the start of training when all new transitions get max priority).
    """

    def __init__(self, capacity: int, board_size: int = 4, alpha: float = 0.6):
        self.capacity = capacity
        self.alpha = alpha  # priority exponent: 0 = uniform, 1 = full prioritisation
        self.pos = 0
        self.size = 0
        self._max_priority = 1.0  # new transitions get this priority

        # Sum tree for O(log n) proportional sampling
        self.tree = SumTree(capacity)

        # Pre-allocated storage — struct-of-arrays layout
        self.states = np.zeros((capacity, board_size, board_size), dtype=np.int64)
        self.next_states = np.zeros((capacity, board_size, board_size), dtype=np.int64)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.next_legal_masks = np.zeros((capacity, 4), dtype=np.float32)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        next_legal_mask: np.ndarray | None = None,
    ):
        i = self.pos
        self.states[i] = state
        self.next_states[i] = next_state
        self.actions[i] = action
        self.rewards[i] = reward
        self.dones[i] = float(done)
        if next_legal_mask is not None:
            self.next_legal_masks[i] = next_legal_mask
        else:
            self.next_legal_masks[i] = 1.0

        # New transitions get max priority so they're sampled at least once
        self.tree.update(i, self._max_priority ** self.alpha)

        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, beta: float = 0.4) -> tuple:
        """
        Sample a batch proportional to priorities, with importance sampling weights.

        Parameters
        ----------
        batch_size : int
        beta       : float — IS exponent (0 = no correction, 1 = full correction)

        Returns
        -------
        states           : (batch, 16, 4, 4)
        actions          : (batch, 1)
        rewards          : (batch, 1)
        next_states      : (batch, 16, 4, 4)
        dones            : (batch, 1)
        next_legal_masks : (batch, 4)
        weights          : (batch, 1) — importance sampling weights
        indices          : np.ndarray  — leaf indices for priority updates
        """
        # Stratified sampling: divide [0, total) into equal segments,
        # pick one random value per segment, then batch-traverse the tree.
        total = self.tree.total
        segment = total / batch_size
        lows = np.arange(batch_size, dtype=np.float64) * segment
        values = lows + np.random.uniform(0, segment, size=batch_size)

        indices = self.tree.batch_sample(values)
        # Clamp to valid range (handles edge case with empty slots)
        np.clip(indices, 0, self.size - 1, out=indices)

        # Look up priorities for IS weight computation
        priorities = self.tree.tree[indices + self.tree.capacity - 1]

        # Importance sampling weights: w_i = (N * P(i))^(-beta) / max(w)
        # P(i) = priority_i / total_priority
        probs = priorities / total
        weights = (self.size * probs) ** (-beta)
        weights /= weights.max()  # normalize so max weight = 1
        weights = torch.from_numpy(weights.astype(np.float32)).unsqueeze(1)

        # Fetch transitions by index (return raw boards — encoding moves to GPU)
        raw_states = self.states[indices].copy()
        raw_next = self.next_states[indices].copy()
        raw_actions = self.actions[indices]
        raw_masks = self.next_legal_masks[indices]

        actions = torch.from_numpy(raw_actions).unsqueeze(1)
        rewards = torch.from_numpy(self.rewards[indices].copy()).unsqueeze(1)
        dones = torch.from_numpy(self.dones[indices].copy()).unsqueeze(1)
        next_legal_masks = torch.from_numpy(raw_masks)

        return raw_states, actions, rewards, raw_next, dones, next_legal_masks, weights, indices

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray):
        """Update priorities for sampled transitions based on TD errors."""
        priorities = (np.abs(td_errors) + 1e-6) ** self.alpha
        self.tree.batch_update(indices, priorities)
        max_p = priorities.max()
        raw_max = max_p ** (1.0 / self.alpha)
        if raw_max > self._max_priority:
            self._max_priority = raw_max

    def __len__(self) -> int:
        return self.size


# ── N-step Accumulator ────────────────────────────────────────────────

class NStepAccumulator:
    """
    Per-environment buffer that accumulates n consecutive transitions
    and computes n-step discounted returns before storing in the replay buffer.

    With n=3:  R = r₀ + γ·r₁ + γ²·r₂, and we store (s₀, a₀, R, s₃, done, mask₃).

    At episode boundaries (done=True), all partially-accumulated transitions
    are flushed with appropriately shortened horizons.

    Each tuple is (state, action, reward, next_state, done, next_legal_mask).
    """

    def __init__(self, n: int, gamma: float):
        self.n = n
        self.gamma = gamma
        self.buffer: list[tuple] = []

    def push(self, state, action, reward, next_state, done, next_legal_mask):
        """
        Add a transition.  Returns a list of (state, action, reward,
        next_state, done, next_legal_mask) tuples ready for the replay buffer.
        """
        self.buffer.append((state, action, reward, next_state, done, next_legal_mask))

        if done:
            # Episode ended — flush everything
            return self._flush()
        elif len(self.buffer) == self.n:
            # Accumulated n steps — emit one n-step transition
            transition = self._make_nstep()
            self.buffer.pop(0)
            return [transition]
        else:
            return []

    def _make_nstep(self):
        """Build an n-step transition from the current buffer contents."""
        s0, a0 = self.buffer[0][0], self.buffer[0][1]
        R = sum(self.buffer[i][2] * (self.gamma ** i) for i in range(len(self.buffer)))
        s_next = self.buffer[-1][3]
        done = self.buffer[-1][4]
        next_legal_mask = self.buffer[-1][5]
        return (s0, a0, R, s_next, done, next_legal_mask)

    def _flush(self):
        """
        Flush all transitions at episode boundary.

        Each entry gets a progressively shorter n-step return:
          - Entry 0: n-step (or however many remain)
          - Entry 1: (n-1)-step
          - Last entry: 1-step
        All have done=True because the episode ended.
        """
        ready = []
        # Terminal state has no legal actions (game over)
        terminal_mask = self.buffer[-1][5]
        for start in range(len(self.buffer)):
            s0, a0 = self.buffer[start][0], self.buffer[start][1]
            R = sum(
                self.buffer[i][2] * (self.gamma ** (i - start))
                for i in range(start, len(self.buffer))
            )
            s_next = self.buffer[-1][3]
            ready.append((s0, a0, R, s_next, True, terminal_mask))

        self.buffer.clear()
        return ready


# ── Quantile Huber Loss (QR-DQN) ─────────────────────────────────────

def quantile_huber_loss(
    predicted: torch.Tensor,     # (batch, N) — predicted quantiles
    target: torch.Tensor,        # (batch, N) — target quantiles
    taus: torch.Tensor,          # (N,) — quantile midpoints
    kappa: float = 1.0,          # Huber threshold
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Quantile regression Huber loss (Dabney et al., 2018).

    Each predicted quantile is compared against every target quantile
    with asymmetric weighting: |τ − 𝟙(δ < 0)|.  This ensures the i-th
    quantile learns to predict the τᵢ-th percentile of the distribution.

    Parameters
    ----------
    predicted : (batch, N) predicted quantile values from online net
    target    : (batch, N) target quantile values from Bellman backup
    taus      : (N,) quantile midpoints  τ̂ᵢ = (2i+1)/(2N)
    kappa     : Huber threshold (1.0 = smooth L1)

    Returns
    -------
    loss      : (batch,) per-sample quantile Huber loss
    td_errors : (batch,) mean absolute quantile error (for PER priorities)
    """
    # Pairwise differences: (batch, N_pred, N_target)
    # predicted[:, :, None] broadcasts to (batch, N, 1)
    # target[:, None, :]    broadcasts to (batch, 1, N)
    delta = target[:, None, :] - predicted[:, :, None]  # (batch, N, N)

    # Huber loss element-wise
    abs_delta = delta.abs()
    huber = torch.where(
        abs_delta <= kappa,
        0.5 * delta ** 2,
        kappa * (abs_delta - 0.5 * kappa),
    )

    # Asymmetric weighting: |τ − 𝟙(δ < 0)|
    # taus: (N,) → (1, N, 1) to broadcast with (batch, N_pred, N_target)
    tau_weights = (taus[None, :, None] - (delta < 0).float()).abs()

    # Weighted Huber, normalized by kappa
    weighted_huber = tau_weights * huber / kappa

    # Mean over target quantiles, then over predicted quantiles → (batch,)
    loss = weighted_huber.mean(dim=2).mean(dim=1)

    # TD error for PER: mean absolute error across all quantile pairs
    td_errors = abs_delta.mean(dim=2).mean(dim=1)

    return loss, td_errors


# ── DQN Agent ─────────────────────────────────────────────────────────

class DQNAgent:
    """
    The agent that learns to play 2048 via Double Deep Q-Learning.

    Workflow each env step:
        1. select_action(board, legal_actions)  — pick a move
        2. store(...)                           — save transition to buffer
        3. maybe_train()                        — periodically run one SGD step
    """

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()

        # ── Device selection ─────────────────────────────────────
        # "auto" picks the best accelerator; "cpu" is often faster for
        # small models because MPS/CUDA have per-kernel launch overhead
        # that dominates when the actual computation is tiny.
        if self.cfg.device == "auto":
            if torch.backends.mps.is_available():
                self.device = torch.device("mps")
            elif torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(self.cfg.device)
        print(f"Using device: {self.device}")

        # ── Networks ─────────────────────────────────────────────
        self.online_net = DQN(self.cfg).to(self.device)
        self.target_net = DQN(self.cfg).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        if self.cfg.use_noisy_nets:
            # NoisyNets: target net must be in train() mode so noise is
            # active during target Q-value computation (per the paper).
            self.target_net.train()
        else:
            self.target_net.eval()  # target net is never trained directly

        # ── Optimiser & loss ─────────────────────────────────────
        self.optimizer = torch.optim.Adam(
            self.online_net.parameters(), lr=self.cfg.learning_rate
        )
        # ── Learning rate scheduler ──────────────────────────────
        # Five schedule types (set via cfg.lr_schedule):
        #
        # "cosine_restart" — CosineAnnealingWarmRestarts.
        #   LR oscillates between learning_rate and lr_end.
        #   Each cycle is T_mult× longer. Restarts escape local minima.
        #   Cycle 1 peaks at learning_rate; cycle 2+ capped at lr_restart_peak.
        #
        # "piecewise" — Linear interpolation between (step, lr) waypoints.
        #   Smooth ramps between hold phases. No abrupt drops.
        #
        # "polynomial" — LR = lr_end + (lr_start - lr_end) × (1 - t/T)^power
        #   power=1 → linear, power=3 → cubic concave.
        #
        # "cosine" — Half-cosine from lr_start → lr_end over T steps.
        #   S-curve: holds high longer, then drops, then lingers near floor.
        #
        # "exponential" — LR = lr_end + (lr_start - lr_end) × exp(-k × t/T)
        #   k controls steepness: 3=gentle, 5=moderate, 7=aggressive.
        #
        # cosine/polynomial/exponential clamp at lr_end once t ≥ T.
        lr_start = self.cfg.learning_rate
        lr_end = self.cfg.lr_end
        T = self.cfg.lr_total_steps

        if self.cfg.lr_schedule == "cosine_restart":
            T0 = self.cfg.lr_T0
            T_mult = self.cfg.lr_T_mult
            peak_ratio = self.cfg.lr_restart_peak / lr_start  # restart peak as fraction of base LR
            eta_min_ratio = lr_end / lr_start  # floor as fraction of base LR

            def _cosine_restart_lambda(step, _T0=T0, _Tm=T_mult, _p=peak_ratio, _r=eta_min_ratio):
                # Find which cycle we're in and progress within it
                t_cur = step
                cycle = 0
                t_i = _T0
                while t_cur >= t_i:
                    t_cur -= t_i
                    cycle += 1
                    t_i = _T0 * (_Tm ** cycle)
                # Cycle 0 peaks at full learning_rate (1.0); cycle 1+ peaks at lr_restart_peak
                peak = 1.0 if cycle == 0 else _p
                # Cosine annealing within cycle
                cos_val = math.cos(math.pi * t_cur / t_i)
                return _r + 0.5 * (peak - _r) * (1.0 + cos_val)

            self.scheduler = LambdaLR(self.optimizer, lr_lambda=_cosine_restart_lambda)

        elif self.cfg.lr_schedule == "piecewise":
            # Build sorted milestone list and pre-compute for the lambda
            milestones = sorted(self.cfg.lr_milestones, key=lambda m: m[0])
            # Normalise LRs to multipliers (LambdaLR multiplies base LR)
            ms = tuple((s, lr / lr_start) for s, lr in milestones)

            def _piecewise_lambda(step, _ms=ms):
                if step <= _ms[0][0]:
                    return _ms[0][1]
                if step >= _ms[-1][0]:
                    return _ms[-1][1]
                for i in range(len(_ms) - 1):
                    s0, lr0 = _ms[i]
                    s1, lr1 = _ms[i + 1]
                    if s0 <= step <= s1:
                        t = (step - s0) / (s1 - s0) if s1 != s0 else 1.0
                        return lr0 + (lr1 - lr0) * t
                return _ms[-1][1]

            self.scheduler = LambdaLR(self.optimizer, lr_lambda=_piecewise_lambda)

        elif self.cfg.lr_schedule == "cosine":
            # Half-cosine from lr_start → lr_end over T steps, then clamp.
            self.scheduler = LambdaLR(
                self.optimizer,
                lr_lambda=lambda step, _T=T, _r=lr_end / lr_start, _s=1 - lr_end / lr_start: (
                    _r + 0.5 * _s * (1 + math.cos(math.pi * min(step, _T) / _T))
                ),
            )

        elif self.cfg.lr_schedule == "exponential":
            k = self.cfg.lr_exp_k
            self.scheduler = LambdaLR(
                self.optimizer,
                lr_lambda=lambda step, _k=k, _T=T, _r=lr_end / lr_start, _s=1 - lr_end / lr_start: (
                    _r + _s * math.exp(-_k * min(step, _T) / _T)
                ),
            )
        else:  # "polynomial" (default fallback)
            power = self.cfg.lr_power
            self.scheduler = LambdaLR(
                self.optimizer,
                lr_lambda=lambda step, _p=power, _T=T, _r=lr_end / lr_start, _s=1 - lr_end / lr_start: (
                    _r + _s * max(0.0, 1 - step / _T) ** _p
                ),
            )

        # ── Automatic Mixed Precision (AMP) ───────────────────────
        # FP16 forward passes cut compute ~30-40% on CUDA GPUs.
        # GradScaler prevents underflow in FP16 gradients.
        self.device_type = self.device.type  # "cuda", "mps", or "cpu"
        self.use_amp = self.device_type == "cuda"
        self.scaler = torch.amp.GradScaler(self.device_type) if self.use_amp else None
        if self.use_amp:
            print("  AMP enabled (FP16 forward passes + GradScaler)")

        # ── Replay buffer (prioritized) ───────────────────────────
        self.replay_buffer = ReplayBuffer(
            self.cfg.replay_buffer_size, self.cfg.board_size,
            alpha=self.cfg.per_alpha,
        )

        # ── N-step accumulators (one per parallel environment) ───
        self.nstep_accumulators = [
            NStepAccumulator(self.cfg.n_step_returns, self.cfg.gamma)
            for _ in range(self.cfg.num_envs)
        ]

        # ── Counters ─────────────────────────────────────────────
        self.total_steps = 0       # env steps taken so far
        self.train_steps = 0       # number of SGD updates done
        self._last_loss_tensor = None  # detached loss tensor (avoids GPU sync)

        # ── Afterstate lookup tables (GPU) ───────────────────────
        # Used by train_step() to compute afterstates from stored
        # (state, action) pairs, and by select_action() for CPU inference.
        if getattr(self.cfg, "use_afterstate", False):
            from gpu_game import _SLIDE_TABLE_NP, _SCORE_TABLE_NP
            self.slide_table = torch.from_numpy(_SLIDE_TABLE_NP).to(self.device)
            self.score_table = torch.from_numpy(_SCORE_TABLE_NP).to(self.device)

        # ── Φ cache (avoids recomputing board_quality on the same board) ──
        # _phi_cache[env_id] stores Φ(next_state) from the previous store()
        # call so we can reuse it as Φ(state) on the next call.
        self._phi_cache: dict[int, float | None] = {i: None for i in range(self.cfg.num_envs)}


    # ── Exploration schedule ─────────────────────────────────────

    @property
    def epsilon(self) -> float:
        """Current ε value.  Returns 0.0 when NoisyNets handles exploration."""
        if self.cfg.use_noisy_nets:
            return 0.0
        progress = min(1.0, self.total_steps / self.cfg.epsilon_decay_steps)
        return self.cfg.epsilon_start + progress * (
            self.cfg.epsilon_end - self.cfg.epsilon_start
        )

    @property
    def per_beta(self) -> float:
        """Current PER importance-sampling exponent (anneals toward 1.0)."""
        progress = min(1.0, self.total_steps / self.cfg.per_beta_steps)
        return self.cfg.per_beta_start + progress * (1.0 - self.cfg.per_beta_start)

    @property
    def current_lr(self) -> float:
        """Current learning rate (for logging)."""
        return self.optimizer.param_groups[0]["lr"]

    @property
    def last_loss(self) -> float:
        """Read loss value — triggers GPU sync only when called."""
        if self._last_loss_tensor is not None:
            return self._last_loss_tensor.item()
        return 0.0

    # ── Action selection ─────────────────────────────────────────

    def select_action(self, board: np.ndarray, legal_actions: list[int]) -> int:
        """
        Choose an action with illegal-move masking.

        Used by play.py/replay.py for inference (eval mode, no noise).
        DOWN is always blocked unless it's the only legal move.
        UP/RIGHT get a constant Q-value bonus.

        In afterstate mode: computes all 4 afterstates via the CPU game
        engine, evaluates V(afterstate) for each, picks the best.
        """
        # Always filter out DOWN unless it's the only legal move
        no_down = [a for a in legal_actions if a != 2]
        pool = no_down if no_down else legal_actions

        if random.random() < self.epsilon:
            weights = [3.0 if a in (0, 1) else 1.0 for a in pool]
            return random.choices(pool, weights=weights, k=1)[0]

        bias_strength = self.cfg.move_bias_strength

        if getattr(self.cfg, "use_afterstate", False):
            # ── Afterstate mode: evaluate V(afterstate) for each action ──
            from game import Game2048

            afterstate_boards = []
            valid_actions = []
            for a in pool:
                afterstate, _score = Game2048._move(board, a)
                if not np.array_equal(afterstate, board):
                    afterstate_boards.append(afterstate)
                    valid_actions.append(a)

            if not afterstate_boards:
                return pool[0]

            # Batch encode and forward
            states_t = encode_boards_batch_fast(
                np.array(afterstate_boards), self.cfg.num_channels
            ).to(self.device)

            self.online_net.eval()
            with torch.no_grad():
                raw_v = self.online_net(states_t)  # (n_legal, N_q) or (n_legal, 1)
                if raw_v.dim() == 2 and raw_v.shape[1] > 1:
                    values = raw_v.mean(dim=1)  # QR-DQN: mean → (n_legal,)
                else:
                    values = raw_v.squeeze(1)   # (n_legal,)
            self.online_net.train()

            # Apply directional bias
            for i, a in enumerate(valid_actions):
                if bias_strength > 0 and a in (0, 1):
                    values[i] += bias_strength

            return valid_actions[int(values.argmax().item())]

        else:
            # ── Dueling Q-network mode ───────────────────────────────
            state_t = encode_board(board, self.cfg.num_channels)
            state_t = state_t.unsqueeze(0).to(self.device)

            self.online_net.eval()
            with torch.no_grad():
                raw_q = self.online_net(state_t)
                if raw_q.dim() == 3:
                    q_values = raw_q.mean(dim=2).squeeze(0)  # (4,)
                else:
                    q_values = raw_q.squeeze(0)  # (4,)
            self.online_net.train()

            mask = torch.full((4,), float("-inf"), device=self.device)
            for a in legal_actions:
                mask[a] = 0.0
            if len(legal_actions) > 1 and 2 in legal_actions:
                mask[2] -= 1e6
            if bias_strength > 0:
                mask[0] += bias_strength
                mask[1] += bias_strength
            q_values = q_values + mask

            return int(q_values.argmax().item())

    def select_actions_batch(
        self,
        boards: list[np.ndarray],
        legal_actions_list: list[list[int]],
    ) -> list[int]:
        """
        Choose actions for multiple boards simultaneously.

        DOWN is always blocked unless it's the only legal move.
        UP/RIGHT get a constant Q-value bonus throughout the entire game.
        Boards where ε-greedy triggers exploration get a weighted random
        legal action favoring up/right.
        """
        n = len(boards)
        actions = [0] * n
        exploit_indices = []
        bias_strength = self.cfg.move_bias_strength

        for i in range(n):
            if random.random() < self.epsilon:
                legal = legal_actions_list[i]
                # Always filter out DOWN unless it's the only legal move
                no_down = [a for a in legal if a != 2]
                pool = no_down if no_down else legal
                # Weighted random: up/right favored, left neutral
                weights = [3.0 if a in (0, 1) else 1.0 for a in pool]
                actions[i] = random.choices(pool, weights=weights, k=1)[0]
            else:
                exploit_indices.append(i)

        if exploit_indices:
            # Batch encode all exploitation boards in one NumPy call
            exploit_boards = np.array([boards[i] for i in exploit_indices])
            states_t = encode_boards_batch_fast(exploit_boards, self.cfg.num_channels)
            states_t = states_t.to(self.device)

            self.online_net.eval()
            with torch.no_grad():
                raw_q = self.online_net(states_t)
                # QR-DQN: (N_exploit, 4, N) → mean over quantiles → (N_exploit, 4)
                if raw_q.dim() == 3:
                    q_batch = raw_q.mean(dim=2)
                else:
                    q_batch = raw_q  # (N_exploit, 4)
            self.online_net.train()

            # Build mask for ALL exploit boards at once on CPU, send once
            n_exploit = len(exploit_indices)
            mask = np.full((n_exploit, 4), float("-inf"), dtype=np.float32)
            for j, idx in enumerate(exploit_indices):
                for a in legal_actions_list[idx]:
                    mask[j, a] = 0.0

            # Always block DOWN unless it's the only legal move.
            # Constant UP/RIGHT bonus throughout the game.
            for j, idx in enumerate(exploit_indices):
                legal = legal_actions_list[idx]
                if len(legal) > 1 and 2 in legal:
                    mask[j, 2] -= 1e6                # block DOWN
                if bias_strength > 0:
                    mask[j, 0] += bias_strength      # up    — favored
                    mask[j, 1] += bias_strength      # right — favored

            mask_t = torch.from_numpy(mask).to(self.device)

            # Single vectorized argmax — ONE MPS sync via .cpu()
            best = (q_batch + mask_t).argmax(dim=1).cpu().numpy()
            for j, idx in enumerate(exploit_indices):
                actions[idx] = int(best[j])

        return actions

    # ── GPU Action Selection ─────────────────────────────────────

    def select_actions_gpu(
        self,
        boards_log2: torch.Tensor,
        legal_masks: torch.Tensor,
        all_afterstates: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Choose actions for all envs entirely on GPU.

        With afterstate mode: evaluates V(afterstate) for all 4 actions per env.
        With NoisyNets: noisy weights provide exploration.
        Without NoisyNets: ε-greedy on top.

        Parameters
        ----------
        boards_log2     : (N, 4, 4) long tensor on GPU, log2 representation
        legal_masks     : (N, 4) float tensor on GPU, 1.0 if action is legal
        all_afterstates : (N, 4, 4, 4) long tensor on GPU, optional
                          Pre-computed afterstates from _move_all_directions.
                          Only used in afterstate mode; computed on-the-fly if None.

        Returns
        -------
        actions : (N,) long tensor on GPU
        """
        N = boards_log2.shape[0]
        device = boards_log2.device
        bias_strength = self.cfg.move_bias_strength
        has_non_down = (legal_masks[:, 0] + legal_masks[:, 1] + legal_masks[:, 3]) > 0

        # ── Build the action mask (shared across all modes) ───────
        q_mask = torch.where(
            legal_masks > 0,
            torch.zeros(N, 4, device=device),
            torch.full((N, 4), float("-inf"), device=device),
        )
        if bias_strength > 0:
            q_mask[:, 0] = q_mask[:, 0] + bias_strength
            q_mask[:, 1] = q_mask[:, 1] + bias_strength
        down_blockable = has_non_down & (legal_masks[:, 2] > 0)
        q_mask[:, 2] = torch.where(down_blockable, q_mask[:, 2] - 1e6, q_mask[:, 2])

        if getattr(self.cfg, "use_afterstate", False):
            # ── Afterstate mode: evaluate V(afterstate) for each action ──
            if all_afterstates is None:
                from gpu_game import compute_afterstates
                all_afterstates, _ = compute_afterstates(
                    boards_log2, self.slide_table, self.score_table
                )

            if self.cfg.use_noisy_nets:
                self.online_net.reset_noise()

            # Reshape (N, 4, 4, 4) → (N*4, 4, 4), encode, forward
            flat_afterstates = all_afterstates.reshape(N * 4, 4, 4)
            flat_encoded = encode_boards_gpu_log2(flat_afterstates, self.cfg.num_channels)

            with torch.no_grad(), torch.amp.autocast(self.device_type, enabled=self.use_amp):
                raw_v = self.online_net(flat_encoded)  # (N*4, N_q) or (N*4, 1)
                if raw_v.dim() == 2 and raw_v.shape[1] > 1:
                    values = raw_v.mean(dim=1)  # QR-DQN → (N*4,)
                else:
                    values = raw_v.squeeze(1)   # (N*4,)
                values = values.reshape(N, 4)   # (N, 4)

            if not self.cfg.use_noisy_nets:
                # ε-greedy layer on top
                eps = self.epsilon
                rand = torch.rand(N, device=device)
                explore_mask = rand < eps

                explore_weights = legal_masks.clone()
                explore_weights[:, 2] = torch.where(
                    has_non_down, torch.zeros(N, device=device), explore_weights[:, 2]
                )
                explore_weights[:, 0] *= 3.0
                explore_weights[:, 1] *= 3.0
                explore_weights = explore_weights.clamp(min=0)
                row_sums = explore_weights.sum(dim=1, keepdim=True).clamp(min=1e-8)
                explore_weights = explore_weights / row_sums
                explore_actions = torch.multinomial(explore_weights, 1).squeeze(1)

                exploit_actions = (values + q_mask).argmax(dim=1)
                return torch.where(explore_mask, explore_actions, exploit_actions)

            actions = (values + q_mask).argmax(dim=1)
            return actions

        elif self.cfg.use_noisy_nets:
            # ── NoisyNets Q-network: noisy Q-values ARE the exploration ──
            self.online_net.reset_noise()

            encoded = encode_boards_gpu_log2(boards_log2, self.cfg.num_channels)
            with torch.no_grad(), torch.amp.autocast(self.device_type, enabled=self.use_amp):
                raw_q = self.online_net(encoded)
                if raw_q.dim() == 3:
                    q_values = raw_q.mean(dim=2)
                else:
                    q_values = raw_q

            actions = (q_values + q_mask).argmax(dim=1)
            return actions

        else:
            # ── Original ε-greedy exploration ─────────────────────────
            eps = self.epsilon
            rand = torch.rand(N, device=device)
            explore_mask = rand < eps

            explore_weights = legal_masks.clone()
            explore_weights[:, 2] = torch.where(
                has_non_down, torch.zeros(N, device=device), explore_weights[:, 2]
            )
            explore_weights[:, 0] *= 3.0
            explore_weights[:, 1] *= 3.0
            explore_weights = explore_weights.clamp(min=0)
            row_sums = explore_weights.sum(dim=1, keepdim=True).clamp(min=1e-8)
            explore_weights = explore_weights / row_sums
            explore_actions = torch.multinomial(explore_weights, 1).squeeze(1)

            if explore_mask.all():
                return explore_actions

            encoded = encode_boards_gpu_log2(boards_log2, self.cfg.num_channels)
            self.online_net.eval()
            with torch.no_grad():
                raw_q = self.online_net(encoded)
                if raw_q.dim() == 3:
                    q_values = raw_q.mean(dim=2)
                else:
                    q_values = raw_q
            self.online_net.train()

            exploit_actions = (q_values + q_mask).argmax(dim=1)
            actions = torch.where(explore_mask, explore_actions, exploit_actions)
            return actions

    # ── Storing transitions ──────────────────────────────────────

    def store(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        env_id: int = 0,
        next_legal_actions: list[int] | None = None,
    ):
        """Add a transition through the n-step accumulator, then to replay buffer."""
        # Merge reward: double-log compression so the largest merge (~3.6)
        # never outweighs shaping or corner penalties (~4+).
        scaled_reward = math.log2(math.log2(reward + 1) + 1) if reward > 0 else 0.0

        # Bonus for merging on UP (action=0) — encourages consolidating upward
        if action == 0 and reward > 0:
            scaled_reward += self.cfg.merge_up_bonus

        # Potential-based reward shaping: Φ(s') − Φ(s)
        # Reuse cached Φ(next_state) from the previous step as Φ(state).
        phi_s = self._phi_cache.get(env_id)
        if phi_s is None:
            phi_s = board_quality(state, self.cfg)
        phi_ns = board_quality(next_state, self.cfg)
        self._phi_cache[env_id] = None if done else phi_ns
        scaled_reward += phi_ns - phi_s

        # Build legal action mask for the next state (4-element float array)
        next_legal_mask = np.zeros(4, dtype=np.float32)
        if next_legal_actions:
            for a in next_legal_actions:
                next_legal_mask[a] = 1.0

        # Convert raw boards to log2 for replay buffer (consistent with store_batch)
        log2_state = _LOG2_TABLE[state]
        log2_next = _LOG2_TABLE[next_state]

        # N-step accumulator computes discounted returns over n steps
        transitions = self.nstep_accumulators[env_id].push(
            log2_state, action, scaled_reward, log2_next, done, next_legal_mask
        )

        for s, a, r, ns, d, mask in transitions:
            self.replay_buffer.push(s, a, r, ns, d, mask)

        self.total_steps += 1

    def store_batch(
        self,
        states: np.ndarray,       # (N, 4, 4) int64, log2 representation
        actions: np.ndarray,      # (N,) int64
        rewards: np.ndarray,      # (N,) int64, raw merge scores
        next_states: np.ndarray,  # (N, 4, 4) int64, log2 representation
        dones: np.ndarray,        # (N,) bool
        phi_s: np.ndarray,        # (N,) float, board_quality of state
        phi_ns: np.ndarray,       # (N,) float, board_quality of next_state
        legal_masks: np.ndarray,  # (N, 4) float, legal actions in next_state
    ):
        """
        Store transitions from all parallel envs in one call.

        Boards are stored in log2 representation directly (no raw conversion).
        Rewards are vectorized: double-log compression + UP merge bonus + shaping.
        """
        N = states.shape[0]

        # ── Vectorized reward scaling (replaces per-env Python loop) ──
        rewards_f = rewards.astype(np.float64)
        positive = rewards_f > 0
        scaled_rewards = np.where(
            positive, np.log2(np.log2(rewards_f + 1) + 1), 0.0
        )
        # UP merge bonus: action==0 AND reward > 0
        scaled_rewards[(actions == 0) & positive] += self.cfg.merge_up_bonus
        # Potential-based reward shaping: Φ(s') − Φ(s)
        scaled_rewards += phi_ns.astype(np.float64) - phi_s.astype(np.float64)

        # ── N-step accumulation (per-env state, must loop) ────────────
        for i in range(N):
            transitions = self.nstep_accumulators[i].push(
                states[i], int(actions[i]), float(scaled_rewards[i]),
                next_states[i], bool(dones[i]), legal_masks[i],
            )
            for s, a, r, ns, d, m in transitions:
                self.replay_buffer.push(s, a, r, ns, d, m)

            self.total_steps += 1

    # ── Training step ────────────────────────────────────────────

    def train_step(self):
        """
        Run one gradient-descent step on a random mini-batch.

        Uses **Double DQN** with **Prioritized Experience Replay**.

        With afterstate mode: learns V(afterstate) instead of Q(s, a).
            - Computes afterstate from stored (state, action) using GPU lookup tables.
            - Target: best V(afterstate(next_state, a')) across legal actions.
        With QR-DQN: learns return distribution via quantile regression.
        With NoisyNets: resets noise before each forward pass.

        The γⁿ (instead of γ) accounts for n-step returns — the replay buffer
        stores n-step discounted rewards, so the bootstrap needs to be
        discounted by n steps, not 1.
        """
        beta = self.per_beta
        (raw_states, actions, rewards, raw_next, dones,
         next_legal_masks, is_weights, sample_indices) = (
            self.replay_buffer.sample(self.cfg.batch_size, beta=beta)
        )

        # Move rest of batch to device
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        dones = dones.to(self.device)
        next_legal_masks = next_legal_masks.to(self.device)
        is_weights = is_weights.to(self.device)

        # Reset noise for fresh stochasticity (NoisyNets)
        if self.cfg.use_noisy_nets:
            self.online_net.reset_noise()
            self.target_net.reset_noise()

        use_qr = self.cfg.use_qr_dqn and self.online_net.num_quantiles > 1

        if getattr(self.cfg, "use_afterstate", False):
            # ══════════════════════════════════════════════════════
            # AFTERSTATE VALUE LEARNING
            # ══════════════════════════════════════════════════════
            from gpu_game import compute_afterstates

            # Boards are already in log2 representation in the replay buffer
            states_log2 = torch.from_numpy(raw_states).long().to(self.device)
            next_log2 = torch.from_numpy(raw_next).long().to(self.device)
            batch_size = states_log2.shape[0]

            # ── Current afterstate: afterstate(state, action) ─────
            # Compute all 4 afterstates and index by the stored action
            all_cur_afterstates, _ = compute_afterstates(
                states_log2, self.slide_table, self.score_table
            )  # (batch, 4, 4, 4)
            act_idx_4d = actions.view(-1, 1, 1, 1).expand(-1, 1, 4, 4)
            current_afterstates = all_cur_afterstates.gather(1, act_idx_4d).squeeze(1)  # (batch, 4, 4)

            # Encode and forward through online net
            cur_encoded = encode_boards_gpu_log2(current_afterstates, self.cfg.num_channels)
            with torch.amp.autocast(self.device_type, enabled=self.use_amp):
                cur_values = self.online_net(cur_encoded)  # (batch, N_q) or (batch, 1)

            # ── Next afterstates: all 4 afterstates of next_state ─
            all_next_afterstates, _ = compute_afterstates(
                next_log2, self.slide_table, self.score_table
            )  # (batch, 4, 4, 4)

            # Encode all 4×batch afterstates for batched forward pass
            flat_next = all_next_afterstates.reshape(batch_size * 4, 4, 4)
            flat_encoded = encode_boards_gpu_log2(flat_next, self.cfg.num_channels)

            # Illegal-move mask
            illegal_mask = (1.0 - next_legal_masks) * float("-inf")
            illegal_mask = torch.nan_to_num(illegal_mask, nan=0.0)

            gamma_n = self.cfg.gamma ** self.cfg.n_step_returns

            if use_qr:
                # ── Afterstate + QR-DQN ───────────────────────────
                N_q = self.online_net.num_quantiles
                current_quantiles = cur_values  # (batch, N_q)

                with torch.no_grad(), torch.amp.autocast(self.device_type, enabled=self.use_amp):
                    # Online net picks best action (Double DQN)
                    next_v_online = self.online_net(flat_encoded)  # (batch*4, N_q)
                    next_v_mean = next_v_online.mean(dim=1)        # (batch*4,)
                    next_v_mean = next_v_mean.reshape(batch_size, 4)  # (batch, 4)
                    best_actions = (next_v_mean + illegal_mask).argmax(dim=1)  # (batch,)

                    # Target net evaluates quantiles for the best action's afterstate
                    best_flat_idx = (torch.arange(batch_size, device=self.device) * 4 + best_actions)
                    best_afterstates = flat_next[best_flat_idx]  # (batch, 4, 4)
                    best_encoded = encode_boards_gpu_log2(best_afterstates, self.cfg.num_channels)
                    target_quantiles = self.target_net(best_encoded)  # (batch, N_q)

                    # Bellman: target = r + γⁿ · target_quantiles · (1 − done)
                    targets = rewards + gamma_n * target_quantiles * (1.0 - dones)

                taus = self.online_net.taus
                per_sample_loss, td_errors = quantile_huber_loss(
                    current_quantiles, targets, taus
                )
                loss = (is_weights.squeeze(1) * per_sample_loss).mean()

            else:
                # ── Afterstate + standard DQN ─────────────────────
                current_value = cur_values  # (batch, 1)

                with torch.no_grad(), torch.amp.autocast(self.device_type, enabled=self.use_amp):
                    next_v_online = self.online_net(flat_encoded)  # (batch*4, 1)
                    next_v_online = next_v_online.reshape(batch_size, 4)  # (batch, 4)
                    best_actions = (next_v_online + illegal_mask).argmax(dim=1)  # (batch,)

                    best_flat_idx = (torch.arange(batch_size, device=self.device) * 4 + best_actions)
                    best_afterstates = flat_next[best_flat_idx]
                    best_encoded = encode_boards_gpu_log2(best_afterstates, self.cfg.num_channels)
                    target_value = self.target_net(best_encoded)  # (batch, 1)

                    targets = rewards + gamma_n * target_value * (1.0 - dones)

                td_errors = (current_value - targets).detach().squeeze(1)
                element_loss = nn.functional.smooth_l1_loss(current_value, targets, reduction="none")
                loss = (is_weights * element_loss).mean()

        elif use_qr:
            # ══════════════════════════════════════════════════════
            # DUELING QR-DQN (no afterstate)
            # ══════════════════════════════════════════════════════
            states = encode_boards_gpu_log2(
                torch.from_numpy(raw_states).long().to(self.device), self.cfg.num_channels
            )
            next_states = encode_boards_gpu_log2(
                torch.from_numpy(raw_next).long().to(self.device), self.cfg.num_channels
            )

            N_q = self.online_net.num_quantiles

            with torch.amp.autocast(self.device_type, enabled=self.use_amp):
                all_q = self.online_net(states)  # (batch, 4, N_q)
            act_idx = actions.unsqueeze(2).expand(-1, 1, N_q)
            current_quantiles = all_q.gather(1, act_idx).squeeze(1)  # (batch, N_q)

            with torch.no_grad(), torch.amp.autocast(self.device_type, enabled=self.use_amp):
                illegal_mask = (1.0 - next_legal_masks) * float("-inf")
                illegal_mask = torch.nan_to_num(illegal_mask, nan=0.0)

                next_q_online = self.online_net(next_states)  # (batch, 4, N_q)
                next_q_mean = next_q_online.mean(dim=2)       # (batch, 4)
                best_actions = (next_q_mean + illegal_mask).argmax(dim=1, keepdim=True)

                next_q_target = self.target_net(next_states)  # (batch, 4, N_q)
                best_act_idx = best_actions.unsqueeze(2).expand(-1, 1, N_q)
                target_quantiles = next_q_target.gather(1, best_act_idx).squeeze(1)

                gamma_n = self.cfg.gamma ** self.cfg.n_step_returns
                targets = rewards + gamma_n * target_quantiles * (1.0 - dones)

            taus = self.online_net.taus
            per_sample_loss, td_errors = quantile_huber_loss(
                current_quantiles, targets, taus
            )
            loss = (is_weights.squeeze(1) * per_sample_loss).mean()

        else:
            # ══════════════════════════════════════════════════════
            # STANDARD DUELING DQN (no afterstate, no QR)
            # ══════════════════════════════════════════════════════
            states = encode_boards_gpu_log2(
                torch.from_numpy(raw_states).long().to(self.device), self.cfg.num_channels
            )
            next_states = encode_boards_gpu_log2(
                torch.from_numpy(raw_next).long().to(self.device), self.cfg.num_channels
            )

            with torch.amp.autocast(self.device_type, enabled=self.use_amp):
                q_values = self.online_net(states).gather(1, actions)  # (batch, 1)

            with torch.no_grad(), torch.amp.autocast(self.device_type, enabled=self.use_amp):
                illegal_mask = (1.0 - next_legal_masks) * float("-inf")
                illegal_mask = torch.nan_to_num(illegal_mask, nan=0.0)

                next_q_online = self.online_net(next_states) + illegal_mask
                best_actions = next_q_online.argmax(dim=1, keepdim=True)

                next_q = self.target_net(next_states).gather(1, best_actions)
                gamma_n = self.cfg.gamma ** self.cfg.n_step_returns
                targets = rewards + gamma_n * next_q * (1.0 - dones)

            td_errors = (q_values - targets).detach().squeeze(1)
            element_loss = nn.functional.smooth_l1_loss(q_values, targets, reduction="none")
            loss = (is_weights * element_loss).mean()

        # ── Backprop (AMP-aware) ─────────────────────────────────
        self.optimizer.zero_grad()
        if self.use_amp:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.online_net.parameters(), self.cfg.max_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(self.online_net.parameters(), self.cfg.max_grad_norm)
            self.optimizer.step()
        self.scheduler.step()  # decay learning rate

        self.train_steps += 1
        self._last_loss_tensor = loss.detach()  # no GPU sync

        # ── Update priorities in replay buffer ────────────────────
        self.replay_buffer.update_priorities(
            sample_indices, td_errors.detach().cpu().numpy()
        )

        # ── Soft target update (Polyak averaging) ─────────────────
        # target = (1 − τ)·target + τ·online — fused lerp_ is faster than
        # separate mul_ + add_ because it dispatches a single GPU kernel.
        tau = self.cfg.tau
        for tp, op in zip(self.target_net.parameters(), self.online_net.parameters()):
            tp.data.lerp_(op.data, tau)

    # ── Save / Load ──────────────────────────────────────────────

    def save(self, path: str):
        """Save a checkpoint (model weights + training state + scheduler + arch config)."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "online_net": self.online_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "total_steps": self.total_steps,
                "train_steps": self.train_steps,
                "arch_config": {
                    "use_noisy_nets": self.cfg.use_noisy_nets,
                    "use_qr_dqn": self.cfg.use_qr_dqn,
                    "num_quantiles": self.cfg.num_quantiles,
                    "noisy_sigma": self.cfg.noisy_sigma,
                    "use_afterstate": getattr(self.cfg, "use_afterstate", False),
                },
                "scaler": self.scaler.state_dict() if self.scaler is not None else None,
            },
            path,
        )

    def load(self, path: str):
        """Load a checkpoint and restore training state."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)

        try:
            self.online_net.load_state_dict(checkpoint["online_net"])
            self.target_net.load_state_dict(checkpoint["target_net"])
        except RuntimeError as e:
            # Architecture mismatch (e.g. old Linear checkpoint vs new NoisyLinear model)
            print(f"  Warning: checkpoint architecture mismatch: {e}")
            print("  Starting with fresh weights (old checkpoint incompatible with new architecture)")
            return

        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.total_steps = checkpoint["total_steps"]
        self.train_steps = checkpoint["train_steps"]

        # Restore scheduler if it was saved (backwards-compatible with old checkpoints)
        if "scheduler" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler"])

        # Restore AMP scaler (backwards-compatible with pre-AMP checkpoints)
        if self.scaler is not None and checkpoint.get("scaler") is not None:
            self.scaler.load_state_dict(checkpoint["scaler"])
