"""
Afterstate TD agent — replay buffer, n-step targets, action selection, training.

The quantity learned
--------------------
2048 moves have two phases: a deterministic slide/merge, then a random tile
spawn. The board between them is the *afterstate* x = x(s, a). The network
learns V(x): the discounted reward still to come after reaching x.

    Acting:      a* = argmax_a  r(s, a) + γ·V(x(s, a)) + prior(a)
    1-step TD:   V(x_t)  ←  max_a [ r(s_{t+1}, a) + γ·V(x(s_{t+1}, a)) ]

where r(s, a) is the reward of the move itself and prior(a) is the
hand-coded rule set (block DOWN, favour UP/RIGHT). The same rules pick the
bootstrap move in the TD target, so the target describes the policy that is
actually played. The reward r_t of the move that *produced* x_t is not part
of V(x_t): the same afterstate can be reached by moves with different
rewards, so it cannot be predicted from x_t alone.

V(x) = net(x) + Φ(x), where Φ is the corner-strategy potential from
rewards.py. Adding a fixed potential to the value is equivalent to
potential-based reward shaping.

With value_target="board_total" the network instead predicts how big the sum of
all tiles will get, and there are no rewards, rules or Φ: see board_total.py.
Everything below is shared by both versions.

Other components: Double DQN (online net picks the bootstrap move, target
net values it), n-step returns, prioritized replay (SumTree), QR-DQN
quantile Huber loss, NoisyNets exploration, Polyak target updates.

Who does what
-------------
The CPU plays the games, stores moves and prepares mini-batches; the GPU only
runs and updates the networks. start_train_step() hands the GPU one update
and returns at once, so the next moves are played while it works;
finish_train_step() waits for it. Moves and replay priorities therefore use
weights that are one update old.

On Apple Silicon the hint-free version learns with MLX when it is installed
(mlx_learner.py): the same update, 2.4× faster. MLX then holds the networks that
learn; online_net, target_net and the optimizer are brought up to date by
sync_networks(), which save() calls.
"""

import math
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn
from numba import njit
from torch.optim.lr_scheduler import LambdaLR

import board_total
import mlx_learner
from config import Config
from fast_game import FastGame2048, expand, unpack
from model import DQN, encode_boards_gpu_log2, resample_noise
from rewards import action_prior, all_action_rewards, board_quality

LOSS_EVERY = 100  # train steps between loss read-outs
GPU_PLAYS_FROM = 64  # parallel games from which MLX picks the moves faster than the CPU


# ── Sum Tree (for Prioritized Experience Replay) ─────────────────────

class SumTree:
    """
    Binary tree where each leaf holds a priority and each internal node
    holds the sum of its children. O(log n) proportional sampling and updates.
    Leaves start at index (capacity - 1); capacity is rounded up to a power
    of two so batched traversal visits the same depth for every query.
    """

    def __init__(self, capacity: int):
        self.capacity = 1
        while self.capacity < capacity:
            self.capacity <<= 1
        self.tree = np.zeros(2 * self.capacity - 1, dtype=np.float64)

    def batch_update(self, leaf_indices: np.ndarray, priorities: np.ndarray):
        """Set many leaves, then recompute their ancestors level by level."""
        tree_indices = leaf_indices.astype(np.int64) + self.capacity - 1
        self.tree[tree_indices] = priorities
        current = np.unique(tree_indices)
        while True:
            parents = np.unique((current - 1) // 2)
            if len(parents) == 0:
                break
            self.tree[parents] = self.tree[2 * parents + 1] + self.tree[2 * parents + 2]
            if parents[0] == 0:
                break
            current = parents

    def batch_sample(self, values: np.ndarray) -> np.ndarray:
        """Leaf index for each cumulative-priority value (vectorized descent)."""
        indices = np.zeros(len(values), dtype=np.int64)
        values = values.copy()
        tree_len = len(self.tree)
        while True:
            left = 2 * indices + 1
            if left[0] >= tree_len:
                break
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
    Prioritized replay of n-step transitions:
    (afterstate x_t, n-step return, bootstrap board s_{t+n}, done).
    Boards are packed into one 64-bit integer each (see fast_game.py).
    """

    def __init__(self, capacity: int, alpha: float = 0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.pos = 0
        self.size = 0
        self._max_priority = 1.0
        self.tree = SumTree(capacity)

        self.afterstates = np.zeros(capacity, dtype=np.uint64)
        self.boot_boards = np.zeros(capacity, dtype=np.uint64)
        self.returns = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)

    def push(self, afterstates, returns, boot_boards, dones):
        """Add a batch of transitions, overwriting the oldest when full."""
        count = len(afterstates)
        if count == 0:
            return
        i = (self.pos + np.arange(count)) % self.capacity
        self.afterstates[i] = afterstates
        self.returns[i] = returns
        self.boot_boards[i] = boot_boards
        self.dones[i] = dones
        # New transitions get max priority so they are sampled at least once
        self.tree.batch_update(i, np.full(count, self._max_priority ** self.alpha))
        self.pos = (self.pos + count) % self.capacity
        self.size = min(self.size + count, self.capacity)

    def sample(self, batch_size: int, beta: float = 0.4) -> tuple[np.ndarray, np.ndarray]:
        """Stratified proportional sample: indices and importance-sampling weights."""
        total = self.tree.total
        segment = total / batch_size
        values = np.arange(batch_size, dtype=np.float64) * segment
        values += np.random.uniform(0, segment, size=batch_size)

        indices = self.tree.batch_sample(values)
        np.clip(indices, 0, self.size - 1, out=indices)

        priorities = self.tree.tree[indices + self.tree.capacity - 1]
        weights = (self.size * priorities / total) ** (-beta)
        return indices, (weights / weights.max()).astype(np.float32)

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray):
        priorities = (np.abs(td_errors) + 1e-6) ** self.alpha
        self.tree.batch_update(indices, priorities)
        raw_max = priorities.max() ** (1.0 / self.alpha)
        if raw_max > self._max_priority:
            self._max_priority = raw_max

    def __len__(self) -> int:
        return self.size

    # Saved next to the checkpoints so that a resumed run goes on learning from
    # the same moves, instead of from a few thousand opening moves of new games.

    def save(self, path: str):
        """Write the stored transitions and their priorities to one .npz file."""
        first_leaf = self.tree.capacity - 1
        unfinished = f"{path}.tmp.npz"
        np.savez(unfinished, capacity=self.capacity, pos=self.pos, max_priority=self._max_priority,
                 afterstates=self.afterstates[:self.size], boot_boards=self.boot_boards[:self.size],
                 returns=self.returns[:self.size], dones=self.dones[:self.size],
                 priorities=self.tree.tree[first_leaf:first_leaf + self.size])
        os.replace(unfinished, path)  # never leave half a file behind

    def load(self, path: str):
        """Replace the contents by those of a file written by save()."""
        with np.load(path) as saved:
            if saved["capacity"] != self.capacity:
                raise ValueError(f"{path} holds a memory for {saved['capacity']:,} moves, not {self.capacity:,}")
            self.size = len(saved["afterstates"])
            for name in ("afterstates", "boot_boards", "returns", "dones"):
                getattr(self, name)[:self.size] = saved[name]
            self.pos, self._max_priority = int(saved["pos"]), float(saved["max_priority"])
            self.tree = SumTree(self.capacity)
            self.tree.batch_update(np.arange(self.size), saved["priorities"])


class FreshMoves:
    """
    Stands in for the replay memory when replay_buffer_size is 0: transitions
    wait here until a batch is full, are learned from once, and are gone.
    """

    def __init__(self):
        self._waiting: list[tuple[np.ndarray, ...]] = []
        self._count = 0

    def push(self, afterstates, returns, boot_boards, dones):
        if len(afterstates):
            self._waiting.append((afterstates, returns, boot_boards, dones))
            self._count += len(afterstates)

    def take(self, count: int) -> tuple[np.ndarray, ...]:
        """The `count` transitions that have waited longest: (afterstates, returns, boot_boards, dones)."""
        columns = [np.concatenate(column) for column in zip(*self._waiting)]
        self._waiting = [tuple(c[count:] for c in columns)]
        self._count -= count
        return tuple(c[:count] for c in columns)

    def __len__(self) -> int:
        return self._count


# ── N-step returns ───────────────────────────────────────────────────

@njit(cache=True)
def _nstep_push(pending_after, pending_reward, count, gamma, afterstates, rewards, boards, dones,
                out_after, out_return, out_boot, out_done):
    n = pending_after.shape[1]
    m = 0
    for i in range(len(afterstates)):
        c = count[i]
        pending_after[i, c] = afterstates[i]
        pending_reward[i, c] = rewards[i]
        c += 1
        ready = c if dones[i] else (1 if c == n else 0)
        for start in range(ready):
            ret, discount = 0.0, 1.0
            for k in range(start + 1, c):
                ret += discount * pending_reward[i, k]
                discount *= gamma
            out_after[m], out_return[m] = pending_after[i, start], ret
            out_boot[m], out_done[m] = boards[i], dones[i]
            m += 1
        if dones[i]:
            c = 0
        elif c == n:
            for k in range(1, n):
                pending_after[i, k - 1] = pending_after[i, k]
                pending_reward[i, k - 1] = pending_reward[i, k]
            c -= 1
        count[i] = c
    return m


class NStepBuffer:
    """
    Turns consecutive moves of N parallel games into n-step transitions.

    Move t reaches afterstate x_t, earns r_t and leads to board s_{t+1}.
    The target for V(x_t) is

        R_t  +  γ^(n-1) · max_a [ r(s_{t+n}, a) + γ·V(x(s_{t+n}, a)) ]
        R_t  =  Σ_{k=1}^{n-1} γ^(k-1) · r_{t+k}

    so r_t itself is excluded. This class emits (x_t, R_t, s_{t+n}, done); the
    max is taken in the training step. When a game ends inside the window,
    every pending move is flushed with done=True and no bootstrap term.
    """

    def __init__(self, num_envs: int, n: int, gamma: float):
        self.gamma = gamma
        self._after = np.zeros((num_envs, n), dtype=np.uint64)
        self._reward = np.zeros((num_envs, n), dtype=np.float64)
        self._count = np.zeros(num_envs, dtype=np.int64)

    def push(self, afterstates, rewards, boards, dones) -> tuple[np.ndarray, ...]:
        """One move from every game; returns the transitions that became complete."""
        most = self._after.size
        out = (np.empty(most, np.uint64), np.empty(most, np.float64),
               np.empty(most, np.uint64), np.empty(most, np.bool_))
        m = _nstep_push(self._after, self._reward, self._count, self.gamma,
                        afterstates, rewards, boards, dones, *out)
        return tuple(column[:m] for column in out)


# ── Quantile Huber Loss (QR-DQN) ─────────────────────────────────────

def quantile_huber(predicted: torch.Tensor, target: torch.Tensor,
                   taus: torch.Tensor | None, weights: torch.Tensor):
    """
    Quantile regression Huber loss (Dabney et al., 2018, κ = 1) and its
    gradient, written out so autograd need not store the (batch, N, N) terms.

    predicted, target : (batch, N) quantiles;  taus : (N,) midpoints, or None
    for a plain Huber loss on one value;  weights : (batch,) sample weights.

    Returns d(loss)/d(predicted), the mean |δ| per sample for PER priorities,
    and the scalar loss = mean over the batch of weights · per-sample loss.
    """
    batch, n = predicted.shape
    delta = target[:, None, :] - predicted[:, :, None]          # (batch, N, N)
    abs_delta = delta.abs()
    side = 1.0 if taus is None else (taus[None, :, None] - (delta < 0).float()).abs()
    grad = -(side * delta.clamp(-1.0, 1.0)).mean(dim=2) * weights[:, None] / (n * batch)
    huber = torch.where(abs_delta <= 1.0, 0.5 * delta ** 2, abs_delta - 0.5)
    loss = (weights * (side * huber).mean(dim=(1, 2))).mean()
    return grad, abs_delta.mean(dim=(1, 2)), loss


# ── Learning-rate schedules ──────────────────────────────────────────

def build_lr_lambda(cfg: Config):
    """Multiplier on cfg.learning_rate as a function of the train step."""
    lr_start, lr_end, T = cfg.learning_rate, cfg.lr_end, cfg.lr_total_steps
    floor = lr_end / lr_start
    span = 1 - floor

    if cfg.lr_schedule == "cosine_restart":
        T0, T_mult = cfg.lr_T0, cfg.lr_T_mult
        restart_peak = cfg.lr_restart_peak / lr_start

        def f(step):
            t_cur, cycle, t_i = step, 0, T0
            while t_cur >= t_i:
                t_cur -= t_i
                cycle += 1
                t_i = T0 * (T_mult ** cycle)
            peak = 1.0 if cycle == 0 else restart_peak
            return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * t_cur / t_i))
        return f

    if cfg.lr_schedule == "piecewise":
        ms = [(s, lr / lr_start) for s, lr in sorted(cfg.lr_milestones, key=lambda m: m[0])]

        def f(step):
            if step <= ms[0][0]:
                return ms[0][1]
            for (s0, l0), (s1, l1) in zip(ms, ms[1:]):
                if s0 <= step <= s1:
                    return l0 + (l1 - l0) * ((step - s0) / (s1 - s0) if s1 != s0 else 1.0)
            return ms[-1][1]
        return f

    if cfg.lr_schedule == "cosine":
        return lambda step: floor + 0.5 * span * (1 + math.cos(math.pi * min(step, T) / T))
    if cfg.lr_schedule == "exponential":
        return lambda step: floor + span * math.exp(-cfg.lr_exp_k * min(step, T) / T)
    if cfg.lr_schedule == "polynomial":
        return lambda step: floor + span * max(0.0, 1 - step / T) ** cfg.lr_power
    raise ValueError(f"unknown lr_schedule {cfg.lr_schedule!r}")


# ── Agent ─────────────────────────────────────────────────────────────

def flatten_parameters(net: nn.Module) -> nn.Parameter:
    """
    Move a network's weights into one buffer that its parameters are views of.

    Gradient clipping, Adam and the Polyak update then handle one tensor
    instead of one per layer, which saves most of their GPU calls. Gradients
    are views of the returned parameter's .grad, so clear them with
    .grad.zero_(), never by setting them to None.
    """
    params = list(net.parameters())
    flat = nn.Parameter(torch.cat([p.data.flatten() for p in params]))
    flat.grad = torch.zeros_like(flat)
    start = 0
    for p in params:
        end = start + p.numel()
        p.data = flat.data[start:end].view_as(p)
        p.grad = flat.grad[start:end].view_as(p)
        start = end
    return flat


class Batch(NamedTuple):
    """
    A mini-batch of B transitions with all non-network work already done.

    boards     (5B, 4, 4) uint8 — the B afterstates x_t, then the 4 afterstates
               reachable from each bootstrap board s'
    candidates (K,) — which of those 4B next afterstates the move rules allow;
               the others are never chosen, so the network skips them
    numbers    (B, 11) float — see the column names below
    """
    indices: np.ndarray
    boards: torch.Tensor
    candidates: torch.Tensor
    numbers: torch.Tensor


MOVE_SCORE = slice(0, 4)   # r(s', a) + γ·Φ(x') + prior(a), to rank the moves
MOVE_TARGET = slice(4, 8)  # the target without its network term
BOOT_SCALE = slice(8, 9)   # factor on the target network's quantiles (0 if done)
POTENTIAL = slice(9, 10)   # Φ(x_t)
WEIGHT = 10                # importance-sampling weight


class DQNAgent:
    """
    Workflow per iteration of the training loop:
        select_actions(game)     — pick a move in every game (CPU)
        store_batch(...)         — feed the moves through the n-step buffer
        finish_train_step()      — wait for the previous update
        start_train_step()       — start one update every cfg.train_freq moves
    """

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        self.cfg.check()
        if self.cfg.value_target == "legacy":
            raise ValueError("value_target='legacy' exists to evaluate old checkpoints, not to train.")
        self.predicts_total = self.cfg.value_target == "board_total"

        self.mlx = None
        if self.cfg.device == "mlx" or (self.cfg.device == "auto" and mlx_learner.why_not(self.cfg) is None):
            self.mlx = mlx_learner.MlxLearner(self.cfg)
            self.device = torch.device("cpu")  # of the PyTorch copies
        elif self.cfg.device == "auto":
            if torch.backends.mps.is_available():
                self.device = torch.device("mps")
            elif torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(self.cfg.device)
        self.learns_on = "mlx" if self.mlx else self.device.type
        print(f"Using device: {self.learns_on}")

        self.online_net = DQN(self.cfg).to(self.device)
        self.target_net = DQN(self.cfg).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        # With NoisyNets the target net keeps its noise on (per the paper).
        self.target_net.train(self.cfg.use_noisy_nets)
        self._online_flat = flatten_parameters(self.online_net)
        self._target_flat = flatten_parameters(self.target_net)
        self._noisy_layers = self.online_net.noisy_layers() + self.target_net.noisy_layers()

        # CPU copy of the online net that picks the moves
        self.acting_net = DQN(self.cfg).requires_grad_(False)
        self._acting_flat = flatten_parameters(self.acting_net)
        self._refresh_acting_net()

        self.optimizer = torch.optim.Adam([self._online_flat], lr=self.cfg.learning_rate)
        self.scheduler = LambdaLR(self.optimizer, lr_lambda=build_lr_lambda(self.cfg))

        self.learns_once = self.cfg.replay_buffer_size == 0
        self.replay_buffer = (FreshMoves() if self.learns_once
                              else ReplayBuffer(self.cfg.replay_buffer_size, alpha=self.cfg.per_alpha))
        self.nstep = NStepBuffer(self.cfg.num_envs, self.cfg.n_step_returns, self.cfg.gamma)

        self.total_steps = 0
        self.train_steps = 0
        self.last_loss = 0.0
        self._next_batch: Batch | None = None
        self._running: tuple[np.ndarray, torch.Tensor, bool] | None = None

    # ── Schedules ────────────────────────────────────────────────

    @property
    def epsilon(self) -> float:
        """ε for ε-greedy; 0 when NoisyNets handles exploration, 1 before the first update."""
        if self.cfg.use_noisy_nets:
            return 0.0
        if self.train_steps == 0:
            return 1.0
        progress = min(1.0, self.total_steps / self.cfg.epsilon_decay_steps)
        return self.cfg.epsilon_start + progress * (self.cfg.epsilon_end - self.cfg.epsilon_start)

    @property
    def per_beta(self) -> float:
        progress = min(1.0, self.total_steps / self.cfg.per_beta_steps)
        return self.cfg.per_beta_start + progress * (1.0 - self.cfg.per_beta_start)

    @property
    def current_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]

    # ── Values ───────────────────────────────────────────────────

    def _network_score(self, outputs: torch.Tensor, afterstates_log2: torch.Tensor) -> torch.Tensor:
        """The network's part of a move's score, (B,), from its outputs for the afterstates."""
        if self.predicts_total:
            return board_total.score(outputs, afterstates_log2)
        return self.cfg.gamma * outputs.mean(dim=1)

    # ── Acting (training) ────────────────────────────────────────

    def _refresh_acting_net(self):
        self._acting_flat.data.copy_(self._online_flat.data)

    @torch.no_grad()
    def select_actions(self, game: FastGame2048) -> np.ndarray:
        """Exploratory moves (N,) for the current boards of all games."""
        cfg = self.cfg
        n = len(game.boards)
        if self.mlx and self.mlx.loaded and self.epsilon == 0 and n >= GPU_PLAYS_FROM:
            return self.mlx.best_moves(unpack(game.afterstates), game.legal)
        legal_masks = torch.from_numpy(game.legal).float()
        afterstates = torch.from_numpy(unpack(game.afterstates))
        rewards = all_action_rewards(torch.from_numpy(game.merge_scores), cfg)

        self.acting_net.reset_noise()
        outputs = self.acting_net(encode_boards_gpu_log2(afterstates, cfg.num_channels))
        scores = self._network_score(outputs, afterstates) + cfg.gamma * board_quality(afterstates, cfg)
        q = rewards + scores.reshape(n, 4)
        greedy = (q + action_prior(legal_masks, cfg)).argmax(dim=1)
        if self.epsilon == 0:
            return greedy.numpy()

        # ε-greedy: random legal move; with the move rules on, DOWN only if
        # forced and UP/RIGHT ×3
        weights = legal_masks.clone()
        if cfg.block_down:
            others = weights[:, [0, 1, 3]].sum(dim=1) > 0
            weights[:, 2] = torch.where(others, torch.zeros_like(weights[:, 2]), weights[:, 2])
        if cfg.move_bias_strength:
            weights[:, :2] *= 3.0
        weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-8)
        random_moves = torch.multinomial(weights, 1).squeeze(1)
        explore = torch.rand(n) < self.epsilon
        return torch.where(explore, random_moves, greedy).numpy()

    def select_action(self, board: np.ndarray, depth: int = 0) -> int:
        """Noise-free greedy move for one raw board (replays, play.py)."""
        from policy import Policy
        return Policy(self.acting_net, self.cfg, "cpu").select_action(board, depth=depth)

    # ── Storing transitions ──────────────────────────────────────

    def store_batch(self, afterstates, rewards, boards, dones):
        """
        Store one move from every game.

        afterstates : (N,) packed boards x_t the moves led to
        rewards     : (N,) float — r(s_t, a_t) from rewards.merge_reward
        boards      : (N,) packed boards s_{t+1} after the tile spawn
        dones       : (N,) bool — s_{t+1} has no legal move
        """
        self.replay_buffer.push(*self.nstep.push(afterstates, rewards, boards, dones))
        self.total_steps += len(afterstates)

    # ── Training step ────────────────────────────────────────────

    def make_batch(self, indices, afterstates, returns, boot_boards, dones, weights) -> Batch:
        """
        Everything about a mini-batch that needs no network, computed on the CPU.

        The target for V(x_t) is
            R + γ^(n-1)·[r(s', a*) + γ·(net_target(x(s', a*)) + Φ(x(s', a*)))]
        where a* is the move the playing rules would pick from s' = boot_boards,
        ranked by the online net (Double DQN); the bracket is dropped when done.
        """
        cfg = self.cfg
        batch = len(afterstates)
        next_after, merge_scores = expand(boot_boards)
        legal = torch.from_numpy(next_after != boot_boards[:, None]).float()
        boards = torch.from_numpy(unpack(np.concatenate([afterstates, next_after.ravel()])))

        potential = board_quality(boards, cfg)
        rewards = all_action_rewards(torch.from_numpy(merge_scores), cfg)
        next_potential = cfg.gamma * potential[batch:].reshape(batch, 4)
        prior = action_prior(legal, cfg)
        scale = cfg.gamma ** (cfg.n_step_returns - 1) * (1.0 - torch.as_tensor(dones, dtype=torch.float32))
        returns = torch.as_tensor(returns, dtype=torch.float32)

        # action_prior gives illegal moves −inf and a blocked DOWN −1e6.
        candidates = np.flatnonzero(prior.numpy() > -5e5)
        if len(candidates) == 0:  # every sample is a finished game
            candidates = np.zeros(1, dtype=np.int64)
        # The GPU prepares new kernels for every new batch size: round it up.
        padding = np.full(-len(candidates) % 128, candidates[0])

        numbers = torch.cat([
            rewards + next_potential + prior,
            returns[:, None] + scale[:, None] * (rewards + next_potential),
            (scale * cfg.gamma)[:, None],
            potential[:batch, None],
            torch.as_tensor(weights, dtype=torch.float32)[:, None],
        ], dim=1)
        return Batch(indices, boards, torch.from_numpy(np.concatenate([candidates, padding])), numbers)

    def _sample_batch(self) -> Batch:
        buf = self.replay_buffer
        if self.learns_once:
            size = self.cfg.batch_size
            return self.make_batch(np.arange(size), *buf.take(size), np.ones(size, np.float32))
        i, weights = buf.sample(self.cfg.batch_size, beta=self.per_beta)
        return self.make_batch(i, buf.afterstates[i], buf.returns[i], buf.boot_boards[i],
                               buf.dones[i], weights)

    @torch.no_grad()
    def td_targets(self, batch: Batch) -> torch.Tensor:
        """n-step targets (B, N) for the outputs at x_t; the batch must be on the training device."""
        numbers, candidates = batch.numbers, batch.candidates
        size = len(numbers)
        next_boards = batch.boards[size:]
        rows = torch.arange(size, device=numbers.device)

        playable = next_boards[candidates]
        outputs = self.online_net(encode_boards_gpu_log2(playable, self.cfg.num_channels))
        q = torch.full((4 * size,), float("-inf"), device=numbers.device)
        q[candidates] = (numbers[:, MOVE_SCORE].reshape(-1)[candidates]
                         + self._network_score(outputs, playable))
        best = q.reshape(size, 4).argmax(dim=1)

        chosen = next_boards[4 * rows + best]
        outputs = self.target_net(encode_boards_gpu_log2(chosen, self.cfg.num_channels))
        base, scale = numbers[:, MOVE_TARGET][rows, best], numbers[:, BOOT_SCALE]
        if self.predicts_total:
            # A finished game has no moves, so `chosen` is its final board; and
            # nothing is discounted, so scale is 1 or, when done, 0.
            return board_total.targets(outputs, chosen, scale[:, 0])
        return base.unsqueeze(1) + scale * outputs

    def prepare_next_batch(self):
        """Sample the next mini-batch now (useful while the GPU is still busy)."""
        if self._next_batch is None:
            self._next_batch = self._sample_batch()

    def start_train_step(self, with_loss: bool = False):
        """
        Hand the GPU one Double-DQN update of V and return without waiting.

        The loss itself is only read back every LOSS_EVERY steps, or when
        with_loss is set. Call finish_train_step() before the next one.
        """
        self.finish_train_step()
        cfg = self.cfg
        self.prepare_next_batch()
        batch, self._next_batch = self._next_batch, None
        if self.mlx:
            self._start_mlx_step(batch, with_loss)
            return
        on_device = Batch(batch.indices, *(t.to(self.device) for t in batch[1:]))
        numbers = on_device.numbers
        size = len(numbers)

        resample_noise(self._noisy_layers)
        targets = self.td_targets(on_device)
        afterstates = on_device.boards[:size]
        outputs = self.online_net(encode_boards_gpu_log2(afterstates, cfg.num_channels))

        with torch.no_grad():
            if self.predicts_total:
                grad, td_errors, loss = board_total.loss(outputs, targets, afterstates, numbers[:, WEIGHT])
            else:
                taus = self.online_net.taus if self.online_net.num_quantiles > 1 else None
                grad, td_errors, loss = quantile_huber(
                    outputs + numbers[:, POTENTIAL], targets, taus, numbers[:, WEIGHT])
        flat_grad = self._online_flat.grad
        flat_grad.zero_()
        outputs.backward(grad)
        flat_grad.mul_((cfg.max_grad_norm / (flat_grad.norm() + 1e-6)).clamp(max=1.0))
        self.optimizer.step()
        self.scheduler.step()

        # Polyak update: target ← (1 − τ)·target + τ·online
        self._target_flat.data.lerp_(self._online_flat.data, cfg.tau)

        self.train_steps += 1
        with_loss = with_loss or self.train_steps % LOSS_EVERY == 0
        results = torch.cat([td_errors, loss[None]]) if with_loss else td_errors
        self._running = (batch.indices, results.to("cpu", non_blocking=True), with_loss)

    def _start_mlx_step(self, batch: Batch, with_loss: bool):
        if not self.mlx.loaded:
            adam = self.optimizer.state.get(self._online_flat, {})
            zeros = torch.zeros_like(self._online_flat)
            self.mlx.load(self._online_flat.detach(), self._target_flat.detach(), adam.get("exp_avg", zeros),
                          adam.get("exp_avg_sq", zeros), adam.get("step", 0))
        numbers = batch.numbers
        self.mlx.start(batch.boards.numpy(), batch.candidates.numpy(), numbers[:, BOOT_SCALE].flatten().numpy(),
                       numbers[:, WEIGHT].numpy(), self.current_lr)
        self.optimizer._opt_called = True  # MLX did its work; the scheduler warns otherwise
        self.scheduler.step()
        self.train_steps += 1
        self._running = (batch.indices, None, with_loss or self.train_steps % LOSS_EVERY == 0)

    @torch.no_grad()
    def sync_networks(self):
        """Bring online_net, target_net and the optimizer up to date with the networks MLX trains."""
        self.finish_train_step()
        if not self.mlx or not self.mlx.loaded:
            return
        online, target, m, v = map(torch.from_numpy, self.mlx.state())
        self._online_flat.copy_(online)
        self._target_flat.copy_(target)
        self.optimizer.state[self._online_flat] = {
            "step": torch.tensor(float(self.mlx.adam_steps)), "exp_avg": m, "exp_avg_sq": v}

    def finish_train_step(self) -> float | None:
        """
        Wait for the update in progress, if any; then update its replay
        priorities and the acting net. Returns the loss when it was read back.
        """
        if self._running is None:
            return None
        indices, results, with_loss = self._running
        self._running = None
        if self.mlx:
            td_errors, loss, weights = self.mlx.finish()
            self._acting_flat.data.copy_(torch.from_numpy(weights))
        else:
            if self.device.type == "mps":
                torch.mps.synchronize()
            elif self.device.type == "cuda":
                torch.cuda.synchronize()
            results = results.numpy()
            td_errors, loss = results[:len(indices)], results[-1]
            self._refresh_acting_net()
        if not self.learns_once:
            self.replay_buffer.update_priorities(indices, td_errors)
        if not with_loss:
            return None
        self.last_loss = float(loss)
        return self.last_loss

    def train_step(self) -> float:
        """One complete update; returns its loss."""
        self.start_train_step(with_loss=True)
        return self.finish_train_step()

    # ── Save / Load ──────────────────────────────────────────────

    def save(self, path: str):
        """Weights, optimizer/scheduler state and the full config."""
        self.sync_networks()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "online_net": self.online_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "total_steps": self.total_steps,
            "train_steps": self.train_steps,
            "config": self.cfg.to_dict(),
        }, path)

    def load(self, path: str):
        """Restore a checkpoint saved by save() to resume training."""
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        if "config" not in ckpt:
            raise ValueError(f"{path} is a pre-fix (legacy) checkpoint; it can be evaluated "
                             "with evaluate.py but not resumed with the corrected TD target.")
        if len(ckpt["optimizer"]["param_groups"][0]["params"]) != 1:
            raise ValueError(f"{path} was saved by an older trainer whose optimizer state has another "
                             "layout; it can be evaluated with evaluate.py but not resumed.")
        self.online_net.load_state_dict(ckpt["online_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.total_steps = ckpt["total_steps"]
        self.train_steps = ckpt["train_steps"]
        self._running = None
        if self.mlx:
            self.mlx = mlx_learner.MlxLearner(self.cfg)  # reads the loaded networks at its first update
        self._refresh_acting_net()
