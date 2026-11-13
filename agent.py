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

Other components: Double DQN (online net picks the bootstrap move, target
net values it), n-step returns, prioritized replay (SumTree), QR-DQN
quantile Huber loss, NoisyNets exploration, Polyak target updates.
"""

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR

from config import Config
from gpu_game import _SCORE_TABLE_NP, _SLIDE_TABLE_NP, compute_afterstates
from model import DQN, encode_boards_gpu_log2
from rewards import action_prior, all_action_rewards, board_quality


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

    def update(self, leaf_idx: int, priority: float):
        tree_idx = leaf_idx + self.capacity - 1
        self.tree[tree_idx] = priority
        while tree_idx > 0:
            tree_idx = (tree_idx - 1) // 2
            self.tree[tree_idx] = self.tree[2 * tree_idx + 1] + self.tree[2 * tree_idx + 2]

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
    (state, action, n-step return, bootstrap state, done, bootstrap legal mask).
    Boards are stored in log2 form.
    """

    def __init__(self, capacity: int, board_size: int = 4, alpha: float = 0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.pos = 0
        self.size = 0
        self._max_priority = 1.0
        self.tree = SumTree(capacity)

        self.states = np.zeros((capacity, board_size, board_size), dtype=np.int64)
        self.next_states = np.zeros((capacity, board_size, board_size), dtype=np.int64)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.next_legal_masks = np.zeros((capacity, 4), dtype=np.float32)

    def push(self, state, action, reward, next_state, done, next_legal_mask):
        i = self.pos
        self.states[i] = state
        self.next_states[i] = next_state
        self.actions[i] = action
        self.rewards[i] = reward
        self.dones[i] = float(done)
        self.next_legal_masks[i] = next_legal_mask
        # New transitions get max priority so they are sampled at least once
        self.tree.update(i, self._max_priority ** self.alpha)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, beta: float = 0.4) -> tuple:
        """Stratified proportional sample with importance-sampling weights."""
        total = self.tree.total
        segment = total / batch_size
        values = np.arange(batch_size, dtype=np.float64) * segment
        values += np.random.uniform(0, segment, size=batch_size)

        indices = self.tree.batch_sample(values)
        np.clip(indices, 0, self.size - 1, out=indices)

        priorities = self.tree.tree[indices + self.tree.capacity - 1]
        weights = (self.size * priorities / total) ** (-beta)
        weights /= weights.max()

        return (
            self.states[indices],
            torch.from_numpy(self.actions[indices]),
            torch.from_numpy(self.rewards[indices]),
            self.next_states[indices],
            torch.from_numpy(self.dones[indices]),
            torch.from_numpy(self.next_legal_masks[indices]),
            torch.from_numpy(weights.astype(np.float32)),
            indices,
        )

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray):
        priorities = (np.abs(td_errors) + 1e-6) ** self.alpha
        self.tree.batch_update(indices, priorities)
        raw_max = priorities.max() ** (1.0 / self.alpha)
        if raw_max > self._max_priority:
            self._max_priority = raw_max

    def __len__(self) -> int:
        return self.size


# ── N-step accumulator ────────────────────────────────────────────────

class NStepAccumulator:
    """
    Turns consecutive steps of one game into n-step afterstate transitions.

    Step t is (s_t, a_t, r_t, s_{t+1}, done_t, legal_mask(s_{t+1})).
    The target for V(x_t) is

        R_t  +  γ^(n-1) · max_a [ r(s_{t+n}, a) + γ·V(x(s_{t+n}, a)) ]
        R_t  =  Σ_{k=1}^{n-1} γ^(k-1) · r_{t+k}

    so r_t itself is excluded. This class emits (s_t, a_t, R_t, s_{t+n},
    done, legal_mask(s_{t+n})); the max is taken in train_step. When the game
    ends inside the window, every pending step is flushed with done=True and
    no bootstrap term.
    """

    def __init__(self, n: int, gamma: float):
        self.n = n
        self.gamma = gamma
        self.buffer: list[tuple] = []

    def push(self, state, action, reward, next_state, done, next_legal_mask) -> list[tuple]:
        self.buffer.append((state, action, reward, next_state, done, next_legal_mask))
        if done:
            ready = [self._transition(i, done=True) for i in range(len(self.buffer))]
            self.buffer.clear()
            return ready
        if len(self.buffer) == self.n:
            ready = [self._transition(0, done=False)]
            self.buffer.pop(0)
            return ready
        return []

    def _transition(self, start: int, done: bool) -> tuple:
        ret = sum(self.gamma ** (k - start - 1) * self.buffer[k][2]
                  for k in range(start + 1, len(self.buffer)))
        state, action = self.buffer[start][0], self.buffer[start][1]
        _, _, _, boot_state, _, boot_mask = self.buffer[-1]
        return (state, action, ret, boot_state, done, boot_mask)


# ── Quantile Huber Loss (QR-DQN) ─────────────────────────────────────

def quantile_huber_loss(predicted: torch.Tensor, target: torch.Tensor,
                        taus: torch.Tensor, kappa: float = 1.0):
    """
    Quantile regression Huber loss (Dabney et al., 2018).

    predicted, target : (batch, N) quantiles;  taus : (N,) midpoints.
    Returns per-sample loss (batch,) and mean |δ| (batch,) for PER priorities.
    """
    delta = target[:, None, :] - predicted[:, :, None]          # (batch, N, N)
    abs_delta = delta.abs()
    huber = torch.where(abs_delta <= kappa, 0.5 * delta ** 2, kappa * (abs_delta - 0.5 * kappa))
    tau_weights = (taus[None, :, None] - (delta < 0).float()).abs()
    loss = (tau_weights * huber / kappa).mean(dim=2).mean(dim=1)
    td_errors = abs_delta.mean(dim=2).mean(dim=1)
    return loss, td_errors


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

class DQNAgent:
    """
    Workflow per iteration of the vectorized training loop:
        select_actions_gpu(...)  — pick moves for all envs
        store_batch(...)         — feed steps through the n-step accumulators
        train_step()             — one SGD update every cfg.train_freq env steps
    """

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        if self.cfg.value_target != "afterstate":
            raise ValueError("Training supports value_target='afterstate' only; "
                             "'legacy' exists to evaluate old checkpoints.")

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

        self.online_net = DQN(self.cfg).to(self.device)
        self.target_net = DQN(self.cfg).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        # With NoisyNets the target net keeps its noise on (per the paper).
        self.target_net.train(self.cfg.use_noisy_nets)

        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=self.cfg.learning_rate)
        self.scheduler = LambdaLR(self.optimizer, lr_lambda=build_lr_lambda(self.cfg))

        # Mixed precision on CUDA only
        self.device_type = self.device.type
        self.use_amp = self.device_type == "cuda"
        self.scaler = torch.amp.GradScaler(self.device_type) if self.use_amp else None

        self.replay_buffer = ReplayBuffer(self.cfg.replay_buffer_size, self.cfg.board_size,
                                          alpha=self.cfg.per_alpha)
        self.nstep_accumulators = [NStepAccumulator(self.cfg.n_step_returns, self.cfg.gamma)
                                   for _ in range(self.cfg.num_envs)]

        self.total_steps = 0
        self.train_steps = 0
        self._last_loss_tensor = None

        self.slide_table = torch.from_numpy(_SLIDE_TABLE_NP).to(self.device)
        self.score_table = torch.from_numpy(_SCORE_TABLE_NP).to(self.device)

    # ── Schedules ────────────────────────────────────────────────

    @property
    def epsilon(self) -> float:
        """ε for ε-greedy; 0 when NoisyNets handles exploration."""
        if self.cfg.use_noisy_nets:
            return 0.0
        progress = min(1.0, self.total_steps / self.cfg.epsilon_decay_steps)
        return self.cfg.epsilon_start + progress * (self.cfg.epsilon_end - self.cfg.epsilon_start)

    @property
    def per_beta(self) -> float:
        progress = min(1.0, self.total_steps / self.cfg.per_beta_steps)
        return self.cfg.per_beta_start + progress * (1.0 - self.cfg.per_beta_start)

    @property
    def current_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]

    @property
    def last_loss(self) -> float:
        return self._last_loss_tensor.item() if self._last_loss_tensor is not None else 0.0

    # ── Values ───────────────────────────────────────────────────

    def _value_quantiles(self, net: DQN, afterstates_log2: torch.Tensor) -> torch.Tensor:
        """net(x) + Φ(x) per quantile: (B, 4, 4) → (B, N)."""
        encoded = encode_boards_gpu_log2(afterstates_log2, self.cfg.num_channels)
        with torch.amp.autocast(self.device_type, enabled=self.use_amp):
            out = net(encoded)
        return out.float() + board_quality(afterstates_log2, self.cfg).unsqueeze(1)

    # ── Acting (training) ────────────────────────────────────────

    @torch.no_grad()
    def select_actions_gpu(self, boards_log2: torch.Tensor, legal_masks: torch.Tensor,
                           all_afterstates: torch.Tensor | None = None,
                           all_scores: torch.Tensor | None = None) -> torch.Tensor:
        """
        Exploratory moves for all envs (N,) on the training device.

        boards_log2 (N, 4, 4), legal_masks (N, 4); all_afterstates (N, 4, 4, 4)
        and all_scores (N, 4) can be passed in when already computed.
        """
        n = boards_log2.shape[0]
        if all_afterstates is None or all_scores is None:
            all_afterstates, all_scores = compute_afterstates(
                boards_log2, self.slide_table, self.score_table)
        prior = action_prior(legal_masks, self.cfg)

        if self.cfg.use_noisy_nets:
            self.online_net.reset_noise()
        v = self._value_quantiles(self.online_net, all_afterstates.reshape(n * 4, 4, 4))
        q = all_action_rewards(all_scores, self.cfg) + self.cfg.gamma * v.mean(dim=1).reshape(n, 4)
        greedy = (q + prior).argmax(dim=1)
        if self.cfg.use_noisy_nets:
            return greedy

        # ε-greedy: random legal move, DOWN only if forced, UP/RIGHT ×3
        weights = (legal_masks > 0).float()
        if self.cfg.block_down:
            others = weights[:, [0, 1, 3]].sum(dim=1) > 0
            weights[:, 2] = torch.where(others, torch.zeros_like(weights[:, 2]), weights[:, 2])
        weights[:, :2] *= 3.0
        weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-8)
        random_moves = torch.multinomial(weights, 1).squeeze(1)
        explore = torch.rand(n, device=boards_log2.device) < self.epsilon
        return torch.where(explore, random_moves, greedy)

    def select_action(self, board: np.ndarray, depth: int = 0) -> int:
        """Noise-free greedy move for one raw board (replays, play.py)."""
        from policy import Policy
        return Policy(self.online_net, self.cfg, self.device).select_action(board, depth=depth)

    # ── Storing transitions ──────────────────────────────────────

    def store_batch(self, states, actions, rewards, next_states, dones, legal_masks):
        """
        Store one step from every env.

        states, next_states : (N, 4, 4) int64 log2 boards
        actions             : (N,) int64
        rewards             : (N,) float — r(s_t, a_t) from rewards.merge_reward
        dones               : (N,) bool — next_state has no legal move
        legal_masks         : (N, 4) float — legal moves in next_state
        """
        for i in range(states.shape[0]):
            for transition in self.nstep_accumulators[i].push(
                    states[i], int(actions[i]), float(rewards[i]),
                    next_states[i], bool(dones[i]), legal_masks[i]):
                self.replay_buffer.push(*transition)
            self.total_steps += 1

    # ── Training step ────────────────────────────────────────────

    @torch.no_grad()
    def td_targets(self, returns, boot_states, dones, boot_masks) -> torch.Tensor:
        """
        n-step targets (B, N) for V(x_t):  R + γ^(n-1)·[r(s', a*) + γ·V_target(x(s', a*))]

        a* is the move the playing rules would pick from s' = boot_states,
        ranked by the online net (Double DQN); the bootstrap is dropped
        where done is 1.
        """
        cfg = self.cfg
        batch = boot_states.shape[0]
        rows = torch.arange(batch, device=boot_states.device)
        all_boot, boot_scores = compute_afterstates(boot_states, self.slide_table, self.score_table)
        boot_rewards = all_action_rewards(boot_scores, cfg)                          # (B, 4)
        v_online = self._value_quantiles(self.online_net, all_boot.reshape(batch * 4, 4, 4))
        q_online = boot_rewards + cfg.gamma * v_online.mean(dim=1).reshape(batch, 4)
        best = (q_online + action_prior(boot_masks, cfg)).argmax(dim=1)

        v_target = self._value_quantiles(self.target_net, all_boot[rows, best])     # (B, N)
        bootstrap = boot_rewards[rows, best].unsqueeze(1) + cfg.gamma * v_target
        discount = cfg.gamma ** (cfg.n_step_returns - 1)
        return returns.unsqueeze(1) + discount * bootstrap * (1.0 - dones).unsqueeze(1)

    def train_step(self):
        """One Double-DQN update of V on a prioritized mini-batch."""
        cfg = self.cfg
        (states, actions, returns, boot_states, dones, boot_masks,
         is_weights, sample_indices) = self.replay_buffer.sample(cfg.batch_size, beta=self.per_beta)

        dev = self.device
        states = torch.from_numpy(states).to(dev)
        boot_states = torch.from_numpy(boot_states).to(dev)
        actions, returns, dones = actions.to(dev), returns.to(dev), dones.to(dev)
        boot_masks, is_weights = boot_masks.to(dev), is_weights.to(dev)
        batch = states.shape[0]

        if cfg.use_noisy_nets:
            self.online_net.reset_noise()
            self.target_net.reset_noise()

        # V(x_t) for x_t = afterstate(s_t, a_t)
        all_cur, _ = compute_afterstates(states, self.slide_table, self.score_table)
        cur_after = all_cur[torch.arange(batch, device=dev), actions]
        current = self._value_quantiles(self.online_net, cur_after)          # (B, N)

        targets = self.td_targets(returns, boot_states, dones, boot_masks)

        if self.online_net.num_quantiles > 1:
            per_sample, td_errors = quantile_huber_loss(current, targets, self.online_net.taus)
        else:
            per_sample = nn.functional.smooth_l1_loss(current, targets, reduction="none").squeeze(1)
            td_errors = (current - targets).detach().squeeze(1)
        loss = (is_weights * per_sample).mean()

        self.optimizer.zero_grad()
        if self.use_amp:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.online_net.parameters(), cfg.max_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(self.online_net.parameters(), cfg.max_grad_norm)
            self.optimizer.step()
        self.scheduler.step()

        self.train_steps += 1
        self._last_loss_tensor = loss.detach()
        self.replay_buffer.update_priorities(sample_indices, td_errors.detach().abs().cpu().numpy())

        # Polyak update: target ← (1 − τ)·target + τ·online
        for tp, op in zip(self.target_net.parameters(), self.online_net.parameters()):
            tp.data.lerp_(op.data, cfg.tau)

    # ── Save / Load ──────────────────────────────────────────────

    def save(self, path: str):
        """Weights, optimizer/scheduler state and the full config."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "online_net": self.online_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict() if self.scaler is not None else None,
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
        self.online_net.load_state_dict(ckpt["online_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        if self.scaler is not None and ckpt.get("scaler") is not None:
            self.scaler.load_state_dict(ckpt["scaler"])
        self.total_steps = ckpt["total_steps"]
        self.train_steps = ckpt["train_steps"]
