"""
The published way to learn 2048 with a neural network, as a baseline to compare
the hint-free version with:

    K. Matsuzaki, "Developing Value Networks for Game 2048 with Reinforcement
    Learning", Journal of Information Processing 29 (2021), 336–346,
    experiment 1, setting "batch1K" with the network CNN22.

The network predicts the game points still to come after an afterstate x (the
board after a move, before the new tile). Every move is chosen by

    q(a) = points of the move + V(x(s, a)),      a* = argmax q(a)

and that same number, q(a*), is what V should have said about the afterstate
one move earlier. So the values worked out while playing double as targets:

    V(x_{t-1})  ←  max_a q_t(a),     and 0 after the last move of a game.

Every afterstate is learned from once, in batches of 1,024, with the mean
squared error and Adam at a fixed learning rate. There is no replay memory, no
second network, no look further ahead, no clipping, no random moves and no hint
about how to play. The game's points are the reward, which is what sets it
apart from the hint-free version.

Different from the paper: the moves of a batch come from 1,024 games side by
side instead of 5, which suits the GPU. The paper does not say how the biases
start; here they are drawn like the other weights.

The preset "small" changes this recipe so that it learns more from each move
with fewer weights (see Config; every change is a setting that is off here):

    layer_norm      steady inputs for the hidden layers, against sudden collapses
    one_view        turned and mirrored boards count as one
    optimizer       Muon (K. Jordan, 2024): steps of equal size in all directions
                    of a weight matrix, instead of a few large ones
    average_decay   playing with the average of recent weights; practice uses the latest
    restart_share   more practice with late positions (fast_game.py)

The preset "attention" is "small" with another network, model.BoardAttention.

With full_width the target no longer depends on the luck of one tile. It is the
average over every tile that could come next, weighted by how likely each is
(W. Wang and K. Matsuzaki, "Refining Evaluation Functions for Game 2048 by
Extended Temporal Difference Learning", IEEE Transactions on Games 18, 2026):

    V(x)  ←  Σ_s P(s | x) · max_a (points + V(x(s, a))),     0 for an s without moves

PublishedAgent has the methods train.py uses of DQNAgent. The networks run in
MLX on Apple Silicon and in PyTorch elsewhere, with the same results. In MLX
CNN22 takes two shortcuts that change nothing but the rounding: shared_corners.py
chooses the moves and works out the targets, and gram_direction() does Muon's step.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import mlx_learner
import shared_corners
from agent import LOSS_EVERY, FreshMoves, build_lr_lambda, flatten_parameters
from config import Config
from fast_game import FastGame2048, expand, next_boards, one_view, pack, unpack
from model import DQN, BoardAttention, encode_boards_gpu_log2

try:
    import mlx.core as mx
except ImportError:  # not Apple Silicon, or not installed
    mx = None

BETA1, BETA2 = 0.9, 0.999


# ── Optimizer and average ─────────────────────────────────────────────
# Written once for both libraries: the arrays below may be PyTorch's or MLX's.

def uses_muon(cfg: Config, index: int, shape: tuple[int, ...], count: int) -> bool:
    """Muon is for weight matrices inside the network: not for biases, the output, tables or anything very narrow."""
    if cfg.optimizer != "muon" or len(shape) < 2 or index >= count - 2:
        return False
    if cfg.network == "attention" and index < 2:  # the meanings of tiles and places: tables, not matrices
        return False
    return min(shape[0], int(np.prod(shape[1:]))) >= 8


def muon_direction(m, grad):
    """
    The momentum as a matrix (outputs × inputs) whose singular values are all
    brought near 1, by five rounds of a polynomial that pushes them there.
    """
    rows, columns = m.shape[0], int(np.prod(m.shape[1:]))
    x = (BETA1 * m + (1 - BETA1) * grad).reshape(rows, columns)
    x = x.T if rows > columns else x
    x = x / ((x * x).sum() ** 0.5 + 1e-12)
    for _ in range(5):
        xx = x @ x.T
        y = xx @ x
        x = 3.4445 * x - 4.7750 * y + 2.0315 * (xx @ y)
    x = x.T if rows > columns else x
    return x.reshape(m.shape) * max(1, rows / columns) ** 0.5


def gram_direction(m, grad, stream=None):
    """
    muon_direction() in MLX with less work ("Gram Newton-Schulz",
    https://tridao.me/blog/2026/gram-newton-schulz/). Every round multiplies x by a
    polynomial of x·xᵀ, which is small for a wide x. So the rounds are done on x·xᵀ
    alone and x is multiplied by the outcome. That is done after three rounds and
    again at the end, to keep rounding errors small.
    """
    with mx.stream(stream or mx.default_stream(mx.default_device())):
        rows, columns = m.shape[0], int(np.prod(m.shape[1:]))
        x = (BETA1 * m + (1 - BETA1) * grad).reshape(rows, columns)
        x = x.T if rows > columns else x
        x = x / (mx.sqrt((x * x).sum()) + 1e-12)
        one = mx.eye(x.shape[0])
        for rounds in (3, 2):
            xx, product = x @ x.T, None
            for i in range(rounds):
                square = xx @ xx
                factor = 3.4445 * one - 4.7750 * xx + 2.0315 * square
                product = factor if product is None else factor @ product
                if i < rounds - 1:
                    xx = factor @ (3.4445 * xx - 4.7750 * square + 2.0315 * (xx @ square))
            x = product @ x
        x = x.T if rows > columns else x
        return x.reshape(m.shape) * max(1, rows / columns) ** 0.5


def average_share(cfg: Config, step: int) -> float:
    """How much of the old average stays after this update; less at first, so that the start is soon forgotten."""
    return min(cfg.average_decay, step / (step + 10))


class TorchLearner:
    """Both jobs of the network, written plainly in PyTorch."""

    def __init__(self, cfg: Config, device: str):
        self.name = device
        self._cfg = cfg
        self._net = DQN(cfg).to(device)
        self._flat = flatten_parameters(self._net)
        self._adam = torch.optim.Adam([self._flat], lr=cfg.learning_rate, betas=(BETA1, BETA2), eps=cfg.adam_eps)
        self._average = self._flat.detach().clone()
        self._parts, start = [], 0  # (slice, shape) of the matrices that Muon updates
        shapes = [p.shape for p in self._net.parameters()]
        for i, shape in enumerate(shapes):
            if uses_muon(cfg, i, shape, len(shapes)):
                self._parts.append((slice(start, start + shape.numel()), shape))
            start += shape.numel()
        self._steps = 0
        self._loss = None

    def load(self, weights, m, v, steps: int, average=None):
        self._steps = int(steps)
        self._flat.data.copy_(torch.from_numpy(weights))
        self._average.copy_(torch.from_numpy(weights if average is None else average))
        self._adam.state[self._flat] = {
            "step": torch.tensor(float(steps)),
            "exp_avg": torch.from_numpy(m).to(self._flat.device, copy=True),
            "exp_avg_sq": torch.from_numpy(v).to(self._flat.device, copy=True)}

    def state(self) -> list[np.ndarray]:
        adam = self._adam.state[self._flat]
        average = self._average if self._cfg.average_decay else self._flat
        return [x.detach().cpu().numpy().copy() for x in (self._flat, adam["exp_avg"], adam["exp_avg_sq"], average)]

    def _values(self, boards: np.ndarray) -> torch.Tensor:
        boards = torch.from_numpy(boards).to(self._flat.device)
        return self._net(encode_boards_gpu_log2(boards, self._cfg.num_channels))[:, 0]

    @torch.no_grad()
    def play(self, afterstates, points, legal, average: bool = False) -> tuple[np.ndarray, np.ndarray]:
        latest = self._flat.data.clone() if average and self._cfg.average_decay else None
        if latest is not None:
            self._flat.data.copy_(self._average)
        q = torch.from_numpy(points) + self._values(afterstates).reshape(-1, 4).cpu()
        if latest is not None:
            self._flat.data.copy_(latest)
        best, moves = q.masked_fill(~torch.from_numpy(legal), float("-inf")).max(dim=1)
        return moves.numpy(), best.numpy()

    @torch.no_grad()
    def values(self, afterstates) -> np.ndarray:
        return self._values(afterstates).cpu().numpy()

    def learn(self, afterstates, targets, learning_rate: float):
        self._adam.param_groups[0]["lr"] = learning_rate
        loss = F.mse_loss(self._values(afterstates), torch.from_numpy(targets).to(self._flat.device))
        self._flat.grad.zero_()
        loss.backward()
        self._steps += 1
        before = [self._flat.data[part].clone() for part, _ in self._parts]
        self._adam.step()
        rate = self._cfg.muon_rate * learning_rate / self._cfg.learning_rate
        for old, (part, shape) in zip(before, self._parts):  # Adam's step is replaced by Muon's
            m = self._adam.state[self._flat]["exp_avg"][part].reshape(shape)
            step = muon_direction(m, self._flat.grad[part].reshape(shape))
            self._flat.data[part] = old - rate * step.flatten()
        if self._cfg.average_decay:
            self._average.lerp_(self._flat.data, 1 - average_share(self._cfg, self._steps))
        self._loss = loss.detach()

    def loss(self) -> float:
        return float(self._loss)


class PublishedLayout(mlx_learner.Layout):
    """Flat PyTorch vector ↔ the arrays MlxLearner uses, for the networks CNN22 and "attention"."""

    def __init__(self, cfg: Config):
        if cfg.network == "attention":
            self.parts = [("plain", tuple(p.shape)) for p in DQN(cfg).parameters()]
            return
        a, b, c, d = cfg.published_sizes()
        self.parts = [("conv", (a, cfg.num_channels, 2, 2)), ("plain", (a,)),
                      ("conv", (b, a, 2, 2)), ("plain", (b,)),
                      ("flattened", (c, b, 2, 2)), ("plain", (c,)),
                      ("plain", (d, c)), ("plain", (d,)), ("plain", (1, d)), ("plain", (1,))]


def attention_values(weights, boards):
    """model.BoardAttention.forward in MLX, for (N, 4, 4) log2 boards → (N,)."""
    heads, cells = BoardAttention.HEADS, BoardAttention.CELLS
    n, d = len(boards), weights[0].shape[1]

    def norm(x):
        return mx.fast.layer_norm(x, None, None, mlx_learner.NORM_EPS)

    x = weights[0][boards.reshape(n, cells)] + weights[1]
    for start in range(2, 2 + 8 * BoardAttention.ROUNDS, 8):
        query, key, value, out, habit, widen, bias, narrow = weights[start:start + 8]
        q, k, v = ((norm(x) @ w.T).reshape(n, cells, heads, -1).transpose(0, 2, 1, 3) for w in (query, key, value))
        seen = mx.fast.scaled_dot_product_attention(norm(q), norm(k), v, scale=(d // heads) ** -0.5,
                                                    mask=habit.reshape(1, heads, cells, cells))
        x = x + seen.transpose(0, 2, 1, 3).reshape(n, cells, d) @ out.T
        x = x + mx.maximum(norm(x) @ widen.T + bias, 0) @ narrow.T
    keep, keep_bias, w1, b1, w2, b2 = weights[-6:]
    x = mx.maximum(norm(x) @ keep.T + keep_bias, 0).reshape(n, -1)
    return (mx.maximum(norm(x) @ w1.T + b1, 0) @ w2.T + b2)[:, 0]


class MlxLearner:
    """TorchLearner in MLX. learn() returns at once; the GPU works while the CPU plays on."""

    name = "mlx"

    def __init__(self, cfg: Config):
        self._layout = PublishedLayout(cfg)
        self._state = self._loss = None
        self._steps = 0
        self._cfg = cfg
        one_hot = mx.eye(cfg.num_channels)

        def cnn22_values(weights, boards):
            """model.DQN.forward for (N, 4, 4) log2 boards → (N,)."""
            n, x = len(boards), one_hot[boards]
            for i in (0, 2):  # convolutions as matrix products, which have the faster gradient
                x = mx.concatenate([x[:, :-1, :-1], x[:, :-1, 1:], x[:, 1:, :-1], x[:, 1:, 1:]], axis=-1)
                side, filters = x.shape[1], weights[i].shape[0]
                x = mx.addmm(weights[i + 1], x.reshape(n * side * side, -1), weights[i].reshape(filters, -1).T)
                x = mx.maximum(x, 0).reshape(n, side, side, filters)
            x = x.reshape(n, -1)
            for i in (4, 6):
                if cfg.layer_norm:
                    x = mx.fast.layer_norm(x, None, None, mlx_learner.NORM_EPS)
                x = mx.maximum(mx.addmm(weights[i + 1], x, weights[i].T), 0)
            return mx.addmm(weights[9], x, weights[8].T)[:, 0]

        values = attention_values if cfg.network == "attention" else cnn22_values
        # The full-size network is big enough to give the CPU's matrix unit a part, beside the GPU's.
        big = cfg.network == "cnn22" and cfg.network_width >= 1
        self.cpu_share, on_cpu = (0.6, (2, 6)) if big else (0.0, ())

        def direction(i, m, grad):
            if cfg.network == "attention":
                return muon_direction(m, grad)
            return gram_direction(m, grad, mx.cpu if i in on_cpu else None)

        def play(weights, afterstates, points, legal):
            q = points + values(weights, afterstates).reshape(-1, 4)
            q = mx.where(legal, q, -mx.inf)
            return mx.argmax(q, axis=1), q.max(axis=1)

        def learn(weights, m, v, average, afterstates, targets, rate, v_scale, muon_rate, keep):
            def mean_squared_error(weights):
                return mx.square(values(weights, afterstates) - targets).mean()
            loss, grads = mx.value_and_grad(mean_squared_error)(weights)
            m = [BETA1 * a + (1 - BETA1) * g for a, g in zip(m, grads)]
            v = [BETA2 * a + (1 - BETA2) * mx.square(g) for a, g in zip(v, grads)]
            weights = [w - muon_rate * direction(i, a, g) if uses_muon(cfg, i, w.shape, len(weights))
                       else w - rate * a / (mx.sqrt(b) * v_scale + cfg.adam_eps)
                       for i, (w, a, b, g) in enumerate(zip(weights, m, v, grads))]
            if cfg.average_decay:
                average = [keep * a + (1 - keep) * w for a, w in zip(average, weights)]
            return (weights, m, v, average), loss

        self._play, self._learn, self._values = mx.compile(play), mx.compile(learn), mx.compile(values)

    def load(self, weights, m, v, steps: int, average=None):
        average = weights if average is None else average
        self._state = tuple(self._layout.split(mx.array(x)) for x in (weights, m, v, average))
        mx.eval(self._state)
        self._steps = int(steps)

    def state(self) -> list[np.ndarray]:
        weights, m, v, average = self._state
        return [np.array(self._layout.join(arrays))
                for arrays in (weights, m, v, average if self._cfg.average_decay else weights)]

    def play(self, afterstates, points, legal, average: bool = False) -> tuple[np.ndarray, np.ndarray]:
        weights = self._state[3 if average and self._cfg.average_decay else 0]
        moves, best = self._play(weights, *(mx.array(x) for x in (afterstates, points, legal)))
        mx.eval(moves, best)
        return np.array(moves).astype(np.int64), np.array(best)

    def values(self, afterstates) -> np.ndarray:
        """Values of any number of boards, in parts of one size: the GPU prepares new code for every other size."""
        n, size = len(afterstates), 1024
        full = np.zeros((-(-n // size) * size, 4, 4), afterstates.dtype)
        full[:n] = afterstates
        parts = [self._values(self._state[0], mx.array(full[i:i + size])) for i in range(0, len(full), size)]
        mx.eval(parts)
        return np.concatenate([np.array(p) for p in parts])[:n] if parts else np.zeros(0, np.float32)

    def score(self, listing: shared_corners.Listing):
        """The best moves of a listing by the latest weights."""
        listing.score(self._state[0], self._cfg.reward_scale, self.cpu_share)

    def learn(self, afterstates, targets, learning_rate: float):
        self._steps = t = self._steps + 1
        self._state, self._loss = self._learn(
            *self._state, mx.array(afterstates), mx.array(targets),
            mx.array(learning_rate / (1 - BETA1 ** t), mx.float32), mx.array((1 - BETA2 ** t) ** -0.5, mx.float32),
            mx.array(self._cfg.muon_rate * learning_rate / self._cfg.learning_rate, mx.float32),
            mx.array(average_share(self._cfg, t), mx.float32))
        mx.async_eval(self._state, self._loss)

    def loss(self) -> float:
        return float(self._loss)


class PublishedAgent:
    learns_once = True
    epsilon = 0.0

    def __init__(self, cfg: Config):
        cfg.check()
        self.cfg = cfg
        device = cfg.device
        if device == "auto":
            device = ("mlx" if mx is not None and mx.metal.is_available() else
                      "mps" if torch.backends.mps.is_available() else
                      "cuda" if torch.cuda.is_available() else "cpu")
        self.learner = MlxLearner(cfg) if device == "mlx" else TorchLearner(cfg, device)
        self.learns_on = self.learner.name
        print(f"Using device: {self.learns_on}")

        self._net = DQN(cfg).requires_grad_(False)  # PyTorch copy for checkpoints, tests and replays
        self._flat = flatten_parameters(self._net)
        zeros = np.zeros(len(self._flat), np.float32)
        self.learner.load(self._flat.detach().numpy(), zeros, zeros, 0)

        self._lr_factor = build_lr_lambda(cfg)
        self.replay_buffer = FreshMoves()  # (afterstate, target) pairs waiting for a full batch
        self._previous = np.zeros(cfg.num_envs, np.uint64)  # last afterstate of every game …
        self._waiting = np.zeros(cfg.num_envs, bool)        # … that has no target yet
        self._best = np.zeros(cfg.num_envs, np.float32)     # q of the move just chosen
        self._listing = self._ended = None
        if self.learns_on == "mlx" and shared_corners.can_score(cfg):
            self._listing, self._ended = (shared_corners.Listing(cfg.num_envs) for _ in range(2))
        self.total_steps = 0
        self.train_steps = 0
        self.last_loss = 0.0
        self._loss_due = False

    @property
    def current_lr(self) -> float:
        return self.cfg.learning_rate * self._lr_factor(self.train_steps)

    # ── Playing ──────────────────────────────────────────────────

    def _seen(self, boards: np.ndarray) -> np.ndarray:
        """Packed boards → (N, 4, 4) log2 boards as the network gets them."""
        return unpack(one_view(boards) if self.cfg.one_view else boards)

    def _play(self, afterstates, merge_scores, legal, average=False):
        points = merge_scores.astype(np.float32) * self.cfg.reward_scale
        return self.learner.play(self._seen(afterstates), points.astype(np.float32), legal, average)

    def select_actions(self, game: FastGame2048) -> np.ndarray:
        """Best move (N,) in every game; remembers how good each one looked."""
        if self._listing is not None:
            return self._select_and_average(game.boards)
        moves, self._best = self._play(game.afterstates, game.merge_scores, game.legal, self.cfg.practice_average)
        return moves

    def _select_and_average(self, boards: np.ndarray) -> np.ndarray:
        """
        select_actions() with shared_corners.py. With full_width the board of a game is
        one of those that could follow its last afterstate, so the targets come with it.
        """
        listing = self._listing
        follows = self._waiting if self.cfg.full_width else np.zeros(len(boards), bool)
        order = np.concatenate([np.flatnonzero(follows), np.flatnonzero(~follows)])
        n = int(follows.sum())
        listing.list(self._previous[order[:n]], boards[order[:n]], boards[order[n:]])
        played = listing.played[:len(boards)]
        if (played < 0).any():
            raise ValueError("these games did not follow from the moves stored last")
        self.learner.score(listing)
        moves, self._best = np.zeros(len(boards), np.int64), np.zeros(len(boards), np.float32)
        moves[order], self._best[order] = listing.moves[played], listing.q[played]
        return moves

    def best_moves(self, boards_log2: np.ndarray) -> np.ndarray:
        """Policy.best_moves of acting_net for test games, on the same device as the training."""
        n = len(boards_log2)
        size = 1 << max(5, (n - 1).bit_length())  # few different sizes: the GPU prepares new code for each
        boards = np.zeros(size, np.uint64)
        boards[:n] = pack(boards_log2)
        afterstates, merge_scores = expand(boards)
        return self._play(afterstates, merge_scores, afterstates != boards[:, None], average=True)[0][:n]

    def select_action(self, board: np.ndarray, depth: int = 0) -> int:
        """Best move for one raw board (replays)."""
        from policy import Policy
        return Policy(self.acting_net, self.cfg, "cpu").select_action(board, depth=depth)

    def store_batch(self, afterstates, rewards, boards, dones):
        """
        One move from every game, chosen by select_actions() just before. The
        points are already part of the values it remembered.
        """
        n, over = np.flatnonzero(self._waiting), np.flatnonzero(dones)
        if self.cfg.full_width:
            ended = afterstates[over]
            if self._listing is not None:
                self._ended.list(ended, ended, ended[:0])
                self.learner.score(self._ended)
                targets = np.concatenate([self._listing.averages(), self._ended.averages()])
            else:
                targets = self._full_width(np.concatenate([self._previous[n], ended]))
            self._push(np.concatenate([self._previous[n], ended]), targets)
        else:
            self._push(self._previous[n], self._best[n])
            self._push(afterstates[over], np.zeros(len(over), np.float32))
        self._previous, self._waiting = afterstates.copy(), ~dones
        self.total_steps += len(afterstates)

    def _full_width(self, afterstates: np.ndarray) -> np.ndarray:
        """The average q of the best move over every tile that could come next, by the latest weights."""
        if not len(afterstates):
            return np.zeros(0, np.float32)
        boards, chances, first = next_boards(afterstates)
        after, merge_scores = expand(boards)
        legal = after != boards[:, None]
        # Many tiles lead to the same afterstate: tiles in one gap slide together, and views may count as one.
        different, which = np.unique(one_view(after[legal]) if self.cfg.one_view else after[legal], return_inverse=True)
        q = np.full(after.shape, -np.inf)
        q[legal] = merge_scores[legal] * self.cfg.reward_scale + self.learner.values(unpack(different))[which]
        best = np.where(legal.any(axis=1), q.max(axis=1), 0.0)
        return np.add.reduceat(chances * best, first).astype(np.float32)

    def _push(self, afterstates, targets):
        nothing = np.zeros(len(targets), bool)
        self.replay_buffer.push(afterstates, targets, nothing, nothing)

    # ── Learning ─────────────────────────────────────────────────

    def prepare_next_batch(self):
        pass

    def start_train_step(self, with_loss: bool = False):
        afterstates, targets, _, _ = self.replay_buffer.take(self.cfg.batch_size)
        self.learner.learn(self._seen(afterstates), targets, self.current_lr)
        self.train_steps += 1
        self._loss_due = with_loss or self.train_steps % LOSS_EVERY == 0

    def finish_train_step(self) -> float | None:
        """The loss of the last update when it is due, else None."""
        if not self._loss_due:
            return None
        self._loss_due = False
        self.last_loss = self.learner.loss()
        return self.last_loss

    # ── Saving ───────────────────────────────────────────────────

    @property
    def acting_net(self) -> DQN:
        """The network to play with, in PyTorch on the CPU: the average of recent weights if there is one, else the latest."""
        self._flat.data.copy_(torch.from_numpy(self.learner.state()[3]))
        return self._net

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        latest, m, v, _ = self.learner.state()
        torch.save({"online_net": self.acting_net.state_dict(), "adam_m": torch.from_numpy(m),
                    "adam_v": torch.from_numpy(v), "latest": torch.from_numpy(latest), "total_steps": self.total_steps,
                    "train_steps": self.train_steps, "config": self.cfg.to_dict()}, path)

    def load(self, path: str):
        """Continue from a checkpoint saved by save(), with new games."""
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if "adam_m" not in saved:
            raise ValueError(f"{path} was not saved by the published version")
        self._net.load_state_dict(saved["online_net"])
        self.total_steps, self.train_steps = saved["total_steps"], saved["train_steps"]
        average = self._flat.detach().numpy()
        latest = saved["latest"].numpy() if "latest" in saved else average
        self.learner.load(latest, saved["adam_m"].numpy(), saved["adam_v"].numpy(), self.train_steps, average)
