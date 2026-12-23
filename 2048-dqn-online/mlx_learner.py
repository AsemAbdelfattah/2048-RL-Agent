"""
The learning step of the hint-free version on Apple's GPU, written in MLX.

It computes the same update as DQNAgent does with PyTorch: pick each next move
with the online network, value it with the target network, move the online
network towards the targets (board_total.py) with clipped Adam, then let the
target network follow. MLX compiles all of that into one piece, where PyTorch
hands the GPU a few hundred separate small jobs per update. On an M1 Pro that
makes an update 2.4× faster.

DQNAgent owns the networks in PyTorch form, which is also what checkpoints
hold, so a run can move between the two versions with --resume.

Everything passes in and out as flat vectors in the order of
DQN.parameters(). Inside, weights are kept channels last, as MLX wants them.
"""

import numpy as np

import board_total
from config import Config

try:
    import mlx.core as mx
except ImportError:  # not Apple Silicon, or not installed
    mx = None

BETA1, BETA2, EPS = 0.9, 0.999, 1e-8   # torch.optim.Adam's defaults
NORM_EPS = 1e-5                        # nn.LayerNorm's default


def why_not(cfg: Config) -> str | None:
    """Why this learner cannot be used here with these settings, or None if it can."""
    if mx is None or not mx.metal.is_available():
        return "needs Apple Silicon and the mlx package"
    if cfg.value_target != "board_total":
        return "only learns value_target='board_total'"
    if cfg.network != "conv3":
        return "only knows network='conv3'"
    if cfg.use_noisy_nets or cfg.fc_dropout > 0:
        return "has no NoisyNets or dropout"
    return None


class Layout:
    """Translates between a flat PyTorch vector and the list of arrays used here."""

    def __init__(self, cfg: Config):
        c, hidden, hidden_2 = cfg.conv_filters, cfg.fc_hidden, cfg.fc_hidden_2
        self.filters = c
        self.parts = []  # (kind, PyTorch shape)
        for channels, side in ((cfg.num_channels, 3), (c, 2), (c, 3)):
            self.parts += [("conv", (c, channels, 2, 2)), ("plain", (c,)),
                           ("norm", (c, side, side)), ("norm", (c, side, side))]
        self.parts += [("flattened", (hidden, c, 3, 3)), ("plain", (hidden,)),
                       ("plain", (hidden_2, hidden)), ("plain", (hidden_2,)),
                       ("plain", (board_total.OUTPUTS, hidden_2)), ("plain", (board_total.OUTPUTS,))]

    def split(self, flat):
        arrays, start = [], 0
        for kind, shape in self.parts:
            end = start + int(np.prod(shape))
            x = flat[start:end].reshape(shape)
            if kind in ("conv", "flattened"):
                x = x.transpose(0, 2, 3, 1)
            elif kind == "norm":
                x = x.transpose(1, 2, 0).flatten()
            arrays.append(x.reshape(shape[0], -1) if kind == "flattened" else x)
            start = end
        if start != len(flat):
            raise ValueError(f"expected {start:,} weights, got {len(flat):,}")
        return arrays

    def join(self, arrays):
        flat = []
        for (kind, shape), x in zip(self.parts, arrays):
            if kind in ("conv", "flattened"):
                x = x.reshape(shape[0], *shape[2:], shape[1]).transpose(0, 3, 1, 2)
            elif kind == "norm":
                x = x.reshape(*shape[1:], shape[0]).transpose(2, 0, 1)
            flat.append(x.flatten())
        return mx.concatenate(flat)


def _build_functions(cfg: Config, layout: Layout):
    """The whole update, and the choice of moves, as one compiled function each."""
    marks = mx.array(board_total.MARKS.numpy())
    widths = mx.array(board_total.WIDTHS.numpy())
    tiles = mx.array([0.0] + [2.0 ** k for k in range(1, cfg.num_channels)])
    one_hot = mx.eye(cfg.num_channels)
    size = cfg.batch_size

    def network(weights, boards):
        """model.DQN.forward for (N, 4, 4) log2 boards → (N, OUTPUTS)."""
        x = one_hot[boards]
        for i in range(3):
            kernel, bias, norm, norm_bias = weights[4 * i:4 * i + 4]
            x = mx.conv2d(x, kernel, padding=1 if i == 2 else 0) + bias
            shape = x.shape
            x = mx.fast.layer_norm(x.reshape(shape[0], -1), norm, norm_bias, NORM_EPS)
            x = mx.maximum(x, 0).reshape(shape)
        x = x.reshape(x.shape[0], -1)
        for i in (12, 14):
            x = mx.maximum(mx.addmm(weights[i + 1], x, weights[i].T), 0)
        return mx.addmm(weights[17], x, weights[16].T)

    def reached(boards):
        return tiles[boards].sum(axis=(1, 2))[:, None] >= marks

    def step(online, target, m, v, boards, candidates, alive, sample_weights, rate, v_scale):
        now, following = boards[:size], boards[size:]

        # Targets: the online network picks the next move, the target network values it
        playable = following[candidates]
        chances = mx.where(reached(playable), 1.0, mx.sigmoid(network(online, playable)))
        scores = mx.full((4 * size,), -mx.inf)
        scores[candidates] = chances @ widths
        best = mx.argmax(scores.reshape(size, 4), axis=1)
        chosen = following[4 * mx.arange(size) + best]
        goal = mx.where(reached(chosen), 1.0, mx.sigmoid(network(target, chosen)) * alive[:, None])

        still_open = mx.logical_not(reached(now)).astype(mx.float32)

        def loss_of(weights):
            out = network(weights, now)
            entropy = ((mx.logaddexp(out, 0.0) - goal * out) * still_open).sum(axis=1) / board_total.PER_DOUBLING
            errors = (mx.abs(mx.sigmoid(out) - goal) * still_open) @ widths
            return (sample_weights * entropy).mean(), errors

        (loss, errors), grads = mx.value_and_grad(loss_of)(online)

        norm = mx.sqrt(sum(mx.square(g).sum() for g in grads))
        clip = mx.minimum(cfg.max_grad_norm / (norm + 1e-6), 1.0)
        grads = [g * clip for g in grads]
        m = [BETA1 * a + (1 - BETA1) * g for a, g in zip(m, grads)]
        v = [BETA2 * a + (1 - BETA2) * mx.square(g) for a, g in zip(v, grads)]
        online = [w - rate * a / (mx.sqrt(b) * v_scale + EPS) for w, a, b in zip(online, m, v)]
        target = [t + cfg.tau * (w - t) for t, w in zip(target, online)]
        return (online, target, m, v), errors, loss, layout.join(online)

    def best_moves(weights, afterstates, legal):
        boards = afterstates.reshape(-1, 4, 4)
        chances = mx.where(reached(boards), 1.0, mx.sigmoid(network(weights, boards)))
        return mx.argmax(mx.where(legal, (chances @ widths).reshape(-1, 4), -mx.inf), axis=1)

    return mx.compile(step), mx.compile(best_moves)


class MlxLearner:
    """Holds the online and target networks and Adam's state on the GPU."""

    def __init__(self, cfg: Config):
        reason = why_not(cfg)
        if reason:
            raise ValueError(f"device='mlx' {reason}")
        self._layout = Layout(cfg)
        self._step, self._best_moves = _build_functions(cfg, self._layout)
        self._state = None
        self._running = None
        self.adam_steps = 0

    @property
    def loaded(self) -> bool:
        return self._state is not None

    def load(self, online, target, m, v, adam_steps: int):
        """Take over from these flat vectors: both networks and Adam's two averages."""
        self._state = tuple(self._layout.split(mx.array(np.asarray(x))) for x in (online, target, m, v))
        mx.eval(self._state)
        self._running = None
        self.adam_steps = int(adam_steps)

    def state(self) -> list[np.ndarray]:
        """Online weights, target weights and Adam's two averages as flat vectors."""
        return [np.array(self._layout.join(arrays)) for arrays in self._state]

    def best_moves(self, afterstates, legal) -> np.ndarray:
        """Best move of the newest online network for (N, 4, 4, 4) afterstates and (N, 4) legal moves."""
        return np.array(self._best_moves(self._state[0], mx.array(afterstates), mx.array(legal))).astype(np.int64)

    def start(self, boards, candidates, alive, sample_weights, learning_rate: float):
        """Hand the GPU one update and return without waiting."""
        t = self.adam_steps + 1
        rate = learning_rate / (1 - BETA1 ** t)
        v_scale = (1 - BETA2 ** t) ** -0.5
        self._state, *results = self._step(
            *self._state, *(mx.array(x) for x in (boards, candidates, alive, sample_weights)),
            mx.array(rate, mx.float32), mx.array(v_scale, mx.float32))
        self._running = results
        self.adam_steps = t
        mx.async_eval(self._state, results)

    def finish(self) -> tuple[np.ndarray, float, np.ndarray]:
        """Wait for the update; returns the error per sample, the loss and the new online weights."""
        errors, loss, online = self._running
        self._running = None
        mx.eval(self._state, errors, loss, online)
        return np.array(errors), float(loss), np.array(online)
