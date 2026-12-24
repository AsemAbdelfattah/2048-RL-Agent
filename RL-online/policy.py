"""
Greedy move selection for evaluation, replays and the web app.

One implementation, used everywhere a trained network picks a move:

    policy = Policy.load("checkpoint/model.pt")
    action = policy.select_action(board)            # board: raw 4×4 tile values
    action = policy.select_action(board, depth=1)   # + one ply of expectimax

    relay = load_policy("checkpoint/relay")         # a folder of networks that take turns

depth=0 scores each move from the network alone. depth=1 also averages over
every possible tile spawn after the move and assumes the best reply, which
costs a few hundred network evaluations per move (~3 ms on one M1 Pro core)
and plays much better.

Three value formulations are supported (see Config.value_target):
  • "afterstate": Q(s,a) = r(s,a) + γ·V(x(s,a))
  • "board_total": Q(s,a) = expected final sum of all tiles
  • "legacy":     Q(s,a) = V(x(s,a))  — the v1–v10 checkpoints
"""

import json
import os
from copy import deepcopy

import numpy as np
import torch

import board_total
from config import Config, legacy_config
from gpu_game import _SCORE_TABLE_NP, _SLIDE_TABLE_NP, compute_afterstates
from model import DQN, encode_boards_gpu_log2, one_view
from rewards import action_prior, all_action_rewards, board_quality, to_log2

SPAWNS = ((1, 0.9), (2, 0.1))  # (log2 tile, probability): a 2 or a 4


class Policy:
    def __init__(self, net: DQN, cfg: Config, device: str | torch.device = "cpu"):
        cfg.check()
        self.net = net
        self.cfg = cfg
        self.device = torch.device(device)
        self.slide_table = torch.from_numpy(_SLIDE_TABLE_NP).to(self.device)
        self.score_table = torch.from_numpy(_SCORE_TABLE_NP).to(self.device)

    # ── Construction ─────────────────────────────────────────────

    @classmethod
    def load(cls, path: str, device: str = "cpu", **overrides) -> "Policy":
        """Load a checkpoint saved by DQNAgent.save (or an old v1–v10 one)."""
        ckpt = torch.load(path, map_location=device, weights_only=True)
        if "config" in ckpt:
            cfg = Config.from_dict(ckpt["config"])
        else:
            cfg = legacy_config()
            arch = ckpt.get("arch_config", {})
            for key in ("use_noisy_nets", "use_qr_dqn", "num_quantiles", "noisy_sigma"):
                if key in arch:
                    setattr(cfg, key, arch[key])
        for key, value in overrides.items():
            if not hasattr(cfg, key):
                raise AttributeError(f"Config has no field {key!r}")
            setattr(cfg, key, value)
        cfg.device = str(device)
        net = DQN(cfg).to(device)
        net.load_state_dict(ckpt["online_net"])
        net.eval()
        return cls(net, cfg, device)

    @classmethod
    def from_agent_net(cls, net: DQN, cfg: Config, device: str = "cpu") -> "Policy":
        """Snapshot a training network onto `device` (used for in-training evaluation)."""
        snapshot = deepcopy(net).to(device)
        snapshot.eval()
        return cls(snapshot, cfg, device)

    # ── Values ───────────────────────────────────────────────────

    def _outputs(self, afterstates_log2: torch.Tensor) -> torch.Tensor:
        """Raw network outputs for (N, 4, 4) log2 afterstates. Noise off."""
        if self.cfg.one_view:
            afterstates_log2 = one_view(afterstates_log2)
        was_training = self.net.training
        self.net.eval()
        try:
            return self.net(encode_boards_gpu_log2(afterstates_log2, self.cfg.num_channels))
        finally:
            self.net.train(was_training)

    @torch.no_grad()
    def values(self, afterstates_log2: torch.Tensor) -> torch.Tensor:
        """V(x) for (N, 4, 4) log2 afterstates → (N,). Noise off."""
        if afterstates_log2.shape[0] == 0:
            return torch.zeros(0, device=self.device)
        out = self._outputs(afterstates_log2)
        if self.cfg.value_target == "board_total":
            return board_total.score(out, afterstates_log2)
        v = out.float().mean(dim=1)
        if self.cfg.value_target == "afterstate":
            v = v + board_quality(afterstates_log2, self.cfg)
        return v

    def _final_values(self, boards_log2: torch.Tensor) -> torch.Tensor:
        """Value of (N, 4, 4) boards with no legal move → (N,)."""
        if self.cfg.value_target == "board_total":
            return board_total.final_score(boards_log2)
        return torch.zeros(boards_log2.shape[0], device=self.device)

    def _expand(self, boards_log2: torch.Tensor):
        """All 4 afterstates, merge scores and legal masks for (N, 4, 4) boards."""
        after, scores = compute_afterstates(boards_log2, self.slide_table, self.score_table)
        legal = (after != boards_log2.unsqueeze(1)).flatten(2).any(dim=2)
        return after, scores, legal

    @torch.no_grad()
    def move_values(self, boards_log2: torch.Tensor) -> torch.Tensor:
        """
        Depth-0 Q(s, a) for (N, 4, 4) log2 boards → (N, 4), WITHOUT the
        hand-coded prior; illegal moves are −inf.
        """
        n = boards_log2.shape[0]
        after, scores, legal = self._expand(boards_log2)
        v = self.values(after.reshape(n * 4, 4, 4)).reshape(n, 4)
        if self.cfg.value_target == "legacy":
            q = v
        else:
            q = all_action_rewards(scores, self.cfg) + self.cfg.gamma * v
        return torch.where(legal, q, torch.full_like(q, float("-inf")))

    @torch.no_grad()
    def explain(self, board: np.ndarray) -> dict:
        """
        What the network predicts (depth 0) for each move the rules allow on
        one raw 4×4 board, keyed by action:
          quantiles      predicted distribution; empty for networks without quantiles
          values         its mean, Q(s, a)
          biased_values  the mean plus the hand-coded UP/RIGHT bonus
        """
        b = torch.from_numpy(to_log2(np.asarray(board, dtype=np.int64))).to(self.device).unsqueeze(0)
        after, _, legal = self._expand(b)
        q = self.move_values(b)[0]
        prior = action_prior(legal.float(), self.cfg)[0]
        allowed = [a for a in range(4) if prior[a] > -1e5]  # legal, and not a blocked DOWN
        quantiles = {}
        if self.net.num_quantiles > 1:
            out = self._outputs(after[0]).float()
            spread = out - out.mean(dim=1, keepdim=True) + q.unsqueeze(1)
            quantiles = {a: spread[a].tolist() for a in allowed}
        return {
            "quantiles": quantiles,
            "values": {a: q[a].item() for a in allowed},
            "biased_values": {a: (q[a] + prior[a]).item() for a in allowed},
        }

    # ── Action selection ─────────────────────────────────────────

    def select_action(self, board: np.ndarray, depth: int = 0) -> int:
        """Best move for one raw 4×4 board, or -1 if no move is legal."""
        scores = self.move_scores(board, depth)
        return max(scores, key=scores.get) if scores else -1

    def move_scores(self, board: np.ndarray, depth: int = 0) -> dict[int, float]:
        """What select_action compares: the score of each move the rules allow."""
        board_log2 = torch.from_numpy(to_log2(np.asarray(board, dtype=np.int64))).to(self.device)
        if depth == 0:
            scores = self._depth0_scores(board_log2.unsqueeze(0))[0]
        elif depth == 1:
            scores = self._depth1_scores(board_log2)
        else:
            raise ValueError("depth must be 0 or 1")
        return {a: s for a, s in enumerate(scores.tolist()) if s > -1e5}  # drops illegal moves and a blocked DOWN

    def best_moves(self, boards_log2: np.ndarray) -> np.ndarray:
        """select_action without lookahead for (N, 4, 4) log2 boards that all have a legal move → (N,)."""
        boards = torch.from_numpy(boards_log2.astype(np.int64)).to(self.device)
        return self._depth0_scores(boards).argmax(dim=1).cpu().numpy()

    def _depth0_scores(self, boards_log2: torch.Tensor) -> torch.Tensor:
        _, _, legal = self._expand(boards_log2)
        return self.move_values(boards_log2) + action_prior(legal.float(), self.cfg)

    @torch.no_grad()
    def _depth1_scores(self, board_log2: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        after, scores, legal = self._expand(board_log2.unsqueeze(0))
        after, scores, legal = after[0], scores[0], legal[0]
        prior = action_prior(legal.float().unsqueeze(0), cfg)[0]
        if not legal.any():
            return prior

        # Every (move, spawn cell, spawn tile) successor of every legal move.
        successors, owner, probs = [], [], []
        for a in range(4):
            if not legal[a]:
                continue
            empties = (after[a] == 0).nonzero()
            for r, c in empties.tolist():
                for tile, p in SPAWNS:
                    s2 = after[a].clone()
                    s2[r, c] = tile
                    successors.append(s2)
                    owner.append(a)
                    probs.append(p / len(empties))
        succ = torch.stack(successors)
        owner_t = torch.tensor(owner, device=self.device)
        probs_t = torch.tensor(probs, device=self.device, dtype=torch.float32)

        # Best reply from each successor, chosen with the same rules as play.
        q2 = self.move_values(succ)                                   # (K, 4)
        _, _, legal2 = self._expand(succ)
        best = (q2 + action_prior(legal2.float(), cfg)).argmax(dim=1)
        reply = q2.gather(1, best.unsqueeze(1)).squeeze(1)
        reply = torch.where(legal2.any(dim=1), reply, self._final_values(succ))

        expected = torch.zeros(4, device=self.device).index_add_(0, owner_t, probs_t * reply)
        if cfg.value_target != "legacy":
            q = all_action_rewards(scores.unsqueeze(0), cfg)[0] + cfg.gamma * expected
        else:
            # Legacy values include the reward of the move that produced them,
            # so the step reward here is the one those runs trained on:
            # merge reward + Φ(s') − Φ(s), with s' the board after the spawn.
            step = all_action_rewards(scores.unsqueeze(0), cfg)[0]
            shaping = torch.zeros(4, device=self.device).index_add_(
                0, owner_t, probs_t * board_quality(succ, cfg))
            q = step + shaping - board_quality(board_log2.unsqueeze(0), cfg)[0] + cfg.gamma * expected
        return torch.where(legal, q, torch.full_like(q, float("-inf"))) + prior


# ── Networks that take turns ─────────────────────────────────────────

class RelayPolicy:
    """
    The relay of stretches.py for playing only: policies[i] plays from a board
    total of cuts[i - 1] to just below cuts[i]. All moves from a board lead to the
    same total, so one network makes the whole decision. Needs neither numba nor MLX.
    """

    def __init__(self, policies: list[Policy], cuts: list[int]):
        if len(policies) != len(cuts) + 1 or list(cuts) != sorted(set(cuts)):
            raise ValueError("a relay needs rising cuts and one network more than it has cuts")
        self.policies, self.cuts = policies, np.array(cuts, np.int64)

    @classmethod
    def load(cls, folder: str, device: str = "cpu") -> "RelayPolicy":
        """A folder written by `stretches.py export`."""
        with open(os.path.join(folder, "relay.json"), encoding="utf-8") as f:
            relay = json.load(f)
        return cls([Policy.load(os.path.join(folder, name), device) for name in relay["networks"]], relay["cuts"])

    def turn(self, board: np.ndarray) -> int:
        """Which network plays a raw 4×4 board, counted from 0."""
        return int(np.searchsorted(self.cuts, np.sum(board), side="right"))

    def move_scores(self, board: np.ndarray, depth: int = 0) -> dict[int, float]:
        """For each possible move: its points plus the points expected after it."""
        if depth:
            raise ValueError("the relay plays without lookahead (depth 0)")
        policy = self.policies[self.turn(board)]
        return {a: score / policy.cfg.reward_scale for a, score in policy.move_scores(board).items()}

    def select_action(self, board: np.ndarray, depth: int = 0) -> int:
        """Best move for one raw 4×4 board, or -1 if no move is legal."""
        scores = self.move_scores(board, depth)
        return max(scores, key=scores.get) if scores else -1

    def best_moves(self, boards_log2: np.ndarray) -> np.ndarray:
        """select_action for (N, 4, 4) log2 boards that all have a legal move → (N,)."""
        tiles = np.where(boards_log2 > 0, 1 << boards_log2.astype(np.int64), 0)
        turns = np.searchsorted(self.cuts, tiles.sum(axis=(1, 2)), side="right")
        moves = np.zeros(len(boards_log2), np.int64)
        for i in np.unique(turns):
            moves[turns == i] = self.policies[i].best_moves(boards_log2[turns == i])
        return moves

    def explain(self, board: np.ndarray) -> dict:
        """Which network is playing, counted from 1."""
        return {"network": self.turn(board) + 1, "networks": len(self.policies)}


def load_policy(path: str, device: str = "cpu", **overrides) -> Policy | RelayPolicy:
    """A single checkpoint, or a folder with a relay."""
    if not os.path.isdir(path):
        return Policy.load(path, device, **overrides)
    if overrides:
        raise ValueError("a relay has no move rules to change")
    return RelayPolicy.load(path, device)
