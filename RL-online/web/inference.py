"""
Inference wrapper for the web app: loads the player once and picks moves.

The move rules and lookahead live in policy.py and are shared with
evaluate.py, so the web AI plays exactly like the measured one.
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from policy import RelayPolicy, load_policy  # noqa: E402

# Requests are served by several threads; keep torch from oversubscribing cores.
torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))


class InferenceAgent:
    def __init__(self, path: str, depth: int = 0):
        """path: a folder with a relay, or a single checkpoint."""
        self.policy = load_policy(path, device="cpu")
        if depth and isinstance(self.policy, RelayPolicy):
            raise ValueError("the relay plays without lookahead (depth 0)")
        self.depth = depth

    def select_action(self, board: np.ndarray) -> int:
        """Best move for a raw 4×4 board, or -1 if no move is legal."""
        return self.policy.select_action(board, depth=self.depth)

    def move_scores(self, board: np.ndarray) -> dict[int, float]:
        """The score of each move the rules allow; select_action plays the highest."""
        return self.policy.move_scores(board, depth=self.depth)

    def explain(self, board: np.ndarray) -> dict:
        """A relay: which network is playing. A single network: what it predicts for each move."""
        return self.policy.explain(board)
