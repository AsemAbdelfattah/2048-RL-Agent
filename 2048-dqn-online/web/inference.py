"""
Lightweight inference-only agent for the 2048 DQN web app.

Loads only the online network — no replay buffer, optimizer, or target net.
Memory footprint: ~2.4MB checkpoint + PyTorch runtime.
"""

import sys
import os

import numpy as np
import torch

# Add parent dir so we can import game/model/config
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from model import DQN, encode_boards_batch_fast
from game import Game2048


class InferenceAgent:
    def __init__(self, checkpoint_path: str):
        self.cfg = Config()
        self.cfg.device = "cpu"
        self.device = torch.device("cpu")

        self.online_net = DQN(self.cfg).to(self.device)
        self.online_net.eval()

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.online_net.load_state_dict(checkpoint["online_net"])
        print(f"Loaded inference model from {checkpoint_path}")

    def select_action(self, board: np.ndarray, legal_actions: list[int]) -> int:
        """Choose an action using afterstate V-network evaluation."""
        result = self.select_action_detailed(board, legal_actions)
        return result["action"]

    def select_action_detailed(self, board: np.ndarray, legal_actions: list[int]) -> dict:
        """Choose an action and return quantile distributions for all evaluated actions."""
        # Filter out DOWN unless it's the only legal move
        no_down = [a for a in legal_actions if a != 2]
        pool = no_down if no_down else legal_actions

        # Compute afterstates for each legal action
        afterstate_boards = []
        valid_actions = []
        for a in pool:
            afterstate, _score = Game2048._move(board, a)
            if not np.array_equal(afterstate, board):
                afterstate_boards.append(afterstate)
                valid_actions.append(a)

        if not afterstate_boards:
            return {"action": pool[0], "quantiles": {}, "values": {}}

        # Batch encode and forward through V-network
        states_t = encode_boards_batch_fast(
            np.array(afterstate_boards), self.cfg.num_channels
        ).to(self.device)

        with torch.no_grad():
            raw_v = self.online_net(states_t)  # shape: (N, 51) for QR-DQN
            if raw_v.dim() == 2 and raw_v.shape[1] > 1:
                values = raw_v.mean(dim=1)  # QR-DQN: mean over quantiles
                quantiles_data = raw_v.cpu().numpy().tolist()
            else:
                values = raw_v.squeeze(1)
                quantiles_data = [[v] for v in raw_v.cpu().numpy().tolist()]

        # Build quantiles dict (action -> list of 51 quantile values)
        quantiles = {}
        mean_values = {}
        for i, a in enumerate(valid_actions):
            quantiles[a] = quantiles_data[i]
            mean_values[a] = float(values[i].item())

        # Apply directional bias for UP/RIGHT
        bias = self.cfg.move_bias_strength
        for i, a in enumerate(valid_actions):
            if bias > 0 and a in (0, 1):
                values[i] += bias

        chosen = valid_actions[int(values.argmax().item())]

        # Include biased values for display
        biased_values = {}
        for i, a in enumerate(valid_actions):
            biased_values[a] = float(values[i].item())

        return {
            "action": chosen,
            "quantiles": quantiles,
            "values": mean_values,
            "biased_values": biased_values,
        }
