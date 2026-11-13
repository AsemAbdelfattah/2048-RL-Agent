"""
Record and save game replays for the web viewer.

Usage:
    python replay.py                        # generate replays from all checkpoints
    python replay.py checkpoints/dqn_ep500.pt  # single checkpoint

As a library:
    from replay import record_replay
    data = record_replay(agent, env)        # returns dict ready for JSON
"""

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

from config import Config
from game import Game2048, ACTION_NAMES
from agent import DQNAgent


def record_replay(agent: DQNAgent, env: Game2048, episode: int = 0) -> dict:
    """
    Play one full game with ε=0 and record every board state.

    Returns a dict suitable for json.dump().
    """
    # Force pure exploitation (no random moves)
    saved_steps = agent.total_steps
    agent.total_steps = agent.cfg.epsilon_decay_steps + 1

    board = env.reset()
    steps = []

    # Record initial board
    steps.append({
        "board": board.astype(int).tolist(),
        "action": None,
        "action_name": "Start",
        "reward": 0,
        "score": 0,
        "max_tile": int(board.max()),
    })

    done = False
    while not done:
        legal_actions = env.get_legal_actions()
        if not legal_actions:
            break

        action = agent.select_action(board, legal_actions)
        board, reward, done, info = env.step(action)

        steps.append({
            "board": board.astype(int).tolist(),
            "action": action,
            "action_name": ACTION_NAMES[action],
            "reward": float(reward),
            "score": int(env.score),
            "max_tile": int(board.max()),
        })

    # Restore original step count so training isn't affected
    agent.total_steps = saved_steps

    return {
        "episode": episode,
        "steps": steps,
        "final_score": int(env.score),
        "final_max_tile": int(env.board.max()),
        "total_moves": len(steps) - 1,  # subtract the initial "Start" step
    }


def generate_replays_from_checkpoints(
    checkpoint_dir: str = "checkpoints",
    replay_dir: str = "replays",
    max_replays: int = 50,
    specific_checkpoint: str | None = None,
):
    """
    Scan checkpoint dir and generate replay JSONs for evenly-spaced milestones.
    """
    cfg = Config()
    Path(replay_dir).mkdir(parents=True, exist_ok=True)

    if specific_checkpoint:
        # Single checkpoint mode
        checkpoints = [specific_checkpoint]
    else:
        # Find all checkpoints
        if not os.path.isdir(checkpoint_dir):
            print(f"No checkpoint directory found at {checkpoint_dir}")
            return

        all_ckpts = sorted(
            [f for f in os.listdir(checkpoint_dir) if f.endswith(".pt")],
            key=lambda f: _extract_episode(f),
        )

        if not all_ckpts:
            print(f"No .pt files found in {checkpoint_dir}")
            return

        # Pick up to max_replays evenly spaced
        if len(all_ckpts) <= max_replays:
            checkpoints = [os.path.join(checkpoint_dir, f) for f in all_ckpts]
        else:
            indices = np.linspace(0, len(all_ckpts) - 1, max_replays, dtype=int)
            checkpoints = [os.path.join(checkpoint_dir, all_ckpts[i]) for i in indices]

    env = Game2048(size=cfg.board_size)
    agent = DQNAgent(cfg)

    for ckpt_path in checkpoints:
        episode = _extract_episode(os.path.basename(ckpt_path))
        out_path = os.path.join(replay_dir, f"replay_ep{episode}.json")

        # Skip if replay already exists
        if os.path.exists(out_path):
            print(f"  Skipping ep {episode} (replay exists)")
            continue

        print(f"  Recording replay for episode {episode}...")
        agent.load(ckpt_path)
        replay_data = record_replay(agent, env, episode=episode)

        with open(out_path, "w") as f:
            json.dump(replay_data, f)

        print(f"    → {out_path}  (score: {replay_data['final_score']}, "
              f"max tile: {replay_data['final_max_tile']}, "
              f"moves: {replay_data['total_moves']})")

    print(f"\nDone! Replays saved to {replay_dir}/")
    print(f"Run `python serve.py` to view them in the browser")


def _extract_episode(filename: str) -> int:
    """Extract episode number from a checkpoint filename like 'dqn_ep500.pt'."""
    match = re.search(r"ep(\d+)", filename)
    if match:
        return int(match.group(1))
    if "final" in filename:
        return 999_999  # sort last
    return 0


if __name__ == "__main__":
    ckpt = sys.argv[1] if len(sys.argv) > 1 else None
    generate_replays_from_checkpoints(specific_checkpoint=ckpt)
