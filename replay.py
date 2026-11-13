"""
Record game replays (JSON) for the web viewer.

Usage:
    python replay.py runs/v11                     # one replay per checkpoint in runs/v11/checkpoints
    python replay.py runs/v11/checkpoints/dqn_ep500.pt
    python replay.py runs/v11 --out web/data/replays --depth 1

As a library:
    from replay import record_replay
    data = record_replay(policy_or_agent, env)   # anything with select_action(board, depth)
"""

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

from game import Game2048, ACTION_NAMES
from policy import Policy


def record_replay(agent, env: Game2048, episode: int = 0, depth: int = 0) -> dict:
    """
    Play one full game greedily (no exploration) and record every board state.

    Returns a dict suitable for json.dump().
    """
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
        action = agent.select_action(board, depth=depth)
        if action < 0:
            break
        board, reward, done, info = env.step(action)

        steps.append({
            "board": board.astype(int).tolist(),
            "action": action,
            "action_name": ACTION_NAMES[action],
            "reward": float(reward),
            "score": int(env.score),
            "max_tile": int(board.max()),
        })

    return {
        "episode": episode,
        "steps": steps,
        "final_score": int(env.score),
        "final_max_tile": int(env.board.max()),
        "total_moves": len(steps) - 1,  # subtract the initial "Start" step
    }


def generate_replays(target: str, replay_dir: str | None = None,
                     max_replays: int = 50, depth: int = 0, seed: int = 0):
    """Record one replay per checkpoint (evenly spaced, up to max_replays)."""
    if target.endswith(".pt"):
        checkpoints = [target]
        replay_dir = replay_dir or os.path.join(os.path.dirname(os.path.dirname(target)), "replays")
    else:
        ckpt_dir = os.path.join(target, "checkpoints")
        if not os.path.isdir(ckpt_dir):
            print(f"No checkpoint directory at {ckpt_dir}")
            return
        names = sorted((f for f in os.listdir(ckpt_dir) if f.endswith(".pt")), key=_extract_episode)
        if len(names) > max_replays:
            names = [names[i] for i in np.linspace(0, len(names) - 1, max_replays, dtype=int)]
        checkpoints = [os.path.join(ckpt_dir, f) for f in names]
        replay_dir = replay_dir or os.path.join(target, "replays")
    Path(replay_dir).mkdir(parents=True, exist_ok=True)

    for ckpt_path in checkpoints:
        episode = _extract_episode(os.path.basename(ckpt_path))
        out_path = os.path.join(replay_dir, f"replay_ep{episode}.json")
        if os.path.exists(out_path):
            print(f"  Skipping ep {episode} (replay exists)")
            continue
        policy = Policy.load(ckpt_path)
        env = Game2048(rng=np.random.RandomState(seed + episode))
        data = record_replay(policy, env, episode=episode, depth=depth)
        with open(out_path, "w") as f:
            json.dump(data, f)
        print(f"  ep {episode}: {out_path} (score {data['final_score']}, "
              f"max tile {data['final_max_tile']}, {data['total_moves']} moves)")


def _extract_episode(filename: str) -> int:
    """Extract episode number from a checkpoint filename like 'dqn_ep500.pt'."""
    match = re.search(r"ep(\d+)", filename)
    if match:
        return int(match.group(1))
    if "final" in filename:
        return 999_999  # sort last
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Record replays for the web viewer")
    parser.add_argument("target", help="a run directory or a single .pt checkpoint")
    parser.add_argument("--out", help="replay directory (default: <run>/replays)")
    parser.add_argument("--max", type=int, default=50, help="maximum number of replays")
    parser.add_argument("--depth", type=int, default=0, choices=(0, 1))
    args = parser.parse_args()
    generate_replays(args.target, args.out, args.max, args.depth)
