"""
Watch a trained DQN agent play 2048 in the terminal.

Run:  python play.py                          # uses latest checkpoint
      python play.py checkpoints/dqn_ep500.pt # specific checkpoint
      python play.py --delay 0.1              # faster playback

The agent plays with ε=0 (pure exploitation, no random moves).
Each board state is rendered with ANSI colors in the terminal.
"""

import argparse
import os
import sys
import time

import numpy as np

from config import Config
from game import Game2048, ACTION_NAMES
from agent import DQNAgent


# ── ANSI color codes for different tile values ───────────────────
# Each tile value gets a distinct background color so you can visually
# track the agent's strategy.
TILE_COLORS = {
    0:     "\033[48;5;250m\033[38;5;250m",  # light gray (empty)
    2:     "\033[48;5;230m\033[38;5;235m",  # cream
    4:     "\033[48;5;223m\033[38;5;235m",  # light peach
    8:     "\033[48;5;216m\033[38;5;255m",  # orange
    16:    "\033[48;5;209m\033[38;5;255m",  # red-orange
    32:    "\033[48;5;203m\033[38;5;255m",  # red
    64:    "\033[48;5;196m\033[38;5;255m",  # bright red
    128:   "\033[48;5;226m\033[38;5;235m",  # yellow
    256:   "\033[48;5;220m\033[38;5;235m",  # gold
    512:   "\033[48;5;214m\033[38;5;255m",  # deep gold
    1024:  "\033[48;5;208m\033[38;5;255m",  # dark orange
    2048:  "\033[48;5;201m\033[38;5;255m",  # magenta (victory!)
    4096:  "\033[48;5;93m\033[38;5;255m",   # purple
    8192:  "\033[48;5;57m\033[38;5;255m",   # dark purple
    16384: "\033[48;5;21m\033[38;5;255m",   # blue
    32768: "\033[48;5;19m\033[38;5;255m",   # dark blue
}
RESET = "\033[0m"


def render_colored_board(board: np.ndarray, score: int, move: int, action_name: str):
    """Print a colorized board to the terminal, clearing previous output."""
    # Move cursor up to overwrite previous board (skip on first render)
    if move > 0:
        # Board is 9 lines (4 rows + separators) + 2 info lines = ~12 lines
        sys.stdout.write(f"\033[13A")

    width = 7
    sep = "+" + (("-" * width + "+") * 4)

    print(sep)
    for row in board:
        cells = []
        for val in row:
            v = int(val)
            color = TILE_COLORS.get(v, TILE_COLORS[0])
            text = str(v).center(width) if v else " " * width
            cells.append(f"{color}{text}{RESET}")
        print("|" + "|".join(cells) + "|")
        print(sep)

    print(f"Score: {score:<8}  Move #{move:<5}  Action: {action_name:<6}")
    print(f"Max tile: {int(board.max())}")


def find_latest_checkpoint(checkpoint_dir: str) -> str | None:
    """Find the most recently modified .pt file in the checkpoint dir."""
    ckpt_dir = os.path.join(os.getcwd(), checkpoint_dir)
    if not os.path.isdir(ckpt_dir):
        return None
    pts = [f for f in os.listdir(ckpt_dir) if f.endswith(".pt")]
    if not pts:
        return None
    pts.sort(key=lambda f: os.path.getmtime(os.path.join(ckpt_dir, f)))
    return os.path.join(ckpt_dir, pts[-1])


def play(checkpoint_path: str | None = None, num_games: int = 3, delay: float = 0.3):
    cfg = Config()
    agent = DQNAgent(cfg)

    # Find checkpoint
    if checkpoint_path is None:
        checkpoint_path = find_latest_checkpoint(cfg.checkpoint_dir)

    if checkpoint_path is None or not os.path.exists(checkpoint_path):
        print("No checkpoint found. Train first with: python train.py")
        return

    print(f"Loading checkpoint: {checkpoint_path}")
    agent.load(checkpoint_path)

    # Force no exploration
    agent.total_steps = cfg.epsilon_decay_steps + 1  # ensures ε = ε_end ≈ 0

    env = Game2048(size=cfg.board_size)

    for game_num in range(1, num_games + 1):
        print(f"\n{'='*40}")
        print(f"  Game {game_num} / {num_games}")
        print(f"{'='*40}\n")

        board = env.reset()
        done = False
        move_count = 0

        render_colored_board(board, env.score, move_count, "Start")
        time.sleep(delay)

        while not done:
            legal_actions = env.get_legal_actions()
            if not legal_actions:
                break

            action = agent.select_action(board, legal_actions)
            board, reward, done, info = env.step(action)
            move_count += 1

            render_colored_board(board, env.score, move_count, ACTION_NAMES[action])
            time.sleep(delay)

        print(f"\nGame Over!  Score: {env.score}  |  Max Tile: {int(env.board.max())}  |  Moves: {move_count}")

    print(f"\nAll {num_games} games finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Watch DQN agent play 2048")
    parser.add_argument("checkpoint", nargs="?", default=None, help="Path to checkpoint .pt file")
    parser.add_argument("--games", type=int, default=3, help="Number of games to play (default: 3)")
    parser.add_argument("--delay", type=float, default=0.3, help="Seconds between moves (default: 0.3)")
    args = parser.parse_args()

    play(checkpoint_path=args.checkpoint, num_games=args.games, delay=args.delay)
