"""
Watch a trained DQN agent play 2048 in the terminal.

Run:  python play.py                                   # the relay of the web app, checkpoint/relay
      python play.py runs/v11/checkpoints/dqn_final.pt  # specific checkpoint
      python play.py checkpoint/model.pt --depth 1      # version 10 with lookahead

The agent plays greedily with exploration noise off.
Each board state is rendered with ANSI colors in the terminal.
"""

import argparse
import os
import sys
import time

import numpy as np

from game import Game2048, ACTION_NAMES
from policy import load_policy

DEFAULT_CHECKPOINT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoint", "relay")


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
        sys.stdout.write("\033[13A")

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


def play(checkpoint_path: str = DEFAULT_CHECKPOINT, num_games: int = 3,
         delay: float = 0.3, depth: int = 0):
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found: {checkpoint_path}")
        return
    print(f"Loading checkpoint: {checkpoint_path}")
    policy = load_policy(checkpoint_path)
    env = Game2048()

    for game_num in range(1, num_games + 1):
        print(f"\n{'='*40}\n  Game {game_num} / {num_games}\n{'='*40}\n")
        board = env.reset()
        move_count = 0
        render_colored_board(board, env.score, move_count, "Start")
        time.sleep(delay)

        while True:
            action = policy.select_action(board, depth=depth)
            if action < 0:
                break
            board, _, done, _ = env.step(action)
            move_count += 1
            render_colored_board(board, env.score, move_count, ACTION_NAMES[action])
            time.sleep(delay)
            if done:
                break

        print(f"\nGame Over!  Score: {env.score}  |  Max Tile: {int(env.board.max())}  |  Moves: {move_count}")

    print(f"\nAll {num_games} games finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Watch DQN agent play 2048")
    parser.add_argument("checkpoint", nargs="?", default=DEFAULT_CHECKPOINT, help="a checkpoint .pt file, or a folder with a relay")
    parser.add_argument("--depth", type=int, default=0, choices=(0, 1), help="1 = one-ply lookahead")
    parser.add_argument("--games", type=int, default=3, help="Number of games to play (default: 3)")
    parser.add_argument("--delay", type=float, default=0.3, help="Seconds between moves (default: 0.3)")
    args = parser.parse_args()

    play(checkpoint_path=args.checkpoint, num_games=args.games, delay=args.delay, depth=args.depth)
