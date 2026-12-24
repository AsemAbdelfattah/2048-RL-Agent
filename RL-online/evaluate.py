"""
Noise-free evaluation of a checkpoint on seeded games.

Run:  python evaluate.py checkpoint/relay                     # the seven networks of the web app, 500 games
      python evaluate.py checkpoint/model.pt                  # version 10, depth 0
      python evaluate.py checkpoint/model.pt --depth 1        # with one-ply lookahead
      python evaluate.py checkpoint/model.pt --no-rules       # network only, no DOWN block / UP-RIGHT bias
      python evaluate.py runs/my-run/checkpoints/dqn_final.pt --games 200 --out eval.json

Game i uses seed (--seed + i), so two evaluations with the same seeds play
the same tile spawns as long as the moves agree. Training-time scores are
noisy (NoisyNets exploration is on); these numbers are what the policy
actually does.
"""

import argparse
import json
import math
import os
import time
from multiprocessing import get_context

import numpy as np

from fast_game import FastGame2048, unpack
from game import Game2048
from policy import Policy, RelayPolicy, load_policy

TILE_MILESTONES = (512, 1024, 2048, 4096, 8192, 16384, 32768)


def play_game(policy: Policy | RelayPolicy, seed: int, depth: int = 0) -> dict:
    """Play one full game greedily; returns score, max tile and move count."""
    env = Game2048(rng=np.random.RandomState(seed))
    board = env.reset()
    moves = 0
    while True:
        action = policy.select_action(board, depth=depth)
        if action < 0:
            break
        board, _, done, _ = env.step(action)
        moves += 1
        if done:
            break
    return {"seed": seed, "score": int(env.score), "max_tile": int(board.max()), "moves": moves}


def play_games(policy: Policy | RelayPolicy, games: int, seed: int) -> list[dict]:
    """
    Many full games at once, without lookahead: the same moves as play_game()
    but one network call per move for all games together.

    This uses up FastGame2048's shared tile spawns; reseed() them afterwards if
    other games are still being played.
    """
    game = FastGame2048(games, seed)
    moves = np.zeros(games, dtype=np.int64)
    playing = np.arange(games)
    while len(playing):
        actions = np.zeros(games, dtype=np.int64)
        actions[playing] = policy.best_moves(unpack(game.boards[playing]))
        _, _, over = game.step(actions)  # a finished game has no legal move and stays as it is
        moves[playing] += 1
        playing = np.flatnonzero(~over)
    largest = 1 << unpack(game.boards).reshape(games, 16).max(axis=1).astype(np.int64)
    return [{"seed": seed, "score": int(s), "max_tile": int(t), "moves": int(m)}
            for s, t, m in zip(game.scores, largest, moves)]


def margin(rate: float, games: int) -> float:
    """How far off a rate measured on this many games can easily be (95% of the time less)."""
    return 1.96 * math.sqrt(rate * (1 - rate) / games)


def summarize(results: list[dict]) -> dict:
    scores = np.array([r["score"] for r in results], dtype=np.float64)
    tiles = np.array([r["max_tile"] for r in results])
    n = len(results)
    return {
        "games": n,
        "mean_score": float(scores.mean()),
        "sem": float(scores.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
        "median_score": float(np.median(scores)),
        "best": int(scores.max()),
        "worst": int(scores.min()),
        "mean_moves": float(np.mean([r["moves"] for r in results])),
        "rates": {str(t): float((tiles >= t).mean()) for t in TILE_MILESTONES},
    }


# ── Multiprocess runner ──────────────────────────────────────────────

_worker_policy: Policy | RelayPolicy | None = None


def _init_worker(checkpoint: str, overrides: dict):
    global _worker_policy
    import torch
    torch.set_num_threads(1)
    _worker_policy = load_policy(checkpoint, device="cpu", **overrides)


def _worker_play(args):
    seed, depth = args
    return play_game(_worker_policy, seed, depth)


def evaluate_checkpoint(checkpoint: str, games: int = 500, depth: int = 0, seed: int = 1000,
                        procs: int | None = None, overrides: dict | None = None) -> dict:
    overrides = overrides or {}
    procs = procs or max(1, (os.cpu_count() or 2) - 2)
    jobs = [(seed + i, depth) for i in range(games)]
    start = time.time()
    with get_context("spawn").Pool(procs, initializer=_init_worker,
                                   initargs=(checkpoint, overrides)) as pool:
        results = pool.map(_worker_play, jobs, chunksize=1)
    summary = summarize(results)
    summary.update({"checkpoint": checkpoint, "depth": depth, "seed": seed,
                    "overrides": overrides, "seconds": round(time.time() - start, 1)})
    return {"summary": summary, "games": results}


def main():
    parser = argparse.ArgumentParser(description="Evaluate a 2048 checkpoint on seeded games")
    parser.add_argument("checkpoint")
    parser.add_argument("--games", type=int, default=500)
    parser.add_argument("--depth", type=int, default=0, choices=(0, 1),
                        help="0 = network only, 1 = one ply of expectimax over tile spawns")
    parser.add_argument("--seed", type=int, default=1000, help="seed of the first game")
    parser.add_argument("--procs", type=int, default=None, help="worker processes (default: cores − 2)")
    parser.add_argument("--no-rules", action="store_true",
                        help="disable the DOWN block and UP/RIGHT bias")
    parser.add_argument("--out", help="write per-game results and the summary to this JSON file")
    args = parser.parse_args()

    overrides = {"block_down": False, "move_bias_strength": 0.0} if args.no_rules else {}
    result = evaluate_checkpoint(args.checkpoint, args.games, args.depth, args.seed,
                                 args.procs, overrides)
    print(json.dumps(result["summary"], indent=1))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f)


if __name__ == "__main__":
    main()
