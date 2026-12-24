"""
Plot training curves from saved stats.

Run:  python plot.py runs/v11/training_stats.json
      python plot.py runs/v11/training_stats.json --no-show

Generates a 2×2 figure:
    1. Episode score during training (with rolling average)
    2. Max tile reached per episode
    3. Training loss
    4. Noise-free evaluation score and 2048 rate per checkpoint
       (falls back to the ε schedule for stats files without evaluations)

Saves training_curves.png next to the stats file.
"""

import argparse
import json
import os

import numpy as np
import matplotlib.pyplot as plt


def rolling_mean(data: list, window: int) -> np.ndarray:
    """Compute a rolling average with the given window size."""
    arr = np.array(data, dtype=np.float64)
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    # 'valid' mode: output length = len(arr) - window + 1
    return np.convolve(arr, kernel, mode="valid")


def plot(stats_path: str, output_path: str | None = None, show: bool = True):
    output_path = output_path or os.path.join(os.path.dirname(stats_path) or ".", "training_curves.png")
    with open(stats_path) as f:
        stats = json.load(f)

    scores = stats["scores"]
    max_tiles = stats["max_tiles"]
    losses = stats["losses"]
    epsilons = stats.get("epsilons", [])
    evals = stats.get("evals", [])
    elapsed = stats.get("elapsed_seconds", 0)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"2048 DQN Training — {len(scores)} episodes, {elapsed / 60:.1f} min",
        fontsize=14,
        fontweight="bold",
    )

    # ── 1. Episode Score ─────────────────────────────────────────
    ax = axes[0, 0]
    ax.plot(scores, alpha=0.15, color="steelblue", linewidth=0.5, label="Per episode")
    if len(scores) >= 100:
        rm = rolling_mean(scores, 100)
        ax.plot(
            range(99, 99 + len(rm)),
            rm,
            color="steelblue",
            linewidth=2,
            label="Rolling avg (100 ep)",
        )
    ax.set_xlabel("Episode")
    ax.set_ylabel("Score")
    ax.set_title("Episode Score")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── 2. Max Tile ──────────────────────────────────────────────
    ax = axes[0, 1]
    # Show rolling max tile using a window
    if len(max_tiles) >= 100:
        rm = rolling_mean([np.log2(t) if t > 0 else 0 for t in max_tiles], 100)
        ax.plot(range(99, 99 + len(rm)), rm, color="darkorange", linewidth=2)
        ax.set_ylabel("log₂(Max Tile) — rolling avg")
    else:
        ax.plot([np.log2(t) if t > 0 else 0 for t in max_tiles], color="darkorange")
        ax.set_ylabel("log₂(Max Tile)")

    # Add reference lines for key tiles
    for tile, label in [(8, "256"), (9, "512"), (10, "1024"), (11, "2048")]:
        ax.axhline(y=tile, color="gray", linestyle="--", alpha=0.3, linewidth=0.8)
        ax.text(len(max_tiles) * 0.02, tile + 0.1, label, fontsize=8, color="gray")

    ax.set_xlabel("Episode")
    ax.set_title("Max Tile Reached")
    ax.grid(True, alpha=0.3)

    # ── 3. Training Loss ─────────────────────────────────────────
    ax = axes[1, 0]
    if losses:
        ax.plot(losses, alpha=0.1, color="crimson", linewidth=0.5)
        if len(losses) >= 500:
            rm = rolling_mean(losses, 500)
            ax.plot(
                range(499, 499 + len(rm)),
                rm,
                color="crimson",
                linewidth=2,
                label="Rolling avg (500 steps)",
            )
            ax.legend()
    ax.set_xlabel("Train step (×100)")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss")
    ax.grid(True, alpha=0.3)

    # ── 4. Noise-free evaluation ─────────────────────────────────
    ax = axes[1, 1]
    if evals:
        eps = [e["episode"] for e in evals]
        means = np.array([e["mean_score"] for e in evals])
        sems = np.array([e["sem"] for e in evals])
        ax.errorbar(eps, means, yerr=sems, color="seagreen", marker="o", capsize=3, label="Mean score ± SEM")
        ax.set_ylabel("Score (no exploration)")
        ax2 = ax.twinx()
        ax2.plot(eps, [e["rates"]["2048"] * 100 for e in evals], color="goldenrod",
                 marker="s", linestyle="--", label="Reached 2048 (%)")
        ax2.set_ylabel("Reached 2048 (%)")
        ax2.set_ylim(0, 100)
        ax.legend(loc="upper left")
        ax2.legend(loc="lower right")
        ax.set_title(f"Evaluation ({evals[0]['games']} seeded games per checkpoint)")
    else:
        ax.plot(epsilons, color="seagreen", linewidth=2)
        ax.set_ylabel("ε (exploration rate)")
        ax.set_title("Epsilon Decay")
        ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Episode")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved plot to {output_path}")
    if show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot training curves")
    parser.add_argument("stats", help="path to a run's training_stats.json")
    parser.add_argument("--out", help="image path (default: next to the stats file)")
    parser.add_argument("--no-show", action="store_true", help="save without opening a window")
    args = parser.parse_args()
    plot(args.stats, args.out, show=not args.no_show)
