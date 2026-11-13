"""
Plot training curves from saved stats.

Run:  python plot.py                       # uses default training_stats.json
      python plot.py my_stats.json         # custom stats file

Generates a 2×2 figure with:
    1. Episode score (with rolling average)
    2. Max tile reached per episode
    3. Training loss
    4. Epsilon schedule

Saves to training_curves.png and also displays the plot.
"""

import json
import sys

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


def plot(stats_path: str = "training_stats.json", output_path: str = "training_curves.png"):
    with open(stats_path) as f:
        stats = json.load(f)

    scores = stats["scores"]
    max_tiles = stats["max_tiles"]
    losses = stats["losses"]
    epsilons = stats["epsilons"]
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
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Huber Loss")
    ax.set_title("Training Loss")
    ax.grid(True, alpha=0.3)

    # ── 4. Epsilon Schedule ──────────────────────────────────────
    ax = axes[1, 1]
    ax.plot(epsilons, color="seagreen", linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("ε (exploration rate)")
    ax.set_title("Epsilon Decay")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved plot to {output_path}")
    plt.show()


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "training_stats.json"
    plot(stats_path=path)
