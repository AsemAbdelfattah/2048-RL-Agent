"""
Hint-free value: the chance of ever reaching each tile, plus a few points.

For an afterstate x the network has one output per tile (2, 4, …, 32768):

    P_k(x) = chance that this game ever contains tile 2^k, if play goes on
             from x the way it is being played now

and one more output z(x), the game points still to come, in thousands
(cfg.reward_scale = 1/1000). A move is scored by

    score(s, a) = Σ_k P_k(x)  +  cfg.points_share · [ points of the move + z(x) ]

The sum of the chances is the expected number of tile sizes the game will
reach, so every tile counts from the first move and 2048 is not a stopping
point. Early on the big tiles are out of reach and give no signal; the small
share of points then says that staying alive and merging is worth something.

Nothing here says where tiles should go or which moves to prefer.

What the outputs are trained on (one step; n-step is the same idea):

    P_k(x) ← 1                 if the next board already has tile 2^k
             0                 if the game ended without it
             P_k(next x)       otherwise
    z(x)   ← points of the next move + z(next x), or 0 at the end

A tile that has been reached stays reached: tiles only disappear by merging
into a bigger one. So P_k(x) is exactly 1 for every tile up to the largest on
the board; the network is neither asked nor trained there.

z is learned in thousands, not in the tiny units it has in the score, because
the network's starting values and exploration noise are of the order of 0.1:
that should be worth a hundred points, not thousands.
"""

import torch
import torch.nn.functional as F

TILES = 15               # 2^1 … 2^15
OUTPUTS = TILES + 1      # one logit per tile, then the points still to come
START_LOGIT = -4.0       # chances start near 2%, so tiles nobody has reached add little noise


def reached(boards_log2: torch.Tensor) -> torch.Tensor:
    """(N, 4, 4) log2 boards → (N, 15) bool: which tiles the game has already made."""
    largest = boards_log2.flatten(1).max(dim=1).values
    return largest[:, None] >= torch.arange(1, TILES + 1, device=boards_log2.device)


def chances(outputs: torch.Tensor, boards_log2: torch.Tensor) -> torch.Tensor:
    """Chance of ever reaching each tile, (N, 15), from the network's outputs."""
    return outputs[:, :TILES].sigmoid().masked_fill(reached(boards_log2), 1.0)


def score(outputs: torch.Tensor, boards_log2: torch.Tensor, cfg) -> torch.Tensor:
    """Value of each afterstate, (N,): the score of a move without its own points."""
    total = torch.zeros(len(outputs), device=outputs.device)
    if cfg.learn_tiles:
        total = total + chances(outputs, boards_log2).sum(dim=1)
    if cfg.points_share:
        total = total + cfg.points_share * outputs[:, TILES]
    return total


def final_score(boards_log2: torch.Tensor, cfg) -> torch.Tensor:
    """Value of boards where the game is over, (N,): the tiles reached, no more points."""
    return reached(boards_log2).sum(dim=1).float() * float(cfg.learn_tiles)


def targets(outputs: torch.Tensor, boards_log2: torch.Tensor, points: torch.Tensor,
            alive: torch.Tensor) -> torch.Tensor:
    """
    What the outputs should have been, (N, 16).

    outputs, boards_log2 : the target network's outputs for the next afterstates
                           (the final board itself where the game is over)
    points : (N,) points collected on the way there, in thousands
    alive  : (N,) 1 where the game goes on, 0 where it is over
    """
    tiles = (outputs[:, :TILES].sigmoid() * alive[:, None]).masked_fill(reached(boards_log2), 1.0)
    return torch.cat([tiles, (points + alive * outputs[:, TILES])[:, None]], dim=1)


def loss(outputs: torch.Tensor, target: torch.Tensor, boards_log2: torch.Tensor,
         weights: torch.Tensor, cfg):
    """
    Cross-entropy for the chances and half the squared error for the points,
    the latter weighted by the share points have in the score.

    Both have the same gradient, prediction − target, so it is written out
    here instead of traced. Returns d(loss)/d(outputs), the summed |error| per
    sample (in score units) for the replay priorities, and the scalar loss =
    mean over the batch of weights · per-sample loss.
    """
    share = torch.cat([(~reached(boards_log2) & cfg.learn_tiles).float(),
                       torch.full_like(outputs[:, TILES:], cfg.points_share)], dim=1)
    points_error = outputs[:, TILES:] - target[:, TILES:]
    error = torch.cat([outputs[:, :TILES].sigmoid() - target[:, :TILES], points_error], dim=1) * share
    entropy = F.binary_cross_entropy_with_logits(outputs[:, :TILES], target[:, :TILES], reduction="none")
    per_sample = (torch.cat([entropy, 0.5 * points_error ** 2], dim=1) * share).sum(dim=1)
    return error * weights[:, None] / len(outputs), error.abs().sum(dim=1), (weights * per_sample).mean()
