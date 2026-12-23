"""
Hint-free value: how big will the board total get before the game ends?

The board total is the sum of all tiles. Merging leaves it unchanged and every
new tile adds 2 or 4, so it only ever grows: it records how long the game has
lasted. Reaching 2048 needs a total of at least 2048, and so on for every tile.

Marks are set along the total, 16 per doubling, from 32 up to 65,536. For an
afterstate x (the board after the slide, before the new tile) the network has
one output per mark m:

    P_m(x) = chance that the board total of this game ever reaches m, if play
             goes on from x the way it is being played now

A move is scored by

    score(s, a) = Σ_m P_m(x) · (distance from the mark before m)

which is the expected final board total, in thousands. Every further tile
counts the same, however far the game has come; no mark is a finishing line.
Merge points are not part of it, and nothing says where tiles should go or
which moves to prefer. (All moves from one board have the same total, so what
separates them is only how much further the game is expected to go.)

What the outputs are trained on (one step; n-step is the same idea):

    P_m(x) ← 1              if the next board's total has reached m
             0              if the game ended without it
             P_m(next x)    otherwise

A mark that has been reached stays reached, so P_m(x) is exactly 1 there; the
network is neither asked nor trained on those.

Learning chances instead of the total itself keeps every stage of the game on
the same scale: a total of 60 and one of 6,000 are both answers between 0 and 1.
"""

import torch
import torch.nn.functional as F

PER_DOUBLING = 16
FIRST, LAST = 5, 16      # marks run from 2^5 to 2^16
OUTPUTS = (LAST - FIRST) * PER_DOUBLING + 1
MARKS = 2.0 ** (FIRST + torch.arange(OUTPUTS, dtype=torch.float32) / PER_DOUBLING)
WIDTHS = torch.diff(MARKS, prepend=torch.zeros(1)) / 1000   # in thousands
# A new network gives a mark twice as far about half the chance, on every board.
START_LOGITS = torch.log(MARKS[0] / MARKS)

_on_device: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def _constants(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if device not in _on_device:
        _on_device[device] = MARKS.to(device), WIDTHS.to(device)
    return _on_device[device]


def reached(boards_log2: torch.Tensor) -> torch.Tensor:
    """(N, 4, 4) log2 boards → (N, OUTPUTS) bool: which marks the board total has passed."""
    marks, _ = _constants(boards_log2.device)
    tiles = torch.bitwise_left_shift(torch.ones_like(boards_log2, dtype=torch.int32), boards_log2.int())
    total = (tiles * (boards_log2 > 0)).flatten(1).sum(dim=1)
    return total[:, None] >= marks


def chances(outputs: torch.Tensor, boards_log2: torch.Tensor) -> torch.Tensor:
    """Chance of ever reaching each mark, (N, OUTPUTS), from the network's outputs."""
    return outputs.sigmoid().masked_fill(reached(boards_log2), 1.0)


def score(outputs: torch.Tensor, boards_log2: torch.Tensor) -> torch.Tensor:
    """Value of each afterstate, (N,): the expected final board total, in thousands."""
    return chances(outputs, boards_log2) @ _constants(outputs.device)[1]


def final_score(boards_log2: torch.Tensor) -> torch.Tensor:
    """Value of boards where the game is over, (N,): the last mark their total reached."""
    return reached(boards_log2).float() @ _constants(boards_log2.device)[1]


def targets(outputs: torch.Tensor, boards_log2: torch.Tensor, alive: torch.Tensor) -> torch.Tensor:
    """
    What the outputs should have been, (N, OUTPUTS).

    outputs, boards_log2 : the target network's outputs for the next afterstates
                           (the final board itself where the game is over)
    alive : (N,) 1 where the game goes on, 0 where it is over
    """
    return (outputs.sigmoid() * alive[:, None]).masked_fill(reached(boards_log2), 1.0)


def loss(outputs: torch.Tensor, target: torch.Tensor, boards_log2: torch.Tensor, weights: torch.Tensor):
    """
    Cross-entropy of every mark not reached yet, per doubling of the total.

    Its gradient is prediction − target, so it is written out here instead of
    traced. Returns d(loss)/d(outputs), the summed |error| per sample (in
    score units) for the replay priorities, and the scalar loss = mean over
    the batch of weights · per-sample loss.
    """
    still_open = (~reached(boards_log2)).float()
    error = (outputs.sigmoid() - target) * still_open
    entropy = F.binary_cross_entropy_with_logits(outputs, target, reduction="none")
    per_sample = (entropy * still_open).sum(dim=1) / PER_DOUBLING
    grad = error * weights[:, None] / (PER_DOUBLING * len(outputs))
    return grad, error.abs() @ _constants(outputs.device)[1], (weights * per_sample).mean()
