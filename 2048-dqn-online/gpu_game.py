"""
Vectorized GPU game engine for 2048 using precomputed lookup tables.

Board representation: log2 values (0=empty, 1=tile 2, 2=tile 4, ..., 15=tile 32768).
Each row of 4 cells packs into a 16-bit integer (4 bits per cell).
Precomputed tables map every possible packed row to its slide-left result and merge score.

On GPU, a move = rotate -> pack rows -> table lookup -> unpack -> rotate back.
All N boards processed simultaneously with zero Python loops in the hot path.
"""

import numpy as np
import torch


# ── Lookup Table Construction ────────────────────────────────────────

def _slide_row_left(row: list[int]) -> tuple[list[int], int]:
    """Slide a row of log2 values left and merge. Returns (result, score).
    Score is in raw tile values (e.g., merging two 64s = 128)."""
    # Compact non-zeros left
    out = [0, 0, 0, 0]
    pos = 0
    for v in row:
        if v:
            out[pos] = v
            pos += 1

    # Merge adjacent equal tiles
    score = 0
    if out[0] and out[0] == out[1]:
        out[0] += 1
        score += (1 << out[0])
        if out[2] and out[2] == out[3]:
            out[1] = out[2] + 1
            score += (1 << out[1])
            out[2] = 0
            out[3] = 0
        else:
            out[1] = out[2]
            out[2] = out[3]
            out[3] = 0
    elif out[1] and out[1] == out[2]:
        out[1] += 1
        score += (1 << out[1])
        out[2] = out[3]
        out[3] = 0
    elif out[2] and out[2] == out[3]:
        out[2] += 1
        score += (1 << out[2])
        out[3] = 0

    return out, score


def _pack_row(a: int, b: int, c: int, d: int) -> int:
    """Pack 4 log2 values (0-15) into a 16-bit integer."""
    return (a << 12) | (b << 8) | (c << 4) | d


def _unpack_row(packed: int) -> tuple[int, int, int, int]:
    """Unpack a 16-bit integer into 4 log2 values."""
    return (packed >> 12) & 0xF, (packed >> 8) & 0xF, (packed >> 4) & 0xF, packed & 0xF


def _build_slide_tables() -> tuple[np.ndarray, np.ndarray]:
    """
    Build lookup tables for all 65536 possible packed rows.

    Returns
    -------
    slide_table : np.ndarray, shape (65536,), dtype int64
        slide_table[packed_row] = packed result after sliding left
    score_table : np.ndarray, shape (65536,), dtype int64
        score_table[packed_row] = raw merge score (sum of merged tile values)
    """
    slide_table = np.zeros(65536, dtype=np.int64)
    score_table = np.zeros(65536, dtype=np.int64)

    for packed in range(65536):
        a, b, c, d = _unpack_row(packed)
        # Skip invalid entries (values > 15 can't exist)
        if a > 15 or b > 15 or c > 15 or d > 15:
            continue
        result, score = _slide_row_left([a, b, c, d])
        slide_table[packed] = _pack_row(*result)
        score_table[packed] = score

    return slide_table, score_table


# Build tables once at import time (~50ms)
_SLIDE_TABLE_NP, _SCORE_TABLE_NP = _build_slide_tables()


# ── Standalone Afterstate Computation ────────────────────────────────

def compute_afterstates(
    boards: torch.Tensor,
    slide_table: torch.Tensor,
    score_table: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute afterstates for all 4 directions simultaneously on GPU.

    An *afterstate* is the board after the player's deterministic slide/merge
    but BEFORE the random tile spawn.  This function applies the precomputed
    slide lookup table to every possible direction at once.

    Parameters
    ----------
    boards      : (N, 4, 4) long tensor, log2 representation, on GPU
    slide_table : (65536,) long tensor on GPU — maps packed row → slid packed row
    score_table : (65536,) long tensor on GPU — maps packed row → merge score

    Returns
    -------
    afterstates : (N, 4, 4, 4) long — afterstate[env, direction, row, col]
    scores      : (N, 4) long — merge score per direction
    """
    N = boards.shape[0]

    # Stack 4 rotated copies: UP→rot90(1), RIGHT→rot90(2), DOWN→rot90(3), LEFT→rot90(0)
    rot_counts = [1, 2, 3, 0]
    rotated_list = []
    for k in rot_counts:
        if k == 0:
            rotated_list.append(boards)
        else:
            rotated_list.append(torch.rot90(boards, k, [1, 2]))

    stacked = torch.stack(rotated_list, dim=1).reshape(N * 4, 4, 4)  # (N*4, 4, 4)

    # Pack rows: each row of 4 cells → 16-bit integer
    packed = (stacked[:, :, 0] << 12) | (stacked[:, :, 1] << 8) | \
             (stacked[:, :, 2] << 4) | stacked[:, :, 3]
    # packed: (N*4, 4)

    # Table lookup (single kernel)
    slid_packed = slide_table[packed]      # (N*4, 4)
    row_scores = score_table[packed]       # (N*4, 4)

    # Unpack results
    slid = torch.stack([
        (slid_packed >> 12) & 0xF,
        (slid_packed >> 8) & 0xF,
        (slid_packed >> 4) & 0xF,
        slid_packed & 0xF,
    ], dim=2)  # (N*4, 4, 4)

    # Sum scores across rows
    total_scores = row_scores.sum(dim=1)  # (N*4,)

    # Reshape back to (N, 4, 4, 4) and (N, 4)
    slid = slid.reshape(N, 4, 4, 4)
    total_scores = total_scores.reshape(N, 4)

    # Un-rotate each direction's result
    results = torch.empty_like(slid)
    for d, k in enumerate(rot_counts):
        if k == 0:
            results[:, d] = slid[:, d]
        else:
            results[:, d] = torch.rot90(slid[:, d], -k, [1, 2])

    return results, total_scores


# ── Vectorized GPU Game ──────────────────────────────────────────────

class VectorizedGame2048:
    """
    Fully vectorized 2048 game engine running on GPU.

    All N environments are stepped simultaneously using tensor operations.
    Boards use log2 representation: 0=empty, 1=2, 2=4, ..., 15=32768.
    """

    def __init__(self, num_envs: int, device: torch.device):
        self.num_envs = num_envs
        self.device = device

        # Boards: (N, 4, 4) long, log2 representation
        self.boards = torch.zeros(num_envs, 4, 4, dtype=torch.long, device=device)
        self.scores = torch.zeros(num_envs, dtype=torch.long, device=device)

        # Lookup tables on GPU
        self.slide_table = torch.from_numpy(_SLIDE_TABLE_NP).to(device)
        self.score_table = torch.from_numpy(_SCORE_TABLE_NP).to(device)

    def reset_all(self) -> torch.Tensor:
        """Reset all environments. Returns boards (N, 4, 4)."""
        self.boards.zero_()
        self.scores.zero_()
        all_indices = torch.arange(self.num_envs, device=self.device)
        self._spawn_tiles(all_indices)
        self._spawn_tiles(all_indices)
        return self.boards

    def reset_envs(self, env_indices: torch.Tensor):
        """Reset specific environments by index."""
        self.boards[env_indices] = 0
        self.scores[env_indices] = 0
        self._spawn_tiles(env_indices)
        self._spawn_tiles(env_indices)

    def step(self, actions: torch.Tensor):
        """
        Step all environments with the given actions.

        Parameters
        ----------
        actions : (N,) long tensor — 0=up, 1=right, 2=down, 3=left

        Returns
        -------
        boards      : (N, 4, 4) long — new board states
        rewards     : (N,) long — raw merge scores
        dones       : (N,) bool — True if no legal moves remain
        legal_masks : (N, 4) float — 1.0 if action is legal in new state
        """
        N = self.num_envs

        # Compute all 4 directions at once
        all_results, all_scores = self._move_all_directions(self.boards)
        # all_results: (N, 4, 4, 4) — [env, direction, row, col]
        # all_scores:  (N, 4)       — [env, direction]

        # Index by chosen action
        action_idx = actions.view(N, 1, 1, 1).expand(N, 1, 4, 4)
        new_boards = all_results.gather(1, action_idx).squeeze(1)  # (N, 4, 4)
        score_idx = actions.view(N, 1)
        rewards = all_scores.gather(1, score_idx).squeeze(1)  # (N,)

        # Detect which boards changed (legal moves)
        changed = (new_boards != self.boards).any(dim=2).any(dim=1)  # (N,)

        # Update only changed boards
        self.boards = torch.where(changed.view(N, 1, 1), new_boards, self.boards)
        self.scores += torch.where(changed, rewards, torch.zeros_like(rewards))

        # Spawn tiles on changed boards
        changed_indices = changed.nonzero(as_tuple=True)[0]
        if changed_indices.numel() > 0:
            self._spawn_tiles(changed_indices)

        # Compute legal masks for new state
        new_results, _ = self._move_all_directions(self.boards)
        legal_masks = (new_results != self.boards.unsqueeze(1)).any(dim=3).any(dim=2).float()
        # legal_masks: (N, 4)

        dones = (legal_masks.sum(dim=1) == 0)  # (N,) bool

        return self.boards, rewards, dones, legal_masks

    def _move_all_directions(self, boards: torch.Tensor):
        """
        Compute slide results for all 4 directions simultaneously.

        Delegates to the standalone compute_afterstates() function,
        which is also used by the agent during training.

        Parameters
        ----------
        boards : (N, 4, 4) long

        Returns
        -------
        results : (N, 4, 4, 4) long — [env, direction, row, col]
        scores  : (N, 4) long — [env, direction]
        """
        return compute_afterstates(boards, self.slide_table, self.score_table)

    def _spawn_tiles(self, env_indices: torch.Tensor):
        """Spawn one random tile per specified environment on GPU."""
        n = env_indices.numel()
        if n == 0:
            return

        sub_boards = self.boards[env_indices]  # (n, 4, 4)
        flat = sub_boards.reshape(n, 16)       # (n, 16)

        # Find empty cells
        empty_mask = (flat == 0).float()       # (n, 16)
        empty_counts = empty_mask.sum(dim=1)   # (n,)

        # Skip envs with no empty cells
        has_empty = empty_counts > 0
        if not has_empty.all():
            valid = has_empty.nonzero(as_tuple=True)[0]
            env_indices = env_indices[valid]
            empty_mask = empty_mask[valid]
            n = env_indices.numel()
            if n == 0:
                return

        # Sample one empty cell per env
        chosen = torch.multinomial(empty_mask, 1).squeeze(1)  # (n,)

        # Tile value: 1 (=tile 2, 90%) or 2 (=tile 4, 10%) in log2
        rand_vals = torch.rand(n, device=self.device)
        tile_vals = torch.where(rand_vals < 0.9,
                                torch.ones(n, dtype=torch.long, device=self.device),
                                torch.full((n,), 2, dtype=torch.long, device=self.device))

        # Place tiles
        rows = chosen // 4
        cols = chosen % 4
        self.boards[env_indices, rows, cols] = tile_vals

    def step_with_cache(self, actions: torch.Tensor,
                        cached_results: torch.Tensor,
                        cached_scores: torch.Tensor):
        """
        Step all environments using pre-computed move results.

        Avoids the first _move_all_directions call by reusing results
        from the previous iteration's post-step computation.
        Cuts env_step time roughly in half.

        Parameters
        ----------
        actions        : (N,) long — 0=up, 1=right, 2=down, 3=left
        cached_results : (N, 4, 4, 4) long — pre-computed from _move_all_directions
        cached_scores  : (N, 4) long — pre-computed scores

        Returns
        -------
        boards      : (N, 4, 4) long
        rewards     : (N,) long
        dones       : (N,) bool
        legal_masks : (N, 4) float
        next_results : (N, 4, 4, 4) long — cached for next iteration
        next_scores  : (N, 4) long — cached for next iteration
        """
        N = self.num_envs

        # Index by chosen action (using pre-computed results)
        action_idx = actions.view(N, 1, 1, 1).expand(N, 1, 4, 4)
        new_boards = cached_results.gather(1, action_idx).squeeze(1)
        score_idx = actions.view(N, 1)
        rewards = cached_scores.gather(1, score_idx).squeeze(1)

        # Detect which boards changed (legal moves)
        changed = (new_boards != self.boards).any(dim=2).any(dim=1)

        # Update only changed boards
        self.boards = torch.where(changed.view(N, 1, 1), new_boards, self.boards)
        self.scores += torch.where(changed, rewards, torch.zeros_like(rewards))

        # Spawn tiles on changed boards
        changed_indices = changed.nonzero(as_tuple=True)[0]
        if changed_indices.numel() > 0:
            self._spawn_tiles(changed_indices)

        # Compute for next iteration (also gives legal masks)
        next_results, next_scores = self._move_all_directions(self.boards)
        legal_masks = (next_results != self.boards.unsqueeze(1)).any(dim=3).any(dim=2).float()
        dones = (legal_masks.sum(dim=1) == 0)

        return self.boards, rewards, dones, legal_masks, next_results, next_scores

    def get_raw_boards(self) -> torch.Tensor:
        """Convert log2 boards to raw tile values for display/compatibility."""
        return torch.where(self.boards > 0,
                          (1 << self.boards).long(),
                          torch.zeros_like(self.boards))
