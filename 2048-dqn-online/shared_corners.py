"""
Scores many boards at once, working out every different part of them only once.
published.py uses it for the training moves of the networks CNN22 with
layer_norm and one_view, when they run in MLX on Apple's GPU.

The first two layers of CNN22 look at 2×2 blocks of cells and then at 3×3
corners. The boards that can follow 1,024 games by one tile and one move share
most of those: tens of thousands of boards are made of far fewer different
corners, and those of fewer blocks still. So

    Listing     plays every tile and move, and lists the different boards, the
                corners they are made of and the blocks those are made of
    values()    works out the blocks, then the corners, then adds up the four
                corners of every board

The same list answers two questions, which used to need a pass each: which move
to play on the board that really came, and what the afterstate before it was
worth on average over every tile (full_width).

The numbers are those of the network's ordinary forward pass, up to rounding.
"""

import numpy as np
from numba import njit

from fast_game import CELL, U, _TABLES, _mirror, _slide, _transpose, _upside_down
from mlx_learner import NORM_EPS

try:
    import mlx.core as mx
except ImportError:  # not Apple Silicon, or not installed
    mx = None

THREADS = 32   # numbers that Apple's GPUs add up together; the first hidden layer must be a multiple of it
PADDING = 256  # lists grow in steps of this size: the GPU prepares new code for every other size


def can_score(cfg) -> bool:
    """Whether the network and the settings are the ones this file is written for."""
    return (cfg.network == "cnn22" and cfg.layer_norm and cfg.one_view and not cfg.practice_average
            and cfg.published_sizes()[2] % THREADS == 0)


# ── Listing boards, corners and blocks ────────────────────────────────

@njit(inline="always")
def _view(x):
    """fast_game.one_view for one board."""
    best = U(0)
    for side in (x, _transpose(x)):
        for z in (side, _mirror(side)):
            best = max(best, z, _upside_down(z))
    return best


@njit(inline="always")
def _find(keys, stamps, now, key):
    """Place of key in a hash table, or the free place where it belongs. Places not stamped `now` are free."""
    mask = len(keys) - 1
    h = key ^ (key >> U(31))
    h *= U(0x9E3779B97F4A7C15)
    place = np.int64((h ^ (h >> U(29))) & U(mask))
    while stamps[place] == now and keys[place] != key:
        place = (place + 1) & mask
    return place


@njit(cache=True)
def _list(previous, current, single, left, right, left_score, right_score, now,
          board_key, board_id, board_stamp, corner_key, corner_id, corner_stamp, block_id, block_stamp,
          first, played, chance, ids, points, corners, blocks_of, blocks, counts):
    rows = boards = different_blocks = 0
    counts[:] = 0
    for i in range(len(previous) + len(single)):
        follows = i < len(previous)
        x = previous[i] if follows else single[i - len(previous)]
        first[i], played[i], empty = rows, -1, 0
        for cell in range(16 if follows else 1):
            if follows and (x >> U(4 * cell)) & CELL:
                continue
            empty += 1
            for tile in range(1, 3 if follows else 2):
                y = x | (U(tile) << U(4 * cell)) if follows else x
                if not follows or y == current[i]:
                    played[i] = rows
                chance[rows] = 0.9 if tile == 1 else 0.1
                t = _transpose(y)
                up, up_points = _slide(t, left, left_score)
                right_, right_points = _slide(y, right, right_score)
                down, down_points = _slide(t, right, right_score)
                left_, left_points = _slide(y, left, left_score)
                moves = ((_transpose(up), up_points), (right_, right_points),
                         (_transpose(down), down_points), (left_, left_points))
                for a, (after, merged) in enumerate(moves):
                    if after == y:
                        ids[rows, a] = -1  # not a legal move
                        continue
                    points[rows, a] = merged
                    view = _view(after)
                    b = _find(board_key, board_stamp, now, view)
                    if board_stamp[b] != now:
                        board_stamp[b], board_key[b], board_id[b] = now, view, boards
                        for c in range(4):  # its corners: top left, top right, bottom left, bottom right
                            z = view << U(4 * ((c >> 1) * 4 + (c & 1)))  # this corner is now at the top left
                            r0, r1, r2 = (z >> U(52)) & U(0xFFF), (z >> U(36)) & U(0xFFF), (z >> U(20)) & U(0xFFF)
                            key = (r0 << U(24)) | (r1 << U(12)) | r2
                            p = _find(corner_key[c], corner_stamp[c], now, key)
                            if corner_stamp[c, p] != now:
                                corner_stamp[c, p], corner_key[c, p], corner_id[c, p] = now, key, counts[c]
                                r0, r1, r2 = np.int64(r0), np.int64(r1), np.int64(r2)
                                squares = (((r0 >> 4) << 8) | (r1 >> 4), ((r0 & 255) << 8) | (r1 & 255),
                                           ((r1 >> 4) << 8) | (r2 >> 4), ((r1 & 255) << 8) | (r2 & 255))
                                for place, block in enumerate(squares):
                                    if block_stamp[block] != now:
                                        block_stamp[block], block_id[block] = now, different_blocks
                                        blocks[different_blocks] = block
                                        different_blocks += 1
                                    blocks_of[c, counts[c], place] = 4 * block_id[block] + place
                                counts[c] += 1
                            corners[boards, c] = corner_id[c, p]
                        boards += 1
                    ids[rows, a] = board_id[b]
                rows += 1
        if follows:
            chance[first[i]:rows] /= empty
    return rows, boards, different_blocks


@njit(cache=True)
def _best(rows, ids, points, scale, values, q, moves):
    """The best move of every row by points + value; -inf where there is none."""
    for r in range(rows):
        best, move = -np.inf, 0
        for a in range(4):
            if ids[r, a] >= 0:
                z = np.float32(points[r, a] * scale) + values[ids[r, a]]
                if z > best:
                    best, move = z, a
        q[r], moves[r] = best, move


class Listing:
    """
    One row for every board on which a move is to be chosen: every board that
    can follow the afterstates `previous`, then the boards `single`.
    """

    def __init__(self, games: int):
        rows = 30 * games                     # at most 15 empty cells, two tiles each
        size = 1 << (4 * rows).bit_length()   # places in the hash tables, always more than there are boards
        self._now = 0
        self._tables = (np.zeros(size, U), np.zeros(size, np.int32), np.zeros(size, np.int64),
                        np.zeros((4, size), U), np.zeros((4, size), np.int32), np.zeros((4, size), np.int64),
                        np.zeros(1 << 16, np.int32), np.zeros(1 << 16, np.int64))
        self.first, self.played = np.zeros(games, np.int64), np.zeros(games, np.int64)
        self.chance, self.points = np.zeros(rows), np.zeros((rows, 4), np.int64)
        self.ids = np.zeros((rows, 4), np.int32)            # number of the board after each move, -1 if not legal
        self.corners = np.zeros((size, 4), np.int32)        # of every board: the numbers of its four corners
        self.blocks_of = np.zeros((4, size, 4), np.int32)   # of every corner: 4 × number of the block + its place in the corner
        self.blocks = np.zeros((1 << 16) + PADDING, np.int32)
        self.corner_counts = np.zeros(4, np.int64)
        self.q, self.moves = np.zeros(rows), np.zeros(rows, np.int64)
        self.rows = self.boards = self.different_blocks = self.followed = self.singles = 0

    def list(self, previous: np.ndarray, current: np.ndarray, single: np.ndarray):
        """previous: afterstates; current: the board each of them became; single: boards listed by themselves."""
        if len(previous) + len(single) > len(self.first):
            raise ValueError(f"this listing is for {len(self.first)} games at most")
        self._now += 1
        self.followed, self.singles = len(previous), len(single)
        self.rows, self.boards, self.different_blocks = _list(
            previous, current, single, *_TABLES, self._now, *self._tables, self.first, self.played, self.chance,
            self.ids, self.points, self.corners, self.blocks_of, self.blocks, self.corner_counts)

    def score(self, weights, reward_scale: float, cpu_share: float = 0.0):
        """Fills in q and moves: the best move of every row and how good it looks."""
        found = values(weights, self, cpu_share) if self.boards else np.zeros(0, np.float32)
        _best(self.rows, self.ids, self.points, reward_scale, found, self.q, self.moves)

    def averages(self) -> np.ndarray:
        """For every afterstate in `previous`, the average q over the tiles that can come next; no moves count 0."""
        if not self.followed:
            return np.zeros(0, np.float32)
        rows = self.first[self.followed] if self.singles else self.rows
        best = np.where(np.isfinite(self.q[:rows]), self.q[:rows], 0.0)
        return np.add.reduceat(self.chance[:rows] * best, self.first[:self.followed]).astype(np.float32)


# ── The network, from blocks to boards ────────────────────────────────

if mx is not None:
    # Adds up the four blocks of every corner: ReLU(sum + bias), with the sum and the sum of squares of the result.
    _add_blocks = mx.fast.metal_kernel(
        name="shared_corners_add_blocks", input_names=["x", "blocks", "bias"],
        output_names=["out", "sum", "squares"], source="""
        uint row = thread_position_in_grid.y, t = thread_position_in_grid.x;
        uint a = blocks[4*row]*B, b = blocks[4*row+1]*B, c = blocks[4*row+2]*B, d = blocks[4*row+3]*B;
        float total = 0, square = 0;
        for (uint j = t; j < B; j += THREADS) {
            float z = max(x[a+j] + x[b+j] + x[c+j] + x[d+j] + bias[j], 0.0f);
            out[row*B+j] = z; total += z; square += z * z;
        }
        total = simd_sum(total); square = simd_sum(square);
        if (t == 0) { sum[row] = total; squares[row] = square; }
        """)
    # Adds up the four corners of every board, with the layer normalisation of all four together:
    # ReLU((Σ corner·W − mean · Σ W) / deviation + bias).
    _add_corners = mx.fast.metal_kernel(
        name="shared_corners_add_corners",
        input_names=["y0", "y1", "y2", "y3", "sum", "squares", "corners", "start", "row_sums", "bias"],
        output_names=["out"], source="""
        uint row = thread_position_in_grid.y, t = thread_position_in_grid.x; const uint W = C / THREADS;
        uint a = corners[4*row], b = corners[4*row+1], c = corners[4*row+2], d = corners[4*row+3];
        uint a1 = a + start[0], b1 = b + start[1], c1 = c + start[2], d1 = d + start[3];
        float mean = (sum[a1] + sum[b1] + sum[c1] + sum[d1]) / N;
        float square = (squares[a1] + squares[b1] + squares[c1] + squares[d1]) / N;
        float scale = 1.0f / sqrt(square - mean * mean + EPS);  // rsqrt() is less exact, and always to the same side
        float keep[W];  // read everything, then write: taking turns makes the whole pass 1.5 to 1.8 times slower
        for (uint i = 0; i < W; i++) {
            uint j = t * W + i;
            keep[i] = max((y0[a*C+j] + y1[b*C+j] + y2[c*C+j] + y3[d*C+j] - mean * row_sums[j]) * scale + bias[j], 0.0f);
        }
        for (uint i = 0; i < W; i++) out[row*C + t*W + i] = keep[i];
        """.replace("EPS", f"{NORM_EPS}f"))


def _padded(array: np.ndarray, n: int) -> np.ndarray:
    """The first n rows, and rows of zeros up to a multiple of PADDING."""
    size = -(-max(n, 1) // PADDING) * PADDING
    array[n:size] = 0
    return array[:size]


def values(weights, listing: Listing, cpu_share: float = 0.0) -> np.ndarray:
    """
    The network's value of every board in the listing. weights: the arrays of
    published.PublishedLayout. cpu_share: how much of the top left corners goes
    to the CPU's matrix unit, which works beside the GPU.
    """
    filters, size, hidden = weights[0].shape[0], weights[2].shape[0], weights[4].shape[0]
    blocks = mx.array(_padded(listing.blocks, listing.different_blocks))
    corners = mx.array(_padded(listing.corners, listing.boards))
    blocks_of = [_padded(of, n) for of, n in zip(listing.blocks_of, listing.corner_counts)]
    start = np.cumsum([0, *map(len, blocks_of)]).tolist()  # where the corners of each place begin
    blocks_of = mx.array(np.concatenate(blocks_of))

    # Blocks: the first convolution, then what each block adds to a corner at each of the four places
    table = weights[0].transpose(1, 2, 3, 0).reshape(64, filters)
    cells = mx.stack([(blocks >> 12) & 15, 16 + ((blocks >> 8) & 15), 32 + ((blocks >> 4) & 15), 48 + (blocks & 15)], 1)
    x = mx.maximum(table[cells].sum(1) + weights[1], 0)
    x = (x @ weights[2].transpose(1, 2, 0, 3).reshape(4 * size, filters).T).reshape(-1, size)

    # Corners: the second convolution, then what each corner adds to the first hidden layer
    n = len(blocks_of)
    x, total, squares = _add_blocks(
        inputs=[x, blocks_of, weights[3]], template=[("B", size), ("THREADS", THREADS)], grid=(THREADS, n, 1),
        threadgroup=(THREADS, 1, 1), output_shapes=[(n, size), (n,), (n,)], output_dtypes=[mx.float32] * 3)
    parts = []
    for place in range(4):
        w = weights[4].reshape(hidden, 4, size)[:, place].T
        begin, end = start[place], start[place + 1]
        if cpu_share and place == 0:
            cut, w = begin + int((end - begin) * cpu_share), mx.contiguous(w)
            parts.append(mx.concatenate([mx.matmul(x[begin:cut], w, stream=mx.cpu), x[cut:end] @ w]))
        else:
            parts.append(x[begin:end] @ w)

    # Boards: both hidden layers
    n = len(corners)
    x, = _add_corners(
        inputs=[*parts, total, squares, corners, mx.array(start[:4], mx.uint32), weights[4].sum(1), weights[5]],
        template=[("C", hidden), ("N", 4 * size), ("THREADS", THREADS)], grid=(THREADS, n, 1),
        threadgroup=(THREADS, 1, 1), output_shapes=[(n, hidden)], output_dtypes=[mx.float32])
    x = mx.fast.layer_norm(x, None, None, NORM_EPS)  # as in the learning step, so that both round alike
    x = mx.maximum(mx.addmm(weights[7], x, weights[6].T), 0)
    x = mx.addmm(weights[9], x, weights[8].T)[:, 0]
    mx.eval(x)
    return np.array(x)[:listing.boards]
