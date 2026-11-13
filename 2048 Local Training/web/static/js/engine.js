// ═══════════════════════════════════════════════════════════════
// 2048 GAME ENGINE (mirrors game.py exactly)
// ═══════════════════════════════════════════════════════════════

const ACTION_NAMES  = ['Up', 'Right', 'Down', 'Left'];
const ACTION_ARROWS = ['\u2191 Up', '\u2192 Right', '\u2193 Down', '\u2190 Left'];

function emptyBoard() {
  return [[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]];
}

function copyBoard(b) {
  return b.map(r => [...r]);
}

function boardsEqual(a, b) {
  for (let r = 0; r < 4; r++)
    for (let c = 0; c < 4; c++)
      if (a[r][c] !== b[r][c]) return false;
  return true;
}

function spawnTile(board) {
  const empty = [];
  for (let r = 0; r < 4; r++)
    for (let c = 0; c < 4; c++)
      if (board[r][c] === 0) empty.push([r, c]);
  if (empty.length === 0) return null;
  const [r, c] = empty[Math.floor(Math.random() * empty.length)];
  board[r][c] = Math.random() < 0.9 ? 2 : 4;
  return [r, c];
}

function slideRow(row) {
  const tiles = row.filter(v => v !== 0);
  const merged = [];
  let score = 0;
  let skip = false;
  for (let i = 0; i < tiles.length; i++) {
    if (skip) { skip = false; continue; }
    if (i + 1 < tiles.length && tiles[i] === tiles[i + 1]) {
      const val = tiles[i] * 2;
      merged.push(val);
      score += val;
      skip = true;
    } else {
      merged.push(tiles[i]);
    }
  }
  while (merged.length < 4) merged.push(0);
  return { row: merged, score };
}

function rotateCCW(board, times) {
  let b = copyBoard(board);
  for (let t = 0; t < ((times % 4) + 4) % 4; t++) {
    const nb = emptyBoard();
    for (let r = 0; r < 4; r++)
      for (let c = 0; c < 4; c++)
        nb[3 - c][r] = b[r][c];
    b = nb;
  }
  return b;
}

function moveBoard(board, action) {
  const rotations = [1, 2, 3, 0];
  const k = rotations[action];
  let rotated = rotateCCW(board, k);
  const newBoard = emptyBoard();
  let totalScore = 0;
  for (let r = 0; r < 4; r++) {
    const { row, score } = slideRow(rotated[r]);
    newBoard[r] = row;
    totalScore += score;
  }
  const result = rotateCCW(newBoard, (4 - k) % 4);
  return { board: result, score: totalScore };
}

function getLegalActions(board) {
  const legal = [];
  for (let a = 0; a < 4; a++) {
    const { board: nb } = moveBoard(board, a);
    if (!boardsEqual(nb, board)) legal.push(a);
  }
  return legal;
}

function maxTile(board) {
  let m = 0;
  for (let r = 0; r < 4; r++)
    for (let c = 0; c < 4; c++)
      m = Math.max(m, board[r][c]);
  return m;
}


// ═══════════════════════════════════════════════════════════════
// TILE TRACKING (for smooth slide animations)
// ═══════════════════════════════════════════════════════════════

function unrotatePos(r, c, k) {
  const uk = (4 - k) % 4;
  let pr = r, pc = c;
  for (let t = 0; t < uk; t++) {
    [pr, pc] = [3 - pc, pr];
  }
  return [pr, pc];
}

function moveBoardTracked(board, action) {
  const rotations = [1, 2, 3, 0];
  const k = rotations[action];
  const rotated = rotateCCW(board, k);

  const animations = [];
  const newBoard = emptyBoard();
  let totalScore = 0;

  for (let r = 0; r < 4; r++) {
    const tiles = [];
    for (let c = 0; c < 4; c++) {
      if (rotated[r][c] !== 0) {
        tiles.push({ value: rotated[r][c], col: c });
      }
    }

    let destCol = 0;
    let i = 0;
    while (i < tiles.length) {
      if (i + 1 < tiles.length && tiles[i].value === tiles[i + 1].value) {
        const merged = tiles[i].value * 2;
        newBoard[r][destCol] = merged;
        totalScore += merged;

        const [toR, toC]   = unrotatePos(r, destCol, k);
        const [fr1, fc1]   = unrotatePos(r, tiles[i].col, k);
        const [fr2, fc2]   = unrotatePos(r, tiles[i + 1].col, k);

        animations.push({ fromR: fr1, fromC: fc1, toR, toC, value: tiles[i].value, mergedInto: merged });
        animations.push({ fromR: fr2, fromC: fc2, toR, toC, value: tiles[i + 1].value, mergedInto: merged });

        i += 2;
      } else {
        newBoard[r][destCol] = tiles[i].value;

        const [toR, toC] = unrotatePos(r, destCol, k);
        const [fr, fc]   = unrotatePos(r, tiles[i].col, k);

        animations.push({ fromR: fr, fromC: fc, toR, toC, value: tiles[i].value, mergedInto: null });

        i++;
      }
      destCol++;
    }
  }

  const result = rotateCCW(newBoard, (4 - k) % 4);
  return { board: result, score: totalScore, animations };
}
