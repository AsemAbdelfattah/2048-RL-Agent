// ═══════════════════════════════════════════════════════════════
// BOARD RENDERER (absolute-positioned tiles with CSS transitions)
// Everything is sized as a share of the board, so CSS alone decides
// how big a board is and it stays sharp at any width.
// ═══════════════════════════════════════════════════════════════

const ANIM_MS = 150;

const BOARD_PAD = 3;        // % of the board's width
const CELL_GAP = 2.5;       // the stylesheet's .board-bg matches these two
const CELL_SIZE = (100 - 2 * BOARD_PAD - 3 * CELL_GAP) / 4;

function cellOffset(i) {
  return `${BOARD_PAD + i * (CELL_SIZE + CELL_GAP)}%`;
}

class BoardRenderer {
  constructor(containerId) {
    this.container = document.getElementById(containerId);
    this.label = this.container.getAttribute('aria-label') || 'Game board';
    this.animId = 0;

    const bg = document.createElement('div');
    bg.className = 'board-bg';
    for (let i = 0; i < 16; i++) bg.appendChild(document.createElement('div'));
    this.tileLayer = document.createElement('div');
    this.tileLayer.className = 'tile-layer';
    this.container.replaceChildren(bg, this.tileLayer);
  }

  _addTile(r, c, value) {
    const el = document.createElement('div');
    el.className = 'tile';
    el.dataset.value = value;
    el.textContent = value;
    el.style.width = el.style.height = `${CELL_SIZE}%`;
    el.dataset.digits = String(value).length;   // the stylesheet narrows longer numbers
    el.style.left = cellOffset(c);
    el.style.top = cellOffset(r);
    this.tileLayer.appendChild(el);
    return el;
  }

  /** Show a board at once, dropping any slide still in progress. */
  setBoard(board, { merges, spawn } = {}) {
    this.animId++;
    this.tileLayer.replaceChildren();
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        if (board[r][c] === 0) continue;
        const el = this._addTile(r, c, board[r][c]);
        if (merges && merges.has(`${r},${c}`)) el.classList.add('tile-merge');
        if (spawn && spawn[0] === r && spawn[1] === c) el.classList.add('tile-new');
      }
    }
    const rows = board.map(row => row.map(v => v || 'empty').join(', ')).join('; ');
    this.container.setAttribute('aria-label', `${this.label}. Rows from the top: ${rows}`);
  }

  /** Slide the tiles of oldBoard, then show finalBoard with its new tile. */
  animateMove(oldBoard, action, finalBoard, spawn, duration = ANIM_MS) {
    const myId = ++this.animId;
    const { animations } = moveBoardTracked(oldBoard, action);
    const merges = new Set(
      animations.filter(a => a.mergedInto).map(a => `${a.toR},${a.toC}`));

    this.tileLayer.replaceChildren();
    const tiles = animations.map(a => {
      const el = this._addTile(a.fromR, a.fromC, a.value);
      el.style.transition = 'none';
      return el;
    });
    void this.tileLayer.offsetWidth; // apply the start positions before moving

    tiles.forEach((el, i) => {
      el.style.transition = `left ${duration}ms ease-in-out, top ${duration}ms ease-in-out`;
      el.style.left = cellOffset(animations[i].toC);
      el.style.top = cellOffset(animations[i].toR);
    });

    setTimeout(() => {
      if (this.animId === myId) this.setBoard(finalBoard, { merges, spawn });
    }, duration + 10);
  }
}
