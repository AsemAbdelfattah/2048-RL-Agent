// ═══════════════════════════════════════════════════════════════
// BOARD RENDERER (absolute-positioned tiles with CSS transitions)
// Configurable board size for split-screen support.
// ═══════════════════════════════════════════════════════════════

let ANIM_MS = 150;

class BoardRenderer {
  constructor(containerId, opts) {
    this.container = document.getElementById(containerId);
    const boardPx = (opts && opts.size) || 400;
    this.boardPad = 12;
    this.cellGap = 10;
    this.cellSize = (boardPx - 2 * this.boardPad - 3 * this.cellGap) / 4;
    this.tileLayer = null;
    this.animId = 0;
    this._setup(boardPx);
  }

  _setup(boardPx) {
    this.boardPx = boardPx;
    this.container.innerHTML = '';
    this.container.style.width = boardPx + 'px';
    this.container.style.height = boardPx + 'px';

    const bg = document.createElement('div');
    bg.className = 'board-bg';
    for (let i = 0; i < 16; i++) {
      const cell = document.createElement('div');
      cell.className = 'bg-cell';
      bg.appendChild(cell);
    }
    this.container.appendChild(bg);

    this.tileLayer = document.createElement('div');
    this.tileLayer.className = 'tile-layer';
    this.container.appendChild(this.tileLayer);

    requestAnimationFrame(() => this._fitToParent());
    this._resizeHandler = () => this._fitToParent();
    window.addEventListener('resize', this._resizeHandler);
  }

  _fitToParent() {
    // Walk up DOM to find a parent narrower than the board
    let el = this.container.parentElement;
    let avail = 0;
    while (el && el !== document.body) {
      if (el.clientWidth > 0 && el.clientWidth < this.boardPx) {
        avail = el.clientWidth;
        break;
      }
      el = el.parentElement;
    }
    if (avail > 0) {
      const scale = Math.max(avail / this.boardPx, 0.5);
      this.container.style.transform = `scale(${scale})`;
      this.container.style.transformOrigin = 'top center';
      this.container.parentElement.style.height = (this.boardPx * scale) + 'px';
    } else {
      this.container.style.transform = '';
      this.container.parentElement.style.height = '';
    }
  }

  _left(c) { return this.boardPad + c * (this.cellSize + this.cellGap); }
  _top(r)  { return this.boardPad + r * (this.cellSize + this.cellGap); }

  _makeTile(r, c, value) {
    const el = document.createElement('div');
    el.className = 'tile';
    el.dataset.value = value;
    el.textContent = value;
    el.style.width = this.cellSize + 'px';
    el.style.height = this.cellSize + 'px';
    el.style.lineHeight = this.cellSize + 'px';
    el.style.fontSize = this._fontSize(value, this.cellSize);
    el.style.left = this._left(c) + 'px';
    el.style.top  = this._top(r) + 'px';
    this.tileLayer.appendChild(el);
    return el;
  }

  _fontSize(value, cellSize) {
    const base = cellSize * 0.42;
    if (value >= 16384) return (base * 0.5) + 'px';
    if (value >= 1024)  return (base * 0.65) + 'px';
    if (value >= 128)   return (base * 0.75) + 'px';
    if (value >= 16)    return (base * 0.85) + 'px';
    return base + 'px';
  }

  setBoard(board, opts) {
    const merges = opts && opts.merges;
    const spawn  = opts && opts.spawn;

    this.tileLayer.innerHTML = '';
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        if (board[r][c] !== 0) {
          const el = this._makeTile(r, c, board[r][c]);
          if (merges && merges.has(r + ',' + c)) {
            el.classList.add('tile-merge');
          }
          if (spawn && spawn[0] === r && spawn[1] === c) {
            el.classList.add('tile-new');
          }
        }
      }
    }
  }

  animateMove(oldBoard, action, finalBoard, spawnPos, animDuration) {
    this.animId++;
    const myId = this.animId;
    const dur = animDuration != null ? animDuration : ANIM_MS;

    const { animations } = moveBoardTracked(oldBoard, action);

    const merges = new Set();
    animations.forEach(a => {
      if (a.mergedInto) merges.add(a.toR + ',' + a.toC);
    });

    this.tileLayer.innerHTML = '';
    const transition = `left ${dur}ms ease-in-out, top ${dur}ms ease-in-out`;
    const els = [];
    animations.forEach(anim => {
      const el = document.createElement('div');
      el.className = 'tile';
      el.dataset.value = anim.value;
      el.textContent = anim.value;
      el.style.width = this.cellSize + 'px';
      el.style.height = this.cellSize + 'px';
      el.style.lineHeight = this.cellSize + 'px';
      el.style.fontSize = this._fontSize(anim.value, this.cellSize);
      el.style.transition = 'none';
      el.style.left = this._left(anim.fromC) + 'px';
      el.style.top  = this._top(anim.fromR) + 'px';
      this.tileLayer.appendChild(el);
      el._anim = anim;
      els.push(el);
    });

    void this.tileLayer.offsetWidth;

    els.forEach(el => {
      el.style.transition = transition;
      const a = el._anim;
      el.style.left = this._left(a.toC) + 'px';
      el.style.top  = this._top(a.toR) + 'px';
    });

    setTimeout(() => {
      if (this.animId !== myId) return;
      this.setBoard(finalBoard, { merges, spawn: spawnPos });
    }, dur + 10);
  }
}
