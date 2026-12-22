// ═══════════════════════════════════════════════════════════════
// HOW IT WORKS — Educational content interactivity
// ═══════════════════════════════════════════════════════════════

let versionData = null;
let selectedChannel = -1;

const SAMPLE_BOARD = [
  [2,    0,    4,   64],
  [0,    8,   16,  128],
  [2,   32,   64,  256],
  [4,  128,  512, 1024],
];

let _chartResizeTimer = null;

function initLearn() {
  renderEncodingDemo();
  fetchTrainingHistory();
  initScrollSpy();

  // Debounced chart redraw on resize/orientation change
  window.addEventListener('resize', () => {
    clearTimeout(_chartResizeTimer);
    _chartResizeTimer = setTimeout(() => {
      drawVersionChart();
    }, 250);
  });
}


// ═══════════════════════════════════════════════════════════════
// ONE-HOT ENCODING DEMO
// ═══════════════════════════════════════════════════════════════

function encodeBoard(board) {
  const channels = Array.from({ length: 16 }, () =>
    Array.from({ length: 4 }, () => Array(4).fill(0))
  );
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      const val = board[r][c];
      const ch = val === 0 ? 0 : Math.round(Math.log2(val));
      if (ch >= 0 && ch < 16) channels[ch][r][c] = 1;
    }
  }
  return channels;
}

function renderEncodingDemo() {
  const boardEl = document.getElementById('encoding-board');
  const gridEl = document.getElementById('channel-grid');
  if (!boardEl || !gridEl) return;

  const channels = encodeBoard(SAMPLE_BOARD);
  const channelNames = ['Empty', '2', '4', '8', '16', '32', '64', '128',
                         '256', '512', '1024', '2048', '4096', '8192', '16384', '32768'];

  // Render main board
  boardEl.innerHTML = '';
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      const cell = document.createElement('div');
      cell.className = 'demo-cell';
      cell.id = `enc-cell-${r}-${c}`;
      cell.textContent = SAMPLE_BOARD[r][c] || '';
      if (SAMPLE_BOARD[r][c] > 0) {
        cell.style.color = 'var(--text)';
      }
      boardEl.appendChild(cell);
    }
  }

  // Render channel mini-grids (only channels with data)
  gridEl.innerHTML = '';
  channels.forEach((ch, i) => {
    const hasData = ch.flat().some(v => v > 0);
    if (!hasData && i > 0) return;

    const wrapper = document.createElement('div');
    wrapper.className = 'channel-mini';
    wrapper.setAttribute('role', 'button');
    wrapper.setAttribute('tabindex', '0');
    wrapper.setAttribute('aria-label', `Channel ${channelNames[i]}`);
    wrapper.setAttribute('aria-pressed', 'false');
    wrapper.onclick = () => selectChannel(i, channels);
    wrapper.onkeydown = (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        selectChannel(i, channels);
      }
    };

    const label = document.createElement('div');
    label.className = 'ch-label';
    label.textContent = channelNames[i];
    wrapper.appendChild(label);

    const grid = document.createElement('div');
    grid.className = 'mini-grid';
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        const cell = document.createElement('div');
        cell.className = 'mini-cell' + (ch[r][c] ? ' hot' : '');
        grid.appendChild(cell);
      }
    }
    wrapper.appendChild(grid);
    gridEl.appendChild(wrapper);
  });

  // Pre-select the "4" channel (index 2 = log2(4))
  selectChannel(2, channels);
}

function selectChannel(chIdx, channels) {
  selectedChannel = selectedChannel === chIdx ? -1 : chIdx;

  // Update mini-grid highlights and aria-pressed
  const minis = document.querySelectorAll('.channel-mini');
  minis.forEach(el => {
    el.classList.remove('active');
    el.setAttribute('aria-pressed', 'false');
  });
  if (selectedChannel >= 0) {
    minis.forEach((el, i) => {
      const label = el.querySelector('.ch-label').textContent;
      const names = ['Empty', '2', '4', '8', '16', '32', '64', '128',
                     '256', '512', '1024', '2048', '4096', '8192', '16384', '32768'];
      const idx = names.indexOf(label);
      if (idx === selectedChannel) {
        el.classList.add('active');
        el.setAttribute('aria-pressed', 'true');
      }
    });
  }

  // Highlight corresponding cells on main board
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      const cell = document.getElementById(`enc-cell-${r}-${c}`);
      if (!cell) continue;
      cell.classList.remove('highlight');
      if (selectedChannel >= 0 && channels[selectedChannel][r][c]) {
        cell.classList.add('highlight');
      }
    }
  }
}


// ═══════════════════════════════════════════════════════════════
// VERSION EVOLUTION CHART
// ═══════════════════════════════════════════════════════════════

async function fetchTrainingHistory() {
  try {
    const resp = await apiFetch('/api/training-history');
    const data = await resp.json();
    versionData = data.versions;
    drawVersionChart();
  } catch (e) {
    console.error('Failed to load training history:', e);
  }
}

function drawVersionChart() {
  const canvas = document.getElementById('version-canvas');
  if (!canvas || !versionData) return;

  const ctx = canvas.getContext('2d');
  const dpr = window.devicePixelRatio || 1;

  // Set canvas size
  const rect = canvas.parentElement.getBoundingClientRect();
  canvas.width = rect.width * dpr;
  canvas.height = 280 * dpr;
  canvas.style.width = rect.width + 'px';
  canvas.style.height = '280px';
  ctx.scale(dpr, dpr);

  const W = rect.width;
  const H = 280;
  const pad = { top: 30, right: 20, bottom: 50, left: 60 };
  const chartW = W - pad.left - pad.right;
  const chartH = H - pad.top - pad.bottom;

  // Clear
  ctx.fillStyle = '#12121f';
  ctx.fillRect(0, 0, W, H);

  const maxScore = Math.max(...versionData.map(v => v.avg_score)) * 1.15;
  const barWidth = Math.min(60, chartW / versionData.length * 0.6);
  const gap = (chartW - barWidth * versionData.length) / (versionData.length + 1);

  // Grid lines
  ctx.strokeStyle = '#2a2a40';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad.top + chartH * (1 - i / 4);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(W - pad.right, y);
    ctx.stroke();

    ctx.fillStyle = '#5a5a7a';
    ctx.font = '11px Inter, sans-serif';
    ctx.textAlign = 'right';
    ctx.fillText(formatNumber(Math.round(maxScore * i / 4)), pad.left - 8, y + 4);
  }

  // Bars
  const colors = ['#4a5568', '#6b7280', '#a78bfa', '#00d4ff', '#edc22e'];

  versionData.forEach((v, i) => {
    const x = pad.left + gap + i * (barWidth + gap);
    const barH = (v.avg_score / maxScore) * chartH;
    const y = pad.top + chartH - barH;

    // Bar
    const grad = ctx.createLinearGradient(x, y, x, y + barH);
    grad.addColorStop(0, colors[i] || colors[colors.length - 1]);
    grad.addColorStop(1, colors[i] ? colors[i] + '88' : '#edc22e88');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.roundRect(x, y, barWidth, barH, [4, 4, 0, 0]);
    ctx.fill();

    // Label
    ctx.fillStyle = '#e0e0f0';
    ctx.font = 'bold 11px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(`v${v.version}`, x + barWidth / 2, H - pad.bottom + 16);

    // Score on top
    ctx.fillStyle = '#8888a8';
    ctx.font = '10px Inter, sans-serif';
    ctx.fillText(formatNumber(v.avg_score), x + barWidth / 2, y - 6);

    // Max tile badge
    ctx.fillStyle = v.max_tile >= 4096 ? '#a855f7' : v.max_tile >= 2048 ? '#edc22e' : '#5a5a7a';
    ctx.font = 'bold 9px Inter, sans-serif';
    ctx.fillText(v.max_tile, x + barWidth / 2, H - pad.bottom + 30);
  });

  // Y-axis label
  ctx.save();
  ctx.translate(14, pad.top + chartH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillStyle = '#5a5a7a';
  ctx.font = '11px Inter, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('Avg training score', 0, 0);
  ctx.restore();

  // Click handler
  canvas.onclick = (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    versionData.forEach((v, i) => {
      const x = pad.left + gap + i * (barWidth + gap);
      if (mx >= x && mx <= x + barWidth) {
        showVersionDetail(v);
      }
    });
  };
}

function showVersionDetail(v) {
  const el = document.getElementById('version-detail');
  el.classList.add('visible');
  document.getElementById('vd-title').textContent = `v${v.version}: ${v.name}`;
  document.getElementById('vd-description').textContent = v.description;
  document.getElementById('vd-stats').innerHTML =
    `Avg: <strong>${formatNumber(v.avg_score)}</strong> &bull; Best: <strong>${formatNumber(v.best_score)}</strong> &bull; Max tile: <strong>${v.max_tile}</strong> &bull; Params: <strong>${formatNumber(v.params)}</strong>`;
  document.getElementById('vd-insight').textContent = v.key_insight;

  const tagsEl = document.getElementById('vd-tags');
  tagsEl.innerHTML = '';
  v.techniques.forEach(t => {
    const tag = document.createElement('span');
    tag.className = 'tech-tag';
    tag.textContent = t;
    tagsEl.appendChild(tag);
  });
}


// ═══════════════════════════════════════════════════════════════
// ACCORDION
// ═══════════════════════════════════════════════════════════════

function toggleAccordion(header) {
  const item = header.parentElement;
  const isOpen = item.classList.toggle('open');
  header.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
}


// ═══════════════════════════════════════════════════════════════
// SCROLL SPY
// ═══════════════════════════════════════════════════════════════

function scrollLearn(e, id) {
  e.preventDefault();
  document.getElementById(id).scrollIntoView({ behavior: 'smooth' });
}

function initScrollSpy() {
  const sections = document.querySelectorAll('.learn-section');
  const links = document.querySelectorAll('.learn-nav a');

  const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        links.forEach(l => {
          l.classList.remove('active');
          l.removeAttribute('aria-current');
        });
        const link = document.querySelector(`.learn-nav a[href="#${entry.target.id}"]`);
        if (link) {
          link.classList.add('active');
          link.setAttribute('aria-current', 'true');
        }
      }
    });
  }, { threshold: 0.3 });

  sections.forEach(s => observer.observe(s));
}
