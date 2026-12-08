/* ToneLab frontend — zero dependencies, vanilla JS + canvas charts. */
'use strict';

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const TONE_CN = { 1: '升调', 0: '降调' };
const SHAPE_CN = { rising: '升调', falling: '降调' };
const SCORE_TOL = 0.0004;

const state = {
  single: null,
  seats: null,
  report: null,
  recorded: [],
  subtitle: null,          // episode + summary + queue from /api/subtitle/episode
  subSelectedId: null,
  subCircling: false,
  rows: new Map(),   // id -> unified row
  tab: 'train',
  page: 1,
  pageSizeTrain: 50,
  pageSizeRecon: 100,
  search: '',
  toneFilter: '',
  selectedId: null,
  curveHoverFrame: null,
  curveGeom: null,
  rec: null,
  recTimer: null,
  recAudio: null,
  recChunks: null,
  recCtx: null,
  recStream: null,
  recProcessor: null,
};

/* ---------------- data loading ---------------- */

async function getJson(url) {
  const res = await fetch(url, { cache: 'no-store' });
  if (!res.ok) throw new Error(`${url} -> ${res.status}`);
  return res.json();
}

async function boot() {
  try {
    const [single, seats, report, recorded] = await Promise.all([
      getJson('/api/train/single').catch(() => null),
      getJson('/api/train/seats').catch(() => null),
      getJson('/api/report').catch(() => null),
      getJson('/api/recorded').catch(() => []),
    ]);
    state.single = single;
    state.seats = seats;
    state.report = report;
    state.recorded = Array.isArray(recorded) ? recorded : [];
    state.subtitle = await getJson('/api/subtitle/episode').catch(() => null);
    buildRows();
    renderKpis();
    renderVerify();
    renderUpdateTable();
    drawLossChart();
    switchTab('train');
    renderRecordedCount();
    renderSubtitle();
    bindUi();
    if (state.recorded.length) {
      // keep count fresh; nothing auto-selected
    }
  } catch (err) {
    $('#listBody').innerHTML = `<div class="empty-state"><p>数据加载失败：${escapeHtml(String(err.message || err))}</p><p class="muted">请先运行 npm run train 或 bash scripts/run_acceptance.sh，然后 npm start</p></div>`;
  }
}

function buildRows() {
  state.rows.clear();
  const sRes = state.single?.results || {};
  const tRes = state.seats?.results || {};
  const seatMap = state.seats?.seatMap || {};
  for (const [id, s] of Object.entries(sRes)) {
    const t = tRes[id] || null;
    state.rows.set(id, {
      id,
      origNo: s.origNo,
      split: s.split,
      label: s.label,
      tone: s.tone,
      wav: s.wav,
      contour: s.contourHz,
      peakFrame: s.peakFrame,
      peakTimeMs: s.peakTimeMs,
      shape: s.shape,
      score: s.score,
      pred: s.pred,
      peakT: t ? t.peakFrame : null,
      peakTimeT: t ? t.peakTimeMs : null,
      shapeT: t ? t.shape : null,
      scoreT: t ? t.score : null,
      predT: t ? t.pred : null,
      diffScore: t ? Math.abs(t.score - s.score) : null,
      diffPeak: t ? Math.abs(t.peakFrame - s.peakFrame) : null,
      seat: seatMap[id] || null,
      orderPos: state.seats?.order?.indexOf(id) + 1 ?? null,
    });
  }
  for (const r of state.recorded) {
    state.rows.set(r.id, {
      id: r.id, origNo: null, split: 'recorded', label: null, tone: null,
      wav: r.wav, contour: r.contourHz, peakFrame: r.peakFrame, peakTimeMs: r.peakTimeMs,
      shape: r.shape, score: r.score, pred: r.pred,
      peakT: null, scoreT: null, predT: null, diffScore: null, diffPeak: null, seat: null, orderPos: null,
      recordedAt: r.recordedAt,
    });
  }
}

function audioUrl(row) {
  if (row?.wav) return '/audio/' + String(row.wav).replace(/^audio\//, '');
  if (row?.split === 'train' && /^T\d{4}$/.test(row.id)) return `/audio/train/${row.id}.wav`;
  if (row?.split === 'held' && /^H\d{2}$/.test(row.id)) return `/audio/held/${row.id}.wav`;
  if (row?.split === 'recorded' && /^R/.test(row.id)) return `/audio/recorded/${row.id}.wav`;
  return '';
}

function escapeHtml(v) {
  return String(v ?? '').replace(/[&<>"']/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
}

function fmtScore(v, digits = 4) {
  return v == null ? '—' : Number(v).toFixed(digits);
}

/* ---------------- KPI strip ---------------- */

function renderKpis() {
  const r = state.report;
  const eq = r?.metrics?.equivalence || {};
  const perf = r?.metrics?.performance || {};
  const overall = r?.ok;
  const checksPass = r?.checks?.filter((c) => c.pass).length ?? 0;
  const checksTotal = r?.checks?.length ?? 0;
  const heldAcc = state.single?.heldMetrics?.accuracy;
  const initFp = state.single?.init?.fingerprint || '—';
  const sub = r?.metrics?.subtitle;
  const subRet = r?.metrics?.subtitleReturns;
  const subBatch = r?.metrics?.subtitleBatch;

  const cards = [
    { label: '训练录音（等长）', value: '1800 条', sub: '升调 900 · 降调 900 · 0.5s · 16kHz' },
    { label: '留出句', value: '36 条', sub: `升 18 / 降 18 · 模型准确率 ${heldAcc != null ? (heldAcc * 100).toFixed(0) + '%' : '—'}`, cls: 'good' },
    { label: '等量更新', value: '4 × 450', sub: `lr ${state.single?.learningRate ?? 0.35} · 初始 ${initFp}` },
    { label: '分数最大差', value: eq.maxScoreDiff != null ? eq.maxScoreDiff.toExponential(1) : '—', sub: `阈值 ≤ ${SCORE_TOL} · 全 ${eq.comparedClips || 1836} 句`, cls: (eq.maxScoreDiff != null && eq.maxScoreDiff <= SCORE_TOL) ? 'good' : 'warn' },
    { label: '峰位最大差', value: `${eq.maxPeakFrameDiff ?? '—'} 帧`, sub: '阈值 ≤ 1 帧（10ms/帧）', cls: (eq.maxPeakFrameDiff <= 1) ? 'good' : 'warn' },
    { label: '调型一致', value: eq.typeAgreement || '—', sub: `预测一致 ${eq.predictionAgreement || '—'}`, cls: 'good' },
    { label: '三席实际训练', value: perf.seatsElapsedMs != null ? (perf.seatsElapsedMs / 1000).toFixed(2) + 's' : '—', sub: `限 360s · 亲和 ${perf.affinity || '未绑定'}`, cls: 'good' },
    { label: '字幕歧义双入口', value: sub ? `${sub.identicalEntries}/${sub.cases}` : '—', sub: '圈选 / 整集批量交出相同说话人·版本·切点', cls: sub && sub.identicalEntries === sub.cases ? 'good' : 'warn' },
    { label: '字幕逐句退回', value: subRet ? `${subRet.returns} 次` : '—', sub: '邻句不动 · 已退回版本不再重现', cls: 'good' },
    { label: '四核批量交接', value: subBatch?.batchMs != null ? `${subBatch.batchMs} ms` : '—', sub: `限 3000 ms · ${subBatch?.workerCount ?? 4} 席`, cls: 'good' },
    { label: '验收结论', value: overall == null ? '未运行' : overall ? '全部通过' : '存在失败', sub: `${checksPass}/${checksTotal} 项检查`, cls: overall ? 'good' : 'fail' },
  ];
  $('#kpis').innerHTML = cards.map((c) => `
    <div class="kpi ${c.cls || ''}">
      <div class="k-label">${c.label}</div>
      <div class="k-value">${escapeHtml(c.value)}</div>
      <div class="k-sub" title="${escapeHtml(c.sub)}">${escapeHtml(c.sub)}</div>
    </div>`).join('');
  $('#pinChip').textContent = perf.affinity ? `CPU 亲和 ${perf.affinity}` : '三核验收';
}

/* ---------------- tabs & lists ---------------- */

function bindUi() {
  $$('.tab').forEach((btn) => btn.addEventListener('click', () => switchTab(btn.dataset.tab)));
  $('#searchInput').addEventListener('input', (e) => { state.search = e.target.value.trim(); state.page = 1; renderList(); });
  $('#toneFilter').addEventListener('change', (e) => { state.toneFilter = e.target.value; state.page = 1; renderList(); });
  $('#btnVerifyTop').addEventListener('click', rerunVerify);
  $('#btnVerifyPanel').addEventListener('click', rerunVerify);
  $('#btnRecordTop').addEventListener('click', openRecordModal);
  $('#recClose').addEventListener('click', closeRecordModal);
  $('#recCloseX').addEventListener('click', closeRecordModal);
  $('#recordModal').addEventListener('click', (e) => { if (e.target.id === 'recordModal') closeRecordModal(); });
  $('#recStart').addEventListener('click', startRecording);
  $('#recStop').addEventListener('click', stopRecordingAndAnalyze);
  $('#playBtn').addEventListener('click', togglePlay);
  const player = $('#player');
  player.addEventListener('play', () => { $('#playBtn').textContent = '❚❚'; });
  player.addEventListener('pause', () => { $('#playBtn').textContent = '▶'; });
  player.addEventListener('ended', () => { $('#playBtn').textContent = '▶'; });

  // Delegated clicks on list items / play buttons.
  $('#listBody').addEventListener('click', (e) => {
    const playBtn = e.target.closest('[data-play]');
    if (playBtn) {
      e.stopPropagation();
      selectRow(playBtn.dataset.play, { forcePlay: true });
      return;
    }
    const item = e.target.closest('[data-id]');
    if (item) selectRow(item.dataset.id, { play: $('#autoplayChk').checked });
  });
  $('#listBody').addEventListener('keydown', (e) => {
    if ((e.key === 'Enter' || e.key === ' ') && e.target.matches('[data-id]')) {
      e.preventDefault();
      selectRow(e.target.dataset.id, { play: $('#autoplayChk').checked });
    }
  });

  bindSubtitleUi();

  // Curve hover.
  const canvas = $('#curveChart');
  canvas.addEventListener('mousemove', onCurveHover);
  canvas.addEventListener('mouseleave', () => { state.curveHoverFrame = null; $('#chartTip').hidden = true; drawCurve(); });

  window.addEventListener('resize', () => { drawCurve(); drawLossChart(); drawSubCurve(); });
}

function switchTab(tab) {
  state.tab = tab;
  state.page = 1;
  $$('.tab').forEach((b) => b.classList.toggle('active', b.dataset.tab === tab));
  const showFilters = tab === 'train' || tab === 'reconcile';
  $('#filters').style.display = showFilters ? 'flex' : 'none';
  $('.layout').style.display = tab === 'subtitle' ? 'none' : '';
  $('#subtitlePanel').hidden = tab !== 'subtitle';
  renderList();
  if (tab === 'subtitle') renderSubtitle();
}

function renderRecordedCount() {
  $('#recCount').textContent = state.recorded.length;
}

function filteredTrainRows() {
  const q = state.search.toLowerCase().replace(/^#/, '');
  return [...state.rows.values()]
    .filter((r) => r.split === 'train')
    .filter((r) => !state.toneFilter || String(r.label) === state.toneFilter)
    .filter((r) => {
      if (!q) return true;
      return r.id.toLowerCase().includes(q) ||
        String(r.origNo) === q ||
        String(r.origNo).padStart(4, '0').includes(q) ||
        (`t${String(r.origNo).padStart(4, '0')}`).includes(q);
    })
    .sort((a, b) => a.origNo - b.origNo);
}

function filteredHeldRows() {
  const q = state.search.toLowerCase();
  return [...state.rows.values()]
    .filter((r) => r.split === 'held')
    .filter((r) => !state.toneFilter || String(r.label) === state.toneFilter)
    .filter((r) => !q || r.id.toLowerCase().includes(q) || String(r.origNo).includes(q))
    .sort((a, b) => a.id.localeCompare(b.id));
}

function filteredReconRows() {
  const q = state.search.toLowerCase();
  return (state.seats?.order || [])
    .map((id, i) => ({ row: state.rows.get(id), pos: i + 1 }))
    .filter(({ row }) => row)
    .filter(({ row, pos }) => {
      if (!q) return true;
      return row.id.toLowerCase().includes(q) || String(row.origNo).includes(q) || String(pos).includes(q);
    });
}

function filteredRecordedRows() {
  return state.recorded.map((r) => state.rows.get(r.id)).filter(Boolean);
}

function renderList() {
  const body = $('#listBody');
  const pager = $('#pager');
  pager.innerHTML = '';

  if (state.tab === 'train') {
    const rows = filteredTrainRows();
    const totalPages = Math.max(1, Math.ceil(rows.length / state.pageSizeTrain));
    state.page = Math.min(state.page, totalPages);
    const start = (state.page - 1) * state.pageSizeTrain;
    const pageRows = rows.slice(start, start + state.pageSizeTrain);
    body.innerHTML = pageRows.map(rowItemHtml).join('') || emptyListHtml('没有匹配的训练句');
    paintSparklines(body);
    pager.innerHTML = pagerHtml(state.page, totalPages, rows.length, state.pageSizeTrain, '原号顺序');
  } else if (state.tab === 'held') {
    const rows = filteredHeldRows();
    const cards = rows.map(heldCardHtml).join('');
    body.innerHTML = cards
      ? `<div class="held-grid">${cards}</div>`
      : emptyListHtml('没有匹配的留出句');
    paintSparklines(body);
    pager.innerHTML = `<span>36 条留出句：逐条点击 ▶ 试听，曲线与单路参考对照</span>`;
  } else if (state.tab === 'reconcile') {
    const rows = filteredReconRows();
    const totalPages = Math.max(1, Math.ceil(rows.length / state.pageSizeRecon));
    state.page = Math.min(state.page, totalPages);
    const start = (state.page - 1) * state.pageSizeRecon;
    const pageRows = rows.slice(start, start + state.pageSizeRecon);
    body.innerHTML = `<div class="table-scroll" style="max-height:62vh"><table class="data-table">
      <thead><tr><th>打散位置</th><th>原号</th><th>编号</th><th>更新批</th><th>普查席</th><th>梯度席</th><th>单路峰</th><th>三席峰</th><th>Δ峰</th><th>单路分</th><th>三席分</th><th>Δ分</th></tr></thead>
      <tbody>${pageRows.map(reconRowHtml).join('')}</tbody></table></div>`;
    pager.innerHTML = pagerHtml(state.page, totalPages, rows.length, state.pageSizeRecon, '打散顺序 ↔ 原号');
  } else if (state.tab === 'recorded') {
    const rows = filteredRecordedRows();
    const cards = rows.map(recCardHtml).join('');
    body.innerHTML = cards
      ? `<div class="held-grid">${cards}</div>`
      : `<div class="empty-state"><p>还没有浏览器录入的句子</p><p class="muted">点右上角「麦克风录入」，录一段 0.5 秒左右的升/降调</p></div>`;
    paintSparklines(body);
    pager.innerHTML = `<span>本次会话录入 ${rows.length} 条（服务端已持久化到 artifacts/recorded.json）</span>`;
  }
  markActiveItem();
  bindPager(pager);
}

function emptyListHtml(msg) {
  return `<div class="empty-state" style="padding:50px 20px"><p>${escapeHtml(msg)}</p></div>`;
}

function pagerHtml(page, totalPages, total, size, label) {
  return `<span>${label} · 共 ${total} 条 · 第 ${page}/${totalPages} 页（每页 ${size}）</span>
    <span class="pg-btns">
      <button class="btn" data-pg="first" ${page <= 1 ? 'disabled' : ''}>首页</button>
      <button class="btn" data-pg="prev" ${page <= 1 ? 'disabled' : ''}>上一页</button>
      <button class="btn" data-pg="next" ${page >= totalPages ? 'disabled' : ''}>下一页</button>
      <button class="btn" data-pg="last" ${page >= totalPages ? 'disabled' : ''}>末页</button>
    </span>`;
}

function bindPager(pager) {
  pager.querySelectorAll('[data-pg]').forEach((b) => b.addEventListener('click', () => {
    const act = b.dataset.pg;
    if (act === 'first') state.page = 1;
    if (act === 'prev') state.page = Math.max(1, state.page - 1);
    if (act === 'next') state.page += 1;
    if (act === 'last') state.page = 99999;
    renderList();
  }));
}

function markActiveItem() {
  if (!state.selectedId) return;
  $$('#listBody [data-id]').forEach((el) => {
    if (el.dataset.id === state.selectedId) el.classList.add('active');
  });
}

function toneTag(label) {
  if (label === 1) return `<span class="tag rise">升调</span>`;
  if (label === 0) return `<span class="tag fall">降调</span>`;
  return `<span class="tag seat">录入</span>`;
}

function shapeTag(shape) {
  if (shape === 'rising') return `<span class="tag rise">调型·升</span>`;
  if (shape === 'falling') return `<span class="tag fall">调型·降</span>`;
  return '';
}

function rowItemHtml(r) {
  const seatTxt = r.seat ? `更新${r.seat.update}·席${r.seat.gradSeat + 1}` : (r.split === 'recorded' ? '麦克风' : '单路');
  const diffTxt = r.diffScore != null ? `Δ分 ${r.diffScore.toExponential(1)}` : '参考';
  return `<div class="row-item" data-id="${r.id}" role="button" tabindex="0">
    <div class="row-orig">原号<br><b style="font-size:14px;color:var(--ink)">#${r.origNo}</b></div>
    <div class="row-main">
      <div class="row-id">${r.id} ${toneTag(r.label)} ${shapeTag(r.shape)}</div>
      <div class="row-sub">
        <span class="peak-mini">峰位 #${r.peakFrame} 帧 · ${r.peakTimeMs}ms</span>
        <span class="score-mini">P(升)=${fmtScore(r.score)}</span>
        <span class="score-mini">${diffTxt}</span>
        <span class="tag seat">${seatTxt}</span>
      </div>
    </div>
    <div class="row-right">
      <button class="mini-play" data-play="${r.id}" title="试听原音">▶</button>
    </div>
  </div>`;
}

function heldCardHtml(r) {
  return `<div class="held-card" data-id="${r.id}" role="button" tabindex="0">
    <div class="hc-top">
      <span class="hc-id">${r.id} <span class="muted" style="font-size:11px">#${r.origNo}</span></span>
      ${toneTag(r.label)}
    </div>
    <canvas class="spark" data-spark="${r.id}" width="420" height="88"></canvas>
    <div class="hc-foot">
      <span>${shapeTag(r.shape)} 峰#${r.peakFrame}</span>
      <span style="display:flex;align-items:center;gap:6px">
        <span class="score-mini">${fmtScore(r.score, 3)}</span>
        <button class="hc-play" data-play="${r.id}" title="逐条试听">▶</button>
      </span>
    </div>
  </div>`;
}

function recCardHtml(r) {
  return `<div class="held-card" data-id="${r.id}" role="button" tabindex="0">
    <div class="hc-top">
      <span class="hc-id">${r.id}</span>
      <span class="tag seat">录入</span>
    </div>
    <canvas class="spark" data-spark="${r.id}" width="420" height="88"></canvas>
    <div class="hc-foot">
      <span>${shapeTag(r.shape)} 峰#${r.peakFrame} · ${r.peakTimeMs}ms</span>
      <span style="display:flex;align-items:center;gap:6px">
        <span class="score-mini">${r.score != null ? fmtScore(r.score, 3) : '无模型'}</span>
        <button class="hc-play" data-play="${r.id}" title="试听录音">▶</button>
      </span>
    </div>
  </div>`;
}

function reconRowHtml({ row: r, pos }) {
  const dPeakCls = r.diffPeak === 0 ? 'diff-zero' : '';
  const dScoreCls = r.diffScore != null && r.diffScore <= SCORE_TOL ? 'diff-zero' : '';
  return `<tr class="clickable" data-id="${r.id}">
    <td class="mono">${pos}</td>
    <td class="mono">#${r.origNo}</td>
    <td class="mono"><b>${r.id}</b></td>
    <td>第 ${r.seat?.update ?? '—'} 次</td>
    <td>席 ${r.seat?.censusSeat != null ? r.seat.censusSeat + 1 : '—'}</td>
    <td>席 ${r.seat?.gradSeat != null ? r.seat.gradSeat + 1 : '—'}</td>
    <td class="mono">${r.peakFrame}（${r.peakTimeMs}ms）</td>
    <td class="mono">${r.peakT ?? '—'}（${r.peakTimeT ?? '—'}ms）</td>
    <td class="mono ${dPeakCls}">${r.diffPeak ?? '—'}</td>
    <td class="mono">${fmtScore(r.score, 6)}</td>
    <td class="mono">${fmtScore(r.scoreT, 6)}</td>
    <td class="mono ${dScoreCls}">${r.diffScore != null ? r.diffScore.toExponential(2) : '—'}</td>
  </tr>`;
}

function paintSparklines(container) {
  container.querySelectorAll('canvas[data-spark]').forEach((cv) => {
    const r = state.rows.get(cv.dataset.spark);
    if (r) drawSparkline(cv, r.contour, r.peakFrame, r.shape);
  });
}

/* ---------------- inspector ---------------- */

function selectRow(id, opts = {}) {
  const r = state.rows.get(id);
  if (!r) return;
  state.selectedId = id;
  state.curveHoverFrame = null;
  $('#inspectorEmpty').hidden = true;
  $('#inspector').hidden = false;
  renderInspector(r);
  drawCurve();
  markActiveItem();

  const player = $('#player');
  const url = audioUrl(r);
  if (url) {
    player.src = url;
    try { player.load(); } catch { /* no-op */ }
    if (opts.forcePlay || opts.play) {
      safePlay(player);
    }
  } else {
    player.removeAttribute('src');
  }
}

function safePlay(player) {
  try {
    const p = player.play();
    if (p && typeof p.catch === 'function') p.catch(() => {});
  } catch { /* autoplay policy or unsupported media */ }
}

function togglePlay() {
  const player = $('#player');
  if (!player.src) return;
  if (player.paused) safePlay(player);
  else player.pause();
}

function renderInspector(r) {
  const isRec = r.split === 'recorded';
  $('#inspTitle').textContent = isRec ? r.id : `${r.id}　原号 #${r.origNo}`;
  const splitCn = { train: '训练批录音', held: '36 条留出句之一', recorded: '浏览器麦克风录入' }[r.split] || r.split;
  $('#inspMeta').innerHTML = `
    <span>来源：${splitCn}</span>
    <span>时长 0.500s · 16kHz · 49 分析帧（帧长20ms / 步长10ms）</span>
    ${r.label != null ? `<span>录入真值：<b>${TONE_CN[r.label]}</b></span>` : ''}
    ${r.recordedAt ? `<span>时间：${new Date(r.recordedAt).toLocaleString('zh-CN')}</span>` : ''}`;

  const badge = $('#inspTone');
  if (isRec || r.label == null) {
    badge.className = 'tone-badge rec';
    badge.textContent = SHAPE_CN[r.shape] || '待判读';
  } else {
    badge.className = 'tone-badge ' + (r.shape === 'rising' ? 'rise' : 'fall');
    badge.textContent = `判读：${SHAPE_CN[r.shape]}`;
  }

  $('#playerNote').textContent = audioUrl(r) ? '原音 WAV（点击 ▶ 或行内播放键）' : '无音频';

  const peakPillS = `<div class="peak-pill">单路参考峰位：<b>第 ${r.peakFrame} 帧</b> · 窗中心 ${r.peakTimeMs} ms · 峰值 ${r.contour[r.peakFrame]?.toFixed(1)} Hz</div>`;
  const peakPillT = r.peakT != null
    ? `<div class="peak-pill">三席混批峰位：<b>第 ${r.peakT} 帧</b> · ${r.peakTimeT} ms · Δ = <b style="color:${r.diffPeak <= 1 ? 'var(--ok)' : 'var(--fail)'}">${r.diffPeak} 帧</b>（阈值 ≤1）</div>`
    : `<div class="peak-pill">单路参考曲线（录入句由同一参考模型判读）</div>`;
  $('#peakReadout').innerHTML = peakPillS + peakPillT;

  const predCn = (p) => p == null ? '—' : (p === 1 ? '升调' : '降调');
  const scoreCards = `
    <div class="score-card single">
      <div class="sc-label">单路 · 升调得分 P(升)</div>
      <div class="sc-value">${fmtScore(r.score, 8)}</div>
      <div class="sc-sub">预测：${predCn(r.pred)}${r.label != null ? ` · 真值 ${TONE_CN[r.label]}` : ''}</div>
    </div>
    <div class="score-card seats">
      <div class="sc-label">三席混批 · 升调得分 P(升)</div>
      <div class="sc-value">${fmtScore(r.scoreT, 8)}</div>
      <div class="sc-sub">预测：${predCn(r.predT)}${r.shapeT ? ` · 调型 ${SHAPE_CN[r.shapeT]}` : ''}</div>
    </div>
    <div class="score-card diff">
      <div class="sc-label">逐句分数最大差 Δ</div>
      <div class="sc-value">${r.diffScore != null ? r.diffScore.toExponential(2) : '—'}</div>
      <div class="sc-sub">验收阈值 ≤ ${SCORE_TOL}；峰位 Δ ≤ 1 帧</div>
    </div>`;
  $('#scoreGrid').innerHTML = scoreCards;

  let mapHtml;
  if (r.split === 'train' && r.seat) {
    mapHtml = `对回链路：打散处理位置 <b>#${r.orderPos ?? '—'}</b> / 1800（固定 shuffle 种子 ${state.seats?.shuffleSeed}）
      → 按原号对回 <b>#${r.origNo}（${r.id}）</b>
      → 第 <b>${r.seat.update}</b> 次等量更新（该批 450 条，四次共 1800）
      → 曲线普查席位 <b>席 ${r.seat.censusSeat + 1}</b> ／ 梯度分片席位 <b>席 ${r.seat.gradSeat + 1}</b>（每席 150 条混批）
      → 结果以原号为键写回 train-single / train-seats 产物，逐句对照。`;
  } else if (r.split === 'held') {
    mapHtml = `留出句：属于 36 条未参与四次更新的留出录音（18 升 / 18 降），仅用于逐条试听与泛化判读；
      单路与三席两条链路对该句的调型、峰位、分数分别一致（见上方对照卡与验收报告）。`;
  } else {
    mapHtml = `浏览器录入：AudioContext 采集 PCM → 线性重采样 16kHz → 居中裁剪/补零为 8000 样点（0.5s）→
      与语料完全相同的 DSP 提取 49 帧 F0 与峰位 → 固定初始状态训练得到的参考逻辑回归模型打分。`;
  }
  $('#mappingBox').innerHTML = mapHtml;
}

/* ---------------- canvas charts ---------------- */

function prepCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || canvas.width / dpr;
  const h = canvas.clientHeight || 200;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function drawSparkline(canvas, contour, peakFrame, shape) {
  if (!contour || !contour.length) return;
  const { ctx, w, h } = prepCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  let mn = Infinity, mx = -Infinity;
  for (const v of contour) { if (v < mn) mn = v; if (v > mx) mx = v; }
  const pad = 6;
  const X = (i) => pad + (i / (contour.length - 1)) * (w - pad * 2);
  const Y = (v) => h - pad - ((v - mn) / (mx - mn || 1)) * (h - pad * 2);
  const color = shape === 'rising' ? 'var(--rise)' : shape === 'falling' ? 'var(--fall)' : 'var(--brand)';
  const stroke = getComputedStyle(document.documentElement).getPropertyValue(color).trim() || '#3b5bdb';
  ctx.strokeStyle = stroke;
  ctx.lineWidth = 2;
  ctx.beginPath();
  contour.forEach((v, i) => (i === 0 ? ctx.moveTo(X(i), Y(v)) : ctx.lineTo(X(i), Y(v))));
  ctx.stroke();
  if (peakFrame != null) {
    ctx.fillStyle = 'var(--peak)';
    ctx.beginPath();
    ctx.arc(X(peakFrame), Y(contour[peakFrame]), 3.2, 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawCurve() {
  const canvas = $('#curveChart');
  const r = state.selectedId ? state.rows.get(state.selectedId) : null;
  const { ctx, w, h } = prepCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  if (!r || !r.contour) return;

  const F = r.contour.length;
  const M = { l: 50, r: 18, t: 18, b: 36 };
  const pw = w - M.l - M.r;
  const ph = h - M.t - M.b;
  const YMIN = 90, YMAX = 280;
  const X = (f) => M.l + (f / (F - 1)) * pw;
  const Y = (hz) => M.t + (1 - (hz - YMIN) / (YMAX - YMIN)) * ph;
  state.curveGeom = { M, pw, ph, F, X, Y, w, h };

  // grid + y labels
  ctx.font = '11px ui-monospace, monospace';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (const gz of [100, 150, 200, 250]) {
    const y = Y(gz);
    ctx.strokeStyle = '#eef1f8';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(M.l, y); ctx.lineTo(w - M.r, y); ctx.stroke();
    ctx.fillStyle = '#8a94a6';
    ctx.fillText(String(gz), M.l - 7, y);
  }
  // x ticks (frame start ms)
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (const f of [0, 10, 20, 30, 40, 48]) {
    const x = X(f);
    ctx.strokeStyle = '#eef1f8';
    ctx.beginPath(); ctx.moveTo(x, M.t); ctx.lineTo(x, h - M.b); ctx.stroke();
    ctx.fillStyle = '#8a94a6';
    ctx.fillText(`${f * 10}`, x, h - M.b + 8);
  }
  ctx.fillStyle = '#8a94a6';
  ctx.textAlign = 'center';
  ctx.fillText('帧起点时间 (ms，10 ms/帧)', M.l + pw / 2, h - 12);
  ctx.save();
  ctx.translate(14, M.t + ph / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText('F0 (Hz)', 0, 0);
  ctx.restore();

  // peak vertical marker (shared frame; lanes agree within tolerance)
  const pk = r.peakFrame;
  const px = X(pk);
  ctx.strokeStyle = 'rgba(224,49,49,.55)';
  ctx.lineWidth = 1.5;
  ctx.setLineDash([5, 4]);
  ctx.beginPath(); ctx.moveTo(px, M.t); ctx.lineTo(px, h - M.b); ctx.stroke();
  ctx.setLineDash([]);

  // contours: single solid, seats dashed overlay
  const drawPath = (contour, color, width, dash) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash || []);
    ctx.lineJoin = 'round';
    ctx.beginPath();
    contour.forEach((v, i) => (i === 0 ? ctx.moveTo(X(i), Y(v)) : ctx.lineTo(X(i), Y(v))));
    ctx.stroke();
    ctx.setLineDash([]);
  };
  drawPath(r.contour, '#1c7ed6', 2.4, []);
  if (r.peakT != null && state.seats?.results?.[r.id]) {
    const tc = state.seats.results[r.id].contourHz;
    drawPath(tc, '#f08c00', 1.7, [6, 4]);
  }

  // peak dots
  ctx.fillStyle = '#1c7ed6';
  ctx.strokeStyle = '#fff';
  ctx.lineWidth = 1.6;
  ctx.beginPath(); ctx.arc(X(r.peakFrame), Y(r.contour[r.peakFrame]), 5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  if (r.peakT != null) {
    const tc = state.seats.results[r.id].contourHz;
    ctx.fillStyle = '#f08c00';
    const tx = X(r.peakT), ty = Y(tc[r.peakT]);
    ctx.save(); ctx.translate(tx, ty); ctx.rotate(Math.PI / 4);
    ctx.fillRect(-4, -4, 8, 8); ctx.strokeRect(-4, -4, 8, 8);
    ctx.restore();
  }

  // peak flag
  const label = `峰位 #${r.peakFrame} · ${r.peakTimeMs}ms`;
  ctx.font = 'bold 12px sans-serif';
  const tw = ctx.measureText(label).width + 16;
  let lx = px - tw / 2;
  lx = Math.max(M.l, Math.min(w - M.r - tw, lx));
  ctx.fillStyle = '#e03131';
  roundRect(ctx, lx, M.t - 2, tw, 22, 6); ctx.fill();
  ctx.fillStyle = '#fff';
  ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
  ctx.fillText(label, lx + 8, M.t + 9);

  // hover crosshair
  if (state.curveHoverFrame != null) {
    const f = state.curveHoverFrame;
    const hx = X(f);
    ctx.strokeStyle = 'rgba(23,32,51,.35)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(hx, M.t); ctx.lineTo(hx, h - M.b); ctx.stroke();
    ctx.fillStyle = '#172033';
    ctx.beginPath(); ctx.arc(hx, Y(r.contour[f]), 3.5, 0, Math.PI * 2); ctx.fill();
  }
}

function roundRect(ctx, x, y, w, h, rad) {
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}

function onCurveHover(e) {
  const g = state.curveGeom;
  const r = state.selectedId ? state.rows.get(state.selectedId) : null;
  const tip = $('#chartTip');
  if (!g || !r) return;
  const rect = $('#curveChart').getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const f = Math.max(0, Math.min(r.contour.length - 1, Math.round(((mx - g.M.l) / g.pw) * (r.contour.length - 1))));
  state.curveHoverFrame = f;
  drawCurve();
  const tc = r.peakT != null ? state.seats.results[r.id].contourHz : null;
  tip.hidden = false;
  tip.innerHTML = `帧 #${f}（起点 ${f * 10}ms）<br>单路 ${r.contour[f].toFixed(1)} Hz` +
    (tc ? `<br>三席 ${tc[f].toFixed(1)} Hz` : '');
  let tx = e.clientX - rect.left + 14;
  if (tx + 190 > rect.width) tx = e.clientX - rect.left - 190;
  tip.style.left = `${Math.max(4, tx)}px`;
  tip.style.top = `${Math.max(4, e.clientY - rect.top - 30)}px`;
}

function drawLossChart() {
  const canvas = $('#lossChart');
  if (!state.single || !state.seats) return;
  const { ctx, w, h } = prepCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const M = { l: 46, r: 16, t: 20, b: 34 };
  const pw = w - M.l - M.r, ph = h - M.t - M.b;
  const yMax = 0.7;
  const X = (k) => M.l + ((k - 1) / 3) * pw;
  const Y = (v) => M.t + (1 - v / yMax) * ph;
  ctx.font = '11px ui-monospace, monospace';
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  for (const gv of [0, 0.1733, 0.35, 0.52, 0.693]) {
    const y = Y(gv);
    ctx.strokeStyle = '#eef1f8';
    ctx.beginPath(); ctx.moveTo(M.l, y); ctx.lineTo(w - M.r, y); ctx.stroke();
    ctx.fillStyle = '#8a94a6';
    ctx.fillText(gv.toFixed(2), M.l - 7, y);
  }
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  for (let k = 1; k <= 4; k++) {
    ctx.fillStyle = '#8a94a6';
    ctx.fillText(`第${k}次`, X(k), h - M.b + 8);
  }
  const series = [
    { updates: state.single.updates, color: '#1c7ed6', dash: [], name: '单路' },
    { updates: state.seats.updates, color: '#f08c00', dash: [6, 4], name: '三席' },
  ];
  for (const s of series) {
    ctx.strokeStyle = s.color; ctx.lineWidth = 2.2; ctx.setLineDash(s.dash);
    ctx.beginPath();
    s.updates.forEach((u, i) => { const x = X(i + 1), y = Y(u.lossBeforeUpdate); i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y); });
    ctx.stroke(); ctx.setLineDash([]);
    s.updates.forEach((u, i) => {
      const x = X(i + 1), y = Y(u.lossBeforeUpdate);
      ctx.fillStyle = s.color;
      ctx.beginPath(); ctx.arc(x, y, 4, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = s.color; ctx.font = 'bold 10.5px ui-monospace, monospace';
      if (i === 3) { ctx.textAlign = 'right'; ctx.textBaseline = 'bottom'; ctx.fillText(u.lossBeforeUpdate.toFixed(4), x - 7, y - 6); }
      else if (i === 0) { ctx.textAlign = 'left'; ctx.textBaseline = 'bottom'; ctx.fillText(u.lossBeforeUpdate.toFixed(4), x + 8, y - 8); }
      else { ctx.textAlign = 'center'; ctx.textBaseline = 'bottom'; ctx.fillText(u.lossBeforeUpdate.toFixed(4), x, y - 8); }
    });
  }
  ctx.fillStyle = '#8a94a6'; ctx.font = '11px sans-serif'; ctx.textAlign = 'center';
  ctx.fillText('更新序号（每次等量 450 条；两条曲线数值重合）', M.l + pw / 2, h - 10);
}

function renderUpdateTable() {
  const tb = $('#updateTable tbody');
  if (!state.single || !state.seats) return;
  const fps = `初始 ${state.single.init.fingerprint} → 单路终态 ${state.single.finalFingerprint}　|　三席终态 ${state.seats.finalFingerprint}`;
  $('#trainFingerprints').textContent = fps;
  const rows = [];
  for (let k = 0; k < 4; k++) {
    const a = state.single.updates[k];
    const b = state.seats.updates[k];
    rows.push(updateRowHtml(k + 1, '单路（一条通道）', a, '450  sequential'));
    rows.push(updateRowHtml(k + 1, '三席混批（3 worker）', b, (b.seatShards || [150, 150, 150]).join(' / ')));
  }
  tb.innerHTML = rows.join('');
}

function updateRowHtml(n, cond, u, shards) {
  return `<tr>
    <td class="mono"><b>${n}</b></td>
    <td>${cond}</td>
    <td class="mono">${u.batchSize}</td>
    <td class="mono">${u.lossBeforeUpdate.toFixed(6)}</td>
    <td class="mono">${(u.accuracyOnBatchAfter * 100).toFixed(1)}%</td>
    <td class="mono">${u.gradL2Sum.toFixed(4)}</td>
    <td class="mono">${u.weightNormAfter.toFixed(4)}</td>
    <td class="mono">${escapeHtml(shards)}</td>
  </tr>`;
}

/* ---------------- verify panel ---------------- */

function renderVerify(report = state.report) {
  const list = $('#verifyList');
  if (!report || !report.checks) {
    list.innerHTML = `<div class="muted">校验报告缺失，请运行 bash scripts/run_acceptance.sh</div>`;
    return;
  }
  const overall = $('#verifyOverall');
  overall.textContent = report.ok ? `● 全部 ${report.checks.length} 项通过` : `● ${report.checks.filter((c) => c.pass).length}/${report.checks.length} 通过`;
  overall.className = 'verify-overall ' + (report.ok ? 'pass' : 'fail');
  list.innerHTML = report.checks.map((c) => `
    <div class="verify-item ${c.pass ? 'pass' : 'fail'}">
      <div class="v-icon">${c.pass ? '✓' : '!'}</div>
      <div>
        <div class="v-title">${escapeHtml(c.title)}</div>
        <div class="v-detail">${escapeHtml(c.detail)}</div>
      </div>
    </div>`).join('');
}

async function rerunVerify() {
  const btn = $('#btnVerifyTop');
  btn.disabled = true;
  btn.textContent = '校验中…';
  try {
    const report = await getJson('/api/verify');
    state.report = report;
    renderKpis();
    renderVerify(report);
  } catch (err) {
    alert('校验失败：' + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = '重新校验';
  }
}

/* ---------------- subtitle ambiguity handoff ---------------- */

function subLine(id) {
  return state.subtitle?.lines?.find((l) => l.lineId === id) || null;
}



function activeVersionOf(line) {
  return line.versions.find((v) => v.status === 'active') || null;
}

function bindSubtitleUi() {
  $('#btnSubBatch').addEventListener('click', sendWholeEpisode);
  $('#btnSubReset').addEventListener('click', resetSubtitleRound);
  $('#btnSubSend').addEventListener('click', sendSelectedLine);

  $('#subLines').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-sub-line]');
    if (btn) selectSubLine(btn.dataset.subLine);
  });

  $('#subReview').addEventListener('click', (e) => {
    const play = e.target.closest('[data-sub-play]');
    if (play) return playSubClip(play.dataset.subPlay);
    const prev = e.target.closest('[data-sub-prev]');
    if (prev) return playSubNeighbor(prev.dataset.subPrev, 'prev');
    const next = e.target.closest('[data-sub-next]');
    if (next) return playSubNeighbor(next.dataset.subNext, 'next');
    const ret = e.target.closest('[data-sub-return]');
    if (ret) return returnLine(ret.dataset.subReturn);
    const focus = e.target.closest('[data-sub-focus]');
    if (focus) return selectSubLine(focus.dataset.subFocus);
  });

  const cv = $('#subCurve');
  cv.addEventListener('pointerdown', (e) => {
    const line = subLine(state.subSelectedId);
    if (!line) return;
    state.subCircling = true;
    try { cv.setPointerCapture(e.pointerId); } catch { /* no-op */ }
    drawSubCurve();
    $('#subSendNote').textContent = '已圈选本句，可送审';
  });
  cv.addEventListener('pointerup', () => {
    if (state.subCircling) {
      state.subCircling = false;
      drawSubCurve();
    }
  });
  cv.addEventListener('pointermove', onSubCurveHover);
  cv.addEventListener('pointerleave', () => { $('#subTip').hidden = true; });
}

function selectSubLine(lineId) {
  const line = subLine(lineId);
  if (!line) return;
  state.subSelectedId = lineId;
  $('#subEmpty').hidden = true;
  $('#subEditorDetail').hidden = false;
  renderSubSelection();
  previewSubAudio(line);
  drawSubCurve();
}

function renderSubtitle() {
  const sub = state.subtitle;
  if (!sub) {
    $('#subLines').innerHTML = emptyListHtml('字幕转交数据不可用（需先运行语料生成 / 训练）');
    $('#subReview').innerHTML = '';
    return;
  }
  $('#subCount').textContent = sub.caseCount;
  renderSubLineList();
  renderSubReview();
  renderSubSelection();
  updateSubMeta();
  if (state.tab === 'subtitle') drawSubCurve();
}

function renderSubLineList() {
  const lines = state.subtitle.lines;
  $('#subLines').innerHTML = lines.map((line) => {
    const active = activeVersionOf(line);
    const contact = Object.entries(state.subtitle.queue || {}).find(([, v]) => v.lineId === line.lineId)?.[1];
    const retired = line.versions.filter((v) => v.status === 'retired').length;
    return `<div class="sub-line ${state.subSelectedId === line.lineId ? 'active' : ''}" data-sub-line="${line.lineId}" role="button" tabindex="0">
      <span class="sub-ln">${line.lineId}</span>
      <span class="sub-spk">${escapeHtml(line.speaker.name)}</span>
      <span class="sub-text">${active ? escapeHtml(active.text) : '<span class="muted">全部版本已退回</span>'}</span>
      <span class="sub-badges">
        ${contact ? `<span class="tag seat">已送审</span>` : ''}
        ${retired ? `<span class="tag fall">退回×${retired}</span>` : ''}
      </span>
    </div>`;
  }).join('');
}

function updateSubMeta() {
  const s = state.subtitle?.summary;
  if (!s) return;
  $('#subBatchMeta').textContent = s
    ? `${s.cases} 句 · 待审 ${s.pendingReview} · 已退回 ${s.returnedLines} 句（${s.retiredVersions} 版）`
    : '—';
}

function renderSubSelection() {
  const line = subLine(state.subSelectedId);
  if (!line) return;
  const active = activeVersionOf(line);
  $('#subTitle').textContent = `${line.lineId}　${line.speaker.name}`;
  $('#subMeta').innerHTML = `
    <span>来源：${line.sourceClip} · 0.5s · ${line.tone}</span>
    <span>说话人 <b>${escapeHtml(line.speaker.name)}（${line.speaker.id}）</b></span>
    <span>有效切点：第 <b>${line.cut.frame}</b> 帧 · ${line.cut.ms} ms</span>`;
  const badge = $('#subTone');
  badge.className = 'tone-badge ' + (active ? 'rec' : 'fall');
  badge.textContent = active ? '待定台词' : '无可送审版本';
  $('#subVersions').innerHTML = line.versions.map((v) => `
    <div class="sub-version ${v.status}">
      <span class="sv-id">${v.versionId}</span>
      <span class="sv-text">${escapeHtml(v.text)}</span>
      <span class="sv-status">${v.status === 'active' ? '当前版本' : v.status === 'retired' ? '已退回·不可重现' : '备选'}</span>
    </div>`).join('');
  const queueEntry = Object.entries(state.subtitle.queue || {}).find(([, q]) => q.lineId === line.lineId)?.[1];
  $('#subSendNote').textContent = queueEntry
    ? `已在审核队列 · 入口 ${queueEntry.entry === 'curve' ? '曲线圈选' : '整集批量'}`
    : (active ? '' : '本句三个版本均已退回，无法再送审');
  $('#btnSubSend').disabled = !active;
}

function previewSubAudio(line) {
  const player = $('#player');
  player.src = `/audio/${String(line.wav).replace(/^audio\//, '')}`;
  try { player.load(); } catch { /* no-op */ }
  safePlay(player);
}

function drawSubCurve() {
  const canvas = $('#subCurve');
  if (!canvas) return;
  const line = subLine(state.subSelectedId);
  const { ctx, w, h } = prepCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  if (!line) return;
  const contour = line.contourHz;
  const F = contour.length;
  const M = { l: 46, r: 18, t: 18, b: 34 };
  const pw = w - M.l - M.r;
  const ph = h - M.t - M.b;
  const mn = Math.min(...contour);
  const mx = Math.max(...contour);
  const lo = Math.min(90, mn - 10);
  const hi = Math.max(280, mx + 10);
  const X = (f) => M.l + (f / (F - 1)) * pw;
  const Y = (hz) => M.t + (1 - (hz - lo) / (hi - lo)) * ph;

  ctx.font = '11px ui-monospace, monospace';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (const gz of [100, 150, 200, 250]) {
    if (gz < lo || gz > hi) continue;
    const y = Y(gz);
    ctx.strokeStyle = '#eef1f8';
    ctx.beginPath(); ctx.moveTo(M.l, y); ctx.lineTo(w - M.r, y); ctx.stroke();
    ctx.fillStyle = '#8a94a6';
    ctx.fillText(String(gz), M.l - 7, y);
  }
  ctx.strokeStyle = '#1c7ed6';
  ctx.lineWidth = 2.4;
  ctx.lineJoin = 'round';
  ctx.beginPath();
  contour.forEach((v, i) => (i === 0 ? ctx.moveTo(X(i), Y(v)) : ctx.lineTo(X(i), Y(v))));
  ctx.stroke();

  // The circled line: highlight the span around the effective cut point.
  const cut = line.cut.frame;
  const left = Math.max(0, cut - 4);
  const right = Math.min(F - 1, cut + 4);
  ctx.fillStyle = 'rgba(224,49,49,.10)';
  ctx.fillRect(X(left), M.t, X(right) - X(left), h - M.b - M.t);
  if (state.subCircling) {
    ctx.strokeStyle = 'var(--peak)';
    ctx.lineWidth = 2.6;
    ctx.setLineDash([6, 3]);
    ctx.strokeRect(X(left), M.t + 1, Math.max(6, X(right) - X(left)), h - M.b - M.t - 2);
    ctx.setLineDash([]);
  }
  const cx = X(cut);
  ctx.strokeStyle = 'rgba(224,49,49,.8)';
  ctx.lineWidth = 1.6;
  ctx.setLineDash([5, 4]);
  ctx.beginPath(); ctx.moveTo(cx, M.t); ctx.lineTo(cx, h - M.b); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = '#e03131';
  ctx.beginPath(); ctx.arc(cx, Y(contour[cut]), 4.5, 0, Math.PI * 2); ctx.fill();
  const label = `切点 #${cut} · ${line.cut.ms}ms`;
  ctx.font = 'bold 12px sans-serif';
  const tw = ctx.measureText(label).width + 16;
  let lx = cx - tw / 2;
  lx = Math.max(M.l, Math.min(w - M.r - tw, lx));
  ctx.fillStyle = '#e03131';
  roundRect(ctx, lx, M.t - 2, tw, 22, 6); ctx.fill();
  ctx.fillStyle = '#fff';
  ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
  ctx.fillText(label, lx + 8, M.t + 9);
}

function onSubCurveHover(e) {
  const line = subLine(state.subSelectedId);
  const tip = $('#subTip');
  if (!line) return;
  const rect = $('#subCurve').getBoundingClientRect();
  const x = e.clientX - rect.left;
  const M = 46;
  const pw = rect.width - M - 18;
  const F = line.contourHz.length;
  const f = Math.max(0, Math.min(F - 1, Math.round(((x - M) / pw) * (F - 1))));
  tip.hidden = false;
  tip.innerHTML = `帧 #${f}（起点 ${f * 10}ms）<br>${line.contourHz[f].toFixed(1)} Hz`;
  let tx = x + 14;
  if (tx + 170 > rect.width) tx = x - 170;
  tip.style.left = `${Math.max(4, tx)}px`;
  tip.style.top = `${Math.max(4, e.clientY - rect.top - 30)}px`;
}

async function postJson(url, body = {}) {
  const res = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `${url} -> ${res.status}`);
  return data;
}

function applySubtitleResponse(data) {
  if (!state.subtitle) state.subtitle = { lines: [] };
  if (data.summary) state.subtitle.summary = data.summary;
  if (data.queue) state.subtitle.queue = data.queue;
  if (Array.isArray(data.handoffs) && data.handoffs.length) {
    for (const h of data.handoffs) {
      const line = subLine(h.lineId);
      if (!line) continue;
      line.versions.forEach((v) => {
        if (v.status !== 'retired') v.status = h.lineVersion && h.lineVersion.versionId === v.versionId ? 'active' : 'available';
      });
    }
  }
  renderSubtitle();
}

async function sendSelectedLine() {
  const line = subLine(state.subSelectedId);
  if (!line) return;
  try {
    const data = await postJson('/api/subtitle/handoff', { lineId: line.lineId });
    applySubtitleResponse(data);
    $('#subSendNote').textContent = `已送审 ${line.lineId} · 交接编号 ${data.handoff.handoffId.slice(0, 9)}`;
  } catch (err) {
    $('#subSendNote').textContent = '送审失败：' + err.message;
  }
}

async function sendWholeEpisode() {
  const btn = $('#btnSubBatch');
  const t0 = performance.now();
  btn.disabled = true;
  btn.textContent = '批量送审中…';
  try {
    const data = await postJson('/api/subtitle/batch');
    applySubtitleResponse(data);
    const wall = Math.round(performance.now() - t0);
    $('#subBatchMeta').textContent = `整集 ${data.caseCount} 句已送审 · ${data.submitted} 句入队 · 4 席 · 耗时 ${wall} ms`;
  } catch (err) {
    $('#subBatchMeta').textContent = '批量送审失败：' + err.message;
  } finally {
    btn.disabled = false;
    btn.textContent = '整集批量送审';
  }
}

async function resetSubtitleRound() {
  try {
    const data = await postJson('/api/subtitle/reset');
    state.subtitle.summary = data.summary;
    state.subtitle.queue = data.queue;
    for (const line of state.subtitle.lines) {
      line.versions.forEach((v, i) => { v.status = i === 0 ? 'active' : 'available'; });
    }
    state.subSelectedId = null;
    $('#subEmpty').hidden = false;
    $('#subEditorDetail').hidden = true;
    renderSubtitle();
  } catch (err) {
    $('#subBatchMeta').textContent = '重置失败：' + err.message;
  }
}

function renderSubReview() {
  const queue = state.subtitle?.queue || {};
  const entries = Object.values(queue).sort((a, b) => a.lineId.localeCompare(b.lineId));
  if (!entries.length) {
    $('#subReview').innerHTML = `<div class="empty-state" style="padding:34px 12px"><p>暂无待审句</p><p class="muted">编辑圈选或整集批量送审后，句子会出现在这里</p></div>`;
    return;
  }
  $('#subReview').innerHTML = entries.map((q) => {
    const line = subLine(q.lineId);
    if (!line) return '';
    const active = activeVersionOf(line);
    const alternatives = line.versions.filter((v) => v.status === 'available');
    return `<div class="sub-review-card" data-sub-card="${q.lineId}">
      <div class="src-top">
        <span class="src-id">${q.lineId} · ${escapeHtml(line.speaker.name)}</span>
        <span class="tag seat">入口·${q.entry === 'curve' ? '圈选' : '批量'}</span>
      </div>
      <div class="src-versions">
        <div class="sv-active"><b>当前</b> ${active ? escapeHtml(active.text) : '—'} <span class="mono">${active ? active.versionId : ''}</span></div>
        ${alternatives.map((v) => `<div class="sv-alt">备选 ${escapeHtml(v.text)} <span class="mono">${v.versionId}</span></div>`).join('')}
      </div>
      <div class="src-cut">有效切点 帧#${line.cut.frame} · ${line.cut.ms}ms · 说话人 ${line.speaker.id}</div>
      <div class="src-actions">
        <button class="btn btn-small" data-sub-prev="${q.lineId}">◀ 上句</button>
        <button class="btn btn-small" data-sub-play="${line.lineId}">▶ 试听本句</button>
        <button class="btn btn-small" data-sub-next="${q.lineId}">下句 ▶</button>
        <button class="btn btn-small btn-danger" data-sub-return="${line.lineId}">退回本句</button>
        <button class="btn btn-small" data-sub-focus="${line.lineId}">定位</button>
      </div>
    </div>`;
  }).join('');
}

function neighborsOf(line) {
  const lines = state.subtitle?.lines || [];
  const idx = lines.findIndex((l) => l.lineId === line.lineId);
  return { prev: idx > 0 ? lines[idx - 1] : null, next: idx >= 0 && idx < lines.length - 1 ? lines[idx + 1] : null };
}

function playSubClip(lineId) {
  const line = subLine(lineId);
  if (!line) return;
  const player = $('#player');
  player.src = `/audio/${String(line.wav).replace(/^audio\//, '')}`;
  try { player.load(); } catch { /* no-op */ }
  safePlay(player);
}

function playSubNeighbor(lineId, dir) {
  const line = subLine(lineId);
  if (!line) return;
  const n = neighborsOf(line)[dir];
  if (!n) {
    $('#subBatchMeta').textContent = dir === 'prev' ? '已是本集第一句' : '已是本集最后一句';
    return;
  }
  playSubClip(n.lineId);
  $('#subBatchMeta').textContent = `试听${dir === 'prev' ? '上' : '下'}句：${n.lineId}（${n.sourceClip}）`;
}

async function returnLine(lineId) {
  try {
    const data = await postJson('/api/subtitle/return', { lineId });
    const line = subLine(lineId);
    const returned = data.returnedVersionId;
    applySubtitleResponse(data);
    const next = data.activeVersionId;
    if (line) {
      const rv = line.versions.find((x) => x.versionId === returned);
      if (rv) rv.status = 'retired';
      line.versions.forEach((x) => {
        if (x.versionId !== returned && x.status !== 'retired') {
          x.status = x.versionId === next ? 'active' : 'available';
        }
      });
    }
    renderSubtitle();
    $('#subBatchMeta').textContent = next
      ? `已退回 ${lineId} 的 ${returned}，下一版 ${next}；邻句未动`
      : `已退回 ${lineId} 的 ${returned}，该句版本已全部退回`;
  } catch (err) {
    $('#subBatchMeta').textContent = '退回失败：' + err.message;
  }
}

/* ---------------- microphone recording ---------------- */

function openRecordModal() {
  $('#recordModal').hidden = false;
  $('#recStatus').textContent = '就绪：点击开始录音（建议录 0.5–1 秒升/降调）';
  $('#recResult').innerHTML = '';
  const cv = $('#recWave');
  const { ctx, w, h } = prepCanvas(cv);
  ctx.clearRect(0, 0, w, h);
}

function closeRecordModal() {
  if (state.rec?.recording) {
    stopRecording();
  }
  $('#recordModal').hidden = true;
}

async function startRecording() {
  if (!navigator.mediaDevices?.getUserMedia) {
    $('#recStatus').textContent = '当前浏览器/环境不支持麦克风（需 https 或 127.0.0.1）';
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
    state.recStream = stream;
    const ac = new (window.AudioContext || window.webkitAudioContext)();
    state.recCtx = ac;
    const source = ac.createMediaStreamSource(stream);
    const proc = ac.createScriptProcessor(4096, 1, 1);
    state.recProcessor = proc;
    state.recChunks = [];
    proc.onaudioprocess = (e) => {
      state.recChunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
      drawRecWaveLive();
    };
    const silent = ac.createGain();
    silent.gain.value = 0;
    source.connect(proc);
    proc.connect(silent);
    silent.connect(ac.destination);
    state.rec = { recording: true, startedAt: performance.now(), samples: 0 };
    $('#recStart').disabled = true;
    $('#recStop').disabled = false;
    $('#recStatus').textContent = '录音中… 再点「停止并判读」（最长 5 秒自动停止）';
    state.recTimer = setInterval(() => {
      const sec = ((performance.now() - state.rec.startedAt) / 1000).toFixed(1);
      $('#recStatus').textContent = `录音中… ${sec}s`;
      if (performance.now() - state.rec.startedAt > 5000) stopRecordingAndAnalyze();
    }, 100);
  } catch (err) {
    $('#recStatus').textContent = '麦克风不可用：' + err.message;
  }
}

function mergeChunks(chunks) {
  const len = chunks.reduce((a, c) => a + c.length, 0);
  const merged = new Float32Array(len);
  let off = 0;
  for (const c of chunks) { merged.set(c, off); off += c.length; }
  return merged;
}

function downsample(samples, srcSr, dstSr = 16000) {
  if (srcSr === dstSr) return samples;
  const ratio = srcSr / dstSr;
  const outLen = Math.floor(samples.length / ratio);
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const frac = pos - i0;
    const a = samples[i0] || 0;
    const b = samples[i0 + 1] != null ? samples[i0 + 1] : a;
    out[i] = a + (b - a) * frac;
  }
  return out;
}

function encodeWav16(samples, sr) {
  const n = samples.length;
  const buf = new ArrayBuffer(44 + n * 2);
  const dv = new DataView(buf);
  const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) dv.setUint8(off + i, s.charCodeAt(i)); };
  writeStr(0, 'RIFF'); dv.setUint32(4, 36 + n * 2, true); writeStr(8, 'WAVE');
  writeStr(12, 'fmt '); dv.setUint32(16, 16, true); dv.setUint16(20, 1, true); dv.setUint16(22, 1, true);
  dv.setUint32(24, sr, true); dv.setUint32(28, sr * 2, true); dv.setUint16(32, 2, true); dv.setUint16(34, 16, true);
  writeStr(36, 'data'); dv.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) {
    let s = samples[i];
    if (s > 1) s = 1; else if (s < -1) s = -1;
    dv.setInt16(44 + i * 2, Math.round(s * 32767), true);
  }
  return buf;
}

function drawRecWaveLive() {
  const cv = $('#recWave');
  const { ctx, w, h } = prepCanvas(cv);
  ctx.clearRect(0, 0, w, h);
  const merged = mergeChunks(state.recChunks || []);
  if (!merged.length) return;
  const step = Math.max(1, Math.floor(merged.length / w));
  ctx.strokeStyle = '#3b5bdb'; ctx.lineWidth = 1.4;
  ctx.beginPath();
  for (let x = 0; x < w; x++) {
    let sum = 0, cnt = 0;
    for (let i = x * step; i < Math.min(merged.length, (x + 1) * step); i += 4) { sum += merged[i] * merged[i]; cnt++; }
    const rms = Math.sqrt(sum / (cnt || 1));
    const y = h / 2 - Math.min(h / 2 - 4, rms * h * 2.2);
    x === 0 ? ctx.moveTo(x, h / 2) : ctx.lineTo(x, y);
  }
  for (let x = w - 1; x >= 0; x--) {
    let sum = 0, cnt = 0;
    for (let i = x * step; i < Math.min(merged.length, (x + 1) * step); i += 4) { sum += merged[i] * merged[i]; cnt++; }
    const rms = Math.sqrt(sum / (cnt || 1));
    const y = h / 2 + Math.min(h / 2 - 4, rms * h * 2.2);
    ctx.lineTo(x, y);
  }
  ctx.closePath(); ctx.stroke();
}

function stopRecording() {
  clearInterval(state.recTimer);
  try { state.recProcessor?.disconnect(); } catch {}
  state.recStream?.getTracks().forEach((t) => t.stop());
  state.recCtx?.close().catch(() => {});
  $('#recStart').disabled = false;
  $('#recStop').disabled = true;
  if (state.rec) state.rec.recording = false;
}

async function stopRecordingAndAnalyze() {
  if (!state.rec?.recording) return;
  const srcSr = state.recCtx?.sampleRate || 48000;
  const chunks = state.recChunks;
  stopRecording();
  if (!chunks || !chunks.length) { $('#recStatus').textContent = '未采集到声音'; return; }
  $('#recStatus').textContent = '正在重采样、编码并判读…';
  const merged = mergeChunks(chunks);
  const pcm16 = downsample(merged, srcSr, 16000);
  const wav = encodeWav16(pcm16, 16000);
  drawRecWaveFromSamples(pcm16);
  try {
    const res = await fetch('/api/record', { method: 'POST', headers: { 'Content-Type': 'audio/wav' }, body: wav });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).error || res.status);
    const rec = await res.json();
    state.recorded.unshift(rec);
    buildRows();
    renderRecordedCount();
    if (state.tab === 'recorded') renderList();
    $('#recStatus').textContent = `判读完成：${SHAPE_CN[rec.shape]} · 峰位第 ${rec.peakFrame} 帧（${rec.peakTimeMs}ms）· P(升)=${rec.score?.toFixed(4) ?? '—'}`;
    $('#recResult').innerHTML = `
      <div class="score-grid">
        <div class="score-card single"><div class="sc-label">判读调型</div><div class="sc-value" style="font-size:18px">${SHAPE_CN[rec.shape]}</div><div class="sc-sub">规则曲线判读 + 参考模型预测 ${rec.pred === 1 ? '升调' : '降调'}</div></div>
        <div class="score-card seats"><div class="sc-label">峰位</div><div class="sc-value" style="font-size:18px">#${rec.peakFrame}</div><div class="sc-sub">${rec.peakTimeMs} ms · 峰值 ${rec.peakHz?.toFixed(1)} Hz</div></div>
        <div class="score-card diff"><div class="sc-label">升调得分</div><div class="sc-value" style="font-size:18px">${rec.score != null ? rec.score.toFixed(4) : '—'}</div><div class="sc-sub">已加入「本次录入」列表</div></div>
      </div>
      <button class="btn btn-primary" id="recViewBtn">在判读台查看该句</button>`;
    $('#recViewBtn').addEventListener('click', () => {
      closeRecordModal();
      switchTab('recorded');
      selectRow(rec.id, { forcePlay: false });
    });
  } catch (err) {
    $('#recStatus').textContent = '判读失败：' + err.message;
  }
}

function drawRecWaveFromSamples(samples) {
  const cv = $('#recWave');
  const { ctx, w, h } = prepCanvas(cv);
  ctx.clearRect(0, 0, w, h);
  const step = Math.max(1, Math.floor(samples.length / w));
  ctx.strokeStyle = '#3b5bdb'; ctx.lineWidth = 1.4;
  ctx.beginPath();
  for (let x = 0; x < w; x++) {
    let peak = 0;
    for (let i = x * step; i < Math.min(samples.length, (x + 1) * step); i++) peak = Math.max(peak, Math.abs(samples[i]));
    const y = h / 2 - Math.min(h / 2 - 4, peak * h * 0.9);
    x === 0 ? ctx.moveTo(x, h / 2) : ctx.lineTo(x, y);
  }
  for (let x = w - 1; x >= 0; x--) {
    let peak = 0;
    for (let i = x * step; i < Math.min(samples.length, (x + 1) * step); i++) peak = Math.max(peak, Math.abs(samples[i]));
    const y = h / 2 + Math.min(h / 2 - 4, peak * h * 0.9);
    ctx.lineTo(x, y);
  }
  ctx.closePath(); ctx.stroke();
}

boot();
