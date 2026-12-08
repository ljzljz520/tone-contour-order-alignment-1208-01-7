// Frontend runtime smoke test (development only). Uses jsdom installed in
// /tmp/uitest to load web/index.html + web/app.js against the running server
// on 127.0.0.1:8080 and exercises list rendering, selection, tabs, search,
// pagination and the verify re-run path.
//
// Usage: node tools/ui-smoke.mjs

import { JSDOM } from '/tmp/uitest/node_modules/jsdom/lib/api.js';
import fs from 'node:fs';
import vm from 'node:vm';

const BASE = 'http://127.0.0.1:8080';
const html = fs.readFileSync('/workspace/web/index.html', 'utf8');
const appJs = fs.readFileSync('/workspace/web/app.js', 'utf8');

const dom = new JSDOM(html, { url: BASE + '/', pretendToBeVisual: true, runScripts: 'outside-only' });
const { window } = dom;

// --- browser APIs missing in jsdom ---
window.fetch = (url, opts) => globalThis.fetch(new URL(url, BASE).href, opts);
window.getComputedStyle = () => ({ getPropertyValue: () => '#e8590c' });
const noopCtx = new Proxy({}, {
  get: (t, prop) => {
    if (prop === 'measureText') return () => ({ width: 120 });
    if (prop === 'canvas') return { width: 300, height: 150 };
    return typeof prop === 'string' ? () => {} : undefined;
  },
  set: () => true,
});
window.HTMLCanvasElement.prototype.getContext = function () { return noopCtx; };
Object.defineProperty(window.HTMLCanvasElement.prototype, 'clientWidth', { get: () => 420, configurable: true });
Object.defineProperty(window.HTMLElement.prototype, 'clientHeight', { get: () => 300, configurable: true });
window.HTMLMediaElement.prototype.load = function () {};
window.HTMLMediaElement.prototype.play = function () { return Promise.resolve(); };
window.HTMLMediaElement.prototype.pause = function () {};

const errors = [];
window.addEventListener('error', (e) => errors.push('window.error: ' + e.message));
const origError = console.error;
console.error = (...args) => { errors.push('console.error: ' + args.join(' ')); origError(...args); };

vm.runInContext(appJs, dom.getInternalVMContext(), { filename: 'web/app.js' });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
await sleep(1500);

let failures = 0;
function assert(name, cond, extra = '') {
  console.log(`${cond ? 'PASS' : 'FAIL'}  ${name}${extra ? '  :: ' + extra : ''}`);
  if (!cond) failures++;
}

const doc = window.document;
const $ = (s) => doc.querySelector(s);
const $$ = (s) => Array.from(doc.querySelectorAll(s));

// 1. KPIs
const kpiCards = $$('#kpis .kpi');
assert('KPI cards rendered (8)', kpiCards.length === 8, `got ${kpiCards.length}`);
assert('KPI overall says all passed', $('#verifyOverall')?.textContent.includes('全部'), $('#verifyOverall')?.textContent);

// 2. Train list first page
const rows = $$('#listBody .row-item');
assert('train list page renders 50 rows', rows.length === 50, `got ${rows.length}`);
assert('train rows carry data-id', rows.every((r) => /^T\d{4}$/.test(r.dataset.id)));

// 3. Click first train row -> inspector
rows[0].dispatchEvent(new window.MouseEvent('click', { bubbles: true }));
await sleep(200);
assert('inspector visible after click', !$('#inspector').hidden);
assert('inspector title has id', $('#inspTitle').textContent.includes(rows[0].dataset.id), $('#inspTitle').textContent);
assert('score cards = 3', $$('#scoreGrid .score-card').length === 3);
assert('mapping box populated', $('#mappingBox').textContent.includes('对回链路'));
assert('player src points to audio', $('#player').src.includes('/audio/train/'), $('#player').src);
assert('peak readout has frame', $('#peakReadout').textContent.includes('峰位'));
assert('active row marked', !!$('.row-item.active'));

// 4. Curve hover does not throw
const curve = $('#curveChart');
curve.dispatchEvent(new window.MouseEvent('mousemove', { clientX: 120, clientY: 120, bubbles: true }));
curve.dispatchEvent(new window.MouseEvent('mouseleave', { bubbles: true }));
assert('curve hover handled without error', true);

// 5. Held tab -> 36 cards
$$('.tab').find((b) => b.dataset.tab === 'held').dispatchEvent(new window.MouseEvent('click', { bubbles: true }));
await sleep(200);
const heldCards = $$('#listBody .held-card');
assert('held tab renders 36 cards', heldCards.length === 36, `got ${heldCards.length}`);
heldCards[10].dispatchEvent(new window.MouseEvent('click', { bubbles: true }));
await sleep(200);
assert('held card opens inspector with H id', $('#inspTitle').textContent.includes('H11') || /H\d{2}/.test($('#inspTitle').textContent), $('#inspTitle').textContent);
assert('held mapping text', $('#mappingBox').textContent.includes('留出句'));

// 6. Reconcile tab -> 100 rows page 1
$$('.tab').find((b) => b.dataset.tab === 'reconcile').dispatchEvent(new window.MouseEvent('click', { bubbles: true }));
await sleep(200);
const reconRows = $$('#listBody tbody tr');
assert('reconcile page renders 100 rows', reconRows.length === 100, `got ${reconRows.length}`);
assert('reconcile table has delta columns', $('#listBody').textContent.includes('Δ分'));
reconRows[5].dispatchEvent(new window.MouseEvent('click', { bubbles: true }));
await sleep(150);
assert('reconcile row click opens inspector', !$('#inspector').hidden && $('#mappingBox').textContent.includes('对回链路'));

// 7. Search filter
const search = $('#searchInput');
search.value = 'T0307';
search.dispatchEvent(new window.Event('input', { bubbles: true }));
await sleep(100);
const filtered = $$('#listBody tbody tr, #listBody .row-item');
assert('search T0307 filters to 1 row', filtered.length === 1 && filtered[0].dataset.id === 'T0307', `got ${filtered.length}`);
search.value = '';
search.dispatchEvent(new window.Event('input', { bubbles: true }));

// 8. Pagination next on train tab
$$('.tab').find((b) => b.dataset.tab === 'train').dispatchEvent(new window.MouseEvent('click', { bubbles: true }));
await sleep(100);
const beforeFirst = $$('#listBody .row-item')[0].dataset.id;
const nextBtn = $$('#pager [data-pg="next"]')[0];
nextBtn.dispatchEvent(new window.MouseEvent('click', { bubbles: true }));
await sleep(100);
const afterFirst = $$('#listBody .row-item')[0].dataset.id;
assert('pagination next changes page', beforeFirst !== afterFirst, `${beforeFirst} -> ${afterFirst}`);

// 9. Recorded tab (empty after cleanup)
$$('.tab').find((b) => b.dataset.tab === 'recorded').dispatchEvent(new window.MouseEvent('click', { bubbles: true }));
await sleep(150);
assert('recorded tab shows empty state', $('#listBody').textContent.includes('还没有浏览器录入'));

// 10. Update table + verify list
assert('update table has 8 rows (4 updates x 2 lanes)', $$('#updateTable tbody tr').length === 8);
assert('verify list has 7 items', $$('#verifyList .verify-item').length === 7, `got ${$$('#verifyList .verify-item').length}`);
assert('all verify items pass', $$('#verifyList .verify-item.fail').length === 0);

// 11. Re-run verify via API button
$('#btnVerifyPanel').dispatchEvent(new window.MouseEvent('click', { bubbles: true }));
await sleep(2500);
assert('rerun verify keeps 7 pass items', $$('#verifyList .verify-item').length === 7 && $$('#verifyList .verify-item.fail').length === 0);

// 12. Record modal opens
$('#btnRecordTop').dispatchEvent(new window.MouseEvent('click', { bubbles: true }));
await sleep(100);
assert('record modal opens', !$('#recordModal').hidden);
$('#recCloseX').dispatchEvent(new window.MouseEvent('click', { bubbles: true }));
await sleep(100);
assert('record modal closes', $('#recordModal').hidden);

await sleep(300);
assert('no uncaught JS errors', errors.length === 0, errors.slice(0, 5).join(' | '));

console.log(`\n${failures === 0 ? 'UI SMOKE PASSED' : `UI SMOKE FAILED (${failures})`}`);
process.exit(failures === 0 ? 0 : 1);
