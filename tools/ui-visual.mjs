// Visual chart verification (dev only): runs web/app.js in jsdom with the
// 2D context backed by @napi-rs/canvas, then exports the curve and loss
// charts as PNGs for inspection.
// Usage: node tools/ui-visual.mjs

import { JSDOM } from '/tmp/uitest/node_modules/jsdom/lib/api.js';
import { createCanvas } from '/tmp/uitest/node_modules/@napi-rs/canvas/index.js';
import fs from 'node:fs';
import vm from 'node:vm';

const BASE = process.env.UI_BASE || 'http://127.0.0.1:8080';
const html = fs.readFileSync('/workspace/web/index.html', 'utf8');
const appJs = fs.readFileSync('/workspace/web/app.js', 'utf8');

const dom = new JSDOM(html, { url: BASE + '/', pretendToBeVisual: true, runScripts: 'outside-only' });
const { window } = dom;

window.fetch = (url, opts) => globalThis.fetch(new URL(url, BASE).href, opts);
window.getComputedStyle = () => ({ getPropertyValue: (p) => ({ '--rise': '#e8590c', '--fall': '#1971c2', '--brand': '#3b5bdb' }[p] || '#3b5bdb') });
Object.defineProperty(window.HTMLCanvasElement.prototype, 'clientWidth', { get: () => 760, configurable: true });
Object.defineProperty(window.HTMLElement.prototype, 'clientHeight', { get: () => 300, configurable: true });
window.HTMLMediaElement.prototype.load = function () {};
window.HTMLMediaElement.prototype.play = function () { return Promise.resolve(); };
window.HTMLMediaElement.prototype.pause = function () {};

window.HTMLCanvasElement.prototype.getContext = function () {
  if (!this.__napi) {
    const c = createCanvas(Math.max(1, this.width || 300), Math.max(1, this.height || 150));
    this.__napi = c;
    this.__napiCtx = c.getContext('2d');
  }
  return this.__napiCtx;
};

vm.runInContext(appJs, dom.getInternalVMContext(), { filename: 'web/app.js' });
const ctx = dom.getInternalVMContext();
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
await sleep(1800);

function shot(selector, file) {
  const el = window.document.querySelector(selector);
  const buf = el.__napi.toBuffer('image/png');
  fs.writeFileSync(file, buf);
  console.log('wrote', file, buf.length, 'bytes', el.width + 'x' + el.height);
}

// Rising example T0001 (first train row).
vm.runInContext("selectRow('T0001', { play: false })", ctx);
await sleep(200);
shot('#curveChart', '/tmp/chart-rise-T0001.png');

// A falling clip with peak at frame 0.
const fallId = vm.runInContext(
  "[...state.rows.values()].find(r => r.split==='train' && r.label===0 && r.peakFrame===0).id", ctx);
console.log('falling id:', fallId);
vm.runInContext(`selectRow('${fallId}', { play: false })`, ctx);
await sleep(200);
shot('#curveChart', '/tmp/chart-fall-' + fallId + '.png');

// A held-out rising clip.
const heldRise = vm.runInContext(
  "[...state.rows.values()].find(r => r.split==='held' && r.label===1).id", ctx);
console.log('held rise id:', heldRise);
vm.runInContext(`selectRow('${heldRise}', { play: false })`, ctx);
await sleep(200);
shot('#curveChart', '/tmp/chart-held-' + heldRise + '.png');

shot('#lossChart', '/tmp/chart-loss.png');
console.log('VISUAL DONE');
