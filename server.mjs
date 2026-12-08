// ToneLab web server — zero npm dependencies.
//   GET  /                         web UI
//   GET  /app.js /styles.css       static assets
//   GET  /api/health
//   GET  /api/report               acceptance report
//   GET  /api/train/:mode          full training artifact (single|seats)
//   GET  /api/verify               re-run contract checks on disk artifacts
//   GET  /api/recorded             browser-recorded clips
//   POST /api/record               upload 16 kHz mono WAV -> analyze + score
//   GET  /audio/<relative wav>     corpus / recorded audio (Range supported)
//   GET  /api/subtitle/episode     episode lines (speakers, versions, peaks, contour)
//   POST /api/subtitle/handoff     editor circles one line -> review queue
//   POST /api/subtitle/batch       whole-episode batch send (4 worker seats)
//   GET  /api/subtitle/queue       review desk queue (pending handoffs)
//   POST /api/subtitle/return      proofreading seat returns one line
//   POST /api/subtitle/reset       reset episode state to initial versions

import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { WORKSPACE, DATA_DIR } from './src/corpus.mjs';
import { decodeWav, encodeWavPcm16 } from './src/wav.mjs';
import { analyzeSamples } from './src/dsp.mjs';
import { predictFromFeatures } from './src/model.mjs';
import { runVerification, writeReport, ARTIFACT_DIR } from './tools/verify.mjs';
import { loadManifest } from './src/train.mjs';
import {
  buildEpisode,
  effectiveCut,
  loadSubtitleState,
  saveSubtitleState,
  resetSubtitleState,
  buildCurveHandoff,
  buildBatchHandoffs,
  batchOrder,
  analyzeEpisodePeaks,
  recordHandoff,
  applyReturn,
  queueItems,
  subtitleSummary,
} from './src/subtitle.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEB_DIR = path.join(WORKSPACE, 'web');
const AUDIO_ROOT = path.join(DATA_DIR, 'audio');
const RECORDED_DIR = path.join(AUDIO_ROOT, 'recorded');
const RECORDED_INDEX = path.join(ARTIFACT_DIR, 'recorded.json');
const PORT = Number(process.env.TONELAB_PORT || process.env.PORT || 8080);

fs.mkdirSync(RECORDED_DIR, { recursive: true });

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wav': 'audio/wav',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.ico': 'image/x-icon',
};

function sendJson(res, status, obj) {
  const body = JSON.stringify(obj);
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' });
  res.end(body);
}

function readJsonFile(file, fallback = null) {
  try {
    return JSON.parse(fs.readFileSync(file, 'utf8'));
  } catch {
    return fallback;
  }
}

// Final model (weights + standardization stats) from the single-lane artifact
// so browser recordings are scored by the same fixed reference model.
const referenceModel = (() => {
  const art = readJsonFile(path.join(ARTIFACT_DIR, 'train-single.json'));
  if (!art) return null;
  return { weights: art.finalWeights, stats: art.stats };
})();

function loadRecorded() {
  return readJsonFile(RECORDED_INDEX, []);
}
function saveRecorded(list) {
  fs.writeFileSync(RECORDED_INDEX, JSON.stringify(list, null, 1));
}

// ---- subtitle episode (cached: same peaks feed both handoff entries) ----
const subtitleCache = { episode: null, peaks: null, contours: null, censusMs: null };

function subtitleEpisode() {
  if (!subtitleCache.episode) {
    subtitleCache.episode = buildEpisode(loadManifest());
  }
  return subtitleCache.episode;
}

async function subtitlePeaks() {
  if (!subtitleCache.peaks) {
    const t0 = performance.now();
    const { peaks, contours } = await analyzeEpisodePeaks(subtitleEpisode());
    subtitleCache.peaks = peaks;
    subtitleCache.contours = contours;
    subtitleCache.censusMs = Math.round(performance.now() - t0);
  }
  return subtitleCache.peaks;
}

function subtitleState() {
  return loadSubtitleState(subtitleEpisode());
}

function subtitleStateOut(state, order = null) {
  return { summary: subtitleSummary(subtitleEpisode(), state), queue: queueItems(subtitleEpisode(), state, order) };
}

// Rounds alternate flow direction: odd rounds run the whole-episode batch in
// reverse line order, even rounds forward. The submitted set is identical.
let subtitleRounds = 0;

function serveStatic(res, urlPath) {
  let rel = decodeURIComponent(urlPath.split('?')[0]);
  if (rel === '/' || rel === '') rel = '/index.html';
  const filePath = path.normalize(path.join(WEB_DIR, rel));
  if (!filePath.startsWith(WEB_DIR + path.sep) && filePath !== WEB_DIR) {
    res.writeHead(403);
    return res.end('forbidden');
  }
  fs.readFile(filePath, (err, data) => {
    if (err) {
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
      return res.end('not found');
    }
    const ext = path.extname(filePath).toLowerCase();
    res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
    res.end(data);
  });
}

function serveAudio(req, res, urlPath) {
  const rel = decodeURIComponent(urlPath.replace(/^\/audio\//, '')).split('?')[0];
  const filePath = path.normalize(path.join(AUDIO_ROOT, rel));
  if (!filePath.startsWith(AUDIO_ROOT + path.sep)) {
    res.writeHead(403);
    return res.end('forbidden');
  }
  fs.stat(filePath, (err, st) => {
    if (err || !st.isFile()) {
      res.writeHead(404);
      return res.end('audio not found');
    }
    const total = st.size;
    const range = req.headers.range;
    if (range) {
      const m = /bytes=(\d*)-(\d*)/.exec(range);
      let start = m && m[1] ? Number(m[1]) : 0;
      let end = m && m[2] ? Number(m[2]) : total - 1;
      if (Number.isNaN(start)) start = 0;
      if (Number.isNaN(end) || end >= total) end = total - 1;
      if (start > end || start >= total) {
        res.writeHead(416, { 'Content-Range': `bytes */${total}` });
        return res.end();
      }
      res.writeHead(206, {
        'Content-Type': 'audio/wav',
        'Content-Range': `bytes ${start}-${end}/${total}`,
        'Accept-Ranges': 'bytes',
        'Content-Length': end - start + 1,
      });
      fs.createReadStream(filePath, { start, end }).pipe(res);
    } else {
      res.writeHead(200, { 'Content-Type': 'audio/wav', 'Accept-Ranges': 'bytes', 'Content-Length': total });
      fs.createReadStream(filePath).pipe(res);
    }
  });
}

function readBody(req, limitBytes = 2 * 1024 * 1024) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    req.on('data', (chunk) => {
      size += chunk.length;
      if (size > limitBytes) {
        reject(new Error('body too large'));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => resolve(Buffer.concat(chunks)));
    req.on('error', reject);
  });
}

const server = http.createServer(async (req, res) => {
  const url = req.url || '/';
  const pathname = url.split('?')[0];
  try {
    if (pathname === '/api/health') {
      return sendJson(res, 200, { ok: true, service: 'tonelab', time: new Date().toISOString() });
    }

    if (pathname === '/api/report') {
      const report = readJsonFile(path.join(ARTIFACT_DIR, 'verify-report.json'), null);
      return sendJson(res, 200, report || { ok: false, checks: [], note: 'report missing; run npm run accept' });
    }

    const trainMatch = /^\/api\/train\/(single|seats)$/.exec(pathname);
    if (trainMatch) {
      const file = path.join(ARTIFACT_DIR, `train-${trainMatch[1]}.json`);
      const art = readJsonFile(file);
      if (!art) return sendJson(res, 404, { error: `artifact train-${trainMatch[1]} missing; run npm run train` });
      res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' });
      return fs.createReadStream(file).pipe(res);
    }

    if (pathname === '/api/verify' && (req.method === 'GET' || req.method === 'POST')) {
      const report = await runVerification();
      writeReport(report);
      return sendJson(res, 200, report);
    }

    if (pathname === '/api/recorded' && req.method === 'GET') {
      return sendJson(res, 200, loadRecorded());
    }

    if (pathname === '/api/record' && req.method === 'POST') {
      const body = await readBody(req);
      let wav;
      try {
        wav = decodeWav(body);
      } catch (err) {
        return sendJson(res, 400, { error: `invalid WAV: ${err.message}` });
      }
      // Canonicalize first: resample to 16 kHz and center-crop/pad to exactly
      // 8000 samples (0.5 s) — the same equal length as the corpus. Analyze the
      // exact samples that are stored and served back to the operator.
      const canonical = equalLength(downsampleTo16k(wav.samples, wav.sampleRate));
      const analysis = analyzeSamples(canonical, 16000);
      let score = null;
      let pred = null;
      if (referenceModel) {
        const r = predictFromFeatures(referenceModel.weights, analysis.features, referenceModel.stats);
        score = r.score;
        pred = r.pred;
      }
      const now = new Date();
      const stamp = now.toISOString().replace(/[-:T.Z]/g, '').slice(0, 14);
      const id = `R${stamp}-${Math.floor(Math.random() * 9000 + 1000)}`;
      const fileName = `${id}.wav`;
      fs.writeFileSync(path.join(RECORDED_DIR, fileName), encodeWavPcm16(canonical, 16000));
      const record = {
        id,
        origNo: null,
        split: 'recorded',
        label: null,
        tone: null,
        wav: `recorded/${fileName}`,
        recordedAt: now.toISOString(),
        ...analysis,
        contourHz: analysis.contourHz,
        score,
        pred,
      };
      const list = loadRecorded();
      list.unshift(record);
      saveRecorded(list);
      return sendJson(res, 200, record);
    }

    if (pathname.startsWith('/audio/')) {
      return serveAudio(req, res, pathname);
    }

    // ---- subtitle ambiguity handoff ----
    if (pathname === '/api/subtitle/episode' && req.method === 'GET') {
      const episode = subtitleEpisode();
      const peaks = await subtitlePeaks();
      const state = subtitleState();
      return sendJson(res, 200, {
        episodeId: episode.episodeId,
        caseCount: episode.caseCount,
        censusMs: subtitleCache.censusMs,
        workerCount: 4,
        lines: episode.lines.map((line) => ({
          lineId: line.lineId,
          lineNo: line.lineNo,
          sourceClip: line.clip,
          wav: line.wav,
          tone: line.tone,
          speaker: line.speaker,
          peakFrame: peaks[line.lineId],
          contourHz: subtitleCache.contours[line.lineId],
          cut: effectiveCut(peaks[line.lineId]),
          versions: line.versions.map((v) => ({
            versionId: v.versionId,
            text: v.text,
            status: state.active[line.lineId] === v.versionId
              ? 'active'
              : (state.retired[line.lineId] || []).includes(v.versionId) ? 'retired' : 'available',
          })),
        })),
        ...subtitleStateOut(state),
      });
    }

    if (pathname === '/api/subtitle/handoff' && req.method === 'POST') {
      const body = JSON.parse(String(await readBody(req) || '{}'));
      const line = subtitleEpisode().lineById.get(body.lineId);
      if (!line) return sendJson(res, 404, { error: `unknown line ${body.lineId}` });
      const peaks = await subtitlePeaks();
      const state = subtitleState();
      const payload = buildCurveHandoff({ episode: subtitleEpisode(), state, line, peakFrame: peaks[line.lineId] });
      if (payload.status === 'pending') recordHandoff(state, payload);
      saveSubtitleState(state);
      return sendJson(res, 200, { handoff: payload, ...subtitleStateOut(state) });
    }

    if (pathname === '/api/subtitle/batch' && req.method === 'POST') {
      const t0 = performance.now();
      const peaks = await subtitlePeaks();
      const state = subtitleState();
      const reverseHalf = subtitleRounds % 2 === 0;
      subtitleRounds++;
      const order = batchOrder(subtitleEpisode(), { reverseHalf });
      const handoffs = buildBatchHandoffs({ episode: subtitleEpisode(), state, peaks, order });
      let submitted = 0;
      for (const h of handoffs) {
        if (h.status !== 'pending') continue;
        const queued = state.queue[h.lineId];
        // A whole-episode round resubmits the current active version with a
        // fresh effective cut; entries whose line already moved on are left
        // untouched.
        if (queued && queued.versionId !== (h.lineVersion && h.lineVersion.versionId)) continue;
        recordHandoff(state, h);
        submitted++;
      }
      saveSubtitleState(state);
      return sendJson(res, 200, {
        episodeId: subtitleEpisode().episodeId,
        caseCount: handoffs.length,
        submitted,
        skippedExhausted: handoffs.filter((h) => h.status !== 'pending').length,
        workerCount: 4,
        order: reverseHalf ? 'reverse-half' : 'forward',
        batchMs: Math.round(performance.now() - t0),
        contentKeys: handoffs.map((h) => ({ lineId: h.lineId, contentKey: h.contentKey, handoffId: h.handoffId })),
        handoffs,
        ...subtitleStateOut(state, order),
      });
    }

    if (pathname === '/api/subtitle/queue' && req.method === 'GET') {
      return sendJson(res, 200, subtitleStateOut(subtitleState(), batchOrder(subtitleEpisode(), { reverseHalf: false })));
    }

    if (pathname === '/api/subtitle/return' && req.method === 'POST') {
      const body = JSON.parse(String(await readBody(req) || '{}'));
      const state = subtitleState();
      try {
        const result = applyReturn(subtitleEpisode(), state, body);
        saveSubtitleState(state);
        return sendJson(res, 200, { ...result, ...subtitleStateOut(state) });
      } catch (err) {
        return sendJson(res, err.statusCode || 400, { error: err.message });
      }
    }

    if (pathname === '/api/subtitle/reset' && req.method === 'POST') {
      const state = resetSubtitleState(subtitleEpisode());
      subtitleRounds = 0;
      return sendJson(res, 200, subtitleStateOut(state));
    }

    if (req.method === 'GET') return serveStatic(res, pathname);

    sendJson(res, 405, { error: 'method not allowed' });
  } catch (err) {
    console.error('[server] error', err);
    if (!res.headersSent) sendJson(res, 500, { error: String(err && err.stack || err) });
  }
});

function downsampleTo16k(samples, srcSr) {
  if (srcSr === 16000) return samples;
  const ratio = srcSr / 16000;
  const outLen = Math.floor(samples.length / ratio);
  const out = new Float64Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const frac = pos - i0;
    const a = samples[i0] || 0;
    const b = samples[i0 + 1] ?? a;
    out[i] = a + (b - a) * frac;
  }
  return out;
}

// Browser recordings are normalized to exactly the same 0.5 s / 8000 samples
// as the corpus: center-crop or zero-pad.
function equalLength(samples) {
  const target = 8000;
  const out = new Float64Array(target);
  if (samples.length >= target) {
    const start = Math.floor((samples.length - target) / 2);
    for (let i = 0; i < target; i++) out[i] = samples[start + i];
  } else {
    for (let i = 0; i < samples.length; i++) out[i] = samples[i];
  }
  return out;
}

server.listen(PORT, '0.0.0.0', () => {
  console.log(`[tonelab] 声调训练与曲线判读台 running at http://127.0.0.1:${PORT}`);
  console.log(`[tonelab] data: ${DATA_DIR}  artifacts: ${ARTIFACT_DIR}`);
});
