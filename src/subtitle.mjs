// Subtitle ambiguity handoff.
//
// One deterministic 90-line episode is derived from the corpus (36 held-out
// sentences + 54 train sentences). Every ambiguity case carries a fixed
// speaker, three candidate subtitle versions and a cut point derived from the
// clip's peak frame. Two entry points — an editor circling one line on the
// pitch contour, and a whole-episode batch send — are built from the exact
// same canonical fields, so they hand off identical speaker / line version /
// effective cut.
//
// Returns are per line: a returned version is retired forever (a retired
// version can never be handed off again) and the line advances to the next
// non-retired alternative. Neighbouring lines are never touched.

import fs from 'node:fs';
import path from 'node:path';

import { WORKSPACE } from './corpus.mjs';
import { frameCenterMs } from './dsp.mjs';
import { hashString } from './rng.mjs';
import { SeatPool } from './seat-pool.mjs';

export const EPISODE_ID = 'EP01';
export const CASE_COUNT = 90;
export const CUT_LEAD_FRAMES = 6; // cut starts 60 ms before the F0 peak
export const SUBTITLE_WORKER_COUNT = 4;
export const BATCH_LIMIT_MS = 3000;
export const SUBTITLE_STATE_FILE = path.join(WORKSPACE, 'artifacts', 'subtitle-state.json');

export const SPEAKERS = [
  { id: 'SPK01', name: '沈砚' },
  { id: 'SPK02', name: '顾青' },
  { id: 'SPK03', name: '林岚' },
  { id: 'SPK04', name: '周野' },
  { id: 'SPK05', name: '陆迟' },
  { id: 'SPK06', name: '苏禾' },
  { id: 'SPK07', name: '程雾' },
  { id: 'SPK08', name: '白棠' },
];

const SUBJECTS = [
  '夜里的风', '窗外的雨', '桌上的信', '门后的灯', '远处的船',
  '旧巷的钟', '南边的路', '檐下的鸟', '候车的人', '收音机里的歌',
];
const PREDICATES = [
  '还没停', '已经走远', '落了一层灰', '忽然响了', '被人收走了',
  '始终没有回音', '慢慢亮起来', '再没有人提起', '停在原地', '一直等到天亮',
];

function lineIdOf(n) {
  return `L${String(n).padStart(2, '0')}`;
}

function versionsOf(lineNo) {
  const base = SUBJECTS[(lineNo - 1) % SUBJECTS.length] + PREDICATES[Math.floor((lineNo - 1) / SUBJECTS.length)];
  return [
    { versionId: `${lineIdOf(lineNo)}-v1`, text: `${base}。` },
    { versionId: `${lineIdOf(lineNo)}-v2`, text: `${base}？` },
    { versionId: `${lineIdOf(lineNo)}-v3`, text: `${base}——` },
  ];
}

// Deterministic episode: the same manifest always yields the same 90 lines,
// speakers and subtitle versions.
export function buildEpisode(manifest) {
  const held = manifest.clips
    .filter((c) => c.split === 'held')
    .sort((a, b) => a.id.localeCompare(b.id));
  const train = manifest.clips
    .filter((c) => c.split === 'train')
    .sort((a, b) => a.origNo - b.origNo);
  const chosen = [...held, ...train].slice(0, CASE_COUNT);
  if (chosen.length !== CASE_COUNT) {
    throw new Error(`episode needs ${CASE_COUNT} clips, got ${chosen.length}`);
  }

  const lines = chosen.map((clip, i) => {
    const lineNo = i + 1;
    return {
      lineNo,
      lineId: lineIdOf(lineNo),
      clip: clip.id,
      wav: clip.wav,
      split: clip.split,
      tone: clip.tone,
      speaker: SPEAKERS[(lineNo * 5 + 11) % SPEAKERS.length],
      versions: versionsOf(lineNo),
    };
  });

  return {
    episodeId: EPISODE_ID,
    caseCount: CASE_COUNT,
    lineCount: lines.length,
    lines,
    lineById: new Map(lines.map((l) => [l.lineId, l])),
  };
}

// Effective cut point shared by both entry points: 6 analysis frames (60 ms)
// before the clip's F0 peak, clamped to the clip start.
export function effectiveCut(peakFrame) {
  const frame = Math.max(0, Number(peakFrame) - CUT_LEAD_FRAMES);
  return { frame, ms: frameCenterMs(frame) };
}

export function neighborOf(episode, line) {
  const prev = line.lineNo > 1 ? episode.lines[line.lineNo - 2] : null;
  const next = line.lineNo < episode.lineCount ? episode.lines[line.lineNo] : null;
  const ref = (l) => (l ? { lineId: l.lineId, speaker: l.speaker, clip: l.clip } : null);
  return { prev: ref(prev), next: ref(next) };
}

// ---------- state ----------

export function initialSubtitleState(episode) {
  const active = {};
  const retired = {};
  for (const line of episode.lines) {
    active[line.lineId] = line.versions[0].versionId;
    retired[line.lineId] = [];
  }
  return {
    episodeId: episode.episodeId,
    active,
    retired,
    returns: [],
    queue: {},
  };
}

export function loadSubtitleState(episode, file = SUBTITLE_STATE_FILE) {
  let raw;
  try {
    raw = JSON.parse(fs.readFileSync(file, 'utf8'));
  } catch {
    return initialSubtitleState(episode);
  }
  if (!raw || raw.episodeId !== episode.episodeId) return initialSubtitleState(episode);
  const base = initialSubtitleState(episode);
  return {
    episodeId: episode.episodeId,
    active: { ...base.active, ...(raw.active || {}) },
    retired: { ...base.retired, ...(raw.retired || {}) },
    returns: Array.isArray(raw.returns) ? raw.returns : [],
    queue: raw.queue && typeof raw.queue === 'object' ? raw.queue : {},
  };
}

export function saveSubtitleState(state, file = SUBTITLE_STATE_FILE) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, JSON.stringify(state, null, 1));
  return file;
}

export function resetSubtitleState(episode, file = SUBTITLE_STATE_FILE) {
  const state = initialSubtitleState(episode);
  saveSubtitleState(state, file);
  return state;
}

// ---------- handoff payload ----------

// Both entries call this with the same episode/state/line and a peak frame,
// so speaker, active version and effective cut are literally the same values.
export function buildHandoffPayload({ episode, state, line, peakFrame, entry }) {
  const retired = new Set(state.retired[line.lineId] || []);
  const available = line.versions.filter((v) => !retired.has(v.versionId));
  let active = available.find((v) => v.versionId === state.active[line.lineId]) || null;
  if (!active && available.length) active = available[0];
  if (state.active[line.lineId] === null) active = null;

  const cut = effectiveCut(peakFrame);
  const lineVersion = active ? { versionId: active.versionId, text: active.text } : null;
  const contentKey = 'HK_' + hashString([
    episode.episodeId,
    line.lineId,
    line.speaker.id,
    lineVersion ? lineVersion.versionId : '-',
    cut.frame,
    cut.ms,
  ].join('|')).toString(16).padStart(8, '0');

  return {
    handoffId: contentKey,
    contentKey,
    episodeId: episode.episodeId,
    lineId: line.lineId,
    lineNo: line.lineNo,
    sourceClip: line.clip,
    peakFrame,
    speaker: line.speaker,
    lineVersion,
    cut,
    neighbors: neighborOf(episode, line),
    versions: available.map((v) => ({
      versionId: v.versionId,
      text: v.text,
      status: active && v.versionId === active.versionId ? 'active' : 'available',
      active: !!active && v.versionId === active.versionId,
    })),
    alternatives: available
      .filter((v) => !active || v.versionId !== active.versionId)
      .map((v) => ({ versionId: v.versionId, text: v.text })),
    retiredCount: retired.size,
    status: lineVersion ? 'pending' : 'exhausted',
    entry,
  };
}

export function buildCurveHandoff({ episode, state, line, peakFrame }) {
  return buildHandoffPayload({ episode, state, line, peakFrame, entry: 'curve' });
}

export function buildBatchHandoffs({ episode, state, peaks, order = null }) {
  const lines = order
    ? order.map((lineId) => episode.lineById.get(lineId)).filter(Boolean)
    : episode.lines;
  if (lines.length !== episode.lines.length) {
    throw new Error('batch order must cover every episode line exactly once');
  }
  return lines.map((line) =>
    buildHandoffPayload({ episode, state, line, peakFrame: peaks[line.lineId], entry: 'batch' }),
  );
}

// Half of the cases flow through the batch entry in reverse line order.
export function batchOrder(episode, { reverseHalf = true } = {}) {
  const forward = episode.lines.map((l) => l.lineId);
  if (!reverseHalf) return forward;
  const half = Math.ceil(episode.lines.length / 2);
  return [...forward.slice(0, half), ...forward.slice(half).reverse()];
}

// ---------- batch analysis (4 worker seats) ----------

export async function analyzeEpisodePeaks(episode, { workerCount = SUBTITLE_WORKER_COUNT } = {}) {
  const pool = new SeatPool(workerCount);
  await pool.start(new URL('./subtitle-worker.mjs', import.meta.url));
  try {
    const shards = Array.from({ length: workerCount }, () => []);
    episode.lines.forEach((line, i) => shards[i % workerCount].push(line));
    const jobs = shards.map((lines, seat) =>
      pool.call(seat, {
        type: 'peaks',
        seat,
        items: lines.map((l) => ({ lineId: l.lineId, wavPath: path.join(WORKSPACE, 'data', l.wav) })),
      }),
    );
    const responses = await Promise.all(jobs);
    const peaks = {};
    const contours = {};
    for (const resp of responses) {
      for (const clip of resp.clips) {
        peaks[clip.lineId] = clip.peakFrame;
        contours[clip.lineId] = clip.contourHz;
      }
    }
    if (Object.keys(peaks).length !== episode.lineCount) {
      throw new Error(`peak census incomplete: ${Object.keys(peaks).length}/${episode.lineCount}`);
    }
    return { peaks, contours };
  } finally {
    await pool.terminate();
  }
}

// ---------- queue / returns ----------

export function recordHandoff(state, payload) {
  state.queue[payload.lineId] = {
    lineId: payload.lineId,
    entry: payload.entry,
    handoffId: payload.handoffId,
    peakFrame: payload.peakFrame,
    cut: payload.cut,
    versionId: payload.lineVersion ? payload.lineVersion.versionId : null,
    status: 'pending',
    submittedAt: new Date().toISOString(),
  };
}

export function applyReturn(episode, state, { lineId, versionId, reason = '' }) {
  const line = episode.lineById.get(lineId);
  if (!line) {
    const err = new Error(`unknown line ${lineId}`);
    err.statusCode = 404;
    throw err;
  }
  const retired = state.retired[lineId] || (state.retired[lineId] = []);
  const current = state.active[lineId];
  if (!current) {
    const err = new Error(`line ${lineId} has no version left to return`);
    err.statusCode = 409;
    throw err;
  }
  if (versionId && versionId !== current) {
    const err = new Error(`version ${versionId} is not the active version (${current})`);
    err.statusCode = 409;
    throw err;
  }
  if (retired.includes(current)) {
    const err = new Error(`version ${current} was already returned`);
    err.statusCode = 409;
    throw err;
  }

  retired.push(current);
  const available = line.versions.filter((v) => !retired.includes(v.versionId));
  state.active[lineId] = available.length ? available[0].versionId : null;
  state.returns.push({
    lineId,
    versionId: current,
    reason: String(reason || ''),
    order: state.returns.length + 1,
  });
  delete state.queue[lineId];

  return {
    lineId,
    returnedVersionId: current,
    activeVersionId: state.active[lineId],
    retired: retired.slice(),
    neighbors: neighborOf(episode, line),
  };
}

export function subtitleSummary(episode, state) {
  const queued = Object.keys(state.queue || {}).length;
  let returnedLines = 0;
  let retiredVersions = 0;
  let exhausted = 0;
  for (const line of episode.lines) {
    const retired = state.retired[line.lineId] || [];
    if (retired.length) returnedLines++;
    retiredVersions += retired.length;
    if (!state.active[line.lineId]) exhausted++;
  }
  return {
    episodeId: episode.episodeId,
    cases: episode.caseCount,
    queued,
    pendingReview: queued,
    returnedLines,
    retiredVersions,
    returns: (state.returns || []).length,
    exhausted,
  };
}

// Queue payloads are rebuilt from the stored cut + current state, so a
// retired version can never reappear in the review desk.
export function queueItems(episode, state, order = null) {
  const lines = order
    ? order.map((lineId) => episode.lineById.get(lineId)).filter(Boolean)
    : episode.lines;
  return lines
    .filter((line) => state.queue[line.lineId])
    .map((line) => {
      const q = state.queue[line.lineId];
      const handoff = buildHandoffPayload({
        episode,
        state,
        line,
        peakFrame: q.peakFrame,
        entry: q.entry,
      });
      return { ...handoff, submittedAt: q.submittedAt };
    });
}
