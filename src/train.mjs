// Training orchestration for the tone tool.
//
//   single : one lane in the main thread — decode + curve-read all 1800
//            recordings, then four equal 450-clip full-batch updates.
//   seats  : three worker seats with mixed shards — parallel curve census,
//            then per-update partial gradients reduced in fixed seat order.
//
// Both modes share the fixed shuffle, the same four batch memberships, the
// same zero initial state and the same DSP/model code, so per-original-id
// contours/peak frames/scores are directly comparable after reconciliation.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import os from 'node:os';

import { generateCorpus, buildClipPlan, DATA_DIR, WORKSPACE, TRAIN_COUNT, HELD_COUNT } from './corpus.mjs';
import { decodeWav } from './wav.mjs';
import { analyzeSamples, FEATURE_DIM } from './dsp.mjs';
import { mulberry32, shuffleInPlace, chunkEqual, fingerprintNumbers } from './rng.mjs';
import {
  MODEL_VERSION,
  UPDATE_COUNT,
  LEARNING_RATE,
  INIT_SEED,
  initWeights,
  weightsFingerprint,
  fitFeatureStats,
  accumulateGradient,
  applyUpdate,
  evaluateScores,
} from './model.mjs';
import { SeatPool } from './seat-pool.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
export const ARTIFACT_DIR = path.join(WORKSPACE, 'artifacts');
export const SHUFFLE_SEED = 20261208 + 17;
export const SEAT_COUNT = 3;
export const BATCH_COUNT = UPDATE_COUNT;
export const BATCH_SIZE = TRAIN_COUNT / BATCH_COUNT; // 450, equal

export function loadManifest() {
  const file = path.join(DATA_DIR, 'manifest.json');
  if (!fs.existsSync(file)) return generateCorpus();
  return JSON.parse(fs.readFileSync(file, 'utf8'));
}

function wavAbsolutePath(clip) {
  return path.join(DATA_DIR, clip.wav);
}

export function analyzeClipFile(clip) {
  const buf = fs.readFileSync(wavAbsolutePath(clip));
  const wav = decodeWav(buf);
  const a = analyzeSamples(wav.samples, wav.sampleRate);
  return {
    id: clip.id,
    origNo: clip.origNo,
    split: clip.split,
    label: clip.label,
    tone: clip.tone,
    wav: clip.wav,
    ...a,
  };
}

// Fixed shuffle of the 1800 original numbers; four equal batches are
// contiguous chunks of that shuffled stream (same membership in both modes).
export function buildTrainingOrder(manifest) {
  const trainClips = manifest.clips.filter((c) => c.split === 'train');
  if (trainClips.length !== TRAIN_COUNT) {
    throw new Error(`expected ${TRAIN_COUNT} train clips, got ${trainClips.length}`);
  }
  const order = trainClips.map((c) => c.id);
  shuffleInPlace(order, mulberry32(SHUFFLE_SEED));
  const batches = chunkEqual(order, BATCH_COUNT);
  if (batches.some((b) => b.length !== BATCH_SIZE)) {
    throw new Error('batches are not equal size');
  }
  return { order, batches, trainClipsById: new Map(trainClips.map((c) => [c.id, c])) };
}

function stripAnalysis(r) {
  return {
    id: r.id,
    origNo: r.origNo,
    split: r.split,
    label: r.label,
    tone: r.tone,
    wav: r.wav ?? null,
    contourHz: r.contourHz,
    peakFrame: r.peakFrame,
    peakHz: r.peakHz,
    peakTimeMs: r.peakTimeMs,
    shape: r.shape,
    endpointDelta: r.endpointDelta,
    slopeHzPerFrame: r.slopeHzPerFrame,
    features: r.features,
  };
}

function buildResults(scoreMap, analysisById) {
  const results = {};
  for (const [id, a] of analysisById) {
    const s = scoreMap[id] || { score: null, pred: null };
    results[id] = { ...stripAnalysis(a), score: s.score, pred: s.pred };
  }
  return results;
}

function configBlock(mode, extra = {}) {
  return {
    schema: 'tonelab-train-v1',
    mode,
    modelVersion: MODEL_VERSION,
    initSeed: INIT_SEED,
    initMethod: 'zero weights (fixed initial state)',
    learningRate: LEARNING_RATE,
    updateCount: BATCH_COUNT,
    batchSize: BATCH_SIZE,
    trainCount: TRAIN_COUNT,
    heldCount: HELD_COUNT,
    shuffleSeed: SHUFFLE_SEED,
    seatCount: mode === 'seats' ? SEAT_COUNT : 1,
    sampleRate: 16000,
    frameLen: 320,
    hop: 160,
    frameCount: 49,
    ...extra,
  };
}

async function runSingle(manifest, log) {
  const t0 = process.hrtime.bigint();
  const { order, batches, trainClipsById } = buildTrainingOrder(manifest);
  const heldClips = manifest.clips.filter((c) => c.split === 'held');

  log?.('[single] lane analyzing 1800 train recordings...');
  const trainAnalysis = new Map();
  for (let i = 0; i < order.length; i++) {
    const id = order[i];
    trainAnalysis.set(id, analyzeClipFile(trainClipsById.get(id)));
    if ((i + 1) % 450 === 0) log?.(`[single]   analyzed ${i + 1}/1800`);
  }
  log?.('[single] analyzing 36 held-out recordings...');
  const heldAnalysis = new Map();
  for (const clip of heldClips) heldAnalysis.set(clip.id, analyzeClipFile(clip));

  const trainRecords = order.map((id) => trainAnalysis.get(id));
  const stats = fitFeatureStats(trainRecords);
  const initWeightsArr = initWeights();
  const initFingerprint = weightsFingerprint(initWeightsArr);

  let w = initWeightsArr.slice();
  const updates = [];
  for (let k = 0; k < BATCH_COUNT; k++) {
    const ids = batches[k];
    const items = ids.map((id) => trainAnalysis.get(id));
    const { gSum, meanLoss } = accumulateGradient(w, stats, items);
    const gradNorm = Math.sqrt(gSum.reduce((a, b) => a + b * b, 0));
    w = applyUpdate(w, gSum, BATCH_SIZE, LEARNING_RATE);
    const after = evaluateScores(w, stats, items);
    updates.push({
      update: k + 1,
      batchSize: ids.length,
      lossBeforeUpdate: round6(meanLoss),
      gradL2Sum: round6(gradNorm),
      accuracyOnBatchAfter: round6(after.accuracy),
      lossOnBatchAfter: round6(after.meanLoss),
      weightNormAfter: round6(Math.sqrt(w.reduce((a, b) => a + b * b, 0))),
    });
    log?.(`[single] update ${k + 1}/4  batch=${ids.length}  loss=${meanLoss.toFixed(6)}  batchAcc=${after.accuracy.toFixed(4)}`);
  }

  const trainEval = evaluateScores(w, stats, trainRecords);
  const heldEval = evaluateScores(w, stats, heldClips.map((c) => heldAnalysis.get(c.id)));
  const allAnalysis = new Map([...trainAnalysis, ...heldAnalysis]);
  const scoreMap = { ...trainEval.scores, ...heldEval.scores };

  const elapsedMs = Number(process.hrtime.bigint() - t0) / 1e6;
  const artifact = {
    ...configBlock('single'),
    init: { weights: initWeightsArr, fingerprint: initFingerprint },
    stats,
    order,
    batches: batches.map((ids, k) => ({ update: k + 1, size: ids.length, ids })),
    updates,
    finalWeights: w,
    finalFingerprint: weightsFingerprint(w),
    trainMetrics: { accuracy: round6(trainEval.accuracy), meanLoss: round6(trainEval.meanLoss) },
    heldMetrics: { accuracy: round6(heldEval.accuracy), meanLoss: round6(heldEval.meanLoss) },
    heldIds: heldClips.map((c) => c.id),
    results: buildResults(scoreMap, allAnalysis),
    elapsedMs: round2(elapsedMs),
  };
  return artifact;
}

async function runSeats(manifest, log) {
  const t0 = process.hrtime.bigint();
  const { order, batches, trainClipsById } = buildTrainingOrder(manifest);
  const heldClips = manifest.clips.filter((c) => c.split === 'held');

  const pool = new SeatPool(SEAT_COUNT);
  const workerUrl = new URL('./seat-worker.mjs', import.meta.url);
  await pool.start(workerUrl);

  try {
    // ---- Stage 1: mixed-batch curve census across three seats ----
    const censusShards = [[], [], []];
    order.forEach((id, i) => censusShards[i % SEAT_COUNT].push(id));
    const censusJobs = censusShards.map((ids, seat) =>
      pool.call(seat, {
        type: 'census',
        seat,
        items: ids.map((id) => {
          const c = trainClipsById.get(id);
          return { id, origNo: c.origNo, split: 'train', label: c.label, tone: c.tone, wavPath: wavAbsolutePath(c) };
        }),
      }),
    );
    const censusResponses = await Promise.all(censusJobs);
    const trainAnalysis = new Map();
    const censusSeat = {};
    for (const resp of censusResponses) {
      for (const clip of resp.clips) {
        clip.wav = trainClipsById.get(clip.id).wav;
        trainAnalysis.set(clip.id, clip);
        censusSeat[clip.id] = resp.seat;
      }
    }
    log?.(`[seats] census done: ${trainAnalysis.size}/1800 curves from 3 seats`);

    // Held-out sentences are read by the main lane (kept out of all updates).
    const heldAnalysis = new Map();
    for (const clip of heldClips) heldAnalysis.set(clip.id, analyzeClipFile(clip));

    const trainRecords = order.map((id) => trainAnalysis.get(id));
    const stats = fitFeatureStats(trainRecords);
    const initWeightsArr = initWeights();
    const initFingerprint = weightsFingerprint(initWeightsArr);

    let w = initWeightsArr.slice();
    const updates = [];
    const seatMap = {};

    // ---- Stage 2: four equal updates, partial gradients from 3 seats ----
    for (let k = 0; k < BATCH_COUNT; k++) {
      const ids = batches[k];
      const gradShards = [[], [], []];
      ids.forEach((id, i) => gradShards[i % SEAT_COUNT].push(id));
      const jobs = gradShards.map((shardIds, seat) =>
        pool.call(seat, {
          type: 'grad',
          update: k + 1,
          seat,
          weights: w,
          stats,
          items: shardIds.map((id) => ({ id, features: trainAnalysis.get(id).features, label: trainClipsById.get(id).label })),
        }),
      );
      const responses = await Promise.all(jobs);
      const gSum = new Array(FEATURE_DIM).fill(0);
      let lossSum = 0;
      let countSum = 0;
      responses.forEach((resp, seatIdx) => {
        for (let j = 0; j < gSum.length; j++) gSum[j] += resp.grad[j];
        lossSum += resp.lossSum;
        countSum += resp.count;
        for (const id of gradShards[seatIdx]) {
          seatMap[id] = { update: k + 1, censusSeat: censusSeat[id], gradSeat: seatIdx };
        }
      });
      if (countSum !== BATCH_SIZE) throw new Error(`update ${k + 1} shard count ${countSum} != ${BATCH_SIZE}`);
      const meanLoss = lossSum / BATCH_SIZE;
      const gradNorm = Math.sqrt(gSum.reduce((a, b) => a + b * b, 0));
      w = applyUpdate(w, gSum, BATCH_SIZE, LEARNING_RATE);
      const items = ids.map((id) => trainAnalysis.get(id));
      const after = evaluateScores(w, stats, items);
      updates.push({
        update: k + 1,
        batchSize: ids.length,
        lossBeforeUpdate: round6(meanLoss),
        gradL2Sum: round6(gradNorm),
        accuracyOnBatchAfter: round6(after.accuracy),
        lossOnBatchAfter: round6(after.meanLoss),
        weightNormAfter: round6(Math.sqrt(w.reduce((a, b) => a + b * b, 0))),
        seatShards: gradShards.map((s) => s.length),
      });
      log?.(`[seats] update ${k + 1}/4  shards=${gradShards.map((s) => s.length).join('/')}  loss=${meanLoss.toFixed(6)}  batchAcc=${after.accuracy.toFixed(4)}`);
    }

    const trainEval = evaluateScores(w, stats, trainRecords);
    const heldEval = evaluateScores(w, stats, heldClips.map((c) => heldAnalysis.get(c.id)));
    const allAnalysis = new Map([...trainAnalysis, ...heldAnalysis]);
    const scoreMap = { ...trainEval.scores, ...heldEval.scores };

    const elapsedMs = Number(process.hrtime.bigint() - t0) / 1e6;
    return {
      ...configBlock('seats', { seatMix: 'round-robin over fixed shuffled order' }),
      init: { weights: initWeightsArr, fingerprint: initFingerprint },
      stats,
      order,
      batches: batches.map((ids, k) => ({ update: k + 1, size: ids.length, ids })),
      seatMap,
      updates,
      finalWeights: w,
      finalFingerprint: weightsFingerprint(w),
      trainMetrics: { accuracy: round6(trainEval.accuracy), meanLoss: round6(trainEval.meanLoss) },
      heldMetrics: { accuracy: round6(heldEval.accuracy), meanLoss: round6(heldEval.meanLoss) },
      heldIds: heldClips.map((c) => c.id),
      results: buildResults(scoreMap, allAnalysis),
      elapsedMs: round2(elapsedMs),
    };
  } finally {
    await pool.terminate();
  }
}

function round2(v) {
  return Math.round(v * 100) / 100;
}
function round6(v) {
  return Math.round(v * 1e6) / 1e6;
}

export async function writeArtifact(artifact, dir = ARTIFACT_DIR) {
  fs.mkdirSync(dir, { recursive: true });
  const file = path.join(dir, `train-${artifact.mode}.json`);
  fs.writeFileSync(file, JSON.stringify(artifact));
  return file;
}

export async function runMode(mode, { log = console.log } = {}) {
  const manifest = loadManifest();
  if (mode === 'single') return runSingle(manifest, log);
  if (mode === 'seats') return runSeats(manifest, log);
  throw new Error(`unknown mode ${mode}`);
}

async function main() {
  const args = process.argv.slice(2);
  let modeArg = null;
  let outArg = null;
  for (let i = 0; i < args.length; i++) {
    if (args[i].startsWith('--mode=')) modeArg = args[i].split('=')[1];
    else if (args[i] === '--mode') modeArg = args[++i];
    else if (args[i].startsWith('--out=')) outArg = args[i].split('=')[1];
    else if (args[i] === '--out') outArg = args[++i];
  }
  const mode = modeArg || 'all';
  const outDir = outArg ? path.resolve(outArg) : ARTIFACT_DIR;

  if (!fs.existsSync(path.join(DATA_DIR, 'manifest.json'))) {
    generateCorpus();
  }

  const timing = { startedAt: new Date().toISOString(), platform: `${os.platform()}-${os.arch()}`, logicalCpus: os.cpus().length, modes: {} };
  const modes = modeArg === 'all' ? ['single', 'seats'] : [modeArg];
  for (const mode of modes) {
    const t0 = performance.now();
    const artifact = await runMode(mode, { log: console.log });
    const file = await writeArtifact(artifact, outDir);
    timing.modes[mode] = { elapsedMs: artifact.elapsedMs, wallMs: Math.round(performance.now() - t0), file, finalFingerprint: artifact.finalFingerprint };
    console.log(`[train] ${mode} artifact -> ${file}  (${artifact.elapsedMs.toFixed(0)} ms, final ${artifact.finalFingerprint})`);
  }
  timing.clipsTrain = TRAIN_COUNT;
  timing.clipsHeld = HELD_COUNT;
  timing.updateCount = BATCH_COUNT;
  timing.batchSize = BATCH_SIZE;
  timing.finishedAt = new Date().toISOString();
  fs.writeFileSync(path.join(outDir, 'timing.json'), JSON.stringify(timing, null, 1));
  console.log('[train] timing ->', path.join(outDir, 'timing.json'));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}

// Re-export for tooling.
export { fingerprintNumbers };
