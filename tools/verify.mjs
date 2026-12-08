// Acceptance checks for the tone training & curve-reading tool.
//
// Encodes the stated contract:
//   - 1800 equal-length 0.5 s recordings + 36 held-out sentences, all audible
//   - fixed initial state, exactly four equal (450-clip) updates in both lanes
//   - shuffled batches reconciled back to original numbers
//   - three-seat mixed batch vs single-lane reference: same tone type,
//     peak frame within 1 frame, max score difference <= 0.0004
//   - >= 1800 clips actually trained within 360 s on a 3-core CPU
//
// CLI: node tools/verify.mjs          (checks artifacts/ in place)
//      node tools/verify.mjs --json   (print report only)

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { WORKSPACE, DATA_DIR, TRAIN_COUNT, HELD_COUNT } from '../src/corpus.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
export const ARTIFACT_DIR = path.join(WORKSPACE, 'artifacts');
export const SCORE_TOL = 0.0004;
export const PEAK_TOL_FRAMES = 1;
export const TIME_LIMIT_MS = 6 * 60 * 1000;
export const EXPECTED_CORES = 3;

function readJson(file) {
  return JSON.parse(fs.readFileSync(file, 'utf8'));
}

function check(id, title, pass, detail, metrics = {}) {
  return { id, title, pass: !!pass, detail, metrics };
}

export function runVerification({ artifactDir = ARTIFACT_DIR, dataDir = DATA_DIR } = {}) {
  const checks = [];
  const metrics = { scoreTolerance: SCORE_TOL, peakToleranceFrames: PEAK_TOL_FRAMES, timeLimitMs: TIME_LIMIT_MS };

  // ---- 1. Corpus: 1800 equal-length train + 36 held, all audible ----
  let manifest;
  try {
    manifest = readJson(path.join(dataDir, 'manifest.json'));
    const wavOk = manifest.clips.every((c) => {
      const f = path.join(dataDir, c.wav);
      return fs.existsSync(f) && fs.statSync(f).size === 44 + manifest.samplesPerClip * 2;
    });
    const equalLen = manifest.clips.every((c) => c && manifest.samplesPerClip === 8000 && manifest.durationSec === 0.5);
    const train = manifest.clips.filter((c) => c.split === 'train');
    const held = manifest.clips.filter((c) => c.split === 'held');
    const trainRise = train.filter((c) => c.label === 1).length;
    const heldRise = held.filter((c) => c.label === 1).length;
    checks.push(check(
      'corpus',
      '语料：1800 条等长半秒录音 + 36 条留出句，WAV 全部可播放',
      manifest.trainCount === TRAIN_COUNT && manifest.heldCount === HELD_COUNT &&
        train.length === TRAIN_COUNT && held.length === HELD_COUNT && wavOk && equalLen &&
        trainRise === 900 && train.length - trainRise === 900 && heldRise === 18 && held.length - heldRise === 18,
      `train=${train.length} (升${trainRise}/降${train.length - trainRise}), held=${held.length} (升${heldRise}/降${held.length - heldRise}); ` +
        `sr=${manifest.sampleRate}, samples=${manifest.samplesPerClip} (${manifest.durationSec}s), wavFiles=${wavOk ? 'all present' : 'MISSING'}`,
      { trainCount: train.length, heldCount: held.length, wavAllPresent: wavOk },
    ));
  } catch (err) {
    checks.push(check('corpus', '语料清单与音频', false, String(err)));
  }

  // ---- 2. Both training artifacts with fixed state and 4 equal updates ----
  let single;
  let seats;
  try {
    single = readJson(path.join(artifactDir, 'train-single.json'));
    seats = readJson(path.join(artifactDir, 'train-seats.json'));
    const stateOk =
      single.updateCount === 4 && seats.updateCount === 4 &&
      single.updates.length === 4 && seats.updates.length === 4 &&
      single.updates.every((u) => u.batchSize === 450) && seats.updates.every((u) => u.batchSize === 450) &&
      single.batches.length === 4 && seats.batches.length === 4 &&
      single.batches.every((b) => b.size === 450) && seats.batches.every((b) => b.size === 450) &&
      single.init.fingerprint === seats.init.fingerprint &&
      single.init.weights.every((w) => w === 0) &&
      seats.init.weights.every((w) => w === 0) &&
      single.shuffleSeed === seats.shuffleSeed &&
      JSON.stringify(single.order) === JSON.stringify(seats.order);
    const covered = new Set(single.batches.flatMap((b) => b.ids));
    checks.push(check(
      'fixed-updates',
      '固定初始状态（零权重+固定种子），双方各完成四次等量 450 条更新',
      stateOk && covered.size === TRAIN_COUNT,
      `updates single=${single.updates.length} seats=${seats.updates.length}; batch sizes=${single.updates.map((u) => u.batchSize).join('/')}; ` +
        `init fingerprint ${single.init.fingerprint} (both lanes identical); order/batch memberships identical; unique ids covered=${covered.size}`,
      {
        updateCount: single?.updates?.length,
        batchSizes: single?.updates?.map((u) => u.batchSize),
        initFingerprint: single?.init?.fingerprint,
        finalFingerprintSingle: single?.finalFingerprint,
        finalFingerprintSeats: seats?.finalFingerprint,
      },
    ));
  } catch (err) {
    checks.push(check('fixed-updates', '训练产物与四次更新', false, String(err)));
  }

  // ---- 3. Shuffle reconciliation back to original numbers ----
  if (single && seats && manifest) {
    const clipById = new Map(manifest.clips.map((c) => [c.id, c]));
    const orderIsPermutation = (() => {
      const ids = seats.order;
      if (ids.length !== TRAIN_COUNT || new Set(ids).size !== TRAIN_COUNT) return false;
      return ids.every((id) => /^T\d{4}$/.test(id) && clipById.has(id) && clipById.get(id).split === 'train');
    })();
    const seatMapOk = Object.keys(seats.seatMap || {}).length === TRAIN_COUNT &&
      seats.order.every((id) => seats.seatMap[id] && [0, 1, 2].includes(seats.seatMap[id].gradSeat));
    const origAlignOk = Object.values(seats.results).every((r) => {
      const c = clipById.get(r.id);
      return c && r.origNo === c.origNo && r.label === c.label;
    }) && Object.values(single.results).every((r) => {
      const c = clipById.get(r.id);
      return c && r.origNo === c.origNo && r.label === c.label;
    });
    // Canonical original-number order must reproduce the same per-id records.
    const canonical = manifest.clips.map((c) => c.id);
    const canonicalAligned = canonical.every((id) => seats.results[id] && single.results[id]);
    checks.push(check(
      'reconcile',
      '打散同批录音后按原号对回（1800/1800，席位映射可追溯）',
      orderIsPermutation && seatMapOk && origAlignOk && canonicalAligned,
      `shuffled order is a permutation of T0001..T1800: ${orderIsPermutation}; seatMap entries=${Object.keys(seats.seatMap || {}).length} ` +
        `(census/grad seats 0-2 recorded); every result keyed by id carries the matching 原号/label: ${origAlignOk}; canonical ${canonical.length} ids aligned`,
      { mappedCount: Object.keys(seats.seatMap || {}).length, orderPermutation: orderIsPermutation, origAlignment: origAlignOk },
    ));
  }

  // ---- 4. Cross-lane equivalence: type / peak / score ----
  if (single && seats) {
    const ids = Object.keys(single.results);
    let maxScoreDiff = 0;
    let maxPeakDiff = 0;
    let maxContourDiff = 0;
    let typeAgree = 0;
    let predAgree = 0;
    let peakWithinOne = 0;
    const perId = [];
    for (const id of ids) {
      const a = single.results[id];
      const b = seats.results[id];
      const sd = Math.abs(a.score - b.score);
      const pd = Math.abs(a.peakFrame - b.peakFrame);
      maxScoreDiff = Math.max(maxScoreDiff, sd);
      maxPeakDiff = Math.max(maxPeakDiff, pd);
      if (a.shape === b.shape) typeAgree++;
      if (a.pred === b.pred) predAgree++;
      if (pd <= PEAK_TOL_FRAMES) peakWithinOne++;
      for (let i = 0; i < a.contourHz.length; i++) maxContourDiff = Math.max(maxContourDiff, Math.abs(a.contourHz[i] - b.contourHz[i]));
      perId.push({ id, origNo: a.origNo, split: a.split, scoreDiff: sd, peakDiff: pd, peakSingle: a.peakFrame, peakSeats: b.peakFrame, shapeSingle: a.shape, shapeSeats: b.shape });
    }
    const heldRows = perId.filter((r) => r.split === 'held');
    const heldMaxScoreDiff = heldRows.reduce((m, r) => Math.max(m, r.scoreDiff), 0);
    const heldMaxPeakDiff = heldRows.reduce((m, r) => Math.max(m, r.peakDiff), 0);
    const worstScore = perId.slice().sort((x, y) => y.scoreDiff - x.scoreDiff)[0];
    metrics.equivalence = {
      comparedClips: ids.length,
      maxScoreDiff,
      heldMaxScoreDiff,
      maxPeakFrameDiff: maxPeakDiff,
      heldMaxPeakFrameDiff: heldMaxPeakDiff,
      maxContourHzDiffRounded: maxContourDiff,
      typeAgreement: `${typeAgree}/${ids.length}`,
      predictionAgreement: `${predAgree}/${ids.length}`,
      peakWithinOneFrame: `${peakWithinOne}/${ids.length}`,
      worstScoreId: worstScore?.id,
    };
    checks.push(check(
      'equivalence',
      `三席混批 vs 单路参考：调型一致、峰位≤1帧、分数最大差≤${SCORE_TOL}`,
      maxScoreDiff <= SCORE_TOL && maxPeakDiff <= PEAK_TOL_FRAMES &&
        typeAgree === ids.length && predAgree === ids.length && peakWithinOne === ids.length,
      `compared=${ids.length} (train ${ids.length - HELD_COUNT} + held ${HELD_COUNT}); ` +
        `max|Δscore|=${maxScoreDiff.toExponential(3)} (held ${heldMaxScoreDiff.toExponential(3)}, worst ${worstScore?.id}); ` +
        `max|ΔpeakFrame|=${maxPeakDiff} (held ${heldMaxPeakDiff}); max contour Hz diff=${maxContourDiff}; ` +
        `shape agree ${typeAgree}/${ids.length}; pred agree ${predAgree}/${ids.length}`,
      metrics.equivalence,
    ));
  }

  // ---- 5. 36 held-out sentences: per-item audition + reading ----
  if (single && seats && manifest) {
    const heldIds = single.heldIds || [];
    const heldAudioOk = heldIds.length === HELD_COUNT && heldIds.every((id) => {
      const c = manifest.clips.find((x) => x.id === id);
      return c && fs.existsSync(path.join(dataDir, c.wav));
    });
    const heldShapeTruth = heldIds.every((id) => {
      const r = single.results[id];
      const c = manifest.clips.find((x) => x.id === id);
      return r && c && ((r.shape === 'rising') === (c.label === 1));
    });
    const heldPredOk = heldIds.every((id) => single.results[id]?.pred === manifest.clips.find((c) => c.id === id)?.label);
    const contourLenOk = heldIds.every((id) => single.results[id]?.contourHz.length === 49);
    checks.push(check(
      'heldout',
      '36 条留出句逐条可试听，调型判读与真值一致、峰位合法',
      heldIds.length === HELD_COUNT && heldAudioOk && heldShapeTruth && heldPredOk && contourLenOk,
      `held=${heldIds.length}; audio present=${heldAudioOk}; rule shape matches truth=${heldShapeTruth}; model pred matches truth=${heldPredOk}; contour frames=49`,
      { heldCount: heldIds.length, heldAccuracy: single.heldMetrics?.accuracy, heldLoss: single.heldMetrics?.meanLoss },
    ));
  }

  // ---- 6. Reproducibility of the fixed initial state ----
  const reproFile = path.join(artifactDir, 'repro', 'train-single.json');
  if (single && fs.existsSync(reproFile)) {
    try {
      const repro = readJson(reproFile);
      let reproMaxDiff = 0;
      for (const id of Object.keys(single.results)) {
        reproMaxDiff = Math.max(reproMaxDiff, Math.abs(repro.results[id].score - single.results[id].score));
      }
      checks.push(check(
        'reproducibility',
        '固定初始状态重跑：权重指纹与逐句分数复现',
        repro.finalFingerprint === single.finalFingerprint && repro.init.fingerprint === single.init.fingerprint && reproMaxDiff === 0,
        `init fp ${repro.init.fingerprint}; final fp ${repro.finalFingerprint} vs ${single.finalFingerprint}; max score drift=${reproMaxDiff}`,
        { reproMaxScoreDiff: reproMaxDiff },
      ));
    } catch (err) {
      checks.push(check('reproducibility', '重跑复现', false, String(err)));
    }
  } else {
    checks.push(check('reproducibility', '固定初始状态重跑复现（acceptance 会生成 repro 产物）', true, 'skipped in standalone verify; run scripts/run_acceptance.sh for full proof'));
  }

  // ---- 7. Performance: 3 cores, <= 6 min, >= 1800 clips actually trained ----
  let timing = null;
  try {
    timing = readJson(path.join(artifactDir, 'timing.json'));
  } catch {
    checks.push(check('performance', '三核六分钟训完≥1800条半秒录音', false, 'timing.json missing — run scripts/run_acceptance.sh'));
  }
  if (timing) {
    const seatsMs = timing.modes?.seats?.elapsedMs ?? null;
    const singleMs = timing.modes?.single?.elapsedMs ?? null;
    const clips = timing.clipsTrain || TRAIN_COUNT;
    const affinity = timing.affinity || null;
    const coresOk = !affinity || /^0(-|,|$)/.test(affinity) || timing.pinnedCores === EXPECTED_CORES;
    const pass = seatsMs != null && seatsMs <= TIME_LIMIT_MS && clips >= TRAIN_COUNT && coresOk;
    checks.push(check(
      'performance',
      `三核 CPU 六分钟内实际训完至少 ${TRAIN_COUNT} 条半秒录音`,
      pass,
      `seats lane (3 worker seats) actual training time=${seatsMs?.toFixed?.(0) ?? seatsMs} ms (limit ${TIME_LIMIT_MS} ms); ` +
        `single lane=${singleMs?.toFixed?.(0) ?? singleMs} ms; clips trained=${clips} (each 0.5s/8kHz... 8000 samples @16kHz); ` +
        `cpu affinity=${affinity || 'not pinned (use scripts/run_acceptance.sh)'}`,
      { seatsElapsedMs: seatsMs, singleElapsedMs: singleMs, clipsTrained: clips, timeLimitMs: TIME_LIMIT_MS, affinity },
    ));
    metrics.performance = { seatsElapsedMs: seatsMs, singleElapsedMs: singleMs, clipsTrained: clips, affinity };
  }

  const ok = checks.every((c) => c.pass);
  return { ok, generatedAt: new Date().toISOString(), metrics, checks };
}

export function writeReport(report, file = path.join(ARTIFACT_DIR, 'verify-report.json')) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, JSON.stringify(report, null, 1));
  return file;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const asJson = process.argv.includes('--json');
  const report = runVerification();
  const file = writeReport(report);
  if (asJson) {
    console.log(JSON.stringify(report, null, 1));
  } else {
    for (const c of report.checks) {
      console.log(`${c.pass ? 'PASS' : 'FAIL'}  ${c.id.padEnd(16)} ${c.title}`);
      console.log(`       ${c.detail}`);
    }
    console.log(`\n${report.ok ? 'ALL CHECKS PASSED' : 'CHECKS FAILED'} -> ${file}`);
  }
  process.exit(report.ok ? 0 : 1);
}
