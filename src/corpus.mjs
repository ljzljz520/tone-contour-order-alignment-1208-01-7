// Deterministic corpus of equal-length (0.5 s, 16 kHz mono) tone recordings.
// Rising (升调, label 1) and falling (降调, label 0) clips are synthesized as
// harmonic voiced signals with time-varying F0 contours, amplitude envelope,
// harmonic roll-off and a fixed-seed noise floor. Every clip has an original
// number and reproducible synthesis parameters.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { mulberry32, shuffleInPlace } from './rng.mjs';
import { encodeWavPcm16 } from './wav.mjs';
import { SR } from './dsp.mjs';

export const DURATION_SEC = 0.5;
export const SAMPLES_PER_CLIP = Math.round(SR * DURATION_SEC); // 8000
export const TRAIN_COUNT = 1800;
export const HELD_COUNT = 36;
export const CORPUS_SEED = 20261208;
export const LABEL_SHUFFLE_SEED = 77123;

const __dirname = path.dirname(fileURLToPath(import.meta.url));
export const WORKSPACE = path.resolve(__dirname, '..');
export const DATA_DIR = path.join(WORKSPACE, 'data');
export const AUDIO_DIR = path.join(DATA_DIR, 'audio');

export function synthesizeClip(label, seed) {
  const rnd = mulberry32(seed >>> 0);
  const rising = label === 1;
  const fLow = 112 + rnd() * 34; // 112..146 Hz
  const fHigh = 205 + rnd() * 55; // 205..260 Hz
  const fA = rising ? fLow : fHigh;
  const fB = rising ? fHigh : fLow;
  const curv = (rnd() * 2 - 1) * 0.1;
  const wobAmp = 2 + rnd() * 4;
  const wobPhase = rnd() * Math.PI * 2;
  const wobCycles = 1.5 + rnd() * 2.5;
  const harmonicCount = 8;
  const harmAmp = new Array(harmonicCount);
  let harmSum = 0;
  for (let h = 1; h <= harmonicCount; h++) {
    const a = (1 / Math.pow(h, 1.15)) * (0.72 + 0.56 * rnd());
    harmAmp[h - 1] = a;
    harmSum += a;
  }
  const masterAmp = 0.5 + rnd() * 0.18;
  const noiseAmp = 0.005 + rnd() * 0.01;
  const attackN = Math.round(0.008 * SR);
  const releaseN = Math.round(0.05 * SR);
  const noiseRnd = mulberry32((seed ^ 0x9e3779b9) >>> 0);

  const n = SAMPLES_PER_CLIP;
  const out = new Float64Array(n);
  let phase = 0;
  for (let i = 0; i < n; i++) {
    const t = i / (n - 1);
    let s = t + curv * Math.sin(Math.PI * t);
    if (s < 0) s = 0;
    else if (s > 1) s = 1;
    const f0 = fA + (fB - fA) * s + wobAmp * Math.sin(2 * Math.PI * wobCycles * t + wobPhase);
    phase += (2 * Math.PI * f0) / SR;
    let v = 0;
    for (let h = 1; h <= harmonicCount; h++) v += harmAmp[h - 1] * Math.sin(h * phase);
    v /= harmSum;
    let env = 1;
    if (i < attackN) env = i / attackN;
    else if (i > n - releaseN) env = (n - i) / releaseN;
    env = env * env * (3 - 2 * env);
    out[i] = masterAmp * v * env + (noiseRnd() * 2 - 1) * noiseAmp * env;
  }

  let peak = 0;
  for (let i = 0; i < n; i++) {
    const a = Math.abs(out[i]);
    if (a > peak) peak = a;
  }
  const gain = 0.9 / (peak || 1);
  for (let i = 0; i < n; i++) out[i] *= gain;

  return {
    samples: out,
    params: {
      seed: seed >>> 0,
      label,
      tone: rising ? '升调' : '降调',
      f0StartHz: round2(fA),
      f0EndHz: round2(fB),
      curvature: round3(curv),
      wobbleHz: round2(wobAmp),
      wobblePhase: round3(wobPhase),
      wobbleCycles: round2(wobCycles),
      harmonicCount,
      masterAmp: round3(masterAmp),
      noiseAmp: round4(noiseAmp),
      samples: n,
      sampleRate: SR,
      durationSec: DURATION_SEC,
    },
  };
}

function round2(v) {
  return Math.round(v * 100) / 100;
}
function round3(v) {
  return Math.round(v * 1000) / 1000;
}
function round4(v) {
  return Math.round(v * 10000) / 10000;
}

// Build the fixed label assignment: exactly half rising / half falling in the
// training pool, interleaved by a fixed shuffle of original numbers.
export function buildClipPlan() {
  const labels = [];
  for (let i = 0; i < TRAIN_COUNT / 2; i++) labels.push(1);
  for (let i = 0; i < TRAIN_COUNT / 2; i++) labels.push(0);
  shuffleInPlace(labels, mulberry32(LABEL_SHUFFLE_SEED));

  const clips = [];
  for (let i = 0; i < TRAIN_COUNT; i++) {
    const origNo = i + 1;
    const label = labels[i];
    clips.push({
      id: `T${String(origNo).padStart(4, '0')}`,
      origNo,
      split: 'train',
      label,
      tone: label === 1 ? '升调' : '降调',
      wav: `audio/train/T${String(origNo).padStart(4, '0')}.wav`,
      seed: CORPUS_SEED + origNo * 7919,
    });
  }
  const heldLabels = [];
  for (let i = 0; i < HELD_COUNT / 2; i++) heldLabels.push(1, 0);
  for (let i = 0; i < HELD_COUNT; i++) {
    const origNo = TRAIN_COUNT + i + 1;
    const label = heldLabels[i];
    const heldIndex = i + 1;
    clips.push({
      id: `H${String(heldIndex).padStart(2, '0')}`,
      origNo,
      split: 'held',
      label,
      tone: label === 1 ? '升调' : '降调',
      wav: `audio/held/H${String(heldIndex).padStart(2, '0')}.wav`,
      seed: CORPUS_SEED + 5_000_000 + heldIndex * 104729,
    });
  }
  return clips;
}

export function generateCorpus({ force = false, log = console.log } = {}) {
  const clips = buildClipPlan();
  fs.mkdirSync(path.join(AUDIO_DIR, 'train'), { recursive: true });
  fs.mkdirSync(path.join(AUDIO_DIR, 'held'), { recursive: true });

  let written = 0;
  for (const clip of clips) {
    const file = path.join(DATA_DIR, clip.wav);
    if (!force && fs.existsSync(file) && fs.statSync(file).size === 44 + SAMPLES_PER_CLIP * 2) {
      written++;
      continue;
    }
    const { samples, params } = synthesizeClip(clip.label, clip.seed);
    fs.writeFileSync(file, encodeWavPcm16(samples, SR));
    clip.synth = params;
    written++;
    if (written % 300 === 0) log(`[corpus] synthesized ${written}/${clips.length}`);
  }
  // Attach synth params even when WAVs already existed (plan is deterministic).
  for (const clip of clips) {
    if (!clip.synth) clip.synth = synthesizeClip(clip.label, clip.seed).params;
  }

  const manifest = {
    corpusSeed: CORPUS_SEED,
    labelShuffleSeed: LABEL_SHUFFLE_SEED,
    sampleRate: SR,
    durationSec: DURATION_SEC,
    samplesPerClip: SAMPLES_PER_CLIP,
    frameLen: 320,
    hop: 160,
    frameCount: 49,
    trainCount: TRAIN_COUNT,
    heldCount: HELD_COUNT,
    clips,
  };
  fs.writeFileSync(path.join(DATA_DIR, 'manifest.json'), JSON.stringify(manifest, null, 1));
  log(`[corpus] ${written} clips ready (${TRAIN_COUNT} train + ${HELD_COUNT} held), manifest written`);
  return manifest;
}

// CLI: node src/corpus.mjs [--force]
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const force = process.argv.includes('--force');
  generateCorpus({ force });
}
