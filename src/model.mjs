// Tiny deterministic logistic-regression "tone model" over the fixed contour
// feature vector. Initial weights are all zero (fixed initial state); exactly
// four full-batch updates are performed, each over an equal 450-clip batch.

import { FEATURE_DIM, contourFeatures } from './dsp.mjs';
import { fingerprintNumbers } from './rng.mjs';

export const MODEL_VERSION = 'tone-logreg-v1';
export const UPDATE_COUNT = 4;
export const LEARNING_RATE = 0.35;
export const INIT_SEED = 20261208;

export function initWeights() {
  return new Array(FEATURE_DIM).fill(0);
}

export function weightsFingerprint(w) {
  return fingerprintNumbers(w);
}

export function fitFeatureStats(records) {
  // records: [{features: number[13]}] over the 1800 training clips.
  const dim = FEATURE_DIM;
  const mean = new Array(dim).fill(0);
  for (const r of records) {
    for (let j = 0; j < dim; j++) mean[j] += r.features[j];
  }
  const n = records.length || 1;
  for (let j = 0; j < dim; j++) mean[j] /= n;
  const std = new Array(dim).fill(0);
  for (const r of records) {
    for (let j = 0; j < dim; j++) {
      const d = r.features[j] - mean[j];
      std[j] += d * d;
    }
  }
  for (let j = 0; j < dim; j++) std[j] = Math.sqrt(std[j] / n);
  // Bias dimension is constant 1.
  mean[0] = 1;
  std[0] = 0;
  return { mean, std };
}

export function standardize(x, stats) {
  const z = new Array(FEATURE_DIM);
  z[0] = 1;
  for (let j = 1; j < FEATURE_DIM; j++) {
    z[j] = (x[j] - stats.mean[j]) / (stats.std[j] + 1e-9);
  }
  return z;
}

export function sigmoid(z) {
  if (z >= 0) {
    const e = Math.exp(-z);
    return 1 / (1 + e);
  }
  const e = Math.exp(z);
  return e / (1 + e);
}

export function scoreOf(weights, z) {
  let logit = 0;
  for (let j = 0; j < FEATURE_DIM; j++) logit += weights[j] * z[j];
  return sigmoid(logit);
}

export function predictFromFeatures(weights, features, stats) {
  const z = standardize(features, stats);
  const score = scoreOf(weights, z);
  return { score, pred: score >= 0.5 ? 1 : 0, z };
}

// Per-clip gradient and cross-entropy loss at the current weights.
export function clipGradient(weights, z, label) {
  const p = scoreOf(weights, z);
  const residual = p - label;
  const g = new Array(FEATURE_DIM);
  for (let j = 0; j < FEATURE_DIM; j++) g[j] = residual * z[j];
  const eps = 1e-12;
  const loss = -(label * Math.log(p + eps) + (1 - label) * Math.log(1 - p + eps));
  return { g, loss, score: p };
}

// Accumulate one equal-batch update from per-clip records. `accum` is an
// optional existing gradient accumulator (used by the single lane); returns
// the summed gradient and mean loss.
export function accumulateGradient(weights, stats, items, accum = null) {
  const gSum = accum ?? new Array(FEATURE_DIM).fill(0);
  let lossSum = 0;
  for (const item of items) {
    const z = item.z ?? standardize(item.features, stats);
    const { g, loss } = clipGradient(weights, z, item.label);
    for (let j = 0; j < FEATURE_DIM; j++) gSum[j] += g[j];
    lossSum += loss;
  }
  return { gSum, meanLoss: lossSum / items.length };
}

export function applyUpdate(weights, gSum, batchSize, lr = LEARNING_RATE) {
  const next = weights.slice();
  for (let j = 0; j < FEATURE_DIM; j++) next[j] = weights[j] - (lr * gSum[j]) / batchSize;
  return next;
}

export function evaluateScores(weights, stats, records) {
  const out = {};
  let correct = 0;
  let lossSum = 0;
  for (const r of records) {
    const { score, pred } = predictFromFeatures(weights, r.features, stats);
    out[r.id] = { score, pred };
    if (pred === r.label) correct++;
    const eps = 1e-12;
    lossSum += -(r.label * Math.log(score + eps) + (1 - r.label) * Math.log(1 - score + eps));
  }
  return {
    scores: out,
    accuracy: correct / records.length,
    meanLoss: lossSum / records.length,
  };
}

export function featuresFromAnalysis(analysis) {
  return contourFeatures(analysis.contourHz, analysis.peakFrame);
}
