// Tone-curve DSP: frame-wise F0 contour via normalized autocorrelation,
// peak-frame localization, and fixed contour features for the classifier.
// Pure deterministic math over decoded PCM — the same code runs in the
// single-lane path and inside the three seat workers.

export const SR = 16000;
export const FRAME_LEN = 320; // 20 ms
export const HOP = 160; // 10 ms -> one frame = 10 ms
export const MIN_LAG = 40; // 400 Hz
export const MAX_LAG = 160; // 100 Hz
export const VOICED_CORR = 0.45;

const HANN = new Float64Array(FRAME_LEN);
for (let n = 0; n < FRAME_LEN; n++) {
  HANN[n] = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / (FRAME_LEN - 1));
}

export function frameCount(n) {
  if (n < FRAME_LEN) return 1;
  return Math.floor((n - FRAME_LEN) / HOP) + 1;
}

export function frameCenterMs(i) {
  return Math.round(((i * HOP + FRAME_LEN / 2) / SR) * 1000);
}

// Extract the smoothed F0 contour and the peak frame of one clip.
export function extractContour(samples, sampleRate = SR) {
  const sr = sampleRate === SR ? SR : sampleRate;
  const F = frameCount(samples.length);
  const raw = new Float64Array(F);
  const corrBest = new Float64Array(F);
  const voiced = new Uint8Array(F);
  const x = new Float64Array(FRAME_LEN);
  const prefix = new Float64Array(FRAME_LEN + 1);

  for (let f = 0; f < F; f++) {
    const start = f * HOP;
    let mean = 0;
    for (let n = 0; n < FRAME_LEN; n++) mean += samples[start + n] * HANN[n];
    mean /= FRAME_LEN;
    for (let n = 0; n < FRAME_LEN; n++) {
      const v = (samples[start + n] ?? 0) * HANN[n] - mean;
      x[n] = v;
      prefix[n + 1] = prefix[n] + v * v;
    }
    const energyAll = prefix[FRAME_LEN];
    let bestR = -2;
    let bestTau = MIN_LAG;
    for (let tau = MIN_LAG; tau <= MAX_LAG; tau++) {
      let ac = 0;
      const limit = FRAME_LEN - tau;
      for (let n = 0; n < limit; n++) ac += x[n] * x[n + tau];
      const eHead = prefix[limit];
      const eTail = energyAll - prefix[tau];
      const r = ac / Math.sqrt(eHead * eTail + 1e-12);
      if (r > bestR) {
        bestR = r;
        bestTau = tau;
      }
      corrBest[f] = r;
    }
    // Re-evaluate neighbours around the winning lag for parabolic interpolation.
    const rAt = (tau) => {
      let ac = 0;
      const limit = FRAME_LEN - tau;
      for (let n = 0; n < limit; n++) ac += x[n] * x[n + tau];
      const eHead = prefix[limit];
      const eTail = energyAll - prefix[tau];
      return ac / Math.sqrt(eHead * eTail + 1e-12);
    };
    const rm = bestTau > MIN_LAG ? rAt(bestTau - 1) : bestR;
    const rp = bestTau < MAX_LAG ? rAt(bestTau + 1) : bestR;
    const denom = rm - 2 * bestR + rp;
    let delta = 0;
    if (Math.abs(denom) > 1e-9) delta = 0.5 * (rm - rp) / denom;
    if (delta > 1) delta = 1;
    else if (delta < -1) delta = -1;
    const lag = bestTau + delta;
    raw[f] = sr / lag;
    voiced[f] = bestR > VOICED_CORR ? 1 : 0;
    corrBest[f] = bestR;
  }

  // 3-tap binomial smoothing (edges copied). Identical in every path.
  const contour = new Float64Array(F);
  for (let f = 0; f < F; f++) {
    const a = raw[Math.max(0, f - 1)];
    const b = raw[f];
    const c = raw[Math.min(F - 1, f + 1)];
    contour[f] = 0.25 * a + 0.5 * b + 0.25 * c;
  }

  let peakFrame = 0;
  let peakHz = contour[0];
  for (let f = 1; f < F; f++) {
    if (contour[f] > peakHz) {
      peakHz = contour[f];
      peakFrame = f;
    }
  }

  return {
    frameCount: F,
    contourHz: Array.from(contour, (v) => Math.round(v * 100) / 100),
    rawHz: Array.from(raw),
    voiced: Array.from(voiced),
    corr: Array.from(corrBest, (v) => Math.round(v * 1e4) / 1e4),
    peakFrame,
    peakHz: Math.round(peakHz * 100) / 100,
    peakTimeMs: frameCenterMs(peakFrame),
  };
}

export function regressionSlope(y) {
  const n = y.length;
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < n; i++) {
    sx += i;
    sy += y[i];
  }
  const mx = sx / n;
  const my = sy / n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    const dx = i - mx;
    num += dx * (y[i] - my);
    den += dx * dx;
  }
  return den === 0 ? 0 : num / den; // Hz per frame
}

// Rule-based curve reading used as the independent 调型 reference.
export function readShape(contourHz, peakFrame) {
  const c = contourHz;
  const F = c.length;
  const k = Math.max(1, Math.floor(F / 6));
  let first = 0;
  let last = 0;
  for (let i = 0; i < k; i++) first += c[i];
  for (let i = F - k; i < F; i++) last += c[i];
  first /= k;
  last /= k;
  const mean = c.reduce((a, b) => a + b, 0) / F;
  const slope = regressionSlope(c);
  const endpointDelta = (last - first) / mean;
  const slopeNorm = slope / mean;
  // Rising: endpoint clearly higher; falling: clearly lower.
  const rising = endpointDelta > 0.06 && slopeNorm > 0;
  return {
    shape: rising ? 'rising' : 'falling',
    endpointDelta: Math.round(endpointDelta * 1e4) / 1e4,
    slopeHzPerFrame: Math.round(slope * 1000) / 1000,
    peakFrame: peakFrame ?? 0,
  };
}

export const FEATURE_DIM = 13;

// Fixed contour feature vector. Index 0 is the bias term.
export function contourFeatures(contourHz, peakFrame) {
  const c = contourHz;
  const F = c.length;
  const mean = c.reduce((a, b) => a + b, 0) / F || 1;
  const x = new Array(FEATURE_DIM).fill(0);
  x[0] = 1;
  const anchorFracs = [0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1];
  for (let a = 0; a < anchorFracs.length; a++) {
    const idx = Math.round(anchorFracs[a] * (F - 1));
    x[1 + a] = c[idx] / mean;
  }
  x[10] = peakFrame / (F - 1);
  x[11] = regressionSlope(c) / mean;
  let curv = 0;
  for (let i = 1; i < F - 1; i++) curv += c[i - 1] - 2 * c[i] + c[i + 1];
  x[12] = curv / (F - 2) / mean;
  return x.map((v) => Math.round(v * 1e9) / 1e9);
}

// Full analysis of one decoded clip.
export function analyzeSamples(samples, sampleRate = SR) {
  const contour = extractContour(samples, sampleRate);
  const shape = readShape(contour.contourHz, contour.peakFrame);
  const x = contourFeatures(contour.contourHz, contour.peakFrame);
  return { ...contour, ...shape, features: x };
}
