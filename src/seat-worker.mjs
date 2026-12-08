// One "seat" of the three-seat mixed-batch lane, running in a worker thread.
//   census: decode + curve analysis of a mixed shard of recordings
//   grad:   local gradient sum for one equal update at given weights
// The DSP/model code is the exact same module used by the single lane.

import { parentPort } from 'node:worker_threads';
import fs from 'node:fs';
import { decodeWav } from './wav.mjs';
import { analyzeSamples } from './dsp.mjs';
import { standardize, clipGradient } from './model.mjs';

function analyzeItem(item) {
  const buf = fs.readFileSync(item.wavPath);
  const wav = decodeWav(buf);
  const a = analyzeSamples(wav.samples, wav.sampleRate);
  return {
    id: item.id,
    origNo: item.origNo,
    split: item.split,
    label: item.label,
    tone: item.tone,
    contourHz: a.contourHz,
    peakFrame: a.peakFrame,
    peakHz: a.peakHz,
    peakTimeMs: a.peakTimeMs,
    shape: a.shape,
    endpointDelta: a.endpointDelta,
    slopeHzPerFrame: a.slopeHzPerFrame,
    features: a.features,
  };
}

parentPort.on('message', (msg) => {
  try {
    if (msg.type === 'census') {
      const clips = msg.items.map(analyzeItem);
      parentPort.postMessage({ ok: true, type: 'census', seat: msg.seat, count: clips.length, clips });
      return;
    }
    if (msg.type === 'grad') {
      const { items, weights, stats } = msg;
      const grad = new Array(weights.length).fill(0);
      let lossSum = 0;
      for (const item of items) {
        const z = standardize(item.features, stats);
        const { g, loss } = clipGradient(weights, z, item.label);
        for (let j = 0; j < grad.length; j++) grad[j] += g[j];
        lossSum += loss;
      }
      parentPort.postMessage({
        ok: true,
        type: 'grad',
        update: msg.update,
        seat: msg.seat,
        count: items.length,
        grad,
        lossSum,
      });
      return;
    }
    parentPort.postMessage({ ok: false, error: `unknown message type ${msg.type}` });
  } catch (err) {
    parentPort.postMessage({ ok: false, error: String((err && err.stack) || err) });
  }
});
