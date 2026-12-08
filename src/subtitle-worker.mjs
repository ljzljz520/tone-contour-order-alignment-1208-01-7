// One seat of the 4-worker subtitle batch census. Decodes a shard of episode
// clips and returns the peak frame used for the effective cut point. The DSP
// is the exact same module as the curve/single-lane paths.

import { parentPort } from 'node:worker_threads';
import fs from 'node:fs';
import { decodeWav } from './wav.mjs';
import { analyzeSamples } from './dsp.mjs';

parentPort.on('message', (msg) => {
  try {
    if (msg.type === 'peaks') {
      const clips = msg.items.map((item) => {
        const wav = decodeWav(fs.readFileSync(item.wavPath));
        const a = analyzeSamples(wav.samples, wav.sampleRate);
        return { lineId: item.lineId, peakFrame: a.peakFrame, peakHz: a.peakHz, contourHz: a.contourHz };
      });
      parentPort.postMessage({ ok: true, type: 'peaks', seat: msg.seat, count: clips.length, clips });
      return;
    }
    parentPort.postMessage({ ok: false, error: `unknown message type ${msg.type}` });
  } catch (err) {
    parentPort.postMessage({ ok: false, error: String((err && err.stack) || err) });
  }
});
