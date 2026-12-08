// Whole-episode subtitle handoff benchmark, meant to be launched pinned to
// four CPU cores by the acceptance script:
//   taskset -c 0,1,2,3 node tools/subtitle-batch.mjs
//
// Decodes all 90 episode clips on four worker seats, builds the batch handoff
// for every ambiguity case and writes the measured time to
// artifacts/subtitle-batch.json.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { execSync } from 'node:child_process';

import { loadManifest } from '../src/train.mjs';
import {
  buildEpisode,
  initialSubtitleState,
  buildBatchHandoffs,
  analyzeEpisodePeaks,
  CASE_COUNT,
  SUBTITLE_WORKER_COUNT,
  BATCH_LIMIT_MS,
} from '../src/subtitle.mjs';
import { ARTIFACT_DIR } from './verify.mjs';

export async function runBatchBenchmark() {
  const episode = buildEpisode(loadManifest());
  const state = initialSubtitleState(episode);
  const t0 = performance.now();
  const { peaks } = await analyzeEpisodePeaks(episode);
  const handoffs = buildBatchHandoffs({ episode, state, peaks });
  const batchMs = performance.now() - t0;
  return {
    episodeId: episode.episodeId,
    cases: handoffs.length,
    expectedCases: CASE_COUNT,
    workerCount: SUBTITLE_WORKER_COUNT,
    batchMs: Math.round(batchMs * 100) / 100,
    limitMs: BATCH_LIMIT_MS,
    allPending: handoffs.every((h) => h.status === 'pending'),
    uniqueContentKeys: new Set(handoffs.map((h) => h.contentKey)).size,
    cores: readCores(),
    generatedAt: new Date().toISOString(),
  };
}

function readCores() {
  try {
    return execSync(`taskset -pc ${process.pid}`, { encoding: 'utf8' }).trim();
  } catch {
    return null;
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  runBatchBenchmark()
    .then((result) => {
      fs.mkdirSync(ARTIFACT_DIR, { recursive: true });
      const file = path.join(ARTIFACT_DIR, 'subtitle-batch.json');
      fs.writeFileSync(file, JSON.stringify(result, null, 1));
      console.log(`[subtitle] ${result.cases} cases on ${result.workerCount} seats in ${result.batchMs} ms (limit ${result.limitMs} ms) -> ${file}`);
      if (!(result.cases === result.expectedCases && result.allPending && result.batchMs <= result.limitMs)) {
        process.exit(1);
      }
    })
    .catch((err) => {
      console.error(err);
      process.exit(1);
    });
}
