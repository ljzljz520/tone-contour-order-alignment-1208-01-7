// End-to-end acceptance entry point.
//
//   bash scripts/run_acceptance.sh   # pins the process to 3 CPU cores
//   node tools/acceptance.mjs         # without pinning (metrics still recorded)
//
// Runs: corpus check -> full training (single + three-seat) -> reproducibility
// rerun -> all contract checks -> artifacts/verify-report.json

import { spawnSync, execSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { fileURLToPath, pathToFileURL } from 'node:url';

import { WORKSPACE, DATA_DIR, TRAIN_COUNT } from '../src/corpus.mjs';
import { generateCorpus } from '../src/corpus.mjs';
import { runVerification, writeReport, ARTIFACT_DIR } from './verify.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const NODE = process.execPath;

function runNode(args, label) {
  console.log(`\n=== ${label}: node ${args.join(' ')} ===`);
  const t0 = performance.now();
  const res = spawnSync(NODE, args, { cwd: WORKSPACE, stdio: 'inherit', env: process.env });
  const wallMs = Math.round(performance.now() - t0);
  if (res.status !== 0) {
    throw new Error(`${label} failed with exit code ${res.status}`);
  }
  console.log(`=== ${label} finished in ${wallMs} ms ===`);
  return wallMs;
}

function runNodeWithCpus(args, label, cpus) {
  const hasTaskset = (() => {
    try { execSync('command -v taskset', { stdio: 'ignore' }); return true; } catch { return false; }
  })();
  if (!hasTaskset) return runNode(args, label);
  console.log(`\n=== ${label}: taskset -c ${cpus} node ${args.join(' ')} ===`);
  const t0 = performance.now();
  const res = spawnSync('taskset', ['-c', cpus, NODE, ...args], { cwd: WORKSPACE, stdio: 'inherit', env: process.env });
  const wallMs = Math.round(performance.now() - t0);
  if (res.status !== 0) {
    throw new Error(`${label} failed with exit code ${res.status}`);
  }
  console.log(`=== ${label} finished in ${wallMs} ms ===`);
  return wallMs;
}

function readAffinity() {
  try {
    const out = execSync(`taskset -pc ${process.pid}`, { encoding: 'utf8' }).trim();
    const m = out.match(/affinity list:\s*(.+)$/);
    return m ? m[1].trim() : out;
  } catch {
    return null;
  }
}

async function main() {
  const startedAt = Date.now();
  const affinity = readAffinity();
  console.log(`[accept] workspace=${WORKSPACE}`);
  console.log(`[accept] CPU affinity of acceptance process: ${affinity || 'taskset unavailable'}`);

  // 1. Corpus (deterministic; generated once and shipped under data/).
  const manifestFile = path.join(DATA_DIR, 'manifest.json');
  if (!fs.existsSync(manifestFile)) {
    console.log('[accept] manifest missing -> generating corpus');
    generateCorpus({ force: false });
  } else {
    const m = JSON.parse(fs.readFileSync(manifestFile, 'utf8'));
    console.log(`[accept] corpus present: ${m.trainCount} train + ${m.heldCount} held`);
  }

  // 2. Fresh full training: single lane + three-seat mixed batch.
  const trainWallMs = runNode([path.join('src', 'train.mjs'), '--mode', 'all'], 'train both lanes');

  // 3. Fixed-state reproducibility rerun of the single lane into repro/.
  const reproWallMs = runNode(
    [path.join('src', 'train.mjs'), '--mode', 'single', '--out', path.join('artifacts', 'repro')],
    'reproducibility rerun (single)',
  );

  // 3b. Whole-episode subtitle handoff benchmark pinned to four cores.
  const subtitleWallMs = runNodeWithCpus([path.join('tools', 'subtitle-batch.mjs')], 'subtitle batch on 4 cores', '0,1,2,3');

  // 4. Annotate timing with the actual core pinning for the performance check.
  const timingFile = path.join(ARTIFACT_DIR, 'timing.json');
  let timing = null;
  if (fs.existsSync(timingFile)) {
    timing = JSON.parse(fs.readFileSync(timingFile, 'utf8'));
    timing.affinity = affinity;
    timing.pinnedCores = affinity && /^\d+(-\d+)?(,\d+(-\d+)*)*$/.test(affinity)
      ? affinity.split(',').flatMap((part) => {
          const [a, b] = part.split('-').map(Number);
          return Number.isFinite(b) ? Array.from({ length: b - a + 1 }, (_, i) => a + i) : [a];
        }).length
      : null;
    timing.acceptanceTrainAllWallMs = trainWallMs;
    timing.reproWallMs = reproWallMs;
    timing.acceptanceElapsedMs = Date.now() - startedAt;
    fs.writeFileSync(timingFile, JSON.stringify(timing, null, 1));
  }

  // 5. Contract verification.
  const report = await runVerification();
  report.environment = {
    affinity,
    pinnedCores: timing?.pinnedCores ?? null,
    trainAllWallMs: trainWallMs,
    reproWallMs,
    subtitleBenchWallMs: subtitleWallMs,
    acceptanceElapsedMs: Date.now() - startedAt,
    hostCpus: os.cpus().length,
  };
  const reportFile = writeReport(report);

  console.log('\n---------------- ACCEPTANCE SUMMARY ----------------');
  for (const c of report.checks) {
    console.log(`${c.pass ? 'PASS' : 'FAIL'}  ${c.id.padEnd(16)} ${c.title}`);
  }
  console.log('-----------------------------------------------------');
  console.log(report.ok ? `ACCEPTANCE PASSED — report: ${reportFile}` : `ACCEPTANCE FAILED — report: ${reportFile}`);
  process.exit(report.ok ? 0 : 1);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main();
}
