// Pool of exactly three worker threads ("三席"). Each seat handles one
// mixed shard at a time; the main thread reduces partial gradients in a
// fixed seat order.

import { Worker } from 'node:worker_threads';

export class SeatPool {
  constructor(size = 3) {
    this.size = size;
    this.workers = [];
    this.waiters = new Array(size).fill(null);
  }

  async start(workerUrl) {
    for (let seat = 0; seat < this.size; seat++) {
      const worker = new Worker(workerUrl, { type: 'module' });
      worker.on('message', (msg) => {
        const waiter = this.waiters[seat];
        this.waiters[seat] = null;
        if (waiter) waiter(msg);
      });
      worker.on('error', (err) => {
        const waiter = this.waiters[seat];
        this.waiters[seat] = null;
        if (waiter) waiter({ ok: false, error: String(err && err.stack || err) });
      });
      worker.on('exit', (code) => {
        if (code !== 0) {
          const waiter = this.waiters[seat];
          this.waiters[seat] = null;
          if (waiter) waiter({ ok: false, error: `seat ${seat} exited code ${code}` });
        }
      });
      this.workers.push(worker);
    }
  }

  call(seat, message) {
    return new Promise((resolve, reject) => {
      if (this.waiters[seat]) reject(new Error(`seat ${seat} busy`));
      this.waiters[seat] = (msg) => {
        if (msg && msg.ok === false) reject(new Error(msg.error || 'seat failure'));
        else resolve(msg);
      };
      this.workers[seat].postMessage(message);
    });
  }

  async terminate() {
    await Promise.all(this.workers.map((w) => w.terminate()));
    this.workers = [];
  }
}
