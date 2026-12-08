// Deterministic PRNG and small helpers. All training-state randomness comes
// from fixed seeds so that repeated runs produce bit-identical artifacts.

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function hashString(str) {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

export function fingerprintNumbers(values) {
  // Stable non-cryptographic fingerprint of a numeric vector.
  let h = 0x811c9dc5;
  for (let i = 0; i < values.length; i++) {
    const v = Math.round(values[i] * 1e12);
    h ^= v & 0xffffffff;
    h = Math.imul(h, 0x01000193);
    h ^= (v >>> 32) & 0xffffffff;
    h = Math.imul(h, 0x01000193);
  }
  return 'fp_' + (h >>> 0).toString(16).padStart(8, '0');
}

export function shuffleInPlace(arr, rnd) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rnd() * (i + 1));
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
  return arr;
}

export function chunkEqual(arr, parts) {
  // Split into `parts` contiguous chunks whose sizes differ by at most one.
  const out = [];
  const base = Math.floor(arr.length / parts);
  const rem = arr.length % parts;
  let pos = 0;
  for (let p = 0; p < parts; p++) {
    const size = base + (p < rem ? 1 : 0);
    out.push(arr.slice(pos, pos + size));
    pos += size;
  }
  return out;
}
