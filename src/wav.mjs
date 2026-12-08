// Minimal PCM WAV reader/writer (stdlib only). The corpus is 16 kHz mono
// 16-bit; the browser recorder also submits 16 kHz mono 16-bit WAV.

export function encodeWavPcm16(samples, sampleRate) {
  const n = samples.length;
  const buffer = Buffer.alloc(44 + n * 2);
  buffer.write('RIFF', 0, 'ascii');
  buffer.writeUInt32LE(36 + n * 2, 4);
  buffer.write('WAVE', 8, 'ascii');
  buffer.write('fmt ', 12, 'ascii');
  buffer.writeUInt32LE(16, 16); // PCM chunk size
  buffer.writeUInt16LE(1, 20); // audio format = PCM
  buffer.writeUInt16LE(1, 22); // mono
  buffer.writeUInt32LE(sampleRate, 24);
  buffer.writeUInt32LE(sampleRate * 2, 28); // byte rate
  buffer.writeUInt16LE(2, 32); // block align
  buffer.writeUInt16LE(16, 34); // bits per sample
  buffer.write('data', 36, 'ascii');
  buffer.writeUInt32LE(n * 2, 40);
  for (let i = 0; i < n; i++) {
    let s = samples[i];
    if (s > 1) s = 1;
    else if (s < -1) s = -1;
    buffer.writeInt16LE(Math.round(s * 32767), 44 + i * 2);
  }
  return buffer;
}

export function decodeWav(input) {
  const buf = Buffer.isBuffer(input) ? input : Buffer.from(input);
  if (buf.length < 44 || buf.toString('ascii', 0, 4) !== 'RIFF' || buf.toString('ascii', 8, 12) !== 'WAVE') {
    throw new Error('not a WAV file');
  }
  let off = 12;
  let fmt = null;
  let dataOff = -1;
  let dataLen = 0;
  while (off + 8 <= buf.length) {
    const id = buf.toString('ascii', off, off + 4);
    const size = buf.readUInt32LE(off + 4);
    const p = off + 8;
    if (id === 'fmt ' && p + 16 <= buf.length) {
      fmt = {
        audioFormat: buf.readUInt16LE(p),
        channels: buf.readUInt16LE(p + 2),
        sampleRate: buf.readUInt32LE(p + 4),
        bitsPerSample: buf.readUInt16LE(p + 14),
      };
    } else if (id === 'data') {
      dataOff = p;
      dataLen = Math.min(size, buf.length - p);
      break;
    }
    off = p + size + (size & 1);
  }
  if (!fmt || dataOff < 0) throw new Error('WAV missing fmt/data chunk');

  const frames = Math.floor(dataLen / (fmt.bitsPerSample / 8));
  const samples = new Float64Array(Math.floor(frames / fmt.channels));
  const bytesPerSample = fmt.bitsPerSample / 8;
  let si = 0;
  for (let i = 0; i + bytesPerSample <= dataLen && si < samples.length; i += bytesPerSample * fmt.channels) {
    let v = 0;
    if (fmt.audioFormat === 1 && fmt.bitsPerSample === 16) {
      v = buf.readInt16LE(dataOff + i) / 32768;
    } else if (fmt.audioFormat === 1 && fmt.bitsPerSample === 8) {
      v = (buf.readUInt8(dataOff + i) - 128) / 128;
    } else if (fmt.audioFormat === 3 && fmt.bitsPerSample === 32) {
      v = buf.readFloatLE(dataOff + i);
    } else if (fmt.audioFormat === 1 && fmt.bitsPerSample === 32) {
      v = buf.readInt32LE(dataOff + i) / 2147483648;
    } else {
      throw new Error(`unsupported WAV format ${fmt.audioFormat}/${fmt.bitsPerSample}`);
    }
    samples[si++] = v;
  }
  return { sampleRate: fmt.sampleRate, samples, channels: fmt.channels };
}
