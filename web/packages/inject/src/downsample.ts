/**
 * 48 kHz float → 16 kHz PCM16 with a proper anti-alias low-pass.
 *
 * A windowed-sinc FIR (cutoff 7 kHz) followed by decimation by 3. The same
 * code runs inside the AudioWorklet (via `WORKLET_SOURCE`) and in unit tests.
 */

export const IN_RATE = 48_000;
export const OUT_RATE = 16_000;
const FACTOR = IN_RATE / OUT_RATE; // 3
const TAPS = 31;

export function designLowpass(cutoffHz: number, sampleRate: number, taps: number): Float32Array {
  const h = new Float32Array(taps);
  const fc = cutoffHz / sampleRate;
  const mid = (taps - 1) / 2;
  let sum = 0;
  for (let i = 0; i < taps; i++) {
    const n = i - mid;
    const sinc = n === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * n) / (Math.PI * n);
    const blackman =
      0.42 -
      0.5 * Math.cos((2 * Math.PI * i) / (taps - 1)) +
      0.08 * Math.cos((4 * Math.PI * i) / (taps - 1));
    h[i] = sinc * blackman;
    sum += h[i] ?? 0;
  }
  for (let i = 0; i < taps; i++) h[i] = (h[i] ?? 0) / sum;
  return h;
}

/** Stateful decimator: feed arbitrary-length blocks, get PCM16 at 16 kHz. */
export class Downsampler {
  private readonly h = designLowpass(7000, IN_RATE, TAPS);
  private readonly history = new Float32Array(TAPS);
  private pos = 0; // ring index
  private phase = 0; // samples until next output

  process(input: Float32Array): Int16Array {
    const out = new Int16Array(Math.ceil((input.length + FACTOR) / FACTOR));
    let n = 0;
    for (let i = 0; i < input.length; i++) {
      this.history[this.pos] = input[i] ?? 0;
      this.pos = (this.pos + 1) % TAPS;
      if (this.phase === 0) {
        let acc = 0;
        for (let k = 0; k < TAPS; k++) {
          acc += (this.h[k] ?? 0) * (this.history[(this.pos + k) % TAPS] ?? 0);
        }
        const s = Math.max(-1, Math.min(1, acc));
        out[n++] = s < 0 ? s * 0x8000 : s * 0x7fff;
        this.phase = FACTOR - 1;
      } else {
        this.phase -= 1;
      }
    }
    return out.subarray(0, n);
  }
}

/** Plain-JS twin of `designLowpass` (kept literal so minification cannot rename it). */
export const WORKLET_LOWPASS_JS = `
function designLowpass(cutoffHz, sampleRate, taps) {
  const h = new Float32Array(taps);
  const fc = cutoffHz / sampleRate;
  const mid = (taps - 1) / 2;
  let sum = 0;
  for (let i = 0; i < taps; i++) {
    const n = i - mid;
    const sinc = n === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * n) / (Math.PI * n);
    const blackman = 0.42 - 0.5 * Math.cos((2 * Math.PI * i) / (taps - 1)) + 0.08 * Math.cos((4 * Math.PI * i) / (taps - 1));
    h[i] = sinc * blackman;
    sum += h[i];
  }
  for (let i = 0; i < taps; i++) h[i] = h[i] / sum;
  return h;
}`;

/**
 * AudioWorklet module source. Self-contained (no imports): it re-implements the
 * Downsampler above and posts ~100 ms PCM16 frames to the main thread.
 */
export const WORKLET_SOURCE = `
const TAPS = ${TAPS};
const FACTOR = ${FACTOR};
const FRAME = 1600; // 100 ms at 16 kHz
${WORKLET_LOWPASS_JS}
class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.h = designLowpass(7000, ${IN_RATE}, TAPS);
    this.hist = new Float32Array(TAPS);
    this.pos = 0;
    this.phase = 0;
    this.buf = new Int16Array(FRAME);
    this.n = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      this.hist[this.pos] = ch[i];
      this.pos = (this.pos + 1) % TAPS;
      if (this.phase === 0) {
        let acc = 0;
        for (let k = 0; k < TAPS; k++) acc += this.h[k] * this.hist[(this.pos + k) % TAPS];
        const s = Math.max(-1, Math.min(1, acc));
        this.buf[this.n++] = s < 0 ? s * 0x8000 : s * 0x7fff;
        if (this.n === FRAME) {
          this.port.postMessage(this.buf.buffer, [this.buf.buffer]);
          this.buf = new Int16Array(FRAME);
          this.n = 0;
        }
        this.phase = FACTOR - 1;
      } else {
        this.phase -= 1;
      }
    }
    return true;
  }
}
registerProcessor("cumulus-capture", CaptureProcessor);
`;
