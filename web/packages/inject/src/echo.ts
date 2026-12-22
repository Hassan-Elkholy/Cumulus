/**
 * Self-echo detection: is this "remote" stream actually our own voice coming back?
 *
 * Some pages route our microphone back to us (mic tests, recording previews,
 * loopback test harnesses). If we transcribed that, the persona would hear
 * itself and interrupt itself. While our voice plays, we compare a remote
 * stream's loudness envelope with our own output envelope (allowing a few
 * frames of network delay). A stream that tracks it closely is our echo.
 *
 * The verdict lasts only while we speak. In a real call, a person whose speakers
 * leak our voice into their microphone looks exactly like an echo, and must be
 * heard again the moment we stop.
 */

export const FRAME_MS = 100;
const WINDOW = 12; // frames compared (1.2 s)
const MAX_LAG = 4; // frames of delay tolerated (400 ms)
const MIN_ACTIVE_FRAMES = 5; // need this much of our own speech in the window (speech has pauses)
const OWN_ACTIVE_RMS = 0.01;
const ECHO_CORRELATION = 0.85;
const CONFIRMATIONS = 2;

export function rmsOf(samples: ArrayLike<number>, scale = 1): number {
  let sum = 0;
  for (let i = 0; i < samples.length; i++) {
    const v = (samples[i] ?? 0) * scale;
    sum += v * v;
  }
  return samples.length ? Math.sqrt(sum / samples.length) : 0;
}

export function pearson(a: readonly number[], b: readonly number[]): number {
  const n = Math.min(a.length, b.length);
  if (n < 3) return 0;
  let ma = 0;
  let mb = 0;
  for (let i = 0; i < n; i++) {
    ma += a[i] ?? 0;
    mb += b[i] ?? 0;
  }
  ma /= n;
  mb /= n;
  let num = 0;
  let da = 0;
  let db = 0;
  for (let i = 0; i < n; i++) {
    const x = (a[i] ?? 0) - ma;
    const y = (b[i] ?? 0) - mb;
    num += x * y;
    da += x * x;
    db += y * y;
  }
  return da > 0 && db > 0 ? num / Math.sqrt(da * db) : 0;
}

/** Tracks our own output and judges remote streams against it. */
export class EchoDetector {
  private own: number[] = [];
  private streams = new Map<string, { env: number[]; hits: number; echo: boolean }>();

  /** Call every FRAME_MS with the RMS of what we are playing. */
  pushOwn(rms: number): void {
    this.own.push(rms);
    if (this.own.length > WINDOW + MAX_LAG) this.own.shift();
  }

  /** Call for each FRAME_MS frame of a remote stream. True while it carries our own voice. */
  pushRemote(stream: string, rms: number): boolean {
    let s = this.streams.get(stream);
    if (!s) {
      s = { env: [], hits: 0, echo: false };
      this.streams.set(stream, s);
    }
    s.env.push(rms);
    if (s.env.length > WINDOW) s.env.shift();
    const recentOwn = this.own.slice(-WINDOW);
    const speaking = recentOwn.filter((v) => v > OWN_ACTIVE_RMS).length >= MIN_ACTIVE_FRAMES;
    if (!speaking || s.env.length < WINDOW || this.own.length < WINDOW) {
      s.hits = 0;
      s.echo = false; // we are quiet: whatever this stream carries is not us
      return false;
    }
    let best = -1;
    for (let lag = 0; lag <= MAX_LAG; lag++) {
      const end = this.own.length - lag;
      const ownSlice = this.own.slice(Math.max(0, end - WINDOW), end);
      if (ownSlice.length === WINDOW) best = Math.max(best, pearson(ownSlice, s.env));
    }
    s.hits = best >= ECHO_CORRELATION ? s.hits + 1 : 0;
    s.echo = s.hits >= CONFIRMATIONS;
    return s.echo;
  }

  forget(stream: string): void {
    this.streams.delete(stream);
  }
}
