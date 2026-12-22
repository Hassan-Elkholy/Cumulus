/**
 * Trick sounds, synthesized with WebAudio (no files): a whoosh for a spin, a boing for
 * a bounce, chimes for sparkle… They go straight into the persona's microphone, so
 * the call hears them with the trick. Quiet and short on purpose.
 */

type Voice = (ctx: AudioContext, out: AudioNode, at: number) => void;

const GAIN = 0.18;

function env(ctx: AudioContext, out: AudioNode, at: number, dur: number, peak = GAIN): GainNode {
  const g = ctx.createGain();
  g.gain.setValueAtTime(0.0001, at);
  g.gain.exponentialRampToValueAtTime(peak, at + Math.min(0.05, dur / 4));
  g.gain.exponentialRampToValueAtTime(0.0001, at + dur);
  g.connect(out);
  return g;
}

function tone(
  ctx: AudioContext,
  out: AudioNode,
  at: number,
  dur: number,
  from: number,
  to: number,
  type: OscillatorType = "sine",
  peak = GAIN,
): void {
  const o = ctx.createOscillator();
  o.type = type;
  o.frequency.setValueAtTime(from, at);
  o.frequency.exponentialRampToValueAtTime(Math.max(20, to), at + dur);
  o.connect(env(ctx, out, at, dur, peak));
  o.start(at);
  o.stop(at + dur + 0.02);
}

function noise(
  ctx: AudioContext,
  out: AudioNode,
  at: number,
  dur: number,
  from: number,
  to: number,
  peak = GAIN,
): void {
  const len = Math.ceil(ctx.sampleRate * dur);
  const buf = ctx.createBuffer(1, len, ctx.sampleRate);
  const data = buf.getChannelData(0);
  for (let i = 0; i < len; i++) data[i] = Math.random() * 2 - 1;
  const src = ctx.createBufferSource();
  src.buffer = buf;
  const f = ctx.createBiquadFilter();
  f.type = "bandpass";
  f.Q.value = 1.2;
  f.frequency.setValueAtTime(from, at);
  f.frequency.exponentialRampToValueAtTime(to, at + dur);
  src.connect(f);
  f.connect(env(ctx, out, at, dur, peak));
  src.start(at);
}

const chimes =
  (notes: number[], step: number): Voice =>
  (ctx, out, at) => {
    for (const [i, n] of notes.entries()) {
      tone(ctx, out, at + i * step, 0.35, n, n, "sine", GAIN * 0.7);
    }
  };

export const TRICK_SOUNDS: Readonly<Record<string, Voice>> = {
  twirl: (ctx, out, at) => noise(ctx, out, at, 0.6, 400, 2400),
  bounce: (ctx, out, at) => tone(ctx, out, at, 0.35, 520, 180, "sine"),
  wiggle: (ctx, out, at) => {
    for (let i = 0; i < 3; i++)
      tone(ctx, out, at + i * 0.12, 0.1, 440, 520, "triangle", GAIN * 0.6);
  },
  puff: (ctx, out, at) => noise(ctx, out, at, 0.3, 900, 300, GAIN * 0.8),
  sparkle: chimes([1568, 2093, 2637, 3136], 0.07),
  rainbow: chimes([523, 659, 784, 1047, 1319], 0.1),
  zap: (ctx, out, at) => {
    tone(ctx, out, at, 0.18, 1800, 120, "sawtooth", GAIN * 0.6);
    noise(ctx, out, at, 0.15, 3000, 800, GAIN * 0.5);
  },
  rain: (ctx, out, at) => noise(ctx, out, at, 1.2, 2500, 2000, GAIN * 0.35),
  peek: (ctx, out, at) => tone(ctx, out, at, 0.18, 600, 900, "sine", GAIN * 0.7),
  wave: (ctx, out, at) => tone(ctx, out, at, 0.25, 700, 1000, "triangle", GAIN * 0.5),
  evil: (ctx, out, at) => {
    tone(ctx, out, at, 1.4, 90, 45, "sawtooth", GAIN * 0.5);
    noise(ctx, out, at, 1.4, 200, 80, GAIN * 0.4);
  },
};

/** Plays a trick's sound once per new trick (by sequence number). */
export class TrickSounds {
  private lastSeq = -1;

  constructor(
    private readonly ctx: AudioContext,
    private readonly out: AudioNode,
  ) {}

  onSnapshot(trick: string | null, seq: number): void {
    if (seq === this.lastSeq) return;
    const first = this.lastSeq === -1;
    this.lastSeq = seq;
    if (first || !trick) return; // the first snapshot only sets where we are
    const voice = TRICK_SOUNDS[trick];
    if (voice) voice(this.ctx, this.out, this.ctx.currentTime + 0.02);
  }
}
