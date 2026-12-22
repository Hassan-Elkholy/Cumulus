/**
 * Plays the persona's voice: PCM chunks scheduled back to back on a WebAudio
 * graph, with an exact "audible now" signal, instant flush, and pause/resume
 * (someone talked over it: hold the rest, then carry on from the same spot).
 * Shared by the meeting bridge (output = virtual microphone) and the local
 * client (output = speakers).
 */
import { decodePcm16, type SayMessage } from "@cumulus/protocol";

interface Scheduled {
  src: AudioBufferSourceNode;
  buffer: AudioBuffer;
  start: number; // context time the buffer's first sample plays (or would have)
}

/** Audio held while paused: a buffer and where in it to carry on. */
interface Held {
  buffer: AudioBuffer;
  offset: number;
}

export class VoicePlayer {
  private sources = new Set<Scheduled>();
  private held: Held[] = [];
  private paused = false;
  private nextStart = 0;
  private playing = false;
  private currentId: string | undefined;

  constructor(
    private readonly ctx: AudioContext,
    private readonly output: AudioNode,
    private readonly onPlaying: (playing: boolean, id: string | undefined) => void,
  ) {}

  say(msg: SayMessage): void {
    if (this.ctx.state === "suspended") void this.ctx.resume();
    const samples = decodePcm16(msg.pcm);
    if (samples.length > 0) {
      const buffer = this.ctx.createBuffer(1, samples.length, msg.rate);
      const ch = buffer.getChannelData(0);
      for (let i = 0; i < samples.length; i++) ch[i] = (samples[i] ?? 0) / 32768;
      this.currentId = msg.id;
      if (this.paused) this.held.push({ buffer, offset: 0 });
      else this.schedule(buffer, 0);
    } else if (msg.last && this.sources.size === 0 && !this.paused) {
      this.setPlaying(false);
    }
  }

  flush(): void {
    this.stopAll();
    this.held = [];
    this.paused = false;
    this.setPlaying(false);
  }

  /** Stop where we are; what was left (and anything that arrives) waits for resume. */
  pause(): void {
    if (this.paused) return;
    const now = this.ctx.currentTime;
    const left: Held[] = [];
    for (const s of [...this.sources].sort((a, b) => a.start - b.start)) {
      const offset = Math.max(0, now - s.start);
      if (offset < s.buffer.duration) left.push({ buffer: s.buffer, offset });
    }
    this.stopAll();
    this.held = [...left, ...this.held];
    this.paused = true;
    this.setPlaying(false);
  }

  resume(): void {
    if (!this.paused) return;
    this.paused = false;
    const held = this.held;
    this.held = [];
    for (const h of held) this.schedule(h.buffer, h.offset);
  }

  private schedule(buffer: AudioBuffer, offset: number): void {
    const src = this.ctx.createBufferSource();
    src.buffer = buffer;
    src.connect(this.output);
    const start = Math.max(this.ctx.currentTime + 0.03, this.nextStart);
    src.start(start, offset);
    const item: Scheduled = { src, buffer, start: start - offset };
    this.nextStart = start + buffer.duration - offset;
    this.sources.add(item);
    src.onended = () => {
      this.sources.delete(item);
      if (this.sources.size === 0 && !this.paused) this.setPlaying(false);
    };
    this.setPlaying(true);
  }

  private stopAll(): void {
    for (const s of this.sources) {
      s.src.onended = null;
      try {
        s.src.stop();
      } catch {
        // already stopped
      }
    }
    this.sources.clear();
    this.nextStart = 0;
  }

  private setPlaying(playing: boolean): void {
    if (playing === this.playing) return;
    this.playing = playing;
    this.onPlaying(playing, this.currentId);
  }
}
