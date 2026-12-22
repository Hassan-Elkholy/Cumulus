/**
 * In-page media bridge, injected before a meeting page's own scripts (ADR-0003).
 *
 * - Camera: the avatar, rendered to a canvas, exposed through `getUserMedia`.
 * - Microphone: the persona's voice, scheduled into a WebAudio destination.
 * - Hearing: every remote WebRTC audio track, downsampled to 16 kHz PCM16.
 * - Bridge: `window.__cumulusBridge(json)` (a Playwright binding) to the core;
 *   the core calls `window.__cumulus.receive(msg)`.
 *
 * Runs in hostile territory: it captures the browser APIs it needs at load,
 * never throws into the page, and exposes exactly one global (`__cumulus`).
 */
import { type Avatar, createAvatar, DEFAULT_PALETTE, PALETTES } from "@cumulus/avatar";
import {
  type CoreMessage,
  encodePcm16,
  type PageMessage,
  PROTOCOL_VERSION,
  parseCoreMessage,
  type SayMessage,
} from "@cumulus/protocol";
import { Downsampler, IN_RATE, WORKLET_SOURCE } from "./downsample";
import { EchoDetector, rmsOf } from "./echo";
import { VoicePlayer } from "./player";
import { TrickSounds } from "./sounds";

declare global {
  interface Window {
    __cumulus?: {
      receive(msg: unknown): void;
      cameraLive(): boolean;
      micLive(): boolean | null;
      version: number;
    };
    __cumulusBridge?: (json: string) => Promise<unknown>;
  }
}

// Camera size, frame rate and avatar palette come from the adapter's prelude
// (browser.video_* and the persona's palette in config). Read once, validated, and the global removed so the page can't see it.
const VIDEO = readVideoConfig();

function readVideoConfig(): { width: number; height: number; fps: number; palette: string } {
  const g = globalThis as unknown as Record<string, unknown>;
  const raw = g.__cumulusVideo;
  try {
    delete g.__cumulusVideo;
  } catch {
    // non-configurable: leave it
  }
  const v = (typeof raw === "object" && raw !== null ? raw : {}) as Record<string, unknown>;
  const pick = (x: unknown, min: number, max: number, fallback: number): number =>
    typeof x === "number" && Number.isInteger(x) && x >= min && x <= max ? x : fallback;
  return {
    width: pick(v.width, 160, 1920, 640),
    height: pick(v.height, 120, 1080, 480),
    fps: pick(v.fps, 5, 60, 24),
    palette:
      typeof v.palette === "string" && Object.hasOwn(PALETTES, v.palette)
        ? v.palette
        : DEFAULT_PALETTE,
  };
}
const MAX_REMOTE_TRACKS = 16;

// Capture originals before the page can patch them.
const W = window;
const md = navigator.mediaDevices as MediaDevices | undefined; // undefined on insecure origins
const origGetUserMedia = md?.getUserMedia?.bind(md);
const origEnumerate = md?.enumerateDevices?.bind(md);
const OrigPC = W.RTCPeerConnection as typeof RTCPeerConnection | undefined;
const OrigAudioContext = W.AudioContext;
const OrigMediaStream = W.MediaStream;
const raf = W.requestAnimationFrame.bind(W);
const now = (): number => W.performance.now();

function send(msg: PageMessage): void {
  try {
    void W.__cumulusBridge?.(JSON.stringify(msg))?.catch(() => undefined);
  } catch {
    // The binding may be missing (e.g. the studio); the page must never notice.
  }
}

function report(where: string, err: unknown): void {
  const message = err instanceof Error ? `${err.name}: ${err.message}` : String(err);
  send({ t: "error", where: where.slice(0, 64), message: message.slice(0, 500) });
}

function guard<A extends unknown[], R>(
  where: string,
  fn: (...a: A) => R,
  fallback: R,
): (...a: A) => R {
  return (...a: A) => {
    try {
      return fn(...a);
    } catch (err) {
      report(where, err);
      return fallback;
    }
  };
}

// -- media engine (created lazily on first device request) ----------------------

class Engine {
  readonly ctx: AudioContext;
  private readonly sounds: TrickSounds;
  readonly mic: MediaStreamAudioDestinationNode;
  private readonly analyser: AnalyserNode;
  private readonly level = new Float32Array(1024);
  readonly canvas: HTMLCanvasElement;
  readonly video: MediaStream;
  private readonly avatar: Avatar;
  private readonly player: VoicePlayer;
  private workletReady: Promise<boolean>;
  private captures = new Map<string, () => void>();
  private frameInterval = 1000 / VIDEO.fps;
  private lastFrame = 0;
  private stats = { frames: 0, cost: 0, since: now() };
  private readonly echo = new EchoDetector();

  constructor() {
    this.ctx = new OrigAudioContext({ sampleRate: IN_RATE, latencyHint: "interactive" });
    this.mic = this.ctx.createMediaStreamDestination();
    this.sounds = new TrickSounds(this.ctx, this.mic);
    this.analyser = this.ctx.createAnalyser();
    this.analyser.fftSize = 1024;
    this.analyser.connect(this.mic);
    this.player = new VoicePlayer(this.ctx, this.analyser, (playing, id) => {
      this.avatar.setPlaying(playing);
      send(id === undefined ? { t: "playback", playing } : { t: "playback", playing, id });
    });
    this.workletReady = this.loadWorklet();

    this.canvas = document.createElement("canvas");
    this.canvas.width = VIDEO.width;
    this.canvas.height = VIDEO.height;
    this.avatar = createAvatar(this.canvas, { ...VIDEO, quality: "low" });
    this.video = this.canvas.captureStream(VIDEO.fps);
    raf(this.frame);
    // Our own voice goes through the same capture path as remote streams, so both
    // loudness envelopes are 100 ms averages on the same grid (echo detection
    // compares them; sampling them differently made it unreliable).
    void this.tap(this.analyser, (pcm) => this.echo.pushOwn(rmsOf(pcm, 1 / 32768))).catch(
      (err: unknown) => report("echo-own", err),
    );
  }

  private async loadWorklet(): Promise<boolean> {
    try {
      const url = URL.createObjectURL(new Blob([WORKLET_SOURCE], { type: "text/javascript" }));
      await this.ctx.audioWorklet.addModule(url);
      URL.revokeObjectURL(url);
      return true;
    } catch (err) {
      report("worklet", err); // e.g. a page CSP blocking blob: modules
      return false;
    }
  }

  private readonly frame = (t: number): void => {
    raf(this.frame);
    if (t - this.lastFrame < this.frameInterval - 1) return;
    // Accumulate instead of snapping to `t`: on a 60 Hz rAF, snapping turns a 24 fps
    // target into 20 fps (every third tick); accumulating alternates 2 and 3 ticks.
    this.lastFrame = Math.max(this.lastFrame + this.frameInterval, t - this.frameInterval);
    try {
      this.analyser.getFloatTimeDomainData(this.level);
      let sum = 0;
      for (const v of this.level) sum += v * v;
      const rms = Math.sqrt(sum / this.level.length);
      this.avatar.setLevel(Math.min(1, rms * 5));
      const t0 = now();
      this.avatar.frame(t);
      this.stats.cost += now() - t0;
      this.stats.frames += 1;
      if (t - this.stats.since > 5000) {
        const secs = (t - this.stats.since) / 1000;
        send({
          t: "stats",
          fps: Math.min(240, this.stats.frames / secs),
          frame_ms: this.stats.cost / Math.max(1, this.stats.frames),
        });
        this.stats = { frames: 0, cost: 0, since: t };
      }
    } catch (err) {
      report("frame", err);
    }
  };

  // voice playback ---------------------------------------------------------

  say(msg: SayMessage): void {
    this.player.say(msg);
  }

  flush(): void {
    this.player.flush();
  }

  pause(): void {
    this.player.pause();
  }

  resume(): void {
    this.player.resume();
  }

  avatarSnapshot(msg: Extract<CoreMessage, { t: "avatar" }>): void {
    this.avatar.setSnapshot(msg);
    this.sounds.onSnapshot(msg.trick, msg.trick_seq);
  }

  setPalette(name: string): void {
    this.avatar.setPalette(name);
  }

  // hearing ----------------------------------------------------------------

  async capture(track: MediaStreamTrack): Promise<void> {
    const id = track.id.replace(/[^A-Za-z0-9_.:{}-]/g, "").slice(0, 64) || "track";
    if (this.captures.has(id) || this.captures.size >= MAX_REMOTE_TRACKS) return;
    this.captures.set(id, () => undefined);
    const stream = new OrigMediaStream([track]);
    // Chromium only feeds remote WebRTC audio into WebAudio when the stream is
    // also attached to a media element.
    const sink = document.createElement("audio");
    sink.muted = true;
    sink.srcObject = stream;
    void sink.play().catch(() => undefined);
    const source = this.ctx.createMediaStreamSource(stream);
    let seq = 0;
    let echoing = false;
    const emit = (pcm: Int16Array): void => {
      if (this.echo.pushRemote(id, rmsOf(pcm, 1 / 32768))) {
        // Our own voice coming back on this stream: skip it while we speak.
        if (!echoing) report("echo", `stream ${id} carries our voice; skipped while we speak`);
        echoing = true;
        return;
      }
      echoing = false;
      send({ t: "audio", stream: id, seq: seq++, pcm: encodePcm16(pcm) });
    };
    const teardown = await this.tap(source, emit);
    this.captures.set(id, () => {
      teardown();
      sink.srcObject = null;
    });
    send({ t: "track", stream: id, state: "added" });
    track.addEventListener("ended", () => {
      this.captures.get(id)?.();
      this.captures.delete(id);
      send({ t: "track", stream: id, state: "ended" });
    });
  }

  /** 100 ms frames of 16 kHz PCM16 from any node: AudioWorklet, or a fallback where CSP blocks it. */
  private async tap(source: AudioNode, onFrame: (pcm: Int16Array) => void): Promise<() => void> {
    if (await this.workletReady) {
      const node = new AudioWorkletNode(this.ctx, "cumulus-capture");
      node.port.onmessage = (e: MessageEvent<ArrayBuffer>) => onFrame(new Int16Array(e.data));
      source.connect(node);
      return () => {
        source.disconnect(node);
        node.port.onmessage = null;
      };
    }
    return this.captureFallback(source, onFrame);
  }

  /** ScriptProcessor fallback when AudioWorklet is blocked (CSP). Same filter, main thread. */
  private captureFallback(source: AudioNode, emit: (pcm: Int16Array) => void): () => void {
    let pending: Int16Array[] = [];
    let count = 0;
    const node = this.ctx.createScriptProcessor(4096, 1, 1);
    const ds = new Downsampler();
    node.onaudioprocess = (e) => {
      const out = ds.process(e.inputBuffer.getChannelData(0));
      pending.push(out);
      count += out.length;
      if (count >= 1600) {
        const merged = new Int16Array(count);
        let o = 0;
        for (const p of pending) {
          merged.set(p, o);
          o += p.length;
        }
        emit(merged);
        pending = [];
        count = 0;
      }
    };
    source.connect(node);
    node.connect(this.ctx.destination); // ScriptProcessor only runs when connected
    return () => {
      source.disconnect(node);
      node.disconnect();
      node.onaudioprocess = null;
    };
  }
}

let engine: Engine | null = null;
function getEngine(): Engine {
  if (!engine) engine = new Engine();
  return engine;
}

// -- device overrides -------------------------------------------------------------

const FAKE_DEVICES = [
  { deviceId: "virtual-camera", kind: "videoinput", label: "Virtual Camera", groupId: "virtual" },
  {
    deviceId: "virtual-microphone",
    kind: "audioinput",
    label: "Virtual Microphone",
    groupId: "virtual",
  },
  { deviceId: "default", kind: "audiooutput", label: "Default", groupId: "virtual" },
] as const;

function fakeDevice(d: (typeof FAKE_DEVICES)[number]): MediaDeviceInfo {
  return { ...d, toJSON: () => ({ ...d }) } as MediaDeviceInfo;
}

// The avatar tracks handed to the page: the camera is "on" while one is still live
// (apps stop the track when their camera button turns it off).
const cameraTracks: MediaStreamTrack[] = [];
const cameraLive = (): boolean => cameraTracks.some((t) => t.readyState === "live" && t.enabled);
// The voice tracks handed to the page. Apps mute by disabling or stopping the track
// (also when someone else in the call mutes us): null until the page asked for a mic.
const micTracks: MediaStreamTrack[] = [];
const micLive = (): boolean | null =>
  micTracks.length === 0 ? null : micTracks.some((t) => t.readyState === "live" && t.enabled);

if (md && origGetUserMedia && !W.__cumulus) {
  md.getUserMedia = async (constraints?: MediaStreamConstraints): Promise<MediaStream> => {
    try {
      const e = getEngine();
      const tracks: MediaStreamTrack[] = [];
      if (constraints?.video) {
        const v = e.video.getVideoTracks()[0];
        if (v) {
          const clone = v.clone();
          cameraTracks.push(clone);
          if (cameraTracks.length > 16) cameraTracks.shift();
          tracks.push(clone);
        }
        send({ t: "media", kind: "camera", active: true });
      }
      if (constraints?.audio) {
        const a = e.mic.stream.getAudioTracks()[0];
        if (a) {
          const clone = a.clone();
          micTracks.push(clone);
          if (micTracks.length > 16) micTracks.shift();
          tracks.push(clone);
        }
        send({ t: "media", kind: "mic", active: true });
        if (e.ctx.state === "suspended") void e.ctx.resume();
      }
      return new OrigMediaStream(tracks);
    } catch (err) {
      report("getUserMedia", err);
      throw new DOMException("Could not start media source", "NotReadableError");
    }
  };
  md.enumerateDevices = async (): Promise<MediaDeviceInfo[]> => FAKE_DEVICES.map(fakeDevice);
  void origEnumerate; // kept to document intent: we never reveal the host's real devices
}

// -- remote audio taps ----------------------------------------------------------------

if (OrigPC && !W.__cumulus) {
  class TappedPeerConnection extends OrigPC {
    constructor(config?: RTCConfiguration) {
      super(config);
      this.addEventListener(
        "track",
        guard(
          "ontrack",
          (ev: RTCTrackEvent) => {
            if (ev.track.kind === "audio")
              void getEngine()
                .capture(ev.track)
                .catch((err) => report("capture", err));
          },
          undefined,
        ),
      );
    }
  }
  W.RTCPeerConnection = TappedPeerConnection;
}

// -- inbound messages ------------------------------------------------------------------

if (!W.__cumulus) {
  const receive = guard(
    "receive",
    (raw: unknown): void => {
      const msg = parseCoreMessage(raw);
      if (!msg) return;
      switch (msg.t) {
        case "say":
          getEngine().say(msg);
          break;
        case "flush":
          engine?.flush();
          break;
        case "pause":
          engine?.pause();
          break;
        case "resume":
          engine?.resume();
          break;
        case "avatar":
          getEngine().avatarSnapshot(msg);
          break;
        case "palette":
          getEngine().setPalette(msg.name);
          break;
        case "config":
          break; // reserved: size/fps are fixed at engine creation in v1
      }
    },
    undefined,
  );
  Object.defineProperty(W, "__cumulus", {
    value: Object.freeze({ receive, cameraLive, micLive, version: PROTOCOL_VERSION }),
    writable: false,
    configurable: false,
    enumerable: false,
  });
  send({ t: "hello", v: PROTOCOL_VERSION });
}
