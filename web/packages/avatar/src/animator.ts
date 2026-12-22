/**
 * Turns snapshots + voice level + time into AvatarParams.
 *
 * This is the renderer's own watchdog (ADR-0005): it enforces emotion leases
 * with its local clock, plays tricks once, and falls back to a calm idle when
 * snapshots stop arriving, so a controller bug or lost message can't freeze it.
 */
import { type AvatarMessage, type BaseState, catalog } from "@cumulus/protocol";
import {
  type AvatarParams,
  NEUTRAL,
  PARAM_KEYS,
  type PartialParams,
  SPRING_OMEGA,
  withOverrides,
} from "./params";
import { EMOTION_MOTION, EMOTIONS, type Motion, type MotionMod, STATES, TRICKS } from "./presets";

const MAX_SUBSTEP_S = 1 / 120;
const MAX_FRAME_GAP_S = 0.25; // after a stall, don't simulate a huge jump
const BLINK_S = 0.16;
const PLAYBACK_GRACE_MS = 250; // bridge "playing" and the analyser may lag a moment
const VOICE_ATTACK_S = 0.07; // the voice follower rises quickly with each syllable…
const VOICE_RELEASE_S = 0.22; // …and falls slower, so it reads as rhythm, not jitter
const VOICE_SMOOTH_S = 0.09; // a second stage rounds off the corners of that envelope
const MOTION_EASE_S = 0.8; // how long idle motion takes to settle into a new state's rhythm

export interface AnimatorState {
  base: BaseState;
  emotion: string;
  trick: string | null;
  failsafe: boolean;
}

/** mulberry32: small deterministic PRNG so motion is reproducible in tests and studio. */
function prng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class Animator {
  private readonly rand: () => number;
  private readonly value: AvatarParams = { ...NEUTRAL };
  private readonly velocity: Record<string, number> = {};
  private lastStepMs: number | null = null;

  private snapshotBase: BaseState = "idle";
  private lastSnapshotMs = Number.NEGATIVE_INFINITY;
  private emotion = "neutral";
  private emotionUntilMs = 0;
  private lastTrickSeq = -1;
  private trick: { name: string; startMs: number; durationMs: number } | null = null;

  private playing = false;
  private playingChangedMs = 0;
  private level = 0;
  private voiceEnv = 0; // voice envelope (stage 1)
  private voice = 0; // smoothed envelope (stage 2), applied after the springs so it stays in time

  private nextBlinkMs: number | null = null; // scheduled lazily: never blink on the first frame
  private blinkStartMs = Number.NEGATIVE_INFINITY;
  private nextGlanceMs = 0;
  private glance = { x: 0, y: 0 };

  // Idle motion runs on accumulated phases with eased amplitudes, so a state
  // change alters the rhythm without making the body jump.
  private bob = {
    amp: STATES.idle.motion.bobAmp,
    sway: STATES.idle.motion.swayAmp,
    hz: STATES.idle.motion.bobHz,
  };
  private bobPhase = 0;
  private swayPhase = 0;

  constructor(seed = 7) {
    this.rand = prng(seed);
    for (const k of PARAM_KEYS) this.velocity[k] = 0;
  }

  /** Apply a controller snapshot. Leases are re-based on the local clock. */
  setSnapshot(msg: AvatarMessage, nowMs: number): void {
    this.snapshotBase = msg.base;
    this.lastSnapshotMs = nowMs;
    if (msg.emotion in EMOTIONS && msg.emotion !== "neutral") {
      const capped = Math.min(msg.emotion_ttl_ms, catalog.emotion_lease_ms.max);
      this.emotion = msg.emotion;
      this.emotionUntilMs = nowMs + capped;
    } else {
      this.emotion = "neutral";
    }
    if (msg.trick_seq !== this.lastTrickSeq) {
      this.lastTrickSeq = msg.trick_seq;
      const def = msg.trick === null ? undefined : catalog.tricks[msg.trick];
      if (msg.trick !== null && def && msg.trick in TRICKS && msg.trick_remaining_ms > 0) {
        const elapsed = Math.max(0, def.duration_ms - msg.trick_remaining_ms);
        this.trick = { name: msg.trick, startMs: nowMs - elapsed, durationMs: def.duration_ms };
      }
    }
  }

  /** Local truth: is our voice audible right now? */
  setPlaying(playing: boolean, nowMs: number): void {
    if (playing !== this.playing) {
      this.playing = playing;
      this.playingChangedMs = nowMs;
    }
  }

  /** Voice loudness 0..1 from the analyser. */
  setLevel(level: number): void {
    this.level = Math.min(1, Math.max(0, Number.isFinite(level) ? level : 0));
  }

  state(nowMs: number): AnimatorState {
    const failsafe = nowMs - this.lastSnapshotMs > catalog.renderer_failsafe_ms;
    let base: BaseState = failsafe ? "idle" : this.snapshotBase;
    const recentlyPlaying = this.playing || nowMs - this.playingChangedMs < PLAYBACK_GRACE_MS;
    if (this.playing) base = "speaking";
    else if (base === "speaking" && !recentlyPlaying) base = "listening";
    const emotion = !failsafe && nowMs < this.emotionUntilMs ? this.emotion : "neutral";
    const trick =
      this.trick && nowMs < this.trick.startMs + this.trick.durationMs ? this.trick.name : null;
    return { base, emotion, trick, failsafe };
  }

  /** Advance to `nowMs` and return the parameters to render. */
  step(nowMs: number): AvatarParams {
    const st = this.state(nowMs);
    const preset = STATES[st.base];
    const dt =
      this.lastStepMs === null
        ? 0
        : Math.min(MAX_FRAME_GAP_S, Math.max(0, (nowMs - this.lastStepMs) / 1000));
    this.advanceMotion(preset.motion, EMOTION_MOTION[st.emotion] ?? {}, dt);
    const heard = st.base === "speaking" ? this.level : 0;
    const tau = heard > this.voiceEnv ? VOICE_ATTACK_S : VOICE_RELEASE_S;
    this.voiceEnv += (heard - this.voiceEnv) * (1 - Math.exp(-dt / tau));
    this.voice += (this.voiceEnv - this.voice) * (1 - Math.exp(-dt / VOICE_SMOOTH_S));
    const target = withOverrides(NEUTRAL, preset.params, EMOTIONS[st.emotion] ?? {});

    // glances
    if (preset.motion.glanceEvery > 0 && nowMs >= this.nextGlanceMs) {
      const r = preset.motion.glanceRange;
      this.glance = { x: (this.rand() * 2 - 1) * r, y: (this.rand() * 2 - 1) * r * 0.5 };
      this.nextGlanceMs = nowMs + 1000 * preset.motion.glanceEvery * (0.5 + this.rand());
    } else if (preset.motion.glanceEvery === 0) {
      this.glance = { x: 0, y: 0 };
    }
    target.lookX += this.glance.x;
    target.lookY += this.glance.y;

    this.integrate(target, nowMs);

    // Post-spring layers: crisp, time-driven, never accumulate.
    const out = { ...this.value };
    const m = preset.motion;
    out.posY += this.bob.amp * Math.sin(this.bobPhase);
    out.rotZ += this.bob.sway * Math.sin(this.swayPhase + 1.3);
    out.squash += 0.012 * Math.sin(this.bobPhase + Math.PI / 2); // breathing

    // Talking moves the body, never the mouth (line art can't lip-sync without
    // looking glitchy): each syllable lifts and stretches the cloud and
    // brightens its glow, so speech is visible at a glance.
    const v = this.voice;
    out.squash -= v * 0.12;
    out.posY += v * 0.08;
    out.glow += v * 0.45;
    out.eyeSize += v * 0.05;

    if (this.trick) {
      const p = (nowMs - this.trick.startMs) / this.trick.durationMs;
      if (p >= 1) this.trick = null;
      else if (p >= 0) addInto(out, TRICKS[this.trick.name]?.(p) ?? {});
    }

    out.eyeOpen *= this.blinkFactor(nowMs, m.blinkEvery);
    clamp(out);
    return out;
  }

  private integrate(target: AvatarParams, nowMs: number): void {
    if (this.lastStepMs === null) {
      Object.assign(this.value, target);
      this.lastStepMs = nowMs;
      return;
    }
    let dt = Math.min(MAX_FRAME_GAP_S, Math.max(0, (nowMs - this.lastStepMs) / 1000));
    this.lastStepMs = nowMs;
    while (dt > 1e-6) {
      const h = Math.min(MAX_SUBSTEP_S, dt);
      dt -= h;
      for (const k of PARAM_KEYS) {
        // critically damped spring: x'' = -2ωx' - ω²(x - target)
        const w = SPRING_OMEGA[k];
        const v = this.velocity[k] ?? 0;
        const a = -2 * w * v - w * w * (this.value[k] - target[k]);
        const nv = v + a * h;
        this.velocity[k] = nv;
        this.value[k] += nv * h;
      }
    }
  }

  private advanceMotion(m: Motion, mod: MotionMod, dt: number): void {
    const k = 1 - Math.exp(-dt / MOTION_EASE_S);
    this.bob.amp += (m.bobAmp * (mod.bob ?? 1) - this.bob.amp) * k;
    this.bob.sway += (m.swayAmp * (mod.sway ?? 1) - this.bob.sway) * k;
    this.bob.hz += (m.bobHz * (mod.hz ?? 1) - this.bob.hz) * k;
    this.bobPhase = (this.bobPhase + 2 * Math.PI * this.bob.hz * dt) % (2 * Math.PI);
    this.swayPhase = (this.swayPhase + 2 * Math.PI * this.bob.hz * 0.7 * dt) % (2 * Math.PI);
  }

  private blinkFactor(nowMs: number, every: number): number {
    if (every <= 0) return 1;
    if (this.nextBlinkMs === null) this.nextBlinkMs = nowMs + 1000 * every * (0.5 + this.rand());
    if (nowMs >= this.nextBlinkMs) {
      this.blinkStartMs = nowMs;
      // Occasional double blink feels alive.
      const gap = every * (0.4 + this.rand() * 1.2);
      this.nextBlinkMs = nowMs + 1000 * (this.rand() < 0.15 ? BLINK_S * 2.2 : gap);
    }
    const p = (nowMs - this.blinkStartMs) / (BLINK_S * 1000);
    if (p < 0 || p > 1) return 1;
    return 1 - Math.sin(Math.PI * p);
  }
}

function addInto(out: AvatarParams, delta: PartialParams): void {
  for (const k of PARAM_KEYS) {
    const d = delta[k];
    if (d !== undefined) out[k] += d;
  }
}

function clamp(p: AvatarParams): void {
  p.eyeOpen = Math.min(1.2, Math.max(0, p.eyeOpen));
  p.mouthOpen = Math.min(1, Math.max(0, p.mouthOpen));
  p.blush = Math.min(1, Math.max(0, p.blush));
  p.dim = Math.min(1, Math.max(0, p.dim));
  p.thinkingDots = Math.min(1, Math.max(0, p.thinkingDots));
  p.sparkle = Math.min(1, Math.max(0, p.sparkle));
  p.scale = Math.max(0.5, p.scale);
}
