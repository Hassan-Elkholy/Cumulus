/**
 * Presets: the design data of the avatar. Adding an emotion or a trick means
 * adding an entry here (and its name to catalog.json). The animator blends
 * between presets with springs, so any pair transitions smoothly.
 */
import type { BaseState } from "@cumulus/protocol";
import type { PartialParams } from "./params";

/** Procedural idle motion that a base state runs on top of its targets. */
export interface Motion {
  bobAmp: number; // vertical float amplitude
  bobHz: number;
  swayAmp: number; // gentle rotZ sway
  blinkEvery: number; // mean seconds between blinks (0 = never)
  glanceEvery: number; // mean seconds between gaze shifts (0 = never)
  glanceRange: number;
}

export interface StatePreset {
  params: PartialParams;
  motion: Motion;
}

export const STATES: Readonly<Record<BaseState, StatePreset>> = {
  idle: {
    params: {},
    motion: {
      bobAmp: 0.06,
      bobHz: 0.22,
      swayAmp: 0.025,
      blinkEvery: 4.5,
      glanceEvery: 5,
      glanceRange: 0.35,
    },
  },
  listening: {
    params: {
      rotX: 0.14,
      rotZ: -0.09,
      posY: 0.04,
      scale: 1.05,
      eyeOpen: 1.05,
      eyeSize: 1.14,
      eyeSquint: 0,
      lookY: 0.15,
      glow: 0.95,
      warmth: -0.2,
      mouthCurve: 0.5,
      mouthWidth: 0.8,
    },
    motion: {
      bobAmp: 0.035,
      bobHz: 0.3,
      swayAmp: 0.015,
      blinkEvery: 5,
      glanceEvery: 7,
      glanceRange: 0.15,
    },
  },
  thinking: {
    params: {
      rotZ: 0.08,
      rotX: -0.05,
      lookX: 0.35,
      lookY: 0.4,
      eyeOpen: 0.75,
      eyeSquint: 0.25,
      mouthCurve: 0.3,
      mouthWidth: 0.65,
      mouthSkew: 0.25,
      glow: 0.7,
      thinkingDots: 1,
    },
    motion: {
      bobAmp: 0.03,
      bobHz: 0.35,
      swayAmp: 0.04,
      blinkEvery: 6,
      glanceEvery: 0,
      glanceRange: 0,
    },
  },
  // A raised hand: it has something to add and waits to be invited. A cloud has no
  // hands, so it is body language: lifted, leaning in, warmer, a faint sparkle.
  raised: {
    params: {
      posY: 0.12,
      rotZ: -0.12,
      rotX: 0.06,
      scale: 1.06,
      eyeOpen: 1.05,
      eyeSize: 1.1,
      lookY: 0.2,
      mouthCurve: 0.6,
      glow: 1.05,
      warmth: 0.35,
      sparkle: 0.25,
    },
    motion: {
      bobAmp: 0.07,
      bobHz: 0.55,
      swayAmp: 0.02,
      blinkEvery: 4,
      glanceEvery: 6,
      glanceRange: 0.12,
    },
  },
  speaking: {
    params: { glow: 0.75, eyeOpen: 0.95, mouthCurve: 0.75 },
    motion: {
      bobAmp: 0.05,
      bobHz: 0.5,
      swayAmp: 0.03,
      blinkEvery: 3.5,
      glanceEvery: 3,
      glanceRange: 0.12,
    },
  },
};

export const EMOTIONS: Readonly<Record<string, PartialParams>> = {
  neutral: {},
  // The mascot's signature face: glowing closed arcs and a wide smile.
  happy: {
    eyeOpen: 0,
    eyeSmile: 1,
    mouthCurve: 1,
    mouthWidth: 1.1,
    blush: 0.35,
    warmth: 0.3,
    glow: 0.9,
    scale: 1.04,
    posY: 0.03,
    hue: 0.25,
  },
  excited: {
    eyeOpen: 1,
    eyeSize: 1.2,
    mouthCurve: 1,
    mouthOpen: 0.55,
    mouthWidth: 1.05,
    blush: 0.45,
    warmth: 0.45,
    glow: 1,
    sparkle: 0.6,
    scale: 1.04,
    hue: 0.35,
    posY: 0.05,
  },
  laughing: {
    eyeOpen: 0,
    eyeSmile: 1.1,
    mouthCurve: 1,
    mouthOpen: 0.75,
    mouthWidth: 1.1,
    blush: 0.55,
    warmth: 0.4,
    glow: 0.95,
    squash: 0.05,
    hue: 0.3,
    scale: 1.05,
  },
  shy: {
    eyeOpen: 0.1,
    eyeSmile: 0.8,
    lookX: -0.45,
    lookY: -0.25,
    mouthCurve: 0.6,
    mouthWidth: 0.6,
    blush: 1,
    rotZ: -0.1,
    rotY: -0.2,
    scale: 0.9,
    warmth: 0.25,
    hue: 0.45,
    posY: -0.05,
  },
  curious: {
    eyeOpen: 1,
    eyeSize: 1.15,
    mouthSkew: 0.25,
    rotZ: 0.15,
    mouthCurve: 0,
    mouthOpen: 0.4,
    mouthWidth: 0.55,
    glow: 0.8,
    hue: -0.3,
    rotX: 0.12,
    scale: 1.04,
  },
  surprised: {
    eyeOpen: 1.1,
    eyeSize: 1.15,
    eyeSquint: 0,
    mouthCurve: 0,
    mouthOpen: 0.9,
    mouthWidth: 0.5,
    squash: -0.12,
    glow: 0.95,
    hue: -0.15,
    posY: 0.1,
    scale: 1.06,
  },
  confused: {
    eyeOpen: 0.8,
    eyeTilt: -0.15,
    mouthCurve: -0.1,
    mouthSkew: 0.7,
    mouthWidth: 0.7,
    rotZ: -0.14,
    lookX: 0.2,
    lookY: 0.2,
    hue: -0.2,
    wobble: 0.8,
  },
  worried: {
    eyeOpen: 0.85,
    eyeTilt: 0.5,
    eyeSmile: 0,
    mouthCurve: -0.4,
    mouthWidth: 0.6,
    warmth: -0.3,
    glow: 0.55,
    scale: 0.94,
    hue: -0.45,
  },
  sad: {
    eyeOpen: 0.5,
    eyeSmile: -0.6,
    eyeTilt: 0.45,
    mouthCurve: -0.8,
    mouthWidth: 0.75,
    posY: -0.12,
    rotX: 0.12,
    warmth: -0.5,
    dim: 0.45,
    glow: 0.35,
    squash: 0.06,
    blush: 0,
    hue: -0.6,
    scale: 0.9,
  },
  sleepy: {
    eyeOpen: 0.12,
    eyeSmile: -0.15,
    mouthCurve: 0.2,
    mouthWidth: 0.5,
    glow: 0.35,
    dim: 0.15,
    rotZ: 0.12,
    posY: -0.06,
    hue: -0.3,
    squash: 0.08,
  },
  determined: {
    eyeOpen: 0.75,
    eyeTilt: -0.4,
    eyeSquint: 0.4,
    mouthCurve: 0.3,
    mouthWidth: 0.75,
    rotX: -0.06,
    glow: 0.9,
    hue: 0.15,
    warmth: 0.5,
    scale: 1.03,
  },
  proud: {
    eyeOpen: 0,
    eyeSmile: 0.9,
    mouthCurve: 0.9,
    mouthWidth: 1.05,
    rotX: -0.12,
    posY: 0.06,
    scale: 1.1,
    squash: -0.04,
    glow: 0.95,
    warmth: 0.25,
    hue: 0.15,
  },
};

/**
 * How an emotion changes the idle motion: multipliers on the state's bob
 * amplitude, bob speed and sway. Eased in, never popped.
 */
export interface MotionMod {
  bob?: number;
  hz?: number;
  sway?: number;
}

export const EMOTION_MOTION: Readonly<Record<string, MotionMod>> = {
  happy: { bob: 1.3, hz: 1.4 },
  excited: { bob: 1.4, hz: 1.5, sway: 1.1 },
  laughing: { bob: 1.5, hz: 1.6 },
  shy: { bob: 0.6, sway: 0.5 },
  curious: { bob: 0.8, sway: 0.6 },
  surprised: { bob: 0.4, sway: 0.3 },
  confused: { sway: 2.2 },
  worried: { bob: 0.7, sway: 0.6 },
  sad: { bob: 0.5, hz: 0.6, sway: 0.4 },
  sleepy: { bob: 1.3, hz: 0.5, sway: 0.8 },
  determined: { bob: 0.6, hz: 1.2, sway: 0.3 },
  proud: { bob: 0.8, hz: 0.8 },
};

/** A trick is an additive curve over normalized time t ∈ [0, 1]. */
export type TrickCurve = (t: number) => PartialParams;

const TAU = Math.PI * 2;
const easeInOut = (t: number): number => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);
/** 0 → 1 → 0 bump. */
const bump = (t: number): number => Math.sin(Math.PI * Math.min(1, Math.max(0, t)));
/** Fade in, hold, fade out. */
const plateau = (t: number, fadeIn = 0.15, fadeOut = 0.2): number =>
  Math.max(0, Math.min(1, t / fadeIn, (1 - t) / fadeOut));

const clamp01 = (x: number): number => Math.min(1, Math.max(0, x));

/** Seconds of spinning at the start of "evil"; speech waits for it (catalog speak_after_ms). */
const EVIL_SPIN = 0.375; // of 12 s

/**
 * "Evil": spins up like a tornado, faster and faster, while the colors sink into
 * the storm; stops dead with a flash and an evil grin, holds while it gloats,
 * then fades back to itself.
 */
function evil(t: number): PartialParams {
  const u = clamp01(t / EVIL_SPIN);
  const spinning = t < EVIL_SPIN;
  const whirl = spinning ? u : 0;
  const out = t > 0.88 ? clamp01(1 - (t - 0.88) / 0.12) : 1;
  const storm = clamp01((u - 0.05) / 0.85) ** 1.5 * out;
  const villain = spinning ? 0 : clamp01((t - EVIL_SPIN) / 0.03) * out;
  const flash = Math.exp(-((t - EVIL_SPIN) ** 2) / 0.0004);
  return {
    // a running start (a third of top speed), then faster and faster; whole
    // turns at the end (7), so stopping lands facing front
    rotY: spinning ? TAU * 7 * (0.35 * u + 0.65 * u * u) : 0,
    posY: 0.18 * whirl,
    squash: -0.22 * whirl + 0.12 * flash,
    scale: 0.08 * whirl,
    wobble: 0.8 * whirl,
    rotZ: 0.12 * whirl * Math.sin(t * TAU * 20),
    storm,
    glow: 0.5 * whirl + 1.4 * flash,
    eyeSquint: 1.0 * villain,
    eyeTilt: -1.2 * villain,
    eyeSize: -0.1 * villain,
    mouthCurve: 0.8 * villain,
    mouthWidth: 0.3 * villain,
    lookY: -0.12 * villain,
  };
}

export const TRICKS: Readonly<Record<string, TrickCurve>> = {
  evil,
  nod: (t) => ({ rotX: 0.22 * Math.sin(t * TAU * 2) * bump(t) }),
  shake: (t) => ({ rotY: 0.3 * Math.sin(t * TAU * 2.5) * bump(t) }),
  bounce: (t) => {
    const hop = Math.abs(Math.sin(t * TAU)) * bump(t);
    return { posY: 0.32 * hop, squash: 0.18 * (0.5 - hop) * bump(t), eyeOpen: -0.2 * hop };
  },
  wiggle: (t) => ({
    rotZ: 0.2 * Math.sin(t * TAU * 3) * bump(t),
    posX: 0.05 * Math.sin(t * TAU * 3),
  }),
  twirl: (t) => ({ rotY: TAU * easeInOut(t), posY: 0.12 * bump(t), squash: -0.05 * bump(t) }),
  puff: (t) => ({ scale: 0.16 * bump(t), squash: -0.04 * bump(t), blush: 0.4 * bump(t) }),
  sparkle: (t) => ({ sparkle: bump(t), glow: 0.4 * bump(t) }),
  rain: (t) => ({ rain: plateau(t), dim: 0.25 * plateau(t), eyeSmile: -0.4 * plateau(t) }),
  rainbow: (t) => ({
    rainbow: plateau(t, 0.2, 0.25),
    warmth: 0.3 * plateau(t),
    glow: 0.2 * bump(t),
  }),
  zap: (t) => {
    const flash = Math.exp(-((t - 0.25) ** 2) / 0.012);
    return {
      glow: 1.6 * flash,
      eyeSize: 0.25 * flash,
      posX: 0.04 * Math.sin(t * 90) * flash,
    };
  },
  tilt: (t) => ({
    rotZ: 0.3 * plateau(t, 0.25, 0.3),
    eyeSize: 0.08 * plateau(t, 0.25, 0.3),
    lookY: 0.1 * plateau(t, 0.25, 0.3),
  }),
  wave: (t) => ({
    rotZ: 0.24 * Math.sin(t * TAU * 2) * bump(t),
    posY: 0.06 * bump(t),
    eyeSmile: 0.5 * bump(t),
  }),
  peek: (t) => {
    const down = t < 0.45 ? easeInOut(t / 0.45) : t < 0.6 ? 1 : 1 - easeInOut((t - 0.6) / 0.4);
    return { posY: -0.55 * down, eyeOpen: 0.1 * down, lookY: 0.3 * down };
  },
};
