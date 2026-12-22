/**
 * Every animatable quantity of the avatar. The renderer is a pure function of
 * these numbers; presets and procedural motion only ever produce targets for them.
 */
export interface AvatarParams {
  // body pose
  posX: number;
  posY: number;
  rotX: number; // nod (radians)
  rotY: number; // turn
  rotZ: number; // tilt
  scale: number; // overall puff
  squash: number; // >0 squash (wide/short), <0 stretch (tall/thin)
  wobble: number; // surface ripple amplitude
  // light
  glow: number; // rim + inner glow intensity
  warmth: number; // -1 cool .. +1 warm tint
  hue: number; // -1 cool .. +1 warm: tints the body's core (palettes.ts TINT_*)
  dim: number; // 0..1 overall desaturate/darken (sad)
  // face
  eyeOpen: number; // 0 closed arc .. 1 open
  eyeSmile: number; // closed-arc curvature: + happy ^ ^, - sad
  eyeSize: number;
  eyeTilt: number; // + worried (inner corners up), - determined
  eyeSquint: number; // lower lid raise 0..1
  lookX: number; // gaze offset of features
  lookY: number;
  mouthCurve: number; // -1 frown .. +1 smile
  mouthOpen: number; // 0..1
  mouthWidth: number;
  mouthSkew: number; // asymmetric (confused)
  blush: number; // 0..1
  // overlays
  thinkingDots: number; // 0..1 visibility
  sparkle: number; // 0..1 intensity
  rain: number; // 0..1 drizzle under the cloud
  rainbow: number; // 0..1 arc behind the cloud
  storm: number; // 0..1 blend of the colors toward a dark storm (the "evil" trick)
}

export type ParamKey = keyof AvatarParams;
export type PartialParams = Partial<AvatarParams>;

export const NEUTRAL: Readonly<AvatarParams> = Object.freeze({
  posX: 0,
  posY: 0,
  rotX: 0,
  rotY: 0,
  rotZ: 0,
  scale: 1,
  squash: 0,
  wobble: 0.35,
  glow: 0.7,
  warmth: 0,
  hue: 0,
  dim: 0,
  eyeOpen: 0.9,
  eyeSmile: 0.35,
  eyeSize: 1,
  eyeTilt: 0,
  eyeSquint: 0.15,
  lookX: 0,
  lookY: 0,
  mouthCurve: 0.7,
  mouthOpen: 0,
  mouthWidth: 1,
  mouthSkew: 0,
  blush: 0.15,
  thinkingDots: 0,
  sparkle: 0,
  rain: 0,
  rainbow: 0,
  storm: 0,
});

export const PARAM_KEYS = Object.keys(NEUTRAL) as ParamKey[];

/** Per-parameter spring stiffness (angular frequency). Faces move faster than bodies. */
export const SPRING_OMEGA: Readonly<Record<ParamKey, number>> = Object.freeze({
  posX: 5,
  posY: 5,
  rotX: 6,
  rotY: 5,
  rotZ: 6,
  scale: 7,
  squash: 9,
  wobble: 3,
  glow: 5,
  warmth: 3,
  hue: 2.5,
  dim: 3,
  eyeOpen: 7,
  eyeSmile: 6,
  eyeSize: 6,
  eyeTilt: 6,
  eyeSquint: 6,
  lookX: 8,
  lookY: 8,
  mouthCurve: 6,
  mouthOpen: 28,
  mouthWidth: 6,
  mouthSkew: 5,
  blush: 4,
  thinkingDots: 6,
  sparkle: 8,
  rain: 5,
  rainbow: 4,
  storm: 3,
});

export function withOverrides(base: AvatarParams, ...layers: PartialParams[]): AvatarParams {
  const out = { ...base };
  for (const layer of layers) {
    for (const k of PARAM_KEYS) {
      const v = layer[k];
      if (v !== undefined) out[k] = v;
    }
  }
  return out;
}
