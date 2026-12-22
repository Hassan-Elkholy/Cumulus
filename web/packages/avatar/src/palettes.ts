import { catalog } from "@cumulus/protocol";

/**
 * Body color schemes (names listed in catalog.json, so config can validate them). The core is the colored body under the glass, `base` the
 * warm glow along the bottom, `feature` the eyes and mouth, `halo` their bloom
 * (black = no bloom, for dark features on a light body). Every palette keeps
 * the features at ≥ 3:1 contrast against the body, emotion tints included
 * (test/palettes.test.ts).
 */
export type Rgb = readonly [number, number, number];

export interface Palette {
  coreMid: Rgb;
  coreTop: Rgb;
  base: Rgb;
  glass: Rgb;
  feature: Rgb;
  halo: Rgb;
}

const LIGHT: Rgb = [0.94, 0.98, 1.0];

/** Not a palette to pick: what the colors blend toward during the "evil" trick. */
export const STORM: Palette = {
  coreMid: [0.09, 0.07, 0.12],
  coreTop: [0.2, 0.12, 0.26],
  base: [0.85, 0.12, 0.1],
  glass: [0.35, 0.3, 0.45],
  feature: [1.0, 0.22, 0.16],
  halo: [1.0, 0.15, 0.1],
};

export const PALETTES: Readonly<Record<string, Palette>> = {
  violet: {
    coreMid: [0.43, 0.33, 0.84],
    coreTop: [0.5, 0.42, 0.92],
    base: [1.0, 0.66, 0.28],
    glass: [0.62, 0.84, 1.0],
    feature: LIGHT,
    halo: [0.45, 0.85, 1.0],
  },
  sky: {
    coreMid: [0.18, 0.4, 0.86],
    coreTop: [0.26, 0.52, 0.94],
    base: [1.0, 0.72, 0.38],
    glass: [0.7, 0.9, 1.0],
    feature: LIGHT,
    halo: [0.55, 0.9, 1.0],
  },
  teal: {
    coreMid: [0.08, 0.46, 0.58],
    coreTop: [0.12, 0.56, 0.68],
    base: [1.0, 0.7, 0.45],
    glass: [0.65, 0.95, 0.95],
    feature: LIGHT,
    halo: [0.6, 1.0, 0.95],
  },
  midnight: {
    coreMid: [0.14, 0.19, 0.5],
    coreTop: [0.2, 0.27, 0.64],
    base: [0.95, 0.55, 0.35],
    glass: [0.5, 0.65, 0.98],
    feature: LIGHT,
    halo: [0.5, 0.75, 1.0],
  },
  sunset: {
    coreMid: [0.76, 0.32, 0.52],
    coreTop: [0.84, 0.4, 0.6],
    base: [1.0, 0.75, 0.35],
    glass: [1.0, 0.85, 0.92],
    feature: LIGHT,
    halo: [1.0, 0.8, 0.9],
  },
  mint: {
    coreMid: [0.13, 0.52, 0.41],
    coreTop: [0.2, 0.62, 0.5],
    base: [1.0, 0.82, 0.45],
    glass: [0.8, 1.0, 0.92],
    feature: LIGHT,
    halo: [0.7, 1.0, 0.9],
  },
  pearl: {
    coreMid: [0.84, 0.88, 0.97],
    coreTop: [0.94, 0.96, 1.0],
    base: [1.0, 0.78, 0.55],
    glass: [1.0, 1.0, 1.0],
    feature: [0.2, 0.24, 0.48],
    halo: [0.0, 0.0, 0.0],
  },
};

export const DEFAULT_PALETTE: string = catalog.default_palette;

/** The named palette, or undefined (own names only: never `constructor` and friends). */
export function paletteNamed(name: string): Palette | undefined {
  return Object.hasOwn(PALETTES, name) ? PALETTES[name] : undefined;
}

/**
 * Emotion tints: the `hue` parameter blends the core toward one of these
 * (+1 warm, -1 cool), up to TINT_MAX. They work the same on every palette.
 */
export const TINT_WARM: Rgb = [0.86, 0.4, 0.62];
export const TINT_COOL: Rgb = [0.3, 0.42, 0.9];
export const TINT_MAX = 0.45;
