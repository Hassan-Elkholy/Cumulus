import { catalog } from "@cumulus/protocol";
import { describe, expect, it } from "vitest";
import {
  DEFAULT_PALETTE,
  PALETTES,
  paletteNamed,
  type Rgb,
  TINT_COOL,
  TINT_MAX,
  TINT_WARM,
} from "../src/palettes";

// Palette values are display (sRGB) colors: the shaders write them out as-is.
const lin = (c: number): number => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const luminance = (c: Rgb): number => 0.2126 * lin(c[0]) + 0.7152 * lin(c[1]) + 0.0722 * lin(c[2]);
const contrast = (a: Rgb, b: Rgb): number => {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x) as [number, number];
  return (hi + 0.05) / (lo + 0.05);
};
const mix = (a: Rgb, b: Rgb, t: number): Rgb => [
  a[0] + (b[0] - a[0]) * t,
  a[1] + (b[1] - a[1]) * t,
  a[2] + (b[2] - a[2]) * t,
];

describe("palettes", () => {
  it("match the catalog, so config can validate names", () => {
    expect(Object.keys(PALETTES).sort()).toEqual([...catalog.palettes].sort());
    expect(PALETTES).toHaveProperty(DEFAULT_PALETTE);
  });

  it("keep eyes and mouth readable on the body, with every emotion tint", () => {
    for (const [name, p] of Object.entries(PALETTES)) {
      for (const core of [p.coreMid, p.coreTop]) {
        for (const tint of [null, TINT_WARM, TINT_COOL]) {
          const body = tint ? mix(core, tint, TINT_MAX) : core;
          expect(
            contrast(p.feature, body),
            `${name} ${tint ? "tinted" : "plain"}`,
          ).toBeGreaterThanOrEqual(3);
        }
      }
    }
  });

  it("look up own names only", () => {
    expect(paletteNamed("sky")).toBe(PALETTES.sky);
    for (const bad of ["constructor", "toString", "__proto__", ""]) {
      expect(paletteNamed(bad)).toBeUndefined();
    }
  });
});
