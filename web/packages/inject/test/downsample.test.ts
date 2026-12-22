import { describe, expect, it } from "vitest";
import {
  Downsampler,
  designLowpass,
  IN_RATE,
  OUT_RATE,
  WORKLET_LOWPASS_JS,
  WORKLET_SOURCE,
} from "../src/downsample";

function tone(freq: number, seconds: number, amp = 0.5): Float32Array {
  const out = new Float32Array(Math.round(IN_RATE * seconds));
  for (let i = 0; i < out.length; i++) out[i] = amp * Math.sin((2 * Math.PI * freq * i) / IN_RATE);
  return out;
}

function rms(x: Int16Array): number {
  let s = 0;
  for (const v of x) s += (v / 32768) ** 2;
  return Math.sqrt(s / Math.max(1, x.length));
}

describe("Downsampler", () => {
  it("outputs a third of the samples", () => {
    const d = new Downsampler();
    let total = 0;
    for (let i = 0; i < 10; i++) total += d.process(tone(440, 0.0213)).length; // odd block sizes
    expect(Math.abs(total - (10 * Math.round(IN_RATE * 0.0213)) / 3)).toBeLessThanOrEqual(1);
    expect(OUT_RATE * 3).toBe(IN_RATE);
  });

  it("passes speech-band tones", () => {
    const out = new Downsampler().process(tone(1000, 0.5));
    expect(rms(out)).toBeGreaterThan(0.3); // 0.5 amplitude sine → rms ≈ 0.354
  });

  it("rejects content above Nyquist instead of aliasing it", () => {
    const out = new Downsampler().process(tone(12_000, 0.5));
    expect(rms(out)).toBeLessThan(0.01);
  });
});

describe("worklet source", () => {
  it("uses the same filter as the TypeScript implementation", () => {
    const fn = new Function(
      `${WORKLET_LOWPASS_JS}; return designLowpass;`,
    )() as typeof designLowpass;
    expect(Array.from(fn(7000, IN_RATE, 31))).toEqual(Array.from(designLowpass(7000, IN_RATE, 31)));
  });

  it("is syntactically valid JavaScript", () => {
    const stub = "class AudioWorkletProcessor {}; function registerProcessor() {};";
    expect(() => new Function(stub + WORKLET_SOURCE)).not.toThrow();
  });
});
