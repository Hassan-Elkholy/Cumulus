import { describe, expect, it } from "vitest";
import { EchoDetector, pearson } from "../src/echo";

// A speech-like loudness envelope: syllables with pauses.
function envelope(n: number, seed: number): number[] {
  const out: number[] = [];
  for (let i = 0; i < n; i++)
    out.push(Math.max(0, Math.sin(i * 0.9 + seed) * 0.2 + 0.05 * Math.sin(i * 2.3 + seed)));
  return out;
}

describe("pearson", () => {
  it("is 1 for identical shapes and ~0 for unrelated ones", () => {
    const a = envelope(20, 1);
    expect(pearson(a, a)).toBeCloseTo(1, 6);
    expect(
      pearson(
        a,
        a.map((v) => v * 0.1 + 0.02),
      ),
    ).toBeCloseTo(1, 6);
    expect(Math.abs(pearson(a, envelope(20, 40)))).toBeLessThan(0.8);
  });
});

describe("EchoDetector", () => {
  it("flags a delayed, quieter copy of our own voice", () => {
    const d = new EchoDetector();
    const own = envelope(40, 3);
    let flagged = false;
    for (let i = 0; i < own.length; i++) {
      d.pushOwn(own[i] ?? 0);
      const delayed = i >= 2 ? (own[i - 2] ?? 0) * 0.3 : 0; // 200 ms late, attenuated
      flagged = d.pushRemote("loop", delayed) || flagged;
    }
    expect(flagged).toBe(true);
  });

  it("does not flag someone else talking over us", () => {
    const d = new EchoDetector();
    const own = envelope(40, 3);
    const other = envelope(40, 77);
    let flagged = false;
    for (let i = 0; i < own.length; i++) {
      d.pushOwn(own[i] ?? 0);
      flagged = d.pushRemote("ana", other[i] ?? 0) || flagged;
    }
    expect(flagged).toBe(false);
  });

  it("hears the stream again as soon as we stop talking", () => {
    const d = new EchoDetector();
    const own = envelope(40, 3);
    let flagged = false;
    for (let i = 0; i < own.length; i++) {
      d.pushOwn(own[i] ?? 0);
      flagged = d.pushRemote("leaky-speakers", i >= 2 ? (own[i - 2] ?? 0) * 0.3 : 0) || flagged;
    }
    expect(flagged).toBe(true);
    const reply = envelope(40, 9); // we went quiet; now they answer
    let heard = false;
    for (const v of reply) {
      d.pushOwn(0);
      heard = !d.pushRemote("leaky-speakers", v) || heard;
    }
    expect(heard).toBe(true);
    expect(d.pushRemote("leaky-speakers", 0.2)).toBe(false);
  });

  it("never judges while we are silent", () => {
    const d = new EchoDetector();
    const voice = envelope(40, 5);
    for (const v of voice) {
      d.pushOwn(0);
      expect(d.pushRemote("ana", v)).toBe(false);
    }
  });
});
