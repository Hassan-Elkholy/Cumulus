import {
  type AvatarMessage,
  EMOTIONS as CATALOG_EMOTIONS,
  TRICKS as CATALOG_TRICKS,
  catalog,
} from "@cumulus/protocol";
import { describe, expect, it } from "vitest";
import { Animator } from "../src/animator";
import { EMOTION_MOTION, EMOTIONS, TRICKS } from "../src/presets";

function snap(over: Partial<AvatarMessage> = {}): AvatarMessage {
  return {
    t: "avatar",
    seq: 1,
    base: "idle",
    emotion: "neutral",
    emotion_ttl_ms: 0,
    trick: null,
    trick_seq: 0,
    trick_remaining_ms: 0,
    ...over,
  };
}

describe("presets cover the shared catalog", () => {
  it("has a preset for every catalog emotion and trick", () => {
    for (const e of CATALOG_EMOTIONS) expect(EMOTIONS).toHaveProperty(e);
    for (const t of CATALOG_TRICKS) expect(TRICKS).toHaveProperty(t);
  });
});

describe("Animator leases and failsafe", () => {
  it("expires an emotion on its local clock", () => {
    const a = new Animator();
    a.setSnapshot(snap({ emotion: "happy", emotion_ttl_ms: 1000 }), 0);
    expect(a.state(999).emotion).toBe("happy");
    expect(a.state(1001).emotion).toBe("neutral");
  });

  it("caps an emotion TTL even if the controller sends a huge one", () => {
    const a = new Animator();
    a.setSnapshot(snap({ emotion: "sad", emotion_ttl_ms: 10 ** 9 }), 0);
    expect(a.state(catalog.emotion_lease_ms.max + 1).emotion).toBe("neutral");
  });

  it("falls back to calm idle when snapshots stop arriving", () => {
    const a = new Animator();
    a.setSnapshot(snap({ base: "thinking", emotion: "worried", emotion_ttl_ms: 60_000 }), 0);
    expect(a.state(1000)).toMatchObject({ base: "thinking", failsafe: false });
    const late = a.state(catalog.renderer_failsafe_ms + 1);
    expect(late).toMatchObject({ base: "idle", emotion: "neutral", failsafe: true });
  });

  it("plays a trick once per trick_seq", () => {
    const a = new Animator();
    const dur = catalog.tricks.twirl?.duration_ms ?? 0;
    const msg = snap({ trick: "twirl", trick_seq: 1, trick_remaining_ms: dur });
    a.setSnapshot(msg, 0);
    expect(a.state(10).trick).toBe("twirl");
    a.setSnapshot(msg, dur + 10); // heartbeat repeats the same seq after it ended
    expect(a.state(dur + 20).trick).toBeNull();
  });

  it("joins a trick mid-way when the snapshot arrives late", () => {
    const a = new Animator();
    const dur = catalog.tricks.bounce?.duration_ms ?? 0;
    a.setSnapshot(snap({ trick: "bounce", trick_seq: 1, trick_remaining_ms: dur / 2 }), 0);
    expect(a.state(dur / 2 - 1).trick).toBe("bounce");
    expect(a.state(dur / 2 + 1).trick).toBeNull();
  });

  it("ignores unknown names", () => {
    const a = new Animator();
    a.setSnapshot(
      snap({ emotion: "furious", trick: "backflip", trick_seq: 3, trick_remaining_ms: 500 }),
      0,
    );
    expect(a.state(1)).toMatchObject({ emotion: "neutral", trick: null });
  });

  it("speaks when audio plays locally, regardless of the snapshot", () => {
    const a = new Animator();
    a.setSnapshot(snap({ base: "listening" }), 0);
    a.setPlaying(true, 0);
    expect(a.state(5).base).toBe("speaking");
    a.setPlaying(false, 100);
    a.setSnapshot(snap({ base: "speaking" }), 1000);
    expect(a.state(1000).base).toBe("listening");
  });
});

describe("Animator motion", () => {
  it("converges smoothly to the emotion target without overshoot", () => {
    const a = new Animator();
    a.setSnapshot(snap({ emotion: "happy", emotion_ttl_ms: 20_000 }), 0);
    let prev = a.step(0).mouthCurve;
    for (let t = 16; t < 3000; t += 16) {
      a.setSnapshot(snap({ emotion: "happy", emotion_ttl_ms: 20_000 }), t);
      const cur = a.step(t).mouthCurve;
      expect(cur).toBeGreaterThanOrEqual(prev - 1e-9);
      prev = cur;
    }
    expect(prev).toBeCloseTo(EMOTIONS.happy?.mouthCurve ?? 0, 2);
  });

  it("shows the voice in the body and glow, never in the mouth", () => {
    const run = (level: number) => {
      const a = new Animator();
      a.setSnapshot(snap(), 0);
      a.setPlaying(true, 0);
      a.setLevel(level);
      let p = a.step(0);
      for (let t = 0; t < 1500; t += 16) p = a.step(t);
      return p;
    };
    const quiet = run(0);
    const loud = run(1);
    expect(loud.mouthOpen).toBe(0);
    expect(loud.mouthCurve).toBeCloseTo(quiet.mouthCurve, 6);
    expect(loud.mouthWidth).toBeCloseTo(quiet.mouthWidth, 6);
    expect(loud.glow - quiet.glow).toBeGreaterThan(0.3);
    expect(quiet.squash - loud.squash).toBeGreaterThan(0.08);
  });

  it("does not blink on the first frame", () => {
    const a = new Animator();
    a.setSnapshot(snap({ emotion: "surprised", emotion_ttl_ms: 5000 }), 0);
    expect(a.step(0).eyeOpen).toBeGreaterThan(0.9);
  });

  it("is deterministic for the same seed and inputs", () => {
    const run = (): number[] => {
      const a = new Animator(42);
      a.setSnapshot(snap({ base: "speaking" }), 0);
      const out: number[] = [];
      for (let t = 0; t < 5000; t += 33) out.push(a.step(t).eyeOpen);
      return out;
    };
    expect(run()).toEqual(run());
  });
});

describe("smooth transitions", () => {
  // Largest frame-to-frame change of the body position across a switch at 2 s.
  function maxStep(first: Partial<AvatarMessage>, second: Partial<AvatarMessage>): number {
    const a = new Animator(3);
    let prev: { x: number; y: number } | null = null;
    let worst = 0;
    for (let t = 0; t < 5000; t += 33) {
      if (t % 1000 < 33) a.setSnapshot(snap(t < 2000 ? first : second), t);
      const p = a.step(t);
      if (prev) worst = Math.max(worst, Math.abs(p.posY - prev.y), Math.abs(p.posX - prev.x));
      prev = { x: p.posX, y: p.posY };
    }
    return worst;
  }

  it("never jumps when the base state changes", () => {
    const baseline = maxStep({ base: "idle" }, { base: "idle" });
    for (const base of ["listening", "thinking", "speaking", "raised"] as const) {
      expect(maxStep({ base: "idle" }, { base })).toBeLessThan(baseline * 1.6 + 0.004);
    }
  });

  it("never jumps when the emotion changes", () => {
    for (const emotion of ["excited", "sad", "surprised", "laughing"]) {
      const s = maxStep({}, { emotion, emotion_ttl_ms: 10_000 });
      expect(s).toBeLessThan(0.03);
    }
  });
});

describe("emotion motion", () => {
  it("only names catalog emotions", () => {
    for (const e of Object.keys(EMOTION_MOTION)) expect(CATALOG_EMOTIONS).toContain(e);
  });
});

describe("evil trick", () => {
  it("spins up into the storm, stops facing front, then fades back", () => {
    const evil = TRICKS.evil;
    expect(evil).toBeDefined();
    if (!evil) return;
    expect(evil(0).storm ?? 0).toBeCloseTo(0, 3);
    const stop = evil(0.375 - 1e-6);
    const turns = (stop.rotY ?? 0) / (2 * Math.PI);
    expect(Math.abs(turns - Math.round(turns))).toBeLessThan(0.01);
    expect(evil(0.6).storm ?? 0).toBeCloseTo(1, 3);
    expect(evil(0.6).rotY ?? 0).toBe(0);
    expect((evil(0.6).mouthCurve ?? 0) > 0).toBe(true);
    expect(evil(1).storm ?? 0).toBeCloseTo(0, 3);
  });
});
