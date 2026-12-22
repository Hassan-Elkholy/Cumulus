import { catalog } from "@cumulus/protocol";
import { describe, expect, it } from "vitest";
import { TRICK_SOUNDS, TrickSounds } from "../src/sounds";

describe("trick sounds", () => {
  it("only names catalog tricks", () => {
    for (const name of Object.keys(TRICK_SOUNDS))
      expect(Object.keys(catalog.tricks)).toContain(name);
  });

  it("plays once per new trick, never for the snapshot it starts on", () => {
    const played: string[] = [];
    const ctx = { currentTime: 0 } as unknown as AudioContext;
    const sounds = new TrickSounds(ctx, {} as AudioNode);
    const original = { ...TRICK_SOUNDS };
    const table = TRICK_SOUNDS as Record<string, unknown>;
    for (const k of Object.keys(original)) table[k] = () => played.push(k);
    try {
      sounds.onSnapshot("twirl", 4); // joining mid-trick: silent
      sounds.onSnapshot("twirl", 4); // heartbeat: same trick
      sounds.onSnapshot("bounce", 5);
      sounds.onSnapshot("bounce", 5);
      sounds.onSnapshot(null, 6);
    } finally {
      Object.assign(table, original);
    }
    expect(played).toEqual(["bounce"]);
  });
});
