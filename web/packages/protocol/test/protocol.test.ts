import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { catalog, decodePcm16, EMOTIONS, encodePcm16, parseCoreMessage, TRICKS } from "../src";

const FIXTURES = join(__dirname, "../../../../tests/fixtures/protocol/core");

function load(dir: string): [string, unknown][] {
  return readdirSync(join(FIXTURES, dir))
    .filter((f) => f.endsWith(".json"))
    .map((f) => [f, JSON.parse(readFileSync(join(FIXTURES, dir, f), "utf8")) as unknown]);
}

describe("core messages (shared fixtures)", () => {
  it.each(load("valid"))("accepts %s", (_name, msg) => {
    expect(parseCoreMessage(msg)).not.toBeNull();
  });
  it.each(load("invalid"))("rejects %s", (_name, msg) => {
    expect(parseCoreMessage(msg)).toBeNull();
  });
  it("rejects extra keys", () => {
    expect(parseCoreMessage({ t: "flush", x: 1 })).toBeNull();
  });
});

describe("catalog", () => {
  it("exposes emotions and tricks from the shared JSON", () => {
    expect(EMOTIONS).toContain("neutral");
    expect(TRICKS).toContain("twirl");
    expect(catalog.base_states).toEqual(["idle", "listening", "thinking", "speaking", "raised"]);
  });
});

describe("pcm16", () => {
  it("round-trips including negative and extreme values", () => {
    const s = new Int16Array([0, 1, -1, 32767, -32768, 12345, -12345]);
    expect(Array.from(decodePcm16(encodePcm16(s)))).toEqual(Array.from(s));
  });
  it("matches the Python fixture encoding", () => {
    // tests/fixtures/protocol/page/valid/audio.json: samples 0,1,2,3
    expect(Array.from(decodePcm16("AAABAAIAAwA="))).toEqual([0, 1, 2, 3]);
  });
});

describe("palette message", () => {
  it("accepts only catalog palettes and nothing extra", () => {
    expect(parseCoreMessage({ t: "palette", name: "teal" })).toEqual({
      t: "palette",
      name: "teal",
    });
    expect(parseCoreMessage({ t: "palette", name: "plaid" })).toBeNull();
    expect(parseCoreMessage({ t: "palette", name: "teal", extra: 1 })).toBeNull();
  });
});
