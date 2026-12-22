/**
 * Messages between the core and a page. Mirrors `src/cumulus/protocol/bridge.py`;
 * `tests/fixtures/protocol` is validated by both test suites so they cannot drift.
 */

import catalogJson from "../../../../src/cumulus/protocol/catalog.json";

export const PROTOCOL_VERSION = 1;

// -- catalog ------------------------------------------------------------------

export interface Catalog {
  version: number;
  base_states: readonly BaseState[];
  emotions: Record<string, { description: string }>;
  tricks: Record<string, { duration_ms: number; description: string; speak_after_ms?: number }>;
  emotion_lease_ms: { default: number; max: number };
  heartbeat_ms: number;
  renderer_failsafe_ms: number;
  palettes: string[];
  default_palette: string;
}

// "raised": it has something to add and waits to be invited (a raised hand).
export type BaseState = "idle" | "listening" | "thinking" | "speaking" | "raised";

export const catalog = catalogJson as Catalog;
export const EMOTIONS: readonly string[] = Object.keys(catalog.emotions);
export const TRICKS: readonly string[] = Object.keys(catalog.tricks);

// -- page → core ----------------------------------------------------------------

export type PageMessage =
  | { t: "hello"; v: number }
  | { t: "audio"; stream: string; seq: number; pcm: string }
  | { t: "track"; stream: string; state: "added" | "ended" }
  | { t: "playback"; playing: boolean; id?: string }
  | { t: "media"; kind: "camera" | "mic"; active: boolean }
  | { t: "stats"; fps: number; frame_ms: number }
  | { t: "error"; where: string; message: string };

// -- core → page ----------------------------------------------------------------

export interface SayMessage {
  t: "say";
  id: string;
  seq: number;
  rate: number;
  pcm: string;
  last: boolean;
}

export interface AvatarMessage {
  t: "avatar";
  seq: number;
  base: BaseState;
  emotion: string;
  emotion_ttl_ms: number;
  trick: string | null;
  trick_seq: number;
  trick_remaining_ms: number;
}

export interface ConfigMessage {
  t: "config";
  width: number;
  height: number;
  fps: number;
}

/** Switch the avatar's color scheme live (a name from the catalog's palettes). */
export interface PaletteMessage {
  t: "palette";
  name: string;
}

export type CoreMessage =
  | SayMessage
  | { t: "flush" }
  | { t: "pause" }
  | { t: "resume" }
  | AvatarMessage
  | ConfigMessage
  | PaletteMessage;

const B64 = /^[A-Za-z0-9+/]*={0,2}$/;
const BASE_STATES = new Set<string>(catalog.base_states);

type Obj = Record<string, unknown>;

function isObj(x: unknown): x is Obj {
  return typeof x === "object" && x !== null && !Array.isArray(x);
}
function isInt(x: unknown, min = 0): x is number {
  return typeof x === "number" && Number.isInteger(x) && x >= min;
}
function onlyKeys(o: Obj, keys: readonly string[]): boolean {
  return Object.keys(o).every((k) => keys.includes(k));
}

/** Validate a message from the core. Returns null for anything unexpected. */
export function parseCoreMessage(x: unknown): CoreMessage | null {
  if (!isObj(x)) return null;
  switch (x.t) {
    case "say":
      return onlyKeys(x, ["t", "id", "seq", "rate", "pcm", "last"]) &&
        typeof x.id === "string" &&
        x.id.length <= 64 &&
        isInt(x.seq) &&
        isInt(x.rate, 8000) &&
        x.rate <= 48000 &&
        typeof x.pcm === "string" &&
        B64.test(x.pcm) &&
        typeof x.last === "boolean"
        ? (x as unknown as SayMessage)
        : null;
    case "flush":
      return onlyKeys(x, ["t"]) ? { t: "flush" } : null;
    case "pause":
      return onlyKeys(x, ["t"]) ? { t: "pause" } : null;
    case "resume":
      return onlyKeys(x, ["t"]) ? { t: "resume" } : null;
    case "avatar":
      return onlyKeys(x, [
        "t",
        "seq",
        "base",
        "emotion",
        "emotion_ttl_ms",
        "trick",
        "trick_seq",
        "trick_remaining_ms",
      ]) &&
        isInt(x.seq) &&
        typeof x.base === "string" &&
        BASE_STATES.has(x.base) &&
        typeof x.emotion === "string" &&
        isInt(x.emotion_ttl_ms) &&
        (x.trick === null || typeof x.trick === "string") &&
        isInt(x.trick_seq) &&
        isInt(x.trick_remaining_ms)
        ? (x as unknown as AvatarMessage)
        : null;
    case "palette":
      return onlyKeys(x, ["t", "name"]) &&
        typeof x.name === "string" &&
        catalog.palettes.includes(x.name)
        ? (x as unknown as PaletteMessage)
        : null;
    case "config":
      return onlyKeys(x, ["t", "width", "height", "fps"]) &&
        isInt(x.width, 160) &&
        x.width <= 1920 &&
        isInt(x.height, 120) &&
        x.height <= 1080 &&
        isInt(x.fps, 5) &&
        x.fps <= 60
        ? (x as unknown as ConfigMessage)
        : null;
    default:
      return null;
  }
}

// -- PCM helpers (shared by inject and local client) ----------------------------

/** Base64 → Int16 samples (little-endian). */
export function decodePcm16(b64: string): Int16Array {
  const bin = atob(b64);
  const out = new Int16Array(bin.length >> 1);
  for (let i = 0; i < out.length; i++) {
    const lo = bin.charCodeAt(2 * i);
    const hi = bin.charCodeAt(2 * i + 1);
    out[i] = (((hi << 8) | lo) << 16) >> 16;
  }
  return out;
}

/** Int16 samples → base64 (little-endian). */
export function encodePcm16(samples: Int16Array): string {
  let bin = "";
  const CHUNK = 0x8000;
  const bytes = new Uint8Array(samples.buffer, samples.byteOffset, samples.byteLength);
  for (let i = 0; i < bytes.length; i += CHUNK) {
    bin += String.fromCharCode(...bytes.subarray(i, i + CHUNK));
  }
  return btoa(bin);
}
