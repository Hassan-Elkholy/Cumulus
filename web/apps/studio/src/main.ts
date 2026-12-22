/**
 * Avatar Studio: preview and tune states, emotions and tricks without the core.
 * It drives the same `createAvatar` the bot uses, with snapshots made locally.
 */
import {
  type AvatarParams,
  createAvatar,
  DEFAULT_PALETTE,
  PALETTES,
  PARAM_KEYS,
} from "@cumulus/avatar";
import { type AvatarMessage, type BaseState, catalog, EMOTIONS, TRICKS } from "@cumulus/protocol";

const canvas = document.querySelector<HTMLCanvasElement>("#avatar");
const panel = document.querySelector<HTMLElement>("#panel");
const statsEl = document.querySelector<HTMLElement>("#stats");
if (!canvas || !panel || !statsEl) throw new Error("studio markup missing");

const query = new URLSearchParams(location.search);
const quality = query.get("quality") === "low" ? "low" : "high";
let palette = query.get("palette") ?? DEFAULT_PALETTE;
const avatar = createAvatar(canvas, {
  width: canvas.width,
  height: canvas.height,
  quality,
  palette,
});

let base: BaseState = (query.get("state") as BaseState | null) ?? "idle";
let emotion = query.get("emotion") ?? "neutral";
let trickSeq = 0;
let pendingTrick: string | null = query.get("trick");
let talking = query.get("talk") === "1";
const overrides: Partial<AvatarParams> = {};
const sliders = new Map<keyof AvatarParams, { input: HTMLInputElement; out: HTMLOutputElement }>();

function snapshot(): AvatarMessage {
  const trick = pendingTrick;
  if (trick) trickSeq += 1;
  pendingTrick = null;
  return {
    t: "avatar",
    seq: 0,
    base,
    emotion,
    emotion_ttl_ms: emotion === "neutral" ? 0 : catalog.emotion_lease_ms.max,
    trick,
    trick_seq: trickSeq,
    trick_remaining_ms: trick ? (catalog.tricks[trick]?.duration_ms ?? 0) : 0,
  };
}

function chipGroup(
  title: string,
  items: readonly string[],
  isOn: (v: string) => boolean,
  onClick: (v: string) => void,
): void {
  const h = document.createElement("h2");
  h.textContent = title;
  const wrap = document.createElement("div");
  wrap.className = "chips";
  for (const item of items) {
    const b = document.createElement("button");
    b.textContent = item;
    b.addEventListener("click", () => {
      onClick(item);
      refreshChips();
    });
    b.dataset.group = title;
    b.dataset.value = item;
    wrap.append(b);
  }
  panel?.append(h, wrap);
  chipStates.push(() => {
    for (const b of wrap.querySelectorAll("button")) {
      b.setAttribute("aria-pressed", String(isOn(b.dataset.value ?? "")));
    }
  });
}

const chipStates: (() => void)[] = [];
function refreshChips(): void {
  for (const f of chipStates) f();
}

chipGroup(
  "State",
  catalog.base_states,
  (v) => v === base,
  (v) => {
    base = v as BaseState;
  },
);
chipGroup(
  "Emotion",
  EMOTIONS,
  (v) => v === emotion,
  (v) => {
    emotion = v;
  },
);
chipGroup(
  "Trick",
  TRICKS,
  () => false,
  (v) => {
    pendingTrick = v;
  },
);
chipGroup(
  "Voice",
  ["talking"],
  () => talking,
  () => {
    talking = !talking;
  },
);
chipGroup(
  "Color",
  Object.keys(PALETTES),
  (v) => v === palette,
  (v) => {
    if (avatar.setPalette(v)) palette = v;
  },
);

const h = document.createElement("h2");
h.textContent = "Overrides (drag to pin, double-click to release)";
panel.append(h);
for (const key of PARAM_KEYS) {
  const row = document.createElement("label");
  row.className = "row";
  const input = document.createElement("input");
  input.type = "range";
  input.min = "-1.5";
  input.max = "1.5";
  input.step = "0.01";
  const out = document.createElement("output");
  row.append(key, input, out);
  input.addEventListener("input", () => {
    overrides[key] = Number(input.value);
  });
  input.addEventListener("dblclick", () => {
    delete overrides[key];
  });
  sliders.set(key, { input, out });
  panel.append(row);
}
refreshChips();

let frames = 0;
let lastStats = performance.now();
let cost = 0;
// Synthetic speech envelope: syllables at ~5 Hz with phrase pauses.
function voiceLevel(t: number): number {
  const phrase = Math.sin(t * 0.0011) > -0.3 ? 1 : 0;
  const syll = Math.max(0, Math.sin(t * 0.031) * 0.6 + Math.sin(t * 0.017) * 0.4);
  return phrase * syll;
}

function loop(now: number): void {
  avatar.setSnapshot(snapshot());
  avatar.setPlaying(talking);
  avatar.setLevel(talking ? voiceLevel(now) : 0);
  const t0 = performance.now();
  const { params } = avatar.frame(now, (p) => ({ ...p, ...overrides }));
  cost += performance.now() - t0;
  frames += 1;
  for (const [key, el] of sliders) {
    if (overrides[key] === undefined) el.input.value = String(params[key]);
    el.out.value = params[key].toFixed(2);
  }
  if (now - lastStats > 1000 && statsEl) {
    const fps = (frames * 1000) / (now - lastStats);
    statsEl.textContent = `${fps.toFixed(1)} fps · ${(cost / frames).toFixed(1)} ms/frame · ${quality}`;
    (window as unknown as { __avatarStats?: unknown }).__avatarStats = {
      fps,
      frameMs: cost / frames,
    };
    frames = 0;
    cost = 0;
    lastStats = now;
  }
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
