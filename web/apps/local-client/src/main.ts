/**
 * Local client: your microphone in, the persona's voice and avatar out, over
 * the same message protocol as the in-meeting bridge.
 */
import { createAvatar } from "@cumulus/avatar";
import { IN_RATE, WORKLET_SOURCE } from "@cumulus/inject/downsample";
import { VoicePlayer } from "@cumulus/inject/player";
import {
  encodePcm16,
  type PageMessage,
  PROTOCOL_VERSION,
  parseCoreMessage,
} from "@cumulus/protocol";

const canvas = document.querySelector<HTMLCanvasElement>("#avatar");
const button = document.querySelector<HTMLButtonElement>("#start");
const status = document.querySelector<HTMLElement>("#status");
if (!canvas || !button || !status) throw new Error("markup missing");

// The token arrives in the URL fragment (never sent to any server); drop it from the address bar.
const fragment = new URLSearchParams(location.hash.slice(1));
const token = fragment.get("token") ?? "";
const palette = fragment.get("palette");
history.replaceState(null, "", location.pathname);

const avatar = createAvatar(canvas, {
  width: canvas.width,
  height: canvas.height,
  quality: "high",
  ...(palette ? { palette } : {}),
});
const level = new Float32Array(1024);
let analyser: AnalyserNode | null = null;

function draw(t: number): void {
  if (analyser) {
    analyser.getFloatTimeDomainData(level);
    let sum = 0;
    for (const v of level) sum += v * v;
    avatar.setLevel(Math.min(1, Math.sqrt(sum / level.length) * 5));
  }
  avatar.frame(t);
  requestAnimationFrame(draw);
}
requestAnimationFrame(draw);

function setStatus(text: string): void {
  if (status) status.textContent = text;
}

async function start(): Promise<void> {
  if (!button) return;
  button.disabled = true;
  if (!token) {
    setStatus("Missing token: open the exact link printed by the service.");
    return;
  }
  const ctx = new AudioContext({ sampleRate: IN_RATE, latencyHint: "interactive" });
  analyser = ctx.createAnalyser();
  analyser.fftSize = 1024;
  analyser.connect(ctx.destination);

  const ws = new WebSocket(`ws://${location.host}/ws`);
  const send = (msg: PageMessage): void => {
    if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg));
  };
  const player = new VoicePlayer(ctx, analyser, (playing, id) => {
    avatar.setPlaying(playing);
    send(id === undefined ? { t: "playback", playing } : { t: "playback", playing, id });
  });

  ws.onopen = () => {
    ws.send(token);
    send({ t: "hello", v: PROTOCOL_VERSION });
    setStatus("Connected. Say the persona's name to talk to it.");
  };
  ws.onclose = (e) => setStatus(`Disconnected (${e.code}). Reload to reconnect.`);
  ws.onmessage = (e: MessageEvent<string>) => {
    let raw: unknown;
    try {
      raw = JSON.parse(e.data);
    } catch {
      return;
    }
    const msg = parseCoreMessage(raw);
    if (!msg) return;
    if (msg.t === "say") player.say(msg);
    else if (msg.t === "flush") player.flush();
    else if (msg.t === "pause") player.pause();
    else if (msg.t === "resume") player.resume();
    else if (msg.t === "avatar") avatar.setSnapshot(msg);
    else if (msg.t === "palette") avatar.setPalette(msg.name);
  };

  const mic = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  const url = URL.createObjectURL(new Blob([WORKLET_SOURCE], { type: "text/javascript" }));
  await ctx.audioWorklet.addModule(url);
  URL.revokeObjectURL(url);
  const node = new AudioWorkletNode(ctx, "cumulus-capture");
  let seq = 0;
  node.port.onmessage = (e: MessageEvent<ArrayBuffer>) =>
    send({ t: "audio", stream: "mic", seq: seq++, pcm: encodePcm16(new Int16Array(e.data)) });
  ctx.createMediaStreamSource(mic).connect(node);
}

button.addEventListener("click", () => {
  start().catch((err: unknown) => {
    const denied = err instanceof DOMException && err.name === "NotAllowedError";
    setStatus(
      denied
        ? "Microphone blocked: allow it for this page to talk. You can still hear the persona."
        : `Could not start: ${String(err)}`,
    );
  });
});
