/**
 * A fake meeting app for contract tests. It behaves like a WebRTC meeting from
 * the bot's point of view:
 * - "Join" asks for camera + mic via getUserMedia.
 * - Our media is sent over a loopback RTCPeerConnection to a fake remote peer,
 *   which measures what it receives (`window.mockMeeting.stats()`).
 * - Every remote participant arrives as its own audio track on its own
 *   loopback RTCPeerConnection, like an SFU with one track per peer.
 * - The DOM shows participants and an active-speaker marker.
 * Tests drive it through `window.mockMeeting`.
 */

interface Participant {
  name: string;
  osc: OscillatorNode;
  gain: GainNode;
  pcs: [RTCPeerConnection, RTCPeerConnection];
}

const $ = <T extends HTMLElement>(sel: string): T => {
  const el = document.querySelector<T>(sel);
  if (!el) throw new Error(`missing ${sel}`);
  return el;
};

const room = new URLSearchParams(location.search).get("room") ?? "standup";
const ctx = new AudioContext();
const participants = new Map<string, Participant>();
const speaking = new Set<string>();
let local: MediaStream | null = null;
const remoteStats = { audioRms: 0, audioPeak: 0, videoFrames: 0, videoWidth: 0 };
let outbound: [RTCPeerConnection, RTCPeerConnection] | null = null;

async function loopback(
  stream: MediaStream,
  onTrack: (t: MediaStreamTrack) => void,
): Promise<[RTCPeerConnection, RTCPeerConnection]> {
  const a = new RTCPeerConnection();
  const b = new RTCPeerConnection();
  a.onicecandidate = (e) => e.candidate && void b.addIceCandidate(e.candidate);
  b.onicecandidate = (e) => e.candidate && void a.addIceCandidate(e.candidate);
  b.ontrack = (e) => onTrack(e.track);
  for (const t of stream.getTracks()) a.addTrack(t, stream);
  await a.setLocalDescription(await a.createOffer());
  await b.setRemoteDescription(a.localDescription as RTCSessionDescriptionInit);
  await b.setLocalDescription(await b.createAnswer());
  await a.setRemoteDescription(b.localDescription as RTCSessionDescriptionInit);
  return [a, b];
}

function renderParticipants(): void {
  const ul = $("#participants");
  ul.replaceChildren(
    ...[...participants.keys()].map((name) => {
      const li = document.createElement("li");
      li.dataset.participant = name;
      li.textContent = name;
      li.classList.toggle("speaking", speaking.has(name));
      return li;
    }),
  );
}

async function addParticipant(name: string): Promise<void> {
  if (participants.has(name)) return;
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  gain.gain.value = 0;
  const dest = ctx.createMediaStreamDestination();
  osc.connect(gain).connect(dest);
  osc.start();
  // Their track arrives on the *receiving* side of a loopback, i.e. as a remote track.
  const pcs = await loopback(dest.stream, (track) => {
    const sink = new Audio();
    sink.srcObject = new MediaStream([track]);
    sink.muted = true;
    void sink.play().catch(() => undefined);
  });
  participants.set(name, { name, osc, gain, pcs });
  renderParticipants();
}

function removeParticipant(name: string): void {
  const p = participants.get(name);
  if (!p) return;
  p.osc.stop();
  for (const pc of p.pcs) pc.close();
  participants.delete(name);
  renderParticipants();
}

async function speak(name: string, seconds = 1.5, freq = 220): Promise<void> {
  const p = participants.get(name);
  if (!p) throw new Error(`no participant ${name}`);
  speaking.add(name);
  renderParticipants();
  p.osc.frequency.value = freq;
  p.gain.gain.setTargetAtTime(0.4, ctx.currentTime, 0.01);
  await new Promise((r) => setTimeout(r, seconds * 1000));
  p.gain.gain.setTargetAtTime(0, ctx.currentTime, 0.01);
  speaking.delete(name);
  renderParticipants();
}

/** Play a recorded file as if `name` said it (real speech for end-to-end tests). */
async function speakFile(name: string, url: string): Promise<void> {
  const p = participants.get(name);
  if (!p) throw new Error(`no participant ${name}`);
  const data = await (await fetch(url)).arrayBuffer();
  const buffer = await ctx.decodeAudioData(data);
  const src = ctx.createBufferSource();
  src.buffer = buffer;
  src.connect(p.gain);
  p.osc.disconnect();
  p.gain.gain.setTargetAtTime(1, ctx.currentTime, 0.01);
  speaking.add(name);
  renderParticipants();
  await new Promise<void>((resolve) => {
    src.onended = () => resolve();
    src.start();
  });
  p.gain.gain.setTargetAtTime(0, ctx.currentTime, 0.01);
  p.osc.connect(p.gain);
  speaking.delete(name);
  renderParticipants();
}

function measureRemote(track: MediaStreamTrack): void {
  if (track.kind === "audio") {
    const src = ctx.createMediaStreamSource(new MediaStream([track]));
    const an = ctx.createAnalyser();
    an.fftSize = 2048;
    src.connect(an);
    const buf = new Float32Array(an.fftSize);
    const sink = new Audio();
    sink.srcObject = new MediaStream([track]);
    sink.muted = true;
    void sink.play().catch(() => undefined);
    setInterval(() => {
      an.getFloatTimeDomainData(buf);
      let s = 0;
      for (const v of buf) s += v * v;
      const rms = Math.sqrt(s / buf.length);
      remoteStats.audioRms = rms;
      remoteStats.audioPeak = Math.max(remoteStats.audioPeak, rms);
    }, 50);
  } else {
    const video = document.createElement("video");
    video.muted = true;
    video.srcObject = new MediaStream([track]);
    void video.play().catch(() => undefined);
    const tick = (): void => {
      remoteStats.videoFrames += 1;
      remoteStats.videoWidth = video.videoWidth;
      video.requestVideoFrameCallback(tick);
    };
    video.requestVideoFrameCallback(tick);
  }
}

async function join(): Promise<void> {
  if (ctx.state === "suspended") await ctx.resume();
  local = await navigator.mediaDevices.getUserMedia({ audio: true, video: true });
  $<HTMLVideoElement>("#self").srcObject = local;
  outbound = await loopback(local, measureRemote);
  $("#room-title").textContent = `Room ${room}`;
  await addParticipant("Ana");
  await addParticipant("Sam");
  document.body.dataset.view = "room";
  // ?speak=<file>&speaker=<name>&after=<seconds>: someone says a recording after joining.
  const q = new URLSearchParams(location.search);
  const file = q.get("speak");
  if (file && /^[\w.-]+$/.test(file)) {
    const who = q.get("speaker") ?? "Ana";
    setTimeout(
      () => void speakFile(who, file).catch(() => undefined),
      1000 * Number(q.get("after") ?? 3),
    );
  }
}

function leave(): void {
  for (const name of [...participants.keys()]) removeParticipant(name);
  for (const t of local?.getTracks() ?? []) t.stop();
  for (const pc of outbound ?? []) pc.close();
  outbound = null;
  local = null;
  document.body.dataset.view = "lobby";
}

$("#join").addEventListener("click", () => void join());
$("#leave").addEventListener("click", leave);

Object.assign(window, {
  mockMeeting: {
    addParticipant,
    removeParticipant,
    setParticipants: async (names: string[]) => {
      for (const n of [...participants.keys()]) if (!names.includes(n)) removeParticipant(n);
      for (const n of names) await addParticipant(n);
    },
    speak,
    speakFile,
    kick: leave,
    stats: () => ({ ...remoteStats, participants: [...participants.keys()] }),
  },
});
