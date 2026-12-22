/** Shapes of the control API, narrowed from `unknown` at the boundary. */

export interface Room {
  name: string;
  platform: string;
  url: string;
}

export interface Decision {
  at: string;
  rule: string;
  respond: boolean;
  /** Decider probability, when the rule that fired computed one. */
  pReply: number | null;
}

export interface Task {
  task: string;
  state: string; // working | done | failed
  result: string;
  asked: boolean;
}

/** Progress of the last notes post: posting, then posted or failed. */
export interface NotesStatus {
  state: "posting" | "posted" | "failed";
  channel: string;
  at: string;
}

export interface SessionStatus {
  id: string;
  platform: string;
  url: string;
  mode: string;
  state: string;
  eagerness: number;
  muted: boolean;
  /** Someone in the call muted the persona's mic. */
  roomMuted: boolean;
  /** It has something to add and waits to be invited. */
  handRaised: boolean;
  /** The persona's name; empty if the service did not say. */
  persona: string;
  /** Off: talking over the persona never pauses it (only a stop phrase or a line for it). */
  interruptible: boolean;
  pauseAfterS: number;
  speaking: boolean;
  participants: number;
  participantNames: string[];
  notesChannels: string[];
  palettes: string[];
  tasks: Task[];
  startedAt: string;
  endReason: string | null;
  /** When the persona left; null while live (and for meetings kept before this was recorded). */
  endedAt: string | null;
  notes: NotesStatus | null;
  utterances: number;
  replies: number;
  decisions: Decision[];
}

export interface TranscriptLine {
  /** Stable line number: a line revised later (cut off) comes back with the same one. */
  n: number;
  at: string;
  speaker: string;
  text: string;
  self: boolean;
  /** The persona's own line when cut off: what it had still planned to say. */
  unsaid: string;
}

export interface TranscriptPage {
  next: number;
  lines: TranscriptLine[];
}

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function str(value: unknown, fallback = ""): string {
  return typeof value === "string" ? value : fallback;
}

function num(value: unknown, fallback = 0): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function list(value: unknown): unknown[] {
  return Array.isArray(value) ? value : [];
}

function parseDecision(value: unknown): Decision | null {
  if (!isRecord(value)) return null;
  const p = value.p_reply;
  return {
    at: str(value.at),
    rule: str(value.rule, "?"),
    respond: value.respond === true,
    pReply: typeof p === "number" && Number.isFinite(p) ? p : null,
  };
}

function parseNotes(value: unknown): NotesStatus | null {
  if (!isRecord(value)) return null;
  const state = value.state;
  if (state !== "posting" && state !== "posted" && state !== "failed") return null;
  return { state, channel: str(value.channel), at: str(value.at) };
}

export function parseSession(value: unknown): SessionStatus | null {
  if (!isRecord(value)) return null;
  const id = str(value.id);
  if (!id) return null;
  return {
    id,
    platform: str(value.platform),
    url: str(value.url),
    mode: str(value.mode),
    state: str(value.state, "unknown"),
    eagerness: num(value.eagerness),
    muted: value.muted === true,
    roomMuted: value.room_muted === true,
    handRaised: value.hand_raised === true,
    persona: str(value.persona),
    interruptible: value.interruptible !== false,
    pauseAfterS: num(value.pause_after_s, 1.2),
    speaking: value.speaking === true,
    participants: num(value.participants),
    participantNames: list(value.participant_names).filter(
      (n): n is string => typeof n === "string",
    ),
    notesChannels: list(value.notes_channels).filter(
      (n): n is string => typeof n === "string" && n !== "",
    ),
    palettes: list(value.palettes).filter((n): n is string => typeof n === "string" && n !== ""),
    tasks: list(value.tasks)
      .filter(isRecord)
      .map((t) => ({
        task: str(t.task),
        state: str(t.state),
        result: str(t.result),
        asked: t.asked === true,
      })),
    startedAt: str(value.started_at),
    endReason: typeof value.end_reason === "string" ? value.end_reason : null,
    endedAt: typeof value.ended_at === "string" ? value.ended_at : null,
    notes: parseNotes(value.notes),
    utterances: num(value.utterances_heard),
    replies: num(value.replies),
    decisions: list(value.recent_decisions)
      .map(parseDecision)
      .filter((d): d is Decision => d !== null),
  };
}

export function parseSessions(body: unknown, key = "sessions"): SessionStatus[] {
  if (!isRecord(body)) throw new Error("unexpected response");
  return list(body[key])
    .map(parseSession)
    .filter((s): s is SessionStatus => s !== null);
}

export function parseRooms(body: unknown): { rooms: Room[]; platforms: string[] } {
  if (!isRecord(body)) throw new Error("unexpected response");
  const rooms: Room[] = [];
  for (const raw of list(body.rooms)) {
    if (!isRecord(raw)) continue;
    const url = str(raw.url);
    if (url) rooms.push({ name: str(raw.name, url), platform: str(raw.platform), url });
  }
  return {
    rooms,
    platforms: list(body.platforms).filter((p): p is string => typeof p === "string"),
  };
}

export function parseTranscript(body: unknown): TranscriptPage {
  if (!isRecord(body)) throw new Error("unexpected response");
  const lines: TranscriptLine[] = [];
  for (const raw of list(body.lines)) {
    if (!isRecord(raw)) continue;
    lines.push({
      n: num(raw.n),
      at: str(raw.at),
      speaker: str(raw.speaker, "?"),
      text: str(raw.text),
      self: raw.self === true,
      unsaid: str(raw.unsaid),
    });
  }
  return { next: num(body.next), lines };
}

export interface BrainStatus {
  use: string;
  choices: Record<string, string>; // option name -> model
}

export function parseBrain(body: unknown): BrainStatus {
  if (!isRecord(body) || !isRecord(body.choices)) throw new Error("unexpected response");
  const choices: Record<string, string> = {};
  for (const [name, model] of Object.entries(body.choices)) choices[name] = str(model);
  return { use: str(body.use, "main"), choices };
}

export interface HomeStatus {
  configured: boolean;
  enabled: boolean;
  name: string;
  there: boolean;
}

export function parseHome(body: unknown): HomeStatus {
  if (!isRecord(body)) throw new Error("unexpected response");
  return {
    configured: body.configured === true,
    enabled: body.enabled === true,
    name: str(body.name, "Home"),
    there: body.there === true,
  };
}
