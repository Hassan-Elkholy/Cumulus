/** Pure helpers: no DOM, no network. Everything here is unit-tested. */

import type { NotesStatus, Room, TranscriptLine, TranscriptPage } from "./model";

/** Rooms matching every whitespace-separated term of `query` (name, platform or URL). */
export function filterRooms(rooms: readonly Room[], query: string): Room[] {
  const terms = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (terms.length === 0) return [...rooms];
  return rooms.filter((room) => {
    const haystack = `${room.name} ${room.platform} ${room.url}`.toLowerCase();
    return terms.every((term) => haystack.includes(term));
  });
}

/** The name of a configured room for this URL, or the URL itself. */
export function roomLabel(url: string, rooms: readonly Room[]): string {
  return rooms.find((room) => room.url === url)?.name ?? url;
}

export interface TranscriptUpdate {
  /** The server's line counter went backwards: drop what is shown and start over from 0. */
  reset: boolean;
  append: TranscriptLine[];
  /** Lines already shown, as they are now (the persona's line is revised when cut off). */
  revise: TranscriptLine[];
  next: number;
}

/** Polls re-read this many recent lines, so a line revised after it was shown updates. */
export const REVISE_WINDOW = 12;

/** Where the next poll starts: a little before the cursor, to pick up revisions. */
export function pollFrom(cursor: number): number {
  return Math.max(0, cursor - REVISE_WINDOW);
}

/**
 * Decide what a poll from `pollFrom(cursor)` means: lines at or past the cursor are new,
 * earlier ones are the latest version of lines already shown. If the counter went backwards
 * (the session was replaced or the service restarted), the cursor is stale and showing the
 * page would duplicate or mix transcripts, so ask for a full reload.
 */
export function planTranscript(cursor: number, page: TranscriptPage): TranscriptUpdate {
  if (page.next < cursor) return { reset: true, append: [], revise: [], next: 0 };
  return {
    reset: false,
    append: page.lines.filter((l) => l.n >= cursor),
    revise: page.lines.filter((l) => l.n < cursor),
    next: page.next,
  };
}

/** True when the view is at (or within `slack` px of) the bottom, so new lines should follow. */
export function isPinnedToBottom(
  scrollTop: number,
  clientHeight: number,
  scrollHeight: number,
  slack = 24,
): boolean {
  return scrollHeight - (scrollTop + clientHeight) <= slack;
}

/** HH:MM:SS in local time from an ISO timestamp; empty when it does not parse. */
export function formatClock(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  const two = (n: number): string => String(n).padStart(2, "0");
  return `${two(date.getHours())}:${two(date.getMinutes())}:${two(date.getSeconds())}`;
}

const DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/** "Mon 9 Nov, 09:30" in local time; empty when it does not parse. */
export function formatWhen(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  const two = (n: number): string => String(n).padStart(2, "0");
  const day = `${DAYS[date.getDay()]} ${date.getDate()} ${MONTHS[date.getMonth()]}`;
  return `${day}, ${two(date.getHours())}:${two(date.getMinutes())}`;
}

/** "29 min", "1 h 5 min" or "under a minute" between two ISO times; empty if unknown. */
export function formatDuration(startIso: string, endIso: string | null): string {
  if (!endIso) return "";
  const ms = new Date(endIso).getTime() - new Date(startIso).getTime();
  if (!Number.isFinite(ms) || ms < 0) return "";
  const minutes = Math.round(ms / 60000);
  if (minutes < 1) return "under a minute";
  if (minutes < 60) return `${minutes} min`;
  const rest = minutes % 60;
  return rest ? `${Math.floor(minutes / 60)} h ${rest} min` : `${Math.floor(minutes / 60)} h`;
}

/** "Nova spoke 3 times"; without a name, "spoke 3 times". */
export function spokeText(persona: string, count: number): string {
  return `${persona ? `${persona} ` : ""}spoke ${count} ${count === 1 ? "time" : "times"}`;
}

/** Plain wording for the notes state: "Posting to #standup…", "Posted to #standup ✓". */
export function notesText(notes: NotesStatus): string {
  const where = notes.channel ? ` to #${notes.channel}` : "";
  if (notes.state === "posting") return `Posting${where}…`;
  return notes.state === "posted" ? `Posted${where} ✓` : `Posting${where} failed`;
}

/** A readable message from an error body: `{error}` from our API or FastAPI's `{detail}`. */
export function errorMessage(body: unknown, status: number): string {
  if (typeof body === "object" && body !== null) {
    const record = body as Record<string, unknown>;
    if (typeof record.error === "string" && record.error) return record.error;
    const detail = record.detail;
    if (typeof detail === "string" && detail) return detail;
    if (Array.isArray(detail)) {
      const parts = detail.map((item) => {
        if (typeof item !== "object" || item === null) return "";
        const entry = item as Record<string, unknown>;
        const where = Array.isArray(entry.loc) ? entry.loc.slice(1).join(".") : "";
        const what = typeof entry.msg === "string" ? entry.msg : "invalid";
        return where ? `${where}: ${what}` : what;
      });
      const text = parts.filter(Boolean).join("; ");
      if (text) return text;
    }
  }
  return `request failed (${status})`;
}

/** Keep a Map's insertion order sorted for stable card order: oldest session first. */
export function bySessionStart<T extends { startedAt: string; id: string }>(items: T[]): T[] {
  return [...items].sort(
    (a, b) => a.startedAt.localeCompare(b.startedAt) || a.id.localeCompare(b.id),
  );
}
