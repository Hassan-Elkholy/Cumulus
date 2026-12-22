import { describe, expect, it } from "vitest";
import {
  bySessionStart,
  errorMessage,
  filterRooms,
  formatClock,
  formatDuration,
  formatWhen,
  isPinnedToBottom,
  notesText,
  planTranscript,
  pollFrom,
  REVISE_WINDOW,
  roomLabel,
  spokeText,
} from "../src/helpers";
import { parseSession, parseTranscript, type Room } from "../src/model";

const ROOMS: Room[] = [
  { name: "Daily scrum", platform: "tandem", url: "https://app.tandem.chat/r/scrum" },
  { name: "Design review", platform: "tandem", url: "https://app.tandem.chat/r/design" },
  { name: "Mock room", platform: "mock", url: "http://127.0.0.1:9000/room" },
];

describe("filterRooms", () => {
  it("returns everything for an empty query", () => {
    expect(filterRooms(ROOMS, "  ")).toHaveLength(3);
  });
  it("matches name, platform and url, case-insensitively", () => {
    expect(filterRooms(ROOMS, "SCRUM").map((r) => r.name)).toEqual(["Daily scrum"]);
    expect(filterRooms(ROOMS, "mock").map((r) => r.name)).toEqual(["Mock room"]);
    expect(filterRooms(ROOMS, "r/design").map((r) => r.name)).toEqual(["Design review"]);
  });
  it("needs every term to match", () => {
    expect(filterRooms(ROOMS, "tandem design").map((r) => r.name)).toEqual(["Design review"]);
    expect(filterRooms(ROOMS, "tandem nothing")).toEqual([]);
  });
});

describe("roomLabel", () => {
  it("uses the configured name, else the URL", () => {
    expect(roomLabel(ROOMS[0]?.url ?? "", ROOMS)).toBe("Daily scrum");
    expect(roomLabel("https://other.example/x", ROOMS)).toBe("https://other.example/x");
  });
});

describe("planTranscript", () => {
  const line = (n: number, text = "hi") => ({
    n,
    at: "",
    speaker: "A",
    text,
    self: false,
    unsaid: "",
  });
  it("appends new lines and advances the cursor", () => {
    expect(planTranscript(2, { next: 4, lines: [line(2), line(3)] })).toEqual({
      reset: false,
      append: [line(2), line(3)],
      revise: [],
      next: 4,
    });
  });
  it("hands back re-read lines as revisions, not new lines", () => {
    const cut = line(1, "First [cut off]");
    expect(planTranscript(3, { next: 4, lines: [line(0), cut, line(2), line(3)] })).toEqual({
      reset: false,
      append: [line(3)],
      revise: [line(0), cut, line(2)],
      next: 4,
    });
  });
  it("asks for a full reload when the counter goes backwards", () => {
    expect(planTranscript(10, { next: 3, lines: [line(2)] })).toEqual({
      reset: true,
      append: [],
      revise: [],
      next: 0,
    });
  });
  it("polls from a little before the cursor", () => {
    expect(pollFrom(3)).toBe(0);
    expect(pollFrom(40)).toBe(40 - REVISE_WINDOW);
  });
});

describe("isPinnedToBottom", () => {
  it("follows only when at the bottom", () => {
    expect(isPinnedToBottom(700, 300, 1000)).toBe(true);
    expect(isPinnedToBottom(690, 300, 1000)).toBe(true);
    expect(isPinnedToBottom(400, 300, 1000)).toBe(false);
  });
});

describe("formatClock", () => {
  it("formats an ISO time and tolerates junk", () => {
    expect(formatClock("2026-01-01T09:05:07")).toBe("09:05:07");
    expect(formatClock("not a time")).toBe("");
    expect(formatClock("")).toBe("");
  });
});

describe("errorMessage", () => {
  it("prefers our {error}", () => {
    expect(errorMessage({ error: "url not allowed" }, 409)).toBe("url not allowed");
  });
  it("flattens FastAPI validation details", () => {
    const body = { detail: [{ loc: ["body", "eagerness"], msg: "Input should be <= 10" }] };
    expect(errorMessage(body, 422)).toBe("eagerness: Input should be <= 10");
  });
  it("falls back to the status", () => {
    expect(errorMessage(null, 500)).toBe("request failed (500)");
    expect(errorMessage("<html>", 502)).toBe("request failed (502)");
  });
});

describe("bySessionStart", () => {
  it("orders oldest first, ties by id", () => {
    const sorted = bySessionStart([
      { id: "b", startedAt: "2026-01-01T10:00:00" },
      { id: "c", startedAt: "2026-01-01T09:00:00" },
      { id: "a", startedAt: "2026-01-01T10:00:00" },
    ]);
    expect(sorted.map((s) => s.id)).toEqual(["c", "a", "b"]);
  });
});

describe("parsers", () => {
  it("reads a session status and ignores junk", () => {
    const status = parseSession({
      id: "s1",
      platform: "tandem",
      url: "https://x/y",
      mode: "meeting",
      state: "live",
      eagerness: 2,
      muted: false,
      speaking: true,
      participants: 2,
      participant_names: ["A", 5, "B"],
      started_at: "2026-01-01T10:00:00+00:00",
      end_reason: null,
      utterances_heard: 3,
      replies: 1,
      recent_decisions: [{ at: "t", rule: "addressee", respond: true }, "junk"],
    });
    expect(status?.participantNames).toEqual(["A", "B"]);
    expect(status?.decisions).toEqual([
      { at: "t", rule: "addressee", respond: true, pReply: null },
    ]);
    expect(parseSession({ platform: "x" })).toBeNull();
    expect(parseSession(null)).toBeNull();
  });
  it("reads a transcript page and keeps text as plain data", () => {
    const page = parseTranscript({
      next: 2,
      lines: [
        { at: "t", speaker: "<img src=x onerror=alert(1)>", text: "<b>hi</b>", self: false },
        { at: "t", speaker: "Nova", text: "hello", self: true },
        42,
      ],
    });
    expect(page.next).toBe(2);
    expect(page.lines).toHaveLength(2);
    expect(page.lines[0]?.text).toBe("<b>hi</b>");
    expect(page.lines[1]?.self).toBe(true);
  });
});

describe("history wording", () => {
  it("shows date and clock, and the duration when the end is known", () => {
    expect(formatWhen("2026-11-09T09:30:00")).toBe("Mon 9 Nov, 09:30");
    expect(formatWhen("junk")).toBe("");
    expect(formatDuration("2026-11-09T09:30:00", "2026-11-09T09:59:10")).toBe("29 min");
    expect(formatDuration("2026-11-09T09:30:00", "2026-11-09T10:35:00")).toBe("1 h 5 min");
    expect(formatDuration("2026-11-09T09:30:00", "2026-11-09T09:30:20")).toBe("under a minute");
    expect(formatDuration("2026-11-09T09:30:00", null)).toBe("");
  });
  it("says who spoke, with or without a name", () => {
    expect(spokeText("Nova", 3)).toBe("Nova spoke 3 times");
    expect(spokeText("Nova", 1)).toBe("Nova spoke 1 time");
    expect(spokeText("", 0)).toBe("spoke 0 times");
  });
  it("words the notes progress", () => {
    const at = "2026-11-09T09:30:00";
    expect(notesText({ state: "posting", channel: "standup", at })).toBe("Posting to #standup…");
    expect(notesText({ state: "posted", channel: "standup", at })).toBe("Posted to #standup ✓");
    expect(notesText({ state: "failed", channel: "standup", at })).toBe(
      "Posting to #standup failed",
    );
  });
  it("reads the new status fields and ignores a bad notes state", () => {
    const base = { id: "a", persona: "Nova", room_muted: true, ended_at: "2026-11-09T10:00:00" };
    const s = parseSession({ ...base, notes: { state: "posted", channel: "x", at: "t" } });
    expect(s?.persona).toBe("Nova");
    expect(s?.roomMuted).toBe(true);
    expect(s?.notes?.state).toBe("posted");
    expect(parseSession({ ...base, notes: { state: "weird" } })?.notes).toBeNull();
  });
});
