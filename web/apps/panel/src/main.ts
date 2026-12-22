/**
 * Operator panel: join meetings, watch them live, and above all stop the persona talking.
 * The token arrives in the URL fragment (never sent to any server), is kept for this tab only,
 * and is dropped from the address bar.
 */
import { Api, ApiError } from "./api";
import { SessionCard } from "./card";
import { byId, createNotifier, h } from "./dom";
import {
  bySessionStart,
  formatDuration,
  formatWhen,
  notesText,
  roomLabel,
  spokeText,
} from "./helpers";
import { initJoin } from "./join";
import type { BrainStatus, HomeStatus, Room, SessionStatus } from "./model";

const STORAGE_KEY = "cumulus.panel.token";
const SESSIONS_POLL_MS = 1500;
const HISTORY_POLL_MS = 20_000;
const ROOMS_RETRY_MS = 5000;

const gate = byId("gate", HTMLElement);
const gateForm = byId("gate-form", HTMLFormElement);
const gateInput = byId("gate-token", HTMLInputElement);
const gateMessage = byId("gate-message", HTMLElement);
const app = byId("app", HTMLElement);
const connection = byId("conn", HTMLElement);
const stopAll = byId("stop-all", HTMLButtonElement);
const signOutButton = byId("sign-out", HTMLButtonElement);
const sessionsHost = byId("sessions", HTMLElement);
const emptyNote = byId("empty", HTMLElement);
const historyList = byId("history-list", HTMLUListElement);
const historySummary = byId("history-summary", HTMLElement);
const notify = createNotifier(byId("alerts", HTMLElement));
const homeBox = byId("home", HTMLElement);
const homeText = byId("home-text", HTMLElement);
const homeToggle = byId("home-toggle", HTMLButtonElement);
let home: HomeStatus | null = null;
const brainBox = byId("brain", HTMLElement);
const brainUse = byId("brain-use", HTMLSelectElement);

function readStored(): string {
  try {
    return sessionStorage.getItem(STORAGE_KEY) ?? "";
  } catch {
    return "";
  }
}

function writeStored(token: string): void {
  try {
    if (token) sessionStorage.setItem(STORAGE_KEY, token);
    else sessionStorage.removeItem(STORAGE_KEY);
  } catch {
    // Storage can be blocked (private window); the token then lives in memory only.
  }
}

/** Take `#token=...` from the address bar, remember it, and remove it from the URL. */
function takeFragmentToken(): string {
  const fromHash = new URLSearchParams(location.hash.slice(1)).get("token") ?? "";
  if (location.hash) history.replaceState(null, "", location.pathname + location.search);
  if (fromHash) writeStored(fromHash);
  return fromHash;
}

let token = takeFragmentToken() || readStored();
let generation = 0; // bumped on every sign-in and sign-out; stale loops notice and stop
let rooms: Room[] = [];
let roomsLoaded = false;

const api = new Api(
  new URL("../v1/", location.href),
  () => token,
  () => signOut("The service rejected the token. Enter it again."),
);

const cards = new Map<string, SessionCard>();
const join = initJoin(api, notify, () => void refreshSessions());

function label(url: string): string {
  return roomLabel(url, rooms);
}

// -- gate ---------------------------------------------------------------------------------

function showGate(message: string): void {
  app.hidden = true;
  gate.hidden = false;
  stopAll.hidden = true;
  signOutButton.hidden = true;
  connection.hidden = true;
  gateMessage.textContent = message;
  gateInput.value = "";
  gateInput.focus();
  document.title = "Meeting control";
}

function signOut(message: string): void {
  generation += 1;
  historyKey = "";
  token = "";
  writeStored("");
  for (const card of cards.values()) card.dispose();
  cards.clear();
  sessionsHost.replaceChildren();
  showGate(message);
}

gateForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const entered = gateInput.value.trim();
  if (!entered) return;
  token = entered;
  void start();
});

signOutButton.addEventListener("click", () => signOut("Signed out."));

// -- polling ------------------------------------------------------------------------------

function setConnection(ok: boolean, detail = ""): void {
  connection.hidden = false;
  connection.textContent = ok ? "Connected" : `Offline: ${detail}`;
  connection.className = ok ? "conn conn-ok" : "conn conn-bad";
}

function reconcile(sessions: SessionStatus[]): void {
  const live = bySessionStart(sessions.filter((s) => s.state !== "ended"));
  const seen = new Set(live.map((s) => s.id));
  for (const [id, card] of cards) {
    if (!seen.has(id)) {
      card.dispose();
      card.el.remove();
      cards.delete(id);
      void refreshHistory();
    }
  }
  for (const status of live) {
    const existing = cards.get(status.id);
    if (existing) {
      existing.update(status);
    } else {
      const card = new SessionCard(status, {
        api,
        notify,
        label,
        changed: () => void refreshSessions(),
      });
      cards.set(status.id, card);
    }
  }
  // Keep card order stable (oldest first) without rebuilding cards.
  live.forEach((status, index) => {
    const card = cards.get(status.id);
    if (card && sessionsHost.children[index] !== card.el)
      sessionsHost.insertBefore(card.el, sessionsHost.children[index] ?? null);
  });
  emptyNote.hidden = cards.size > 0;
  stopAll.hidden = cards.size === 0;
  join.setLive(new Set(live.map((s) => s.url)));
  document.title = cards.size > 0 ? `Meeting control (${cards.size} live)` : "Meeting control";
}

function renderHome(status: HomeStatus): void {
  home = status;
  homeBox.hidden = !status.configured;
  homeText.textContent = !status.enabled
    ? `Home: ${status.name} (not returning there)`
    : status.there
      ? `At home: ${status.name}`
      : `Home: ${status.name} (goes back there after meetings)`;
  homeToggle.textContent = status.enabled ? "Stop returning home" : "Go home";
}

homeToggle.addEventListener("click", async () => {
  homeToggle.disabled = true;
  try {
    renderHome(await api.home({ enabled: !home?.enabled }));
  } catch (err) {
    notify(`Home: ${err instanceof ApiError ? err.message : "error"}`);
  } finally {
    homeToggle.disabled = false;
  }
});

function renderBrain(status: BrainStatus): void {
  const names = Object.keys(status.choices);
  brainBox.hidden = names.length < 2;
  if (document.activeElement === brainUse) return; // don't fight the operator's pick
  const key = names.map((n) => `${n}=${status.choices[n]}`).join("|");
  if (brainUse.dataset.key !== key) {
    brainUse.replaceChildren(
      ...names.map((n) => h("option", { value: n }, `${n}: ${status.choices[n]}`)),
    );
    brainUse.dataset.key = key;
  }
  brainUse.value = status.use;
}

brainUse.addEventListener("change", async () => {
  brainUse.disabled = true;
  try {
    renderBrain(await api.brain({ use: brainUse.value }));
    notify(`Brain: ${brainUse.value}`, { kind: "info" });
  } catch (err) {
    notify(`Brain: ${err instanceof ApiError ? err.message : "error"}`);
  } finally {
    brainUse.disabled = false;
  }
});

async function refreshSessions(): Promise<void> {
  const mine = generation;
  try {
    const sessions = await api.sessions();
    if (mine !== generation) return;
    setConnection(true);
    reconcile(sessions);
    renderHome(await api.home());
    renderBrain(await api.brain());
  } catch (err) {
    if (mine !== generation) return;
    if (err instanceof ApiError && err.status === 401) return; // signOut already ran
    setConnection(false, err instanceof Error ? err.message : "error");
  }
}

async function refreshRooms(): Promise<void> {
  const mine = generation;
  try {
    const result = await api.rooms();
    if (mine !== generation) return;
    rooms = result.rooms;
    roomsLoaded = true;
    join.setRooms(rooms, result.platforms);
    for (const card of cards.values()) card.relabel();
  } catch {
    // retried by the polling loop
  }
}

let historyKey = "";

/** Notes for a meeting the persona has left: pick a channel, post. */
function pastNotes(s: SessionStatus): HTMLElement | string {
  if (!s.notesChannels.length) return "";
  const channel = h(
    "select",
    { "aria-label": "Channel for notes" },
    ...s.notesChannels.map((c) => h("option", { value: c }, `#${c}`)),
  );
  const kind = h(
    "select",
    { "aria-label": "What to post" },
    h("option", { value: "both" }, "Summary + transcript"),
    h("option", { value: "summary" }, "Summary"),
    h("option", { value: "transcript" }, "Transcript"),
  );
  const post = h("button", { type: "button", class: "secondary" }, "Post notes");
  post.addEventListener("click", () => {
    post.disabled = true;
    const what = kind.value as "summary" | "transcript" | "both";
    api
      .notes(s.id, channel.value, what)
      .then(() => notify(`Posting notes to #${channel.value}…`))
      .catch((err: unknown) =>
        notify(`Could not post notes: ${err instanceof ApiError ? err.message : "failed"}`, {
          sticky: true,
        }),
      )
      .finally(() => {
        post.disabled = false;
      });
  });
  return h("div", { class: "row notes" }, channel, kind, post);
}

async function refreshHistory(): Promise<void> {
  const mine = generation;
  try {
    const ended = (await api.history()).reverse();
    if (mine !== generation) return;
    historySummary.textContent = `History (${ended.length})`;
    const key = JSON.stringify(
      ended.map((s) => [s.id, s.notes?.state, s.notes?.at, s.persona, s.replies, s.endedAt]),
    );
    if (key === historyKey) return; // unchanged: keep any picker the user is using
    historyKey = key;
    const rows = ended.map((s) =>
      h(
        "li",
        { class: "past" },
        h("div", { class: "past-title" }, label(s.url)),
        h(
          "div",
          { class: "past-sub" },
          [
            [formatWhen(s.startedAt), formatDuration(s.startedAt, s.endedAt)]
              .filter(Boolean)
              .join(" · "),
            s.mode,
            spokeText(s.persona, s.replies),
            s.endReason ?? s.state,
          ]
            .filter(Boolean)
            .join(" · "),
        ),
        ...(s.notes
          ? [h("div", { class: `notes-state ${s.notes.state}` }, notesText(s.notes))]
          : []),
        pastNotes(s),
      ),
    );
    historyList.replaceChildren(
      ...(rows.length ? rows : [h("li", { class: "past" }, "Nothing yet.")]),
    );
  } catch {
    // history is a convenience; the live view carries the connection status
  }
}

async function loop(
  mine: number,
  task: () => Promise<void>,
  everyMs: number,
  immediate = true,
): Promise<void> {
  if (!immediate) await new Promise((resolve) => setTimeout(resolve, everyMs));
  while (mine === generation) {
    await task();
    await new Promise((resolve) => setTimeout(resolve, everyMs));
  }
}

async function start(): Promise<void> {
  generation += 1;
  const mine = generation;
  gate.hidden = true;
  app.hidden = false;
  signOutButton.hidden = false;
  writeStored(token);
  await refreshSessions();
  if (mine !== generation) return;
  void refreshRooms();
  void loop(mine, refreshSessions, SESSIONS_POLL_MS, false);
  void loop(mine, refreshHistory, HISTORY_POLL_MS);
  void loop(
    mine,
    async () => {
      if (!roomsLoaded) await refreshRooms();
    },
    ROOMS_RETRY_MS,
  );
}

// -- stop talking -------------------------------------------------------------------------

async function stopEverything(): Promise<void> {
  const live = [...cards.values()];
  if (live.length === 0) return;
  const results = await Promise.all(live.map((card) => card.hush()));
  const failed = results.filter((r) => r !== null).length;
  if (failed === 0) {
    notify(`Stopped talking in ${live.length} meeting${live.length === 1 ? "" : "s"}`, {
      kind: "info",
    });
  }
}

stopAll.addEventListener("click", () => void stopEverything());
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !event.repeat) void stopEverything();
});

if (token) void start();
else showGate("");
