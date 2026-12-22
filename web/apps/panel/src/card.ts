/** One live session: status, the Stop button, controls, live transcript and decision drawer. */

import { type Api, ApiError } from "./api";
import { h, type Notify } from "./dom";
import { formatClock, isPinnedToBottom, notesText, planTranscript, pollFrom } from "./helpers";
import type { Decision, SessionStatus, Task, TranscriptLine } from "./model";

const TRANSCRIPT_POLL_MS = 1000;
const MAX_DOM_LINES = 600; // keep the page light in a long meeting; the server keeps the rest
const EAGERNESS_DEBOUNCE_MS = 350;
const EAGERNESS_HOLD_MS = 2500; // after the last drag, ignore server values for this long

export interface CardHooks {
  api: Api;
  notify: Notify;
  label: (url: string) => string;
  /** Ask the owner to refresh the session list soon (after a leave, say). */
  changed: () => void;
}

/** Seconds talked over before the voice pauses, offered in the panel. */
const PAUSE_AFTER_CHOICES = [0.5, 0.8, 1.2, 1.6, 2, 3];

export class SessionCard {
  readonly el: HTMLElement;
  readonly id: string;

  private disposed = false;
  private cursor = 0;
  private pinned = true;
  private eagerTimer: ReturnType<typeof setTimeout> | undefined;
  private eagerHoldUntil = 0;
  private decisionKey = "";
  private current: SessionStatus;

  private readonly title = h("h3", { class: "title" });
  private readonly sub = h("div", { class: "sub" });
  private readonly badge = h("span", { class: "badge" });
  private readonly dot = h("span", { class: "dot", "aria-hidden": "true" });
  private readonly speakText = h("span", { class: "speak-text" });
  private readonly people = h("span", { class: "people" });
  private readonly names = h("div", { class: "names" });
  private readonly stop = h("button", { type: "button", class: "stop" }, "Stop talking");
  private readonly speakNow = h(
    "button",
    {
      type: "button",
      class: "speak",
      title: "Say what the conversation is waiting for, now",
    },
    "Speak",
  );
  private readonly mute = h("button", { type: "button", class: "secondary" }, "Mute");
  private readonly interrupt = h("button", {
    type: "button",
    class: "secondary",
    title: "Off: talking over it never pauses it; only “stop”, “wait” or a line for it does",
  });
  private readonly pauseAfter = h("select", {
    "aria-label": "How long talking over it before it pauses",
    title: "How long someone talks over it (speech, not noise) before its voice pauses",
  });
  private readonly lineEls = new Map<number, HTMLElement>();
  private readonly leave = h("button", { type: "button", class: "secondary leave" }, "Leave");
  private readonly slider = h("input", {
    type: "range",
    min: "0",
    max: "10",
    step: "0.5",
    "aria-label": "Eagerness",
  });
  private readonly sliderValue = h("output", { class: "eager-value" });
  private readonly log = h("div", {
    class: "transcript",
    role: "log",
    "aria-live": "off",
    tabindex: "0",
  });
  private readonly jump = h("button", { type: "button", class: "jump", hidden: "" }, "New lines ↓");
  private readonly color = h("select", { "aria-label": "Avatar color" });
  private colorsKey = "";
  private readonly notesChannel = h("select", {
    "aria-label": "Channel for notes",
  });
  private readonly notesKind = h(
    "select",
    { "aria-label": "What to post" },
    h("option", { value: "summary" }, "Summary"),
    h("option", { value: "both" }, "Summary + transcript"),
    h("option", { value: "transcript" }, "Transcript"),
  );
  private readonly notesState = h("div", { class: "notes-state", role: "status", hidden: "" });
  private readonly muteText = h("span", {}, "Muted by someone in the call");
  private readonly unmuteCall = h(
    "button",
    { type: "button", class: "secondary" },
    "Unmute in call",
  );
  private readonly muteError = h("div", { class: "banner-error", hidden: "" });
  private readonly muteBanner = h(
    "div",
    { class: "banner", role: "alert", hidden: "" },
    h("div", { class: "row" }, this.muteText, this.unmuteCall),
    this.muteError,
  );
  private readonly handNote = h(
    "div",
    { class: "hint", hidden: "" },
    '✋ Has something to add: it speaks if someone invites it ("go ahead", or its name).',
  );
  private readonly notesPost = h("button", { type: "button", class: "secondary" }, "Post notes");
  private readonly notesRow = h(
    "div",
    { class: "row notes", hidden: "" },
    this.notesChannel,
    this.notesKind,
    this.notesPost,
  );
  private channelsKey = "";
  private readonly tasks = h("ul", { class: "tasks" });
  private readonly tasksBox = h(
    "details",
    { class: "debug", hidden: "" },
    h("summary", {}, "Background work"),
    this.tasks,
  );
  private tasksKey = "";
  private readonly decisions = h("ul", { class: "decisions" });
  private readonly decisionSummary = h("summary", {}, "Why it spoke or stayed quiet");

  constructor(
    status: SessionStatus,
    private readonly hooks: CardHooks,
  ) {
    this.id = status.id;
    this.current = status;
    this.el = h(
      "article",
      { class: "card" },
      h(
        "header",
        { class: "card-head" },
        h("div", { class: "head-text" }, this.title, this.sub),
        this.badge,
      ),
      h("div", { class: "status-row" }, this.dot, this.speakText, this.people),
      this.names,
      this.muteBanner,
      this.handNote,
      this.stop,
      h("div", { class: "row" }, this.speakNow, this.mute, this.leave),
      h("div", { class: "row" }, this.interrupt),
      h("label", { class: "eager" }, h("span", {}, "Pauses after"), this.pauseAfter),
      h("label", { class: "eager" }, h("span", {}, "Eagerness"), this.slider, this.sliderValue),
      h("label", { class: "eager" }, h("span", {}, "Color"), this.color),
      this.notesRow,
      this.notesState,
      this.tasksBox,
      h("div", { class: "transcript-wrap" }, this.log, this.jump),
      h("details", { class: "debug" }, this.decisionSummary, this.decisions),
    );

    this.stop.addEventListener("click", () => void this.hush());
    this.mute.addEventListener("click", () => void this.toggleMute());
    this.speakNow.addEventListener("click", () => void this.askToSpeak());
    this.interrupt.addEventListener("click", () => void this.toggleInterruptible());
    for (const s of PAUSE_AFTER_CHOICES)
      this.pauseAfter.append(h("option", { value: String(s) }, `${s} s talked over`));
    this.pauseAfter.addEventListener("change", () => void this.changePauseAfter());
    this.leave.addEventListener("click", () => void this.leaveMeeting());
    this.notesPost.addEventListener("click", () => void this.postNotes());
    this.unmuteCall.addEventListener("click", () => void this.unmuteInCall());
    this.color.addEventListener("change", () => void this.changeColor());
    this.slider.addEventListener("input", () => this.eagernessInput());
    this.log.addEventListener("scroll", () => {
      this.pinned = isPinnedToBottom(
        this.log.scrollTop,
        this.log.clientHeight,
        this.log.scrollHeight,
      );
      if (this.pinned) this.jump.hidden = true;
    });
    this.jump.addEventListener("click", () => {
      this.pinned = true;
      this.jump.hidden = true;
      this.log.scrollTop = this.log.scrollHeight;
    });

    this.update(status);
    void this.pollTranscript();
  }

  dispose(): void {
    this.disposed = true;
    clearTimeout(this.eagerTimer);
  }

  /** Stop talking now. Resolves to an error message, or null when the service accepted it. */
  async hush(): Promise<string | null> {
    this.stop.disabled = true;
    this.stop.textContent = "Stopping…";
    try {
      await this.hooks.api.hush(this.id);
      this.stop.textContent = "Stopped";
      return null;
    } catch (err) {
      const message = err instanceof ApiError ? err.message : "stop failed";
      this.hooks.notify(`Could not stop ${this.hooks.label(this.current.url)}: ${message}`, {
        sticky: true,
      });
      this.stop.textContent = "Stop talking";
      return message;
    } finally {
      setTimeout(() => {
        this.stop.textContent = "Stop talking";
        this.stop.disabled = this.current.state === "ended";
      }, 900);
    }
  }

  /** Re-render with the current status (the room list may have arrived since). */
  relabel(): void {
    this.update(this.current);
  }

  update(status: SessionStatus): void {
    this.current = status;
    const label = this.hooks.label(status.url);
    this.title.textContent = label;
    this.sub.textContent = [status.platform, status.mode, label === status.url ? "" : status.url]
      .filter(Boolean)
      .join(" · ");
    this.badge.textContent = status.endReason
      ? `${status.state}: ${status.endReason}`
      : status.state;
    this.badge.className = `badge badge-${status.state}`;
    this.el.dataset.state = status.state;

    const speaking = status.speaking && !status.muted;
    this.dot.className = `dot${speaking ? " dot-speaking" : ""}${status.muted ? " dot-muted" : ""}`;
    this.speakText.textContent = status.muted ? "Muted" : speaking ? "Speaking" : "Quiet";
    this.people.textContent = `${status.participants} in the room`;
    this.names.textContent = status.participantNames.join(", ");

    const over = status.state === "ended";
    this.stop.disabled = over;
    this.mute.disabled = over;
    this.speakNow.disabled = over || status.muted;
    this.interrupt.disabled = over;
    this.interrupt.textContent = status.interruptible
      ? "Talking over it pauses it: on"
      : "Talking over it pauses it: off";
    this.interrupt.setAttribute("aria-pressed", String(status.interruptible));
    this.pauseAfter.disabled = over || !status.interruptible;
    if (document.activeElement !== this.pauseAfter) {
      const known = PAUSE_AFTER_CHOICES.includes(status.pauseAfterS);
      if (!known)
        this.pauseAfter.append(
          h("option", { value: String(status.pauseAfterS) }, `${status.pauseAfterS} s talked over`),
        );
      this.pauseAfter.value = String(status.pauseAfterS);
    }
    this.leave.disabled = over || status.state === "leaving";
    this.mute.textContent = status.muted ? "Unmute" : "Mute";
    this.renderChannels(status.notesChannels);
    this.renderNotesState(status);
    this.muteBanner.hidden = status.roomMuted === false || over;
    this.handNote.hidden = !status.handRaised || over;
    if (!status.roomMuted) this.muteError.hidden = true;
    this.renderColors(status.palettes);
    this.renderTasks(status.tasks);
    this.mute.setAttribute("aria-pressed", String(status.muted));

    if (Date.now() >= this.eagerHoldUntil) {
      this.slider.value = String(status.eagerness);
      this.sliderValue.textContent = String(status.eagerness);
    }
    this.renderDecisions(status.decisions);
  }

  private renderDecisions(decisions: Decision[]): void {
    const key = JSON.stringify(decisions);
    if (key === this.decisionKey) return;
    this.decisionKey = key;
    this.decisionSummary.textContent = `Why it spoke or stayed quiet (${decisions.length})`;
    const rows = [...decisions].reverse().map((d) => {
      const p = d.pReply === null ? "" : ` p=${d.pReply}`;
      const verdict = d.respond ? "spoke" : "quiet";
      return h(
        "li",
        { class: d.respond ? "spoke" : "" },
        h("time", {}, formatClock(d.at)),
        h("span", { class: "rule" }, d.rule),
        h("span", {}, `${verdict}${p}`),
      );
    });
    this.decisions.replaceChildren(...rows);
  }

  private renderTasks(tasks: Task[]): void {
    const key = JSON.stringify(tasks);
    if (key === this.tasksKey) return;
    this.tasksKey = key;
    this.tasksBox.hidden = tasks.length === 0;
    const working = tasks.filter((t) => t.state === "working").length;
    if (working > 0) this.tasksBox.open = true;
    this.tasks.replaceChildren(
      ...tasks.map((t) =>
        h(
          "li",
          { class: `task ${t.state}` },
          h(
            "strong",
            {},
            t.state === "working" ? (t.asked ? "Asked: " : "On its own: ") : `${t.state}: `,
          ),
          t.task,
          t.result ? h("div", { class: "result" }, t.result) : "",
        ),
      ),
    );
  }

  private renderColors(palettes: string[]): void {
    const key = palettes.join(",");
    if (key === this.colorsKey) return;
    this.colorsKey = key;
    this.color.replaceChildren(
      h("option", { value: "" }, "Change color…"),
      ...palettes.map((p) => h("option", { value: p }, p)),
    );
  }

  private async changeColor(): Promise<void> {
    const palette = this.color.value;
    if (!palette) return;
    try {
      await this.hooks.api.patch(this.id, { palette });
      this.hooks.notify(`Color: ${palette}`);
    } catch (err) {
      const message = err instanceof ApiError ? err.message : "failed";
      this.hooks.notify(`Could not change color: ${message}`, { sticky: true });
    }
  }

  private renderChannels(channels: string[]): void {
    const key = channels.join("\n");
    if (key === this.channelsKey) return;
    this.channelsKey = key;
    this.notesChannel.replaceChildren(...channels.map((c) => h("option", { value: c }, `#${c}`)));
    this.notesRow.hidden = channels.length === 0;
  }

  private renderNotesState(status: SessionStatus): void {
    this.notesState.hidden = status.notes === null;
    if (status.notes === null) return;
    this.notesState.textContent = notesText(status.notes);
    this.notesState.dataset.state = status.notes.state;
  }

  private async unmuteInCall(): Promise<void> {
    this.unmuteCall.disabled = true;
    this.muteError.hidden = true;
    try {
      if (await this.hooks.api.unmuteInCall(this.id)) {
        this.muteBanner.hidden = true; // the next poll confirms
      } else {
        this.muteError.textContent = "Could not unmute: try the mic button in the call.";
        this.muteError.hidden = false;
      }
    } catch (err) {
      this.muteError.textContent = `Could not unmute: ${err instanceof ApiError ? err.message : "error"}`;
      this.muteError.hidden = false;
    } finally {
      this.unmuteCall.disabled = false;
    }
  }

  private async postNotes(): Promise<void> {
    const channel = this.notesChannel.value;
    const kind = this.notesKind.value as "summary" | "transcript" | "both";
    if (!channel) return;
    this.notesPost.disabled = true;
    try {
      await this.hooks.api.notes(this.id, channel, kind);
      this.hooks.notify(`Posting notes to #${channel}…`);
    } catch (err) {
      const message = err instanceof ApiError ? err.message : "posting failed";
      this.hooks.notify(`Could not post notes: ${message}`, { sticky: true });
    } finally {
      this.notesPost.disabled = false;
    }
  }

  private async toggleMute(): Promise<void> {
    this.mute.disabled = true;
    try {
      const status = await this.hooks.api.patch(this.id, {
        muted: !this.current.muted,
      });
      if (status) this.update(status);
    } catch (err) {
      this.hooks.notify(`Mute failed: ${err instanceof ApiError ? err.message : "error"}`);
    } finally {
      this.mute.disabled = this.current.state === "ended";
    }
  }

  private async askToSpeak(): Promise<void> {
    this.speakNow.disabled = true;
    try {
      await this.hooks.api.speak(this.id);
    } catch (err) {
      this.hooks.notify(`Speak failed: ${err instanceof ApiError ? err.message : "error"}`);
    } finally {
      setTimeout(() => {
        this.speakNow.disabled = this.current.state === "ended" || this.current.muted;
      }, 1500);
    }
  }

  private async toggleInterruptible(): Promise<void> {
    this.interrupt.disabled = true;
    try {
      const change = { interruptible: !this.current.interruptible };
      const status = await this.hooks.api.patch(this.id, change);
      if (status) this.update(status);
    } catch (err) {
      this.hooks.notify(`Not changed: ${err instanceof ApiError ? err.message : "error"}`);
    } finally {
      this.interrupt.disabled = this.current.state === "ended";
    }
  }

  private async changePauseAfter(): Promise<void> {
    try {
      const status = await this.hooks.api.patch(this.id, {
        pause_after_s: Number(this.pauseAfter.value),
      });
      if (status) this.update(status);
    } catch (err) {
      this.hooks.notify(`Not changed: ${err instanceof ApiError ? err.message : "error"}`);
    }
  }

  private async leaveMeeting(): Promise<void> {
    const label = this.hooks.label(this.current.url);
    if (!window.confirm(`Leave "${label}"?`)) return;
    this.leave.disabled = true;
    try {
      await this.hooks.api.leave(this.id);
      this.hooks.notify(`Leaving ${label}`, { kind: "info" });
      this.hooks.changed();
    } catch (err) {
      this.leave.disabled = false;
      this.hooks.notify(`Leave failed: ${err instanceof ApiError ? err.message : "error"}`, {
        sticky: true,
      });
    }
  }

  private eagernessInput(): void {
    const value = Number(this.slider.value);
    this.sliderValue.textContent = String(value);
    this.eagerHoldUntil = Date.now() + EAGERNESS_HOLD_MS;
    clearTimeout(this.eagerTimer);
    this.eagerTimer = setTimeout(() => void this.sendEagerness(value), EAGERNESS_DEBOUNCE_MS);
  }

  private async sendEagerness(value: number): Promise<void> {
    try {
      await this.hooks.api.patch(this.id, { eagerness: value });
    } catch (err) {
      this.eagerHoldUntil = 0; // let the next poll show the real value
      this.hooks.notify(
        `Eagerness not changed: ${err instanceof ApiError ? err.message : "error"}`,
      );
    }
  }

  private async pollTranscript(): Promise<void> {
    while (!this.disposed) {
      try {
        const page = await this.hooks.api.transcript(this.id, pollFrom(this.cursor));
        if (this.disposed) return;
        const plan = planTranscript(this.cursor, page);
        if (plan.reset) {
          this.log.replaceChildren();
          this.lineEls.clear();
        }
        this.cursor = plan.next;
        this.revise(plan.revise);
        this.append(plan.append);
      } catch {
        // The sessions poll owns connection status and auth; just try again.
      }
      await new Promise((resolve) => setTimeout(resolve, TRANSCRIPT_POLL_MS));
    }
  }

  /** A line as people heard it; a cut-off line shows where it stopped and what was left. */
  private renderLine(line: TranscriptLine): HTMLElement {
    const cut = line.text.endsWith("[cut off]");
    const heard = cut ? line.text.slice(0, -"[cut off]".length).trim() : line.text;
    const said = cut
      ? h(
          "span",
          {},
          heard,
          h("span", { class: "cut" }, " ✂ cut off "),
          line.unsaid ? h("s", { class: "unsaid", title: "Not said" }, line.unsaid) : "",
        )
      : h("span", {}, line.text);
    const cls = `line${line.self ? " self" : ""}${cut ? " was-cut" : ""}`;
    return h(
      "div",
      { class: cls },
      h("time", {}, formatClock(line.at)),
      h("b", {}, line.speaker),
      said,
    );
  }

  private revise(lines: TranscriptLine[]): void {
    for (const line of lines) {
      const old = this.lineEls.get(line.n);
      if (old === undefined || old.dataset.key === key(line)) continue;
      const el = this.renderLine(line);
      el.dataset.key = key(line);
      old.replaceWith(el);
      this.lineEls.set(line.n, el);
    }
  }

  private append(lines: TranscriptLine[]): void {
    if (lines.length === 0) return;
    const stick = this.pinned;
    for (const line of lines) {
      const el = this.renderLine(line);
      el.dataset.key = key(line);
      this.lineEls.set(line.n, el);
      this.log.append(el);
    }
    while (this.log.childElementCount > MAX_DOM_LINES) this.log.firstElementChild?.remove();
    for (const [n, el] of this.lineEls) if (!el.isConnected) this.lineEls.delete(n);
    if (stick) this.log.scrollTop = this.log.scrollHeight;
    else this.jump.hidden = false;
  }
}

function key(line: TranscriptLine): string {
  return `${line.text}\u0000${line.unsaid}`;
}
