/** The join section: searchable room list, mode and eagerness, and a custom-URL form. */

import { type Api, ApiError, type JoinRequest } from "./api";
import { byId, h, type Notify } from "./dom";
import { filterRooms } from "./helpers";
import type { Room } from "./model";

const MAX_ROWS = 100;

const MODE_HINT: Record<JoinRequest["mode"], string> = {
  meeting: "Meeting: leaves on its own when the room empties.",
  resident: "Resident: stays until you tell it to leave.",
};

export interface JoinPanel {
  setRooms(rooms: Room[], platforms: string[]): void;
  /** URLs of meetings the persona is in now, so their rows show as joined. */
  setLive(urls: Set<string>): void;
}

export function initJoin(api: Api, notify: Notify, joined: () => void): JoinPanel {
  const filter = byId("room-filter", HTMLInputElement);
  const list = byId("rooms", HTMLUListElement);
  const slider = byId("join-eagerness", HTMLInputElement);
  const sliderValue = byId("join-eagerness-value", HTMLOutputElement);
  const hint = byId("mode-hint", HTMLElement);
  const form = byId("custom-form", HTMLFormElement);
  const platformSelect = byId("custom-platform", HTMLSelectElement);
  const urlInput = byId("custom-url", HTMLInputElement);
  const customButton = byId("custom-join", HTMLButtonElement);

  let rooms: Room[] = [];
  let live = new Set<string>();
  let busy = false;
  let renderedKey = "";

  const mode = (): JoinRequest["mode"] => {
    const picked = document.querySelector<HTMLInputElement>('input[name="mode"]:checked');
    return picked?.value === "meeting" ? "meeting" : "resident";
  };

  function renderHint(): void {
    hint.textContent = MODE_HINT[mode()];
  }

  async function join(platform: string, url: string): Promise<boolean> {
    if (busy) return false;
    busy = true;
    setBusy(true);
    try {
      // A link joins directly; anything else is the meeting in words, found on the page.
      const link = /^https?:\/\//i.test(url);
      const where = link ? { url } : { url: "", goal: url.slice(0, 120) };
      await api.join({ platform, ...where, mode: mode(), eagerness: Number(slider.value) });
      joined();
      return true;
    } catch (err) {
      notify(`Could not join: ${err instanceof ApiError ? err.message : "error"}`, {
        sticky: true,
      });
      return false;
    } finally {
      busy = false;
      setBusy(false);
    }
  }

  function setBusy(on: boolean): void {
    for (const button of list.querySelectorAll("button"))
      button.disabled = on || button.dataset.joined === "1";
    customButton.disabled = on;
  }

  function render(force = false): void {
    const matches = filterRooms(rooms, filter.value);
    const key = JSON.stringify([filter.value, matches.length, [...live].sort()]);
    if (!force && key === renderedKey) return;
    renderedKey = key;
    const rows = matches.slice(0, MAX_ROWS).map((room) => {
      const inMeeting = live.has(room.url);
      const button = h(
        "button",
        { type: "button", class: "join" },
        inMeeting ? "In meeting" : "Join",
      );
      button.dataset.joined = inMeeting ? "1" : "0";
      button.disabled = inMeeting || busy;
      button.addEventListener("click", () => void join(room.platform, room.url));
      return h(
        "li",
        { class: "room" },
        h(
          "div",
          { class: "room-text" },
          h("div", { class: "room-name" }, room.name),
          h("div", { class: "room-url" }, `${room.platform} · ${room.url}`),
        ),
        button,
      );
    });
    if (matches.length > MAX_ROWS) {
      rows.push(
        h("li", { class: "more" }, `${matches.length - MAX_ROWS} more: keep typing to narrow`),
      );
    }
    if (rows.length === 0) {
      rows.push(
        h("li", { class: "more" }, rooms.length ? "No room matches." : "No rooms configured."),
      );
    }
    list.replaceChildren(...rows);
  }

  filter.addEventListener("input", () => render());
  slider.addEventListener("input", () => {
    sliderValue.textContent = slider.value;
  });
  for (const radio of document.querySelectorAll('input[name="mode"]')) {
    radio.addEventListener("change", renderHint);
  }
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const url = urlInput.value.trim();
    if (!url || !platformSelect.value) return;
    void join(platformSelect.value, url).then((ok) => {
      if (ok) urlInput.value = "";
    });
  });
  renderHint();

  return {
    setRooms(nextRooms, platforms) {
      rooms = nextRooms;
      const chosen = platformSelect.value;
      platformSelect.replaceChildren(...platforms.map((p) => h("option", { value: p }, p)));
      if (platforms.includes(chosen)) platformSelect.value = chosen;
      render(true);
    },
    setLive(urls) {
      live = urls;
      render();
    },
  };
}
