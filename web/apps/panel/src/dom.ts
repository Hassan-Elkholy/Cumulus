/**
 * DOM helpers. Everything rendered from the API goes through `h` or `textContent`: text becomes
 * Text nodes, never markup. Transcript and participant names come from strangers in a meeting.
 */

export type Child = Node | string | null;

export function h<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  attrs: Record<string, string> = {},
  ...children: Child[]
): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  for (const [name, value] of Object.entries(attrs)) el.setAttribute(name, value);
  for (const child of children) if (child !== null) el.append(child);
  return el;
}

export function byId<T extends HTMLElement>(id: string, type: { new (): T }): T {
  const el = document.getElementById(id);
  if (!(el instanceof type)) throw new Error(`#${id} is missing from the page`);
  return el;
}

export interface NoticeOptions {
  /** Stay until dismissed. Used for failures the operator must not miss. */
  sticky?: boolean;
  kind?: "error" | "info";
}

export type Notify = (message: string, options?: NoticeOptions) => void;

const MAX_NOTICES = 4;

export function createNotifier(host: HTMLElement): Notify {
  return (message, options = {}) => {
    const kind = options.kind ?? "error";
    for (const existing of Array.from(host.children)) {
      if (existing.textContent?.startsWith(message)) existing.remove();
    }
    const close = h(
      "button",
      { type: "button", class: "alert-close", "aria-label": "Dismiss" },
      "×",
    );
    const notice = h("div", { class: `alert alert-${kind}` }, h("span", {}, message), close);
    close.addEventListener("click", () => notice.remove());
    host.append(notice);
    while (host.children.length > MAX_NOTICES) host.firstElementChild?.remove();
    if (!options.sticky) setTimeout(() => notice.remove(), kind === "error" ? 10_000 : 4000);
  };
}
