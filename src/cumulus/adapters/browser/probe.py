"""A read-only look at a meeting page, for finding selectors on a new or changed app.

It reports what an operator needs to write a platform's selectors: the controls
(buttons and their labels/state), the media elements, which WebRTC client the app
uses, and every element drawn with a green outline (how apps show who is speaking).
It never reads text typed by people (no inputs, no chat), only control labels.
"""

from __future__ import annotations

from typing import Any

from playwright.async_api import Page

PROBE_JS = """() => {
  const clip = (s, n = 60) => String(s ?? "").replace(/\\s+/g, " ").trim().slice(0, n);
  const path = (el) => {
    const out = [];
    for (let n = el, i = 0; n && n !== document.body && i < 4; n = n.parentElement, i++) {
      const cls = String(n.className || "").split(/\\s+/).filter(Boolean).slice(0, 2).join(".");
      out.unshift(n.tagName.toLowerCase() + (cls ? "." + cls : ""));
    }
    return out.join(" > ");
  };
  const visible = (el) => {
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  };
  const sel = "button, [role=button], [aria-pressed], [role=switch]";
  const controls = [...document.querySelectorAll(sel)]
    .filter(visible).slice(0, 120).map((el) => ({
      text: clip(el.innerText, 40), aria: clip(el.getAttribute("aria-label")),
      title: clip(el.getAttribute("title")), pressed: el.getAttribute("aria-pressed"),
      checked: el.getAttribute("aria-checked"), disabled: !!el.disabled,
      data: [...el.attributes].filter((a) => a.name.startsWith("data-")).slice(0, 4)
        .map((a) => a.name + "=" + clip(a.value, 30)),
      path: path(el),
    }));
  const media = [...document.querySelectorAll("audio, video")].slice(0, 32).map((el) => {
    const s = el.srcObject; const r = el.getBoundingClientRect();
    return { tag: el.tagName.toLowerCase(), w: Math.round(r.width), h: Math.round(r.height),
      paused: el.paused, muted: el.muted,
      tracks: s instanceof MediaStream
        ? s.getTracks().map((t) => t.kind + (t.enabled ? "" : ":off")) : [] };
  });
  const green = (css) => (css.match(/rgba?\\([^)]*\\)/g) || []).some((c) => {
    const [r, g, b, a = 1] = c.replace(/[^0-9.,]/g, "").split(",").map(Number);
    return a > 0.3 && g >= 120 && g > r * 1.4 && g > b * 1.2;
  });
  const outlined = [];
  for (const el of document.querySelectorAll("body *")) {
    if (outlined.length >= 30) break;
    const s = getComputedStyle(el);
    const lines = [s.boxShadow, s.outlineStyle !== "none" ? s.outlineColor : "",
      s.borderTopStyle !== "none" && parseFloat(s.borderTopWidth) > 0 ? s.borderTopColor : ""];
    if (visible(el) && lines.some(green))
      outlined.push({ path: path(el), text: clip(el.innerText, 40) });
  }
  const known = /livekit|daily|agora|twilio|janus|mediasoup|jitsi|vonage|opentok|chime|zoom/i;
  const stacks = Object.keys(window).filter((k) => known.test(k)).slice(0, 20);
  const host = (s) => {
    try { return new URL(s.src).host; } catch { return ""; }
  };
  const scripts = [...new Set([...document.scripts].map(host).filter(Boolean))];
  return { url: location.origin + location.pathname, controls, media, outlined, stacks, scripts };
}"""


async def probe(page: Page) -> dict[str, Any]:
    result = await page.evaluate(PROBE_JS)
    return dict(result) if isinstance(result, dict) else {}
