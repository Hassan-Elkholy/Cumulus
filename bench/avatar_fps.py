"""Avatar render speed in headless Chromium with CPU WebGL (SwiftShader).

This is the bot host's situation: no GPU. Needs the studio dev server running
(`pnpm --dir web/apps/studio dev`). Run:

    uv run python -m bench.avatar_fps [--url http://127.0.0.1:5180] [--seconds 8]
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

from playwright.async_api import async_playwright

CHROME_ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--disable-gpu"]


async def measure(url: str, seconds: float, chrome: str | None) -> dict[str, object]:
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(executable_path=chrome, headless=True, args=CHROME_ARGS)
        page = await browser.new_page(viewport={"width": 1280, "height": 900})
        await page.goto(url)
        await page.wait_for_function("window.__avatarStats !== undefined", timeout=30_000)
        renderer = await page.evaluate(
            """() => {
              const gl = document.createElement('canvas').getContext('webgl2');
              const ext = gl && gl.getExtension('WEBGL_debug_renderer_info');
              return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : 'unknown';
            }"""
        )
        samples = []
        for _ in range(int(seconds)):
            await asyncio.sleep(1)
            samples.append(await page.evaluate("window.__avatarStats"))
        await browser.close()
    fps = [s["fps"] for s in samples]
    return {
        "url": url,
        "renderer": renderer,
        "when": datetime.now(UTC).isoformat(timespec="seconds"),
        "fps_min": round(min(fps), 1),
        "fps_mean": round(sum(fps) / len(fps), 1),
        "frame_ms_mean": round(sum(s["frameMs"] for s in samples) / len(samples), 2),
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:5180")
    ap.add_argument("--seconds", type=float, default=8)
    ap.add_argument("--chrome", default="/usr/bin/google-chrome")
    ap.add_argument("--out", type=Path, default=Path("docs/benchmarks"))
    args = ap.parse_args()
    results = []
    for query in ("?quality=low", "?quality=low&state=speaking&talk=1", "?quality=high"):
        results.append(await measure(args.url + "/" + query, args.seconds, args.chrome))
        print(json.dumps(results[-1]))
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    (args.out / f"avatar_fps_{stamp}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
