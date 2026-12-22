"""Transcribe the same clips with several speech-to-text models, side by side.

    uv run python bench/stt_compare.py CLIPS_DIR --model parakeet-ultra \
        --model cumulus-stt-whisper-turbo --hints "Nova, Ana, Bob"

Clips are WAV files (the decision log at level "full" keeps one per line). With
--hints, models that take a prompt (Whisper) get those words as context: names
and the persona's name are what speech recognition gets wrong most. Read the output
side by side; there is no reference text to score against.
"""

from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path

import httpx

from cumulus.config.secrets import load_secrets
from cumulus.config.settings import DEFAULT_CONFIG_DIR, load_settings


async def run(clips: list[Path], models: list[str], hints: str, base: str) -> None:
    key = load_secrets(DEFAULT_CONFIG_DIR / "secrets.env").get("GPUSTACK_API_KEY")
    headers = {"Authorization": f"Bearer {key.get_secret_value()}"} if key else {}
    timings: dict[str, list[float]] = {m: [] for m in models}
    async with httpx.AsyncClient(timeout=60) as http:
        for clip in clips:
            print(f"\n# {clip.name}")
            for model in models:
                data = {"model": model, "language": "en", "response_format": "json"}
                if hints:
                    data["prompt"] = hints
                t = time.monotonic()
                resp = await http.post(
                    f"{base}/audio/transcriptions",
                    headers=headers,
                    data=data,
                    files={"file": (clip.name, clip.read_bytes(), "audio/wav")},
                )
                timings[model].append(time.monotonic() - t)
                text = resp.json().get("text", "") if resp.status_code == 200 else resp.status_code
                print(f"  {model[:28]:<28} {str(text).strip()[:160]}")
    for model, ts in timings.items():
        ts.sort()
        print(f"{model}: p50 {ts[len(ts) // 2] * 1000:.0f} ms")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", type=Path)
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--hints", default="")
    ap.add_argument("--base", help="OpenAI-compatible base URL (default: the `gpu` endpoint)")
    args = ap.parse_args()
    base = args.base or str(
        load_settings(DEFAULT_CONFIG_DIR / "config.yaml").endpoints["gpu"].base_url
    )
    clips = sorted(args.clips.glob("*.wav"))
    asyncio.run(run(clips, args.model, args.hints, base.rstrip("/")))


if __name__ == "__main__":
    main()
