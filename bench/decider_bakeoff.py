"""Score decision models on labelled meeting moments (ADR-0007).

    uv run python bench/decider_bakeoff.py EVAL.jsonl --model NAME --format h2o [--base URL]

EVAL.jsonl rows: {"q": "reply|overlap|english|goodbye", "id": ..., "state": {...},
"label": "true|false|<choice value>"}. Real meeting text stays out of this repo; keep
the file next to your private data. Prints accuracy, Brier score, expected calibration
error and latency per question, plus the misses.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path
from typing import Any

import httpx

from cumulus.config.secrets import load_secrets
from cumulus.config.settings import DEFAULT_CONFIG_DIR, load_settings
from cumulus.gate.decider import Answer, DecisionError, YesNo
from cumulus.gate.logprob_decider import FORMATS, LogprobDecider
from cumulus.gate.questions import BY_NAME


def _probs(q: str, answer: Answer) -> dict[str, float]:
    if isinstance(BY_NAME[q], YesNo):
        p = answer.probability or 0.0
        return {"true": p, "false": 1 - p}
    return dict(answer.probabilities or {})


def _ece(pairs: list[tuple[float, bool]], bins: int = 10) -> float:
    total = 0.0
    for b in range(bins):
        inside = [
            (p, ok)
            for p, ok in pairs
            if b / bins <= p < (b + 1) / bins or (b == bins - 1 and p == 1)
        ]
        if inside:
            conf = statistics.fmean(p for p, _ in inside)
            acc = statistics.fmean(1.0 if ok else 0.0 for _, ok in inside)
            total += len(inside) / len(pairs) * abs(conf - acc)
    return total


async def run(rows: list[dict[str, Any]], model: str, fmt: str, base: str, conc: int) -> None:
    key = load_secrets(DEFAULT_CONFIG_DIR / "secrets.env").get("GPUSTACK_API_KEY")
    async with httpx.AsyncClient() as http:
        decider = LogprobDecider(http, base, model, key, fmt, timeout_s=30.0)
        gate = asyncio.Semaphore(conc)

        async def one(row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, float] | None, float]:
            async with gate:
                for attempt in range(6):
                    t = time.monotonic()
                    try:
                        ans = await decider.decide(row["state"], {"x": BY_NAME[row["q"]]})
                    except DecisionError as exc:
                        if "429" in str(exc) and attempt < 5:  # the gateway's rate limit
                            await asyncio.sleep(2**attempt)
                            continue
                        print("error", row["id"], exc)
                        return row, None, time.monotonic() - t
                    return row, _probs(row["q"], ans["x"]), time.monotonic() - t
                raise AssertionError("unreachable")

        await one(rows[0])  # warm-up (label check, prefix cache)
        results = await asyncio.gather(*(one(r) for r in rows))
    print(f"\n== {model} ({fmt}) ==")
    for q in BY_NAME:
        mine = [(r, p, dt) for r, p, dt in results if r["q"] == q and p is not None]
        if not mine:
            continue
        ok = [max(p, key=p.__getitem__) == r["label"] for r, p, _ in mine]
        brier = statistics.fmean(
            sum((p.get(k, 0.0) - (1.0 if k == r["label"] else 0.0)) ** 2 for k in p)
            for r, p, _ in mine
        )
        ece = _ece([(max(p.values()), hit) for (_, p, _), hit in zip(mine, ok, strict=True)])
        lat = sorted(dt for _, _, dt in mine)
        print(
            f"{q:8} n={len(mine):3} acc={statistics.fmean(ok):.3f} brier={brier:.3f} "
            f"ece={ece:.3f} p50={lat[len(lat) // 2] * 1000:.0f}ms"
        )
        for (r, p, _), hit in zip(mine, ok, strict=True):
            if not hit:
                best = max(p, key=p.__getitem__)
                latest = str(r["state"].get("latest", ""))[:70]
                print(
                    f"   miss {r['id']:>18} want={r['label']:<12} "
                    f"got={best}({p[best]:.2f}) | {latest}"
                )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("eval", type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--format", required=True, choices=sorted(FORMATS))
    ap.add_argument("--base", help="OpenAI-compatible base URL (default: the `gpu` endpoint)")
    ap.add_argument("--concurrency", type=int, default=2)
    args = ap.parse_args()
    base = args.base or str(
        load_settings(DEFAULT_CONFIG_DIR / "config.yaml").endpoints["gpu"].base_url
    )
    rows = [json.loads(line) for line in args.eval.read_text().splitlines() if line.strip()]
    asyncio.run(run(rows, args.model, args.format, base.rstrip("/"), args.concurrency))


if __name__ == "__main__":
    main()
