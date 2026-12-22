"""Deploy, inspect and scale down this project's experimental models on GPUStack.

Guard rails, for GPUStack servers shared with other people's work:
- Only models named `cumulus-*` can be created, changed or scaled.
- Only GPUs listed in --allow-gpu can be targeted, and only when no other
  people's model with replicas > 0 is pinned to that GPU (this project's own
  `cumulus-*` models may share one).
- Backends: only `cumulus-*` custom backends can be created or changed.
- Nothing else is ever modified.

    uv run python scripts/gpustack_models.py status
    uv run python scripts/gpustack_models.py deploy SPEC.json --allow-gpu <worker>:cuda:1
        [--share-with OTHER_MODEL]   (the owner allowed sharing that GPU; OTHER_MODEL is untouched)
    uv run python scripts/gpustack_models.py scale cumulus-NAME 0
    uv run python scripts/gpustack_models.py delete cumulus-NAME   (only at 0 replicas)
    uv run python scripts/gpustack_models.py backend BACKEND.json

The server is the `gpu` endpoint in config.yaml (its base_url without /v1), or
GPUSTACK_URL if set.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any

from cumulus.config.secrets import load_secrets
from cumulus.config.settings import DEFAULT_CONFIG_DIR, load_settings

PREFIX = "cumulus-"


def _base() -> str:
    url = os.environ.get("GPUSTACK_URL")
    if not url:
        endpoint = load_settings(DEFAULT_CONFIG_DIR / "config.yaml").endpoints.get("gpu")
        if endpoint is None:
            raise SystemExit("set GPUSTACK_URL or a `gpu` endpoint in config.yaml")
        url = str(endpoint.base_url)
    url = url.rstrip("/").removesuffix("/v1")
    if not url.startswith("https://"):
        raise SystemExit("the GPUStack URL must be https")
    return url


class Refused(SystemExit):
    def __init__(self, why: str) -> None:
        super().__init__(f"refused: {why}")


def _req(method: str, path: str, body: Any = None) -> Any:
    key = load_secrets(DEFAULT_CONFIG_DIR / "secrets.env").require("GPUSTACK_API_KEY")
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(  # noqa: S310 - https enforced in _base()
        _base() + path,
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {key.get_secret_value()}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as resp:  # noqa: S310
        raw = resp.read()
        return json.loads(raw) if raw else None


def _models() -> list[dict[str, Any]]:
    return list(_req("GET", "/v2/models?page=1&perPage=200")["items"])


def status() -> None:
    for m in _models():
        if m["name"].startswith(PREFIX):
            inst = _req("GET", f"/v2/model-instances?page=1&perPage=50&model_id={m['id']}")
            states = [(i.get("state"), (i.get("state_message") or "")[:160]) for i in inst["items"]]
            print(
                m["id"],
                m["name"],
                "replicas",
                m["replicas"],
                "ready",
                m.get("ready_replicas"),
                states,
            )


def deploy(
    spec_path: Path,
    allowed_gpus: set[str],
    share_with: set[str] | None = None,
    worker: str = "",
) -> None:
    spec: dict[str, Any] = json.loads(spec_path.read_text())
    selector = spec.get("gpu_selector") or {}
    if worker and selector.get("gpu_ids"):
        # Specs name GPUs as "WORKER:cuda:N"; the worker's name is yours.
        selector["gpu_ids"] = [g.replace("WORKER", worker) for g in selector["gpu_ids"]]
    name = str(spec.get("name", ""))
    if not name.startswith(PREFIX):
        raise Refused(f"model name must start with {PREFIX!r}")
    gpus = set(spec.get("gpu_selector", {}).get("gpu_ids", []))
    if not gpus or not gpus <= allowed_gpus:
        raise Refused(f"GPUs {sorted(gpus)} not within --allow-gpu {sorted(allowed_gpus)}")
    models = _models()
    for m in models:
        busy = set((m.get("gpu_selector") or {}).get("gpu_ids", [])) & gpus
        if (
            busy
            and not m["name"].startswith(PREFIX)
            and m["name"] not in (share_with or set())
            and (m.get("replicas") or 0) > 0
        ):
            raise Refused(f"GPU {sorted(busy)} is in use by {m['name']} (replicas={m['replicas']})")
    existing = next((m for m in models if m["name"] == name), None)
    if existing is None:
        created = _req("POST", "/v2/models", spec)
        print("created", created["id"], created["name"])
    else:
        merged = {**existing, **spec}
        for k in ("ready_replicas", "created_at", "updated_at", "has_stale_lora_instances"):
            merged.pop(k, None)
        updated = _req("PUT", f"/v2/models/{existing['id']}", merged)
        print("updated", updated["id"], updated["name"])


def backend(spec_path: Path) -> None:
    spec: dict[str, Any] = json.loads(spec_path.read_text())
    name = str(spec.get("backend_name", ""))
    if not name.startswith(PREFIX):
        raise Refused(f"backend name must start with {PREFIX!r}")
    found = _req("GET", "/v2/inference-backends?page=1&perPage=200")["items"]
    existing = next((b for b in found if b.get("backend_name") == name), None)
    if existing is None:
        created = _req("POST", "/v2/inference-backends", spec)
        print("created backend", created.get("id"), name)
    else:
        _req("PUT", f"/v2/inference-backends/{existing['id']}", {**existing, **spec})
        print("updated backend", existing.get("id"), name)


def scale(name: str, replicas: int) -> None:
    if not name.startswith(PREFIX):
        raise Refused(f"model name must start with {PREFIX!r}")
    m = next((x for x in _models() if x["name"] == name), None)
    if m is None:
        raise SystemExit(f"no model {name}")
    m["replicas"] = replicas
    for k in ("ready_replicas", "created_at", "updated_at", "has_stale_lora_instances"):
        m.pop(k, None)
    _req("PUT", f"/v2/models/{m['id']}", m)
    print("scaled", name, "to", replicas)


def delete(name: str) -> None:
    if not name.startswith(PREFIX):
        raise Refused(f"model name must start with {PREFIX!r}")
    m = next((x for x in _models() if x["name"] == name), None)
    if m is None:
        raise SystemExit(f"no model {name}")
    if (m.get("replicas") or 0) > 0:
        raise Refused("scale the model to 0 before deleting it")
    _req("DELETE", f"/v2/models/{m['id']}")
    print("deleted", name)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    d = sub.add_parser("deploy")
    d.add_argument("spec", type=Path)
    d.add_argument("--allow-gpu", action="append", required=True)
    d.add_argument(
        "--share-with",
        action="append",
        default=[],
        help="another model allowed to stay on the same GPU (it is never modified)",
    )
    d.add_argument("--worker", default="", help="your GPUStack worker's name (fills WORKER)")
    s = sub.add_parser("scale")
    s.add_argument("name")
    s.add_argument("replicas", type=int)
    sub.add_parser("delete").add_argument("name")
    sub.add_parser("backend").add_argument("spec", type=Path)
    args = ap.parse_args()
    if args.cmd == "status":
        status()
    elif args.cmd == "deploy":
        deploy(args.spec, set(args.allow_gpu), set(args.share_with), args.worker)
    elif args.cmd == "scale":
        scale(args.name, args.replicas)
    elif args.cmd == "backend":
        backend(args.spec)
    else:
        delete(args.name)


if __name__ == "__main__":
    sys.exit(main())
