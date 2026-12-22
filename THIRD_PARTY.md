# Third-party components and models

Everything we depend on, its license and exactly what that license asks of us.
"Naming" means the model's name must be shown to end users. "Notice" means the
license text and copyright notices must travel with copies we redistribute.

## Models (not shipped; fetched by the operator, pinned in `models.lock.toml`)

| Model | Role | License | Fees | Naming in UI | Notice/attribution | Notes |
|---|---|---|---|---|---|---|
| snakers4/silero-vad | VAD | MIT | no | no | keep notice | |
| pipecat-ai/smart-turn-v3 | end of turn | BSD-2-Clause | no | no | keep notice | |
| pipecat-ai/audience | addressee | Apache-2.0 | no | no | keep notice + NOTICE file | |
| Wespeaker/wespeaker-voxceleb-campplus-LM | voiceprints (opt-in) | Apache-2.0 (model card) | no | no | keep notice | trained on VoxCeleb (CC-BY-4.0 data); WeSpeaker notes its VoxCeleb models follow those terms |
| h2oai/h2o-lightning-4b | decision gate | Apache-2.0 | no | no | keep notice | Qwen3.5-4B base (Apache-2.0) |
| moondream/parakeet-ultra | STT (batch, v1) | CC-BY-4.0 | no | no | **attribution required** (credit Moondream / NVIDIA) | already deployed by the operator |
| mistralai/Voxtral-Mini-4B-Realtime-2602 | STT (streaming) | Apache-2.0 | no | no | keep notice | bake-off |
| Qwen/Qwen3-TTS-12Hz-1.7B (Base, VoiceDesign) | TTS and voice design | Apache-2.0 | no | no | keep notice | deployed |
| vllm-project/vllm-omni 0.31.0rc1 | TTS server (in the GPU image, not in this repo) | Apache-2.0 | no | no | keep notice | deployed |
| qwen3.8-flash-next (operator's choice) | brain | Qwen Community License 1.0 | no* | only above 100M MAU / $20M monthly revenue | keep notice | *a separate license is needed only for a model-as-a-service or AI-work-assistant **business**; internal use is exempt if outputs are not made available to third parties |
| pipecat-ai/phonellm-mini-alpha-2 | brain fallback | BSD-2 + NVIDIA Nemotron Open Model License | no | no | keep both license texts + NVIDIA notices | bake-off |
| North Mini Code 1.0 (Cohere Labs) | brain fallback | Apache-2.0 | no | no | keep notice | bake-off |
| Gemma 4 12B | brain fallback | Apache-2.0 | no | no | keep notice | bake-off |

## Vendored code

| Code | From | License | Notes |
|---|---|---|---|
| `src/cumulus/vendor/audience/` | pipecat-ai/audience `runtime/` @ 979a2998 (rc2.1) | Apache-2.0 | Import paths rewritten, nothing else. Hashes verified against the release manifest. See VENDORED.md there |

## Python dependencies (pinned in `uv.lock`)

| Package | License |
|---|---|
| fastapi | MIT |
| httpx | BSD-3-Clause |
| mcp (official SDK) | MIT |
| numpy | BSD-3-Clause |
| onnxruntime | MIT |
| playwright | Apache-2.0 |
| pydantic | MIT |
| PyYAML | MIT |
| tokenizers | Apache-2.0 |
| uvicorn | BSD-3-Clause |
| websockets | BSD-3-Clause |

## JavaScript dependencies (pinned in `web/pnpm-lock.yaml`)

| Package | License |
|---|---|
| three | MIT |
| vite, vitest | MIT |
| typescript | Apache-2.0 |
| @biomejs/biome | MIT OR Apache-2.0 |
