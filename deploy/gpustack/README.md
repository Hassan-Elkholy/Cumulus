# GPUStack deployments

Only objects named `cumulus-*` belong to this project. Create, scale and delete
models with `scripts/gpustack_models.py` (it refuses anything else).

## The voice: `cumulus-tts`

Qwen3-TTS 1.7B **Base** served by vLLM-Omni on one GPU (an L4 is plenty), with one
registered voice (here `persona`). Clients call the OpenAI speech API through the
gateway: `POST /v1/audio/speech` with `model: cumulus-tts, voice: persona`
(`tts.kind: http` in cumulus's config). Streaming PCM is 24 kHz mono.

| File | What |
|---|---|
| `omni.Dockerfile` | `local/vllm-omni-tts:0.31.0rc1`: vllm-omni on the stock vLLM 0.31 image |
| `backend-cumulus-omni.json` | the GPUStack custom backend `cumulus-omni-custom` |
| `tts-qwen3.json` | the model: local weights, GPU pin, voice settings |

### How the voice was made (and how to redo it)

Voice design (the `-VoiceDesign` checkpoint) invents a voice from a
description, but a new one on every request, so sentences would not sound
like the same person. So:

1. Serve `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` by hand and generate takes:
   `task_type: VoiceDesign`, `instructions: <description>`. The chosen
   description (2026-11-01): *"A young woman with a gentle, mid-low pitched
   voice, warm and friendly, not squeaky or childish. Awake and engaged,
   smiling while she speaks, natural lively intonation, moderate conversational
   pace, clear English."*
2. Serve the **Base** checkpoint by hand and register the chosen take with its
   transcript: `POST /v1/audio/voices` (`name=persona`, `consent=true`, `ref_text`,
   `audio_sample`). The server saves it as a safetensors profile.
3. Copy the profile to `/var/lib/gpustack/cumulus/voices/` on the worker (the
   gpustack-data volume) and `chattr +i` it. The model's `SPEAKER_SAMPLES_DIR`
   points there, so it is restored at every start. The reference take is kept
   next to it as `persona_reference.wav`.

### Locked down

- `VLLM_OMNI_SPEAKER_REGISTRATION_POLICY=immutable` (no overwriting a voice)
  and `SPEAKER_MAX_UPLOADED=1` (no new voices filling the disk).
- The profile file is immutable on the host; the container can't undo that.
- The GPUStack gateway does not route `/v1/audio/voices` (404), so voice
  management is reachable only on the worker's private port.

### Measured (2026-11-01)

| Path | First audio | Speed |
|---|---|---|
| On the worker, warm | 140–190 ms (Base + voice), 60 ms (VoiceDesign) | ~4× real time |
| Laptop → VPN → gateway, warm | 270–290 ms | |
| First call after start | ~2 s | |

## Small brains under test: `cumulus-brain-*`

Stock vLLM 0.31 (backend `cumulus-vllm-custom`, `backend-cumulus-vllm.json`), on
GPU1 next to the voice, capped at 40% of the card each. The worker's disk and
GPU fit one at a time: scale one to 0 (and delete it) before deploying the other.

| Spec | Model | Notes |
|---|---|---|
| `brain-minicpm5-2b.json` | openbmb/MiniCPM5-2B (Llama arch) | thinking off per request; tool parser `minicpm5` |
| `brain-k2-horizon-3b.json` | IFM/K2-Horizon-3.7B | FP8 on load; reasoning-only, `reasoning_effort` per request |

    uv run python scripts/gpustack_models.py backend deploy/gpustack/backend-cumulus-vllm.json
    uv run python scripts/gpustack_models.py deploy deploy/gpustack/brain-minicpm5-2b.json \
        --worker my-worker --allow-gpu my-worker:cuda:1

Then list it under `models.brain.options` and switch to it from the panel.

## Decision models (ADR-0007)

`decider-*.json` deploy the dedicated decision models measured in
docs/research/decider-bakeoff.md. H2O-Lightning-4B is the recommended fallback behind
the brain model (`models.decider_fallback`):

    uv run python scripts/gpustack_models.py deploy deploy/gpustack/decider-h2o-lightning-4b.json \
        --worker my-worker --allow-gpu my-worker:cuda:0 [--share-with OTHER_MODEL]

Removing a model's weights by hand (small worker disks) needs one more step:
GPUStack remembers downloaded files as "model files". Delete that record too
(`DELETE /v2/model-files/{id}`, with the model scaled to 0); otherwise the next
deploy skips the download and fails with "Repo id must be in the form …".
