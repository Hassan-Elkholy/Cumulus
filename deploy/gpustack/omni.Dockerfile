# Qwen3-TTS served by vLLM-Omni behind OpenAI /v1/audio/speech.
# A thin layer on the vLLM image already on the worker; vllm-omni 0.31.0rc1 is
# the release paired with vLLM 0.31 (it pins transformers <5.15).
# Build on the worker: docker build -f omni.Dockerfile -t local/vllm-omni-tts:0.31.0rc1 .
FROM vllm/vllm-openai:v0.31.0
RUN pip install --no-cache-dir "vllm-omni==0.31.0rc1" && python3 -c "import vllm_omni, vllm, transformers; print(vllm_omni.__file__, vllm.__version__, transformers.__version__)"
