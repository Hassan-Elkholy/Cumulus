# Bot host image: the service + a headless Chromium. CPU only (the avatar renders
# with SwiftShader); model endpoints are reached over HTTP.
#
#   docker build -t cumulus .
#   docker run --rm -p 127.0.0.1:8765:8765 \
#     -v ~/.config/cumulus:/config:ro -v cumulus-state:/state cumulus serve

# --- web assets ---------------------------------------------------------------
FROM node:22-bookworm-slim AS web
RUN corepack enable
WORKDIR /src
COPY web/ web/
COPY src/cumulus/protocol/catalog.json src/cumulus/protocol/catalog.json
COPY tests/fixtures/protocol tests/fixtures/protocol
RUN cd web && pnpm install --frozen-lockfile && pnpm -r --if-present run build

# --- runtime ------------------------------------------------------------------
FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
RUN apt-get update \
 && apt-get install -y --no-install-recommends chromium fonts-dejavu-core ca-certificates tzdata \
 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /usr/local/bin/uv
RUN useradd --create-home --uid 10001 bot
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE NOTICE models.lock.toml ./
COPY src/ src/
COPY config/ config/
RUN uv sync --frozen --no-dev
COPY --from=web /src/web/packages/inject/dist web/packages/inject/dist
COPY --from=web /src/web/apps/local-client/dist web/apps/local-client/dist
COPY --from=web /src/web/apps/mock-meeting/dist web/apps/mock-meeting/dist
COPY --from=web /src/web/apps/panel/dist web/apps/panel/dist
RUN mkdir -p /state /config && chown bot:bot /state
USER bot
ENV PATH="/app/.venv/bin:$PATH"
VOLUME ["/state"]
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8765/healthz', timeout=2)" || exit 1
ENTRYPOINT ["cumulus", "--config", "/config/config.yaml"]
CMD ["serve"]
