#!/usr/bin/env bash
# Fails if the codename appears in a spelling scripts/rename.sh would not handle,
# or if the persona name leaks into source code (CONVENTIONS §7).
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="$(sed -n 's/^name = "\(.*\)"/\1/p' pyproject.toml | head -1)"
bad=$(git grep -n -i -I "${NAME}" -- ':!*.lock' ':!web/pnpm-lock.yaml' | grep -v -E "${NAME}|${NAME^}|${NAME^^}" || true)
if [[ -n "$bad" ]]; then
  echo "codename in an unexpected spelling (use ${NAME}, ${NAME^} or ${NAME^^}):" >&2
  echo "$bad" >&2
  exit 1
fi
# The example persona's name must not appear in code either: personas are config.
PERSONA="$(sed -n 's/^name: *//p' config/example.persona.yaml | head -1)"
persona=$(git grep -n -w -I -E "${PERSONA}" -- src web/packages ':!*.md' ':!*.json' || true)
if [[ -n "$persona" ]]; then
  echo "persona name found in code; personas are configuration:" >&2
  echo "$persona" >&2
  exit 1
fi
echo "name check ok (${NAME})"
