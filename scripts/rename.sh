#!/usr/bin/env bash
# Rename the project codename everywhere: scripts/rename.sh <new-name>
# The new name must be a lowercase Python identifier (it becomes the package name).
set -euo pipefail
cd "$(dirname "$0")/.."
new="${1:?usage: scripts/rename.sh <new-name>}"
[[ "$new" =~ ^[a-z][a-z0-9_]*$ ]] || { echo "name must match ^[a-z][a-z0-9_]*$" >&2; exit 1; }
old="$(sed -n 's/^name = "\(.*\)"/\1/p' pyproject.toml | head -1)"
[[ "$old" != "$new" ]] || { echo "already named $new"; exit 0; }
git diff --quiet && git diff --cached --quiet || { echo "commit or stash your changes first" >&2; exit 1; }
for pair in "$old:$new" "${old^}:${new^}" "${old^^}:${new^^}"; do
  from="${pair%%:*}"; to="${pair##*:}"
  git grep -l -I "$from" -- ':!*.lock' ':!web/pnpm-lock.yaml' | xargs -r sed -i "s/${from}/${to}/g"
done
git mv "src/$old" "src/$new"
echo "renamed $old -> $new; now run: uv lock && (cd web && pnpm install) && make check"
