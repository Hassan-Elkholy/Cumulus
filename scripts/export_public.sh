#!/usr/bin/env bash
# Make a clean copy of this project for publishing: the committed tree minus
# internal/, with a fresh git history (the private history has deployment
# details in it). Refuses if any term listed in internal/forbidden-terms.txt
# (one regex per line; that file itself is never exported) appears in the copy.
#
#   scripts/export_public.sh ../cumulus-public
set -euo pipefail
cd "$(dirname "$0")/.."
dest="${1:?usage: scripts/export_public.sh DEST_DIR}"
[[ -e "$dest" ]] && { echo "refusing: $dest exists" >&2; exit 1; }
[[ -z "$(git status --porcelain)" ]] || { echo "refusing: uncommitted changes" >&2; exit 1; }

mkdir -p "$dest"
git archive --format=tar HEAD | tar -x -C "$dest"
rm -rf "$dest/internal"

if [[ -f internal/forbidden-terms.txt ]]; then
  hits=$(grep -rnEf <(grep -v '^\s*\(#\|$\)' internal/forbidden-terms.txt) "$dest" || true)
  if [[ -n "$hits" ]]; then
    echo "refusing: internal terms found in the export:" >&2
    echo "$hits" | head -40 >&2
    rm -rf "$dest"
    exit 1
  fi
fi

git -C "$dest" init -q
git -C "$dest" add -A
git -C "$dest" -c user.name="${GIT_AUTHOR_NAME:-maintainers}" \
  -c user.email="${GIT_AUTHOR_EMAIL:-maintainers@invalid}" commit -q -m "Initial public version"
echo "exported to $dest ($(git -C "$dest" ls-files | wc -l) files, fresh history)"
