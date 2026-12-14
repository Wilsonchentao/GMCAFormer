#!/usr/bin/env bash
# Fetch the two MixSTE reference modules needed only by `--model mixste`.
# Nothing from upstream is committed to this repository.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/third_party/MixSTE"
URL="${MIXSTE_REPO:-https://github.com/JinluZhang1126/MixSTE.git}"

if [[ -f "$DEST/common/rela.py" && -f "$DEST/common/linearattention.py" ]]; then
  echo "[ok] MixSTE reference modules already present in $DEST"
  exit 0
fi

command -v git >/dev/null || { echo "[error] git not found"; exit 1; }

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
echo "[clone] $URL"
git clone --depth 1 "$URL" "$TMP/MixSTE"

mkdir -p "$DEST/common"
cp "$TMP/MixSTE/common/rela.py" "$DEST/common/"
cp "$TMP/MixSTE/common/linearattention.py" "$DEST/common/"
[[ -f "$TMP/MixSTE/README.md" ]] && cp "$TMP/MixSTE/README.md" "$DEST/UPSTREAM_README.md"
echo "[done] fetched into $DEST (upstream terms apply)"
