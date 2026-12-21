#!/usr/bin/env bash
# Download the released, model-only checkpoints so every "Try it" command runs with no flags.
#
#   bash scripts/download_checkpoints.sh            # everything (~4 GB)
#   bash scripts/download_checkpoints.sh jepa moe   # only some tracks
#
# Files land in $NANO_DATA/<track>/ckpt/<name> (NANO_DATA defaults to ./data); .json sidecars ride along.
# Uses `gh release download` (works for private repos once `gh auth login` is done) and
# falls back to curl against the public release URL.
set -euo pipefail
REPO="${NANO_REPO:-Taosheng-ty/nano-everything}"
TAG="${NANO_CKPT_TAG:-v0.2-checkpoints}"
ROOT="${NANO_DATA:-data}"
TRACKS=("$@")
[ ${#TRACKS[@]} -eq 0 ] && TRACKS=(base vlm dlm imggen video speech jepa decision moe omni audio clip attn arimg vla quant rvideo specdec)

tmp="$(mktemp -d)"
if command -v gh >/dev/null 2>&1; then
  pattern=""
  for t in "${TRACKS[@]}"; do pattern+=" --pattern ${t}__*"; done
  # shellcheck disable=SC2086
  gh release download "$TAG" --repo "$REPO" --dir "$tmp" $pattern --clobber
else
  for t in "${TRACKS[@]}"; do
    curl -fsSL "https://github.com/$REPO/releases/download/$TAG/MANIFEST.txt" | awk '{print $1}' | grep "^${t}__" | while read -r f; do
      curl -fL -o "$tmp/$f" "https://github.com/$REPO/releases/download/$TAG/$f"
    done
  done
fi
for f in "$tmp"/*__*; do
  base="$(basename "$f")"; track="${base%%__*}"; name="${base#*__}"
  mkdir -p "$ROOT/$track/ckpt"
  mv "$f" "$ROOT/$track/ckpt/$name"
  echo "  $ROOT/$track/ckpt/$name"
done
rm -rf "$tmp"
echo "done. Try:  python -m nano_everything.jepa.play --start 7,0 --goal 4,2"
