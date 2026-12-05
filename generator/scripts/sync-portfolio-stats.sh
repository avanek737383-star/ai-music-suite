#!/usr/bin/env bash
# sync-portfolio-stats.sh — AI Music Generator
# Counts finalized tracks + total duration from the Google Drive archive
# folder "06. Music Auditing/AI Generated" (falling back to local outputs/,
# counted as unique song stems) and syncs them to the portfolio website
# (stats.html) over Tailscale SSH, mirroring the Scam Defense Dashboard's
# launch-time stats sync.
# Publishing happens from a fresh worktree of origin/master on the remote —
# never from the remote's main working tree (reworked 2026-12-04).

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GD_DIR="$HOME/Library/CloudStorage/GoogleDrive-avanek2005@gmail.com/My Drive/06. Music Auditing/AI Generated"
LOCAL_DIR="${PROJECT_DIR}/outputs"
FFPROBE="/opt/homebrew/bin/ffprobe"
REMOTE_HOST="avanek@100.87.81.52"
REMOTE_REPO="/home/avanek/agy-work/portfolio"

echo "[sync-stats] AI Music Generator: counting finalized tracks..."

read -r TOTAL_TRACKS TOTAL_SECS SOURCE_LABEL < <(python3 "${PROJECT_DIR}/scripts/collect_music_stats.py" "$GD_DIR" "$LOCAL_DIR" "$FFPROBE")

TOTAL_MIN="$(python3 -c "print(f'{$TOTAL_SECS/60:.1f}')")"

echo "[sync-stats] Local metrics: ${TOTAL_TRACKS} finalized tracks, ${TOTAL_SECS}s total (${TOTAL_MIN} min), source: ${SOURCE_LABEL}."

# Check if remote host is reachable via SSH over Tailscale
if ! ssh -o BatchMode=yes -o ConnectTimeout=4 "$REMOTE_HOST" true 2>/dev/null; then
  echo "[sync-stats] Remote host $REMOTE_HOST unreachable via Tailscale SSH. Skipping sync."
  exit 0
fi

echo "[sync-stats] Remote host reachable. Updating stats.html..."

ssh -T "$REMOTE_HOST" bash <<EOF
set -euo pipefail
cd "$REMOTE_REPO"
git fetch --quiet origin master
WT_DIR="/tmp/portfolio-sync-music"
git worktree remove --force "\$WT_DIR" >/dev/null 2>&1 || rm -rf "\$WT_DIR"
git worktree prune >/dev/null 2>&1 || true
cleanup() { git -C "$REMOTE_REPO" worktree remove --force "\$WT_DIR" >/dev/null 2>&1 || true; }
trap cleanup EXIT
git worktree add --detach "\$WT_DIR" origin/master >/dev/null
cd "\$WT_DIR"

python3 - <<PY
import re

tracks = "$TOTAL_TRACKS"
sub_text = "${TOTAL_MIN} min of finished audio &bull; ${SOURCE_LABEL}"

with open("stats.html", "r", encoding="utf-8") as f:
    content = f.read()

content = re.sub(
    r'(<strong class="telemetry-value" id="stat-music-tracks">)[^<]*(</strong>)',
    rf'\g<1>{tracks}\g<2>',
    content
)
content = re.sub(
    r'(<span class="telemetry-sub" id="stat-music-sub">)[^<]*(</span>)',
    rf'\g<1>{sub_text}\g<2>',
    content
)

with open("stats.html", "w", encoding="utf-8") as f:
    f.write(content)
PY

if git diff --quiet stats.html; then
  echo "[sync-stats] Remote stats.html is already up-to-date."
else
  git add stats.html
  git commit -m "Update live AI Music telemetry: ${TOTAL_TRACKS} tracks, ${TOTAL_MIN} min"
  python3 scripts/build-search-index.py >/dev/null
  if ! git diff --quiet data/search-index.json; then
    git add data/search-index.json
    git commit -m "Rebuild search index after AI Music telemetry sync"
  fi
  if ! git push origin HEAD:master; then
    git fetch --quiet origin master
    git rebase origin/master
    python3 scripts/build-search-index.py >/dev/null
    if ! git diff --quiet data/search-index.json; then
      git add data/search-index.json
      git commit -m "Rebuild search index after AI Music telemetry sync"
    fi
    git push origin HEAD:master
  fi
  echo "[sync-stats] Remote stats.html updated and pushed successfully."
fi
EOF

echo "[sync-stats] AI Music stats sync finished."
