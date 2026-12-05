#!/usr/bin/env bash
# sync-portfolio-stats.sh — Local File Converter
# Syncs all-time conversion metrics (from the append-only conversion history
# log) to the portfolio website (stats.html) over Tailscale SSH, mirroring
# the Scam Defense Dashboard's launch-time stats sync.
# Publishing happens from a fresh worktree of origin/master on the remote —
# never from the remote's main working tree (reworked 2026-12-04).

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HISTORY_FILE="${PROJECT_DIR}/conversion-history.jsonl"
REMOTE_HOST="avanek@100.87.81.52"
REMOTE_REPO="/home/avanek/agy-work/portfolio"

echo "[sync-stats] Local File Converter: reading conversion history log..."

read -r TOTAL_FILES TOTAL_BYTES TOP_TYPES < <(python3 - "$HISTORY_FILE" <<'PYEOF'
import json, sys, collections
path = sys.argv[1]
count = 0
total = 0
by_type = collections.Counter()
try:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            count += 1
            total += int(rec.get("output_bytes") or 0)
            by_type[(rec.get("output_ext") or "?").lower()] += 1
except FileNotFoundError:
    pass
top = ", ".join(f"{ext} x{n}" for ext, n in by_type.most_common(3)) or "none yet"
print(f"{count} {total} {top}")
PYEOF
)

SIZE_HUMAN="$(python3 -c "
b = $TOTAL_BYTES
if b >= 1073741824: print(f'{b/1073741824:.1f} GB')
elif b >= 1048576: print(f'{b/1048576:.1f} MB')
elif b >= 1024: print(f'{b/1024:.1f} KB')
else: print(f'{b} B')
")"

echo "[sync-stats] Local metrics: ${TOTAL_FILES} files converted, ${SIZE_HUMAN} of output (${TOTAL_BYTES} bytes), top types: ${TOP_TYPES}."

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
WT_DIR="/tmp/portfolio-sync-converter"
git worktree remove --force "\$WT_DIR" >/dev/null 2>&1 || rm -rf "\$WT_DIR"
git worktree prune >/dev/null 2>&1 || true
cleanup() { git -C "$REMOTE_REPO" worktree remove --force "\$WT_DIR" >/dev/null 2>&1 || true; }
trap cleanup EXIT
git worktree add --detach "\$WT_DIR" origin/master >/dev/null
cd "\$WT_DIR"

python3 - <<PY
import re

files = "$TOTAL_FILES"
sub_text = "${SIZE_HUMAN} converted &bull; Top types: ${TOP_TYPES}"

with open("stats.html", "r", encoding="utf-8") as f:
    content = f.read()

content = re.sub(
    r'(<strong class="telemetry-value" id="stat-converter-files">)[^<]*(</strong>)',
    rf'\g<1>{files}\g<2>',
    content
)
content = re.sub(
    r'(<span class="telemetry-sub" id="stat-converter-sub">)[^<]*(</span>)',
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
  git commit -m "Update live File Converter telemetry: ${TOTAL_FILES} files converted, ${SIZE_HUMAN} output"
  python3 scripts/build-search-index.py >/dev/null
  if ! git diff --quiet data/search-index.json; then
    git add data/search-index.json
    git commit -m "Rebuild search index after File Converter telemetry sync"
  fi
  if ! git push origin HEAD:master; then
    git fetch --quiet origin master
    git rebase origin/master
    python3 scripts/build-search-index.py >/dev/null
    if ! git diff --quiet data/search-index.json; then
      git add data/search-index.json
      git commit -m "Rebuild search index after File Converter telemetry sync"
    fi
    git push origin HEAD:master
  fi
  echo "[sync-stats] Remote stats.html updated and pushed successfully."
fi
EOF

echo "[sync-stats] File Converter stats sync finished."
