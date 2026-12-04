#!/bin/bash
# One-time setup on the MacBook. Run from the repo root:  bash scripts/install_mac.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

echo "[1/3] Python venv + dependencies"
PY="$(command -v python3.12 || command -v python3)"
"$PY" -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements.txt

echo "[2/3] launchd job (daily 07:40)"
mkdir -p logs "$HOME/Library/LaunchAgents"
PLIST="$HOME/Library/LaunchAgents/com.marketintel.daily.plist"
sed "s#__REPO__#$REPO#g" scripts/launchd/com.marketintel.daily.plist.template > "$PLIST"
launchctl bootout "gui/$(id -u)" "$PLIST" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST"

echo "[3/3] Test run (takes a few minutes)"
.venv/bin/python -m mi.pipeline && echo "OK — see data/*.json"
echo "Run the job now anytime:  launchctl kickstart gui/$(id -u)/com.marketintel.daily"
