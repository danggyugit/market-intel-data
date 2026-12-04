#!/bin/bash
# Daily job run by launchd on the always-on MacBook.
# pull → pipeline → commit data/ → push. Logs: logs/daily_YYYYMMDD.log
set -uo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO" || exit 1
mkdir -p logs
exec >>"logs/daily_$(date +%Y%m%d).log" 2>&1
echo "=== start $(date '+%F %T %Z') ==="

# launchd starts with a bare PATH; add Homebrew locations.
export PATH="$HOME/.local/bin:$HOME/.claude/local:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"

# Optional local settings (never committed): CLAUDE_CODE_OAUTH_TOKEN from
# `claude setup-token` for the headless news reading, MI_LLM_MODEL, MI_LLM=0 ...
ENV_FILE="$HOME/.config/market-intel/env"
if [ -f "$ENV_FILE" ]; then
  set -a; . "$ENV_FILE"; set +a
fi
BRANCH="${MI_BRANCH:-main}"

git pull --rebase --autostash -q origin "$BRANCH" || echo "WARN: git pull failed, continuing with local copy"

if ! .venv/bin/python -m mi.pipeline; then
  echo "ERROR: pipeline failed (all jobs); nothing to commit"
  exit 1
fi

git add data/
if git diff --cached --quiet; then
  echo "no data changes"
else
  git commit -q -m "chore(data): daily update $(date +%F)"
  for i in 1 2 3; do
    if git push -q origin "HEAD:$BRANCH"; then echo "pushed"; break; fi
    echo "push failed (try $i), rebasing"; sleep $((i * 10))
    git pull --rebase -q origin "$BRANCH"
  done
fi

find logs -name 'daily_*.log' -mtime +30 -delete
echo "=== end $(date '+%F %T %Z') ==="
