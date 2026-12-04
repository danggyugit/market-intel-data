#!/bin/bash
# One-time: give the daily job a long-lived Claude login for the headless news
# reading (no API key, uses your Claude subscription).
#   bash scripts/setup_claude.sh
# The token is stored only in ~/.config/market-intel/env (mode 600), never in the repo.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="$HOME/.local/bin:$HOME/.claude/local:/opt/homebrew/bin:/usr/local/bin:$PATH"

if ! command -v claude >/dev/null; then
  echo "claude CLI를 찾을 수 없습니다. Claude Code를 먼저 설치하세요: https://docs.claude.com/claude-code"
  exit 1
fi
echo "claude: $(command -v claude) ($(claude --version))"

echo
echo "[1/3] 브라우저 로그인 후 장기 토큰이 화면에 출력됩니다."
claude setup-token

echo
echo "[2/3] 위에 출력된 토큰(sk-ant-oat...)을 붙여넣고 Enter (화면에 표시되지 않음):"
read -rs TOKEN
echo
if [ -z "$TOKEN" ]; then echo "토큰이 비어 있습니다."; exit 1; fi
mkdir -p "$HOME/.config/market-intel"
ENV_FILE="$HOME/.config/market-intel/env"
touch "$ENV_FILE"
chmod 600 "$ENV_FILE"
grep -v '^CLAUDE_CODE_OAUTH_TOKEN=' "$ENV_FILE" > "$ENV_FILE.tmp" || true
echo "CLAUDE_CODE_OAUTH_TOKEN=$TOKEN" >> "$ENV_FILE.tmp"
mv "$ENV_FILE.tmp" "$ENV_FILE"
chmod 600 "$ENV_FILE"
echo "저장: $ENV_FILE"

echo
echo "[3/3] 헤드리스 호출 시험"
set -a; . "$ENV_FILE"; set +a
cd "$REPO"
.venv/bin/python - <<'EOF'
from mi import llm
out = llm.run_json('Return {"ok": true}', {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
                   "Reply with the JSON only.", timeout=180)
print("OK" if out.get("ok") else f"unexpected: {out}")
EOF
