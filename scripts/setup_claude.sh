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
echo "[2/3] 위에 출력된 토큰(sk-ant-oat...)을 저장합니다."
echo "      토큰 전체를 ⌘C로 복사한 뒤 Enter만 누르면 클립보드에서 가져옵니다."
echo "      (직접 붙여넣으려면 영문 입력 상태에서 ⌘V 후 Enter, 화면에는 표시되지 않음)"
TOKEN=""
for attempt in 1 2 3; do
  read -rs INPUT || INPUT=""
  echo
  if [ -z "$INPUT" ] && command -v pbpaste >/dev/null; then
    INPUT="$(pbpaste)"
    echo "클립보드에서 읽었습니다."
  fi
  # Strip whitespace/newlines (a wrapped token copies with line breaks).
  INPUT="$(printf '%s' "$INPUT" | tr -d '[:space:]')"
  if [[ "$INPUT" =~ ^sk-ant-oat[0-9]{2}-[A-Za-z0-9_-]{20,}$ ]]; then
    TOKEN="$INPUT"
    echo "토큰 형식 확인: sk-ant-oat…${TOKEN: -4} (${#TOKEN}자)"
    break
  fi
  echo "토큰 형식이 아닙니다 (sk-ant-oat로 시작해야 함, 입력 ${#INPUT}자)."
  echo "토큰 전체를 다시 ⌘C로 복사하고 Enter를 누르세요. ($attempt/3)"
done
if [ -z "$TOKEN" ]; then echo "저장하지 않았습니다. 스크립트를 다시 실행하세요."; exit 1; fi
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
if .venv/bin/python - <<'EOF'
from mi import llm
out = llm.run_json('Return {"ok": true}', {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
                   "Reply with the JSON only.", timeout=180)
if not out.get("ok"):
    raise SystemExit(f"unexpected: {out}")
print("OK")
EOF
then
  echo "완료: 내일 아침 실행부터 뉴스 해석이 다시 생성됩니다."
else
  echo "시험 호출 실패: 위 오류를 확인하세요. 토큰은 저장되어 있으니 스크립트를 다시 실행해 새 토큰으로 덮어쓰면 됩니다."
  exit 1
fi
