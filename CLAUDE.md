# market-intel-data — 프로젝트 규칙

## 개요
미국 시장 인텔리전스 데이터 파이프라인. 상시 켜진 맥북이 매일 수집·계산하고, 결과 JSON을
`data/`에 커밋한다. 화면은 [aiquantlab-web](https://github.com/danggyugit/aiquantlab-web)
(`/intel` 대시보드, `/ontology`, `/regime`, `/politics`)이 GitHub raw로 읽는다.

```
맥북 launchd 07:40 KST → scripts/run_daily.sh → python -m mi.pipeline
  → data/*.json → git push → aiquantlab-web (raw.githubusercontent.com, 10분 캐시)
```

## 운영 원칙 (반드시 유지)
- **무료 운영 최우선.** 유료 API·유료 호스팅 의존 금지.
- **LLM은 맥북의 Claude Code 헤드리스(`claude -p`)만 사용.** API 키(Anthropic·OpenAI·Gemini 등) 사용 금지.
  호출은 하루 몇 회로 제한하고, 출력은 항상 Python에서 스키마 검증 후 저장. 실패 시 전날 결과 유지.
- **쓰는 주체는 맥북 하나.** GitHub Actions 등 다른 곳에서 `data/`에 커밋하지 않는다 (push 충돌 방지).
- **JSON 파일 하나당 1.5MB 이하** (`mi/config.py: MAX_JSON_BYTES`). Next.js는 2MB 넘는 fetch를 캐시하지 않는다.
  커지면 파일을 나눈다.
- **발표 지연 반영.** 월간·주간 지표는 실제 발표 시점 이후에만 사용 (`liquidity.py: PUBLICATION_LAG`).
  과거 이력에 미래 정보가 섞이면 안 된다.
- 한 작업이 실패해도 다른 출력은 갱신되어야 한다. 실패한 출력은 전날 파일 유지 + `_manifest.json`에 기록.
- **Yahoo(yfinance) 수집은 맥북에서만.** 데이터센터 IP는 Yahoo가 막는다 (stock-dashboard에서 겪은 문제).
- **점수 계산은 core(S&P 1500)만.** extended 유니버스는 생존 편향이 커서 표시·온톨로지·스크리닝 용도로만 쓴다.
- SEC 요청은 초당 8건 이하, User-Agent는 `MI_SEC_UA` 환경변수(기본: 프로젝트 연락처). 개인 이메일을 코드에 넣지 않는다.
- 수집 실패 시 로컬 캐시(`.cache/`)로 대체하고 `stale: true` 표시. 오래된 데이터를 조용히 보여주지 않는다.

## 구조
```
mi/
├── config.py            # 경로 · FRED 시리즈 레지스트리 (새 지표는 여기 한 줄 추가)
├── io.py                # 원자적 JSON 쓰기, 크기 경고, NaN 처리
├── pipeline.py          # 일일 진입점: python -m mi.pipeline
├── collectors/          # 외부 소스별 수집기 (fred, yahoo, gpr=지정학 리스크, universe=S&P1500, listings=전체 상장+SEC SIC)
└── analytics/           # 지표 계산 (macro, liquidity, markets, overheat, universe=2단 구성, sectors=SIC→GICS, factors=16요인, channels=경제적 경로 표, ontology=민감도·그래프·사건, analogs=국면·유사 국면·워크포워드 검증, news=불확실성·테마·헤드라인 해석)
scripts/
├── run_daily.sh         # launchd가 호출: pull → pipeline → commit → push
├── install_mac.sh       # 맥북 1회 설치
└── launchd/*.template   # plist 템플릿
data/                    # ⛔ 운영 데이터 — 웹앱이 읽음. 스키마 변경 시 aiquantlab-web도 같이 수정
```

## 코딩 규칙
- Python 3.12+, 함수 type hint, Google-style docstring, `pathlib.Path`, `encoding="utf-8"`
- `print()` 대신 `logging`
- 외부 데이터는 collectors/에서만 가져오고, analytics/는 순수 계산(네트워크 금지)
- 테스트: `pytest` (네트워크 없이 합성 데이터로)

## Git
- 커밋 메시지 영문 conventional commits. 데이터 커밋은 `chore(data): ...`
- `.env`, 토큰, 로그, `.cache/`, `.venv/` 커밋 금지
