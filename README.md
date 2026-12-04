# market-intel-data

미국 시장 인텔리전스 데이터. 상시 켜진 맥북이 매일 07:40(KST) 수집·계산해 `data/`에 커밋하고,
[aiquantlab-web](https://github.com/danggyugit/aiquantlab-web)이 GitHub raw로 읽습니다.

- 운영 규칙: [CLAUDE.md](./CLAUDE.md)
- 맥북 설치: [docs/MAC_SETUP.md](./docs/MAC_SETUP.md)

## 출력 데이터 (`data/`)

| 파일 | 내용 | 원천 |
|---|---|---|
| `macro.json` | 금리·물가·고용·경기·유동성·신용·정책불확실성 카드 31개 (최신값, 직전 대비, 1년 대비, 10년 백분위, 5년 이력) | FRED |
| `liquidity.json` | 유동성 종합 점수(0~100)·국면, 요인 7개, 순유동성(연준 자산 − TGA − 역레포) 이력 + S&P 500 겹쳐보기 | FRED |
| `_manifest.json` | 실행 시각, 작업별 성공 여부, 시리즈별 최신 날짜와 stale 여부 | — |

웹에서 읽는 주소:
```
https://raw.githubusercontent.com/danggyugit/market-intel-data/main/data/<파일>.json
```

### 유동성 점수 방법
각 요인을 최근 10년 안의 백분위로 바꾸고(긴축 방향 요인은 반전), 가중평균합니다.
NFCI는 이미 표준화된 지수라 정규분포로 환산합니다.

| 요인 | 가중치 | 완화 방향 |
|---|---|---|
| 순유동성 13주 변화 | 25% | 증가 |
| M2 전년비 (발표 지연 8주 반영) | 15% | 증가 |
| 회사채 스프레드 (Baa−10Y) | 15% | 축소 |
| 금융여건지수 NFCI | 15% | 낮음 |
| 지급준비금 13주 변화 | 10% | 증가 |
| 달러(Broad) 13주 변화 | 10% | 약세 |
| 실질금리 10년 13주 변화 | 10% | 하락 |

65 이상 풍부 · 50~65 완만한 확장 · 35~50 중립·다소 긴축 · 35 미만 긴축.

## 로컬 실행

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m mi.pipeline     # data/*.json 생성 (~1분)
.venv/bin/python -m pytest -q       # 오프라인 테스트
```

## 로드맵

| 단계 | 내용 | 상태 |
|---|---|---|
| 1 | 수집 골격, FRED 매크로 확장, 유동성 종합 점수, launchd | ✅ |
| 2 | 원자재·VIX·S&P 1500 과열 지표 (yfinance, 맥북) + 과열 종합 점수 | |
| 3 | aiquantlab-web `/intel` 대시보드 한판 | |
| 4 | 온톨로지: 노드/엣지, 매크로→섹터 민감도, `/ontology` 그래프·충격 시뮬레이션 | |
| 5 | 정치·뉴스: EPU·GPR·GDELT + Claude Code 헤드리스 분류 | |
| 6 | SEC 공시에서 공급망·경쟁 관계 추출 (헤드리스), 백테스트 연동 | |
