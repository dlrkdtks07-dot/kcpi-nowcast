# 운영 절차

## 매일 (10시 전후) — `KCPI.bat` → [1] (엔터)

메뉴는 [1] 실행 · [2] 대시보드만 · [3] 최초 설치 세 개다. [1] 은 매번 같은 다섯 단계를 돈다
(2~3분). 공표 직후 따로 할 일은 없다 — 새 공표월은 자동으로 감지해 리뷰·성과표를 다시 만든다.
인자로도 된다: `KCPI.bat run` / `dash` / `setup` (작업 스케줄러용, 끝에 멈추지 않는다).

1. **수집** — `fetch_daily.py`(KOSIS CPI·오피넷 제품별·국고채·환율·가락 합성),
   `fetch_kamis.py`(KAMIS 소매 최근 14일), `fetch_garak_items.py --years 1`(가락 품목별).
   CPI 캐시가 낡았으면 여기서 멈춘다 (exit 2).
2. **품목군 검증** — `cli.py hierarchy --quiet` (1초). 1/2/9/23/30/33 품목군, 457품목,
   가중치 990.7, 공표지수 재현 '불일치' 0건이 아니면 멈춘다 → 통계청 기준 개편 의심,
   `python cli.py hierarchy` 로 상세표를 볼 것.
3. **공표 리뷰** — 새 CPI 공표월이 있을 때만 `out\review\review_YYYY-MM.html` 생성.
4. **예측** — `cli.py nowcast` (라우팅 엔진). `out\nowcast_YYYYMM.csv`,
   `out\routed_report.txt`, `out\nowcast_latest.json`, `out\archive\` 스냅샷.
5. **대시보드** — `out\dashboard.html`. '이전 달 예측 성과' 카드는 새 공표월이 생기거나 엔진 코드가
   바뀔 때만 다시 계산한다(약 40초, `tools/track_record.py`).

단계별 종료코드는 `out\logs\kcpi_runs.log` 에 한 줄씩 쌓인다.

오피넷 API 는 최근 7일만 준다. **7일 넘게 거르면 유가 히스토리에 구멍이 난다** —
그때는 웹 CSV 를 `cache\opinet_hist_YYYY.csv` 로 넣고 [3].

## 최초 1회 — [3] 최초 설치

패키지 설치 → 자체검증 → 과거자료 전체(KOSIS 강제 갱신, KAMIS 2016~, 가락 품목별 6년,
오피넷 웹 CSV 반영) → 이어서 매일 과정. `cache\kosis_cpi.csv` 가 없으면 [1] 을 골라도 이것부터 한다.

## 메뉴에서 뺀 것 (명령으로)

```
python tools\release_review.py --month YYYY-MM --open  특정 월 공표 리뷰
python cli.py hierarchy                               품목군 재현 상세표
```

## 공공요금 고시

공공요금 고시(전기·가스 요금, 통신 감면 등)가 발표되면 `config\tariff_events.csv` 에
date/item/pct/known_date 를 적고 `python cli.py tariff` 로 확인.

## 결과 읽는 법

- **전년동월비 / 구간** — 구간은 최근 24개월 인과 백테스트 |오차| 실측 분위수.
- **성질별 기여도** — 각 줄 끝에 경로·드라이버(`bridge_veg(veg hl12 ..., kamis_veg ...)`)와
  당월 커널값(%)이 나온다.
- **`** 낡은 드라이버`** — 기준일보다 10일 넘게 수집이 멈춘 계열. 그 계열의 당월 신호는
  0 으로 처리된다. 대시보드 상단 경고에도 뜬다. 수집부터 고칠 것.
- **근원** — 식료품·에너지 제외 재구성지수. 공표 근원지수와 수준 차이가 있을 수 있다.
- **이전 달 예측 성과** — 최근 12개 공표월의 예측(인과 재현 D=25, 운영 최종값은 2026-09부터) vs 실적,
  괴리, 크게 빗나간 성질, 원인 후보 품목(전월비와 평년 동월). 아래 '성질별 괴리 추이' 표로 월별 변화를,
  '월별 상세'를 펼치면 성질 기여와 총지수 기여 상위 품목(전월비 %, 기여 %p, 이례 %p)을 본다.
  CSV: `out\research\track_record.csv`.

- **전월비 시나리오** — 최신 공표 지수에서 출발해 '앞으로 매달 전월비가 −0.2~+0.6%면 전년동월비가
  얼마가 되나'를 연말까지(최소 4개월) 헤드라인·근원 두 표로 보여준다. '평년' 열은 직전 5년 같은 달
  전월비 중앙값을 매달 적용한 경로. 근원은 공표 '식료품 및 에너지 제외' 지수(ECOS)를 쓰고, 아직
  못 받았으면 재구성 근원으로 대신한다(표 제목에 표시). 엑셀 양식 파일: `out\scenario_YYYYMM.xlsx`.

- **예측 변동 요인** — 이번 달 예측이 실행마다 왜 바뀌었는지. 첫 실행 대비 성질별 기여 변화 막대와
  실행별 기록(헤드라인·근원, 전회 대비, 가장 크게 움직인 성질과 그 드라이버 변화율). 예: '채소 −0.005 —
  가락 채소 −12.1% → −13.0%' = 가락시장 채소값이 더 내려가 예측을 0.005%p 낮췄다는 뜻.

## 성능 재측정 · 분석 (수동)

```
python cli.py backtest                    # out\research\backtest_routed_D25.csv
python tools\error_trace.py --day 15      # 괴리 역추적 out\research\error_trace.html
python tools\eval_kamis.py --day 25       # KAMIS 드라이버 채택 검증
python tools\kamis_coverage.py --all      # KAMIS 품목 매핑 점검 out\diag\
```

## 연구 ML 트랙

```
python cli.py train                       # 10~15분, models\
python cli.py nowcast --engine ml         # out\nowcast_ml_*  (운영 결과를 덮지 않음)
python cli.py compare --levels l1,l3,l5,l6
```

## 문제가 생기면

| 증상 | 원인·조치 |
|---|---|
| `UnicodeDecodeError` | 코드에 `encoding=` 누락. `KCPI.bat` 은 `PYTHONUTF8=1` 을 켠다 |
| `PermissionError` (cache) | 엑셀이 CSV 를 열어 둠 / 읽기 전용 속성 |
| bat 이 REM 줄을 실행 | bat 이 UTF-8/LF 로 저장됨. CP949+CRLF 로 다시 저장 |
| 수집 403 | 윈도우 호스트가 아닌 곳(VM·컨테이너)에서 실행 |
| CPI 낡음 exit 2 | `.env` 의 KOSIS_KEY 확인 후 `python tools\fetch_daily.py --force --only cpi` |
