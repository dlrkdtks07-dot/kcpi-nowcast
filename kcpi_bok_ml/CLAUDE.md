# kcpi_bok_ml 작업 규칙

한국 CPI 나우캐스트. **운영 = 성질별 라우팅 엔진(`bokml/routed/`)**, 연구 = BOK 이슈노트
2024-25 품목군 ML(`bokml/*.py`, `--engine ml`). **이 폴더가 전부다** — `..\_archive` 의
구버전에서 코드를 다시 가져오지 말 것.

- 날짜별 개선 근거·수치·기각 목록: `docs/CHANGELOG.md` (구 CLAUDE.md 원문 포함)
- 실험 보고: `docs/REPORT.md` · ML 경로 명세: `docs/SPEC.md` · 운영 절차: `docs/USAGE.md`
- 구조를 바꾸면 이 문서와 `README.md` 의 폴더 지도를 같이 고칠 것.

## 폴더

```
cli.py            진입점 (nowcast / backtest / selftest / hierarchy / tariff / train ...)
KCPI.bat          운영 실행기. 메뉴 3개: [1] run 수집·검증·리뷰·예측·대시보드 [2] dash [3] setup — CP949+CRLF
bokml/routed/     운영 엔진     engine(예측·백테스트 공용) nature(성질 복원·라우팅표)
                                fastmodels(SAR·브리지) data(캐시 적재·드라이버) core(근원)
                                bottomup(품목 상향식) holidays tariff events nowcast(저장)
bokml/*.py        연구 ML 트랙  hierarchy(457품목 5단계 — 분류 근거는 여기 하나) panel
                                features selection(Boruta) models news backtest evaluate
bokml/collect/    수집기 본체  kosis_live (KOSIS·오피넷·가락·ECOS)
tools/            수집(fetch_*) · 점검(kamis_coverage, discover, probe_*) ·
                  분석(error_trace, eval_kamis, release_review, track_record) · make_dashboard
config/           items.csv, tariff_events.csv(고시 등록부), holidays.csv, public_holidays.csv,
                  garak_map.csv, consensus.csv ...
cache/            수집 원자료 (윈도우에서만 갱신)
out/              운영 결과: dashboard.html, nowcast_YYYYMM.csv, nowcast_latest.json, track_record.json,
                  nowcast_history.csv, routed_report.txt, archive/(매 실행 스냅샷), review/(공표 리뷰)
out/diag/         수집·점검 로그 (discover_*, *_log.csv, driver_freshness, kamis_coverage)
out/research/     백테스트·실험 (backtest_routed_D*, error_trace*, eval_kamis_*, pred_*)
models/           연구 ML 학습 결과 (운영엔 불필요)
docs/             REPORT · SPEC · USAGE · CHANGELOG
```

## 운영 엔진 구성 (2026-10-12 현재)

11성질(농산물은 공표 품목군 4개로 분할 → 14성질) 공표지수 전월비 예측 →
직전월 가치비중 합산 → 공표 총지수로 전년동월비. 근원(식료품·에너지 제외 재구성)은
`core.py` 가 근원 품목군 17개로 같은 방식.

| 성질 | 경로 | 드라이버 / 비고 |
|---|---|---|
| 채소 | bridge_veg | 가락 채소(`agri_veg`) + KAMIS 채소 |
| 과실 | bridge_fruit | 가락 과실 CPI가중 연쇄지수 + KAMIS 과실, 릿지 2 |
| 곡물 | bridge_agri | KAMIS 곡물 (가락 합성은 해롭다) |
| 기타농산물 | bridge_agri | 가락 합성 `agri` + KAMIS 기타 |
| 축산물 / 수산물 | bridge_agri | KAMIS 500 / 600, 릿지 2 |
| 석유류 | oil_items | 휘발유·경유·등유·LPG 품목별 오피넷 브리지(단일절편). LPG 는 `opi_lpg` 36개월 전까지 휘발유 대용 |
| 전기가스수도·공공서비스 | event→SAR | `config/tariff_events.csv` 고시 |
| 집세 | ar_persist | |
| 개인서비스 / 외식 | 품목 상향식 100% / 50% | `bottomup.NATURE_BLEND`, 연휴 노출도 `hol_trav` |
| 가공식품·공업제품 | sar | 공업제품은 공표 6개 성질지수로 NNLS 분할 |

공통: 계절더미+AR 릿지 0.5(`_RIDGE`), 반감기 48개월 감쇠가중(`_DECAY_HL`), 신선식품 명절
노출도 `hol_pre`, 예측구간 = 최근 24개월 |오차| 실측 분위수, 학습 시작 `data.SAMPLE_START`(2015-01).

인과 백테스트 기준선 (D=25, 전년동월비 MAE, 2026-10-12 재측정):
전체 2020-01~ **0.173** · 2023-01~ **0.091** · 2024-01~2026-07 **0.068** (RW 0.266) /
근원 0.135 · 0.065 · 0.063. 컨센서스 0.129(2024-01~2026-07).

### 당월 드라이버 처리

- 조사일(5·15·25) 중 D일 이하 관측만. 아직 안 온 조사일은 최신 관측값으로 이월
  (`engine.CARRY_FORWARD`). `Kernels` 가 달력일 직전값으로 채운다 — 조사일에 행이 없다고
  당월 신호를 버리지 말 것. `routed/data.load_daily` 는 ffill 하지 않는다.
- **기준일보다 10일 넘게 묵은 계열은 당월 신호 0** (`engine.STALE_DAYS`, 2026-10-12).
  수집이 멈춘 계열의 지난달 움직임을 이번 달 신호로 착각하지 않게 한다. 리포트에
  `** 낡은 드라이버` 로 뜨면 수집부터 고칠 것.
- 오피넷 API 는 최근 7일뿐 — **daily 를 7일 넘게 거르면 구멍이 난다**. 과거는 웹 CSV
  (`cache/opinet_hist*.csv`) + `KCPI.bat setup`([3]) 으로만 메운다.
- 가락 합성(`garak_hist.csv`)은 `--force` 때만 재구축(품목 구성이 바뀌므로 자동 금지).
  평소에는 `fetch_daily` 가 최근치(`garak_daily_v2.csv`, 누적)를 수준 맞춰 **파일 뒤에 이어 붙인다**
  (`extend_garak_hist`, 2026-10-28 — 엔진 접합값과 동일). 공백이 14일을 넘으면 붙이지 않고 경고. 가락 품목별(`garak_items.csv`)은
  `fetch_garak_items.py --years 1` 로 매일 증분.

### 라우팅 시점 규율 — 어기면 백테스트가 조용히 좋아진다

1. 성질 가중치(NNLS)는 `fit_end = t-1` 로 매월 다시 추정한다.
2. 공표지수 역산 이벤트는 당월 입력으로 절대 쓰지 않는다 (과거 이벤트월 마스크에만,
   판정도 t-1 까지 자료로). 당월 충격은 `tariff_events.csv` 중 `known_date <= t월 D일` 만.
3. 당월 드라이버는 조사일 중 D일 이하만. D를 격자로 올림하지 말 것.
4. 백테스트와 운영이 **같은 함수** `engine.predict_month` 를 쓴다. 따로 짜지 말 것.
5. `python cli.py selftest` 의 '라우팅:' 항목이 위 규율을 감시한다.

### 공공요금 고시 등록부 (`config/tariff_events.csv`)

- 고시는 사전 공표라 예측에 쓸 수 있는 유일한 정책 정보다. 등록부에는
  date/item/pct/known_date 만 적는다 — 성질·품목군·가중치는 자동으로 붙는다.
- 일시 감면은 **감면월과 환원월 두 행**. 환원 pct = 1/(1+감면)-1.
- 충격은 직전월 가치비중(w_i·I_i / w_N·I_N)으로 환산한다 (고정가중은 환원월을 과대 계산).
- `python cli.py tariff` 로 검증 (분기별 전기요금 발표 직후).

### 하지 말 것 (운영 엔진)

- 품목성질표 **공식 가중치(석유류 46.6 등)를 고정해 쓰지 말 것** — 공표 공업제품 지수를
  재현 못 한다. NNLS 복원 가중치를 쓴다.
- 과실 드라이버를 고정기준 제본스로 되돌리지 말 것 (사과 품종 교체로 수준이 뛴다).
- 석유류 브리지에 월 더미를 다시 넣지 말 것 (`OIL_SEASONAL=False`).
- KAMIS 드라이버는 `engine.KAMIS_DRIVER` 에 적힌 성질에만 붙는다. 새 성질은
  `tools/eval_kamis.py` 인과 검증 후에만.
- 품목군 ML(`--engine ml`)은 연구용이다 (같은 기간 0.17~0.19, 컨센서스보다 나쁨).
  결과는 `out/nowcast_ml_*` 로만 나가며 대시보드·예측이력을 덮지 않는다.

## 절대 어기지 말 것 (공통)

1. **`items.csv` 의 `nature` 열(자동분류)을 쓰지 않는다.** 공표지수를 재현하지 못한다
   (가공식품 corr 0.50, 공공서비스 0.15). 분류 근거는 `bokml/hierarchy.py` 하나뿐이다.
2. **시점 규율.** CPI 파생 설명변수는 시차 1 이상만. 일별 드라이버만 당월(lag0).
   시계 h 예측은 설명변수를 h개월 shift. Boruta 재선택도 그 시점까지의 데이터로만.
3. **결측을 0 으로 채우지 않는다.** 특히 과거 확장 구간에서 존재하지 않던 품목.
4. **Boruta 입력에 `dropna()` 를 그대로 쓰지 않는다.** `selection.usable_columns` 가 행 대신
   커버리지 낮은 열을 버린다. 폴백은 자기 시차 + 전용 드라이버.
5. **드라이버는 품목군에 맞게, 변환은 목표에 맞게.** 공용 풀 투입은 짧은 표본에서 역효과.
   목표가 d(YoY) 면 드라이버도 dYoY 를 함께 (`features.expand_transforms`).
6. **(ML) 헤드라인은 공표 총지수 YoY 앵커 + 가치가중 변화분** (`panel.headline_from_dyoy`).
   고정가중은 기준월 수준이 다른 품목군(2025-08 휴대전화료)에서 틀린다.
7. **분류를 바꾸면 `python cli.py hierarchy` 재현 검증을 다시 돌린다.** 1/2/9/23/30/33 품목군,
   457품목, 가중치 990.7. 구성원 판정을 상관 극대화로 탐색하지 말 것 (과적합한다).
8. ECOS/KOSIS/오피넷/가락/KAMIS 수집은 **윈도우 호스트에서만** 된다 (컨테이너·VM 은 403).
9. **(ML) 뉴스변수 시차는 (12,)**. L0 는 공표지수 역산이라 백테스트에 답을 넣는 것이다.
   백테스트는 `news.news_asof` 로 train_end 까지 자료로 재구성한다.
10. **뉴스변수에 등급화(grade)를 쓰지 않는다.** 역산 충격은 크기를 정확히 아니 원값을 쓴다.
11. **시계열 시차는 날짜로 맞춘다.** `Series.shift(L)` 은 위치 기준이라 예측 행이 없으면
    조용히 0 이 된다. `index + DateOffset(months=L)` 후 reindex.
12. **새 변환·시차·드라이버를 넣으면 목표와의 상관을 먼저 잰다.** '코드가 돈다'와
    '변수가 작동한다'는 다르다.

## 외생변수 (ML 트랙)

- **월별 공표 자료는 t월 값이 t+2월에야 나온다.** `drivers._lag_by_prefix` 에 공표시차를
  반영할 것 — 안 하면 기본 1개월. 일별(OIL/AGRI/FX/YT)만 0.
- **학습창은 가장 짧은 공용 드라이버가 결정한다.** 새 공용 드라이버는 관측 시작월부터
  확인. 짧은 계열은 공용으로 두지 말고 품목군에 귀속(`drivers.GROUP_DRIVERS`).
- 기상은 평년편차(같은 달 확장창 평균의 1기 시프트), 기상은 농축수산물에만,
  국제식량은 가공식품·축산·수산에만, 국제유가는 석유류에만 노출.
- 드라이버 신선도는 계열별 공표시차로 판정 (`drivers.freshness_state`).

## 수집 계열을 병합할 때

- `combine_first` 는 라벨이 같고 내용만 달라도 경고 없이 통과한다 → 겹치는 구간 대조
  검사를 붙일 것 (`tools/fetch_daily.py::_guard_overwrite`). 같은 계열 출처차 0.005%p,
  만기 한 칸 차이는 0.2%p 대.
- 새 항목코드는 `--probe-rates` 같은 조회로 **이름을 눈으로 확인**한 뒤 넣는다.
- discover CSV 는 `pd.read_csv(..., dtype=str)` 로 (앞자리 0 코드).
- 계열이 살아 있는지 END_TIME 을 볼 것 (`101Y004` M2 는 2004-09 에 끝난 표).
- ECOS 국고채: 1년 010190000 · 2년 010195000 · 3년 010200000 · 5년 **010200001** ·
  10년 010210000 · 20년 010220000 · 30년 010230000 · 50년 010240000
- ECOS 환율: 원/달러 0000001 · 위안 0000053 · 엔(100) 0000002 · 유로 0000003 ·
  파운드 0000012 · 캐나다달러 0000013 · 스위스프랑 0000014
- KOSIS: 서비스업생산 `DT_1KC2020` · 전세 `DT_1YL13602E` · 월세 `DT_1YL20152E` ·
  전산업생산 `DT_1JH20201` · 소매판매 `DT_1K41012` · 경기종합 `DT_1C8015` ·
  경제활동인구 `DT_1DA7001S`

## 인코딩 — 한국어 윈도우에서 실제로 터진 것들

1. **`.bat` 은 CP949 + CRLF.** 리눅스에서 만들면 LF+UTF-8 이 되어 cmd 가 REM 줄까지
   실행한다. `chcp 949`, CP949 밖 문자(em dash 등) 금지.
2. **`REM` 줄에 앰퍼샌드 금지.** `if cond cmd& goto :x` 는 goto 가 항상 실행된다 → 괄호로.
3. **파이썬 텍스트 입출력은 `encoding=` 을 반드시 명시.** 저장소 텍스트 자산은 전부 UTF-8.
4. **윈도우 읽기 전용 속성** — 캐시에 쓰기 전 `kosis_live.ensure_writable()`.
   그래도 막히면 엑셀이 그 CSV 를 열어둔 것이다.

## 명령

```
python cli.py selftest      # 전 항목 PASS (LGBM·CatBoost 미설치 환경은 그 2건만 FAIL)
python cli.py hierarchy     # 재현 검증표에 '불일치' 없어야 한다
python cli.py nowcast       # 매일. 라우팅 엔진 (학습 불필요). --asof YYYY-MM-DD --offline
python cli.py backtest      # 라우팅 인과 백테스트 (1분) -> out/research/backtest_routed_D25.csv
python cli.py tariff        # 고시 등록부 점검
python tools/error_trace.py [--day 15]   # 괴리 역추적 -> out/research/error_trace.html
python tools/release_review.py [--month YYYY-MM]  # 공표 리뷰 -> out/review/
python tools/kamis_coverage.py [--all]   # KAMIS 매핑 점검 -> out/diag/
python tools/track_record.py [--force]   # 이전 달 예측 성과 (대시보드 카드) -> out/track_record.json
python tools/scenario_table.py           # 전월비 시나리오별 전년동월비 경로 (헤드라인·근원) -> out/scenario_*.csv/.xlsx
python tools/forecast_changes.py         # 이번 달 예측이 실행마다 왜 바뀌었나 (성질별 기여 + 드라이버 변화)

# 연구 ML
python cli.py train
python cli.py nowcast --engine ml
python cli.py backtest --engine ml --level l5 --start 2023-01-01 --reselect 12 --refit 3
python cli.py compare --levels l1,l3,l5,l6
```

공표 근원지수는 `fetch_daily.py` 의 `core` 작업이 ECOS 901Y009/901Y010 에서 **이름으로** 찾아 `cache/core_official.csv` 에 받는다
(없으면 시나리오표는 재구성 근원으로 대신하고 표 제목에 그렇게 적는다).

운영은 `KCPI.bat` 하나로 한다. **메뉴는 3개로 유지 — 늘리지 말 것** — 공표월 감지·재계산 판단은 각 도구가 스스로 한다 (단계별 종료코드는 `out/logs/kcpi_runs.log`). 수집 단계는 `fetch_daily.py`(KOSIS CPI·오피넷·금리·환율·가락)
→ `fetch_kamis.py`(최근 14일) → `fetch_garak_items.py --years 1`.
기상·FRED·ECOS/KOSIS 거시(`weather_monthly`, `macro_*`)는 **연구 ML 전용 — 운영 엔진은 읽지 않는다.**
KCPI.bat 에서 빼고 신선도 경고에서도 뺐다(2026-10-28). 연구 ML 을 돌리기 전에
`python tools/fetch_monthly.py`(묵은 원천만 최근 12개월 재수집). 가끔: `fetch_macro.py --probe`, `discover.py plan`.

## 열린 과제

1. 오피넷 LPG 히스토리 — `opinet_products.csv` 의 lpg 는 2026-09-29 부터 13일뿐(30일 미만은
   적재 제외). 웹 CSV(평균판매가격>제품별>일간)로 백필하기 전까지 LPG 는 휘발유 대용.
2. `config/public_holidays.csv` 2026-05-01 노동절이 실제 공휴일인지 확인 (표에는 들어 있다).
3. 2025년 기준 개편(455품목, 2026-12 예정) 대응.
4. 끊긴 외생 계열(연구 ML 만 영향, 2026-10-28 확인): FRED `CN_CPI` 2025-04 에서 멈춤(대체 `CN_CPI_alt` 도 미수집),
   KOSIS 전세·월세가격지수 2026-01 에서 멈춤(통계표 개편 의심 — `fetch_macro.py --probe`),
   ECOS `MAC_kospi` 2026-06 에서 멈춤. 윈도우에서 응답 확인 후 코드 교체.
