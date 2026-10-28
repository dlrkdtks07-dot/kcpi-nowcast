# kcpi_bok_ml — 한국 CPI 나우캐스트

당월 소비자물가(헤드라인·근원) 전년동월비를 매일 예측한다. 금리·KTB 포지션에서
CPI 서프라이즈를 컨센서스 대비로 잡기 위한 모형.

| 트랙 | 코드 | 용도 |
|---|---|---|
| **운영** 성질별 라우팅 엔진 | `bokml/routed/` | `KCPI.bat` [1] 로 매일 돌림. 학습 불필요 |
| 연구 BOK 이슈노트 2024-25 품목군 ML | `bokml/*.py` | `--engine ml`. 운영 결과를 덮지 않음 |

인과 백테스트(D=25, 2024-01~2026-07) 전년동월비 MAE: 라우팅 **0.068** · 컨센서스 0.129 · RW 0.266.

## 매일 쓰는 것

```
KCPI.bat            메뉴 3개
  [1] 실행  (run)   수집 -> 품목군 검증 -> 공표 리뷰(새 공표월만) -> 예측 -> 대시보드   엔터 = 1
  [2] 대시보드 (dash)
  [3] 최초 설치 (setup)  패키지 + 과거자료 전체 수집, 이어서 [1]
```

결과: `out\dashboard.html` (예측·구간·성질별 기여도·**이전 달 예측 성과**·드라이버 경고·공표 리뷰 링크),
`out\nowcast_YYYYMM.csv`, `out\routed_report.txt`, 공표 리뷰 `out\review\index.html`.

## 폴더 지도

```
kcpi_bok_ml/
  KCPI.bat              운영 실행기 (CP949+CRLF 유지)
  cli.py                명령 진입점
  check_env.py          설치 점검
  bokml/
    routed/             ★ 운영 엔진
      engine.py           예측·인과 백테스트 공용 (predict_month), 드라이버 커널
      nature.py           성질 가중치 복원(NNLS)·라우팅표
      fastmodels.py       계절 SAR·전가커널 브리지
      data.py             캐시 적재, 가락·KAMIS·오피넷 드라이버 구성
      core.py             근원(식료품·에너지 제외) 재구성
      bottomup.py         개인서비스·외식 품목 상향식
      holidays.py         명절·연휴 노출도
      tariff.py events.py 공공요금 고시 등록부
      nowcast.py          운영 산출물 저장
    collect/kosis_live.py 수집기 본체 (KOSIS·오피넷·가락·ECOS)
    hierarchy.py        457품목 5단계 분류 (분류 근거는 여기 하나)
    panel.py features.py selection.py models.py news.py backtest.py evaluate.py
    drivers.py data.py nowcast.py report.py      연구 ML 트랙
  tools/
    fetch_daily.py fetch_kamis.py fetch_garak_items.py   매일 수집
    fetch_monthly.py(연구 ML 전 수동: 아래 셋 중 묵은 것만) fetch_fred.py fetch_weather.py fetch_macro.py discover.py probe_cpi_history.py
    extend_cpi_history.py build_group_events.py           가끔 / 연구용 수집
    release_review.py track_record.py forecast_changes.py scenario_table.py error_trace.py error_trace_page.py eval_kamis.py kamis_coverage.py
    make_dashboard.py
  config/               items.csv · tariff_events.csv(고시) · holidays.csv · public_holidays.csv ·
                        garak_map.csv · consensus.csv · events*.csv
  cache/                수집 원자료 (윈도우에서만 갱신, .env 키 필요)
  out/                  운영 결과 + archive/(실행별 스냅샷) + review/(공표 리뷰)
    diag/               수집·점검 로그
    research/           백테스트·실험 결과
  models/               연구 ML 학습 결과
  docs/
    USAGE.md            운영 절차·결과 읽는 법
    CHANGELOG.md        날짜별 개선·근거 수치·기각 목록
    REPORT.md           실험 보고 (1~7절)
    SPEC.md             연구 ML 경로 명세
  CLAUDE.md             코드 작업 규칙 (어기면 결과가 조용히 틀린다)
```

## 개발 시

```
python cli.py selftest     # 전 항목 PASS
python cli.py backtest     # 라우팅 인과 백테스트 (1분)
python cli.py nowcast --asof 2026-10-12 --offline
```

수집(KOSIS·ECOS·오피넷·가락·KAMIS)은 윈도우 호스트에서만 된다. 규칙은 `CLAUDE.md`.
