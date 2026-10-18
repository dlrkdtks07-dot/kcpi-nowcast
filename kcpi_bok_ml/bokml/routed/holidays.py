"""명절(설날·추석) 이동 효과 — 조사일 노출도 (2026-09-21).

왜 필요한가
-----------
계절더미는 '9월은 보통 이렇다'만 잡는다. 그런데 명절은 음력이라 양력 날짜가
매년 최대 한 달 가까이 움직인다. 2024 추석 9/17, 2025 10/6, 2026 9/25 처럼
움직이면 제수용품 수요 급등이 걸리는 **달과 조사일이 달라진다.**
통계청은 5·15·25일에만 가격을 조사하므로, 같은 9월이라도 조사일이 명절
직전 2주 안에 들어오느냐에 따라 지수가 다르게 찍힌다.

무엇을 넣는가 (계열당 1열, 값 0~1)
    hol_pre = 그 달 조사일 3회 중 [명절-14일, 명절-1일] 구간에 든 비율

명절 이후 되돌림 열(hol_post)도 만들어 봤지만 백테스트가 나빠졌다
(2020-01~2022-12 +0.003, 두 열 모두 넣을 때). 표본이 짧아 계수 하나를 더
추정할 여력이 없다 — 지금은 `hol_pre` 한 열만 쓴다. include_post=True 로
다시 실험할 수 있게 함수는 남겨 둔다.

설날·추석을 합산한다(두 명절이 같은 달에 겹치는 일은 없다). 계절더미는
평균 계절성을, 이 두 열은 **그 해의 명절 위치 편차**를 맡는다.

날짜는 `config/holidays.csv` (2005~2035, 음력 변환 결과)에서 읽는다. 사내
오프라인 환경을 위해 변환 라이브러리를 런타임 의존성으로 두지 않는다.
표가 없거나 예측월이 표 밖이면 두 열 모두 0 이 되어 기존 계절 SAR 과 같아진다.
"""
from __future__ import annotations

import functools
import pathlib

import numpy as np
import pandas as pd

from . import fastmodels as fm

PRE_DAYS = 14          # 명절 전 수요 급등 구간
POST_DAYS = 10         # 명절 후 되돌림 구간


@functools.lru_cache(maxsize=4)
def _dates(path: str) -> tuple:
    p = pathlib.Path(path)
    if not p.exists():
        return ()
    df = pd.read_csv(p, encoding="utf-8-sig")
    return tuple(pd.to_datetime(df["date"]).sort_values())


def holiday_exposure(index: pd.DatetimeIndex, path=None,
                     include_post: bool = False) -> pd.DataFrame:
    """월 인덱스 -> 명절 노출도 행렬 (기본 hol_pre 한 열)."""
    if path is None:
        path = pathlib.Path(__file__).resolve().parents[2] / "config" / "holidays.csv"
    hol = _dates(str(path))
    idx = pd.DatetimeIndex(index)
    pre = np.zeros(len(idx))
    post = np.zeros(len(idx))
    if hol:
        for i, m in enumerate(idx):
            days = [m + pd.Timedelta(days=d - 1) for d in fm.SURVEY_DAYS]
            for h in hol:
                if abs((h - m).days) > 60:
                    continue
                pre[i] += sum(1 for d in days
                              if h - pd.Timedelta(days=PRE_DAYS) <= d < h)
                post[i] += sum(1 for d in days
                               if h <= d <= h + pd.Timedelta(days=POST_DAYS))
    n = len(fm.SURVEY_DAYS)
    out = {"hol_pre": pre / n}
    if include_post:
        out["hol_post"] = post / n
    return pd.DataFrame(out, index=idx)


# ---------------------------------------------------------------------------
# 연휴 여행 노출도 (2026-10-07)
# ---------------------------------------------------------------------------
#: 연휴 노출도를 넣는 성질 / 근원 품목군. 해외·국내단체여행비, 국제·국내항공료,
#: 승용차임차료, 콘도·호텔숙박료가 연휴가 낀 달에 급등한다 (2025-10 추석
#: 10일 연휴, 2026-02 설, 2026-05 연휴). 명절 노출도(hol_pre)는 '명절 직전
#: 조사일'이라 여행 수요를 못 잡고, 계절더미는 명절·대체공휴일 이동을 모른다.
TRAVEL_NATURES = ("개인서비스",)
TRAVEL_CORE_GROUPS = ("persvc_exdin",)

#: 연휴로 치는 최소 연속 휴무일(주말 포함).
TRAVEL_MIN_RUN = 3


@functools.lru_cache(maxsize=2)
def _offdays(path: str) -> pd.Series | None:
    p = pathlib.Path(path)
    if not p.exists():
        return None
    df = pd.read_csv(p, encoding="utf-8-sig")
    hol = set(pd.to_datetime(df["date"]).dt.normalize())
    days = pd.date_range(f"{min(hol).year}-01-01", f"{max(hol).year}-12-31")
    return pd.Series([(d.weekday() >= 5) or (d in hol) for d in days], index=days)


def travel_exposure(index: pd.DatetimeIndex, path=None) -> pd.DataFrame:
    """월 인덱스 -> 'hol_trav' = 그 달의 '연휴 속 평일 공휴일' 수.

    주말 포함 TRAVEL_MIN_RUN(3)일 이상 이어지는 휴무 구간에 든 평일 공휴일
    (대체·임시공휴일 포함)을 센다. 평범한 주말은 0, 금요일 공휴일 3일 연휴는 1,
    2025-10 추석 연휴(10/3~10/9)는 5.

    날짜는 config/public_holidays.csv (date,name). 정부가 임시공휴일을 새로
    지정하면 이 파일에 한 줄 추가할 것 — 빠지면 그 달 여행 수요를 못 본다.
    표 범위 밖의 달은 0 (= 기존 계절 SAR 과 같음).

    인과 백테스트 (2020-01~2026-09, 개인서비스 + 근원 persvc_exdin 에만 적용)
      헤드라인 YoY MAE  D=25 0.1767->0.1749 / 2023~ 0.0968->0.0930 / 2024~ 0.0766->0.0728
                        D=15 0.1831->0.1811 / 2023~ 0.1141->0.1116 / 2024~ 0.0921->0.0878
      근원 YoY MAE           0.1425->0.1391 / 2023~ 0.0777->0.0730 / 2024~ 0.0784->0.0723
      개인서비스 기여오차 MAE 2023~ 0.0467->0.0400. 12개 비교 모두 개선(DM p 0.12~0.35).
      시험했으나 기각: 연속 4일 이상만(L4), 주말 포함 일수(L3), 익월 선행열, 외식 적용.
    """
    if path is None:
        path = pathlib.Path(__file__).resolve().parents[2] / "config" / "public_holidays.csv"
    off = _offdays(str(path))
    idx = pd.DatetimeIndex(index)
    if off is None:
        return pd.DataFrame({"hol_trav": np.zeros(len(idx))}, index=idx)
    run = off.groupby((off != off.shift()).cumsum()).transform("size")
    x = (off & (run >= TRAVEL_MIN_RUN) & (off.index.weekday < 5)).astype(float)
    m = x.groupby(x.index.to_period("M")).sum()
    m.index = m.index.to_timestamp()
    return pd.DataFrame({"hol_trav": m.reindex(idx).fillna(0.0).to_numpy()}, index=idx)
