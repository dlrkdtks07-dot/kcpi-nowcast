"""설명변수 생성 — 논문 <참고2> tcode 변환 + 시차 3개월.

논문은 593개 원변수를 정상시계열로 변환한 뒤 당월 포함 4개 시차
(t, t-1, t-2, t-3) 를 붙여 총 2,372개 설명변수를 만든다.
여기서는 같은 구조를 유지하되, 실제로 확보된 변수만 사용한다.

tcode
-----
1 : 변환하지 않음        (예: 전년동월비로 이미 공표되는 지표, 더미)
2 : 전월대비 상승폭(차분) (예: 금리, 실업률)
5 : 전월대비 상승률(%)    (예: 지수·가격 레벨)

시점 규율 (look-ahead 방지)
--------------------------
- CPI 계열은 t월 예측 시 t-1월까지만 관측된다 (t월 지수는 다음달 초 공표).
- 일별 드라이버(유가·농산물 도매가)는 t월 D일까지의 월중 누적평균을
  당월(t) 관측치로 쓸 수 있다. 이것이 나우캐스팅의 정보 우위다.
- ``asof_day`` 로 매 시점 사용 가능한 정보만 잘라낸다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TCODE_NONE, TCODE_DIFF, TCODE_PCT = 1, 2, 5


def expand_transforms(s: pd.Series, tcode: int) -> dict[str, pd.Series]:
    """외생변수 하나를 목표변수와 '차수가 맞는' 여러 변환으로 펼친다.

    왜 필요한가
    -----------
    목표가 전년동월비의 전월차라면  d(YoY)_t = MoM_t - MoM_{t-12}  이다.
    드라이버를 전월비(tcode 5)로만 넣으면 -MoM_{t-12} 항이 통째로 빠져서,
    모형이 드라이버를 제대로 쓸 방법이 아예 없다.

    실측(2021-01~2026-07, 조사일 D=25):

        품목군        MoM만    dYoY      둘다
        휘발유        0.605    0.995    0.995   <- R²
        경유          0.628    0.995    0.995
        기타석유류     0.315    0.695    0.725

    드라이버 매칭(경유 CPI vs 오피넷 경유 MoM 상관 0.998)은 이미 맞았는데
    변환이 안 맞아서 정보의 대부분을 버리고 있었다. 그래서 tcode 하나만
    쓰지 않고 수준·전월비·전년동월비·그 차분을 함께 제공한다.
    """
    s = s.astype(float)
    if tcode == TCODE_PCT:
        yoy = s.pct_change(12) * 100.0
        return {"mom": s.pct_change() * 100.0, "yoy": yoy, "dyoy": yoy.diff()}
    if tcode == TCODE_DIFF:
        d12 = s.diff(12)
        return {"d": s.diff(), "d12": d12, "dd12": d12.diff()}
    return {"lvl": s, "d12": s.diff(12)}


def transform(s: pd.Series, tcode: int) -> pd.Series:
    if tcode == TCODE_NONE:
        return s.astype(float)
    if tcode == TCODE_DIFF:
        return s.astype(float).diff()
    if tcode == TCODE_PCT:
        return s.astype(float).pct_change() * 100.0
    raise ValueError(f"unknown tcode {tcode}")


def monthly_from_daily(daily: pd.Series, asof_day: int | None = None,
                       how: str = "mean") -> pd.Series:
    """일별 시계열 -> 월별. asof_day 를 주면 매월 1~D일 누적평균(MTD)."""
    d = daily.dropna().copy()
    d.index = pd.to_datetime(d.index)
    if asof_day is not None:
        d = d[d.index.day <= int(asof_day)]
    grp = d.groupby(pd.Grouper(freq="MS"))
    return grp.mean() if how == "mean" else grp.last()


def add_lags(df: pd.DataFrame, lags: int = 3, contemporaneous: bool = True
             ) -> pd.DataFrame:
    """당월(t) 포함 lag 0..lags. contemporaneous=False 면 lag 1..lags."""
    out = {}
    start = 0 if contemporaneous else 1
    for c in df.columns:
        for L in range(start, lags + 1):
            out[f"{c}__L{L}"] = df[c].shift(L)
    return pd.DataFrame(out, index=df.index)


def seasonal_dummies(index: pd.DatetimeIndex) -> pd.DataFrame:
    m = pd.get_dummies(index.month, prefix="M").astype(float)
    m.index = index
    return m.drop(columns=[c for c in m.columns if c.endswith("_12")],
                  errors="ignore")


class FeatureSet:
    """품목군 예측용 설명변수 행렬을 만든다.

    Parameters
    ----------
    group_panel : 품목군 지수 패널 (month x group)
    exog : {name: (series, tcode, is_monthly_asof)}  월별로 이미 정리된 외생변수
    lags : 시차 개수 (논문 3)
    """

    def __init__(self, group_panel: pd.DataFrame,
                 exog: dict[str, tuple[pd.Series, int]] | None = None,
                 lags: int = 3):
        self.panel = group_panel
        self.exog = exog or {}
        self.lags = lags

    def build(self, target_kind: str = "yoy") -> tuple[pd.DataFrame, pd.DataFrame]:
        """(X, Y) 반환. Y = 품목군별 목표 상승률, X = 공통 설명변수 행렬.

        CPI 파생 설명변수는 전부 시차 1 이상만 사용한다 (당월 미공표).
        외생변수는 당월(lag0) 포함 — 나우캐스팅 정보 우위의 원천.
        """
        idx = self.panel.index
        yoy = self.panel.pct_change(12) * 100.0
        if target_kind == "yoy":
            Y = yoy
        elif target_kind == "mom":
            Y = self.panel.pct_change() * 100.0
        elif target_kind == "dyoy":
            # 전년동월비의 전월차. 트리계열은 학습구간 밖으로 외삽하지 못해
            # YoY 레벨을 직접 예측하면 물가 급등국면에서 크게 과소예측한다.
            # 차분을 예측한 뒤 직전 YoY 에 더해 복원하면 이 문제가 사라진다.
            Y = yoy.diff()
        else:
            raise ValueError(target_kind)

        cpi_mom = self.panel.pct_change() * 100.0
        cpi_yoy = self.panel.pct_change(12) * 100.0
        cpi_mom.columns = [f"g_mom_{c}" for c in cpi_mom.columns]
        cpi_yoy.columns = [f"g_yoy_{c}" for c in cpi_yoy.columns]

        blocks = [
            add_lags(cpi_mom, self.lags, contemporaneous=False),
            add_lags(cpi_yoy, self.lags, contemporaneous=False),
        ]
        if self.exog:
            # **공표시차만큼 미리 민다.** 외생변수를 일괄 L0 부터 쓰면
            # 월별 공표 자료(PPI·수입물가·서비스업생산·미 CPI 등)에서
            # 미래 정보를 보게 된다 — t월 PPI 는 t+2월에야 나오는데
            # t월 CPI 예측에 t월 PPI 를 쓰는 꼴이다.
            #
            # 2026-09-03 감사에서 실제로 발견됐다: top5 에 든 것만 17건,
            # 해당 품목군 가중치 합 614.2(62%). 백테스트가 그만큼
            # 낙관적이었다.
            #
            # 일별 수집 계열(유가·환율·농산물·금리)은 MTD 라 시차 0 이
            # 정당하다 — 그건 그대로 둔다.
            from .drivers import _lag_by_prefix
            cols = {}
            for k, (v, tc) in self.exog.items():
                vv = v.reindex(idx)
                pub = _lag_by_prefix(k)
                if pub:
                    vv = vv.shift(pub)
                for suffix, s in expand_transforms(vv, tc).items():
                    cols[f"{k}_{suffix}"] = s
            ex = pd.DataFrame(cols, index=idx)
            blocks.append(add_lags(ex, self.lags, contemporaneous=True))
        blocks.append(seasonal_dummies(idx))

        X = pd.concat(blocks, axis=1)
        X = X.replace([np.inf, -np.inf], np.nan)
        return X, Y


def coverage_report(X: pd.DataFrame) -> pd.DataFrame:
    """설명변수별 관측 시작월과 결측률. 표본 제약을 눈으로 확인하기 위한 표."""
    rows = []
    for c in X.columns:
        s = X[c].dropna()
        rows.append(dict(var=c, start=s.index.min(), end=s.index.max(),
                         n=len(s), na_ratio=round(1 - len(s) / len(X), 3)))
    return pd.DataFrame(rows).sort_values("start")
