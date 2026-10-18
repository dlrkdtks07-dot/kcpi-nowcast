"""품목군 지수 패널 구성 (Level 1~6).

논문 식 (2)(3):
  품목군 i 의 물가상승률 예측치 π̂_{i,t+h} 를 각각 구한 뒤
  소비자물가지수 품목별 가중치 W_i 로 가중합산하여 headline 을 도출한다.

품목군 지수는 두 가지로 만들 수 있다.

- ``published`` : KOSIS 가 해당 품목군을 공표하면 공표지수를 그대로 쓴다.
  구성원 판정 오차의 영향을 받지 않아 목표변수로 가장 안전하다.
- ``reconstructed`` : 구성 품목의 가중 전월비를 체인연결해 만든다.
  공표되지 않는 품목군(기타공업제품, 공공서비스1/2, 근원가공식품 등)은
  이 방식밖에 없다.

기본은 ``prefer_published=True`` 로 두 방식을 혼용하되, 어느 쪽을 썼는지
``source`` 로 명시해 보고서에 남긴다.
"""
from __future__ import annotations

import pandas as pd

from .hierarchy import PUBLISHED_CHECK


def load_cpi(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    dcol = df.columns[0]
    df[dcol] = pd.to_datetime(df[dcol])
    df = df.set_index(dcol).sort_index()
    df.index.name = "month"
    return df.astype(float)


def chain_index(mom: pd.Series, base: float = 100.0) -> pd.Series:
    """전월비 시계열 -> 지수 (첫 관측치 = base)."""
    out = (1.0 + mom.fillna(0.0)).cumprod() * base
    out.iloc[0] = base
    return out


def group_index(cpi: pd.DataFrame, assigned: pd.DataFrame, level: str,
                prefer_published: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """단계(level)의 품목군 지수 패널과 메타(가중치/구성원수/출처)를 만든다."""
    live = assigned[~assigned["excluded"]]
    rows, cols = [], {}
    for key, sub in live.groupby(level):
        members = [m for m in sub["name"] if m in cpi.columns]
        wts = sub.set_index("name")["weight"].reindex(members).values
        w_sum = float(wts.sum())
        pub = PUBLISHED_CHECK.get((level, key))
        used_pub = bool(prefer_published and pub and pub in cpi.columns)
        if used_pub:
            idx = cpi[pub].astype(float)
        else:
            mom = cpi[members].pct_change()
            idx = chain_index((mom * wts).sum(axis=1) / w_sum)
        cols[key] = idx
        rows.append(dict(level=level, group=key, n_items=len(members),
                         weight=w_sum,
                         source="published" if used_pub else "reconstructed",
                         published_col=pub or ""))
    panel = pd.DataFrame(cols).sort_index(axis=1)
    meta = pd.DataFrame(rows).set_index("group").loc[list(panel.columns)]
    meta.index.name = "group"
    return panel, meta.reset_index()


def targets(panel: pd.DataFrame, kind: str = "yoy") -> pd.DataFrame:
    """예측 대상. 논문은 전년동월비(YoY) 기준으로 오차를 평가한다."""
    if kind == "yoy":
        return panel.pct_change(12) * 100.0
    if kind == "mom":
        return panel.pct_change() * 100.0
    raise ValueError(kind)


def aggregate(pred: pd.DataFrame, meta: pd.DataFrame) -> pd.Series:
    """식 (3): 품목군별 예측치를 가중합산해 headline 을 만든다."""
    w = meta.set_index("group")["weight"].reindex(pred.columns).astype(float)
    w = w / w.sum()
    return (pred * w).sum(axis=1, min_count=1)


def aggregate_subset(pred: pd.DataFrame, meta: pd.DataFrame,
                     groups: list[str]) -> pd.Series:
    g = [c for c in groups if c in pred.columns]
    w = meta.set_index("group")["weight"].reindex(g).astype(float)
    return (pred[g] * (w / w.sum())).sum(axis=1, min_count=1)


def core_groups(assigned: pd.DataFrame, level: str) -> list[str]:
    live = assigned[(~assigned["excluded"]) & (assigned["l2"] == "core")]
    return sorted(live[level].unique())


def headline_from_dyoy(dyoy: pd.DataFrame, pan: pd.DataFrame, meta: pd.DataFrame,
                       anchor: pd.Series, horizon: int = 0,
                       base_year: str = "2022") -> pd.Series:
    """품목군 예측 dYoY -> 헤드라인 전년동월비 (가치가중, 2026-09-15).

    예전 방식  headline_t = 앵커_{t-1} + Σ W_g·dYoY_g / ΣW   (고정가중)
    은 기준월(t-12) 지수수준이 평소와 크게 다른 품목군이 있으면 틀린다.
    2025-08 휴대전화료 지수가 80.5(평소 102)였는데 고정가중은 이 품목의
    물가 비중이 줄어든 것을 모른다. 품목군 실적을 그대로 넣어도 2025-09
    +0.21, 2026-08 +0.16%p 오차가 났다 (MAE 0.050).

    지금 방식  기여_g,t = W_g·(I_g,t − I_g,t−12) / Σ_h W_h·I_h,t−12
              headline_t = 앵커_{t-1-h} + Σ_g 기여_g,t(예측) − Σ_g 기여_g,t−1−h(실적)
    I 는 가중치 기준연도(2022) 평균=100 으로 재기준한 품목군 지수.
    실적 dYoY 를 넣으면 MAE 0.019 로 줄어든다(selftest 로 감시).
    예측이 없는 품목군은 dYoY=0(직전 YoY 유지)으로 둔다.
    """
    idx = dyoy.index.union(pan.index)
    P = pan.reindex(idx)
    rb = P / P.loc[base_year].mean() * 100.0
    w = meta.set_index("group")["weight"].reindex(rb.columns).astype(float)
    yoy = P.pct_change(12, fill_method=None) * 100.0
    d = dyoy.reindex(index=idx, columns=rb.columns)
    has = d.notna().any(axis=1)
    pred_yoy = yoy.shift(1 + horizon) + d.fillna(0.0)
    b12 = rb.shift(12)
    num_p = ((b12 * (pred_yoy / 100.0)) * w).sum(axis=1, min_count=1)
    den = (b12 * w).sum(axis=1, min_count=1)
    vs_pred = num_p / den * 100.0
    vs_act = (((rb - b12) * w).sum(axis=1, min_count=1) / den * 100.0)
    a0 = anchor.reindex(idx).shift(1 + horizon)
    out = a0 + vs_pred - vs_act.shift(1 + horizon)
    return out.where(has).reindex(dyoy.index)
