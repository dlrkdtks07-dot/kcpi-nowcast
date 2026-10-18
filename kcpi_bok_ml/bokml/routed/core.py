"""근원물가(식료품·에너지 제외) 나우캐스트 — 라우팅 엔진 확장 (2026-09-15).

정의는 대시보드와 같다: hierarchy 2단계 'core' 품목(310개, 가중치 약 774)을
공식 가중치로 합산한 재구성 지수 (`bokml.report.core_index`). 통계청 공표
근원지수와 수준 차이가 있을 수 있다.

방법 (헤드라인 11성질과 같은 규율)
  근원 품목군(5단계 17개)별 전월비를 예측
    전세·월세               AR(1)            (infomax 집세와 같음)
    공공서비스1·2·상수도·조제약  이벤트월 제외 계절 SAR + 수동 고시(known_date)
    그 외                   계절더미 + AR(1) 릿지
  -> 직전월 품목군 가치(Σ w_i·I_i) 비중으로 합산 = 재구성 근원지수 전월비 (정확식)
  -> 전년동월비 = 근원지수(t-1) x (1+전월비) / 근원지수(t-12)

품목군 전월비는 **두 달 모두 있는 품목만**으로 연쇄한다. 2020-01 신규 8품목
(의류건조기·마스크 등)이 들어오며 합산 레벨이 튀는 것을 계절 SAR 이 학습하지
않게 하기 위해서다.

시점 규율: 예측월 t 에 t-1 월까지의 공표지수만 쓴다. 이벤트월 판정도
`news.build_group_shocks(cpi.loc[:t-1])` 로 다시 한다.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

from . import bottomup as _BU
from . import fastmodels as fm

CORE_ROUTE = {"jeonse": "ar_persist", "wolse": "ar_persist"}
EVENT_GROUPS = ("pubsvc1", "pubsvc2", "water", "med_rx")
SURVEY_DAYS = (5, 15, 25)


def core_members(assigned: pd.DataFrame, cols) -> dict[str, pd.Series]:
    """{5단계 품목군: 품목별 가중치 Series} — core 품목만."""
    live = assigned[(~assigned["excluded"]) & (assigned["l2"] == "core")]
    live = live[live["name"].isin(list(cols))]
    return {g: sub.set_index("name")["weight"].astype(float)
            for g, sub in live.groupby("l5")}


def core_level(cpi: pd.DataFrame, assigned: pd.DataFrame) -> pd.Series:
    """재구성 근원지수 (bokml.report.core_index 와 동일 정의)."""
    from bokml.report import core_index
    return core_index(cpi, assigned)


def _group_mom(cpi: pd.DataFrame, w: pd.Series) -> pd.Series:
    """두 달 모두 관측된 품목만으로 만든 품목군 전월비(%)."""
    I = cpi[w.index].astype(float)
    P = I.shift(1)
    both = I.notna() & P.notna()
    num = (I.where(both) * w).sum(axis=1, min_count=1)
    den = (P.where(both) * w).sum(axis=1, min_count=1)
    return (num / den - 1.0) * 100.0


def manual_item_shocks(tariff_csv, assigned: pd.DataFrame, target: pd.Timestamp,
                       day: int) -> dict[str, float]:
    """tariff_events.csv 품목 고시 -> 근원 품목군 전월비 충격(%). known_date 규율."""
    p = pathlib.Path(tariff_csv)
    if not p.exists():
        return {}
    raw = pd.read_csv(p, comment="#", encoding="utf-8")
    if raw.empty or "item" not in raw.columns:
        return {}
    live = assigned[(~assigned["excluded"]) & (assigned["l2"] == "core")]
    g_of = live.set_index("name")["l5"]
    W = live.groupby("l5")["weight"].sum()
    asof = pd.Timestamp(target) + pd.Timedelta(days=int(day) - 1)
    out: dict[str, float] = {}
    for _, r in raw.iterrows():
        d = pd.to_datetime(r.get("date"), errors="coerce")
        item = str(r.get("item", "")).strip()
        if pd.isna(d) or item not in g_of.index:
            continue
        kd = pd.to_datetime(r.get("known_date"), errors="coerce")
        kd = d if pd.isna(kd) else kd
        if kd > asof:
            continue
        m0 = pd.Timestamp(d.year, d.month, 1)
        frac = sum(1 for s in SURVEY_DAYS if s >= d.day) / len(SURVEY_DAYS)
        f = frac if m0 == target else (1.0 - frac
                                       if m0 + pd.DateOffset(months=1) == target else 0.0)
        if f <= 0:
            continue
        g = g_of[item]
        out[g] = out.get(g, 0.0) + float(r["pct"]) * float(r["item_weight"]) / float(W[g]) * f
    return out


def predict_core(raw: pd.DataFrame, assigned: pd.DataFrame, target: pd.Timestamp,
                 day: int, group_shocks: dict | None = None,
                 holiday: bool = True) -> dict:
    from bokml.news import build_group_shocks
    target = pd.Timestamp(target)
    prev = target - pd.DateOffset(months=1)
    hist = raw.loc[:prev]
    mem = core_members(assigned, hist.columns)
    ev = build_group_shocks(hist, assigned)
    ev_months = {g: set(pd.to_datetime(ev.loc[ev["group"] == g, "month"]))
                 for g in EVENT_GROUPS}
    # 고시 충격은 engine 이 tariff.py 로 만들어 넘겨준다 (품목군 단위 %).
    shocks = dict(group_shocks or {})

    preds, vals, used = {}, {}, {}
    tgt = int(target.month)
    HZ = None
    if holiday:
        from .holidays import holiday_exposure
        HZ = holiday_exposure(hist.index.union([target]))
    from .holidays import TRAVEL_CORE_GROUPS, travel_exposure
    TZ = travel_exposure(hist.index.union([target])) if holiday else None
    for g, w in mem.items():
        m = _group_mom(hist, w).dropna()
        d = (np.log1p(m / 100.0) * 100.0)
        mk = CORE_ROUTE.get(g, "sar")
        extra: dict = {}
        if HZ is not None:
            extra["xz"] = HZ.reindex(d.index).to_numpy(float)
            extra["z_now"] = HZ.loc[target].to_numpy(float)
        if TZ is not None and g in TRAVEL_CORE_GROUPS:     # 연휴 여행 노출도 (2026-10-07)
            tz = TZ.reindex(d.index).to_numpy(float)
            tn = TZ.loc[target].to_numpy(float)
            if "xz" in extra:
                extra["xz"] = np.column_stack([extra["xz"], tz])
                extra["z_now"] = np.concatenate([extra["z_now"], tn])
            else:
                extra["xz"], extra["z_now"] = tz, tn
        if g in EVENT_GROUPS:
            mk = "event"
            extra["drop"] = np.array([t in ev_months[g] for t in d.index])
        v = fm.call(mk, d.values, d.index.month.values.astype(int), tgt, extra)
        if g in _BU.CORE_BLEND:                     # 품목 상향식 (2026-10-08, bottomup.py)
            bu = _BU.predict(hist, w, prev, target, HZ,
                             TZ if (TZ is not None and g in TRAVEL_CORE_GROUPS) else None)
            if bu is not None:
                bl = _BU.CORE_BLEND[g]
                v = (1.0 - bl) * bu + bl * v
                mk = f"품목상향식{int(round((1 - bl) * 100))}%+{mk}"
        if g in shocks:
            v += float(np.log1p(shocks[g] / 100.0) * 100.0)
        preds[g] = v
        used[g] = mk + (f"+고시{shocks[g]:+.2f}%" if g in shocks else "")
        vals[g] = float((hist.loc[prev, w.index] * w).sum())
    ps, L = pd.Series(preds), pd.Series(vals)
    sh = L / L.sum()
    contrib = sh * np.expm1(ps / 100.0) * 100.0
    mom = float(contrib.sum())
    C = core_level(hist, assigned)
    c1, c12 = C.get(prev), C.get(target - pd.DateOffset(months=12))
    yoy = (c1 * (1 + mom / 100.0) / c12 - 1) * 100.0 \
        if c1 is not None and c12 is not None and pd.notna(c12) else np.nan
    return dict(mom=mom, yoy=float(yoy), contrib=contrib, pred=ps, used=used,
                prev_yoy=float((c1 / C.get(prev - pd.DateOffset(months=12)) - 1) * 100)
                if C.get(prev - pd.DateOffset(months=12)) else np.nan)
