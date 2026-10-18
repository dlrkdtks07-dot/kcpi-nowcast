"""품목 단위 상향식 SAR (2026-10-08).

성질(또는 근원 품목군) 지수 하나에 계절 SAR 을 맞추는 대신, 소속 품목마다
계절 SAR 을 맞춘 뒤 직전월 가치(가중치 x 지수) 비중으로 합친다. 품목마다
계절 패턴·명절/연휴 반응이 다른 서비스 성질에서 효과가 크다.
  개인서비스: 승용차임차료·해외단체여행비·공동주택관리비·보험서비스료 등이
              서로 다른 달에 움직이는데 성질 지수 하나로는 평균만 잡힌다.

설명변수는 성질 단위와 같다: 명절 노출도(hol_pre) + (여행 성질이면) 연휴 노출도.

인과 백테스트 (2020-01~2026-09, D=25, 성질 기여오차 MAE 2020-22 / 2023~ / 2024~)
  개인서비스 상향식 100%   0.0415/0.0400/0.0459 -> 0.0300/0.0358/0.0400
  외식 상향식 50% + 성질 50% 0.0225/0.0181/0.0168 -> 0.0231/0.0158/0.0137
  헤드라인 YoY  D=25 0.1748/0.0928/0.0726 -> 0.1730/0.0904/0.0696
                D=15 0.1759/0.0963/0.0756 -> 0.1741/0.0939/0.0731
  근원(persvc_exdin 100%, dining 50%) 2023~ 0.0730->0.0649 / 2024~ 0.0723->0.0625
  기각: 공업제품·가공식품 상향식 (2020-22 성질오차 +0.012/+0.009 악화)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import fastmodels as fm

#: 성질 -> 성질 단위 예측 혼합비 (0 = 상향식만, 0.5 = 반반)
NATURE_BLEND = {"개인서비스": 0.0, "외식": 0.5}
#: 근원 품목군 -> 혼합비
CORE_BLEND = {"persvc_exdin": 0.0, "dining": 0.5}


def nature_members(assigned: pd.DataFrame, nature: str) -> pd.Series:
    from .tariff import L5_NATURE
    live = assigned[(~assigned["excluded"]) & (assigned["weight"] > 0)].drop_duplicates("name")
    return live[live["l5"].map(L5_NATURE) == nature].set_index("name")["weight"].astype(float)


def predict(hist: pd.DataFrame, weights: pd.Series, prev: pd.Timestamp,
            target: pd.Timestamp, HZ: pd.DataFrame | None,
            TZ: pd.DataFrame | None = None) -> float | None:
    """품목별 SAR -> 가치가중 합산 전월비(로그 %). 품목이 없으면 None."""
    w = weights[weights.index.isin(hist.columns)]
    tgt = int(pd.Timestamp(target).month)
    P = {}
    for i in w.index:
        lv = hist[i].astype(float)
        if not np.isfinite(lv.get(prev, np.nan)):
            continue
        dl = (np.log(lv.where(lv > 0)).diff() * 100.0).dropna()
        if len(dl) < 13:
            continue
        xz = zn = None
        if HZ is not None:
            xz = HZ.reindex(dl.index).to_numpy(float)
            zn = HZ.loc[target].to_numpy(float)
        if TZ is not None:
            tz = TZ.reindex(dl.index).to_numpy(float)
            tn = TZ.loc[target].to_numpy(float)
            xz = tz if xz is None else np.column_stack([xz, tz])
            zn = tn if zn is None else np.concatenate([zn, tn])
        v = fm.sar(dl.values, dl.index.month.values.astype(int), tgt, xz, zn)
        P[i] = float(np.clip(v, -30.0, 30.0)) if np.isfinite(v) else 0.0
    if not P:
        return None
    P = pd.Series(P)
    val = w[P.index] * hist.loc[prev, P.index].astype(float)
    sh = val / val.sum()
    return float(np.log1p(float((sh * np.expm1(P / 100.0)).sum())) * 100.0)
