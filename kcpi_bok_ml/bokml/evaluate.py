"""Giacomini-White (2006) 조건부 예측력 검정 — 논문 식 (6), [표2].

귀무가설
    H0 : E[ L(π, π̂^A) - L(π, π̂^B) | G_t ] = 0
무조건부(unconditional) 형태로 검정한다 (Medeiros et al. 2021,
한희준 2024, 논문 각주 19 와 동일).

검정통계량은 손실차 d_t = L^A_t - L^B_t 의 평균을 HAC(Newey-West)
표준오차로 나눈 t 통계량이다. 양수(+)이면 B 모형 오차가 A 모형보다
작다는 뜻이고, 귀무가설이 기각되면 B 가 통계적으로 우수하다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _hac_se(d: np.ndarray, lag: int | None = None) -> float:
    n = len(d)
    if lag is None:
        lag = int(np.floor(4 * (n / 100) ** (2 / 9)))
    dm = d - d.mean()
    g0 = float(dm @ dm) / n
    var = g0
    for k in range(1, lag + 1):
        gk = float(dm[k:] @ dm[:-k]) / n
        var += 2 * (1 - k / (lag + 1)) * gk
    return float(np.sqrt(max(var, 1e-16) / n))


def gw_test(actual: pd.Series, pred_a: pd.Series, pred_b: pd.Series,
            loss: str = "mae", lag: int | None = None) -> dict:
    d = pd.concat([actual.rename("y"), pred_a.rename("a"), pred_b.rename("b")],
                  axis=1).dropna()
    if len(d) < 10:
        return dict(n=len(d), stat=np.nan, pvalue=np.nan, stars="")
    ea, eb = d["a"] - d["y"], d["b"] - d["y"]
    if loss == "mae":
        dl = ea.abs() - eb.abs()
    else:
        dl = ea ** 2 - eb ** 2
    dl = dl.to_numpy(float)
    se = _hac_se(dl, lag)
    stat = float(dl.mean() / se)
    p = float(2 * (1 - stats.norm.cdf(abs(stat))))
    stars = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
    return dict(n=len(d), stat=round(stat, 2), pvalue=round(p, 4), stars=stars)


def gw_matrix(actual: pd.Series, preds: dict[str, pd.Series],
              loss: str = "mae") -> pd.DataFrame:
    """[표2] 형태의 상삼각 행렬. 행=A모형, 열=B모형."""
    keys = list(preds)
    M = pd.DataFrame("", index=keys, columns=keys)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            r = gw_test(actual, preds[a], preds[b], loss=loss)
            M.loc[a, b] = ("" if np.isnan(r["stat"])
                           else f"{r['stat']:.2f}{r['stars']}")
    return M


def coverage(actual: pd.Series, center: pd.Series, sigma: pd.Series,
             levels=(0.5, 0.8, 0.95)) -> pd.DataFrame:
    d = pd.concat([actual.rename("y"), center.rename("m"),
                   sigma.rename("s")], axis=1).dropna()
    rows = []
    for L in levels:
        z = stats.norm.ppf(0.5 + L / 2)
        hit = ((d["y"] >= d["m"] - z * d["s"]) &
               (d["y"] <= d["m"] + z * d["s"])).mean()
        rows.append(dict(level=L, empirical=round(float(hit), 3)))
    return pd.DataFrame(rows)
