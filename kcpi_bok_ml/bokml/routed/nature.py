"""공표 지수 -> 11성질 패널·가중치 복원.

KOSIS 는 품목성질별 지수(농축수산물·공업제품·…·외식제외)를 공표하지만
11성질(농산물·축산물·수산물·가공식품·석유류·공업제품잔여·…) 가중치는
공표하지 않는다. 라스파이레스 항등식을 NNLS 로 풀어 가중치를 복원한다.
재구성 전월비 오차는 0.004%p 수준이다.

시점 규율: 백테스트에서는 반드시 ``fit_end = t-1`` 로 매월 다시 추정한다.
표본 전체로 한 번 추정한 가중치를 과거에 쓰면 평가구간 공표지수로 맞춘
가중치로 그 구간을 채점하게 된다 (infomax 실측 MAE 0.117 -> 0.132).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

AGRI_SUB = ["(농산물)곡물", "(농산물)과실", "(농산물)채소", "(농산물)기타농산물"]
L1_COMP = ["농축수산물", "공업제품", "전기 · 가스 · 수도",
           "집세", "공공서비스", "개인서비스"]
NEED = set(L1_COMP + AGRI_SUB) | {"총지수", "축산물", "수산물", "외식", "외식제외",
                                  "가공식품", "석유류"}

#: 공업제품 = 가공식품 + 석유류 + 아래 6개 공표 품목성질 지수 (2026-09-30).
#: 이전에는 잔여를 hierarchy 품목 단순평균 대리변수 1열로 NNLS 했는데,
#: 대리변수와 가공식품·석유류가 공선이라 가중치가 식별되지 않았다
#: (석유류 28.4 · 가공식품 21.9 · 잔여 283.8). 6개 공표지수를 모두 넣으면
#: 석유류 35.6 · 가공식품 80.5 · 잔여 218.0, 공업제품 재구성 전월비 오차
#: 0.005%p. 인과 백테스트 헤드라인 MAE 0.1881->0.1862 / 2023~ 0.1254->0.1226
#: / 2024-01~2026-07 0.1129->0.1085 (세 구간 모두 개선, DM p=0.29~0.37).
#: 품목성질표 공식 가중치(석유류 46.6 등)를 고정해 넣으면 공표 공업제품
#: 지수를 재현하지 못한다(전월비 오차 0.08~0.10%p) — 쓰지 말 것.
IND_PARTS = ["내구재", "섬유제품", "출판물", "의약품", "화장품", "기타"]
NEED |= set(IND_PARTS)

#: 공업제품 중 가공식품·석유류를 뺀 잔여 — hierarchy 5단계 키.
#: 가중치 분할용 대리변수를 만드는 데만 쓴다(지수 자체는 항등식으로 역산).
INDUST_RESID_L5 = ("vehicle", "durable_exveh", "textile", "publication",
                   "med_otc", "med_rx", "cosmetics", "indust_other")

#: 농산물을 공표 품목군 4개로 쪼갤지. 품목군 단위 인과검증(2021-01~2026-08,
#: 공표지수 대상 MAE %p)에서 품목군마다 맞는 드라이버가 다르다:
#:   채소       합성agri 3.813 / 채소전용 3.274 / SAR 4.248  -> 채소 전용
#:   과실       합성agri 2.690 / 과실전용 2.552 / SAR 2.988  -> 과실 전용
#:   곡물       합성agri 0.994 /                 SAR 0.861  -> 드라이버 금지
#:   기타농산물  합성agri 0.949 /                 SAR 1.059  -> 합성 유지
#: 넷을 한 성질로 묶으면 이 차이를 표현할 수 없다.
SPLIT_AGRI = True

#: 분할 시 성질명 <- 공표 집계지수 열
AGRI_PARTS = {"곡물": "(농산물)곡물", "과실": "(농산물)과실",
              "채소": "(농산물)채소", "기타농산물": "(농산물)기타농산물"}

_BASE_NATURES = ["축산물", "수산물", "가공식품", "석유류", "공업제품",
                 "전기가스수도", "집세", "공공서비스", "외식", "개인서비스"]
NATURES = (list(AGRI_PARTS) if SPLIT_AGRI else ["농산물"]) + _BASE_NATURES

#: 성질별 모형 배정 (infomax items.csv 의 nature->model 과 동일)
ROUTE = {"농산물": "bridge_agri", "석유류": "bridge_oil",
         "전기가스수도": "event", "공공서비스": "event",
         "집세": "ar_persist",
         "채소": "bridge_veg", "과실": "bridge_fruit",
         "곡물": "sar", "기타농산물": "bridge_agri"}


def route(nature: str) -> str:
    return ROUTE.get(nature, "sar")


def _nnls_share(df: pd.DataFrame, target: str, parts: list[str], total: float):
    from scipy.optimize import nnls
    X = np.column_stack([df[p].values for p in parts])
    w, _ = nnls(X, df[target].values * total)
    if w.sum() <= 0:
        raise RuntimeError(f"가중치 복원 실패: {target}")
    return w * total / w.sum()


def recover_nature(raw: pd.DataFrame, assigned: pd.DataFrame,
                   window: int = 36, fit_end: pd.Timestamp | None = None
                   ) -> tuple[pd.DataFrame, pd.Series, float]:
    """(nature_panel, nature_weights, 재구성 전월비 오차 %p) 반환.

    raw      : cache/kosis_cpi.csv 그대로 (공표 집계지수 포함)
    assigned : hierarchy.assign(items) 결과
    fit_end  : 가중치 추정 마지막 월. 패널은 raw 전 구간에 대해 만든다.
    """
    miss = NEED - set(raw.columns)
    if miss:
        raise RuntimeError(f"성질 복원에 필요한 공표지수 없음: {sorted(miss)}")
    fit = raw if fit_end is None else raw.loc[:pd.Timestamp(fit_end)]
    d = fit.iloc[-window:]
    w1 = dict(zip(L1_COMP, _nnls_share(d, "총지수", L1_COMP, 1000.0)))
    ag = _nnls_share(d, "농축수산물", AGRI_SUB + ["축산물", "수산물"],
                     w1["농축수산물"])
    pers = _nnls_share(d, "개인서비스", ["외식", "외식제외"], w1["개인서비스"])

    wi = _nnls_share(d, "공업제품", ["가공식품", "석유류"] + IND_PARTS,
                     w1["공업제품"])
    rw = wi[2:]
    if rw.sum() <= 0:
        raise RuntimeError("공업제품 잔여 가중치 복원 실패")

    aw = ag[:4]
    agri = (raw[AGRI_SUB].values @ aw) / aw.sum()
    # 잔여 = 6개 공표 품목성질 지수의 복원가중 평균 (항등식 역산이 아니다)
    resid = (raw[IND_PARTS].values @ rw) / rw.sum()
    wi = [wi[0], wi[1], float(rw.sum())]
    panel = pd.DataFrame({
        "농산물": agri, "축산물": raw["축산물"], "수산물": raw["수산물"],
        "가공식품": raw["가공식품"], "석유류": raw["석유류"], "공업제품": resid,
        "전기가스수도": raw["전기 · 가스 · 수도"], "집세": raw["집세"],
        "공공서비스": raw["공공서비스"], "외식": raw["외식"],
        "개인서비스": raw["외식제외"]}, index=raw.index).astype(float)
    weights = pd.Series({
        "농산물": aw.sum(), "축산물": ag[4], "수산물": ag[5],
        "가공식품": wi[0], "석유류": wi[1], "공업제품": wi[2],
        "전기가스수도": w1["전기 · 가스 · 수도"], "집세": w1["집세"],
        "공공서비스": w1["공공서비스"], "외식": pers[0],
        "개인서비스": pers[1]})
    if SPLIT_AGRI:
        # 4개 품목군 지수·가중치는 이미 공표/복원돼 있다. 합성만 풀면 된다.
        panel = panel.drop(columns=["농산물"])
        weights = weights.drop("농산물")
        for i, (nat, col) in enumerate(AGRI_PARTS.items()):
            panel[nat] = raw[col].astype(float)
            weights[nat] = float(aw[AGRI_SUB.index(col)])
        panel = panel[NATURES]
        weights = weights[NATURES]
    if (panel.loc[d.index] <= 0).any().any():
        raise RuntimeError("복원된 성질지수에 0 이하 값이 있다. 확인 필요")
    rec = (panel * weights).sum(axis=1) / weights.sum()
    err = float(((rec.pct_change() - raw["총지수"].pct_change()).abs() * 100)
                .loc[:d.index[-1]].iloc[-24:].mean())
    return panel, weights, err


def value_shares(levels: pd.Series, w: pd.Series) -> pd.Series:
    v = w.reindex(levels.index) * levels
    return v / v.sum()


def contributions(preds: pd.Series, prev_levels: pd.Series,
                  w: pd.Series) -> pd.Series:
    """성질별 전월비 기여도(%p). 로그차분 예측을 단순변화율로 환산 후 가치가중."""
    idx = preds.index.intersection(prev_levels.index).intersection(w.index)
    sh = value_shares(prev_levels[idx], w[idx])
    return sh * (np.expm1(preds[idx] / 100.0) * 100.0)
