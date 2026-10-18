"""Boruta 변수선택 (논문의 보루타-랜덤포레스트 중 셀렉션 단계).

Boruta 는 원변수마다 값을 섞은 '그림자(shadow) 변수'를 만들고,
랜덤포레스트 중요도가 그림자 최대치보다 유의하게 큰 변수만 남긴다.
외부 패키지(BorutaPy)에 의존하지 않도록 이항검정 기반으로 직접 구현했다.
결과는 트리계열/트랜스포머 모두에 동일하게 적용해 모형 간 비교가
변수집합 차이 때문에 오염되지 않도록 한다.

논문은 품목군마다 평균 ~17개 변수(당월 기준 총 523개/30품목군)를
선택했다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestRegressor


def usable_columns(X: pd.DataFrame, y: pd.Series, min_rows: int = 24,
                   must_keep: list[str] | None = None,
                   max_row_loss: float = 0.10) -> list[str]:
    """이 학습창에서 실제로 쓸 수 있는 열만 고른다.

    왜 필요한가 (실제로 겪은 버그)
    -----------------------------
    Boruta 입력을 그냥 ``dropna()`` 하면 **한 열이라도 결측이면 그 행 전체가
    날아간다.** 유가 dYoY 계열은 2021-01 부터라 dYoY 는 2022-01 부터 생기는데,
    2023-01 시점 학습창에서는 완전한 행이 12개뿐이라 표본 부족으로 판정돼
    폴백(임의의 앞쪽 40개 열)이 걸렸다. 그 선택이 재선택 주기(36개월) 내내
    유지되면서 석유류 품목군이 3년 내내 엉뚱한 변수로 학습됐다.

    실측 대조 (2023-01~, 휘발유 MAE %p):
        전용 드라이버 1개 OLS   0.35
        파이프라인 RF          3.207   <- 9배

    그래서 행을 버리는 대신 **커버리지가 낮은 열을 버린다.** 커버리지 높은
    순으로 열을 넣되, 완전한 행이 min_rows 아래로 떨어지면 멈춘다.

    max_row_loss — 열 하나가 학습창을 이만큼 넘게 깎으면 버린다
    -----------------------------------------------------------
    min_rows 만으로는 **손실 대비 이득을 따지지 않는다.** 완전한 행이
    24개 이상이기만 하면 112 -> 67 로 반토막이 나도 그 열을 받아들인다.
    실제로 국고 2년물(2021-01~, 한국은 그때 재도입) 하나 때문에 모든
    품목군의 학습창이 52개월로 잘려 있었다 — 표본이 139개월인데도
    (2026-09-03 실측). 짧은 공용 계열 하나의 정보값이 학습표본 40% 와
    맞바꿀 만한 경우는 거의 없다.

    전용 드라이버(must_keep)는 이 규칙에서 제외한다. 그 품목군을 설명하는
    바로 그 변수이므로 학습창이 좁아져도 넣어야 한다.

    must_keep — 커버리지와 무관하게 먼저 넣을 열
    -------------------------------------------
    커버리지 정렬만으로는 **표본을 늘릴수록 짧은 계열이 밀려난다.** 유가·
    농산물·금리는 2021-01 부터라 139개월 표본에서는 커버리지 49% 지만
    2005 년까지 확장하면 26% 로 떨어져 위 사고가 그대로 재발한다.
    그 품목군의 **전용 드라이버는 짧아도 반드시 들어가야 한다** — 학습창이
    그만큼 좁아지는 것이 옳다(그 드라이버가 없던 구간은 애초에 그 품목군을
    설명하지 못한다).
    """
    Xy = pd.concat([X, y.rename("__y__")], axis=1).dropna(subset=["__y__"])
    if Xy.empty:
        return []
    must = [c for c in (must_keep or []) if c in X.columns]
    # 전용 드라이버끼리도 커버리지 순으로 넣어 학습창이 과도하게 좁아지는
    # 것을 막는다. 최소 행수는 여기서도 지킨다.
    keep: list[str] = []
    if must:
        mcov = Xy[must].notna().mean().sort_values(ascending=False)
        for c in mcov.index:
            cand = keep + [c]
            if int(Xy[cand].notna().all(axis=1).sum()) < min_rows and keep:
                continue
            keep = cand
    rest = [c for c in X.columns if c not in keep]
    cov = Xy[rest].notna().mean().sort_values(ascending=False)
    cur = int(Xy[keep].notna().all(axis=1).sum()) if keep else len(Xy)
    for c in cov.index:
        cand = keep + [c]
        n = int(Xy[cand].notna().all(axis=1).sum())
        if n < min_rows and keep:
            continue
        # 학습창을 크게 깎는 열은 버린다 (위 설명 참조)
        if keep and cur > 0 and (cur - n) / cur > max_row_loss:
            continue
        keep, cur = cand, n
    return keep


def boruta_select(X: pd.DataFrame, y: pd.Series, *, n_iter: int = 40,
                  alpha: float = 0.05, max_features: int | None = None,
                  n_estimators: int = 200, random_state: int = 0,
                  min_rows: int = 24, fallback: list[str] | None = None,
                  must_keep: list[str] | None = None,
                  n_jobs: int = -1) -> list[str]:
    """확정(confirmed) 변수 목록을 반환. 하나도 없으면 상위 중요도로 폴백."""
    if X.shape[1] == 0:
        return []
    cols = usable_columns(X, y, min_rows, must_keep=must_keep)
    X = X[cols] if cols else X
    d = pd.concat([X, y.rename("__y__")], axis=1).dropna()
    if len(d) < 24 or X.shape[1] == 0:
        # 임의의 앞쪽 열로 폴백하면 안 된다. 호출자가 준 의미 있는
        # 폴백(자기 시차 + 전용 드라이버)을 쓴다.
        fb = [c for c in (fallback or []) if c in X.columns]
        return fb or list(X.columns[:max_features or 20])
    Xv = d[X.columns].to_numpy(float)
    yv = d["__y__"].to_numpy(float)
    n, p = Xv.shape
    rng = np.random.default_rng(random_state)
    hits = np.zeros(p, dtype=int)
    imp_sum = np.zeros(p)

    for it in range(n_iter):
        sh = np.column_stack([rng.permutation(Xv[:, j]) for j in range(p)])
        Z = np.hstack([Xv, sh])
        rf = RandomForestRegressor(n_estimators=n_estimators,
                                   max_features="sqrt",
                                   random_state=random_state + it,
                                   n_jobs=n_jobs)
        rf.fit(Z, yv)
        imp = rf.feature_importances_
        real, shadow = imp[:p], imp[p:]
        thr = shadow.max()
        hits += (real > thr).astype(int)
        imp_sum += real

    keep = []
    for j in range(p):
        pv = binomtest(int(hits[j]), n_iter, 0.5, alternative="greater").pvalue
        if pv < alpha:
            keep.append(j)
    if not keep:
        keep = list(np.argsort(-imp_sum)[:min(20, p)])
    keep = sorted(keep, key=lambda j: -imp_sum[j])
    if max_features:
        keep = keep[:max_features]
    return [X.columns[j] for j in keep]


def _var_base(col: str, exog_names: set[str]) -> str:
    """설명변수 열 이름에서 원래 외생변수 이름을 되찾는다.

    열 이름은 '{외생변수}_{변환}__L{시차}' 형태다. 외생변수 이름 자체에
    밑줄이 많아(KS_SvcProd_음식점 및 주점업_불변지수) 단순 rsplit 으로는
    못 가른다. 실제 이름 집합과 대조해 가장 긴 접두어를 고른다.
    """
    head = col.split("__")[0]
    best = ""
    for e in exog_names:
        if head.startswith(e + "_") and len(e) > len(best):
            best = e
    return best or head


def select_all(X: pd.DataFrame, Y: pd.DataFrame, *, asof: pd.Timestamp,
               min_obs: int = 36, exog_names: set[str] | None = None,
               drop_stale_months: int = 6,
               **kw) -> dict[str, list[str]]:
    """품목군별 변수선택. asof 시점까지의 정보만 사용한다(재귀 창).

    ``exog_names`` 를 주면 품목군별 전용 드라이버 규칙(bokml.drivers)을
    적용해, 그 품목군과 무관한 전용 드라이버는 후보에서 제외한다.
    상관이 높은 계열(유가 4종 등)을 전 품목군에 노출하면 짧은 표본에서
    보루타 중요도가 분산돼 오히려 성능이 떨어진다.
    """
    from .drivers import filter_columns

    out: dict[str, list[str]] = {}
    Xa = X.loc[X.index <= asof]

    # 예측 시점에 값이 없을 변수는 후보에서 뺀다.
    # 학습구간에는 있지만 갱신이 끊긴 계열(예: FRED CHNCPIALLMINMEI 가
    # 2025-04 에서 중단)이 선택되면, 예측할 때 결측이라 0 으로 채워지고
    # 그 품목군은 사실상 상수를 예측하게 된다. 실제로 `agri_other` 가
    # 그 한 변수만 뽑힌 적이 있다.
    if drop_stale_months:
        cut = asof - pd.DateOffset(months=drop_stale_months)
        last = Xa.apply(lambda c: c.last_valid_index())
        dead = [c for c, t in last.items()
                if t is None or pd.isna(t) or t < cut]
        if dead:
            Xa = Xa.drop(columns=dead)


    for g in Y.columns:
        cols = (filter_columns(Xa.columns, g, exog_names)
                if exog_names else list(Xa.columns))
        Xg = Xa[cols]
        # 의미 있는 폴백: 이 품목군의 자기 시차 + 전용 드라이버
        fb = [c for c in cols
              if c.startswith((f"g_yoy_{g}__L", f"g_mom_{g}__L"))
              or (exog_names and any(c.startswith(e + "_") for e in exog_names)
                  and c.startswith(("OIL_", "AGRI_")))]
        # 이 품목군에 **귀속된** 전용 드라이버 파생열은 커버리지가 낮아도
        # 후보에서 밀려나면 안 된다. 표본을 2005 년까지 늘리면 유가·농산물·
        # 금리(2021-01~)의 커버리지가 26% 로 떨어져 정확히 그 사고가 난다.
        from .drivers import owned_by_any
        mk = [c for c in cols
              if exog_names and owned_by_any(_var_base(c, exog_names))]
        ya = Y[g].loc[Y.index <= asof]
        if ya.dropna().shape[0] < min_obs:
            out[g] = fb or list(Xg.columns[:20])
            continue
        out[g] = boruta_select(Xg, ya, fallback=fb, must_keep=mk, **kw)
    return out


def selection_summary(sel: dict[str, list[str]]) -> pd.DataFrame:
    rows = [dict(group=g, n_selected=len(v),
                 top5=", ".join(v[:5])) for g, v in sel.items()]
    return pd.DataFrame(rows).sort_values("n_selected", ascending=False)
