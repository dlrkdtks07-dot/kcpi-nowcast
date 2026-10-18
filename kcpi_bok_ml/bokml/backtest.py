"""재귀 창(recursive window) 표본외 백테스트.

논문 방식
---------
- 각 예측 시점 t 에서 가용한 모든 데이터를 학습에 쓴다 (rolling 아님).
- 당월(Nowcasting, h=0) 과 익월(h=1) 을 각각 평가한다.
- 오차는 MAE / MSE, 대상은 전년동월비(%p).
- 상향식(bottom-up): 품목군별로 예측한 뒤 가중합산해 headline 을 만든다.
- 직접 예측(1단계)은 총지수를 바로 예측하는 방식으로, 비교 기준이 된다.

변수선택 재실행 주기
--------------------
Boruta 를 매월 다시 돌리면 비용이 크다. ``reselect_every`` 개월마다
그 시점까지의 정보로만 재선택한다(기본 12개월). 미래 정보를 쓰지 않으므로
look-ahead 는 발생하지 않는다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models import AR, LGBM, RF, CatBoost, PanelTransformer
from .news import NewsAdjuster
from .panel import aggregate, headline_from_dyoy
from .selection import select_all

TREE = {"RF": RF, "LGBM": LGBM, "CatBoost": CatBoost}


def _fit_predict_one(model, X, y, train_idx, pred_idx):
    model.fit(X.loc[train_idx], y.loc[train_idx])
    return float(model.predict(X.loc[[pred_idx]])[0])


def run_backtest(X: pd.DataFrame, Y: pd.DataFrame, meta: pd.DataFrame,
                 *, horizon: int = 0, start: str = "2019-01-01",
                 models: tuple[str, ...] = ("RF", "LGBM", "CatBoost"),
                 min_train: int = 36, reselect_every: int = 12,
                 refit_every: int = 1, use_transformer: bool = False,
                 base: pd.DataFrame | None = None,
                 exog_names: set[str] | None = None,
                 news: pd.DataFrame | None = None,
                 anchor: pd.Series | None = None,
                 levels: pd.DataFrame | None = None,
                 boruta_kw: dict | None = None,
                 verbose: bool = True) -> dict:
    """품목군별 표본외 예측 경로와 상향식 headline 을 만든다.

    Returns
    -------
    dict with keys:
        preds : {model: DataFrame(month x group)}
        head  : DataFrame(month x model)  상향식 합산 headline
        actual: Series  실제 headline (품목군 가중합산 실적)
    """
    idx = Y.index
    months = [t for t in idx if t >= pd.Timestamp(start)]
    groups = list(Y.columns)
    boruta_kw = boruta_kw or dict(n_iter=25, n_estimators=150, max_features=40)

    # 시계 h 예측은 t-h 월에 이뤄진다. 그 시점에 관측 가능한 정보만 남기려면
    # 설명변수 전체를 h 개월 뒤로 민다. (h=0 이면 변화 없음)
    X = X.shift(horizon)

    preds = {m: pd.DataFrame(index=idx, columns=groups, dtype=float)
             for m in models}
    sel_cache: dict[str, list[str]] = {}
    last_sel: pd.Timestamp | None = None
    fitted: dict[tuple[str, str], object] = {}
    last_fit: pd.Timestamp | None = None

    for t in months:
        # 예측 시점 t 에 대해, 학습에 쓸 수 있는 마지막 목표 관측은 t-1-h
        cutoff = idx[idx < t]
        if len(cutoff) < min_train:
            continue
        train_end = cutoff[-1 - horizon] if horizon < len(cutoff) else cutoff[-1]
        train_idx = idx[(idx <= train_end)]

        if last_sel is None or (t.year - last_sel.year) * 12 + \
                (t.month - last_sel.month) >= reselect_every:
            sel_cache = select_all(X, Y, asof=train_end,
                                   exog_names=exog_names, **boruta_kw)
            last_sel = t
            if verbose:
                n = np.mean([len(v) for v in sel_cache.values()])
                print(f"  [{t:%Y-%m}] Boruta 재선택 — 품목군 평균 {n:.1f}개 변수")

        do_fit = (last_fit is None or
                  (t.year - last_fit.year) * 12 + (t.month - last_fit.month)
                  >= refit_every)
        for g in groups:
            cols = [c for c in sel_cache.get(g, []) if c in X.columns]
            if not cols:
                continue
            Xg, yg = X[cols], Y[g]
            tr = train_idx[yg.reindex(train_idx).notna()]
            if len(tr) < min_train or t not in X.index:
                continue
            # <참고3> 공공요금: 뉴스변수로 설명되는 부분을 선형회귀로 떼고
            # 잔차만 ML 로 학습한 뒤 다시 합친다.
            adj = None
            # news 가 함수면 train_end 까지 자료로 재구성한 뉴스변수를 받는다
            # (계절더미·임계치에 미래 자료가 섞이지 않게, 2026-09-15).
            news_t = news(train_end) if callable(news) else news
            if news_t is not None and g in news_t.columns:
                adj = NewsAdjuster(news_t)
                yg = adj.fit(yg, g, tr)
            for mname in models:
                try:
                    if do_fit or (mname, g) not in fitted:
                        m = TREE[mname]()
                        m.fit(Xg.loc[tr], yg.loc[tr])
                        fitted[(mname, g)] = (m, cols, adj)
                    m, cols_f, adj_f = fitted[(mname, g)]
                    p = float(m.predict(X.loc[[t], cols_f])[0])
                    if adj_f is not None:
                        p = float(adj_f.restore(pd.Series([p], index=[t]), g).iloc[0])
                    preds[mname].at[t, g] = p
                except Exception:
                    continue
        if do_fit:
            last_fit = t
        if verbose and t.month == 1:
            print(f"  [{t:%Y-%m}] 진행")

    if use_transformer:
        preds["Transformer"] = _transformer_path(
            X, Y, months, min_train, horizon, sel_cache, reselect_every)

    # ---- headline 합산 -------------------------------------------------
    # 품목군 지수를 고정 2022 가중치로 11년간 체인연결하면 공표 총지수 대비
    # 위쪽으로 표류한다(실측 평균 +0.262%p). 반면 **전년동월비의 변화분**은
    # 거의 무편의다(평균 -0.0009%p, MAE 0.059). 그래서 헤드라인은
    #   headline_t = 공표 총지수 YoY_{t-1-h} + Σ W_i · 예측 dYoY_{i,t}
    # 로 만든다. 이렇게 해야 나온 숫자를 공표치와 직접 비교할 수 있다.
    preds_chg = {m: p.copy() for m, p in preds.items()}
    if base is not None:
        b = base.shift(1 + horizon).reindex(Y.index)
        preds = {m: p + b[p.columns] for m, p in preds.items()}
        Y_level = base
    else:
        Y_level = Y

    if anchor is not None and base is not None and levels is not None:
        # 가치가중 합산 (panel.headline_from_dyoy 참조)
        head = pd.DataFrame({m: headline_from_dyoy(p, levels, meta, anchor, horizon)
                             for m, p in preds_chg.items()})
        actual = anchor.reindex(Y.index)
    elif anchor is not None and base is not None:
        a0 = anchor.shift(1 + horizon).reindex(Y.index)
        head = pd.DataFrame({m: aggregate(p, meta) + a0
                             for m, p in preds_chg.items()})
        actual = anchor.reindex(Y.index)
    else:
        head = pd.DataFrame({m: aggregate(p, meta) for m, p in preds.items()})
        actual = aggregate(Y_level, meta)
    return dict(preds=preds, head=head, actual=actual)


def _transformer_path(X, Y, months, min_train, horizon, sel, reselect_every):
    """트랜스포머는 pooled 학습이라 재적합 비용이 커서 연 1회 재적합한다."""
    idx = Y.index
    out = pd.DataFrame(index=idx, columns=Y.columns, dtype=float)
    fitted_year = None
    model = None
    for t in months:
        cutoff = idx[idx < t]
        if len(cutoff) < min_train:
            continue
        train_end = cutoff[-1 - horizon] if horizon < len(cutoff) else cutoff[-1]
        if fitted_year != t.year:
            feat = {g: [c for c in sel.get(g, []) if c in X.columns][:40] or
                    list(X.columns[:20]) for g in Y.columns}
            model = PanelTransformer()
            model.fit(X.loc[idx <= train_end], Y.loc[idx <= train_end], feat)
            fitted_year = t.year
        p = model.predict_panel(X.loc[idx <= t], [t])
        out.loc[t] = p.loc[t]
    return out


def benchmarks(X: pd.DataFrame, Y: pd.DataFrame, meta: pd.DataFrame, *,
               horizon: int = 0, start: str = "2019-01-01",
               min_train: int = 36,
               base: pd.DataFrame | None = None,
               anchor: pd.Series | None = None) -> dict[str, pd.DataFrame]:
    """RW / AR 벤치마크 경로 (논문 [표1] 의 RW·AR 열)."""
    idx = Y.index
    months = [t for t in idx if t >= pd.Timestamp(start)]
    X = X.shift(horizon)
    out = {k: pd.DataFrame(index=idx, columns=Y.columns, dtype=float)
           for k in ("RW", "AR")}
    for t in months:
        cutoff = idx[idx < t]
        if len(cutoff) < min_train:
            continue
        train_end = cutoff[-1 - horizon] if horizon < len(cutoff) else cutoff[-1]
        tr = idx[idx <= train_end]
        for g in Y.columns:
            yg = Y[g]
            trg = tr[yg.reindex(tr).notna()]
            if len(trg) < min_train:
                continue
            # RW 는 '직전 관측 YoY 를 그대로' 예측하는 벤치마크다.
            # 목표가 YoY 차분이면 그 예측치는 0 이 되고, 복원 단계에서
            # 직전 YoY 가 더해져 같은 의미가 된다.
            out["RW"].at[t, g] = 0.0 if base is not None \
                else float(yg.loc[trg].iloc[-1])
            try:
                m = AR(own_prefix=f"g_yoy_{g}__L").fit(X.loc[trg], yg.loc[trg])
                out["AR"].at[t, g] = float(m.predict(X.loc[[t]])[0])
            except Exception:
                pass
    if anchor is not None and base is not None:
        a0 = anchor.shift(1 + horizon).reindex(Y.index)
        return {k: (v, a0) for k, v in out.items()}   # (dYoY, 앵커) 쌍
    if base is not None:
        b = base.shift(1 + horizon).reindex(Y.index)
        out = {k: v + b[v.columns] for k, v in out.items()}
    return out


def errors(head: pd.DataFrame, actual: pd.Series,
           since: str | None = None) -> pd.DataFrame:
    """모형별 MAE / MSE (%p). 논문 식 (4)(5)."""
    a = actual.copy()
    if since:
        head = head.loc[head.index >= pd.Timestamp(since)]
        a = a.loc[a.index >= pd.Timestamp(since)]
    rows = []
    for m in head.columns:
        d = pd.concat([head[m], a], axis=1).dropna()
        if d.empty:
            continue
        e = d.iloc[:, 0] - d.iloc[:, 1]
        rows.append(dict(model=m, n=len(e), MAE=round(float(e.abs().mean()), 4),
                         MSE=round(float((e ** 2).mean()), 4),
                         RMSE=round(float(np.sqrt((e ** 2).mean())), 4)))
    return pd.DataFrame(rows).sort_values("MAE")
