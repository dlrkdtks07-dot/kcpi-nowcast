"""운영 나우캐스트 — 학습·저장·예측.

백테스트는 매 시점 모형을 새로 적합하고 버린다. 운영에서는 그럴 필요가
없다. 월 1회 전체 재적합해 저장해두고, 매일은 저장된 모형에 그날까지의
MTD 드라이버만 넣어 예측한다.

산출
----
- 품목군별 예측 상승률(전년동월비 %p)
- 가중합산 headline / 근원(식료품·에너지 제외)
- 품목군별 기여도 (가중치 x 예측치)
- 예측구간: 최근 24개월 표본외 오차의 표준편차 기반
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

from .models import TREE_MODELS
from .news import NewsAdjuster
from .selection import select_all


class NowcastModel:
    """품목군별 모형 묶음. joblib 으로 저장/재적재."""

    def __init__(self, level: str, target: str, model_name: str,
                 asof: pd.Timestamp):
        self.level, self.target = level, target
        self.model_name, self.asof = model_name, asof
        self.models: dict[str, object] = {}
        self.cols: dict[str, list[str]] = {}
        self.adjusters: dict[str, NewsAdjuster] = {}
        self.resid_sd: dict[str, float] = {}

    # ------------------------------------------------------------ 학습
    def fit(self, X: pd.DataFrame, Y: pd.DataFrame, *,
            exog_names: set[str] | None = None,
            news: pd.DataFrame | None = None,
            min_train: int = 36, boruta_kw: dict | None = None,
            sel: dict[str, list[str]] | None = None,
            verbose: bool = True) -> "NowcastModel":
        """sel 을 주면 보루타를 다시 돌리지 않는다.

        변수선택은 모형과 무관하므로 3종을 학습할 때 한 번만 돌리면 된다
        (안 그러면 같은 계산을 3번 한다 — 학습 시간이 3배가 된다).
        """
        boruta_kw = boruta_kw or dict(n_iter=25, n_estimators=150,
                                      max_features=40)
        train_end = Y.dropna(how="all").index.max()
        if sel is None:
            sel = select_all(X, Y, asof=train_end, exog_names=exog_names,
                             **boruta_kw)
        self.selection = sel
        Model = TREE_MODELS[self.model_name]
        for g in Y.columns:
            cols = [c for c in sel.get(g, []) if c in X.columns]
            yg = Y[g]
            tr = yg.dropna().index
            tr = tr[tr <= train_end]
            if not cols or len(tr) < min_train:
                continue
            adj = None
            if news is not None and g in news.columns:
                adj = NewsAdjuster(news)
                yg = adj.fit(yg, g, tr)
            m = Model().fit(X.loc[tr, cols], yg.loc[tr])
            self.models[g] = m
            self.cols[g] = cols
            if adj is not None:
                self.adjusters[g] = adj
            # 인샘플 잔차 표준편차 — 예측구간의 하한 근사 (낙관적임을 명시)
            resid = yg.loc[tr] - m.predict(X.loc[tr, cols])
            self.resid_sd[g] = float(np.std(resid))
        if verbose:
            print(f"[nowcast] {self.model_name} · {self.level} · "
                  f"{len(self.models)}/{len(Y.columns)} 품목군 학습 "
                  f"(학습 마지막 관측 {train_end:%Y-%m})")
        return self

    # ------------------------------------------------------------ 예측
    def predict(self, X: pd.DataFrame, when: pd.Timestamp,
                base: pd.DataFrame | None = None) -> pd.DataFrame:
        """품목군별 예측. base 를 주면 dyoy -> YoY 레벨로 복원한다."""
        rows = []
        for g, m in self.models.items():
            if when not in X.index:
                continue
            try:
                p = float(m.predict(X.loc[[when], self.cols[g]])[0])
            except Exception:
                continue
            if g in self.adjusters:
                p = float(self.adjusters[g]
                          .restore(pd.Series([p], index=[when]), g).iloc[0])
            sd = self.resid_sd.get(g, np.nan)
            if base is not None:
                prev = base[g].shift(1).get(when, np.nan)
                p = p + prev
            rows.append(dict(group=g, pred=p, sd=sd))
        return pd.DataFrame(rows).set_index("group")

    # ------------------------------------------------------------ 저장
    def save(self, path: pathlib.Path) -> None:
        import joblib
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        import platform, sys as _sys
        import sklearn, numpy
        meta = dict(level=self.level, target=self.target,
                    model=self.model_name, asof=str(self.asof),
                    n_groups=len(self.models),
                    n_features=int(sum(len(v) for v in self.cols.values())),
                    trained_at=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                    env=dict(python=_sys.version.split()[0],
                             platform=platform.system(),
                             sklearn=sklearn.__version__,
                             numpy=numpy.__version__))
        path.with_suffix(".json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def load(path: pathlib.Path) -> "NowcastModel":
        """저장된 모형을 읽는다.

        joblib 피클은 **학습한 환경에 묶인다.** 파이썬·sklearn·numpy 버전이
        바뀌거나 다른 OS 에서 읽으면 깨진다. 그럴 때 raw traceback 을 던지면
        원인을 알기 어려우므로, 무엇을 해야 하는지 알려주고 끝낸다.
        """
        import joblib
        try:
            return joblib.load(path)
        except Exception as e:
            raise SystemExit(
                f"저장된 모형을 읽지 못했다: {path.name}\n"
                f"  원인: {type(e).__name__}: {str(e)[:150]}\n"
                f"  모형 파일은 학습한 환경(파이썬·sklearn·numpy 버전, OS)에\n"
                f"  묶인다. 패키지를 올렸거나 다른 PC 라면 다시 학습해야 한다:\n"
                f"      python cli.py train") from None


def assemble(pred: pd.DataFrame, meta: pd.DataFrame,
             assigned: pd.DataFrame, level: str) -> dict:
    """품목군 예측 -> headline / 근원 / 기여도."""
    p = pred["pred"]
    w = meta.set_index("group")["weight"].reindex(p.index).astype(float)
    head = float((p * w).sum() / w.sum())

    live = assigned[~assigned["excluded"]]
    core = sorted(set(live[live["l2"] == "core"][level]))
    core = [g for g in core if g in p.index]
    wc = w.reindex(core)
    core_val = float((p[core] * wc).sum() / wc.sum()) if len(core) else np.nan

    contrib = (p * w / w.sum()).rename("기여도(%p)").to_frame()
    contrib["가중치"] = w
    contrib["예측(%)"] = p
    # 오차 전파: 품목군 오차가 독립이라는 가정 (실제로는 상관이 있어 과소평가)
    sd = pred["sd"].reindex(p.index).fillna(0.0)
    head_sd = float(np.sqrt(((sd * w / w.sum()) ** 2).sum()))
    return dict(headline=head, core=core_val, sd=head_sd,
                contrib=contrib.sort_values("기여도(%p)", ascending=False))


# ------------------------------------------------------------------ 기저효과
def base_effect_check(pan: pd.DataFrame, meta: pd.DataFrame,
                      pred_chg: pd.Series, when: pd.Timestamp, *,
                      min_shock: float = 3.0, reversal: float = 0.5,
                      repeat_frac: float = 0.5) -> tuple[pd.DataFrame, float]:
    """12개월 전 일회성 충격이 이번 달 기저효과로 되돌아오는지 점검한다.

    왜 필요한가 (2026-08 에 실제로 당한 사고)
    ----------------------------------------
    2025-08 휴대전화료가 정부 통신비 1개월 할인으로 -21.0% 떨어졌다가
    2025-09 에 완전 복원됐다. 목표가 dYoY 이면

        dYoY_t ≈ MoM_t − MoM_{t−12}

    이므로 2026-08 에는 +10%p 규모의 **반대부호 기저효과**가 나와야 한다.
    그런데 뉴스변수에 L12 항이 없던 모형은 공공서비스1 dYoY 를 -0.388 로
    예측했다. 이는 MoM_t = -9.229 + (-0.388) = **-9.6%**, 즉 *작년 할인이
    올해도 그대로 반복된다*는 뜻이었다. 헤드라인이 0.5%p 낮게 나왔고
    그 0.5%p 는 전부 이 한 품목군이었다.

    news.py 의 L12 항이 이 문제의 정공법이다. 이 함수는 **그래도 새는
    경우를 잡는 안전장치**다. 뉴스변수에 등록되지 않은 일회성 충격
    (민생지원금, 한시 감면, 요금 유예 등)은 여기서만 걸린다.

    판정
    ----
    - t−12 의 |MoM| >= min_shock 이고, 그 다음달이 반대부호로 reversal 이상
      되돌렸으면 **일시적 충격**으로 본다.
    - 모형이 함의하는 MoM_t = pred_dYoY + MoM_{t−12}. 이것이 작년 충격과
      같은 부호로 repeat_frac 이상이면 '반복 가정'으로 표시한다.
    - 대안 시나리오는 그 품목군의 같은 달 MoM 중앙값(충격 연도 제외)으로
      바꿔놓고 헤드라인을 다시 더한다.

    Returns
    -------
    (표, 시나리오 헤드라인 조정폭 %p)
    """
    mom = pan.pct_change() * 100.0
    w = meta.set_index("group")["weight"].astype(float)
    t12 = when - pd.DateOffset(months=12)
    t11 = when - pd.DateOffset(months=11)
    rows, delta = [], 0.0
    for g in pan.columns:
        if g not in pred_chg.index or t12 not in mom.index:
            continue
        s0 = mom[g].get(t12, np.nan)
        s1 = mom[g].get(t11, np.nan)
        if not np.isfinite(s0) or abs(s0) < min_shock:
            continue
        transitory = (np.isfinite(s1) and np.sign(s1) == -np.sign(s0)
                      and abs(s1) >= reversal * abs(s0))
        if not transitory:
            continue
        implied = float(pred_chg[g]) + float(s0)
        # 같은 달 계절 중앙값 — 충격이 난 해는 빼고 본다.
        same = mom[g][(mom.index.month == when.month) & (mom.index != t12)]
        normal = float(same.dropna().median()) if same.notna().any() else 0.0
        repeats = (np.sign(implied) == np.sign(s0)
                   and abs(implied) >= repeat_frac * abs(s0))
        d = (normal - implied) * float(w.get(g, 0.0)) / float(w.sum())
        if repeats:
            delta += d
        rows.append(dict(품목군=g,
                         전년동월_MoM=round(float(s0), 3),
                         익월_되돌림=round(float(s1), 3),
                         모형함의_MoM=round(implied, 3),
                         계절중앙값_MoM=round(normal, 3),
                         반복가정=("예" if repeats else "아니오"),
                         가중치=round(float(w.get(g, 0.0)), 1),
                         시나리오조정=round(d, 3)))
    tbl = pd.DataFrame(rows)
    if not tbl.empty:
        tbl = tbl.sort_values("시나리오조정", key=lambda c: c.abs(),
                              ascending=False)
    return tbl, float(delta)
