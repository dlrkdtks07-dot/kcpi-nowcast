"""공공요금 뉴스변수 처리 — 논문 <참고3> + 기저효과 확장.

전기·가스·조제약·공공서비스(의료·대중교통)·유류세처럼 가격이 정부 정책으로
결정되는 품목은 수급·거시여건과 무관하게 불규칙적으로 변하고 변경 빈도도
낮아 머신러닝이 학습하기 어렵다. 논문은 이를 다음 4단계로 처리한다.

  (1) 과거 뉴스(고시·발표)를 기반으로 다음달 가격변화 정도에 따라 숫자를
      부여한 뉴스변수 N_{i,t} 를 만든다.
  (2) 품목군 물가상승률을 뉴스변수에 선형회귀하고 잔차를 얻는다.
  (3) 뉴스로 설명되지 않는 잔차만 머신러닝으로 학습·예측한다.
  (4) 두 부분을 다시 합쳐 최종 예측치를 만든다.

이 구현이 논문과 다른 두 가지 — 둘 다 실측으로 확인한 결함을 고친 것이다.
=====================================================================

[A] 시차: N_{i,t-1} 이 아니라 **N_{i,t} 와 N_{i,t-12} 를 함께** 쓴다.

    논문의 N 은 '다음달 가격을 예고하는 뉴스'다. 그런데 우리 이벤트 파일
    (config/events_group.csv)은 공표 품목지수에서 **역산한 실현 충격**이라
    충격이 일어난 그 달에 기록돼 있다. 여기에 shift(1) 을 걸면 한 달
    어긋난다. 목표(dYoY)와의 상관을 재보면 분명하다.

        품목군       L0      L1      L12
        pubsvc1   +0.674  -0.253  -0.535
        citygas   +0.656  -0.002  -0.687
        electric  +0.450  +0.053  -0.600
        distheat  +0.550  +0.001  -0.540
        pubsvc2   +0.479  -0.032  -0.465
        med_rx    +0.448  -0.197  -0.546
        water     +0.384  +0.106  -0.369

    L1 은 사실상 0 이다. 즉 기존 구현에서 뉴스변수는 β≈0 으로 추정돼
    **아무 일도 하지 않고 있었다.**

[B] 기저효과: L12 항을 반드시 넣어야 한다.

    목표가 dYoY 이면 dYoY_t ≈ MoM_t − MoM_{t-12} 이므로, 12개월 전의
    일회성 충격은 **반대부호로 이번 달에 되돌아온다.** 위 표에서 L12
    상관이 7개 품목군 전부 −0.37~−0.69 로 체계적이다.

    실제 사고: 2025-08 휴대전화료(가중치 29.8)가 정부 통신비 1개월 할인으로
    −21.0% 떨어졌다가 2025-09 에 완전 복원됐다. 2026-08 에는 그 반대의
    기저효과(+10.4%p, 헤드라인 +0.71%p)가 나와야 하는데, L12 항이 없던
    모형은 공공서비스1 dYoY 를 −0.388 로 예측했다 — **작년 할인이 올해도
    반복된다**고 본 것이다. 헤드라인이 2.68% 로 나와 컨센서스(3.2%)와
    0.5%p 벌어졌고, 그 0.5%p 는 전부 이 한 항목이었다.

[C] 등급화(grade)를 쓰지 않는다.

    논문이 5%p 구간으로 등급화하는 이유는 '예고 뉴스'의 크기를 미리
    정확히 모르기 때문이다. 우리 이벤트는 이미 일어난 일을 역산한 것이라
    크기를 정확히 안다. 등급화하면 그 정보를 버린다.

        pubsvc1 회귀 R²   등급화 0.695 → 원값 0.995
        2026-08 뉴스설명분  등급화 +4.83 → 원값 +9.87  (산술 정답 +10.4)

    원값을 쓰면 β0≈+0.95, β12≈−1.06 으로 이론값(+1, −1)에 거의 정확히
    수렴한다. 앞으로 등록할 고시(tariff_events.csv)도 % 로 적으면 된다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NEWS_GROUPS = ["electric", "citygas", "distheat", "water",
               "pubsvc1", "pubsvc2", "med_rx",
               "gasoline", "diesel", "oil_other"]

#: 뉴스변수를 넣을 시차. 12=작년 같은 달 충격의 기저효과.
#:
#: 2026-09-15: 0(당월)을 뺐다. events_group.csv 는 **공표지수에서 역산한
#: 실현 충격**이라 t월 값은 t월 CPI 공표 뒤에야 알 수 있다. L0 를 쓰면
#: 백테스트에 답을 입력하는 셈이고, 운영에서는 예측월 행이 없어 항상 0 이다.
#: (실측: L0 를 빼도 MAE 0.188 -> 0.185 로 차이 없음 — 2025-08 은 좋아 보이게,
#: 2025-09 는 +0.5%p 틀리게 만들어 상쇄됐다.) 사전에 공표되는 고시를 당월에
#: 반영하려면 라우팅 엔진(bokml.routed)의 tariff_events known_date 경로를 쓴다.
NEWS_LAGS = (12,)

# events.csv 의 성질 레이블 -> 이 프레임워크의 품목군 키
NATURE_TO_GROUP = {
    "전기가스수도": ["electric", "citygas", "distheat"],
    "공공서비스": ["pubsvc1", "pubsvc2"],
    "석유류": ["gasoline", "diesel", "oil_other"],
}


def grade(pct: float) -> float:
    """논문 (1)의 등급화: 5%p 구간마다 ±1. 부호 유지.

    기본 경로에서는 쓰지 않는다([C] 참조). 논문 재현 비교용으로 남겨둔다.
    """
    if not np.isfinite(pct) or pct == 0:
        return 0.0
    return float(np.sign(pct) * np.ceil(abs(pct) / 5.0))


def build_news(events_csv: str, index: pd.DatetimeIndex,
               groups: list[str] | None = None,
               graded: bool = False) -> pd.DataFrame:
    """이벤트 파일 -> 품목군별 월별 뉴스변수 N_{i,t} (충격이 난 달에 기록).

    ``config/events_group.csv`` (품목군 단위, tools/build_group_events.py 산출)
    가 있으면 그것을 쓴다. 없으면 성질 레벨 ``events.csv`` 로 폴백하는데,
    그 경우 전기료·도시가스·지역난방비가 **같은 값을 받는다**는 한계가
    있으므로 가급적 품목군 파일을 만들어 쓸 것.

    ``graded=True`` 면 논문식 5%p 등급화를 적용한다(기본은 원값, [C] 참조).
    """
    import pathlib

    cols = groups or NEWS_GROUPS
    N = pd.DataFrame(0.0, index=index, columns=cols)
    conv = grade if graded else (lambda x: float(x) if np.isfinite(x) else 0.0)

    gpath = pathlib.Path(events_csv).parent / "events_group.csv"
    if gpath.exists():
        ev = pd.read_csv(gpath)
        ev["month"] = pd.to_datetime(ev["month"])
        for _, r in ev.iterrows():
            k = str(r.get("group", ""))
            if k in N.columns and r["month"] in N.index:
                N.at[r["month"], k] = conv(float(r.get("shock", 0.0)))
        return N

    ev = pd.read_csv(events_csv)
    ev["month"] = pd.to_datetime(ev["month"])
    for _, r in ev.iterrows():
        tgt = NATURE_TO_GROUP.get(str(r.get("nature", "")), [])
        v = conv(float(r.get("shock", 0.0)))
        for k in tgt:
            if k in N.columns and r["month"] in N.index:
                N.at[r["month"], k] = v
    return N


class NewsAdjuster:
    """(2)(3)(4) 단계를 캡슐화. 품목군별 α, β 를 재귀적으로 재추정한다.

        y_{i,t} = α_i + Σ_L β_{i,L} · N_{i,t-L} + ε_{i,t}   (L ∈ NEWS_LAGS)

    L=0 은 이번 달 정책 변경, L=12 는 작년 같은 달 충격의 기저효과다.
    """

    def __init__(self, news: pd.DataFrame, lags=NEWS_LAGS, lag: int | None = None):
        # lag= 는 구버전 호환용. 주면 그 시차 하나만 쓴다.
        self.news = news
        self.lags = (int(lag),) if lag is not None else tuple(int(L) for L in lags)
        self.params: dict[str, tuple[float, dict[str, float]]] = {}

    # 저장된 구버전 모형(self.lag 만 있음)도 죽지 않게 한다.
    def _get_lags(self) -> tuple[int, ...]:
        lags = getattr(self, "lags", None)
        if lags:
            return tuple(lags)
        return (int(getattr(self, "lag", 1)),)

    def _design(self, group: str, index) -> pd.DataFrame:
        """N_{i,t-L} 을 **날짜로** 맞춘다.

        ``Series.shift(L)`` 은 **위치** 기준이라, 예측 시점(2026-08)이 뉴스
        프레임 인덱스(…2026-07)에 없으면 그 행 자체가 없어서 L12 항이
        조용히 0 이 된다. 실제로 이것 때문에 기저효과가 예측에 반영되지
        않았다(2026-08 뉴스설명분 +9.87 이 나와야 하는데 -0.01 이 나왔다).
        인덱스를 L개월 앞으로 밀고 reindex 하면 날짜 기준이라 안전하다.
        """
        index = pd.DatetimeIndex(index)
        s = self.news[group]
        out = {}
        for L in self._get_lags():
            src = pd.Series(s.to_numpy(), index=s.index + pd.DateOffset(months=L))
            out[f"L{L}"] = src.reindex(index).fillna(0.0).astype(float)
        return pd.DataFrame(out, index=index)

    def fit(self, y: pd.Series, group: str, train_idx) -> pd.Series:
        """잔차 시계열을 반환. ML 의 목표변수는 이 잔차가 된다."""
        if group not in self.news.columns:
            self.params[group] = (0.0, {})
            return y
        Nd = self._design(group, y.index)
        d = pd.concat([y.rename("__y__"), Nd], axis=1).loc[train_idx].dropna()
        # 학습창에 사건이 3번 미만인 시차는 빼야 한다. 한두 점에 β 를
        # 맞추면 그 값이 그대로 예측에 곱해져 폭주한다.
        use = [c for c in Nd.columns if int((d[c] != 0).sum()) >= 3]
        if len(d) < 24 or not use:
            self.params[group] = (0.0, {})
            return y
        A = np.column_stack([np.ones(len(d))]
                            + [d[c].to_numpy(float) for c in use])
        beta, *_ = np.linalg.lstsq(A, d["__y__"].to_numpy(float), rcond=None)
        a = float(beta[0])
        coef = {c: float(b) for c, b in zip(use, beta[1:])}
        self.params[group] = (a, coef)
        return y - self._explained(group, y.index)

    def _explained(self, group: str, index) -> pd.Series:
        a, coef = self.params.get(group, (0.0, {}))
        if isinstance(coef, (int, float)):      # 구버전 (a, b) 튜플
            coef = {f"L{self._get_lags()[0]}": float(coef)}
        out = pd.Series(a, index=index, dtype=float)
        if not coef:
            return pd.Series(0.0, index=index) if a == 0.0 else out
        Nd = self._design(group, index)
        for c, b in coef.items():
            if c in Nd.columns:
                out = out + b * Nd[c]
        return out

    def restore(self, resid_pred: pd.Series, group: str) -> pd.Series:
        """(4) 뉴스로 설명된 부분을 되돌려 최종 예측치를 만든다."""
        a, coef = self.params.get(group, (0.0, {}))
        if a == 0.0 and not coef:
            return resid_pred
        return resid_pred + self._explained(group, resid_pred.index)

    # ---------------------------------------------------------- 진단용
    def contribution(self, group: str, when: pd.Timestamp) -> dict:
        """특정 시점에 뉴스변수가 설명하는 몫을 시차별로 분해한다."""
        a, coef = self.params.get(group, (0.0, {}))
        if isinstance(coef, (int, float)):
            coef = {f"L{self._get_lags()[0]}": float(coef)}
        Nd = self._design(group, pd.DatetimeIndex([when]))
        out = {"alpha": a}
        for c, b in (coef or {}).items():
            if c in Nd.columns:
                out[c] = float(b * Nd[c].iloc[0])
                out[c + "_N"] = float(Nd[c].iloc[0])
        out["total"] = a + sum(v for k, v in out.items()
                               if k.startswith("L") and not k.endswith("_N"))
        return out



# ---------------------------------------------------------------- 시점별 재구성
#: 품목군 -> 관리품목. hierarchy 의 배정과 일치해야 한다.
ADMIN_ITEMS = {
    "electric": ["전기료"],
    "citygas": ["도시가스"],
    "distheat": ["지역난방비"],
    "water": ["상수도료"],
    "med_rx": ["조제약"],
    "pubsvc1": ["외래진료비", "입원진료비", "휴대전화료", "시내버스료"],
    "pubsvc2": ["도시철도료", "시외버스료", "택시료", "열차료", "도로통행료",
                "하수도료", "쓰레기봉투료", "정화조청소료", "방송수신료",
                "우편료", "유선전화료", "행정수수료",
                "유치원납입금", "국공립대학교납입금", "국공립대학원납입금",
                "사립대학교납입금", "사립대학원납입금", "전문대학납입금",
                "약국조제료", "치과진료비", "한방진료비", "건강검진비",
                "병원검사료", "보육시설이용료", "요양시설이용료"],
}


def deseasonalize(mom: pd.Series, k: float = 2.0) -> pd.Series:
    """월 더미 회귀 잔차. 이벤트월을 뺀 2단계 적합."""
    s = mom.dropna()
    if len(s) < 36:
        return pd.Series(0.0, index=mom.index)
    D = pd.get_dummies(s.index.month, prefix="m").astype(float).to_numpy()
    A = np.column_stack([np.ones(len(s)), D[:, 1:]])
    y = s.to_numpy(float)

    def fit(mask):
        b, *_ = np.linalg.lstsq(A[mask], y[mask], rcond=None)
        return y - A @ b

    e = fit(np.ones(len(y), bool))
    keep = np.abs(e) <= k * e.std()
    if keep.sum() > A.shape[1] + 6:
        e = fit(keep)
    return pd.Series(e, index=s.index).reindex(mom.index)


def build_group_shocks(cpi: pd.DataFrame, items: pd.DataFrame,
                       k: float = 2.0) -> pd.DataFrame:
    """공표 품목지수 계절이탈분 -> 품목군 shock 행 (month, group, shock, src).

    **주어진 cpi 구간 안의 자료만** 쓴다(계절더미·표준편차 모두). 백테스트는
    t-1 월까지 자른 cpi 로 불러야 한다 — news_asof 가 그렇게 한다.
    """
    w = items.set_index("name")["weight"]
    rows = []
    for grp, names in ADMIN_ITEMS.items():
        names = [n for n in names if n in cpi.columns]
        if not names:
            continue
        parts, wts = [], []
        for n in names:
            e = deseasonalize(cpi[n].pct_change() * 100.0, k)
            parts.append(e.where(e.abs() > k * e.std(), 0.0))
            wts.append(float(w.get(n, 1.0)))
        P = pd.concat(parts, axis=1)
        ww = np.array(wts)
        g = (P * ww).sum(axis=1) / ww.sum()
        for m, v in g.items():
            if abs(v) > 1e-6:
                rows.append(dict(month=m, group=grp, shock=round(float(v), 4),
                                 src="재구성(공표 품목지수 계절이탈분)"))
    return pd.DataFrame(rows, columns=["month", "group", "shock", "src"])


def news_asof(cpi: pd.DataFrame, items: pd.DataFrame,
              index: pd.DatetimeIndex, groups: list[str] | None = None):
    """asof -> 그 시점까지 자료로만 재구성한 뉴스변수 프레임을 돌려주는 함수."""
    cols = groups or NEWS_GROUPS
    cache: dict = {}

    def f(asof: pd.Timestamp) -> pd.DataFrame:
        asof = pd.Timestamp(asof)
        if asof not in cache:
            ev = build_group_shocks(cpi.loc[:asof], items)
            N = pd.DataFrame(0.0, index=index, columns=cols)
            for r in ev.itertuples():
                if r.group in N.columns and r.month in N.index:
                    N.at[r.month, r.group] = float(r.shock)
            cache[asof] = N
        return cache[asof]
    return f
