"""성질별 라우팅 엔진 — 예측 한 달치(predict_month)와 인과 백테스트.

백테스트와 운영 나우캐스트가 **같은 함수**(predict_month)를 쓴다. infomax
원본은 백테스트(numpy)와 운영(pandas) 구현이 따로 있어 둘이 어긋날 여지가
있었다.

시점 규율 (예측월 t, 월중 D일)
------------------------------
- 성질 가중치·복원지수  : t-1월까지 공표지수로 추정 (nature.recover_nature fit_end)
- 계절 SAR·브리지 계수  : t-1월까지 전월비로 적합
- 브리지 반감기(BIC)    : t-1월까지로 선택
- 당월 드라이버         : t월 조사일(5·15·25) 중 D일 이하만, 확보 회차 비율로 축소
- 과거 이벤트월 마스크   : t-1월까지 자료로 판정(events.reconstruct end=t-1)
- 당월 충격값           : 수동 고시 중 known_date <= t월 D일 인 것만.
                          공표지수 역산 충격은 **절대 쓰지 않는다**.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import bottomup as _bu
from . import fastmodels as fm
from .events import reconstruct
from .nature import contributions, recover_nature, route

HALFLIVES = (1, 2, 3, 6, 9, 12, 18, 24)

#: 명절 노출도를 넣는 성질. 제수용품 수요가 직접 걸리는 신선식품만 둔다
#: (holidays.py 참조). 정책·국제가격으로 움직이는 성질에 넣으면 잡음만 는다.
HOLIDAY_NATURES = ("농산물", "채소", "과실", "곡물", "기타농산물",
                   "축산물", "수산물")
DRIVER = {"bridge_oil": ["oil"], "bridge_agri": ["agri"],
          "bridge_veg": ["agri_veg"], "bridge_fruit": ["agri_fruit"]}
#: 가락 품목별 수집(tools/fetch_garak_items.py)이 있으면 농산물은 채소·과실·곡물
#: 전용 드라이버로 바꾼다. 없으면 합성지수 하나로 돈다.
AGRI_SUB_DRIVERS = ["agri_veg", "agri_fruit", "agri_grain"]

#: KAMIS 소매 드라이버 (2026-10-01). 성질 -> 드라이버 열 목록. 여기 적힌 성질은
#: ROUTE/DRIVER 대신 이 열로 브리지를 돈다(곡물처럼 SAR 이던 성질도 브리지가 된다).
#: 열이 하나라도 없으면(수집 전) 기존 경로 그대로 — 결과가 비트 단위로 같다.
#: 채택 근거는 tools/eval_kamis.py 결과 (REPORT 7.6).
#:
#: 2026-10-02 실자료 검증(2016-01~2026-10 백필, 인과 백테스트 2020-01~, REPORT 7.6):
#:   곡물  SAR 0.880 -> KAMIS 0.501 (구성요소 전월비 MAE, D=25). 헤드라인 YoY MAE
#:         0.1821->0.1808 / 2023~ 0.1150->0.1135 / 2024-01~2026-07 0.1044->0.1027,
#:         D=15 에서도 세 구간 개선 -> 채택.
#:   채소  가락 3.086 -> 가락+KAMIS 1.654, 과실 2.835 -> KAMIS 2.528 로 구성요소는
#:         크게 좋아지지만 헤드라인 MAE 는 0.007~0.008 나빠진다. 실제값(오라클)을
#:         넣어도 헤드라인이 개선되지 않는다 — 농산물 오차가 다른 성질 오차를
#:         상쇄하고 있었다는 뜻. 2026-10-02 사용자 결정으로 채택(구성요소 기준).
KAMIS_DRIVER: dict[str, list[str]] = {
    "곡물": ["kamis_grain"],
    "채소": ["agri_veg", "kamis_veg"],
    "과실": ["agri_fruit", "kamis_fruit"],
    # 2026-10-06 추가 (검증 없이 채택 — 사용자 결정). KAMIS 부류 300(특용)·
    # 500(축산)·600(수산). 자료가 없거나 36개월 미만이면 bridge 가 계절 SAR 로
    # 떨어지므로 수집 전에는 예전과 같다.
    "기타농산물": ["agri", "kamis_other"],
    "축산물": ["kamis_livestock"],
    "수산물": ["kamis_fish"],
}


#: 석유류 품목별 브리지 (2026-10-06). 휘발유 하나로 석유류 전체를 밀던 것을
#: 공표 품목지수(휘발유 24.1·경유 16.3·자동차용LPG 2.8·등유 2.4)별로 각자의
#: 오피넷 제품가격으로 예측한 뒤 직전월 가치비중으로 합친다. 후보는 앞에서부터
#: 과거 MIN_DRIVER_MONTHS 개월 이상 겹치는 첫 계열을 쓴다 — LPG 는 히스토리가
#: 쌓이기 전까지 휘발유로 대신한다. 경유 드라이버가 없으면 예전 경로(휘발유
#: 하나로 석유류 전체)로 돈다.
#: 사전 점검(2024-01~2026-09, D=25, 석유류 전월비 MAE): 휘발유만 0.445 -> 품목별 0.255.
OIL_ITEMS: dict[str, list[str]] = {
    "휘발유": ["opi_gasoline", "oil"],
    "경유": ["opi_diesel"],
    "등유": ["opi_kerosene"],
    "자동차용LPG": ["opi_lpg", "opi_gasoline", "oil"],
}
MIN_DRIVER_MONTHS = 36

#: 당월 드라이버 신호에서 아직 안 온 조사일을 최신 관측값으로 채운다 (2026-10-08).
#: False = 예전 방식(관측 회차 비율로 0 쪽으로 축소 = 남은 조사일은 전월 평균 가정).
#: 인과 백테스트 헤드라인 YoY MAE (2020-01~ / 2023-01~ / 2024-01~):
#:   D=1   0.2159/0.1726/0.1548 -> 0.1939/0.1277/0.1066  (2023~ DM p<0.001)
#:   D=5   0.1993/0.1440/0.1231 -> 0.1857/0.1078/0.0818  (p<0.001)
#:   D=10  0.1993/0.1440/0.1231 -> 0.1802/0.1057/0.0843  (p=0.001)
#:   D=15  0.1811/0.1116/0.0878 -> 0.1759/0.0963/0.0756  (p=0.05)
#:   D=20  0.1811/0.1116/0.0878 -> 0.1744/0.0925/0.0719  (p=0.04)
#:   D=25  0.1749/0.0930/0.0728 -> 0.1748/0.0928/0.0726  (불변, 조사일 모두 관측)
#: 석유류 기여오차 D=15 2024~ 0.037 -> 0.014, 채소 2023~ 0.047 -> 0.031.
CARRY_FORWARD = True

#: 당월 드라이버 낡음 한도(일). 기준일(월초+D-1)보다 마지막 관측이 이보다 오래되면
#: 그 계열의 당월 신호를 0 으로 둔다 (2026-10-12). 최신값 이월(CARRY_FORWARD)은
#: '수집이 며칠 끊긴' 경우를 위한 것인데, 수집 자체가 멈춘 계열(가락 품목별이
#: 9/21 에서 멈춘 채 10월 예측에 9월 하순 움직임을 당월 신호로 넣었다)까지 이어 쓰면
#: 지난달 정보를 이번 달 신호로 착각한다. 조사일 간격(10일)을 넘으면 낡음으로 본다.
#: 인과 백테스트는 계열 마지막 관측일 이전 달만 채점하므로 결과가 비트 단위로 같다.
#: None 이면 이전 동작.
STALE_DAYS: int | None = 10


class Kernels:
    """일별 드라이버의 EWMA 전가커널을 월별로 접어 둔다.

    full[col][hl]      : 각 월 전체 조사일 평균 (과거월 회귀용)
    part[col][hl][n]   : 각 월 앞쪽 n회 조사일(5·15·25 중 n개) 평균 (당월용)
    """

    def __init__(self, daily: pd.DataFrame | None, months: pd.DatetimeIndex):
        self.months = pd.DatetimeIndex(months)
        self.full: dict = {}
        self.part: dict = {}
        self.last: dict = {}
        self.daily: dict = {}
        self.stale: dict = {}           # 낡음 판정으로 당월 신호를 0 처리한 계열 -> 마지막 관측일
        if daily is None or daily.empty:
            return
        for col in daily.columns:
            s = daily[col].astype(float).dropna()
            if s.empty:
                continue
            # 달력일로 채운다(직전 관측값 유지 = 인과). 수집이 며칠 끊기면
            # 조사일(5·15·25)에 행이 없어 당월 커널이 통째로 빠지던 문제
            # (2026-09-15 실운용: 9/4~9/7 오피넷 공백으로 당월 신호 0).
            s = s.asfreq("D").ffill()
            self.last[col] = s.index.max()
            self.full[col], self.part[col] = {}, {}
            self.daily[col] = {}
            for hl in HALFLIVES:
                sm = s.ewm(halflife=hl).mean()
                self.daily[col][hl] = sm
                self.part[col][hl] = {}
                for n in (1, 2, 3):
                    days = fm.SURVEY_DAYS[:n]
                    p = sm[np.isin(sm.index.day, days)]
                    pk = p.groupby(p.index.to_period("M")).mean()
                    pk.index = pk.index.to_timestamp()
                    self.part[col][hl][n] = pk.reindex(self.months)
                # 드라이버 시작 전 월은 NaN 으로 둔다 (bfill 금지 — 가짜 0 회귀)
                self.full[col][hl] = self.part[col][hl][3].ffill()

    def has(self, col: str) -> bool:
        return col in self.full

    def hist_dlog(self, col: str, hl: int, upto: pd.Timestamp) -> pd.Series:
        """upto 월까지 각 월 커널 로그차분(%)."""
        v = self.full[col][hl].loc[:upto]
        return np.log(v.where(v > 0)).diff() * 100.0

    def is_stale(self, col: str, month: pd.Timestamp, day: int) -> bool:
        """기준일(month 의 D일) 대비 마지막 관측이 STALE_DAYS 보다 오래됐는가."""
        lastd = self.last.get(col)
        if STALE_DAYS is None or lastd is None:
            return False
        ref = month + pd.Timedelta(days=int(day) - 1)
        return (ref - lastd).days > STALE_DAYS

    def x_now(self, col: str, hl: int, month: pd.Timestamp, day: int) -> float:
        if self.is_stale(col, month, day):
            self.stale[col] = self.last[col]
            return 0.0
        if CARRY_FORWARD:
            return self._x_now_carry(col, hl, month, day)
        return self._x_now_shrink(col, hl, month, day)

    def _x_now_carry(self, col: str, hl: int, month: pd.Timestamp, day: int) -> float:
        """아직 오지 않은 조사일 값을 '가장 최근 관측값'으로 채운 당월 커널 (2026-10-08).

        조사일(5·15·25) 중 D일·마지막 관측일 이전 것은 실제 값, 이후 것은 그 시점
        최신값을 그대로 이어 쓴다 (랜덤워크 가정). 월초(D<5)에도 전월 말 움직임이
        신호로 들어간다. 과거월 회귀(full)는 3회 조사일 평균 그대로라 정의가 같다.
        """
        sm = self.daily[col][hl]
        cut = month + pd.Timedelta(days=int(day) - 1)
        lastd = self.last.get(col)
        if lastd is not None:
            cut = min(cut, lastd)
        avail = sm.loc[:cut]
        if avail.empty:
            return 0.0
        latest = float(avail.iloc[-1])
        vals = []
        for d in fm.SURVEY_DAYS:
            t = month + pd.Timedelta(days=d - 1)
            vals.append(float(sm.get(t, np.nan)) if t <= cut else latest)
        cur = float(np.mean(vals))
        prev = self.full[col][hl].get(month - pd.DateOffset(months=1), np.nan)
        if not (np.isfinite(cur) and np.isfinite(prev) and cur > 0 and prev > 0):
            return 0.0
        return float((np.log(cur) - np.log(prev)) * 100.0)

    def _x_now_shrink(self, col: str, hl: int, month: pd.Timestamp, day: int) -> float:
        """2026-10-08 이전 방식: 관측된 조사일 평균 x (관측 회차/3) 로 축소."""
        # D일 이하이면서 실제 관측(마지막 관측일) 이내인 조사일만 센다.
        lastd = self.last.get(col)
        n = sum(1 for d in fm.SURVEY_DAYS
                if d <= day and (lastd is None or month + pd.Timedelta(days=d - 1) <= lastd))
        if n == 0 or month not in self.part[col][hl][n].index:
            return 0.0
        cur = self.part[col][hl][n].get(month, np.nan)
        prev = self.full[col][hl].get(month - pd.DateOffset(months=1), np.nan)
        if not (np.isfinite(cur) and np.isfinite(prev) and cur > 0 and prev > 0):
            return 0.0
        return float((np.log(cur) - np.log(prev)) * 100.0 * n / len(fm.SURVEY_DAYS))


def _driver_months(K: "Kernels", col: str, prev: pd.Timestamp,
                   idx: pd.DatetimeIndex) -> int:
    v = K.hist_dlog(col, HALFLIVES[0], prev).reindex(idx)
    return int(np.isfinite(v.to_numpy(float)).sum())


def _bridge_series(lv: pd.Series, cands: list[str], K: "Kernels", prev: pd.Timestamp,
                   target: pd.Timestamp, day: int, key: str = "bridge_oil",
                   extra: dict | None = None) -> tuple[float, str]:
    """지수 수준 lv(t-1 까지) 하나를 후보 드라이버 중 첫 유효 계열로 브리지 예측."""
    lv = lv.astype(float).loc[:prev]
    dl = (np.log(lv.where(lv > 0)).diff() * 100.0).dropna()
    d, mons = dl.values, dl.index.month.values.astype(int)
    tgt = int(target.month)
    ex = dict(extra or {})
    col = next((c for c in cands if K.has(c)
                and _driver_months(K, c, prev, dl.index) >= MIN_DRIVER_MONTHS), None)
    if col is None:
        return fm.call("sar", d, mons, tgt, ex), "SAR"
    kern = {hl: K.hist_dlog(col, hl, prev).reindex(dl.index).values for hl in HALFLIVES}
    hl = int(fm.bic_halflife(d, kern))
    xn = K.x_now(col, hl, target, day)
    ex.update(xk=kern[hl][:, None], x_now=np.array([xn]))
    return fm.call(key, d, mons, tgt, ex), f"{col.replace('opi_', '')} hl{hl} {xn:+.2f}"


def _oil_items(hist_raw: pd.DataFrame, assigned: pd.DataFrame, K: "Kernels",
               prev: pd.Timestamp, target: pd.Timestamp, day: int):
    """석유류 = 품목별 브리지 예측의 직전월 가치가중 합. 조건 미충족 시 None."""
    if assigned is None or "name" not in assigned or "weight" not in assigned:
        return None
    if not (K.has("opi_diesel") and "경유" in hist_raw.columns):
        return None
    dl_idx = hist_raw.index[1:]
    if _driver_months(K, "opi_diesel", prev, dl_idx) < MIN_DRIVER_MONTHS:
        return None
    wmap = dict(zip(assigned["name"], pd.to_numeric(assigned["weight"], errors="coerce")))
    num = den = 0.0
    tags = []
    for it, cands in OIL_ITEMS.items():
        w = float(wmap.get(it, np.nan))
        if it not in hist_raw.columns or not np.isfinite(w) or w <= 0:
            continue
        lv = hist_raw[it]
        L = float(lv.loc[:prev].iloc[-1])
        if not np.isfinite(L) or L <= 0:
            continue
        v, tag = _bridge_series(lv, cands, K, prev, target, day)
        num += w * L * np.expm1(v / 100.0)
        den += w * L
        tags.append(f"{it} {v:+.2f}<{tag}>")
    if den <= 0:
        return None
    return float(np.log1p(num / den) * 100.0), "oil_items(" + "; ".join(tags) + ")"


def predict_month(raw: pd.DataFrame, assigned: pd.DataFrame, target: pd.Timestamp,
                  day: int, K: Kernels, manual: pd.DataFrame | None = None,
                  core: bool = True, tariff_csv=None,
                  holiday: bool = True) -> dict:
    """target 월 전월비 예측. raw 는 target-1 월까지의 공표지수만 쓴다."""
    target = pd.Timestamp(target)
    prev = target - pd.DateOffset(months=1)
    hist_raw = raw.loc[:prev]
    panel, w, rec_err = recover_nature(hist_raw, assigned, fit_end=prev)
    panel = panel.loc[:prev]
    recon = reconstruct(panel, end=prev)
    mask = {(pd.Timestamp(r.month), r.nature) for r in recon.itertuples()}
    # 고시 등록부(tariff_events.csv): 사전 공표라 당월 충격으로 쓸 수 있다.
    from . import tariff as _tf
    trows = _tf.load(tariff_csv, assigned, w) if tariff_csv is not None else None
    shocks, core_shocks, used_tf = _tf.shocks(
        trows, target, day, prev_raw=hist_raw.iloc[-1], nat_level=panel.iloc[-1],
        assigned=assigned) if trows is not None else ({}, {}, None)
    if trows is not None and len(trows):
        mask |= {(pd.Timestamp(r.date.year, r.date.month, 1), r.nature)
                 for r in trows.itertuples()
                 if pd.notna(r.date) and pd.Timestamp(r.date) <= prev and r.nature}
    if manual is not None and len(manual):        # 구버전 성질 단위 등록부 호환
        mask |= {(pd.Timestamp(m), n) for m, n in zip(manual["month"], manual["nature"])
                 if pd.Timestamp(m) <= prev}

    tgt = int(target.month)
    HZ = None
    if holiday:
        from .holidays import holiday_exposure
        HZ = holiday_exposure(panel.index.union([target]))
    # 연휴 여행 노출도 (2026-10-07, holidays.travel_exposure)
    from .holidays import TRAVEL_NATURES, travel_exposure
    TZ = travel_exposure(panel.index.union([target])) if holiday else None
    preds, used = {}, {}
    for nat in panel.columns:
        if nat == "석유류":
            oi = _oil_items(hist_raw, assigned, K, prev, target, day)
            if oi is not None:
                preds[nat], used[nat] = oi
                continue
        lv = panel[nat].astype(float)
        dl = (np.log(lv.where(lv > 0)).diff() * 100.0).dropna()
        d, mons = dl.values, dl.index.month.values.astype(int)
        mk = route(nat)
        extra: dict = {}
        if HZ is not None and nat in HOLIDAY_NATURES:
            extra["xz"] = HZ.reindex(dl.index).to_numpy(float)
            extra["z_now"] = HZ.loc[target].to_numpy(float)
        if TZ is not None and nat in TRAVEL_NATURES:
            tz = TZ.reindex(dl.index).to_numpy(float)
            tn = TZ.loc[target].to_numpy(float)
            if "xz" in extra:
                extra["xz"] = np.column_stack([extra["xz"], tz])
                extra["z_now"] = np.concatenate([extra["z_now"], tn])
            else:
                extra["xz"], extra["z_now"] = tz, tn
        drvs = [c for c in (DRIVER.get(mk) or []) if K.has(c)]
        alt = KAMIS_DRIVER.get(nat)
        if alt and all(K.has(c) for c in alt):
            drvs = list(alt)
            mk = mk if mk.startswith("bridge_") and mk != "bridge_oil" else "bridge_agri"
        if nat == "농산물":
            # 농산물을 한 성질로 쓰는 구형 구성(nature.SPLIT_AGRI=False)에서만
            # 채소·과실을 드라이버 두 열로 밀어넣는다. 분할 구성에서는
            # 성질별로 ROUTE 가 이미 맞는 드라이버를 지정한다.
            subs = [c for c in AGRI_SUB_DRIVERS if K.has(c)]
            if len(subs) >= 2:
                drvs = subs
        if drvs:
            cols, nows, tags = [], [], []
            for c in drvs:
                kern = {hl: K.hist_dlog(c, hl, prev).reindex(dl.index).values
                        for hl in HALFLIVES}
                hl = int(fm.bic_halflife(d, kern))
                cols.append(kern[hl])
                nows.append(K.x_now(c, hl, target, day))
                tags.append(f"{c.replace('agri_', '')} hl{hl} {nows[-1]:+.2f}")
            extra["xk"] = np.column_stack(cols)
            extra["x_now"] = np.array(nows, float)
            used[nat] = f"{mk}(" + ", ".join(tags) + ")"
        elif mk == "event":
            extra["shock"] = shocks.get(nat)
            ms = {m for m, n in mask if n == nat}
            extra["drop"] = np.array([m in ms for m in dl.index])
            used[nat] = "event(고시)" if extra["shock"] is not None else "event->SAR"
        else:
            used[nat] = mk
        preds[nat] = fm.call(mk, d, mons, tgt, extra)
        if TZ is not None and nat in TRAVEL_NATURES:
            used[nat] = f"{used[nat]}+연휴{float(TZ.loc[target].iloc[0]):.0f}일"
        if nat in _bu.NATURE_BLEND:                 # 품목 상향식 (2026-10-08, bottomup.py)
            bl = _bu.NATURE_BLEND[nat]
            v = _bu.predict(hist_raw, _bu.nature_members(assigned, nat), prev, target,
                            holiday_exposure(panel.index.union([target])) if holiday else None,
                            TZ if (TZ is not None and nat in TRAVEL_NATURES) else None)
            if v is not None:
                preds[nat] = (1.0 - bl) * v + bl * preds[nat]
                used[nat] = f"품목상향식{int(round((1 - bl) * 100))}%+{used[nat]}"
    ps = pd.Series(preds)
    ctr = contributions(ps, panel.iloc[-1], w)
    mom = float(ctr.sum())
    H = raw["총지수"].astype(float)
    h1, h12 = H.get(prev), H.get(target - pd.DateOffset(months=12))
    yoy = (h1 * (1 + mom / 100.0) / h12 - 1) * 100.0 \
        if h1 is not None and h12 is not None else np.nan
    out = dict(target=target, day=day, mom=mom, yoy=float(yoy), pred=ps,
               contrib=ctr, weights=w, panel=panel, used=used, rec_err=rec_err,
               shocks=shocks, tariff_used=used_tf)
    if core:
        from .core import predict_core
        out["core"] = predict_core(raw, assigned, target, day,
                                   group_shocks=core_shocks, holiday=holiday)
    return out


def backtest(raw: pd.DataFrame, assigned: pd.DataFrame, daily: pd.DataFrame,
             start: str = "2020-01-01", end: str | None = None, day: int = 25,
             manual: pd.DataFrame | None = None, tariff_csv=None,
             holiday: bool = True) -> pd.DataFrame:
    """인과 백테스트. 채점은 공표 총지수 전월비·전년동월비, 근원은 재구성 근원지수."""
    H = raw["총지수"].astype(float)
    months = raw.index
    K = Kernels(daily, months)
    from .core import core_level
    C = core_level(raw, assigned)
    rows = []
    for t in months[(months >= pd.Timestamp(start))
                    & ((months <= pd.Timestamp(end)) if end else True)]:
        if months.get_loc(t) < 48:
            continue
        r = predict_month(raw.loc[:t], assigned, t, day, K, manual,
                          tariff_csv=tariff_csv, holiday=holiday)
        a_m = (H[t] / H[t - pd.DateOffset(months=1)] - 1) * 100
        a_y = (H[t] / H[t - pd.DateOffset(months=12)] - 1) * 100
        rw_y = (H[t - pd.DateOffset(months=1)] / H[t - pd.DateOffset(months=12)] - 1) * 100
        row = dict(month=t, mom=r["mom"], yoy=r["yoy"], actual_mom=a_m,
                   actual_yoy=a_y, rw_yoy=rw_y)
        if "core" in r:
            c = C.get(t)
            row.update(core_yoy=r["core"]["yoy"], core_mom=r["core"]["mom"],
                       actual_core_yoy=(c / C[t - pd.DateOffset(months=12)] - 1) * 100,
                       actual_core_mom=(c / C[t - pd.DateOffset(months=1)] - 1) * 100,
                       rw_core_yoy=(C[t - pd.DateOffset(months=1)]
                                    / C[t - pd.DateOffset(months=12)] - 1) * 100)
        row.update({f"c_{k}": v for k, v in r["contrib"].items()})
        # 괴리 역추적용 실적 기여도(a_*). 예측과 같은 가중치(fit_end=t-1)·같은
        # 직전월 수준으로 환산하므로 Σ(c_-a_) + 복원잔차 = 전월비 오차가 정확히 성립.
        # 채점 후 계산이라 예측에는 영향이 없다.
        prev = t - pd.DateOffset(months=1)
        pan_t, _, _ = recover_nature(raw.loc[:t], assigned, fit_end=prev)
        w_t = r["weights"]
        lv0, lv1 = pan_t.loc[prev], pan_t.loc[t]
        act = np.log(lv1 / lv0) * 100.0
        row.update({f"a_{k}": v for k, v in
                    contributions(act, lv0, w_t).items()})
        row.update({f"u_{k}": v for k, v in r["used"].items()})
        rows.append(row)
    return pd.DataFrame(rows).set_index("month")


def score(bt: pd.DataFrame, since: str | None = None,
          until: str | None = None) -> pd.DataFrame:
    x = bt.loc[since:until] if (since or until) else bt
    out = []
    for name, p, a in (("routed", "yoy", "actual_yoy"), ("RW", "rw_yoy", "actual_yoy")):
        e = (x[p] - x[a]).dropna()
        out.append(dict(model=name, n=len(e), MAE=round(float(e.abs().mean()), 4),
                        RMSE=round(float(np.sqrt((e ** 2).mean())), 4),
                        bias=round(float(e.mean()), 4)))
    if "core_yoy" in x.columns:
        for name, p in (("routed 근원", "core_yoy"), ("RW 근원", "rw_core_yoy")):
            e = (x[p] - x["actual_core_yoy"]).dropna()
            out.append(dict(model=name, n=len(e), MAE=round(float(e.abs().mean()), 4),
                            RMSE=round(float(np.sqrt((e ** 2).mean())), 4),
                            bias=round(float(e.mean()), 4)))
    e = (x["mom"] - x["actual_mom"]).dropna()
    out.append(dict(model="routed(전월비)", n=len(e),
                    MAE=round(float(e.abs().mean()), 4),
                    RMSE=round(float(np.sqrt((e ** 2).mean())), 4),
                    bias=round(float(e.mean()), 4)))
    return pd.DataFrame(out)


def band_sd(bt: pd.DataFrame, halflife: int = 12) -> float:
    """최근 표본외 전년동월비 오차의 EWMA 표준편차 (폴백용)."""
    e = (bt["yoy"] - bt["actual_yoy"]).dropna()
    if len(e) < 6:
        return 0.20
    return float(np.sqrt(e.pow(2).ewm(halflife=halflife).mean().iloc[-1]))


#: 예측구간은 **최근 오차의 실측 분위수**로 만든다 (2026-09-21).
#: 예전에는 EWMA(오차²)에 정규분위수를 곱했는데, 큰 오차 몇 달이 제곱평균을
#: 부풀려 구간이 과하게 넓었다 — 실측 커버리지 50%->70%, 80%->93%(2023년 이후).
#: 창 길이 스윕(인과, 2020-01~2026-08 / 2023년 이후):
#:   18개월  head 51·81·93 / 61·82·93      core 53·76·93 / 57·77·91
#:   24개월  head 51·85·94 / 61·89·95      core 56·76·96 / 64·77·93
#:   36개월  head 53·87·93 / 66·91·95      core 57·82·96 / 66·84·93
#: 24개월이 명목(50·80·95)에 가장 가깝다. 근원 80% 구간만 다소 좁다(70~77%).
BAND_WINDOW = 24
BAND_LEVELS = (("50", 0.50), ("80", 0.80), ("95", 0.95))


def band_quantiles(bt: pd.DataFrame, pred: str = "yoy", act: str = "actual_yoy",
                   window: int = BAND_WINDOW) -> dict[str, float]:
    """최근 window 개월 |표본외 오차| 의 분위수 -> 구간 반폭 {'50':…,'80':…,'95':…}."""
    e = (bt[pred] - bt[act]).dropna().abs()
    if len(e) < 12:
        sd = band_sd(bt) if pred == "yoy" else 0.20
        return {q: sd * z for q, z in (("50", 0.674), ("80", 1.282), ("95", 1.960))}
    tail = e.iloc[-window:]
    return {q: float(tail.quantile(f)) for q, f in BAND_LEVELS}
