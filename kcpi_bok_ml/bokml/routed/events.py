"""공공요금 이벤트 — 재구성(사후 역산)과 수동 고시의 구분.

두 종류는 **정보 시점이 다르다.** 섞어 쓰면 백테스트에 미래정보가 샌다.

- 재구성(src='재구성…'): 공표 성질지수에서 계절 이탈분을 역산한 값.
  t월 값은 t월 CPI 가 공표된 **뒤에야** 알 수 있다. 따라서
    * t월 예측의 당월 충격값으로 쓰면 안 된다 (답을 입력하는 것).
    * 과거 이벤트 월 판정(계절 SAR 적합에서 빼는 마스크)에는 쓸 수 있지만,
      판정 자체를 t-1월까지 자료로 다시 해야 한다.
- 수동(src='수동…'): config/tariff_events.csv 의 고시. 시행 전에 공표되므로
  당월 충격값으로 써도 된다.

2026-09-15 점검에서 백테스트가 둘을 구분하지 않고 재구성 충격을 당월
입력으로 쓰고 있었다(MAE 0.117 -> 0.095 로 부풀림).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# 성질별 임계치(%p): 해당월 계절평균 대비 잔차가 이보다 크면 이벤트.
# 전기가스수도는 계절 진폭 자체가 커서 1.5, 공공서비스는 0.5.
THRESH = {"전기가스수도": 1.5, "공공서비스": 0.5}
EVENT_NATURES = list(THRESH)
SRC_RECON = "재구성(공표지수 역산)"


def reconstruct(nature_panel: pd.DataFrame,
                end: pd.Timestamp | None = None) -> pd.DataFrame:
    """공표 성질지수 -> 계절 이탈 이벤트 재구성.

    end 를 주면 end 월까지의 자료만 보고 판정한다(백테스트 시점 규율).
    계절평균은 그 구간 안에서 자기 자신을 뺀 같은 달 평균(leave-one-out).
    """
    rows = []
    panel = nature_panel if end is None else nature_panel.loc[:end]
    for nat in EVENT_NATURES:
        if nat not in panel.columns:
            continue
        d = (np.log(panel[nat].astype(float)).diff() * 100.0).dropna()
        mon = d.index.month
        mu = {m: d[mon == m] for m in range(1, 13)}
        for ts, v in d.items():
            others = mu[ts.month].drop(ts)
            base = float(others.mean()) if len(others) else 0.0
            if abs(v - base) > THRESH[nat]:
                rows.append({"month": ts, "nature": nat,
                             "shock": round(float(v), 4), "src": SRC_RECON})
    return pd.DataFrame(rows, columns=["month", "nature", "shock", "src"])


def is_manual(events: pd.DataFrame) -> pd.Series:
    """수동 고시 행 여부. src 열이 없으면(구버전 파일) 전부 재구성으로 본다."""
    if events is None or not len(events) or "src" not in events.columns:
        return pd.Series(False, index=getattr(events, "index", []))
    return events["src"].astype(str).str.startswith("수동")


SURVEY_DAYS = (5, 15, 25)


def manual_events(tariff_csv, nature_weights: pd.Series) -> pd.DataFrame:
    """config/tariff_events.csv (고시 원문) -> 성질 shock.

    shock(%) = 품목 인상률(%) x (품목가중치 / 성질가중치) x 조사반영비율
    조사반영비율 = 그 달 조사일(5·15·25) 중 시행일 이후 비율, 잔여는 익월 이월.
    known_date(없으면 시행일)를 같이 남긴다 — 그 날짜 전에는 쓰면 안 된다.
    """
    import pathlib
    p = pathlib.Path(tariff_csv)
    cols = ["month", "nature", "shock", "src", "known_date"]
    if not p.exists():
        return pd.DataFrame(columns=cols)
    raw = pd.read_csv(p, comment="#", encoding="utf-8")
    if raw.empty:
        return pd.DataFrame(columns=cols)
    if "nature" not in raw.columns or "item_weight" not in raw.columns:
        # 현행 5열 등록부(date/item/pct/known_date/note). 성질·가중치는
        # tariff.load 가 자동으로 붙이고 마스크·당월충격도 거기서 반영된다.
        # (2026-10-02: 첫 실제 행을 넣자 여기서 KeyError 로 백테스트가 죽었다)
        return pd.DataFrame(columns=cols)
    raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
    kd = pd.to_datetime(raw["known_date"], errors="coerce") \
        if "known_date" in raw.columns else raw["date"]
    raw["known_date"] = kd.fillna(raw["date"])
    rows = []
    for _, r in raw.dropna(subset=["date"]).iterrows():
        nat = str(r["nature"]).strip().replace(" · ", "").replace("·", "")
        nat_w = float(nature_weights.get(nat, np.nan))
        if not np.isfinite(nat_w) or nat_w <= 0:
            print(f"[경고] tariff_events: 알 수 없는 성질 '{r['nature']}' — 건너뜀")
            continue
        eff = float(r["pct"]) * float(r["item_weight"]) / nat_w
        d = r["date"]
        m0 = pd.Timestamp(d.year, d.month, 1)
        frac = sum(1 for s in SURVEY_DAYS if s >= d.day) / len(SURVEY_DAYS)
        for m, f in ((m0, frac), (m0 + pd.DateOffset(months=1), 1.0 - frac)):
            if f > 0:
                rows.append(dict(month=m, nature=nat, shock=eff * f,
                                 src=f"수동({r.get('note', '')})",
                                 known_date=r["known_date"]))
    if not rows:
        return pd.DataFrame(columns=cols)
    ev = pd.DataFrame(rows)
    return (ev.groupby(["month", "nature"], as_index=False)
              .agg(shock=("shock", "sum"), src=("src", "first"),
                   known_date=("known_date", "max")))


def known_shocks(manual: pd.DataFrame, month: pd.Timestamp,
                 day: int) -> dict[str, float]:
    """month 월 D일 시점에 알려진 수동 고시 충격 {성질: shock}."""
    if manual is None or not len(manual):
        return {}
    asof = pd.Timestamp(month) + pd.Timedelta(days=int(day) - 1)
    hit = manual[(manual["month"] == pd.Timestamp(month))
                 & (pd.to_datetime(manual["known_date"]) <= asof)]
    return hit.groupby("nature")["shock"].sum().to_dict()
