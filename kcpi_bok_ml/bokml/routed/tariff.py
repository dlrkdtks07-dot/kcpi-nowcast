"""공공요금 고시 등록부 — 한 파일로 헤드라인·근원 양쪽에 반영 (2026-09-21).

왜 별도 모듈인가
----------------
고시는 **시행 전에 공표되는 유일한 실시간 정보**다. 공표지수 역산 이벤트는
그 달 CPI 가 나온 뒤에야 알 수 있어 예측에 못 쓴다(events.py 참조). 그래서
정책 요금은 여기 등록한 것만 예측에 들어간다. 2024-01~2026-08 인과 백테스트
기준 공공서비스·전기가스수도가 헤드라인 오차 기여 1위(RMSE 0.142·0.030%p)다.

`config/tariff_events.csv` 한 줄에 필요한 것
    date        시행일 YYYY-MM-DD
    item        품목명 (items.csv 의 이름 그대로. 예: 도시철도료)
    pct         그 품목 가격 인상률 % (전국 평균 기준. 수도권만이면 희석해서)
    known_date  고시를 알게 된 날 (비우면 시행일)
    note/source 근거

성질(nature)·품목군·가중치는 **자동으로 채운다** — hierarchy 배정과 items.csv
공표 가중치를 쓴다. 손으로 적던 nature/item_weight 열은 있으면 검증에만 쓴다
(값이 다르면 경고).

반영 규칙
    조사반영비율 = 그 달 조사일(5·15·25) 중 시행일 이후 비율, 잔여는 익월 이월.
    성질 shock(%)   = pct x 품목가중치 / 성질가중치 x 반영비율
    근원 품목군 shock = pct x 품목가중치 / 품목군가중치 x 반영비율
    known_date > 예측 시점(예측월 D일)이면 그 달 예측에 쓰지 않는다.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

SURVEY_DAYS = (5, 15, 25)

#: hierarchy 5단계 품목군 -> 11성질
L5_NATURE = {
    "grain": "농산물", "veg": "농산물", "fruit": "농산물", "agri_other": "농산물",
    "herb": "농산물", "livestock": "축산물", "fish": "수산물",
    "proc_core": "가공식품", "proc_noncore": "가공식품",
    "gasoline": "석유류", "diesel": "석유류", "oil_other": "석유류",
    "vehicle": "공업제품", "durable_exveh": "공업제품", "textile": "공업제품",
    "publication": "공업제품", "med_otc": "공업제품", "med_rx": "공업제품",
    "cosmetics": "공업제품", "indust_other": "공업제품",
    "electric": "전기가스수도", "citygas": "전기가스수도",
    "distheat": "전기가스수도", "water": "전기가스수도",
    "jeonse": "집세", "wolse": "집세",
    "pubsvc1": "공공서비스", "pubsvc2": "공공서비스",
    "dining": "외식", "persvc_exdin": "개인서비스",
}


def load(path, assigned: pd.DataFrame, nature_weights: pd.Series | None = None
         ) -> pd.DataFrame:
    """고시 등록부를 읽어 품목·성질·품목군·가중치를 채우고 검증한다."""
    cols = ["date", "item", "pct", "known_date", "nature", "l5", "item_weight",
            "nature_weight", "group_weight", "core", "issue", "note", "source"]
    p = pathlib.Path(path)
    if not p.exists():
        return pd.DataFrame(columns=cols)
    raw = pd.read_csv(p, comment="#", encoding="utf-8")
    if raw.empty:
        return pd.DataFrame(columns=cols)
    live = assigned[~assigned["excluded"]]
    w_item = live.set_index("name")["weight"].astype(float)
    l5_of = live.set_index("name")["l5"]
    core_of = live.set_index("name")["l2"].eq("core")
    w_l5 = live.groupby("l5")["weight"].sum()

    rows = []
    for _, r in raw.iterrows():
        issue = []
        item = str(r.get("item", "")).strip()
        d = pd.to_datetime(r.get("date"), errors="coerce")
        pct = pd.to_numeric(r.get("pct"), errors="coerce")
        if pd.isna(d):
            issue.append("시행일 없음/형식오류")
        if pd.isna(pct):
            issue.append("pct 없음")
        if item not in w_item.index:
            issue.append(f"items.csv 에 없는 품목명: {item!r}")
            g, wi, nat, wg = "", np.nan, str(r.get("nature", "")).strip(), np.nan
            is_core = False
        else:
            g = l5_of[item]
            wi = float(w_item[item])
            nat = L5_NATURE.get(g, "")
            wg = float(w_l5[g])
            is_core = bool(core_of[item])
            man_w = pd.to_numeric(r.get("item_weight"), errors="coerce")
            if pd.notna(man_w) and abs(man_w - wi) > 0.05:
                issue.append(f"item_weight {man_w} != 공표 {wi}")
            man_n = str(r.get("nature", "")).strip()
            if man_n and man_n.replace(" ", "").replace("·", "") != nat:
                issue.append(f"nature '{man_n}' != 자동판정 '{nat}'")
        kd = pd.to_datetime(r.get("known_date"), errors="coerce")
        kd = d if pd.isna(kd) else kd
        if pd.notna(kd) and pd.notna(d) and kd > d:
            issue.append("known_date 가 시행일보다 늦다 (고시는 보통 사전 공표)")
        nw = np.nan
        if nature_weights is not None and nat in getattr(nature_weights, "index", []):
            nw = float(nature_weights[nat])
        rows.append(dict(date=d, item=item, pct=pct, known_date=kd, nature=nat,
                         l5=g, item_weight=wi, nature_weight=nw, group_weight=wg,
                         core=is_core, issue="; ".join(issue),
                         note=r.get("note", ""), source=r.get("source", "")))
    return pd.DataFrame(rows, columns=cols).sort_values("date")


def _frac(day_of_month: int) -> float:
    return sum(1 for s in SURVEY_DAYS if s >= day_of_month) / len(SURVEY_DAYS)


def _level_factors(r, prev_raw, nat_level, assigned) -> tuple[float, float]:
    """직전월 가치비중 보정 (2026-10-02).

    고정가중 pct x w_i / w_N 은 품목 지수와 성질 지수 수준이 같다고 가정한다.
    일시 감면(2025-08 휴대전화료 -21%) 다음 달 환원처럼 품목 수준이 성질과 크게
    벌어지면 환원 충격을 19% 과대 계산한다. 가치비중 w_i·I_i / (w_N·I_N) 로 맞춘다.
    자료가 없으면 1.0 (이전 동작).
    """
    fn = fg = 1.0
    if prev_raw is None or r["item"] not in getattr(prev_raw, "index", []):
        return fn, fg
    ii = float(prev_raw[r["item"]])
    if not np.isfinite(ii) or ii <= 0:
        return fn, fg
    if nat_level is not None and r["nature"] in getattr(nat_level, "index", []):
        v = float(nat_level[r["nature"]])
        if np.isfinite(v) and v > 0:
            fn = ii / v
    if assigned is not None and r["l5"]:
        mem = assigned[(~assigned["excluded"]) & (assigned["l5"] == r["l5"])]
        mem = mem[mem["name"].isin(prev_raw.index)]
        lv = prev_raw[mem["name"]].astype(float).to_numpy()
        w = mem["weight"].astype(float).to_numpy()
        ok = np.isfinite(lv) & (lv > 0)
        if ok.any():
            fg = ii / (float((w[ok] * lv[ok]).sum()) / float(w[ok].sum()))
    return fn, fg


def shocks(rows: pd.DataFrame, target: pd.Timestamp, day: int,
           prev_raw: pd.Series | None = None, nat_level: pd.Series | None = None,
           assigned: pd.DataFrame | None = None
           ) -> tuple[dict[str, float], dict[str, float], pd.DataFrame]:
    """(성질 shock, 근원 품목군 shock, 반영된 행) — known_date 규율 적용.

    prev_raw/nat_level/assigned 를 주면 직전월 수준으로 가치비중을 보정한다
    (_level_factors). 셋 다 t-1 월 자료라 시점 규율에 걸리지 않는다."""
    nat_s: dict[str, float] = {}
    grp_s: dict[str, float] = {}
    used = []
    if rows is None or not len(rows):
        return nat_s, grp_s, pd.DataFrame(columns=getattr(rows, "columns", []))
    target = pd.Timestamp(target)
    asof = target + pd.Timedelta(days=int(day) - 1)
    for _, r in rows.iterrows():
        if r["issue"] or pd.isna(r["date"]) or pd.isna(r["pct"]):
            continue
        if pd.notna(r["known_date"]) and r["known_date"] > asof:
            continue
        m0 = pd.Timestamp(r["date"].year, r["date"].month, 1)
        f = _frac(int(r["date"].day))
        f = f if m0 == target else (1.0 - f if m0 + pd.DateOffset(months=1) == target
                                    else 0.0)
        if f <= 0:
            continue
        eff = float(r["pct"]) * float(r["item_weight"]) * f
        fn, fg = _level_factors(r, prev_raw, nat_level, assigned)
        if pd.notna(r["nature_weight"]) and r["nature_weight"] > 0:
            nat_s[r["nature"]] = nat_s.get(r["nature"], 0.0) + eff * fn / r["nature_weight"]
        if r["core"] and pd.notna(r["group_weight"]) and r["group_weight"] > 0:
            grp_s[r["l5"]] = grp_s.get(r["l5"], 0.0) + eff * fg / r["group_weight"]
        used.append(dict(r, 반영비율=f, 수준보정=round(fn, 4)))
    return nat_s, grp_s, pd.DataFrame(used)
