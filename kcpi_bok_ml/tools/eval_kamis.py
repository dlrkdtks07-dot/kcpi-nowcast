#!/usr/bin/env python3
"""KAMIS 소매 드라이버 검증 (2026-10-01). fetch_kamis.py 백필 후 실행.

1. 매칭 점검  : CPI 품목별 KAMIS 대응 여부·가중치 커버리지, 미매칭 KAMIS 품목명
2. 품목 상관  : CPI 품목지수 전월비 vs KAMIS 조사일(5·15·25) 평균 전월비
3. 하위지수   : 공표 과실·채소·기타농산물·곡물 전월비와의 상관 (가락 vs KAMIS)
4. 인과 백테스트: 성질별 base(가락/SAR) / kamis / both(가락+KAMIS) 구성요소 MAE
                -> 성질별 선택 -> 헤드라인 YoY MAE 세 구간 + DM
결과: out/research/eval_kamis.txt, out/research/eval_kamis_components.csv

    python tools/eval_kamis.py            # D=25 (월말 기준)
    python tools/eval_kamis.py --day 15   # 월중 기준도 확인
"""
from __future__ import annotations

import argparse
import io
import pathlib
import sys
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bokml import data, hierarchy                       # noqa: E402
from bokml.routed import data as rd, engine             # noqa: E402
from bokml.routed.fastmodels import SURVEY_DAYS         # noqa: E402

NATS = {"과실": ("(농산물)과실", "fruit", "agri_fruit"),
        "채소": ("(농산물)채소", "veg", "agri_veg"),
        "기타농산물": ("(농산물)기타농산물", "other", "agri"),
        "곡물": ("(농산물)곡물", "grain", None)}
_DEFAULT = dict(engine.KAMIS_DRIVER)
WINDOWS = (("2020-01~", "2020-01", None), ("2023-01~", "2023-01", None),
           ("2024-01~2026-07", "2024-01", "2026-07"))


def survey_avg(s: pd.Series) -> pd.Series:
    """일별 -> 달력일 ffill -> 조사일(5·15·25) 평균 (월)."""
    s = s.dropna()
    s = s.asfreq("D").ffill()
    p = s[np.isin(s.index.day, SURVEY_DAYS)]
    m = p.groupby(p.index.to_period("M")).mean()
    m.index = m.index.to_timestamp()
    return m


def mom(s: pd.Series) -> pd.Series:
    return np.log(s.where(s > 0)).diff() * 100.0


def dm(e1: pd.Series, e2: pd.Series, lag: int = 2) -> tuple[float, float]:
    """|e1|-|e2| 평균의 HAC t, 양측 p (음수면 e1 이 낫다)."""
    from math import erf, sqrt
    d = (e1.abs() - e2.abs()).dropna().values
    n = len(d)
    if n < 8:
        return np.nan, np.nan
    u = d - d.mean()
    v = u @ u / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (u[k:] @ u[:-k]) / n
    t = d.mean() / np.sqrt(max(v, 1e-12) / n)
    p = 2 * (1 - 0.5 * (1 + erf(abs(t) / sqrt(2))))
    return float(t), float(p)


def run_bt(raw, asg, daily, kd: dict, day: int, start: str, man, tcsv) -> pd.DataFrame:
    engine.KAMIS_DRIVER = kd
    K = engine.Kernels(daily, raw.index)
    H = raw["총지수"].astype(float)
    rows = []
    for t in raw.index[raw.index >= pd.Timestamp(start)]:
        if raw.index.get_loc(t) < 48:
            continue
        with redirect_stdout(io.StringIO()):
            r = engine.predict_month(raw.loc[:t], asg, t, day, K, man, core=False,
                                     tariff_csv=tcsv)
        row = dict(month=t, mom=r["mom"], yoy=r["yoy"],
                   actual_yoy=(H[t] / H[t - pd.DateOffset(months=12)] - 1) * 100)
        for nat in NATS:
            row[f"p_{nat}"] = float(r["pred"].get(nat, np.nan))
            row[f"u_{nat}"] = r["used"].get(nat, "")
        rows.append(row)
    engine.KAMIS_DRIVER = _DEFAULT
    return pd.DataFrame(rows).set_index("month")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", type=int, default=25)
    ap.add_argument("--start", default="2020-01-01")
    a = ap.parse_args()
    buf = io.StringIO()

    def say(*x):
        print(*x)
        print(*x, file=buf)

    kp = rd.kamis_panel()
    if kp is None:
        say("cache/kamis_retail.csv 없음 — 먼저 python tools/fetch_kamis.py --start 2016-01-01")
        return 1
    panel, specs = kp
    raw_all = pd.read_csv(rd.CACHE / "kosis_cpi.csv", encoding="utf-8")
    raw_all = raw_all.set_index(pd.to_datetime(raw_all[raw_all.columns[0]])).drop(
        columns=raw_all.columns[0]).astype(float).sort_index()
    lv = pd.read_csv(rd.CONFIG / "items_bok_levels.csv", encoding="utf-8-sig")

    say(f"== 1. 매칭 ({panel.index.min():%Y-%m-%d}~{panel.index.max():%Y-%m-%d}, "
        f"계열 {panel.shape[1]}개)")
    for sub, mp in rd.KAMIS_MAP.items():
        l5 = rd._KAMIS_L5[sub]
        tot = lv.loc[lv["l5"] == l5, "weight"].sum()
        got = sum(w for w, _ in specs[sub].values())
        miss = [n for n in lv.loc[lv["l5"] == l5, "name"] if n not in specs[sub]]
        say(f"  {sub:6s} 가중치 {got:.1f}/{tot:.1f} ({got / tot * 100:.0f}%)  미매칭 CPI품목: {miss}")
    df = pd.read_csv(rd.CACHE / "kamis_retail.csv", dtype=str, encoding="utf-8")
    allc = [c for mp in rd.KAMIS_MAP.values() for cs in mp.values() for c in cs]
    um = sorted({n for n in df["item_name"].dropna().unique()
                 if not rd._kamis_match(n, allc)})
    say(f"  매핑 안 된 KAMIS 품목명({len(um)}): {um}")

    say("\n== 2. CPI 품목 전월비 vs KAMIS 조사일평균 전월비 (2017~, 상관 / 월수)")
    for sub, items in specs.items():
        line = []
        for cpi, (w, pre) in items.items():
            if cpi not in raw_all.columns:
                continue
            cols = [c for c in panel.columns if c.startswith(pre[0])]
            lp = np.log(panel[cols]).diff().clip(-0.5, 0.5).mean(axis=1).fillna(0).cumsum()
            km = mom(survey_avg(np.exp(lp)))
            cm = mom(raw_all[cpi])
            j = pd.concat([km, cm], axis=1, sort=True).loc["2017":].dropna()
            if len(j) >= 24:
                line.append(f"{cpi} {j.corr().iloc[0, 1]:+.2f}/{len(j)}")
        say(f"  {sub}: " + "  ".join(line))

    say("\n== 3. 공표 품목군 전월비와의 상관 (2017~)")
    daily = rd.load_daily(refresh_recent_agri=False)
    for nat, (col, ks, gk) in NATS.items():
        act = mom(raw_all[col])
        out = []
        for lab, c in (("가락", gk), ("KAMIS", f"kamis_{ks}")):
            if c and c in daily.columns:
                j = pd.concat([mom(survey_avg(daily[c])), act], axis=1, sort=True).loc["2017":].dropna()
                out.append(f"{lab} {j.corr().iloc[0, 1]:+.3f} (n={len(j)})")
        say(f"  {nat:6s} " + "  ".join(out))

    say(f"\n== 4. 인과 백테스트 D={a.day}, {a.start}~")
    asg = hierarchy.assign(data.load_items())
    raw = rd.load_raw()
    from bokml.routed.events import manual_events
    from bokml.routed.nature import recover_nature
    _, w, _ = recover_nature(raw, asg)
    tcsv = data.CONFIG / "tariff_events.csv"
    man = manual_events(tcsv, w)
    avail = [n for n, v in NATS.items() if f"kamis_{v[1]}" in daily.columns]
    cfg = {"base": {},
           "kamis": {n: [f"kamis_{NATS[n][1]}"] for n in avail},
           "both": {n: ([NATS[n][2]] if NATS[n][2] else []) + [f"kamis_{NATS[n][1]}"]
                    for n in avail}}
    bts = {k: run_bt(raw, asg, daily, v, a.day, a.start, man, tcsv) for k, v in cfg.items()}
    comp = []
    for nat in NATS:
        act = mom(raw[NATS[nat][0]]).reindex(bts["base"].index)
        for k, bt in bts.items():
            e = bt[f"p_{nat}"] - act
            r = dict(nature=nat, cfg=k, used=bt[f"u_{nat}"].iloc[-1])
            for lab, s0, s1 in WINDOWS:
                r[lab] = round(float(e.loc[s0:s1].abs().mean()), 3)
            comp.append(r)
    comp = pd.DataFrame(comp)
    say("  구성요소 전월비 MAE (%)")
    say(comp.to_string(index=False))
    # 성질별 선택: 세 구간 평균 MAE 최소, base 보다 나쁘면 base
    pick = {}
    for nat in avail:
        c = comp[comp.nature == nat].set_index("cfg")[[w[0] for w in WINDOWS]].mean(axis=1)
        best = c.idxmin()
        if best != "base":
            pick[nat] = cfg[best][nat]
    say(f"\n  선택: {pick}")
    fin = run_bt(raw, asg, daily, pick, a.day, a.start, man, tcsv) if pick else bts["base"]
    say("\n  헤드라인 전년동월비 MAE   base -> 선택  (DM t, p)")
    for lab, s0, s1 in WINDOWS:
        eb = (bts["base"]["yoy"] - bts["base"]["actual_yoy"]).loc[s0:s1]
        ef = (fin["yoy"] - fin["actual_yoy"]).loc[s0:s1]
        t, p = dm(ef, eb)
        say(f"  {lab:16s} {eb.abs().mean():.4f} -> {ef.abs().mean():.4f}   (t={t:+.2f}, p={p:.3f})")
    last = fin.index.max()
    say(f"\n  마지막 월 {last:%Y-%m} 과실 예측: base {bts['base'].loc[last, 'p_과실']:+.2f}"
        f" / 선택 {fin.loc[last, 'p_과실']:+.2f} / 실제 "
        f"{mom(raw['(농산물)과실']).get(last, np.nan):+.2f}")
    say(f"\n  engine.KAMIS_DRIVER 에 넣을 값: {pick}")
    o = ROOT / "out" / "research"; o.mkdir(parents=True, exist_ok=True)
    comp.to_csv(o / "eval_kamis_components.csv", index=False, encoding="utf-8-sig")
    pd.concat({k: v for k, v in bts.items()} | {"pick": fin}, axis=1).to_csv(
        o / f"eval_kamis_bt_D{a.day}.csv", encoding="utf-8-sig")
    (o / f"eval_kamis_D{a.day}.txt").write_text(buf.getvalue(), encoding="utf-8")
    print(f"\n저장: out/research/eval_kamis_D{a.day}.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
