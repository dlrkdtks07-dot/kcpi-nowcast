#!/usr/bin/env python3
"""이전 달 예측 성과 (2026-10-12) — 최근 공표월별 '예측 vs 실적' 표.

대시보드(`make_dashboard.py`)의 '이전 달 예측 성과' 카드가 이 결과를 읽는다.
새 공표월이 생겼거나 엔진 코드가 바뀌었을 때만 다시 계산한다 (약 20초).

월마다
    예측  운영 최종 = out/nowcast_history.csv 의 그 예측월 마지막 실행값 (있을 때만)
          인과 재현 = engine.backtest D=25 (공표 직전과 같은 정보, 운영과 같은 함수)
    실적  공표 총지수·재구성 근원 전년동월비, 전월비
    성질  예측 기여 c_k / 실적 기여 a_k (총지수 전월비 %p) 와 전년비 환산 괴리
    품목  item 전월비(%) · 총지수 기여(%p) · 평년(직전 5년 동월 중앙값) 대비 이례

    python tools/track_record.py [--months 12] [--force]
    -> out/track_record.json, out/research/track_record.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
warnings.filterwarnings("ignore")

from bokml import data, hierarchy                     # noqa: E402
from bokml.routed import data as rd, engine           # noqa: E402

OUT = ROOT / "out"
JSON = OUT / "track_record.json"
TCSV = data.CONFIG / "tariff_events.csv"
N_ITEMS = 6          # 월마다 보여 줄 품목 수 (기여도 절댓값 상위)


def _code_stamp() -> str:
    """엔진 코드·고시 등록부가 바뀌면 다시 계산하도록 내용 해시."""
    h = hashlib.md5()
    for p in sorted((ROOT / "bokml" / "routed").glob("*.py")) + [TCSV]:
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


def _live_final() -> dict:
    """예측월 -> 운영 최종 예측 (nowcast_history.csv 의 그 월 마지막 실행)."""
    hp = OUT / "nowcast_history.csv"
    if not hp.exists():
        return {}
    h = pd.read_csv(hp, encoding="utf-8-sig")
    h.columns = [c.strip().lstrip("﻿") for c in h.columns]
    h = h.sort_values("실행일")
    out = {}
    for m, g in h.groupby("예측월"):
        r = g.iloc[-1]
        out[str(m)] = dict(yoy=float(r["headline"]), mom=float(r["MoM"]),
                           core=float(r["근원"]) if pd.notna(r.get("근원")) else None,
                           run=str(r["실행일"]))
    return out


def _f(x, d=4):
    return None if x is None or not np.isfinite(x) else round(float(x), d)


def build(months: int = 12, force: bool = False) -> dict:
    import release_review as rr                       # item_table·nature_of 재사용
    raw = rd.load_raw()
    last = raw["총지수"].dropna().index.max()
    stamp = _code_stamp()
    if JSON.exists() and not force:
        try:
            old = json.loads(JSON.read_text(encoding="utf-8"))
            if (old.get("last") == f"{last:%Y-%m}" and old.get("stamp") == stamp
                    and old.get("months") == months):
                return old
        except Exception:                             # noqa: BLE001
            pass

    asg = hierarchy.assign(data.load_items())
    daily = rd.load_daily(refresh_recent_agri=False)
    start = last - pd.DateOffset(months=months - 1)
    bt = engine.backtest(raw, asg, daily, start=str(start.date()), day=25,
                         tariff_csv=TCSV)
    H = raw["총지수"].astype(float)
    live = _live_final()
    nats = [c[2:] for c in bt.columns if c.startswith("c_")]

    rows = []
    for t, b in bt.iterrows():
        t = pd.Timestamp(t)
        sc = H[t - pd.DateOffset(months=1)] / H[t - pd.DateOffset(months=12)]
        nat = []
        for k in nats:
            c, a = float(b[f"c_{k}"]), float(b[f"a_{k}"])
            nat.append(dict(nature=k, pred=_f(c), act=_f(a), gap_yoy=_f((c - a) * sc)))
        nat.sort(key=lambda r: -abs(r["gap_yoy"] or 0))
        it = rr.item_table(raw, asg, t)
        it = it[np.isfinite(it["contrib"])]
        top = it.reindex(it["contrib"].abs().sort_values(ascending=False).index).head(N_ITEMS)
        items = [dict(item=str(n), nature=r["nature"], mom=_f(r["mom"], 2),
                      contrib=_f(r["contrib"]), norm=_f(r["norm"], 2),
                      anom=_f(r["anom"]))
                 for n, r in top.iterrows()]
        # 가장 크게 빗나간 성질 안에서 이례 변동이 큰 품목 (원인 후보)
        k0 = nat[0]["nature"]
        g0 = it[it["nature"] == k0]
        why = []
        if len(g0):
            sgn = -np.sign(nat[0]["gap_yoy"] or 0)          # 과소예측이면 실적이 위로 튄 품목
            g0 = g0.assign(s=g0["anom"] * (sgn if sgn else 1)).sort_values("s", ascending=False)
            why = [dict(item=str(n), mom=_f(r["mom"], 2), norm=_f(r["norm"], 2),
                        anom=_f(r["anom"])) for n, r in g0.head(2).iterrows()]
        lv = live.get(f"{t:%Y-%m}")
        rows.append(dict(
            month=f"{t:%Y-%m}",
            pred_yoy=_f(b["yoy"]), act_yoy=_f(b["actual_yoy"]),
            gap=_f(b["yoy"] - b["actual_yoy"]),
            pred_mom=_f(b["mom"]), act_mom=_f(b["actual_mom"]),
            pred_core=_f(b.get("core_yoy")), act_core=_f(b.get("actual_core_yoy")),
            pred_core_mom=_f(b.get("core_mom")), act_core_mom=_f(b.get("actual_core_mom")),
            rw_yoy=_f(b["rw_yoy"]),
            live_yoy=_f(lv["yoy"]) if lv else None,
            live_gap=_f(lv["yoy"] - b["actual_yoy"]) if lv else None,
            live_core=_f(lv["core"]) if lv and lv["core"] is not None else None,
            live_run=lv["run"] if lv else None,
            natures=nat, items=items, why=why))

    g = np.array([r["gap"] for r in rows], float)
    gc = np.array([(r["pred_core"] or np.nan) - (r["act_core"] or np.nan) for r in rows], float)
    gcm = np.array([(r["pred_core_mom"] if r["pred_core_mom"] is not None else np.nan)
                    - (r["act_core_mom"] if r["act_core_mom"] is not None else np.nan) for r in rows], float)
    gm = np.array([r["pred_mom"] - r["act_mom"] for r in rows], float)
    rw = np.array([r["rw_yoy"] - r["act_yoy"] for r in rows], float)
    lg = np.array([r["live_gap"] for r in rows if r["live_gap"] is not None], float)
    summ = dict(n=len(rows), mae=_f(np.nanmean(np.abs(g))), bias=_f(np.nanmean(g)),
                mae_core=_f(np.nanmean(np.abs(gc))), mae_mom=_f(np.nanmean(np.abs(gm))),
                mae_core_mom=_f(np.nanmean(np.abs(gcm))), mae_rw=_f(np.nanmean(np.abs(rw))),
                hit=int(np.sum(np.round([r["pred_yoy"] for r in rows], 1)
                               == np.round([r["act_yoy"] for r in rows], 1))),
                n_live=len(lg), mae_live=_f(np.mean(np.abs(lg))) if len(lg) else None)
    res = dict(last=f"{last:%Y-%m}", months=months, stamp=stamp,
               built=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
               summary=summ, rows=rows[::-1])          # 최근 월이 위
    JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    flat = [{k: v for k, v in r.items() if k not in ("natures", "items", "why")}
            | {f"gap_{n['nature']}": n["gap_yoy"] for n in r["natures"]}
            for r in res["rows"]]
    (OUT / "research").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(flat).to_csv(OUT / "research" / "track_record.csv", index=False,
                              encoding="utf-8-sig")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", type=int, default=12)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    r = build(a.months, a.force)
    s = r["summary"]
    print(f"[이전 달 예측 성과] {r['rows'][-1]['month']}~{r['last']} {s['n']}개월")
    print(f"  전년동월비 MAE {s['mae']:.3f} (RW {s['mae_rw']:.3f}) · 편향 {s['bias']:+.3f} · "
          f"소수 1자리 적중 {s['hit']}/{s['n']} · 근원 MAE {s['mae_core']:.3f}")
    for x in r["rows"]:
        lv = f" 운영 {x['live_yoy']:.2f}" if x["live_yoy"] is not None else ""
        print(f"  {x['month']}  예측 {x['pred_yoy']:.2f}{lv}  실적 {x['act_yoy']:.2f}  "
              f"괴리 {x['gap']:+.2f}  | {x['natures'][0]['nature']} {x['natures'][0]['gap_yoy']:+.3f}")
    print(f"-> {JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
