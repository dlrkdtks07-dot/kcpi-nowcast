#!/usr/bin/env python3
"""전월비 시나리오별 전년동월비 경로표 (2026-10-19).

최신 공표월 이후 매달 전월비가 m% 라면 각 달 전년동월비가 얼마가 되는지.
헤드라인(공표 총지수)과 근원(공표 '식료품 및 에너지 제외', 없으면 재구성 근원)
두 장을 만든다.

    YoY(t+k) = I(t) x (1+m)^k / I(t+k-12) - 1        (I = 지수 수준)

행: 최근 10개 공표월(실적, 시나리오와 무관) + 그 뒤 연말까지(최소 4개월)
열: 전월비 시나리오 SCEN + '평년' (직전 5년 같은 달 전월비 중앙값을 매달 적용)

    python tools/scenario_table.py [--scen -0.2,0,0.2,0.3,0.4,0.6]
    -> out/scenario_YYYYMM.csv, out/scenario_YYYYMM.xlsx (openpyxl 있을 때, 사진 양식),
       out/scenario_latest.json (대시보드 카드)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "out"
SCEN = (-0.2, 0.0, 0.2, 0.3, 0.4, 0.6)
N_ACTUAL = 10
MIN_AHEAD = 4


def load_series() -> tuple[pd.Series, pd.Series, str]:
    cpi = pd.read_csv(ROOT / "cache" / "kosis_cpi.csv", index_col=0,
                      parse_dates=True, encoding="utf-8").sort_index()
    head = cpi["총지수"].astype(float).dropna()
    f = ROOT / "cache" / "core_official.csv"
    if f.exists():
        c = pd.read_csv(f, index_col=0, parse_dates=True, encoding="utf-8")
        if "food_energy_ex" in c and c["food_energy_ex"].notna().sum() > 24:
            return head, c["food_energy_ex"].astype(float).dropna(), "공표 근원(식료품·에너지 제외)"
    from bokml import hierarchy, report
    asg = hierarchy.assign(pd.read_csv(ROOT / "config" / "items.csv", encoding="utf-8"))
    return head, report.core_index(cpi, asg).dropna(), "재구성 근원(식료품·에너지 제외)"


def path_table(idx: pd.Series, scen=SCEN) -> pd.DataFrame:
    last = idx.index.max()
    end = max(pd.Timestamp(year=last.year, month=12, day=1),
              last + pd.DateOffset(months=MIN_AHEAD))
    fut = pd.date_range(last + pd.DateOffset(months=1), end, freq="MS")
    act = idx.index[idx.index <= last][-N_ACTUAL:]
    mom = idx / idx.shift(1) - 1
    rows = []
    for t in act:
        y = (idx[t] / idx[t - pd.DateOffset(months=12)] - 1) * 100
        rows.append(dict(month=t, kind="실적", **{f"{m:+.1f}": y for m in scen}, 평년=y))
    norm = {}
    for t in fut:
        past = [t - pd.DateOffset(years=k) for k in range(1, 6)]
        norm[t] = float(np.nanmedian(mom.reindex(past).to_numpy()))
    for k, t in enumerate(fut, start=1):
        base = idx.get(t - pd.DateOffset(months=12))
        r = dict(month=t, kind="시나리오")
        for m in scen:
            r[f"{m:+.1f}"] = (idx[last] * (1 + m / 100) ** k / base - 1) * 100
        lvl = idx[last] * np.prod([1 + norm[u] for u in fut[:k]])
        r["평년"] = (lvl / base - 1) * 100
        r["평년_mom"] = norm[t] * 100
        rows.append(r)
    return pd.DataFrame(rows)


def build(scen=SCEN) -> dict:
    head, core, core_label = load_series()
    out = {}
    for key, s, lab in (("headline", head, "헤드라인 (공표 총지수)"), ("core", core, core_label)):
        t = path_table(s, scen)
        out[key] = dict(label=lab, last=f"{s.index.max():%Y-%m}",
                        rows=[{k: (f"{v:%Y-%m}" if k == "month" else
                                   (None if isinstance(v, (float, np.floating)) and not np.isfinite(v)
                                    else round(float(v), 4) if isinstance(v, (float, np.floating)) else v))
                               for k, v in r.items()} for r in t.to_dict("records")])
    out["scen"] = [f"{m:+.1f}" for m in scen]
    out["built"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    OUT.mkdir(exist_ok=True)
    (OUT / "scenario_latest.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                              encoding="utf-8")
    flat = []
    for key in ("headline", "core"):
        for r in out[key]["rows"]:
            flat.append(dict(series=key, **r))
    last = out["headline"]["last"].replace("-", "")
    pd.DataFrame(flat).to_csv(OUT / f"scenario_{last}.csv", index=False, encoding="utf-8-sig")
    try:
        write_xlsx(out, OUT / f"scenario_{last}.xlsx")
    except ImportError:
        pass                                            # openpyxl 없으면 CSV 만
    except PermissionError:
        print(f"  ! scenario_{last}.xlsx 를 엑셀이 열고 있어 덮어쓰지 못했다")
    return out


def _mlabel(m: str, first: bool) -> str:
    y, mm = int(m[2:4]), int(m[5:7])
    return f"{y}.{mm}월" if (first or mm == 1) else f"{mm}월"


def write_xlsx(out: dict, path: pathlib.Path) -> None:
    """헤드라인·근원 표를 나란히 (mom 헤더줄, % 서식, 최신 공표월 노란색)."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    wb = Workbook()
    ws = wb.active
    ws.title = "전월비 시나리오"
    yel = PatternFill("solid", fgColor="FFFF00")
    hdr = PatternFill("solid", fgColor="D9D9D9")
    thin = Side(style="thin", color="999999")
    box = Border(left=thin, right=thin, top=thin, bottom=thin)
    ctr = Alignment(horizontal="center", vertical="center")
    cols = out["scen"]
    width = len(cols) + 2                                # 월 + 시나리오 + 평년
    for b, key in enumerate(("headline", "core")):
        o = out[key]
        c0 = 1 + b * (width + 1)
        ws.cell(1, c0, o["label"]).font = Font(bold=True, size=12)
        ws.cell(2, c0, f"실적 {o['last']}까지 · 생성 {out['built']}").font = Font(size=9, color="777777")
        ws.cell(3, c0, "mom")
        for j, c in enumerate(cols, start=1):
            ws.cell(3, c0 + j, float(c) / 100).number_format = "0.00%"
        ws.cell(3, c0 + len(cols) + 1, "평년")
        for j in range(width):
            x = ws.cell(3, c0 + j)
            x.fill, x.font, x.border, x.alignment = hdr, Font(bold=True), box, ctr
        for i, r in enumerate(o["rows"]):
            rr = 4 + i
            ws.cell(rr, c0, _mlabel(r["month"], i == 0))
            for j, c in enumerate(cols + ["평년"], start=1):
                v = r.get(c)
                x = ws.cell(rr, c0 + j, None if v is None else v / 100)
                x.number_format = "0.00%"
            for j in range(width):
                x = ws.cell(rr, c0 + j)
                x.border, x.alignment = box, ctr
                if r["month"] == o["last"]:
                    x.fill = yel
        ws.column_dimensions[ws.cell(3, c0).column_letter].width = 9
        for j in range(1, width):
            ws.column_dimensions[ws.cell(3, c0 + j).column_letter].width = 8.5
    ws.freeze_panes = "A4"
    wb.save(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scen", default=",".join(str(m) for m in SCEN))
    a = ap.parse_args()
    out = build(tuple(float(x) for x in a.scen.split(",")))
    for key in ("headline", "core"):
        o = out[key]
        print(f"\n== {o['label']} · 실적 {o['last']} 까지 ==")
        print("  월       " + "  ".join(f"{c:>6}" for c in out["scen"]) + "    평년")
        for r in o["rows"]:
            mark = "*" if r["month"] == o["last"] else " "
            print(f" {mark}{r['month']}  " + "  ".join(f"{r[c]:6.2f}" for c in out["scen"])
                  + f"  {r['평년']:6.2f}")
    print("\n-> out/scenario_latest.json · scenario_YYYYMM.csv/.xlsx")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
