#!/usr/bin/env python3
"""드라이버 매핑·기간 점검 (2026-10-06). 백테스트가 아니라 '무엇이 붙었나' 확인용.

    python tools/kamis_coverage.py          # 요약
    python tools/kamis_coverage.py --all    # 매칭된 KAMIS 품목 전부

1) KAMIS 부류별 품목(item_name / kind_name)이 어느 CPI 품목에 붙었는지, 안 붙은 품목
2) 엔진이 쓰는 일별 드라이버 열별 시작·마지막 날짜와 월 수 (36개월 미만이면 SAR 로 돈다)
-> out/diag/kamis_coverage.csv
"""
from __future__ import annotations

import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bokml.routed import data as rd  # noqa: E402


def main() -> int:
    show_all = "--all" in sys.argv
    f = rd.CACHE / "kamis_retail.csv"
    if f.exists():
        df = pd.read_csv(f, dtype=str, encoding="utf-8")
        df["item_name"] = df["item_name"].astype(str).str.strip()
        df["kind_name"] = df["kind_name"].astype(str).str.strip()
        u = (df.groupby(["cat", "item_name", "kind_name"])
               .agg(first=("date", "min"), last=("date", "max"), n=("date", "size"))
               .reset_index())
        u["cpi"] = ""
        for sub, mp in rd.KAMIS_MAP.items():
            for cpi, cands in mp.items():
                m = u["item_name"].map(lambda n: rd._kamis_match(n, cands))
                u.loc[m & (u["cpi"] == ""), "cpi"] = f"{sub}:{cpi}"
        for sub, mp in rd.KAMIS_MAP_RE.items():
            for cpi, spec in mp.items():
                m = rd._kamis_re_hit(u, spec)
                u.loc[m & (u["cpi"] == ""), "cpi"] = f"{sub}:{cpi}"
        print("== KAMIS 부류별 매칭 ==")
        for cat, g in u.groupby("cat"):
            hit = g[g["cpi"] != ""]
            miss = g[g["cpi"] == ""]
            print(f"\n[{cat}] 품목·품종 {len(g)}개 중 매칭 {len(hit)}  기간 {g['first'].min()}~{g['last'].max()}")
            if show_all and len(hit):
                for r in hit.itertuples():
                    print(f"   + {r.item_name} / {r.kind_name}  -> {r.cpi}  ({r.first}~{r.last})")
            else:
                print("   CPI 품목:", ", ".join(sorted(set(hit["cpi"]))) or "-")
            if len(miss):
                print("   미매칭 :", ", ".join(sorted(set(miss["item_name"]))))
        (ROOT / "out" / "diag").mkdir(parents=True, exist_ok=True)
        u.to_csv(ROOT / "out" / "diag" / "kamis_coverage.csv", index=False, encoding="utf-8-sig")
    else:
        print("cache/kamis_retail.csv 없음")

    print("\n== 일별 드라이버 기간 (36개월 미만이면 그 칸은 SAR 로 돈다) ==")
    daily = rd.load_daily(refresh_recent_agri=False)
    for c in daily.columns:
        s = daily[c].dropna()
        if s.empty:
            continue
        mon = s.index.to_period("M").nunique()
        flag = "" if mon >= 37 else "  <- 히스토리 부족"
        print(f"   {c:18s} {s.index.min():%Y-%m-%d} ~ {s.index.max():%Y-%m-%d}  {mon:4d}개월{flag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
