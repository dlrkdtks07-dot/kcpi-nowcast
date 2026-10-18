#!/usr/bin/env python3
"""CPI 과거 확장 가능성 진단 — 추측 없이 실제 응답으로 확인한다.

    python tools/probe_cpi_history.py

무엇을 보는가
------------
1. 현행 표 `DT_1J22112` 를 2005-01 부터 요청하면 실제로 몇 년치가 오는가.
   현재 캐시가 2015-01 부터인 것은 `fetch_cpi_items(start="201501")` 의
   기본값 때문일 수도 있고, 표 자체가 2015 부터일 수도 있다. 둘은 전혀
   다른 문제라 먼저 갈라야 한다.
2. 구기준(2015=100 / 2010=100) 품목별 표가 아직 KOSIS 에 있는가.
   `extend_cpi_history.py` 의 TABLES 는 미확인 추정치이고, 그 중
   `DT_1J22003` 은 실제로 현행 총지수 표라 잘못 적혀 있다.

결과는 out/diag/probe_cpi_history.csv 로도 남는다.
"""
from __future__ import annotations

import pathlib
import sys
import urllib.parse

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "out" / "diag"

from bokml.collect.kosis_live import _env, _get, ensure_writable  # noqa: E402

KOSIS = "https://kosis.kr/openapi/Param/statisticsParameterData.do"
SEARCH = "https://kosis.kr/openapi/statisticsSearch.do"


def probe_table(key: str, tbl: str, start: str, end: str) -> dict:
    """한 통계표를 특정 기간으로 요청해 실제 응답 범위를 확인한다."""
    q = urllib.parse.urlencode({
        "method": "getList", "apiKey": key, "itmId": "ALL",
        "objL1": "T10", "objL2": "ALL", "format": "json", "jsonVD": "Y",
        "prdSe": "M", "startPrdDe": start, "endPrdDe": end,
        "orgId": "101", "tblId": tbl})
    try:
        js = _get(f"{KOSIS}?{q}", {}).json()
    except Exception as e:                                  # noqa: BLE001
        return dict(표=tbl, 요청=f"{start}~{end}", 결과=f"실패 {str(e)[:60]}")
    if isinstance(js, dict):
        return dict(표=tbl, 요청=f"{start}~{end}",
                    결과=f"오류 {js.get('err','')}: {str(js.get('errMsg',''))[:60]}")
    if not js:
        return dict(표=tbl, 요청=f"{start}~{end}", 결과="빈 응답")
    d = pd.DataFrame(js)
    prd = pd.to_datetime(d["PRD_DE"], format="%Y%m", errors="coerce").dropna()
    n_item = d["C2_NM"].nunique() if "C2_NM" in d else 0
    return dict(표=tbl, 요청=f"{start}~{end}",
                결과=f"{prd.min():%Y-%m}~{prd.max():%Y-%m}",
                개월=prd.dt.to_period("M").nunique(), 품목수=n_item)


def search(term: str) -> pd.DataFrame:
    q = urllib.parse.urlencode({"method": "getList", "apiKey": _env("KOSIS_KEY"),
                                "searchNm": term, "format": "json", "jsonVD": "Y"})
    try:
        js = _get(f"{SEARCH}?{q}", {}).json()
    except Exception:                                       # noqa: BLE001
        return pd.DataFrame()
    if isinstance(js, dict) or not js:
        return pd.DataFrame()
    d = pd.DataFrame(js)
    keep = [c for c in ("ORG_ID", "TBL_ID", "TBL_NM") if c in d.columns]
    return d[keep] if keep else pd.DataFrame()


def main() -> int:
    key = _env("KOSIS_KEY")
    if not key:
        raise SystemExit("KOSIS_KEY 없음 (.env)")
    rows = []

    print("== 1. 현행 표를 과거까지 요청하면? ==")
    for start, end in (("200501", "200512"), ("201001", "201012"),
                       ("201401", "201412"), ("201501", "201512")):
        r = probe_table(key, "DT_1J22112", start, end)
        rows.append(r)
        print(f"  {r['요청']}  ->  {r['결과']}"
              + (f"  ({r.get('품목수')}품목)" if r.get("품목수") else ""))

    print("\n== 2. 구기준 품목별 표 검색 ==")
    for term in ("품목별 소비자물가지수", "소비자물가지수 2015",
                 "소비자물가지수 2010", "품목성질별 소비자물가지수"):
        d = search(term)
        print(f"\n  [{term}] {len(d)}건")
        if len(d):
            for _, r in d.head(8).iterrows():
                print(f"    {r.get('TBL_ID',''):<16} {r.get('TBL_NM','')}")

    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "probe_cpi_history.csv"
    ensure_writable(f)
    pd.DataFrame(rows).to_csv(f, index=False, encoding="utf-8-sig")
    print(f"\n-> {f}")
    print("\n1번에서 2005~2014 가 나오면 확장은 start 만 바꾸면 끝난다.")
    print("빈 응답이면 2번 목록에서 구기준 표를 찾아 체인연결해야 한다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
