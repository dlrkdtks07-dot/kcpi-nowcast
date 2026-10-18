#!/usr/bin/env python3
"""KOSIS / ECOS 통계표·항목코드 탐색기 — 코드를 손으로 찾지 않게 해준다.

※ 윈도우 호스트에서 실행할 것 (kosis.kr / ecos.bok.or.kr 아웃바운드 필요).
   컨테이너와 로컬 리눅스 VM 은 두 도메인 모두 403 으로 막혀 있다.

배경
----
`fetch_macro.py` 와 `extend_cpi_history.py` 에 적어둔 통계표 ID 중 일부는
**미확인 추정치** 다. ECOS 는 통계표 개편 때 항목코드가 바뀌고, KOSIS 는
통계표 ID 자체가 바뀐다. 추측으로 채우면 조용히 빈 데이터를 받는다.
이 스크립트로 실제 코드를 확인한 뒤 SPEC 에 반영한다.

사용법
------
  python tools/discover.py kosis --query 전세가격지수
  python tools/discover.py kosis --query 서비스업생산
  python tools/discover.py kosis --query 소비자물가          # 구기준 CPI 표 찾기
  python tools/discover.py ecos  --table 404Y014            # 항목코드 목록
  python tools/discover.py ecos  --list                     # 전체 통계표 목록
  python tools/discover.py plan                             # 필요한 표 한번에 조회

결과는 out/diag/discover_*.csv 로 저장된다. 그 파일을 넘겨주면 SPEC 을 채운다.

**읽을 때 주의**: ITEM_CODE 는 앞자리 0 이 의미 있는 문자열이다
(환율 '0000001'). `pd.read_csv(f)` 로 읽으면 정수 1 로 파싱돼 0 이
날아간다. 반드시 `pd.read_csv(f, dtype=str)` 로 읽을 것.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import urllib.parse
import urllib.request

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "diag"

# 지금 프레임워크에 없어서 아쉬운 순서대로. 가중치는 5단계 기준.
PLAN = [
    ("서비스업생산지수", "kosis", "외식제외 개인서비스 202.6 + 외식 138.0 = 34.5%"),
    ("주택전세가격지수", "kosis", "전세 54.2"),
    ("주택월세가격지수", "kosis", "월세 44.9"),
    ("소비자물가지수", "kosis", "2005~ 표본확장용 구기준 통계표 확인"),
    ("산업생산지수", "kosis", "수요압력 (참고2 1~22)"),
    ("경제활동인구", "kosis", "실업률·취업자 (참고2 23~30)"),
    ("소매판매액지수", "kosis", "참고2 137"),
    ("경기종합지수", "kosis", "참고2 83~84"),
]
ECOS_TABLES = [
    ("404Y014", "생산자물가지수 (기타공업제품 70.7, 비근원가공식품 67.8, 축산물 26.0)"),
    ("404Y015", "생산자물가지수(특수분류) — 국내공급물가 아님. 2026-09-02 확인"),
    ("401Y015", "수입물가지수 (석유류·가공식품 상류)"),
    ("401Y014", "수출물가지수 — 2026-09-02 시점 데이터 없음(폐지). 후속표 확인 필요"),
    ("731Y001", "환율 (참고2 57~63)"),
    ("721Y001", "시장금리"),
    ("101Y004", "통화량 M2"),
    ("512Y014", "기업경기실사지수"),
    ("511Y002", "기대인플레이션율"),
    ("902Y002", "국제 주요국 주가지수 — 유가 아님. 2026-09-02 확인"),
]


def _env(k: str) -> str:
    v = os.environ.get(k)
    if not v:
        f = ROOT / ".env"
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                if "=" in line and not line.strip().startswith("#"):
                    kk, vv = line.strip().split("=", 1)
                    if kk == k:
                        v = vv.strip()
    if not v:
        raise SystemExit(f"{k} 없음. .env 에 넣을 것")
    return v


def _get(url: str, timeout: int = 40):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def kosis_search(query: str) -> pd.DataFrame:
    """KOSIS 통계표 검색.

    2026-09-02 수정. 원래 `statisticsList.do` 에 `searchNm` 을 붙여 불렀는데,
    그 API 는 **통계목록(주제 트리) 조회용** 이라 `parentListId` 가 비면
    검색어를 무시하고 최상위 주제 30개(인구·사회일반·범죄…)를 그대로
    돌려준다. 질의 8개가 전부 같은 목록을 뱉는 걸 보고 알았다.
    통계표를 이름으로 찾는 건 `statisticsSearch.do` 다.
    """
    q = urllib.parse.urlencode({
        "method": "getList", "apiKey": _env("KOSIS_KEY"),
        "searchNm": query, "format": "json", "jsonVD": "Y"})
    try:
        js = _get(f"https://kosis.kr/openapi/statisticsSearch.do?{q}")
    except Exception as e:
        raise SystemExit(f"KOSIS 조회 실패: {e}\n"
                         "  이 스크립트는 윈도우 호스트에서 실행해야 한다.")
    if isinstance(js, dict):          # {"err":..,"errMsg":..}
        raise SystemExit(f"KOSIS 응답 오류: {js}")
    df = pd.DataFrame(js)
    # 주제 트리가 돌아왔으면(LIST_ID/LIST_NM 만 있음) 즉시 실패시킨다.
    # 조용히 쓸모없는 CSV 를 남기는 게 이 사고의 원인이었다.
    if "TBL_ID" not in df.columns:
        raise SystemExit(
            f"'{query}' 검색이 통계표를 주지 않았다 (열: {list(df.columns)[:6]}).\n"
            "  statisticsSearch.do 응답 형식이 바뀌었을 수 있다.")
    keep = [c for c in ["ORG_ID", "TBL_ID", "TBL_NM", "STAT_NM", "ORG_NM",
                        "PRD_SE", "PRD_DE_STRT", "PRD_DE_END"] if c in df.columns]
    return df[keep] if keep else df


def ecos_items(table: str) -> pd.DataFrame:
    """ECOS 통계세부항목목록 — 항목코드(ITEM_CODE)를 확인한다."""
    key = _env("ECOS_KEY")
    url = f"https://ecos.bok.or.kr/api/StatisticItemList/{key}/json/kr/1/1000/{table}"
    try:
        js = _get(url)
    except Exception as e:
        raise SystemExit(f"ECOS 조회 실패: {e}\n"
                         "  이 스크립트는 윈도우 호스트에서 실행해야 한다.")
    rows = js.get("StatisticItemList", {}).get("row", [])
    if not rows:
        return pd.DataFrame([{"note": str(js)[:300]}])
    df = pd.DataFrame(rows)
    keep = [c for c in ["STAT_CODE", "STAT_NAME", "GRP_CODE", "ITEM_CODE",
                        "ITEM_NAME", "CYCLE", "START_TIME", "END_TIME",
                        "UNIT_NAME"] if c in df.columns]
    return df[keep] if keep else df


def ecos_tables() -> pd.DataFrame:
    key = _env("ECOS_KEY")
    js = _get(f"https://ecos.bok.or.kr/api/StatisticTableList/{key}/json/kr/1/1000")
    rows = js.get("StatisticTableList", {}).get("row", [])
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="src", required=True)
    k = sub.add_parser("kosis"); k.add_argument("--query", required=True)
    e = sub.add_parser("ecos")
    e.add_argument("--table"); e.add_argument("--list", action="store_true")
    sub.add_parser("plan")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if a.src == "kosis":
        df = kosis_search(a.query)
        print(df.head(30).to_string(index=False))
        f = OUT / f"discover_kosis_{a.query}.csv"
        df.to_csv(f, index=False, encoding="utf-8-sig"); print(f"\n저장: {f}")
    elif a.src == "ecos":
        if a.list:
            df = ecos_tables()
        else:
            if not a.table:
                raise SystemExit("--table 또는 --list 를 줄 것")
            df = ecos_items(a.table)
        print(df.head(60).to_string(index=False))
        f = OUT / f"discover_ecos_{a.table or 'tables'}.csv"
        df.to_csv(f, index=False, encoding="utf-8-sig"); print(f"\n저장: {f}")
    else:
        frames = []
        for q, src, why in PLAN:
            print(f"\n### KOSIS: {q}  — {why}")
            try:
                df = kosis_search(q)
                print(df.head(8).to_string(index=False))
                df.insert(0, "질의", q); frames.append(df)
            except SystemExit as ex:
                print(f"  실패: {ex}")
        for tbl, why in ECOS_TABLES:
            print(f"\n### ECOS {tbl} — {why}")
            try:
                df = ecos_items(tbl)
                print(df.head(12).to_string(index=False))
                df.to_csv(OUT / f"discover_ecos_{tbl}.csv", index=False,
                          encoding="utf-8-sig")
            except SystemExit as ex:
                print(f"  실패: {ex}")
        if frames:
            pd.concat(frames).to_csv(OUT / "discover_kosis_plan.csv",
                                     index=False, encoding="utf-8-sig")
        print(f"\n전부 out/diag/discover_*.csv 에 저장했다. "
              f"이 파일들을 넘겨주면 SPEC 을 채운다.")


if __name__ == "__main__":
    main()
