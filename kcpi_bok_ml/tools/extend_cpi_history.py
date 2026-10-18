#!/usr/bin/env python3
"""CPI 품목지수 시계열을 2005-01 까지 확장 (기저 체인연결).

※ 윈도우 호스트에서 실행할 것 (KOSIS API 접근 필요).

문제
----
현재 캐시 `cache/kosis_cpi.csv` 는 2020년 기준 지수로 2015-01 부터만 있다.
논문은 2005-01~2024-06 (234개월) 을 쓴다. 머신러닝·트랜스포머 모두
표본 길이가 성능을 좌우하므로 확장이 최우선 과제다.

방법
----
KOSIS 소비자물가지수는 기준연도가 2005 / 2010 / 2015 / 2020 으로 개편돼
왔고, 개편 때마다 품목 신설·폐지·명칭변경이 일어난다. 따라서 단순히
과거 지수를 이어붙일 수 없고 다음 순서를 따른다.

  1) 기준별 통계표를 각각 받는다 (아래 TABLES).
  2) 겹치는 구간(예: 2015-01~2015-12)에서 품목명을 매칭한다.
  3) 매칭된 품목은 겹치는 구간의 평균 비율로 스케일을 맞춰 체인연결한다.
  4) 매칭 실패 품목은 `out/diag/chain_unmatched.csv` 로 빼서 **수작업 확인**한다.
     자동 추정하지 않는다 — 틀린 연결은 조용히 백테스트를 오염시킨다.
  5) 연결 결과는 겹치는 구간 전월비 상관 > 0.99 인지 품목별로 검증하고,
     통과한 품목만 `cache/kosis_cpi_long.csv` 에 쓴다.

품목이 아예 존재하지 않던 과거 구간(예: 2005년의 '전기동력차')은
결측으로 남긴다. 모형은 결측을 그대로 받아 해당 품목군의 유효표본만
줄어든다 — 0 으로 채우면 안 된다.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
OUT = ROOT / "out" / "diag"

# (기준연도, KOSIS tblId, 시작, 끝)
# 구기준 통계표 ID 는 **미확인 추정치** 다. 반드시 먼저
#   python tools/discover.py kosis --query 소비자물가지수
# 로 실제 ID 를 확인하고 아래를 고칠 것. 틀린 ID 는 빈 응답을 준다.
# ⚠ 2026-09-02 확인: 아래 구기준 표 ID 두 개는 **미확인 추정치이고 최소
#   하나는 틀렸다.** `DT_1J22003` 은 구기준표가 아니라 현행
#   "소비자물가지수(2020=100)" 총지수 표다(품목 축이 없다). `DT_1J22042` 는
#   KOSIS 검색 결과에 존재하지 않는다.
#   → 이대로 돌리면 조용히 엉뚱한 값을 체인연결한다.
#   먼저 `python tools/probe_cpi_history.py` 로 실제 표를 확인하고 채울 것.
TABLES = [
    (2020, "DT_1J22112", "201501", None),
    (2015, "DT_1J22042", "201001", "202012"),   # 미확인 — 존재 여부 불명
    (2010, "DT_1J22003", "200501", "201512"),   # 틀림 — 현행 총지수 표
]
NATIONWIDE = "T10"


def _env(k: str) -> str:
    v = os.environ.get(k)
    if not v:
        f = ROOT / ".env"
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                if "=" in line and not line.strip().startswith("#"):
                    kk, vv = line.strip().split("=", 1)
                    if kk == k:
                        return vv
    if not v:
        raise SystemExit(f"{k} 없음")
    return v


def fetch(tbl: str, start: str, end: str | None) -> pd.DataFrame:
    key = _env("KOSIS_KEY")
    q = urllib.parse.urlencode({
        "method": "getList", "apiKey": key, "itmId": "T10 T20 T30",
        "objL1": NATIONWIDE, "objL2": "ALL", "format": "json", "jsonVD": "Y",
        "prdSe": "M", "startPrdDe": start,
        "endPrdDe": end or pd.Timestamp.today().strftime("%Y%m"),
        "orgId": "101", "tblId": tbl})
    url = f"https://kosis.kr/openapi/Param/statisticsParameterData.do?{q}"
    with urllib.request.urlopen(url, timeout=90) as r:
        js = json.loads(r.read().decode("utf-8"))
    df = pd.DataFrame(js)
    df["month"] = pd.to_datetime(df["PRD_DE"], format="%Y%m")
    return df.pivot_table(index="month", columns="C2_NM", values="DT",
                          aggfunc="first").astype(float)


def chain(new: pd.DataFrame, old: pd.DataFrame, min_overlap: int = 6,
          min_corr: float = 0.99) -> tuple[pd.DataFrame, list[dict]]:
    """old 를 new 의 수준에 맞춰 앞쪽으로 이어붙인다."""
    ov = new.index.intersection(old.index)
    report, out = [], new.copy()
    if len(ov) < min_overlap:
        raise SystemExit(f"겹치는 구간 {len(ov)}개월 — 통계표 기간을 확인할 것")
    for c in new.columns:
        if c not in old.columns:
            report.append(dict(item=c, status="UNMATCHED", reason="구명칭 없음"))
            continue
        a, b = new.loc[ov, c], old.loc[ov, c]
        d = pd.concat([a.pct_change(), b.pct_change()], axis=1).dropna()
        corr = float(np.corrcoef(d.iloc[:, 0], d.iloc[:, 1])[0, 1]) \
            if len(d) > 3 and d.std().min() > 0 else np.nan
        if not np.isfinite(corr) or corr < min_corr:
            report.append(dict(item=c, status="REJECT", corr=round(corr, 4)
                               if np.isfinite(corr) else None,
                               reason="겹치는 구간 전월비 불일치"))
            continue
        scale = float((a / b).mean())
        past = old.loc[old.index < new.index.min(), c] * scale
        out[c] = pd.concat([past, new[c]]).sort_index()
        report.append(dict(item=c, status="OK", corr=round(corr, 4),
                           scale=round(scale, 4), added=int(past.notna().sum())))
    return out.sort_index(), report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-corr", type=float, default=0.99)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    frames = [fetch(t, s, e) for _, t, s, e in TABLES]
    cur, reports = frames[0], []
    for prev in frames[1:]:
        cur, rep = chain(cur, prev, min_corr=a.min_corr)
        reports += rep
    rep = pd.DataFrame(reports)
    rep.to_csv(OUT / "chain_report.csv", index=False, encoding="utf-8-sig")
    rep[rep.status != "OK"].to_csv(OUT / "chain_unmatched.csv", index=False,
                                   encoding="utf-8-sig")
    cur.to_csv(CACHE / "kosis_cpi_long.csv", encoding="utf-8-sig")
    print(rep["status"].value_counts().to_string())
    print(f"\n연결 결과: {cur.index.min():%Y-%m} ~ {cur.index.max():%Y-%m} "
          f"({len(cur)}개월, {cur.shape[1]}개 계열)")
    print("REJECT/UNMATCHED 품목은 out/diag/chain_unmatched.csv 에서 수작업 확인할 것.")
    print("검증 통과 후 bokml/data.py 의 load_cpi() 가 이 파일을 읽도록 바꾼다.")


if __name__ == "__main__":
    main()
