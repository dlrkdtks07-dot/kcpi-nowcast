#!/usr/bin/env python3
"""FRED 수집기 — 논문 <참고2> 의 해외·국제원자재 블록.

※ 윈도우 호스트에서 실행할 것 (컨테이너·로컬 VM 모두 api.stlouisfed.org 403).

.env: ``FRED_API_KEY``

무엇을 받나
-----------
논문 <참고2> 79~82(미 CPI·국채), 134(중국), 141(NY Fed GSCPI),
152~157(FAO 식량가격지수) 자리에 들어갈 계열들. FAO 지수는 FRED 에 없어서
**IMF 국제원자재가격(PFOODINDEXM 등)** 으로 대체한다. 품목 단위(옥수수·밀·
대두·설탕·쇠고기·가금육)까지 받으므로 가공식품·축산물 품목군에 직접
붙일 수 있다.

계열 ID 는 FRED 에서 폐지·개명되기도 한다. 실패한 계열은 건너뛰고
``out/diag/fred_log.csv`` 에 남기므로, 로그를 보고 SERIES 를 고치면 된다.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import time
import urllib.parse
import urllib.request

import pandas as pd

import sys as _sys
_sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bokml.collect.kosis_live import ensure_writable  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
OUT = ROOT / "out" / "diag"

# (컬럼명, FRED series_id, tcode, 귀속 품목군(없으면 공용), 설명)
SERIES = [
    # --- 해외 물가·금리 (공용 거시) ---
    ("US_CPI",      "CPIAUCSL",      5, "", "미국 소비자물가"),
    ("US_CoreCPI",  "CPILFESL",      5, "", "미국 근원 소비자물가"),
    ("US_PPI",      "PPIACO",        5, "", "미국 생산자물가"),
    ("US_GS10",     "DGS10",         2, "", "미국 국채 10년"),
    ("US_GS1",      "DGS1",          2, "", "미국 국채 1년"),
    ("US_DXY",      "DTWEXBGS",      5, "", "달러지수(광의 명목)"),
    ("FX_KRWUSD",   "DEXKOUS",       5, "", "원/달러 (일별)"),
    # CHNCPIALLMINMEI 는 2025-04 에서 갱신이 멈췄다(실측). OECD MEI 계열이
    # 단종된 것으로 보인다. 대체 후보를 넣어두고 둘 다 시도한다.
    ("CN_CPI",      "CHNCPIALLMINMEI", 5, "", "중국 소비자물가 (갱신중단 확인)"),
    ("CN_CPI_alt",  "CPALTT01CNM659N", 5, "", "중국 소비자물가 대체계열"),
    # --- 국제유가 -> 석유류 품목군 전용 ---
    ("OILW_brent",  "DCOILBRENTEU",  5, "gasoline,diesel,oil_other", "브렌트 현물"),
    ("OILW_wti",    "DCOILWTICO",    5, "gasoline,diesel,oil_other", "WTI 현물"),
    # --- 국제식량 (FAO 대용) -> 가공식품·축산물 전용 ---
    ("FOOD_all",    "PFOODINDEXM",   5, "proc_noncore,proc_core", "IMF 식량가격지수"),
    # PCEREALINDEXM(IMF 곡물지수)은 폐지돼 400 을 준다(실측). 쌀 현물로 대체 —
    # 우리 곡물 품목군은 쌀 가중치가 압도적이라 오히려 대응이 낫다.
    ("FOOD_rice",   "PRICENPQUSDM",  5, "proc_noncore,grain,grain_rice",
     "태국산 쌀 현물 (곡물 품목군 대응)"),
    ("FOOD_maize",  "PMAIZMTUSDM",   5, "proc_noncore,livestock", "옥수수(사료 원가)"),
    ("FOOD_wheat",  "PWHEAMTUSDM",   5, "proc_noncore,grain_exrice", "밀"),
    ("FOOD_soy",    "PSOYBUSDM",     5, "proc_noncore,livestock", "대두"),
    ("FOOD_sugar",  "PSUGAISAUSDM",  5, "proc_noncore", "설탕"),
    ("FOOD_beef",   "PBEEFUSDM",     5, "livestock", "쇠고기"),
    ("FOOD_poultry", "PPOULTUSDM",   5, "livestock", "가금육"),
    ("FOOD_fish",   "PSALMUSDM",     5, "fish", "연어(수산물 대용)"),
    # --- 원자재 총지수 -> 기타공업제품 ---
    ("COMM_all",    "PALLFNFINDEXM", 5, "indust_other", "IMF 전체 원자재"),
    ("COMM_metal",  "PMETAINDEXM",   5, "indust_other,durable_exveh", "IMF 금속"),
]

BASE = "https://api.stlouisfed.org/fred/series/observations"


def _env(k: str) -> str:
    v = os.environ.get(k)
    if not v:
        f = ROOT / ".env"
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                if "=" in line and not line.strip().startswith("#"):
                    kk, vv = line.strip().split("=", 1)
                    if kk.strip() == k and vv.strip():
                        v = vv.strip()
    if not v:
        raise SystemExit(f"{k} 없음. .env 에 넣을 것")
    return v


def fetch_one(sid: str, key: str, start: str) -> pd.Series:
    q = urllib.parse.urlencode({"series_id": sid, "api_key": key,
                                "file_type": "json",
                                "observation_start": start})
    req = urllib.request.Request(f"{BASE}?{q}",
                                 headers={"User-Agent": "kcpi-bok-ml/1.0"})
    with urllib.request.urlopen(req, timeout=40) as r:
        js = json.loads(r.read().decode("utf-8"))
    obs = js.get("observations", [])
    s = pd.Series({pd.Timestamp(o["date"]): float(o["value"])
                   for o in obs if o.get("value") not in (None, "", ".")})
    return s.sort_index()


def merge_cache(path: pathlib.Path, new: pd.DataFrame) -> pd.DataFrame:
    """기존 캐시와 병합해서 저장한다.

    **덮어쓰면 안 된다.** `--start` 를 최근으로 줘서 증분만 받는 게 정상
    운용인데, 그대로 저장하면 과거가 통째로 날아간다. 실제로 21년치
    기상자료를 한 번 날렸다. 겹치는 구간은 새 값을 쓰고, 나머지는 남긴다.
    """
    new = new.sort_index()
    if path.exists():
        old = pd.read_csv(path)
        c0 = old.columns[0]
        old[c0] = pd.to_datetime(old[c0], errors="coerce")
        old = old.dropna(subset=[c0]).set_index(c0).sort_index()
        keep_cols = [c for c in old.columns if c in new.columns]
        if keep_cols:                       # 열 구성이 바뀌면 병합하지 않는다
            merged = old.combine_first(new)
            merged.update(new)              # 겹치는 구간은 새 값 우선
            n_added = len(merged) - len(old)
            print(f"  기존 {len(old)}행 + 신규 {len(new)}행 -> {len(merged)}행 "
                  f"(+{n_added})")
            new = merged.sort_index()
        else:
            print(f"  [주의] 열 구성이 달라 병합하지 않았다. "
                  f"기존 파일은 {path.with_suffix('.bak.csv').name} 로 백업.")
            path.replace(path.with_suffix(".bak.csv"))
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2004-01-01")
    a = ap.parse_args()
    CACHE.mkdir(exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    key = _env("FRED_API_KEY")

    cols, log = {}, []
    for name, sid, tcode, groups, desc in SERIES:
        try:
            s = fetch_one(sid, key, a.start)
            if s.empty:
                log.append(dict(var=name, series=sid, status="EMPTY", desc=desc))
                print(f"  {name:14s} 비어있음")
                continue
            # 일별 계열은 월평균으로. 월별은 그대로.
            if len(s) > 400 and (s.index.to_series().diff().dt.days.median() or 30) < 20:
                s = s.groupby(pd.Grouper(freq="MS")).mean()
            else:
                s.index = s.index.to_period("M").to_timestamp()
                s = s.groupby(level=0).last()
            cols[name] = s
            log.append(dict(var=name, series=sid, status="OK", n=len(s),
                            start=f"{s.index.min():%Y-%m}", tcode=tcode,
                            groups=groups, desc=desc))
            print(f"  {name:14s} {len(s):4d}개월 {s.index.min():%Y-%m}~{s.index.max():%Y-%m}  {desc}")
        except Exception as e:
            log.append(dict(var=name, series=sid, status="FAIL",
                            note=repr(e)[:140], desc=desc))
            print(f"  {name:14s} 실패 {repr(e)[:90]}")
        time.sleep(0.15)

    pd.DataFrame(log).to_csv(OUT / "fred_log.csv", index=False,
                             encoding="utf-8-sig")
    if not cols:
        raise SystemExit("수집 결과 없음. out/diag/fred_log.csv 확인 (키/계열 ID)")
    F = pd.DataFrame(cols).sort_index()
    F.index.name = "month"
    F = merge_cache(CACHE / "macro_fred.csv", F)
    F.index.name = "month"
    ensure_writable(CACHE / "macro_fred.csv")
    F.to_csv(CACHE / "macro_fred.csv", encoding="utf-8-sig")
    ok = sum(1 for r in log if r["status"] == "OK")
    print(f"\n{ok}/{len(SERIES)} 계열 · {len(F)}개월 -> cache/macro_fred.csv")
    print(f"  {F.index.min():%Y-%m} ~ {F.index.max():%Y-%m}")
    print("실패 계열은 out/diag/fred_log.csv 를 보고 SERIES 의 series_id 를 고칠 것.")


if __name__ == "__main__":
    main()
