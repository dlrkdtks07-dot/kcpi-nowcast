#!/usr/bin/env python3
"""가락시장 품목별 도매가 히스토리 수집 -> BOK 품목군 드라이버.

※ 윈도우 호스트에서 실행할 것 (garak.co.kr 아웃바운드 필요).

왜 필요한가
-----------
기존 `cache/garak_hist.csv` 는 60여 품목을 **하나의 합성지수(agri)** 로
눌러놓은 것이다. 그 하나를 곡물·채소·과실·기타농산물 네 품목군에 전부
돌려쓰면, 변동성 4~5%p 짜리 품목군에서 ML 이 노이즈를 학습해 AR 보다
나빠진다 (docs/REPORT.md 3절: 채소 +0.500, 과실 +0.428%p).

이 스크립트는 합성 이전의 **품목별 패널** 을 그대로 저장한다.
`bokml/data.py` 가 `config/garak_map.csv` 를 보고 품목군별 제본스 지수로
묶는다.

출력
----
    cache/garak_items.csv   일별 x 품목명 wide 패널 (원가격)
    config/garak_map.csv    품목명 -> BOK 품목군 매핑 (자동초안 + 수작업)
    out/diag/garak_items_log.csv 품목별 수집 결과

사용법
------
    python tools/fetch_garak_items.py --years 6 --items 80
    # 실행 후 config/garak_map.csv 의 group 열에서 'CHECK' 를 직접 채울 것
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

import pandas as pd
import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
CONFIG = ROOT / "config"
OUT = ROOT / "out" / "diag"

BASE = "http://www.garak.co.kr/homepage/publicdata/dataJsonOpen.do"
DAILY_DATAID, DAILY_ID = "data52", "10875"
HIST_DATAID, HIST_ID = "data53", "10876"

# 가락 품목명 -> BOK Level5/6 품목군 키. 부분일치(앞에서부터 검사).
# 확신이 없는 품목은 매핑하지 않고 'CHECK' 로 남겨 수작업 확인하게 한다.
NAME_RULES: list[tuple[str, str]] = [
    # 곡물 (Level6: 쌀 / 쌀 제외 곡물)
    ("쌀", "grain_rice"), ("찹쌀", "grain_exrice"), ("현미", "grain_exrice"),
    ("보리", "grain_exrice"), ("콩", "grain_exrice"),
    # 채소 (Level6: 배추·토마토·마늘 / 기타 채소)
    ("배추", "veg_top"), ("토마토", "veg_top"), ("마늘", "veg_top"),
    ("상추", "veg_rest"), ("시금치", "veg_rest"), ("양배추", "veg_rest"),
    ("미나리", "veg_rest"), ("깻잎", "veg_rest"), ("부추", "veg_rest"),
    ("무", "veg_rest"), ("열무", "veg_rest"), ("당근", "veg_rest"),
    ("감자", "veg_rest"), ("고구마", "veg_rest"), ("도라지", "veg_rest"),
    ("콩나물", "veg_rest"), ("버섯", "veg_rest"), ("오이", "veg_rest"),
    ("고추", "veg_rest"), ("호박", "veg_rest"), ("가지", "veg_rest"),
    ("대파", "veg_rest"), ("쪽파", "veg_rest"), ("파", "veg_rest"),
    ("양파", "veg_rest"), ("브로콜리", "veg_rest"), ("고사리", "veg_rest"),
    ("파프리카", "veg_rest"),
    # 과실 (Level6: 사과·포도·귤·딸기 / 기타 과실)
    ("사과", "fruit_top"), ("포도", "fruit_top"), ("귤", "fruit_top"),
    ("딸기", "fruit_top"),
    ("배", "fruit_rest"), ("복숭아", "fruit_rest"), ("밤", "fruit_rest"),
    ("단감", "fruit_rest"), ("감", "fruit_rest"), ("오렌지", "fruit_rest"),
    ("참외", "fruit_rest"), ("수박", "fruit_rest"), ("바나나", "fruit_rest"),
    ("키위", "fruit_rest"), ("블루베리", "fruit_rest"),
    ("망고", "fruit_rest"), ("체리", "fruit_rest"),
    ("아보카도", "fruit_rest"), ("파인애플", "fruit_rest"),
    ("자두", "fruit_rest"), ("살구", "fruit_rest"), ("매실", "fruit_rest"),
    # 기타농산물
    ("땅콩", "agri_other"), ("참깨", "agri_other"), ("생강", "agri_other"),
    ("들깨", "agri_other"),
    # 화초·인삼
    ("인삼", "herb"), ("장미", "herb"), ("국화", "herb"), ("백합", "herb"),
    ("난", "herb"),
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
                        return vv
    if not v:
        raise SystemExit(f"{k} 없음. .env 에 넣을 것")
    return v


def classify(name: str) -> str:
    n = str(name).strip()
    for kw, g in NAME_RULES:
        if kw in n:
            return g
    return "CHECK"


def _params(dataid: str, gid: str, **extra) -> dict:
    p = {"id": _env("GARAK_ID") or gid, "passwd": _env("GARAK_PW"),
         "dataid": dataid, "pagesize": "500", "pageidx": "1",
         "portal.templet": "false"}
    p.update(extra)
    return p


def _page(dataid: str, gid: str, **extra) -> list:
    r = requests.get(BASE, params=_params(dataid, gid, **extra), timeout=30)
    try:
        js = r.json()
    except Exception:
        r.encoding = "euc-kr"
        try:
            js = json.loads(r.text)
        except Exception:
            return []                      # 휴장일에는 빈 본문/HTML 이 온다
    if isinstance(js, list):
        return js
    if isinstance(js, dict):
        v = js.get("resultData")
        if isinstance(v, list):
            return v
        for v in js.values():
            if isinstance(v, list):
                return v
    return []


def _rows(dataid: str, gid: str, page_size: int = 500, max_pages: int = 20,
          **extra) -> list:
    out: list = []
    for page in range(1, max_pages + 1):
        rows = _page(dataid, gid, pagesize=str(page_size),
                     pageidx=str(page), **extra)
        if not rows:
            break
        out.extend(rows)
        if len(rows) < page_size:
            break
    return out


def catalog(max_items: int) -> pd.DataFrame:
    """data52 로 (품목코드, 품목명, 등급, 단위) 목록을 얻는다."""
    base = pd.Timestamp.today().normalize()
    for back in range(1, 11):                 # 휴장일을 피해 최대 10일 소급
        d0 = base - pd.Timedelta(days=back)
        rows = _rows(DAILY_DATAID, DAILY_ID,
                     p_ymd=d0.strftime("%Y%m%d"),
                     p_jymd=(d0 - pd.Timedelta(days=1)).strftime("%Y%m%d"),
                     p_jjymd=(d0 - pd.DateOffset(years=1)).strftime("%Y%m%d"),
                     d_cd="2", p_pos_gubun="1", pum_nm="")
        if not rows:
            continue
        c = pd.DataFrame(rows)
        need = {"PUM_CD", "GRADE_CD", "UNIT_CD", "UNIT_QTY", "AV_P_A"}
        if not need.issubset(c.columns):
            raise SystemExit(f"data52 스키마 불일치: {list(c.columns)[:15]}")
        c["price"] = pd.to_numeric(c["AV_P_A"], errors="coerce")
        c = c[c["price"] > 0]
        if len(c) >= 50:
            print(f"[가락] 품목목록 기준일 {d0:%Y-%m-%d} ({len(c)}건)")
            # 등급 '상'(1) 우선, 품목당 하나만
            c["g"] = pd.to_numeric(c["GRADE_CD"], errors="coerce").fillna(9)
            c["name"] = c.get("PUM_NM_A", c.get("PUM_NM", c["PUM_CD"]))
            return c.sort_values("g").drop_duplicates("PUM_CD").head(max_items)
    raise SystemExit("최근 10일 내 유효 시세일을 못 찾았다")


def parse_hist(rows: list) -> pd.Series:
    """data53 rows -> 일별 가격 Series.

    한 행이 '어떤 월일'에 대해 6개 연도(AVG_0, AVG_P1..P5)의 가격을 담는다.
    """
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.Series(dtype=float)
    have = set(df.columns)
    if "MD" not in have and "YMD" not in have:
        raise RuntimeError(f"data53 스키마 불일치: {sorted(have)[:20]}")
    md = (df["MD"] if "MD" in have else df["YMD"].astype(str).str[-4:])
    md = md.astype(str).str.replace(r"[^0-9]", "", regex=True).str.zfill(4)
    out: dict[pd.Timestamp, float] = {}
    for acol, ycol in [("AVG_0", "YY_0"), ("AVG_P1", "YY_1"),
                       ("AVG_P2", "YY_2"), ("AVG_P3", "YY_3"),
                       ("AVG_P4", "YY_4"), ("AVG_P5", "YY_5")]:
        if acol not in have or ycol not in have:
            continue
        vals = pd.to_numeric(df[acol], errors="coerce")
        yrs = pd.to_numeric(
            df[ycol].astype(str).str.extract(r"(\d{4})")[0], errors="coerce")
        for y, m, v in zip(yrs, md, vals):
            if pd.isna(y) or not (v and v > 0):
                continue
            try:
                out[pd.Timestamp(f"{int(y):04d}-{m[:2]}-{m[2:]}")] = float(v)
            except Exception:
                continue
    return pd.Series(out).sort_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=int, default=80)
    ap.add_argument("--years", type=int, default=6)
    a = ap.parse_args()
    CACHE.mkdir(exist_ok=True); CONFIG.mkdir(exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)

    cat = catalog(a.items)
    ref = pd.Timestamp.today().year
    series, log = {}, []
    for _, r in cat.iterrows():
        name = str(r["name"]).strip()
        try:
            s = pd.Series(dtype=float)
            for y in range(ref - a.years + 1, ref + 1):
                rows = _rows(HIST_DATAID, HIST_ID,
                             p_fymd=f"{y}0101", p_tymd=f"{y}1231",
                             p_pum_cd=str(r["PUM_CD"]).strip(),
                             p_unit_qty=str(r["UNIT_QTY"]).strip(),
                             p_unit_cd=str(r["UNIT_CD"]).strip(),
                             p_grade=str(r["GRADE_CD"]).strip(),
                             d_cd="2", p_pos_gubun="1")
                s = pd.concat([s, parse_hist(rows)])
            s = s[~s.index.duplicated(keep="last")].sort_index()
            if len(s) > 200:
                col = name if name not in series else f"{name}_{r['PUM_CD']}"
                series[col] = s
                log.append(dict(name=name, pum_cd=r["PUM_CD"], n=len(s),
                                start=str(s.index.min())[:10],
                                group=classify(name), status="OK"))
            else:
                log.append(dict(name=name, pum_cd=r["PUM_CD"], n=len(s),
                                status="TOO_SHORT"))
        except Exception as e:
            log.append(dict(name=name, pum_cd=r["PUM_CD"], status="FAIL",
                            note=repr(e)[:100]))
        time.sleep(0.2)

    if len(series) < 10:
        raise SystemExit(f"확보 품목 {len(series)}개뿐. out/diag/garak_items_log.csv 확인")

    panel = pd.DataFrame(series).sort_index()
    panel.index.name = "date"
    # 증분 수집 시 과거를 날리지 않도록 병합 (fetch_weather 와 동일)
    p_out = CACHE / "garak_items.csv"
    if p_out.exists():
        old = pd.read_csv(p_out)
        c0 = old.columns[0]
        old[c0] = pd.to_datetime(old[c0], errors="coerce")
        old = old.dropna(subset=[c0]).set_index(c0).sort_index()
        merged = old.combine_first(panel)
        merged.update(panel)
        print(f"  기존 {len(old)}행 + 신규 {len(panel)}행 -> {len(merged)}행")
        panel = merged.sort_index()
    panel.index.name = "date"
    panel.to_csv(p_out, encoding="utf-8-sig")
    pd.DataFrame(log).to_csv(OUT / "garak_items_log.csv", index=False,
                             encoding="utf-8-sig")

    mp = pd.DataFrame([dict(garak_name=c, group=classify(c))
                       for c in panel.columns])
    # 기존 수작업 매핑이 있으면 유지하고 신규 품목만 추가한다
    f = CONFIG / "garak_map.csv"
    if f.exists():
        old = pd.read_csv(f)
        keep = old[old["group"] != "CHECK"]
        mp = pd.concat([keep, mp[~mp["garak_name"].isin(keep["garak_name"])]])
    mp.to_csv(f, index=False, encoding="utf-8-sig")

    n_check = int((mp["group"] == "CHECK").sum())
    print(f"\n품목 {panel.shape[1]}개 x {len(panel)}일 -> cache/garak_items.csv")
    print(f"  {panel.index.min():%Y-%m-%d} ~ {panel.index.max():%Y-%m-%d}")
    print(mp["group"].value_counts().to_string())
    if n_check:
        print(f"\n※ 미분류 {n_check}개 — config/garak_map.csv 의 'CHECK' 를 "
              f"직접 채울 것. 채우지 않으면 AGRI_unmapped 로 묶여 들어간다.")


if __name__ == "__main__":
    main()
