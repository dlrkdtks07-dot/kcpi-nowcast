#!/usr/bin/env python3
"""논문 <참고2> 설명변수 수집기 (ECOS / KOSIS).

※ 반드시 윈도우 호스트에서 실행할 것.
   Cowork 컨테이너와 로컬 리눅스 VM 은 ecos.bok.or.kr / kosis.kr 로의
   아웃바운드가 막혀 있어(403 Tunnel) 여기서는 실행되지 않는다.
   기존 kcpi_nowcast_python_v3 의 run_daily.bat 과 같은 환경에서 돌린다.

사용법
------
    # 1) 먼저 실제 코드를 확인한다 (통계표·항목코드는 개편 때 바뀐다)
    python tools/discover.py plan
    # 2) 확인된 코드를 아래 ECOS_SPECS / KOSIS_SPECS 에 반영한 뒤
    python tools/fetch_macro.py --start 200501 --end 202607

출력
----
    cache/macro_ecos.csv   월별 wide 테이블
    cache/macro_kosis.csv
    out/diag/fetch_macro_log.csv  변수별 성공/실패·관측시작월

주의
----
통계표코드와 항목코드는 확정 전 반드시 ``--probe`` 로 1건씩 응답을
확인할 것. ECOS 는 통계표 개편 시 코드가 바뀐다.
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

# (키, 통계표코드, 주기, 항목1, 항목2, 항목3, tcode, 설명)
# 항목코드는 ECOS 통계표별로 다르다. 미확인 항목은 ITEM_TBD 로 두고
# --probe 로 코드를 확인한 뒤 채운다.
ITEM_TBD = "?"
ECOS_SPECS = [
    # ================================================================
    # 2026-09-02 `discover.py plan` 실측으로 전면 교체.
    # 이전 SPEC 은 다음이 틀려 있었다 (그대로 돌렸으면 조용히 오염됐다):
    #   902Y002 "두바이 유가"  -> 실제는 **국제 주요국 주가지수**
    #   404Y015 "국내공급물가" -> 실제는 생산자물가지수(특수분류)
    #   401Y014 "수출물가"     -> 해당하는 데이터가 없습니다 (폐지)
    #   731Y001 환율 항목코드  -> "0000001" 이 아니라 "1". 게다가 월별 항목이
    #                            0개라 일별로만 받을 수 있다.
    #                            -> tools/fetch_daily.py 로 이관했다.
    #
    # 명명 규칙: MAC_* 는 전 품목군 공용, PPI_*/IPI_* 는 품목군 전용
    # (bokml/drivers.py 의 EXCLUSIVE_PREFIXES 참조).
    # ================================================================

    # --- 생산자물가(기본분류) 404Y014 — 논문에서 가장 많이 선택된 변수군 ---
    ("MAC_ppi",     "404Y014", "M", "*AA",      "", "", 5, "생산자물가 총지수"),
    ("PPI_agri",    "404Y014", "M", "1011AA",   "", "", 5, "PPI 농산물"),
    ("PPI_live",    "404Y014", "M", "1012AA",   "", "", 5, "PPI 축산물"),
    ("PPI_fish",    "404Y014", "M", "1014AA",   "", "", 5, "PPI 수산물"),
    ("PPI_food",    "404Y014", "M", "301AA",    "", "", 5, "PPI 음식료품"),
    ("PPI_petro",   "404Y014", "M", "3041AA",   "", "", 5, "PPI 석탄및석유제품"),
    ("PPI_chem",    "404Y014", "M", "305AA",    "", "", 5, "PPI 화학제품"),
    ("PPI_metal",   "404Y014", "M", "307AA",    "", "", 5, "PPI 1차금속제품"),

    # --- 수입물가(기본분류) 401Y015 — 석유류·가공식품의 상류 가격 ---
    ("MAC_ipi",     "401Y015", "M", "*AA",      "", "", 5, "수입물가 총지수"),
    ("IPI_crude",   "401Y015", "M", "201121AA", "", "", 5, "수입 원유"),
    ("IPI_agri",    "401Y015", "M", "101AA",    "", "", 5, "수입 농림수산품"),
    ("IPI_grain",   "401Y015", "M", "10111AA",  "", "", 5, "수입 곡물및식량작물"),
    ("IPI_meat",    "401Y015", "M", "10121AA",  "", "", 5, "수입 낙농및육류"),
    ("IPI_manu",    "401Y015", "M", "3AA",      "", "", 5, "수입 공산품"),

    # --- 기대인플레이션 (참고2 77번) ---
    # 항목코드는 FME 가 아니라 FMFA 다 (실측). FMFD 는 2012 년에 끝난 계열.
    ("MAC_expinf",  "511Y002", "M", "FMFA",     "", "", 2,
     "물가수준전망(1년후) CSI"),

    # --- 주가 (참고2 75~76, 85번) ---
    # 902Y002 는 유가가 아니라 국제 주요국 주가지수다. 한국(KOR)만 쓴다.
    # 국제유가는 FRED 의 OILW_brent / OILW_wti 로 이미 확보돼 있다.
    ("MAC_kospi",   "902Y002", "M", "KOR",      "", "", 5, "한국 주가지수"),

    # --- 기업경기 (참고2 34~38번) ---
    # 512Y014 는 2단계 코드다: Group1=업종, Group2=항목.
    ("MAC_bsi",     "512Y014", "M", "99988", "BA", "", 1,
     "전산업 업황전망 BSI"),

    # ----------------------------------------------------------------
    # 미확보 — discover 로 통계표를 아직 못 찾았다. 추정해서 넣지 말 것.
    #   국내공급물가(원재료/중간재/최종재)  참고2 64~67
    #   수출물가                            401Y014 폐지, 후속 표 확인 필요
    #   서비스 PPI                          persvc_exdin(202.6)·dining(138.0)
    #   본원통화 / 기준금리                  102Y004 / 722Y001 미조회
    #   통화량 M2                           101Y004 는 2004-09 종료(폐기).
    #                                       후속 통계표 확인 필요
    # 시장금리(721Y001)는 cache/rates.csv 에 일별로 이미 있어 넣지 않는다.
    # 미국 CPI 는 FRED US_CPI 와 중복이라 넣지 않는다.
    # ----------------------------------------------------------------
]

# 통계표 ID 는 개편 때 바뀐다. **추측으로 쓰지 말 것** —
# `python tools/discover.py plan` 으로 실제 ID 를 확인한 뒤 채운다.
# 아래 값은 미확인 추정치이므로 확인 전까지는 빈 응답을 받을 수 있다.
KOSIS_SPECS = [
    # (키, orgId, tblId, tcode, 설명, keep)
    # keep = {"C1": [...], "C2": [...], "ITM": [...]} — 그 축에서 남길 값.
    #        None 이면 그 축 전체. `--inspect` 로 실제 값을 확인한 뒤 채운다.
    #
    # 2026-09-02 실측으로 통계표 ID 교체 (이전 ID 는 대부분 존재하지 않았다):
    #   서비스업생산 DT_1KS1001 -> DT_1KC2020 · 전세 -> DT_1YL13602E
    #   월세 -> DT_1YL20152E · 산업생산 -> DT_1JH20201 · 소매판매 -> DT_1K41012
    ("SvcProd",     "101", "DT_1KC2020",   5,
     "산업별 서비스업생산지수 — 개인서비스 202.6 + 외식 138.0 (최대 덩어리)",
     # C1 은 238개 산업(세세분류 포함)이다 (2026-09-02 --inspect 확인).
     # CPI 품목군에 대응하는 대분류·중분류만 고른다:
     #   음식점 및 주점업        -> 외식 138.0
     #   숙박업·교육·보건·예술스포츠여가·협회수리개인·미용욕탕
     #                          -> 외식제외 개인서비스 202.6
     #   운수 및 창고업          -> 공공서비스(버스·철도·택시료)
     #   부동산업                -> 집세
     #   총지수                  -> 공용
     {"C1": ["총지수", "음식점 및 주점업", "숙박업", "교육 서비스업", "보건업",
             "예술 스포츠 및 여가 관련 서비스업",
             "협회 및 단체 수리  및 기타 개인 서비스업",   # 공백 2칸이 원문
             "미용 욕탕 및 유사 서비스업", "운수 및 창고업", "부동산업"],
      "ITM": ["불변지수"]}),
    ("JeonsePrice", "101", "DT_1YL13602E", 5, "주택전세가격지수 — 전세 54.2", None),
    ("WolsePrice",  "101", "DT_1YL20152E", 5, "주택월세가격지수 — 월세 44.9", None),
    ("IIP",         "101", "DT_1JH20201",  5, "전산업생산지수(원지수) — 수요압력",
     None),                                    # C1 5개(건설/공공/광공업/서비스/전산업)
    ("Unemp",       "101", "DT_1DA7001S",  2, "경제활동인구 — 계, 핵심 4지표",
     {"C1": ["계"],
      "ITM": ["실업률", "취업자", "경제활동참가율", "고용률"]}),
    ("Retail",      "101", "DT_1K41012",   5, "소매판매액지수 — 재별 4개, 불변지수",
     {"C1": ["총지수", "내구재", "준내구재", "비내구재"],
      "ITM": ["불변지수"]}),
    ("BizCycle",    "101", "DT_1C8015",    5, "경기종합지수 — 종합지수·순환변동치만",
     {"C1": ["선행종합지수(2020＝100)", "동행종합지수(2020＝100)",
             "후행종합지수(2020＝100)", "선행지수 순환변동치",
             "동행지수 순환변동치", "선행지수 전년동월비(%)"]}),
]


def _env(k: str) -> str:
    v = os.environ.get(k)
    if not v:
        envf = ROOT / ".env"
        if envf.exists():
            for line in envf.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("#") or "=" not in line:
                    continue
                kk, vv = line.strip().split("=", 1)
                if kk == k:
                    return vv
    if not v:
        raise SystemExit(f"{k} 가 없다. .env 에 넣거나 환경변수로 설정할 것.")
    return v


def _get(url: str, timeout: int = 30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_ecos(start: str, end: str, probe: bool = False) -> pd.DataFrame:
    key = _env("ECOS_KEY")
    cols, log = {}, []
    for name, tbl, cyc, i1, i2, i3, tcode, desc in ECOS_SPECS:
        if i1 == ITEM_TBD:
            log.append(dict(var=name, status="SKIP", note="항목코드 미확정"))
            continue
        parts = [p for p in (i1, i2, i3) if p]
        path = "/".join([key, "json", "kr", "1", "100000", tbl, cyc, start, end,
                         *parts])
        url = f"https://ecos.bok.or.kr/api/StatisticSearch/{path}"
        try:
            js = _get(url)
            rows = js["StatisticSearch"]["row"]
            s = pd.Series({pd.to_datetime(r["TIME"], format="%Y%m"): float(r["DATA_VALUE"])
                           for r in rows if r.get("DATA_VALUE") not in (None, "")})
            cols[name] = s.sort_index()
            log.append(dict(var=name, status="OK", n=len(s),
                            start=str(s.index.min())[:7], tcode=tcode, desc=desc))
            if probe:
                print(f"  {name}: {len(s)}개 {s.index.min():%Y-%m}~{s.index.max():%Y-%m}")
        except Exception as e:
            log.append(dict(var=name, status="FAIL", note=repr(e)[:120], desc=desc))
        time.sleep(0.2)
    pd.DataFrame(log).to_csv(OUT / "fetch_macro_log_ecos.csv", index=False,
                             encoding="utf-8-sig")
    return pd.DataFrame(cols).sort_index()


# 전국 단위만 남기기 위한 C1_NM 화이트리스트. KOSIS 통계표는 objL1=ALL 로
# 부르면 시도·시군구를 전부 준다 (전세지수는 184개 지역 x 2 = 368열).
# CPI 는 전국 지수라 지역별은 정보가 아니라 차원이다 — 설명변수가 6천 열로
# 불어나 보루타가 무의미해지고 학습이 몇 시간 걸린다 (2026-09-02 실측).
NATIONWIDE = {"전국", "전도시", "계", "합계", "총지수", "전산업", "전체"}


# KOSIS 열 중 버릴 것. 부분일치.
# - CPI 파생: 예측 대상에서 나온 값이라 외생변수로 쓰면 누출이다.
#   경기종합지수 구성지표에 '소비자물가지수변화율(서비스)' 가 들어 있다.
#   외생변수는 L0(당월)부터 쓰이므로 그대로 두면 자기 자신을 본다.
# - 이미 다른 경로로 확보한 것: 코스피(MAC_kospi), 금리차(rates.csv)
# - 경기종합지수 구성지표 원계열: 광공업생산·소매판매·취업자·수입액 등은
#   이미 IIP/Retail/Unemp/IPI 로 따로 받고 있어 중복이다. 종합지수와
#   순환변동치만 남긴다 (30열 -> 6열).
KOSIS_DROP = ("소비자물가", "코스피", "장단기금리차",
              "(전월비)(%)_경기종합지수", "(전월차)")


def _kosis_call(key: str, org: str, tbl: str, start: str, end: str,
                obj2: bool) -> list:
    """KOSIS 파라미터 조회. obj2=False 면 objL2 를 빼고 부른다.

    분류축이 하나뿐인 통계표에 objL2 를 주면 에러 dict 를 돌려주는데,
    그대로 `pd.DataFrame(js)` 에 넣으면
    'If using all scalar values, you must pass an index' 라는 엉뚱한
    ValueError 가 나서 원인을 알 수 없다 (2026-09-02 실측: 7개 중 5개 실패).
    """
    q = {"method": "getList", "apiKey": key, "itmId": "ALL",
         "objL1": "ALL", "format": "json", "jsonVD": "Y",
         "prdSe": "M", "startPrdDe": start, "endPrdDe": end,
         "orgId": org, "tblId": tbl}
    if obj2:
        q["objL2"] = "ALL"
    # KOSIS 는 한 번에 40,000셀까지만 준다. 분류값이 많은 표(산업별
    # 서비스업생산지수)를 20년치 한 번에 부르면 오류 31 이 난다.
    # 연 단위로 끊어 받고 이어붙인다.
    y0, y1 = int(start[:4]), int(end[:4])
    rows: list = []
    err = None
    for y in range(y0, y1 + 1):
        qq = dict(q, startPrdDe=max(f"{y}01", start), endPrdDe=min(f"{y}12", end))
        js = _get("https://kosis.kr/openapi/Param/statisticsParameterData.do?"
                  + urllib.parse.urlencode(qq))
        if isinstance(js, dict):             # {"err":..,"errMsg":..}
            err = (f"KOSIS 오류 {js.get('err','')}: "
                   f"{js.get('errMsg', str(js))[:80]}")
            continue                         # 해당 연도 자료 없음일 수 있다
        if js:
            rows.extend(js)
    if not rows:
        raise RuntimeError(err or "KOSIS 응답이 비었다")
    return rows


def inspect_kosis() -> None:
    """통계표별 분류축(C1/C2/ITM)의 실제 값을 찍어본다.

    KOSIS 는 표마다 축 구조가 다르다. 어떤 표는 C1 이 지역, 어떤 표는 C1 이
    산업, 또 어떤 표는 C2 에 세부분류가 있다. 이걸 모르고 objL=ALL 로 받아
    사후에 거르려 하면 표마다 다른 방식으로 틀린다 — 서비스업생산은 3열로
    쪼그라들고 실업률은 72열로 불어났다 (2026-09-02).

    이 명령으로 축을 눈으로 확인한 뒤 KOSIS_SPECS 의 keep 에 지정할 것.
    """
    key = _env("KOSIS_KEY")
    for name, org, tbl, tcode, desc, _keep in KOSIS_SPECS:
        print(f"\n=== {name}  ({tbl})  {desc[:44]}")
        try:
            # 최근 달에 자료가 없는 표가 있다(전세지수는 2026-01까지).
            # 한 달만 찔러보고 실패하면 축을 못 본다 — 뒤로 물러가며 찾는다.
            js = None
            for back in range(2, 14):
                m = (pd.Timestamp.today()
                     - pd.DateOffset(months=back)).strftime("%Y%m")
                for o2 in (True, False):
                    try:
                        js = _kosis_call(key, org, tbl, m, m, obj2=o2)
                        break
                    except RuntimeError as e:
                        err = e
                if js:
                    print(f"  (기준월 {m})")
                    break
            if not js:
                raise err
            df = pd.DataFrame(js)
            for ax in ("C1_NM", "C2_NM", "ITM_NM"):
                if ax not in df.columns:
                    continue
                v = sorted(df[ax].astype(str).str.strip().unique())
                print(f"  {ax:7s} {len(v):3d}개: {v[:14]}"
                      + (" ..." if len(v) > 14 else ""))
            print(f"  -> 조합 {len(df)}행")
            rows = []
            for ax in ("C1_NM", "C2_NM", "ITM_NM"):
                if ax in df.columns:
                    for v in sorted(df[ax].astype(str).str.strip().unique()):
                        rows.append(dict(표=name, 축=ax, 값=v))
            if rows:
                f = OUT / f"inspect_kosis_{name}.csv"
                ensure_writable(f)
                pd.DataFrame(rows).to_csv(f, index=False, encoding="utf-8-sig")
        except Exception as e:
            print(f"  실패: {str(e)[:110]}")
        time.sleep(0.3)


def fetch_kosis(start: str, end: str) -> pd.DataFrame:
    key = _env("KOSIS_KEY")
    frames, log = [], []
    for name, org, tbl, tcode, desc, keep in KOSIS_SPECS:
        try:
            try:
                js = _kosis_call(key, org, tbl, start, end, obj2=True)
            except RuntimeError:
                # 분류축이 하나뿐인 표 — objL2 를 빼고 다시
                js = _kosis_call(key, org, tbl, start, end, obj2=False)
            df = pd.DataFrame(js)
            df["month"] = pd.to_datetime(df["PRD_DE"], format="%Y%m")

            # --- 전국 단위만 남긴다 ---------------------------------
            # 축별 필터. keep 에 지정이 있으면 그대로 따르고, 없으면
            # 분류값이 40개를 넘는 축(= 지역축)만 전국으로 좁힌다.
            for ax, kk in (("C1_NM", "C1"), ("C2_NM", "C2"), ("ITM_NM", "ITM")):
                if ax not in df.columns:
                    continue
                v = df[ax].astype(str).str.strip()
                want = (keep or {}).get(kk)
                if want:
                    sel = v.isin(want)
                    if not sel.any():
                        raise RuntimeError(
                            f"{ax} 에 {want} 가 없다. 있는 값: "
                            f"{sorted(v.unique())[:10]}")
                    df = df[sel]
                elif v.nunique() > 40:
                    sel = v.isin(NATIONWIDE)
                    if not sel.any():
                        raise RuntimeError(
                            f"{ax} 분류값이 {v.nunique()}개인데 전국 행이 없다. "
                            f"KOSIS_SPECS 의 keep 에 남길 값을 지정할 것 "
                            f"(--inspect 로 확인)")
                    df = df[sel]
            # C2 축을 빼먹으면 세부분류가 pivot 에서 뭉개진다 (실제로 겪음).
            parts = [df["C1_NM"].astype(str)]
            for ax in ("C2_NM", "ITM_NM"):
                if ax in df.columns:
                    parts.append(df[ax].astype(str))
            df["col"] = name + "_" + parts[0].str.cat(parts[1:], sep="_")
            w = df.pivot_table(index="month", columns="col", values="DT",
                               aggfunc="first").astype(float)
            bad = [c for c in w.columns if any(k in c for k in KOSIS_DROP)]
            if bad:
                w = w.drop(columns=bad)
                print(f"    (제외 {len(bad)}열: {bad[0][:50]}…)")
            frames.append(w)
            log.append(dict(var=name, status="OK", n_cols=w.shape[1],
                            start=str(w.index.min())[:7],
                            end=str(w.index.max())[:7], tcode=tcode, desc=desc))
            print(f"  {name:12s} {w.shape[1]:3d}열  "
                  f"{w.index.min():%Y-%m}~{w.index.max():%Y-%m}")
        except Exception as e:
            log.append(dict(var=name, status="FAIL", note=repr(e)[:160], desc=desc))
            print(f"  {name:12s} 실패 {str(e)[:90]}")
        time.sleep(0.3)
    pd.DataFrame(log).to_csv(OUT / "fetch_macro_log_kosis.csv", index=False,
                             encoding="utf-8-sig")
    return (pd.concat(frames, axis=1, sort=True).sort_index()
            if frames else pd.DataFrame())


def merge_cache(path: pathlib.Path, new: pd.DataFrame) -> pd.DataFrame:
    """기존 캐시와 병합. 증분 수집이 과거를 날리지 않게 한다.
    (fetch_weather.merge_cache 와 동일한 규칙 — 실제로 21년치를 날린 적 있다.)"""
    new = new.sort_index()
    if path.exists():
        old = pd.read_csv(path)
        c0 = old.columns[0]
        old[c0] = pd.to_datetime(old[c0], errors="coerce")
        old = old.dropna(subset=[c0]).set_index(c0).sort_index()
        if [c for c in old.columns if c in new.columns]:
            merged = old.combine_first(new)
            merged.update(new)
            print(f"  기존 {len(old)}행 + 신규 {len(new)}행 -> {len(merged)}행")
            new = merged.sort_index()
            # 병합은 **옛 캐시의 열을 되살린다.** 수집 단계에서 제외한 열이
            # 그대로 부활해 CPI 누출 열이 다시 들어온 적이 있다(2026-09-02).
            # 병합 뒤에 한 번 더 거른다.
            gone = [c for c in new.columns if any(k in c for k in KOSIS_DROP)]
            if gone:
                new = new.drop(columns=gone)
                print(f"  병합 후 제외 {len(gone)}열 (옛 캐시에서 되살아난 것)")
        else:
            print(f"  [주의] 열 구성이 달라 병합하지 않았다. "
                  f"{path.with_suffix('.bak.csv').name} 로 백업.")
            path.replace(path.with_suffix(".bak.csv"))
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="200501")
    ap.add_argument("--end", default="202612")
    ap.add_argument("--probe", action="store_true", help="1건씩 응답 확인만")
    ap.add_argument("--only", choices=["ecos", "kosis"], default=None)
    ap.add_argument("--inspect", action="store_true",
                    help="KOSIS 통계표의 분류축 실제 값만 확인")
    a = ap.parse_args()
    CACHE.mkdir(exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    if a.inspect:
        inspect_kosis()
        print("\n위 축 값을 보고 KOSIS_SPECS 의 keep 에 남길 값을 지정할 것.")
        return
    if a.only in (None, "ecos"):
        e = fetch_ecos(a.start, a.end, a.probe)
        if not e.empty:
            e = merge_cache(CACHE / "macro_ecos.csv", e)
            e.index.name = "month"
            ensure_writable(CACHE / "macro_ecos.csv")
            e.to_csv(CACHE / "macro_ecos.csv", encoding="utf-8-sig")
            print(f"ECOS: {e.shape[1]}개 변수 -> cache/macro_ecos.csv")
    if a.only in (None, "kosis"):
        k = fetch_kosis(a.start, a.end)
        if not k.empty:
            k = merge_cache(CACHE / "macro_kosis.csv", k)
            k.index.name = "month"
            ensure_writable(CACHE / "macro_kosis.csv")
            k.to_csv(CACHE / "macro_kosis.csv", encoding="utf-8-sig")
            print(f"KOSIS: {k.shape[1]}개 컬럼 -> cache/macro_kosis.csv")
    print("로그: out/diag/fetch_macro_log_*.csv — 항목코드 미확정(SKIP) 은 "
          "ECOS 통계표 조회 후 ECOS_SPECS 에 채울 것")


if __name__ == "__main__":
    main()
