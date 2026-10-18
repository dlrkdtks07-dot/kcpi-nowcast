#!/usr/bin/env python3
"""기상 자료 수집 — 논문 <참고2> 지역별 기온·강수량.

※ 윈도우 호스트에서 실행할 것 (컨테이너·로컬 VM 모두 403 차단).

왜 중요한가
-----------
논문 [표3] 에서 **농축수산물 품목군의 1순위 설명변수가 지역별 기온·강수량**
이다. 현재 우리 프레임워크에서 채소(+0.500)·과실(+0.428)이 AR 대비 가장
크게 지고 있는데, 그 자리에 들어갈 변수가 이것이다.

지원하는 두 가지 소스
--------------------
1) ``--source datagokr`` : 공공데이터포털 기상청_지상(종관, ASOS) 일자료
   - .env : ``KMA_SERVICE_KEY`` (포털에서 받은 **디코딩된** 일반 인증키)
   - 엔드포인트: apis.data.go.kr/1360000/AsosDalyInfoService/getWthrDataList
   - 하루 트래픽 제한이 있으니 --start 를 나눠 여러 번 받는 편이 안전하다.

2) ``--source apihub`` : 기상청 API 허브 (apihub.kma.go.kr)
   - .env : ``KMA_API_KEY`` (허브 authKey)
   - 엔드포인트: apihub.kma.go.kr/api/typ01/url/kma_sfcdd3.php
   - 응답이 고정폭 텍스트라 파싱이 다르다.

어느 쪽 키를 받았는지 모르겠으면 ``--source auto`` 로 두면 .env 에 있는
키를 보고 고른다.

출력
----
    cache/weather_monthly.csv   month x (지역_변수)
      지역_tavg  월평균기온(℃)
      지역_tmin  월평균 최저기온
      지역_tmax  월평균 최고기온
      지역_prcp  월 강수량 합(mm)
      지역_rday  강수일수
    out/diag/weather_log.csv

사용법
------
    python tools/fetch_weather.py --source auto --start 20050101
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

ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
OUT = ROOT / "out" / "diag"

# ASOS 지점번호. 논문 <참고2> 가 쓰는 권역(강원영서·충북·충남·경남·전남·제주)에
# 주요 농산지를 더했다. 권역당 2개소를 평균해 지점 결측에 견디게 한다.
REGIONS: dict[str, list[int]] = {
    "강원영서": [101, 114],      # 춘천, 원주
    "강원영동": [105, 106],      # 강릉, 동해
    "충북":    [131, 221],       # 청주, 제천
    "충남":    [177, 232],       # 홍성, 천안
    "전북":    [146, 245],       # 전주, 정읍
    "전남":    [156, 165],       # 광주, 목포
    "경북":    [136, 138],       # 안동, 포항
    "경남":    [192, 155],       # 진주, 창원
    "제주":    [184, 189],       # 제주, 서귀포
    "수도권":  [108, 119],       # 서울, 수원
}

DATAGOKR = ("https://apis.data.go.kr/1360000/AsosDalyInfoService/"
            "getWthrDataList")
APIHUB = "https://apihub.kma.go.kr/api/typ01/url/kma_sfcdd3.php"


def _env(k: str) -> str | None:
    v = os.environ.get(k)
    if v:
        return v.strip()
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                kk, vv = line.strip().split("=", 1)
                if kk.strip() == k and vv.strip():
                    return vv.strip()
    return None


def _get(url: str, timeout: int = 40, retries: int = 3) -> str:
    """공공데이터포털은 간헐적으로 느리다. 지수백오프로 재시도한다."""
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "kcpi-bok-ml/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:
            last = e
            time.sleep(2 ** i)
    raise last


# ------------------------------------------------------------ data.go.kr
def fetch_datagokr(stn: int, start: str, end: str, key: str) -> pd.DataFrame:
    """ASOS 일자료. 한 번에 최대 999행이라 연 단위로 끊어 받는다."""
    frames = []
    for y in range(int(start[:4]), int(end[:4]) + 1):
        s = max(f"{y}0101", start)
        e = min(f"{y}1231", end)
        q = urllib.parse.urlencode({
            "serviceKey": key, "pageNo": 1, "numOfRows": 999,
            "dataType": "JSON", "dataCd": "ASOS", "dateCd": "DAY",
            "startDt": s, "endDt": e, "stnIds": stn}, safe="%")
        txt = _get(f"{DATAGOKR}?{q}")
        if txt.lstrip().startswith("<"):
            raise RuntimeError(f"XML 오류응답(키 확인 필요): {txt[:200]}")
        js = json.loads(txt)
        head = js.get("response", {}).get("header", {})
        code = str(head.get("resultCode", ""))
        if code not in ("00", "0"):
            # 조용히 넘기면 그 해가 통째로 빠진다. 반드시 드러내야 한다.
            raise RuntimeError(f"{y}년 응답거절 code={code} "
                               f"msg={head.get('resultMsg','')}")
        body = js.get("response", {}).get("body", {})
        items = body.get("items", {}).get("item", [])
        if items:
            frames.append(pd.DataFrame(items))
        time.sleep(0.3)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["tm"])
    for c in ("avgTa", "minTa", "maxTa", "sumRn"):
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    # 무강수일에는 sumRn 이 빈 문자열로 온다(실측 확인). 결측이 아니라 0mm 다.
    # 그대로 NaN 으로 두면 월 강수량 합이 통째로 NaN 이 된다.
    df["sumRn"] = df["sumRn"].fillna(0.0)
    return df[["date", "avgTa", "minTa", "maxTa", "sumRn"]]


# ------------------------------------------------------------ API 허브
def fetch_apihub(stn: int, start: str, end: str, key: str) -> pd.DataFrame:
    """kma_sfcdd3 일자료. 응답이 '#' 주석 + 공백구분 텍스트다."""
    q = urllib.parse.urlencode({"tm1": start, "tm2": end, "stn": stn,
                                "help": 0, "authKey": key})
    txt = _get(f"{APIHUB}?{q}")
    rows = []
    for line in txt.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        if len(p) < 12 or not p[0].isdigit():
            continue
        rows.append(p)
    if not rows:
        raise RuntimeError(f"허브 응답 파싱 실패(키/기간 확인): {txt[:200]}")
    df = pd.DataFrame(rows)
    # kma_sfcdd3 컬럼 순서: TM STN WS_AVG ... TA_AVG TA_MAX ... RN_DAY ...
    # 인덱스가 버전에 따라 바뀌므로 help=1 응답으로 확인 후 아래를 맞출 것.
    df["date"] = pd.to_datetime(df[0], format="%Y%m%d", errors="coerce")
    num = df.apply(pd.to_numeric, errors="coerce")
    out = pd.DataFrame({"date": df["date"]})
    for name, idx in (("avgTa", 10), ("maxTa", 11), ("minTa", 13),
                      ("sumRn", 40)):
        out[name] = num[idx] if idx in num.columns else pd.NA
    out = out.replace(-9, pd.NA).replace(-99, pd.NA).replace(-999, pd.NA)
    return out.dropna(subset=["date"])


def monthly(df: pd.DataFrame) -> pd.DataFrame:
    d = df.dropna(subset=["date"]).set_index("date").sort_index()
    g = d.groupby(pd.Grouper(freq="MS"))
    return pd.DataFrame({
        "tavg": g["avgTa"].mean(),
        "tmin": g["minTa"].mean(),
        "tmax": g["maxTa"].mean(),
        "prcp": g["sumRn"].sum(min_count=1),
        "rday": g["sumRn"].apply(lambda s: float((s.fillna(0) > 0.0).sum())),
    })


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
    ap.add_argument("--source", choices=["auto", "datagokr", "apihub"],
                    default="auto")
    ap.add_argument("--start", default="20050101")
    # ASOS 는 **전날 자료까지만** 준다. 오늘 날짜를 주면 resultCode 99 로
    # 거절당하는데, 그 응답에 items 가 없어서 조용히 빈 결과가 된다.
    # 실제로 이것 때문에 2026년이 통째로 비어 있었다.
    ap.add_argument("--end", default=(pd.Timestamp.today()
                                      - pd.Timedelta(days=1)).strftime("%Y%m%d"))
    a = ap.parse_args()
    CACHE.mkdir(exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)

    src = a.source
    if src == "auto":
        if _env("KMA_SERVICE_KEY"):
            src = "datagokr"
        elif _env("KMA_API_KEY"):
            src = "apihub"
        else:
            raise SystemExit(
                ".env 에 KMA_SERVICE_KEY(공공데이터포털) 또는 "
                "KMA_API_KEY(기상청 API허브) 중 하나를 넣을 것")
    key = _env("KMA_SERVICE_KEY" if src == "datagokr" else "KMA_API_KEY")
    if not key:
        raise SystemExit(f"{src} 용 키가 .env 에 없다")
    print(f"소스: {src} · 기간 {a.start}~{a.end} · 권역 {len(REGIONS)}개")

    cols, log = {}, []
    for region, stns in REGIONS.items():
        parts = []
        for stn in stns:
            try:
                raw = (fetch_datagokr(stn, a.start, a.end, key)
                       if src == "datagokr"
                       else fetch_apihub(stn, a.start, a.end, key))
                if raw.empty:
                    log.append(dict(region=region, stn=stn, status="EMPTY"))
                    continue
                m = monthly(raw)
                parts.append(m)
                log.append(dict(region=region, stn=stn, status="OK",
                                n=len(m), start=str(m.index.min())[:7]))
                print(f"  {region} {stn}: {len(m)}개월 "
                      f"{m.index.min():%Y-%m}~{m.index.max():%Y-%m}")
            except Exception as e:
                log.append(dict(region=region, stn=stn, status="FAIL",
                                note=repr(e)[:150]))
                print(f"  {region} {stn}: 실패 {repr(e)[:100]}")
            time.sleep(0.2)
        if not parts:
            continue
        avg = sum(p.reindex(parts[0].index.union(
            parts[-1].index)) for p in parts) / len(parts)
        for c in avg.columns:
            cols[f"{region}_{c}"] = avg[c]

    if not cols:
        raise SystemExit("수집 결과 없음. out/diag/weather_log.csv 확인")
    W = pd.DataFrame(cols).sort_index()
    W.index.name = "month"
    W = merge_cache(CACHE / "weather_monthly.csv", W)
    W.index.name = "month"
    W.to_csv(CACHE / "weather_monthly.csv", encoding="utf-8-sig")
    pd.DataFrame(log).to_csv(OUT / "weather_log.csv", index=False,
                             encoding="utf-8-sig")
    print(f"\n{W.shape[1]}개 변수 x {len(W)}개월 -> cache/weather_monthly.csv")
    print(f"  {W.index.min():%Y-%m} ~ {W.index.max():%Y-%m}")
    print("bokml/data.py 가 자동으로 읽어 기후 편차(평년 대비)로 변환한다.")


if __name__ == "__main__":
    main()
