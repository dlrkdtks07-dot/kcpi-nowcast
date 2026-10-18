#!/usr/bin/env python3
"""KAMIS 소매가격(일별, 품목·품종·등급별) 수집 -> cache/kamis_retail.csv

※ 윈도우 호스트에서 실행할 것 (kamis.or.kr 아웃바운드 필요).

왜 필요한가 (2026-10-01)
------------------------
2026-08-31 에 KAMIS 는 쓰지 않기로 했었다(축산·수산은 ECOS PPI 로 대체).
그런데 과실은 가락 **도매** 연쇄지수로도 공표 과실 전월비 상관이 0.2 내외다.
2026-09 는 모델 +0.12% vs 외부추정 -6.98%. 원인은 두 가지:
  1. 도매(경락가)는 품종 교체·출하 물량에 소매보다 훨씬 크게 흔들린다.
  2. 포도·딸기·참외(가중치 3.9)가 가락 수집 목록에 없다.
CPI 는 **소매** 조사다. KAMIS 소매가격은 같은 개념(전국 평균 소매가)이고
포도·딸기·참외·키위·오렌지까지 품목이 거의 일대일로 대응한다.

API
---
action=dailyPriceByCategoryList (하루 x 부류 1회 호출, 그 부류 전 품목·품종·등급)
  p_product_cls_code=01(소매)  p_item_category_code=100 식량(쌀·감자·고구마) / 200 채소 / 300 특용 / 400 과일 / 500 축산 / 600 수산
  p_country_code 생략 = 전국 평균. p_regday=YYYY-MM-DD
응답의 dpr1(당일) 만 쓴다. day1 라벨에 (MM/DD) 가 있으면 그 날짜를 쓴다
(휴일 요청 시 직전 조사일이 오는 경우 대비).

출력
----
    cache/kamis_retail.csv        long: date,cat,item_code,item_name,kind_code,
                                  kind_name,rank_code,rank,unit,price
    cache/kamis_retail_done.csv   요청 완료 (date,cat,n) — 빈 날(휴일)도 기록해 재요청 안 함
    out/diag/kamis_probe.json          --probe 원본 응답

사용법
------
    python tools/fetch_kamis.py --probe            # 응답 스키마 확인 (먼저 1회)
    python tools/fetch_kamis.py --start 2016-01-01 # 최초 백필 (약 1만1천 호출, 20분 내외, 이어받기 됨)
    python tools/fetch_kamis.py                    # 매일: 최근 14일만
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CACHE = ROOT / "cache"
OUT = ROOT / "out" / "diag"
URL = "https://www.kamis.or.kr/service/price/xml.do"
CATS = {"100": "식량작물", "200": "채소류", "300": "특용작물", "400": "과일류",
        "500": "축산물", "600": "수산물"}     # 500·600 은 2026-10-06 추가
F_DATA = CACHE / "kamis_retail.csv"
F_DONE = CACHE / "kamis_retail_done.csv"
COLS = ["date", "cat", "item_code", "item_name", "kind_code", "kind_name",
        "rank_code", "rank", "unit", "price"]


def _env(k: str) -> str:
    from bokml.collect.kosis_live import _env as e
    v = e(k)
    if not v:
        raise SystemExit(f".env 에 {k} 가 없다")
    return v


def _call(day: pd.Timestamp, cat: str, timeout: int = 30) -> dict:
    import requests
    p = {"action": "dailyPriceByCategoryList",
         "p_cert_key": _env("KAMIS_CERT_KEY"), "p_cert_id": _env("KAMIS_CERT_ID"),
         "p_returntype": "json", "p_product_cls_code": "01",
         "p_item_category_code": cat, "p_regday": day.strftime("%Y-%m-%d"),
         "p_convert_kg_yn": "N"}
    last = None
    for k in range(4):
        try:
            r = requests.get(URL, params=p, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as e:                      # noqa: BLE001
            last = e
            time.sleep(1.5 * (k + 1))
    raise RuntimeError(f"{day:%Y-%m-%d} {cat}: {type(last).__name__}: {last}")


def _num(x) -> float:
    s = str(x).replace(",", "").strip()
    try:
        v = float(s)
    except ValueError:
        return float("nan")
    return v if v > 0 else float("nan")


_MD = re.compile(r"(\d{1,2})/(\d{1,2})")


def parse(js: dict, day: pd.Timestamp, cat: str) -> list[dict]:
    """응답 -> 행 목록. 데이터 없음(휴일 등)은 빈 목록. 스키마 이상은 예외."""
    data = js.get("data") if isinstance(js, dict) else None
    if data is None:
        raise RuntimeError(f"스키마 불일치(키 data 없음): {str(js)[:300]}")
    if isinstance(data, list):                    # ["001"] = 데이터 없음
        if any(str(x) in ("001",) for x in data) or not data:
            return []
        items = data
    else:
        code = str(data.get("error_code", "000"))
        if code == "001":
            return []
        if code not in ("000",):
            raise RuntimeError(f"KAMIS error_code={code} (키·ID 확인): {str(data)[:200]}")
        items = data.get("item") or []
    if isinstance(items, dict):
        items = [items]
    rows = []
    for it in items:
        price = _num(it.get("dpr1"))
        if price != price:
            continue
        d = day
        m = _MD.search(str(it.get("day1", "")))
        if m:
            mm, dd = int(m.group(1)), int(m.group(2))
            y = day.year - (1 if mm > day.month else 0)   # 1월 요청에 12/31 라벨
            try:
                d = pd.Timestamp(y, mm, dd)
            except ValueError:
                d = day
        rows.append(dict(date=d.strftime("%Y-%m-%d"), cat=cat,
                         item_code=str(it.get("item_code", "")),
                         item_name=str(it.get("item_name", "")).strip(),
                         kind_code=str(it.get("kind_code", "")),
                         kind_name=str(it.get("kind_name", "")).strip(),
                         rank_code=str(it.get("rank_code", "")),
                         rank=str(it.get("rank", "")).strip(),
                         unit=str(it.get("unit", "")).strip(), price=price))
    return rows


def probe() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    day = pd.Timestamp.today().normalize()
    while day.weekday() >= 5:
        day -= pd.Timedelta(days=1)
    dump = {}
    for cat in CATS:
        js = _call(day, cat)
        dump[cat] = js
        rows = parse(js, day, cat)
        print(f"--- {cat} {CATS[cat]} {day:%Y-%m-%d}: {len(rows)}행")
        for r in rows[:6]:
            print("   ", r)
    (OUT / "kamis_probe.json").write_text(json.dumps(dump, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    print("원본: out/diag/kamis_probe.json")


def _load(f: pathlib.Path) -> pd.DataFrame | None:
    if not f.exists():
        return None
    return pd.read_csv(f, dtype=str, encoding="utf-8")


def run(start: pd.Timestamp, end: pd.Timestamp, workers: int, refresh_days: int) -> int:
    from bokml.collect.kosis_live import ensure_writable
    CACHE.mkdir(exist_ok=True)
    done = _load(F_DONE)
    have = set() if done is None else set(zip(done["date"], done["cat"]))
    # 최근 refresh_days 일은 늘 다시 받는다(당일 오전엔 비어 있을 수 있음)
    fresh = end - pd.Timedelta(days=refresh_days)
    days = [d for d in pd.bdate_range(start, end)]
    todo = [(d, c) for d in days for c in CATS
            if d >= fresh or (d.strftime("%Y-%m-%d"), c) not in have]
    print(f"[KAMIS 소매] {start:%Y-%m-%d}~{end:%Y-%m-%d} 요청 {len(todo)}건 "
          f"(이미 받음 {len(have)}건)")
    new_rows, new_done, fails = [], [], 0
    t0 = time.time()

    def flush():
        nonlocal new_rows, new_done
        if not new_done:
            return
        old = _load(F_DATA)
        df = pd.DataFrame(new_rows, columns=COLS).astype(str)
        if old is not None:
            df = pd.concat([old, df], ignore_index=True)
        df = df.drop_duplicates(["date", "cat", "item_code", "kind_code", "rank_code"],
                                keep="last").sort_values(["date", "cat", "item_code"])
        ensure_writable(F_DATA)
        df.to_csv(F_DATA, index=False, encoding="utf-8")
        od = _load(F_DONE)
        dd = pd.DataFrame(new_done, columns=["date", "cat", "n"]).astype(str)
        if od is not None:
            dd = pd.concat([od, dd], ignore_index=True)
        dd = dd.drop_duplicates(["date", "cat"], keep="last").sort_values(["date", "cat"])
        ensure_writable(F_DONE)
        dd.to_csv(F_DONE, index=False, encoding="utf-8")
        new_rows, new_done = [], []

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_call, d, c): (d, c) for d, c in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            d, c = futs[fu]
            try:
                rows = parse(fu.result(), d, c)
            except Exception as e:                  # noqa: BLE001
                fails += 1
                if fails <= 5:
                    print(f"  실패 {d:%Y-%m-%d} {c}: {e}")
                if "error_code" in str(e) and fails >= 3:
                    print("키 오류로 보인다. 중단.")
                    ex.shutdown(cancel_futures=True)
                    break
                continue
            new_rows += rows
            new_done.append((d.strftime("%Y-%m-%d"), c, len(rows)))
            if i % 300 == 0:
                flush()
                el = time.time() - t0
                print(f"  {i}/{len(todo)}  {el/60:.1f}분 경과, 남은 약 "
                      f"{el / i * (len(todo) - i) / 60:.1f}분")
    flush()
    df = _load(F_DATA)
    n = 0 if df is None else len(df)
    last = "-" if df is None else df["date"].max()
    print(f"[KAMIS 소매] 저장 {n}행, 마지막 {last}, 실패 {fails}건 -> {F_DATA.name}")
    return 0 if fails < max(10, len(todo) // 20) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--start", default=None, help="백필 시작일 (기본: 최근 14일)")
    ap.add_argument("--end", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--refresh-days", type=int, default=7)
    a = ap.parse_args()
    if a.probe:
        probe()
        return 0
    end = pd.Timestamp(a.end) if a.end else pd.Timestamp.today().normalize()
    start = pd.Timestamp(a.start) if a.start else end - pd.Timedelta(days=14)
    return run(start, end, a.workers, a.refresh_days)


if __name__ == "__main__":
    sys.exit(main())
