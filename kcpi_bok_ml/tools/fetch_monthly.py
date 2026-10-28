#!/usr/bin/env python3
"""월별 외생변수 자동 갱신 (2026-10-28). KCPI.bat [1] 이 매일 부른다.

기상(fetch_weather) · FRED(fetch_fred) · ECOS/KOSIS 거시(fetch_macro) 는 연구 ML 트랙
전용이라 운영 예측에는 안 쓰이지만, 손으로만 돌리다 보니 2~3개월씩 묵었다.
각 캐시의 '대부분 열의 마지막 관측월'이 공표시차로 기대되는 월보다 늦으면
최근 12개월만 다시 받는다 (수집기는 기존 캐시와 combine_first 로 병합한다).

- 기대 최신월: 기상 = 전월, 그 밖 = 전전월 (산업활동·PPI·미 CPI 는 익월 하순 공표)
- 같은 날 같은 원천은 한 번만 시도 (out/diag/fetch_monthly_state.json) — 원천이 아직
  공표 전이면 매일 한 번 확인하고 넘어간다.
- 실패해도 종료코드 0. 운영 예측과 무관하므로 KCPI.bat 을 멈추지 않는다.
- 윈도우 호스트에서만 수집된다 (컨테이너·VM 은 403).

    python tools/fetch_monthly.py [--force] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
STATE = ROOT / "out" / "diag" / "fetch_monthly_state.json"
TIMEOUT = 600

# 이름, 캐시들, 기대 시차(개월), 명령(시작월 -> 인자)
SOURCES = (
    ("weather", ("weather_monthly.csv",), 1,
     lambda s, e: ["tools/fetch_weather.py", "--start", f"{s:%Y%m}01",
                  "--end", f"{e - pd.Timedelta(days=1):%Y%m%d}"]),   # 전월 말일까지 (반쪽 달 금지)
    ("fred", ("macro_fred.csv",), 2,
     lambda s, e: ["tools/fetch_fred.py", "--start", f"{s:%Y-%m}-01"]),
    ("macro", ("macro_ecos.csv", "macro_kosis.csv"), 2,
     lambda s, e: ["tools/fetch_macro.py", "--start", f"{s:%Y%m}", "--end", f"{e:%Y%m}"]),
)


def typical_last(path: pathlib.Path) -> pd.Timestamp | None:
    """열별 마지막 관측월의 중앙값 (갱신이 끊긴 열 몇 개에 끌려가지 않게)."""
    if not path.exists():
        return None
    d = pd.read_csv(path, index_col=0, parse_dates=True, encoding="utf-8-sig")
    last = d.apply(lambda s: s.last_valid_index()).dropna()
    if not len(last):
        return None
    return pd.Timestamp(pd.to_datetime(last).sort_values().iloc[len(last) // 2]).to_period("M").to_timestamp()


def _load_state() -> dict:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except Exception:                                   # noqa: BLE001
        return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="기대월·하루 1회 제한 무시")
    ap.add_argument("--dry-run", action="store_true", help="판단만 찍고 수집 안 함")
    a = ap.parse_args()

    today = pd.Timestamp.today().normalize()
    this_m = today.to_period("M").to_timestamp()
    state = _load_state()
    print("== 월별 외생변수 (연구 ML 용, 운영 예측과 무관) ==")
    for name, files, lag, cmd in SOURCES:
        lasts = [typical_last(CACHE / f) for f in files]
        known = [x for x in lasts if x is not None]
        last = min(known) if known else None
        want = this_m - pd.DateOffset(months=lag)
        due = last is None or last < want
        tried = state.get(name, {}).get("tried") == f"{today:%Y-%m-%d}"
        lab = "없음" if last is None else f"{last:%Y-%m}"
        if not due and not a.force:
            print(f"  {name:8s} 최신 {lab} (기대 {want:%Y-%m}) - 최신")
            continue
        if tried and not a.force:
            print(f"  {name:8s} 최신 {lab} (기대 {want:%Y-%m}) - 오늘 이미 시도, 건너뜀")
            continue
        start = (last if last is not None else this_m - pd.DateOffset(years=20)) - pd.DateOffset(months=12)
        args = [sys.executable] + cmd(start, this_m)
        print(f"  {name:8s} 최신 {lab} (기대 {want:%Y-%m}) - 갱신: {' '.join(args[1:])}")
        if a.dry_run:
            continue
        rc = None
        try:
            rc = subprocess.run(args, cwd=ROOT, timeout=TIMEOUT).returncode
        except subprocess.TimeoutExpired:
            print(f"  ! {name} {TIMEOUT}초 초과 - 중단")
        except Exception as e:                          # noqa: BLE001
            print(f"  ! {name} 실행 실패 - {type(e).__name__}: {e}")
        after = [typical_last(CACHE / f) for f in files]
        after = min([x for x in after if x is not None], default=None)
        state[name] = dict(tried=f"{today:%Y-%m-%d}", rc=rc,
                           before=lab, after=None if after is None else f"{after:%Y-%m}")
        print(f"  {name:8s} -> {state[name]['after']} (rc={rc})")
    if not a.dry_run:
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
