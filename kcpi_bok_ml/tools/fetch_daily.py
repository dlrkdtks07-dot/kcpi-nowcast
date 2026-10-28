#!/usr/bin/env python3
"""매일 도는 수집 — KOSIS CPI · 오피넷 유가 · 국고채 금리 · 가락 농산물.

    python tools/fetch_daily.py            # 신선도에 따라 필요한 것만
    python tools/fetch_daily.py --force    # 캐시 무시하고 전부 다시
    python tools/fetch_daily.py --offline  # 네트워크 없이 신선도만 점검
    python tools/fetch_daily.py --only cpi,oil

왜 여기 있는가
--------------
2026-09-02 이전에는 `kcpi_nowcast_python_v3` 의 run_daily.bat 이 이 네 가지를
받아 두고, 이쪽은 `tools/sync_cache.py` 로 그 캐시를 복사해 썼다. 폴더가
둘로 갈리니 "v3 를 먼저 돌렸는가" 가 매번 사고 지점이 됐다. 수집기를
이 저장소로 흡수하고 v3 는 보관용으로 내렸다.

종료코드
--------
    0  전부 최신
    1  일부 갱신 실패(낡은 캐시로 계속 진행 가능)
    2  CPI 가 낡았다 — 이 상태로 학습/예측하면 안 된다
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CACHE = ROOT / "cache"

# 허용 지연(일). **월별 자료는 관측월 라벨 기준** 이라 태생적으로 30~60일
# 뒤처진다. 9월 1일 기준 최신 CPI 는 7월분(2026-07-01 라벨)이고 8월분은
# 9월 2일에야 공표된다. 이걸 감안하지 않으면 경고가 매일 떠서 무뎌진다.
MAX_AGE = {"kosis_cpi.csv": 70, "opinet_daily.csv": 10,
           "rates.csv": 10, "garak_hist.csv": 10, "fx_daily.csv": 10,
           "core_official.csv": 70}

ECOS = "https://ecos.bok.or.kr/api"
RATE_TABLE = "817Y002"                     # 시장금리(일별)
# 2026-09-02 `--probe-rates` 로 전 항목 실측 확인 완료.
#   010190000 국고채(1년)   010195000 국고채(2년)   010200000 국고채(3년)
#   010200001 국고채(5년)   010210000 국고채(10년)  010220000 국고채(20년)
#   010230000 국고채(30년)  010240000 국고채(50년)
#
# 주의: 5년은 010205000 이 아니라 **010200001** 이다(3년 코드 뒤에 1).
# 010190000 은 2년이 아니라 **1년** 이다 - 여기를 2년으로 잘못 적어두는
# 바람에 1년 금리가 '국고2년' 열에 전 구간 덮인 사고가 있었다
# (평균 0.227%p, 최대 0.967%p). 아래 _guard_overwrite 가 재발을 막는다.
RATE_ITEMS = {"국고2년": "010195000", "국고3년": "010200000",
              "국고5년": "010200001", "국고10년": "010210000",
              "국고20년": "010220000"}
RATE_VERIFIED = set(RATE_ITEMS)          # 전부 실측 확인됨

# 겹치는 구간에서 이만큼(%p) 넘게 벌어지면 같은 계열로 보지 않는다.
# 같은 금리를 ECOS 와 엑셀에서 받은 차이는 실측 0.005%p 수준이고,
# 만기가 한 칸 다르면 0.2%p 대로 벌어진다. 0.05 는 그 사이다.
RATE_MAX_DRIFT = 0.05

# --- 환율 (ECOS 731Y001, 일별) ------------------------------------------
# 2026-09-02 `discover.py ecos --table 731Y001` 로 실측 확인.
# 주의: 항목코드에 앞자리 0 이 **없다**. fetch_macro.py 에는 "0000001" 로
# 적혀 있었는데 그건 틀린 값이고, 게다가 이 표는 월별 항목이 0개라
# 월별로 요청하면 빈 응답이 온다. 일별로 받아 MTD 로 월별화하는 게 맞다.
FX_TABLE = "731Y001"
# 항목코드는 **7자리 문자열이고 앞자리 0 이 의미가 있다** ("0000001").
# 처음에 "1" 로 적었다가 7종 전부 빈 응답을 받았다. discover CSV 를
# pandas 기본 dtype 으로 읽는 바람에 0000001 이 정수 1 로 파싱돼
# 앞의 0 이 날아간 것을 그대로 옮겨적은 탓이다.
# -> discover 결과는 반드시 `pd.read_csv(..., dtype=str)` 로 읽을 것.
FX_ITEMS = {"FX_USD": ("0000001", "원/미국달러"),
            "FX_CNY": ("0000053", "원/위안"),
            "FX_JPY": ("0000002", "원/일본엔(100엔)"),
            "FX_EUR": ("0000003", "원/유로"),
            "FX_GBP": ("0000012", "원/영국파운드"),
            "FX_CAD": ("0000013", "원/캐나다달러"),
            "FX_CHF": ("0000014", "원/스위스프랑")}
# 환율은 만기처럼 서로 붙어 있지 않아(원/달러 1300 vs 원/엔 900) 절대차
# 기준이 무의미하다. 상대차 5% 로 본다.
FX_MAX_DRIFT_PCT = 5.0


# ------------------------------------------------------------------ 환율
def fetch_fx(start: str = "20050101", end: str | None = None) -> pd.Series:
    """ECOS 주요국 통화의 대원화환율(일별) -> cache/fx_daily.csv.

    유가·농산물과 같은 **일별 MTD 드라이버** 로 쓰기 위해 일별로 받는다.
    FRED 의 `FX_KRWUSD` 는 월평균으로 굳어 있어서 월중에 환율이 움직여도
    나우캐스트에 안 들어왔다. 이걸로 대체한다.
    """
    from bokml.collect.kosis_live import _env, _get, ensure_writable
    key = _env("ECOS_KEY")
    if not key:
        raise RuntimeError("ECOS_KEY 없음 (.env)")
    end = end or pd.Timestamp.today().strftime("%Y%m%d")
    fr = {}
    for name, (item, label) in FX_ITEMS.items():
        r = _get(f"{ECOS}/StatisticSearch/{key}/json/kr/1/100000/"
                 f"{FX_TABLE}/D/{start}/{end}/{item}", {})
        js = r.json()
        rows = (js.get("StatisticSearch", {}) or {}).get("row", []) \
            if isinstance(js, dict) else []
        if not rows:
            print(f"  [안내] {label}: 응답 없음 - 항목코드 확인 필요")
            continue
        fr[name] = pd.Series(
            {pd.to_datetime(x["TIME"], format="%Y%m%d"): float(x["DATA_VALUE"])
             for x in rows if x.get("DATA_VALUE") not in (None, "")}).sort_index()
        print(f"  {label:<16} {len(fr[name]):5d}일  "
              f"{fr[name].index[0]:%Y-%m-%d}~{fr[name].index[-1]:%Y-%m-%d}")
    if not fr:
        raise RuntimeError("ECOS 환율 응답이 비었다")
    new = pd.DataFrame(fr)
    new.index.name = "date"
    f = CACHE / "fx_daily.csv"
    if f.exists():
        old = pd.read_csv(f, index_col=0, parse_dates=True)
        n0 = len(old)
        new = _guard_overwrite(new, old, pct=FX_MAX_DRIFT_PCT)
        new = new.combine_first(old).sort_index()
        print(f"  병합: 기존 {n0}행 + 신규 -> {len(new)}행")
    ensure_writable(f)
    new.to_csv(f, encoding="utf-8")
    return new.iloc[:, 0]


# ------------------------------------------------------------------ 금리
def _guard_overwrite(new: pd.DataFrame, old: pd.DataFrame,
                     pct: float | None = None) -> pd.DataFrame:
    """항목코드를 잘못 적어 다른 만기를 덮어쓰는 사고를 막는다.

    `combine_first` 는 신규가 우선이라, 라벨은 그대로인 채 내용만 다른
    계열로 바뀌어도 아무 경고 없이 통과한다. 실제로 '국고2년' 열에 1년
    금리가 전 구간 덮인 적이 있다 (2026-09-02).

    겹치는 날짜에서 평균절대차가 RATE_MAX_DRIFT 를 넘으면 **그 열은 버리고
    기존 값을 지킨다.** 진짜로 계열을 바꾸려는 것이라면 캐시의 해당 열을
    직접 지우고 다시 받으면 된다.
    """
    ix = new.index.intersection(old.index)
    if len(ix) < 30:
        return new                       # 겹치는 구간이 없으면 판단 불가
    drop = []
    for c in new.columns:
        if c not in old.columns:
            continue
        diff = (new.loc[ix, c] - old.loc[ix, c]).abs()
        if pct is not None:                  # 상대차(%) 기준 — 환율처럼 수준이
            base = old.loc[ix, c].abs()      # 계열마다 크게 다른 경우
            d = (diff / base.where(base > 0) * 100.0).dropna()
            lim = pct
        else:                                # 절대차(%p) 기준 — 금리
            d = diff.dropna()
            lim = RATE_MAX_DRIFT
        if len(d) >= 30 and d.mean() > lim:
            drop.append((c, float(d.mean()), float(d.max())))
    for c, m, mx in drop:
        unit = "%" if pct is not None else "%p"
        print(f"  [중단] '{c}' 신규 값이 기존과 평균 {m:.3f}{unit} "
              f"(최대 {mx:.3f}{unit}) 다르다.")
        print("         항목코드가 다른 만기를 가리키고 있을 가능성이 높다. "
              "이 열은 갱신하지 않는다.")
        print("         `--probe-rates` 로 코드를 확인할 것.")
    return new.drop(columns=[c for c, _m, _mx in drop])


# 국고채는 **공용 드라이버**라 이 계열이 짧으면 전 품목군의 학습창이
# 그만큼 잘린다. 2021-01 부터 받던 때는 표본이 139개월인데 실제 학습 행이
# 47~52개월뿐이었다 (2026-09-03 실측). ECOS 는 훨씬 과거까지 준다.
RATES_START = "20050101"


def fetch_rates(start: str = RATES_START, end: str | None = None) -> pd.Series:
    """ECOS 국고채 일별 금리 -> cache/rates.csv.

    v3 의 tools/event_study.py fetch 와 같은 계열·같은 규격이다.
    **기존 파일과 병합한다.** 덮어쓰면 과거가 날아간다 — 초기 버전이
    기상자료 21년치를 그렇게 날린 적이 있다.
    """
    from bokml.collect.kosis_live import _env, _get, ensure_writable
    key = _env("ECOS_KEY")
    if not key:
        raise RuntimeError("ECOS_KEY 없음 (.env)")
    end = end or pd.Timestamp.today().strftime("%Y%m%d")
    fr = {}
    for label, item in RATE_ITEMS.items():
        r = _get(f"{ECOS}/StatisticSearch/{key}/json/kr/1/100000/"
                 f"{RATE_TABLE}/D/{start}/{end}/{item}", {})
        js = r.json()
        rows = (js.get("StatisticSearch", {}) or {}).get("row", []) \
            if isinstance(js, dict) else []
        if not rows:
            lvl = "[중단]" if label in RATE_VERIFIED else "[안내]"
            print(f"  {lvl} {label}: 응답 없음 — 항목코드 확인 "
                  f"(--probe-rates)")
            continue
        fr[label] = pd.Series(
            {pd.to_datetime(x["TIME"], format="%Y%m%d"): float(x["DATA_VALUE"])
             for x in rows if x.get("DATA_VALUE") not in (None, "")}).sort_index()
    if not fr:
        raise RuntimeError("ECOS 금리 응답이 비었다")
    new = pd.DataFrame(fr)
    new.index.name = "date"
    f = CACHE / "rates.csv"
    if f.exists():
        old = pd.read_csv(f, index_col=0, parse_dates=True)
        n0 = len(old)
        new = _guard_overwrite(new, old)
        new = new.combine_first(old).sort_index()
        print(f"  병합: 기존 {n0}행 + 신규 -> {len(new)}행")
    ensure_writable(f)
    new.to_csv(f, encoding="utf-8")
    return new.iloc[:, 0]


# 공표 근원물가 (2026-10-19). 시나리오표(tools/scenario_table.py)가 공표 근원과
# 같은 수준으로 계산하도록 ECOS 소비자물가 표에서 특수분류 지수를 받는다.
# 항목코드는 추정하지 않고 이름으로 찾는다(CLAUDE.md '수집 계열을 병합할 때').
CORE_TABLES = ("901Y009", "901Y010")
CORE_NAMES = {"식료품및에너지제외": "food_energy_ex", "농산물및석유류제외": "agri_oil_ex"}


def fetch_core_official(start: str = "200501") -> pd.DataFrame:
    """ECOS 공표 근원지수 2종(월) -> cache/core_official.csv."""
    from bokml.collect.kosis_live import _env, _get, ensure_writable
    key = _env("ECOS_KEY")
    if not key:
        raise RuntimeError("ECOS_KEY 없음 (.env)")
    end = pd.Timestamp.today().strftime("%Y%m")
    found: dict[str, pd.Series] = {}
    for tbl in CORE_TABLES:
        js = _get(f"{ECOS}/StatisticItemList/{key}/json/kr/1/2000/{tbl}", {}).json()
        items = (js.get("StatisticItemList", {}) or {}).get("row", []) if isinstance(js, dict) else []
        for it in items:
            nm = str(it.get("ITEM_NAME", "")).replace(" ", "").replace("·", "")
            col = next((v for k, v in CORE_NAMES.items() if k in nm), None)
            if col is None or col in found or str(it.get("CYCLE", "M")) not in ("M", ""):
                continue
            r = _get(f"{ECOS}/StatisticSearch/{key}/json/kr/1/10000/{tbl}/M/"
                     f"{start}/{end}/{it['ITEM_CODE']}", {}).json()
            rows = (r.get("StatisticSearch", {}) or {}).get("row", []) if isinstance(r, dict) else []
            s = pd.Series({pd.to_datetime(x["TIME"], format="%Y%m"): float(x["DATA_VALUE"])
                           for x in rows if x.get("DATA_VALUE") not in (None, "")}).sort_index()
            if len(s) > 24:
                found[col] = s
                print(f"  [근원] {tbl} {it['ITEM_CODE']} {it.get('ITEM_NAME')}: "
                      f"{s.index.min():%Y-%m}~{s.index.max():%Y-%m}")
        if len(found) == len(CORE_NAMES):
            break
    if not found:
        raise RuntimeError(f"ECOS {CORE_TABLES} 에서 근원지수 항목을 못 찾았다 — "
                           "python tools/discover.py 로 표 확인")
    df = pd.DataFrame(found)
    df.index.name = "date"
    f = CACHE / "core_official.csv"
    ensure_writable(f)
    df.to_csv(f, encoding="utf-8")
    return df


# ------------------------------------------------------------------ 실행
JOBS = {
    "cpi":   ("kosis_cpi.csv",    "KOSIS 품목별 CPI"),
    "oil":   ("opinet_daily.csv", "오피넷 일별 유가"),
    "rates": ("rates.csv",        "ECOS 국고채 금리"),
    "agri":  ("garak_hist.csv",   "가락시장 농산물"),
    "fx":    ("fx_daily.csv",     "ECOS 환율(일별 7종)"),
    "core":  ("core_official.csv", "ECOS 공표 근원지수"),
}


def _last_obs(p: pathlib.Path) -> pd.Timestamp | None:
    if not p.exists():
        return None
    try:
        d = pd.read_csv(p, nrows=200000)
        t = pd.to_datetime(d[d.columns[0]], errors="coerce").max()
        return t if pd.notna(t) else None
    except Exception:
        return None


def extend_garak_hist(verbose: bool = True) -> int:
    """garak_hist.csv 뒤에 최근치(garak_daily_v2.csv)를 이어 붙여 저장한다 (2026-10-28).

    히스토리 재구축(data53, `--force`)은 품목 구성·기준이 통째로 바뀌므로 자동으로 하지 않는다.
    대신 엔진(`routed/data.load_daily`)이 메모리에서 하던 접합을 파일에 남긴다 — 값은 엔진이
    쓰던 것과 똑같다. 겹치는 날이 있으면 마지막 겹친 날 수준에 맞추고, 없으면(공백 14일 이내)
    히스토리 마지막 값에 첫 최근치를 잇는다. 새로 붙인 행 수를 돌려준다.
    """
    from bokml.collect import kosis_live as L
    fh, fr = CACHE / "garak_hist.csv", CACHE / "garak_daily_v2.csv"
    if not fh.exists() or not fr.exists():
        return 0
    h = pd.read_csv(fh, index_col=0, parse_dates=True, encoding="utf-8").iloc[:, 0].dropna()
    r = pd.read_csv(fr, index_col=0, parse_dates=True, encoding="utf-8").iloc[:, 0].dropna()
    h, r = h.groupby(h.index).last().sort_index(), r.groupby(r.index).last().sort_index()
    new = r[r.index > h.index.max()]
    if not len(new):
        return 0
    ov = h.index.intersection(r.index)
    if len(ov):
        scale = float(h[ov[-1]] / r[ov[-1]])
    elif (new.index.min() - h.index.max()).days <= 14:
        scale = float(h.iloc[-1] / new.iloc[0])
    else:
        print(f"  [가락] 히스토리({h.index.max():%m/%d})와 최근치({new.index.min():%m/%d}) 공백이 "
              "14일을 넘어 접합하지 않는다 — `fetch_daily.py --force --only agri` 로 재구축할 것")
        return 0
    out = pd.concat([h, new * scale])
    out.name = h.name or "agri"
    L.ensure_writable(fh)
    out.to_frame().to_csv(fh, encoding="utf-8")
    if verbose:
        print(f"  [가락] 히스토리에 최근치 {len(new)}일 접합 "
              f"({new.index.min():%m/%d}~{new.index.max():%m/%d}, 배율 {scale:.4f})")
    return len(new)


def run_job(name: str, cpi_start: str = "201501",
            rates_start: str = RATES_START) -> None:
    from bokml.collect import kosis_live as L
    if name == "cpi":
        L.fetch_cpi_items(start=cpi_start)
    elif name == "oil":
        L.fetch_opinet()
        # 제품별(경유·등유·고급휘발유)도 같은 API 로 받는다. 이걸 안 받으면
        # 경유·등유가 보통휘발유 비율로 연장 추정돼 오차가 커진다.
        L.fetch_opinet_products()
    elif name == "rates":
        fetch_rates(start=rates_start)
    elif name == "agri":
        L.fetch_garak_history()
        # 히스토리는 25일마다만 재구축된다. 라우팅 엔진의 당월 농산물 정보는
        # 최근 10일(data52) 캐시(garak_daily_v2.csv)에서 온다 — 매일 받는다.
        try:
            L.fetch_garak()
        except Exception as e:                       # noqa: BLE001
            print(f"[가락 최근치] 실패 — {type(e).__name__}: {e}")
        extend_garak_hist()
    elif name == "fx":
        fetch_fx()
    elif name == "core":
        fetch_core_official()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="캐시 무시하고 갱신")
    ap.add_argument("--offline", action="store_true", help="수집 없이 점검만")
    ap.add_argument("--only", default=None,
                    help=f"쉼표구분 ({','.join(JOBS)})")
    ap.add_argument("--rates-start", default=RATES_START,
                    help="국고채 수집 시작일 YYYYMMDD. 공용 드라이버라 "
                         "짧으면 전 품목군 학습창이 잘린다")
    ap.add_argument("--cpi-start", default="201501",
                    help="CPI 수집 시작월 YYYYMM. 표본 확장 실험용 — 먼저 "
                         "`python tools/probe_cpi_history.py` 로 그 표가 "
                         "과거를 주는지 확인할 것")
    ap.add_argument("--probe-rates", action="store_true",
                    help="ECOS 시장금리 표의 '국고' 항목코드를 찍어본다")
    a = ap.parse_args()

    if a.probe_rates:
        from bokml.collect.kosis_live import _env, _get
        key = _env("ECOS_KEY")
        js = _get(f"{ECOS}/StatisticItemList/{key}/json/kr/1/300/"
                  f"{RATE_TABLE}", {}).json()
        rows = (js.get("StatisticItemList", {}) or {}).get("row", [])
        cur = {v: k for k, v in RATE_ITEMS.items()}
        for r in rows:
            if "국고" in str(r.get("ITEM_NAME", "")):
                mark = f"   <= {cur[r['ITEM_CODE']]}" \
                    if r.get("ITEM_CODE") in cur else ""
                print(f"  {r.get('ITEM_CODE'):<14} {r.get('ITEM_NAME')}{mark}")
        print("\n코드가 다르면 이 파일 상단 RATE_ITEMS 를 고칠 것.")
        return 0

    if a.force:
        os.environ["KCPI_FORCE_REFRESH"] = "1"
    if a.offline:
        os.environ["KCPI_OFFLINE"] = "1"
    CACHE.mkdir(exist_ok=True)

    want = [k.strip() for k in a.only.split(",")] if a.only else list(JOBS)
    bad = [k for k in want if k not in JOBS]
    if bad:
        raise SystemExit(f"알 수 없는 작업: {bad}. 가능: {list(JOBS)}")

    print(f"수집 대상: {ROOT}\n")
    failed = []
    for k in want:
        fn, label = JOBS[k]
        if not a.offline:
            try:
                run_job(k, cpi_start=a.cpi_start,
                        rates_start=a.rates_start)
            except PermissionError as e:
                # 읽기 전용 속성은 ensure_writable 이 이미 걷어낸다. 여기까지
                # 왔으면 다른 프로그램이 파일을 잡고 있다는 뜻이다 —
                # 엑셀로 CSV 를 열어둔 게 대부분이다.
                failed.append(k)
                print(f"  [실패] {label} - 파일이 잠겨 있다: "
                      f"{getattr(e, 'filename', '') or JOBS[k][0]}")
                print("         엑셀 등에서 이 CSV 를 열어두었는지 확인하고 "
                      "닫은 뒤 다시 실행할 것.")
            except Exception as e:                      # noqa: BLE001
                failed.append(k)
                print(f"  [실패] {label} - {type(e).__name__}: "
                      f"{str(e)[:120]}")

    today = pd.Timestamp.today().normalize()
    stale = []
    print("\n== 캐시 상태 ==")
    for k in JOBS:
        fn, label = JOBS[k]
        ts = _last_obs(CACHE / fn)
        if ts is None:
            print(f"  없음   {fn:20s} {label}")
            stale.append(fn)
            continue
        age = (today - ts).days
        warn = "  <== 오래됨" if age > MAX_AGE.get(fn, 30) else ""
        print(f"  보유   {fn:20s} 마지막 {ts:%Y-%m-%d} ({age}일 전){warn}")
        if age > MAX_AGE.get(fn, 30):
            stale.append(fn)

    # 이 저장소에서만 관리하는 자료 (별도 수집기).
    # 임계는 파일마다 다르다. **월별 자료는 관측월 라벨 기준이라 태생적으로
    # 뒤처진다** — 서비스업생산·PPI 는 익월 하순~익익월 공표라 9월 초에
    # 7월분이 최신인 게 정상이다. 일수 하나로 재면 매달 오경보가 뜬다
    # (2026-09-03 에 macro_kosis 가 그렇게 걸렸다).
    EXTRA = (("opinet_products.csv", 10, "KCPI.bat 이 매일 수집"),
             ("weather_monthly.csv", 75, "fetch_monthly 자동 - 실패면 fetch_weather.py 직접"),
             ("macro_fred.csv",      75, "fetch_monthly 자동 - 실패면 fetch_fred.py 직접"),
             ("garak_items.csv",     15, "tools/fetch_garak_items.py"),
             ("macro_ecos.csv",      95, "fetch_monthly 자동 - 실패면 fetch_macro.py 직접"),
             ("macro_kosis.csv",     95, "fetch_monthly 자동 - 실패면 fetch_macro.py 직접"))
    print()
    for fn, lim, how in EXTRA:
        ts = _last_obs(CACHE / fn)
        if ts is None:
            print(f"  미보유 {fn:22s} ({how})")
        else:
            age = (today - ts).days
            warn = f"  <== 오래됨 ({how})" if age > lim else ""
            print(f"  보유   {fn:22s} 마지막 {ts:%Y-%m-%d} ({age}일 전){warn}")

    if stale:
        print(f"\n[경고] 오래된 캐시: {', '.join(stale)}")
    if failed:
        print(f"[경고] 수집 실패: {', '.join(failed)} — 낡은 캐시로 진행됨")
    # CPI 가 낡으면 학습 자체가 무의미하다. 드라이버 하나가 며칠 늦은 건
    # 경고로 충분하다 (nowcast 가 품목군별로 다시 경고한다).
    if "kosis_cpi.csv" in stale:
        print("  ** CPI 가 낡았다. 이 상태로 학습하면 안 된다. **")
        return 2
    return 1 if (stale or failed) else 0


if __name__ == "__main__":
    raise SystemExit(main())
