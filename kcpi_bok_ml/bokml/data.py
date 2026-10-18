"""데이터 적재 — 기존 kcpi_nowcast_python_v3 자산을 그대로 재사용한다.

그대로 가져온 것
----------------
cache/kosis_cpi.csv   458품목 + 23개 공표 집계지수 (2015-01 ~ , 월별)
config/items.csv      458품목 공식 2022 가중치(합 1000.0) / 12대분류
cache/opinet_daily.csv  전국 보통휘발유 일별 판매가 (2021-01 ~)
cache/garak_hist.csv    가락시장 농산물 도매 합성지수
cache/rates.csv         국고채 2/3/5/10/20년 (2021-01 ~)
config/events.csv       공공요금 이벤트(과거 역산)
config/tariff_events.csv 향후 고시 등록

아직 없는 것은 ``MISSING_VARS`` 에 정리했다 (보고서 참조).
"""
from __future__ import annotations

import pathlib

import pandas as pd

from .features import monthly_from_daily

# 적재하지 않을 KOSIS 계열 (수집은 계속한다 — 되돌리려면 이 튜플을 비울 것).
# 근거: bokml/drivers.py 의 귀속 원칙. 특정 품목군과 인과가 없는 거시지표를
# 공용 풀에 넣으면 짧은 표본(139개월)에서 노이즈만 는다.
KOSIS_MACRO_OFF = ("IIP_", "Retail_", "Unemp_", "BizCycle_")

ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
CONFIG = ROOT / "config"


def load_items() -> pd.DataFrame:
    return pd.read_csv(CONFIG / "items.csv", encoding="utf-8")


#: 학습 표본 시작월. 캐시에는 2005-01 부터 들어 있지만(2026-09-21 수집)
#: 기본값은 2015-01 이다. 인과 백테스트(농산물분할+감쇠48 구성) 비교:
#:   표본      전체 MAE/RMSE    2023-01~        2024-01~2026-07
#:   2015-01  0.1876/0.2658   0.1253/0.1765   0.1133/0.1574
#:   2010-01  0.1830/0.2595   0.1237/0.1810   0.1194/0.1694
#:   2005-01  0.1814/0.2549   0.1249/0.1809   0.1196/0.1686
#: 긴 표본은 전체구간(2020~22 물가급등 포함)과 근원을 개선하지만 최근
#: 구간을 일관되게 0.006%p 악화시킨다(모든 긴 표본 변형에서 같은 방향,
#: DM 으로는 어느 쪽도 유의하지 않음). 다가올 국면이 최근 국면에 가깝다고
#: 보고 2015 를 기본으로 두되, 여기만 바꾸면 전환된다.
SAMPLE_START = "2015-01-01"


def load_cpi() -> pd.DataFrame:
    df = pd.read_csv(CACHE / "kosis_cpi.csv")
    c0 = df.columns[0]
    df[c0] = pd.to_datetime(df[c0])
    out = df.set_index(c0).sort_index().astype(float).rename_axis("month")
    return out.loc[SAMPLE_START:] if SAMPLE_START else out


def _read_daily(path: pathlib.Path, col: str | None = None) -> pd.Series | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    c0 = df.columns[0]
    df[c0] = pd.to_datetime(df[c0], errors="coerce")
    df = df.dropna(subset=[c0]).set_index(c0).sort_index()
    col = col or df.columns[0]
    return df[col].astype(float) if col in df.columns else None


def load_exog(index: pd.DatetimeIndex, asof_day: int | None = None
              ) -> dict[str, tuple[pd.Series, int]]:
    """{변수명: (월별 시계열, tcode)}.

    asof_day 를 주면 일별 소스는 월중 1~D일 누적평균(MTD)으로 만든다.
    당월 관측이 가능한 유일한 정보원이므로 나우캐스팅에 결정적이다.
    """
    ex: dict[str, tuple[pd.Series, int]] = {}

    # --- 오피넷 제품별 일별 판매가 (휘발유/경유/등유 분리) ---------------
    # 품목군과 1:1 로 대응하는 드라이버가 있어야 ML 이 의미를 갖는다.
    # 전국 보통휘발유 하나를 경유·등유에 돌려쓰면 그 품목군에서는
    # 오히려 AR 보다 나빠진다 (docs/REPORT.md 3절 참조).
    prod = _oil_products()
    if prod is not None:
        for c in prod.columns:
            ex[f"OIL_{c}"] = (monthly_from_daily(prod[c].astype(float), asof_day)
                              .reindex(index), 5)
    else:
        oil = _read_daily(CACHE / "opinet_daily.csv", "oil")
        if oil is not None:
            ex["OIL_retail"] = (monthly_from_daily(oil, asof_day)
                                .reindex(index), 5)

    # --- 가락시장 품목별 도매가 -> BOK 품목군별 드라이버 -----------------
    items_p = CACHE / "garak_items.csv"
    if items_p.exists():
        for key, s in _garak_group_drivers(items_p).items():
            ex[f"AGRI_{key}"] = (monthly_from_daily(s, asof_day)
                                 .reindex(index), 5)
    else:
        agri = _read_daily(CACHE / "garak_hist.csv")
        if agri is not None:
            ex["AGRI_garak"] = (monthly_from_daily(agri, asof_day)
                                .reindex(index), 5)

    # --- 기상 (기상청 ASOS) -> 농축수산물 품목군 전용 ---------------------
    wx = _weather()
    if wx is not None:
        for c in wx.columns:
            ex[f"WX_{c}"] = (wx[c].reindex(index), 1)   # 이미 평년편차라 변환 없음

    # --- 환율 (ECOS 731Y001 일별) -> MTD -----------------------------------
    # 유가·농산물과 같은 취급이다. 당월 관측이 가능한 정보원이라 월 1회
    # 갱신되는 FRED 월평균(FX_KRWUSD)보다 나우캐스팅에 유리하다.
    fx_p = CACHE / "fx_daily.csv"
    fx_loaded = False
    if fx_p.exists():
        fx = pd.read_csv(fx_p)
        c0 = fx.columns[0]
        fx[c0] = pd.to_datetime(fx[c0], errors="coerce")
        fx = fx.dropna(subset=[c0]).set_index(c0).sort_index()
        for c in fx.columns:
            ex[c] = (monthly_from_daily(fx[c].astype(float), asof_day)
                     .reindex(index), 5)
        fx_loaded = len(fx.columns) > 0

    # --- FRED (해외물가·국제원자재) --------------------------------------
    fred_p = CACHE / "macro_fred.csv"
    if fred_p.exists():
        f = pd.read_csv(fred_p)
        f[f.columns[0]] = pd.to_datetime(f[f.columns[0]], errors="coerce")
        f = f.dropna(subset=[f.columns[0]]).set_index(f.columns[0]).sort_index()
        from .drivers import FRED_TCODE
        for c in f.columns:
            # ECOS 일별 환율을 적재했으면 FRED 월평균 원/달러는 건너뛴다.
            # 같은 계열 두 개는 보루타 후보만 늘리고 정보는 안 는다.
            if c == "FX_KRWUSD" and fx_loaded:
                continue
            ex[c] = (f[c].astype(float).reindex(index), FRED_TCODE.get(c, 5))

    # --- ECOS / KOSIS 거시 (fetch_macro.py 산출) -------------------------
    from .drivers import ECOS_TCODE
    for fn, pref in (("macro_ecos.csv", ""), ("macro_kosis.csv", "KS_")):
        mp = CACHE / fn
        if not mp.exists():
            continue
        m = pd.read_csv(mp)
        # KOSIS 를 objL1=ALL 로 받으면 시도·시군구가 전부 들어와 열이 수백 개가
        # 된다 (전세지수 184지역 x 2 = 368열 실측). 그대로 태우면 설명변수가
        # 6천 열로 불어나 보루타가 무의미해진다. 수집기가 전국만 남기도록
        # 고쳤지만, 옛 캐시가 남아 있어도 사고가 나지 않도록 여기서도 막는다.
        # CPI 파생 열은 절대 외생변수로 쓰지 않는다 (외생은 L0 부터 쓰인다).
        # 경기종합지수 구성지표에 '소비자물가지수변화율(서비스)' 가 있다.
        drop = [c for c in m.columns
                if any(k in c for k in ("소비자물가", "코스피", "장단기금리차"))]
        # 2026-09-02: KOSIS 거시 4종(IIP·Retail·Unemp·BizCycle, 15열)은
        # 어느 품목군에도 귀속되지 않아 30개 품목군 전부의 후보에 들어간다.
        # 백테스트에서 CatBoost +0.013, RF +0.012 %p 악화의 주범으로 보고
        # 적재에서 제외한다. 캐시는 그대로 두므로 아래 목록만 되돌리면
        # 다시 쓸 수 있다. 품목군에 귀속되는 것(SvcProd 업종별·전세·월세)만 남긴다.
        n_leak = len(drop)
        if fn == "macro_kosis.csv":
            drop += [c for c in m.columns
                     if c.startswith(KOSIS_MACRO_OFF) and c not in drop]
        if drop:
            parts = []
            if n_leak:
                parts.append(f"CPI 파생·중복 {n_leak}")
            if len(drop) - n_leak:
                parts.append(f"미귀속 거시 {len(drop) - n_leak}")
            print(f"[안내] {fn}: {' + '.join(parts)}열 제외")
            m = m.drop(columns=drop)
        if len(m.columns) - 1 > 60:
            print(f"[경고] {fn} 이 {len(m.columns)-1}열이다. 전국 단위만 남기도록"
                  f" `python tools/fetch_macro.py` 를 다시 돌릴 것. 이번에는"
                  f" 건너뛴다.")
            continue
        m[m.columns[0]] = pd.to_datetime(m[m.columns[0]], errors="coerce")
        m = m.dropna(subset=[m.columns[0]]).set_index(m.columns[0]).sort_index()
        for c in m.columns:
            # tcode 를 전부 5(전월비)로 두면 기대인플레이션처럼 이미 % 수준인
            # 계열이 망가진다. drivers.ECOS_TCODE 에 예외를 둔다.
            ex[f"{pref}{c}"] = (m[c].astype(float).reindex(index),
                                ECOS_TCODE.get(f"{pref}{c}", 5))

    rates_p = CACHE / "rates.csv"
    if rates_p.exists():
        r = pd.read_csv(rates_p)
        c0 = r.columns[0]
        r[c0] = pd.to_datetime(r[c0], errors="coerce")
        r = r.dropna(subset=[c0]).set_index(c0).sort_index()
        for c in r.columns:
            key = "YT_" + str(c).replace("국고", "").replace("년", "y")
            ex[key] = (monthly_from_daily(r[c].astype(float), asof_day)
                       .reindex(index), 2)          # 금리는 차분(tcode 2)
    return ex


def _weather() -> pd.DataFrame | None:
    """기상 월별 자료 -> **평년편차(anomaly)**.

    기온·강수는 계절성이 지배적이라 수준을 그대로 넣으면 월더미와 중복되고
    변동의 대부분이 계절성분이다. 농산물 가격을 움직이는 건 '그 달치고
    유난히 덥거나 비가 많았는가'이므로 같은 달 기준 편차로 바꾼다.

    평년값은 **확장창(expanding) 평균에서 당월을 뺀 값** 으로 계산한다.
    전체 표본 평균을 쓰면 미래 정보가 새어 들어간다 — 백테스트에서
    조용히 성능이 부풀려지는 전형적인 경로다.
    """
    p = CACHE / "weather_monthly.csv"
    if not p.exists():
        return None
    w = pd.read_csv(p)
    w[w.columns[0]] = pd.to_datetime(w[w.columns[0]], errors="coerce")
    w = w.dropna(subset=[w.columns[0]]).set_index(w.columns[0]).sort_index()
    w = w.apply(pd.to_numeric, errors="coerce")

    # 전국 평균(변수 종류별)을 추가해 지역 결측에 견디게 한다
    for kind in ("tavg", "tmin", "tmax", "prcp", "rday"):
        cols = [c for c in w.columns if c.endswith("_" + kind)]
        if len(cols) >= 3:
            w[f"전국_{kind}"] = w[cols].mean(axis=1)

    out = {}
    m = w.index.month
    for c in w.columns:
        s = w[c]
        # 같은 달만 모아 확장평균 -> 한 시점 시프트 (당월 제외)
        clim = s.groupby(m).apply(
            lambda g: g.expanding().mean().shift(1)).droplevel(0).sort_index()
        out[c] = s - clim.reindex(s.index)
    return pd.DataFrame(out, index=w.index)


def _oil_products() -> pd.DataFrame | None:
    """오피넷 제품별 일별 가격. 두 캐시를 접합해 최신성을 확보한다.

    - ``opinet_products.csv`` : 고급휘발유/보통휘발유/경유/등유 4종.
      수동 내려받기라 갱신이 늦다 (실제로 8/9 까지밖에 없었다).
    - ``opinet_daily.csv``    : 보통휘발유 1종. run_daily 가 매일 받아 신선하다.

    보통휘발유는 신선한 쪽을 쓰고, 나머지 제품은 **마지막으로 관측된
    보통휘발유 대비 비율** 을 적용해 연장한다. 유종 간 가격비는 유류세·
    정제마진 구조상 단기간에 크게 변하지 않으므로(일별 비율의 30일 변동
    폭이 1% 내외) 며칠 연장에는 무리가 없다. 연장 구간이 길어지면
    ``nowcast`` 의 신선도 경고가 뜨도록 해두었다.
    """
    prod_p, daily_p = CACHE / "opinet_products.csv", CACHE / "opinet_daily.csv"
    if not prod_p.exists():
        return None
    p = pd.read_csv(prod_p)
    p[p.columns[0]] = pd.to_datetime(p[p.columns[0]], errors="coerce")
    p = p.dropna(subset=[p.columns[0]]).set_index(p.columns[0]).sort_index()
    p = p.apply(pd.to_numeric, errors="coerce")

    daily = _read_daily(daily_p, "oil")
    if daily is None or daily.index.max() <= p.index.max():
        return p

    idx = p.index.union(daily.index)
    out = p.reindex(idx)
    out["gasoline"] = daily.reindex(idx).combine_first(out["gasoline"])
    last = p.index.max()
    ratio = (p.loc[:last].iloc[-5:].div(p.loc[:last, "gasoline"].iloc[-5:],
                                        axis=0)).mean()
    for c in out.columns:
        if c == "gasoline":
            continue
        fill = out["gasoline"] * float(ratio[c])
        out[c] = out[c].combine_first(fill)
    return out.dropna(how="all")


def oil_freshness() -> dict:
    """제품별 유가의 실관측 마지막일과 비율연장 구간 길이."""
    prod_p, daily_p = CACHE / "opinet_products.csv", CACHE / "opinet_daily.csv"
    out = {}
    if prod_p.exists():
        p = pd.read_csv(prod_p)
        p[p.columns[0]] = pd.to_datetime(p[p.columns[0]], errors="coerce")
        out["products_last"] = p[p.columns[0]].max()
    d = _read_daily(daily_p, "oil")
    if d is not None:
        out["gasoline_last"] = d.index.max()
    if "products_last" in out and "gasoline_last" in out:
        out["extended_days"] = int((out["gasoline_last"] - out["products_last"]).days)
    return out


def _garak_group_drivers(path: pathlib.Path) -> dict[str, pd.Series]:
    """가락 품목별 패널 -> BOK 품목군별 제본스(기하평균) 지수.

    매핑은 ``config/garak_map.csv`` (garak_name, group) 를 따른다.
    매핑되지 않은 품목은 버리지 않고 ``AGRI_unmapped`` 로 묶어, 매핑
    누락이 조용히 정보를 잃지 않도록 한다.
    """
    panel = pd.read_csv(path)
    c0 = panel.columns[0]
    panel[c0] = pd.to_datetime(panel[c0], errors="coerce")
    panel = panel.dropna(subset=[c0]).set_index(c0).sort_index().astype(float)

    mp = CONFIG / "garak_map.csv"
    mapping: dict[str, str] = {}
    if mp.exists():
        m = pd.read_csv(mp)
        mapping = dict(zip(m["garak_name"].astype(str),
                           m["group"].astype(str)))
    out: dict[str, pd.Series] = {}
    buckets: dict[str, list[str]] = {}
    for c in panel.columns:
        buckets.setdefault(mapping.get(str(c), "unmapped"), []).append(c)
    for key, cols in buckets.items():
        sub = panel[cols]
        # 고정기준 제본스. 연쇄를 쓰면 구성 변동이 드리프트로 누적된다
        # (v3 에서 5년간 지수가 100 -> 9.7 로 내려간 실제 버그).
        base = sub.iloc[:60].mean()
        base = base.where(base > 0)
        rel = (sub / base).replace([float("inf")], pd.NA).astype(float)
        out[key] = pd.Series([_jevons(rel.iloc[i]) for i in range(len(rel))],
                             index=rel.index)
    return out


def _jevons(row: pd.Series) -> float:
    import numpy as np
    v = row.dropna()
    v = v[v > 0]
    return float(np.exp(np.log(v).mean()) * 100.0) if len(v) else float("nan")


# --------------------------------------------------------------- 미확보 변수
# 논문 <참고2> 163개 변수 중 현재 캐시에 없는 것. tools/fetch_macro.py 로
# 수집한다 (윈도우 호스트에서 실행 — 컨테이너는 ECOS/KOSIS 접근 차단됨).
MISSING_VARS = [
    # (블록, 변수 예시, 출처, 통계표, tcode, 비고)
    ("생산자물가", "PPI 기본분류/특수분류 세부품목", "ECOS", "404Y014", 5,
     "가공식품·근원상품 예측의 핵심 선행지표. 논문에서 가장 많이 선택됨"),
    ("수출입물가", "수입물가 원유/농림수산품/공산품, 수출물가", "ECOS", "401Y015", 5,
     "석유류·가공식품 브리지의 상류 가격"),
    ("산업활동", "생산·출하·재고지수(자본재/중간재/소비재/총지수)", "KOSIS", "DT_1F31501", 5,
     "참고2 1~22번. 수요압력 대리변수"),
    ("고용", "실업률, 경제활동인구, 취업자, 구직기간별 실업자", "KOSIS", "DT_1DA7001S", 2,
     "참고2 23~30번"),
    ("주택", "매매가격지수(전국/수도권/지방), 전세가격지수", "KOSIS", "DT_1YL2001", 5,
     "집세(전세·월세) 예측의 직접 선행지표"),
    ("기업심리", "BSI 업황/매출/채산성/자금사정/인력사정 전망", "ECOS", "512Y014", 1,
     "참고2 34~38번"),
    ("통화·금융", "본원통화, M1, M2, CD91, CP91, 회사채", "ECOS", "101Y004 등", 5,
     "참고2 43~56번"),
    ("환율", "원/달러·위안·엔·유로·파운드·캐나다달러·스위스프랑", "ECOS", "731Y001", 5,
     "참고2 57~63번"),
    ("국내공급물가", "원재료/중간재/최종재", "ECOS", "404Y015", 5, "참고2 64~67번"),
    ("기대인플레", "기대인플레이션율", "ECOS", "511Y002", 2, "참고2 77번"),
    ("국제유가", "Dubai 현물", "ECOS/Bloomberg", "902Y002", 5, "참고2 78번"),
    ("해외", "美 CPI, 美 국채 10년·1년, 中 PPI, NY Fed GSCPI", "ECOS/FRED", "-", 5,
     "참고2 79~82, 134, 141번"),
    ("경기지수", "선행·동행·후행종합지수", "KOSIS", "DT_1C8015", 5, "참고2 83~84번"),
    ("주가", "KOSPI, KOSDAQ, VKOSPI", "ECOS/KRX", "802Y001", 5, "참고2 75~76, 85번"),
    ("기상", "지역별 평균기온·강수량(강원영서·충북·충남·경남·전남·제주)", "기상청 API", "-", 1,
     "참고2 85~97, 142~147, 158~163번. 농축수산물 예측의 핵심"),
    ("국제식량", "FAO 식량가격지수(육류/유제품/시리얼/유지/설탕)", "FAO", "-", 5,
     "참고2 152~157번. 가공식품 예측"),
    ("소매판매", "지역별/상품별 소매판매액지수", "KOSIS", "DT_1KE10011", 5, "참고2 137번"),
    ("서비스업", "서비스업생산지수 업종별 13종", "KOSIS", "DT_1KS1001", 5,
     "참고2 113~126번. 개인서비스·외식 예측"),
    ("축산물", "PPI 축산물/도축·육류가공, 배합사료 가격", "ECOS", "404Y014", 5,
     "축산물(w=26.0) 대체 드라이버. KAMIS 는 쓰지 않기로 함"),
    ("수산물", "PPI 어획어류/수산가공품, 수입물가 어류", "ECOS", "404Y014", 5,
     "수산물(w=10.8) 대체 드라이버"),
]


def missing_table() -> pd.DataFrame:
    return pd.DataFrame(MISSING_VARS, columns=[
        "블록", "변수", "출처", "통계표", "tcode", "비고"])
