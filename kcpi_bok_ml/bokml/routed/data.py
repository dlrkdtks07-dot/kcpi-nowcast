"""라우팅 엔진 입력 적재 — 이 저장소 캐시만 쓴다 (수집은 tools/fetch_daily.py).

cache/kosis_cpi.csv     공표 품목지수 + 집계지수 (2015-01~)
cache/opinet_daily.csv  전국 보통휘발유 일별 (oil)
cache/garak_hist.csv    가락시장 농산물 일별지수 (agri, 히스토리)
cache/garak_daily_v2.csv 가락시장 최근 10일 (있으면 히스토리 뒤에 접합)
config/tariff_events.csv 공공요금 고시 (수동, known_date)
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache"
CONFIG = ROOT / "config"


def _series(p: pathlib.Path) -> pd.Series | None:
    if not p.exists():
        return None
    s = pd.read_csv(p, index_col=0, parse_dates=True, encoding="utf-8").iloc[:, 0]
    s = s[s.index.notna()].astype(float)
    return s.groupby(s.index).last().sort_index()


def load_daily(refresh_recent_agri: bool = True) -> pd.DataFrame:
    oil = _series(CACHE / "opinet_daily.csv")
    hist = _series(CACHE / "garak_hist.csv")
    recent = None
    if refresh_recent_agri:
        # 가락 히스토리(garak_hist)는 25일마다만 재구축된다. 당월 정보를
        # 놓치지 않도록 최근 10일(data52)을 받아 뒤에 잇는다. 실패해도 계속.
        try:
            from bokml.collect import kosis_live as L
            recent = L.fetch_garak()
        except Exception as e:                       # noqa: BLE001
            print(f"[가락 최근치] 수집 실패 — 캐시만 사용 ({type(e).__name__})")
    if recent is None:
        recent = _series(CACHE / "garak_daily_v2.csv")
    agri = hist
    if hist is not None and recent is not None and len(recent):
        recent = recent.dropna()
        ov = hist.index.intersection(recent.index)
        new = recent[recent.index > hist.index.max()]
        if len(ov):
            scale = float(hist[ov].iloc[-1] / recent[ov].iloc[-1])
        elif len(new) and (new.index.min() - hist.index.max()).days <= 14:
            # 겹치는 날이 없으면(히스토리 9/3, 최근치 9/7~) 공백 동안 가격이
            # 변하지 않았다고 보고 첫 최근치를 히스토리 마지막 값에 잇는다.
            # 예전에는 최근치를 통째로 버려 9월 농산물 신호가 9/3 에 멈춰 있었다.
            scale = float(hist.iloc[-1] / new.iloc[0])
            print(f"[가락] 히스토리({hist.index.max():%m/%d})와 최근치({new.index.min():%m/%d}) "
                  "사이 공백 — 직전값 기준으로 접합")
        else:
            scale = None
        if scale is not None:
            agri = pd.concat([hist, new * scale])
    cols = {k: v for k, v in (("oil", oil), ("agri", agri)) if v is not None}
    for sub, series in load_agri_subs().items():
        cols[f"agri_{sub}"] = series          # 채소·과실·곡물 전용 드라이버
    for name, series in load_opinet_products().items():
        cols[f"opi_{name}"] = series          # 석유류 품목별 드라이버 (engine.OIL_ITEMS)
    for sub, series in load_kamis_subs().items():
        cols[f"kamis_{sub}"] = series         # KAMIS 소매 (engine.KAMIS_DRIVER 가 켤 때만 쓰임)
    # ffill 하지 않는다: 계열별 마지막 관측일이 신선도·당월 조사일 판정에 쓰인다.
    # 공백 채우기는 engine.Kernels 가 계열별 달력일 기준으로 한다.
    return pd.DataFrame(cols).sort_index() if cols else pd.DataFrame()


def load_opinet_products() -> dict[str, pd.Series]:
    """cache/opinet_products.csv -> {gasoline/diesel/kerosene/lpg/...: 일별 가격}.

    석유류를 품목별(휘발유·경유·등유·자동차용LPG)로 예측할 때 쓴다 (2026-10-06).
    ffill 하지 않는다 (계열별 마지막 관측일이 조사일 판정에 쓰인다).
    """
    f = CACHE / "opinet_products.csv"
    if not f.exists():
        return {}
    df = pd.read_csv(f, index_col=0, parse_dates=True, encoding="utf-8-sig")
    df = df[df.index.notna()].sort_index()
    out = {}
    for c in df.columns:
        s = pd.to_numeric(df[c], errors="coerce")
        s = s[s > 0].dropna()
        s = s.groupby(s.index).last()
        if len(s) > 30:
            out[str(c)] = s
    return out


# 가락 품목별 -> 농산물 하위 드라이버. config/garak_map.csv 의 group(BOK 5단계)을
# 농산물 하위 3종으로 접는다. 'CHECK'(미분류)와 축산·수산은 쓰지 않는다.
# garak_map.csv 의 group 은 BOK 5/6단계 키(veg_top, veg_rest, fruit_top ...)다.
# 접두어로 농산물 하위 3종에 접는다. 'CHECK'(미분류)와 herb/agri_other 는 버린다.
_SUB_PREFIX = {"veg": "veg", "fruit": "fruit", "grain": "grain"}


def _sub_of(group: str) -> str | None:
    g = str(group).strip()
    for pre, sub in _SUB_PREFIX.items():
        if g == pre or g.startswith(pre + "_"):
            return sub
    return None
_BASE_DAYS = 60          # 제본스 기준기간 (지수 100 기준)


def _jevons(panel: pd.DataFrame) -> pd.Series:
    """품목별 일별 가격 -> 제본스 지수. 기준기간 가격이 있는 품목만 매칭한다."""
    base = panel.iloc[:_BASE_DAYS].median(skipna=True)
    base = base[base > 0]
    if len(base) < 3:
        return pd.Series(dtype=float)
    out = {}
    for t, row in panel.iterrows():
        common = base.index.intersection(row.dropna().index)
        if len(common) < 3:
            continue
        rel = (row[common] / base[common]).astype(float)
        rel = rel[(rel > 0.2) & (rel < 5.0)]
        if len(rel) >= 3:
            out[t] = 100.0 * float(np.exp(np.log(rel).mean()))
    return pd.Series(out).sort_index()


#: 과실 드라이버 = CPI 가중 연쇄지수 (2026-09-30).
#: 고정기준 제본스(_jevons)는 그날 거래된 품목 전부를 60일 기준가 대비로
#: 동일가중한다. 과실은 사과만 11개 품종이 계절 따라 들고 나고(아오리->홍로
#: ->부사), 그때마다 지수 수준이 품종 구성으로 뛴다. 2026-09 가락 과실지수가
#: 전월비 +8~14% 로 나온 것도 이 탓이 크다(공표 과실은 사과·배 출하 증가로 하락).
#: 대신 CPI 품목별(사과·배·귤…) 가중치로, 전일 대비 같은 품종끼리의 로그변화만
#: 연쇄한다. 7일 넘게 끊긴 품종은 재등장 첫날 쓰지 않는다(전년 대비 변화가
#: 섞이는 것 방지). 월별 과실 전월비 상관 0.03~0.25 -> 0.19~0.24.
#: 인과 백테스트 헤드라인 MAE 0.1862->0.1833 / 2023~ 0.1226->0.1199 /
#: 2024-01~2026-07 0.1085->0.1072 (세 구간 개선, DM 유의하진 않음).
#: 포도·딸기·참외는 가락 수집 목록에 없다(가중치 4.9 가 빠져 있음).
FRUIT_CPI_CHAIN = True
FRUIT_ITEMS = {  # CPI 품목: (2020기준 가중치, 가락 품목명 접두어)
    "사과": (2.3, ["사과 "]), "배": (0.7, ["배 "]), "복숭아": (1.0, ["복숭아"]),
    "귤": (1.8, ["감귤"]), "감": (0.5, ["단감", "감 "]),
    "수박": (1.0, ["수박", "복수박"]), "바나나": (0.8, ["바나나"]),
    "망고": (0.4, ["망고"]), "아보카도": (0.1, ["아보카도"]),
    "파인애플": (0.2, ["파인애플", "골드파인애플"]),
}


def _cpi_chain(panel: pd.DataFrame, items: dict, clip: float = 0.5,
               max_gap: int = 7) -> pd.Series:
    """품종별 일별 가격 -> CPI 품목가중 연쇄지수(첫날 100)."""
    cols = {k: [c for c in panel.columns if any(c.startswith(p) for p in pre)]
            for k, (_, pre) in items.items()}
    cols = {k: v for k, v in cols.items() if v}
    if len(cols) < 3:
        return pd.Series(dtype=float)
    lp = np.log(panel.where(panel > 0))
    prev = lp.iloc[0]
    last = pd.Series(panel.index[0], index=panel.columns).where(prev.notna())
    lv, idx = [0.0], [panel.index[0]]
    for t in panel.index[1:]:
        cur = lp.loc[t]
        prev = prev.mask(((t - last).dt.days > max_gap).fillna(True))
        num = den = 0.0
        for k, cs in cols.items():
            r = (cur[cs] - prev[cs]).dropna()
            if len(r):
                w = items[k][0]
                num += w * float(np.clip(r, -clip, clip).mean())
                den += w
        lv.append(lv[-1] + (num / den if den else 0.0))
        idx.append(t)
        prev = cur.combine_first(prev)
        last = last.where(cur.isna(), t)
    return 100.0 * np.exp(pd.Series(lv, index=idx))


def _cpi_chain_fast(panel: pd.DataFrame, items: dict, clip: float = 0.5,
                    max_gap: int = 7) -> pd.Series:
    """_cpi_chain 과 같은 정의의 벡터화판 (KAMIS 175계열에서 2분 -> 1초).

    계열별로 직전 관측 대비 로그변화(간격 max_gap 일 초과면 버림) -> clip ->
    CPI 품목 안에서 단순평균 -> 그날 관측된 품목의 가중평균 -> 누적.
    """
    cols = {k: [c for c in panel.columns if any(c.startswith(p) for p in pre)]
            for k, (_, pre) in items.items()}
    cols = {k: v for k, v in cols.items() if v}
    if len(cols) < 3:
        return pd.Series(dtype=float)
    idx = panel.index
    dl = {}
    for c in panel.columns:
        s = np.log(panel[c].where(panel[c] > 0)).dropna()
        d = s.diff()
        gap = pd.Series(s.index, index=s.index).diff().dt.days
        d[(gap > max_gap) | gap.isna()] = np.nan
        dl[c] = d.clip(-clip, clip)
    D = pd.DataFrame(dl).reindex(idx)
    num = pd.Series(0.0, index=idx)
    den = pd.Series(0.0, index=idx)
    for k, cs in cols.items():
        m = D[cs].mean(axis=1)
        w = items[k][0]
        num += (w * m).fillna(0.0)
        den += m.notna() * w
    step = (num / den.where(den > 0)).fillna(0.0)
    step.iloc[0] = 0.0
    return 100.0 * np.exp(step.cumsum())


def load_agri_subs() -> dict[str, pd.Series]:
    """cache/garak_items.csv + config/garak_map.csv -> {veg/fruit/grain: 일별지수}.

    둘 중 하나라도 없으면 빈 dict — 그러면 엔진이 합성지수(agri) 하나로 돈다.
    수집: python tools/fetch_garak_items.py  (이후 garak_map.csv 의 CHECK 채울 것)
    """
    pi, pm = CACHE / "garak_items.csv", CONFIG / "garak_map.csv"
    if not (pi.exists() and pm.exists()):
        return {}
    panel = pd.read_csv(pi, index_col=0, parse_dates=True, encoding="utf-8-sig")
    panel = panel[panel.index.notna()].astype(float).sort_index()
    mp = pd.read_csv(pm, encoding="utf-8-sig")
    out: dict[str, pd.Series] = {}
    for sub in ("veg", "fruit", "grain"):
        if sub == "fruit" and FRUIT_CPI_CHAIN:
            idx = _cpi_chain(panel, FRUIT_ITEMS)
            if len(idx) > 200:
                out[sub] = idx
            continue
        names = [n for n, g in zip(mp["garak_name"], mp["group"])
                 if _sub_of(g) == sub and n in panel.columns]
        if len(names) < 3:
            continue
        idx = _jevons(panel[names])
        if len(idx) > 200:
            out[sub] = idx
    return out


#: KAMIS 소매가격 -> CPI 품목가중 연쇄지수 (2026-10-01).
#: 가락(도매)과 달리 CPI 와 같은 소매 개념이고 포도·딸기·참외·키위·오렌지까지
#: 품목이 일대일로 대응한다. 수집: python tools/fetch_kamis.py
#: 값: CPI 품목 -> KAMIS item_name 후보 (정확히 같거나 '이름(' 으로 시작).
#: 가중치는 config/items_bok_levels.csv 에서 읽는다(손으로 적지 않는다).
KAMIS_MAP = {
    "fruit": {"사과": ["사과"], "배": ["배"], "복숭아": ["복숭아"], "포도": ["포도"],
              "감": ["단감", "감"], "귤": ["감귤", "귤"], "오렌지": ["오렌지"],
              "참외": ["참외"], "수박": ["수박"], "딸기": ["딸기"],
              "바나나": ["바나나"], "키위": ["참다래", "키위"],
              "블루베리": ["블루베리"], "망고": ["망고"], "체리": ["체리"],
              "아보카도": ["아보카도"], "파인애플": ["파인애플"],
              "아몬드": ["아몬드"], "밤": ["밤"]},
    "veg": {"배추": ["배추"], "상추": ["상추"], "시금치": ["시금치"],
            "양배추": ["양배추"], "미나리": ["미나리"], "깻잎": ["깻잎"],
            "부추": ["부추"], "무": ["무"], "열무": ["열무"], "당근": ["당근"],
            "감자": ["감자"], "고구마": ["고구마"], "콩나물": ["콩나물"],
            "버섯": ["느타리버섯", "팽이버섯", "새송이버섯", "양송이버섯"],
            "오이": ["오이"], "풋고추": ["풋고추"], "호박": ["호박", "애호박"],
            "가지": ["가지"], "토마토": ["토마토"], "파": ["파", "대파", "쪽파"],
            "양파": ["양파"], "마늘": ["깐마늘(국산)", "깐마늘", "마늘", "피마늘"],
            "브로콜리": ["브로콜리"], "파프리카": ["파프리카"]},
    "other": {"고춧가루": ["고춧가루"], "참깨": ["참깨"], "땅콩": ["땅콩"],
              "생강": ["생강"]},
    "grain": {"쌀": ["쌀"], "찹쌀": ["찹쌀"], "현미": ["현미"], "콩": ["콩"],
              "보리쌀": ["보리쌀", "보리"], "혼식곡": ["혼합곡", "혼식곡"]},
}
_KAMIS_L5 = {"fruit": "fruit", "veg": "veg", "other": "agri_other", "grain": "grain"}

#: KAMIS 축산(부류 500)·수산(600) 소매 -> CPI 품목 (2026-10-06).
#: 품목명 표기가 부류마다 달라(예: '소' + 품종 '한우 등심', '돼지' + '삼겹살')
#: 정규식으로 맞춘다. 값: (item_name 정규식, item+kind 포함 정규식, 제외 정규식).
#: 수집 후 `python tools/kamis_coverage.py` 로 어느 KAMIS 품목이 어디에 붙었는지,
#: 안 붙은 품목이 무엇인지 확인하고 여기를 고친다.
KAMIS_MAP_RE = {
    "livestock": {
        "국산쇠고기": (r"(쇠고기|소고기|소|한우)", r"한우|국산", r"수입|미국|호주|캐나다|뉴질랜드"),
        "수입쇠고기": (r"(쇠고기|소고기|소|수입\s*쇠고기|수입\s*소고기|수입소)",
                    r"수입|미국|호주|캐나다|뉴질랜드", None),
        "돼지고기": (r"(돼지고기|돼지)", None, r"수입|미국|캐나다|칠레|독일|스페인|네덜란드"),
        "닭고기": (r"(닭고기|닭)", None, r"수입|브라질"),
        "달걀": (r"(계란|달걀)", None, None),
    },
    "fish": {
        "갈치": (r"갈치", None, None),
        "명태": (r"(명태|동태)", None, None),
        "조기": (r"(조기|참조기)", None, None),
        "고등어": (r"고등어", None, None),
        "오징어": (r"(물오징어|오징어)", None, r"건오징어|마른"),
        "게": (r"(꽃게|게)", None, None),
        "굴": (r"굴", None, r"젓"),
        "조개": (r"(홍합|바지락|조개|가리비)", None, None),
        "전복": (r"전복", None, None),
        "새우": (r"(새우|흰다리새우|대하)", None, r"젓"),
        "마른멸치": (r"(건멸치|마른멸치|멸치)", None, r"액젓|젓"),
        "마른오징어": (r"(건오징어|마른오징어)", None, None),
        "낙지": (r"낙지", None, None),
        "김": (r"김", None, None),
        "미역": (r"(건미역|미역)", None, None),
    },
}


def _kamis_re_hit(df: pd.DataFrame, spec: tuple) -> pd.Series:
    """item_name 이 정규식과 (뒤에 '(' 나 공백·끝이 오게) 일치 + 품종 포함/제외."""
    name_re, inc, exc = spec
    nm = df["item_name"].astype(str).str.strip()
    txt = nm + " " + df["kind_name"].astype(str).fillna("")
    hit = nm.str.match(r"^" + name_re + r"(\(|\s|/|$)")
    if inc:
        hit &= txt.str.contains(inc, regex=True)
    if exc:
        hit &= ~txt.str.contains(exc, regex=True)
    return hit


def _kamis_match(name: str, cands: list[str]) -> bool:
    n = str(name).strip()
    return any(n == c or n.startswith(c + "(") for c in cands)


def kamis_panel() -> tuple[pd.DataFrame, dict] | None:
    """cache/kamis_retail.csv -> (일별 wide 패널, {sub: {CPI품목: (가중치, [접두어])}}).

    열 이름은 'CPI품목#KAMIS품목|품종코드|등급코드' — _cpi_chain 이 접두어로 묶는다.
    """
    f = CACHE / "kamis_retail.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f, dtype=str, encoding="utf-8")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "price"])
    df = df[df["price"] > 0]
    lv = pd.read_csv(CONFIG / "items_bok_levels.csv", encoding="utf-8-sig")
    wmap = dict(zip(lv["name"], lv["weight"]))
    keys, specs = [], {}
    for sub, mp in KAMIS_MAP.items():
        specs[sub] = {}
        for cpi, cands in mp.items():
            w = float(wmap.get(cpi, np.nan))
            if not np.isfinite(w) or w <= 0:
                continue
            hit = df["item_name"].map(lambda n: _kamis_match(n, cands))
            if not hit.any():
                continue
            sel = df[hit]
            k = (cpi + "#" + sel["item_name"].str.strip() + "|" + sel["kind_code"].astype(str)
                 + "|" + sel["rank_code"].astype(str))
            keys.append(pd.DataFrame({"date": sel["date"], "key": k, "price": sel["price"]}))
            specs[sub][cpi] = (w, [cpi + "#"])
    for sub, mp in KAMIS_MAP_RE.items():
        specs[sub] = {}
        for cpi, spec in mp.items():
            w = float(wmap.get(cpi, np.nan))
            if not np.isfinite(w) or w <= 0:
                continue
            hit = _kamis_re_hit(df, spec)
            if not hit.any():
                continue
            sel = df[hit]
            k = (cpi + "#" + sel["item_name"].str.strip() + "|" + sel["kind_code"].astype(str)
                 + "|" + sel["rank_code"].astype(str))
            keys.append(pd.DataFrame({"date": sel["date"], "key": k, "price": sel["price"]}))
            specs[sub][cpi] = (w, [cpi + "#"])
    if not keys:
        return None
    long = pd.concat(keys, ignore_index=True)
    panel = long.pivot_table(index="date", columns="key", values="price", aggfunc="mean")
    return panel.sort_index(), specs


def load_kamis_subs() -> dict[str, pd.Series]:
    """{fruit/veg/other/grain: KAMIS 소매 CPI가중 연쇄지수}. 캐시 없으면 빈 dict."""
    kp = kamis_panel()
    if kp is None:
        return {}
    panel, specs = kp
    out = {}
    for sub, items in specs.items():
        if len(items) < 3:
            continue
        idx = _cpi_chain_fast(panel, items, max_gap=10)
        if len(idx) > 200:
            out[sub] = idx
    return out


from ..data import SAMPLE_START          # 학습 표본 시작월 (bokml/data.py)


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(CACHE / "kosis_cpi.csv", encoding="utf-8")
    c0 = df.columns[0]
    df[c0] = pd.to_datetime(df[c0])
    out = df.set_index(c0).sort_index().astype(float)
    return out.loc[SAMPLE_START:] if SAMPLE_START else out
