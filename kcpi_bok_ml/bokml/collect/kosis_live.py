"""실데이터 수집기 — KOSIS CPI · 오피넷 유가 · 가락 농산물.

출처
----
kcpi_nowcast_python_v3 의 `kcpi/sources/live.py` 를 **이 저장소로 흡수한
사본** 이다(2026-09-02). v3 폴더에 의존해 매일 캐시를 얻어오던 구조를
없애기 위해 가져왔다. 원본은 _archive 에 보관돼 있다.

바꾼 것은 두 가지뿐이다.
  1. CACHE 를 cwd 상대경로에서 저장소 절대경로로
  2. .env 를 저장소 루트에서 읽도록

인증키는 .env 에서 읽는다.

    KOSIS_KEY=...          # kosis.kr 오픈API, 자동승인
    ECOS_KEY=...           # ecos.bok.or.kr
    OPINET_KEY=...         # opinet.co.kr 오픈API 신청
    KAMIS_CERT_KEY=...     # (2026-08-31 결정: KAMIS 는 쓰지 않는다)
    KAMIS_CERT_ID=...

중요: 응답 파싱은 각 기관 문서 기준이다. 스키마가 바뀌면 probe 로 원본을
찍어보고 _parse_* 만 고칠 것.

오프라인/사내망 대비: 각 fetch 함수는 cache/ 아래 CSV 가 있으면 그것을
우선 쓴다. 망이 막힌 환경에서는 CSV 만 떨궈 주면 동작한다.
"""
from __future__ import annotations

import json
import os
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache"
CACHE.mkdir(exist_ok=True)

# 캐시 만료. 예전에는 파일이 있으면 무조건 그걸 썼다. 그래서 매일 도는
# 스케줄 작업이 첫날 받은 데이터를 영원히 재사용하며 같은 숫자를 뱉었다.
# 실제로 겪은 버그다. 오프라인 환경 대비로, 갱신에 실패하면 낡은
# 캐시라도 쓰되 경고를 남긴다.
DAILY_MAX_AGE_H = 12.0


def _age_hours(f: pathlib.Path) -> float:
    import time
    return (time.time() - f.stat().st_mtime) / 3600.0


def _forced() -> bool:
    """KCPI_FORCE_REFRESH=1 이면 캐시를 무시하고 무조건 갱신한다."""
    return os.environ.get("KCPI_FORCE_REFRESH", "") == "1"


def _offline() -> bool:
    """KCPI_OFFLINE=1 이면 네트워크를 시도하지 않고 기존 캐시를 쓴다."""
    return os.environ.get("KCPI_OFFLINE", "") == "1"


def _fresh_daily(f: pathlib.Path) -> bool:
    if _offline():
        return f.exists()
    return (not _forced()) and f.exists() and _age_hours(f) < DAILY_MAX_AGE_H


def _fresh_monthly(f: pathlib.Path) -> bool:
    """월별 CPI 캐시: 마지막 수록월이 '직전월' 이상이면 최신."""
    if _offline():
        return f.exists()
    if _forced() or not f.exists():
        return False
    try:
        idx = pd.read_csv(f, index_col=0, parse_dates=True).index
    except Exception:
        return False
    if len(idx) == 0:
        return False
    today = pd.Timestamp.today().normalize()
    # 당월 CPI는 익월 초에 공표된다. 직전월이 들어와 있으면 최신으로 본다.
    want = (today.replace(day=1) - pd.DateOffset(months=1))
    return idx.max() >= want

# DT_1J22112 = 품목별 소비자물가지수(품목성질별). C1=시도별, C2=품목별(481).
# 주의: DT_1J22003 은 시도별 '총지수' 표라 품목 축이 없다. 예전에 여기를
# 쓰다가 0품목이 나왔다.
KOSIS_CPI_TBL = "DT_1J22112"
KOSIS_NATIONWIDE = "T10"          # C1 코드: 전국

# 공표 가중치 표는 아직 미확인. P2_6(물가) 목록에 별도 가중치 표가 없어
# init-items 의 weight 열은 결측으로 남는다.
KOSIS_WEIGHT_TBL = "DT_1J22112"


def _read_text_any(p: pathlib.Path) -> str:
    """UTF-8 우선, 안 되면 cp949, 그래도 안 되면 깨진 바이트를 버리고 읽는다.

    .env 는 사람이 메모장으로 편집하는 파일이라 인코딩이 섞인다. 여기서
    죽으면 수집 전체가 멈추므로 최대한 살려서 읽는다.
    """
    b = p.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp949"):
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            continue
    return b.decode("utf-8", errors="ignore")


def ensure_writable(path: pathlib.Path) -> None:
    """윈도우 '읽기 전용' 속성을 걷어낸다.

    압축을 풀거나 `shutil.copy2` 로 복사한 파일은 읽기 전용 속성을 그대로
    물려받는다. 그러면 `to_csv` 가 PermissionError 로 죽는데, 원인이
    파일 잠금인지 권한인지 메시지만 봐서는 알기 어렵다 (실제로 겪은 버그 —
    캐시 4개가 v3 에서 복사돼 오면서 읽기 전용이었다).

    파일이 실제로 다른 프로그램(엑셀 등)에 열려 있으면 이걸 해도 안 되므로,
    그 경우는 호출부에서 안내 메시지로 구분해 준다.
    """
    import stat
    if not path.exists():
        return
    try:
        path.chmod(path.stat().st_mode | stat.S_IWRITE)
    except OSError:
        pass


def _env(key: str) -> str | None:
    if not os.environ.get(key):
        envf = ROOT / ".env"
        if envf.exists():
            # 인코딩을 명시하지 않으면 파이썬이 **OS 기본 인코딩** 으로 읽는다.
            # 한국어 윈도우에서는 cp949 라서, 한글 주석이 한 줄만 있어도
            # UnicodeDecodeError 로 수집이 통째로 죽는다 (실제로 겪은 버그).
            for line in _read_text_any(envf).splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())
    return os.environ.get(key)


def _get(url: str, params: dict, timeout: int = 30):
    import requests
    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return r


def probe(source: str) -> None:
    """응답 원본을 그대로 출력. 스키마 대조용. 파싱 고치기 전에 먼저 실행."""
    try:
        if source == "kosis":
            r = _get("https://kosis.kr/openapi/Param/statisticsParameterData.do",
                     {"method": "getList", "apiKey": _env("KOSIS_KEY"),
                      "itmId": "T+", "objL1": "ALL", "format": "json",
                      "jsonVD": "Y", "prdSe": "M", "newEstPrdCnt": "2",
                      "orgId": "101", "tblId": KOSIS_CPI_TBL})
        elif source == "opinet":
            r = _get("https://www.opinet.co.kr/api/avgRecentPrice.do",
                     {"code": _env("OPINET_KEY"), "out": "json", "prodcd": "B027"})
        elif source == "kamis":
            r = _get("https://www.kamis.or.kr/service/price/xml.do",
                     {"action": "dailyPriceByCategoryList",
                      "p_cert_key": _env("KAMIS_CERT_KEY"),
                      "p_cert_id": _env("KAMIS_CERT_ID"),
                      "p_returntype": "json", "p_product_cls_code": "01",
                      "p_item_category_code": "100"})
        elif source == "garak":
            d = pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
            r = _get(GARAK_BASE,
                     _garak_params(GARAK_DAILY_DATAID, GARAK_DAILY_ID,
                                   p_ymd=d.strftime("%Y%m%d"),
                                   p_jymd=(d - pd.Timedelta(days=1)).strftime("%Y%m%d"),
                                   p_jjymd=(d - pd.DateOffset(years=1)).strftime("%Y%m%d"),
                                   d_cd="2", p_pos_gubun="1", pum_nm="",
                                   pagesize="5"))
        elif source == "garak5":
            y = pd.Timestamp.today().year
            r = _get(GARAK_BASE,
                     _garak_params(GARAK_HIST_DATAID, GARAK_HIST_ID,
                                   p_fymd=f"{y}0101", p_tymd=f"{y}1231",
                                   p_pum_cd="15100", p_unit_qty="10",
                                   p_unit_cd="01", p_grade="0",
                                   d_cd="2", p_pos_gubun="1", pagesize="500"))
        elif source == "ecos":
            key = _env("ECOS_KEY")
            r = _get(f"https://ecos.bok.or.kr/api/StatisticSearch/{key}/json/kr/1/5/901Y009/M/202401/202412", {})
        else:
            raise ValueError(source)
        txt = r.text[:2000]
        print(f"--- {source} status={r.status_code} ---")
        print(txt)
    except Exception as e:
        print(f"[{source}] 실패: {type(e).__name__}: {e}")
        print("사내망에서 차단된 경우 cache/ 에 CSV를 직접 넣고 "
              "load_live(offline=True) 로 진행할 것.")


# ------------------------------------------------------------------ KOSIS
def fetch_cpi_items(start: str = "201501", end: str | None = None
                    ) -> pd.DataFrame:
    """품목별 CPI 지수. 반환: index=월, columns=품목명.

    소계 항목은 제외한다. DT_1J22112 의 C2 에는 개별 품목 외에
    '총지수' 와 '(농산물)곡물' 류의 성질 하위 소계가 섞여 있어서,
    그대로 두면 라스파이레스 집계에서 중복 계상된다.
    """
    f = CACHE / "kosis_cpi.csv"
    if _fresh_monthly(f):
        return _drop_aggregates(pd.read_csv(f, index_col=0, parse_dates=True))
    key = _env("KOSIS_KEY")
    if not key:
        if f.exists():
            print("[경고] KOSIS_KEY 없음. 낡은 캐시를 그대로 쓴다.")
            return _drop_aggregates(pd.read_csv(f, index_col=0,
                                                parse_dates=True))
        raise RuntimeError("KOSIS_KEY 없음. .env 설정 또는 cache/kosis_cpi.csv 준비")
    end = end or pd.Timestamp.today().strftime("%Y%m")

    # 481품목 x 130여개월은 한 번에 받으면 잘릴 수 있어 연 단위로 끊는다.
    y0, y1 = int(start[:4]), int(end[:4])
    parts = []
    for y in range(y0, y1 + 1):
        s = max(f"{y}01", start)
        e = min(f"{y}12", end)
        r = _get("https://kosis.kr/openapi/Param/statisticsParameterData.do",
                 {"method": "getList", "apiKey": key, "itmId": "ALL",
                  "objL1": KOSIS_NATIONWIDE, "objL2": "ALL",
                  "format": "json", "jsonVD": "Y", "prdSe": "M",
                  "startPrdDe": s, "endPrdDe": e,
                  "orgId": "101", "tblId": KOSIS_CPI_TBL})
        js = r.json()
        if isinstance(js, dict):          # err 30 = 해당 기간 자료 없음
            continue
        parts.append(_parse_kosis(js, cls="C2_NM"))
    if not parts and f.exists():
        print("[경고] KOSIS 갱신 실패. 낡은 캐시를 그대로 쓴다.")
        return _drop_aggregates(pd.read_csv(f, index_col=0, parse_dates=True))
    if not parts:
        raise RuntimeError("KOSIS 응답 없음. probe('kosis') 로 확인할 것")
    df = pd.concat(parts).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    ensure_writable(f)
    df.to_csv(f)                      # 캐시는 원본 그대로 남긴다
    return _drop_aggregates(df)


# 2020년 기준 공식 458개 대표품목에는 포함되지 않는 KOSIS 집계/보조지수.
# 기존 코드는 총지수와 '(농산물)...' 5개만 제거해 476개가 남았고,
# 이 중 18개 집계지수가 대표품목처럼 섞였다. 공식 458개 master와 맞추기
# 위해 명시적으로 제외한다.
KOSIS_NONLEAF = {
    "총지수", "가공식품", "개인서비스", "공공서비스", "공업제품",
    "기타", "내구재", "농축수산물", "석유류", "섬유제품", "수산물",
    "외식", "외식제외", "의약품", "전기 · 가스 · 수도", "집세",
    "축산물", "출판물", "화장품",
}

def _drop_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """공식 458개 대표품목이 아닌 총지수/집계지수 제거."""
    drop = [c for c in df.columns
            if str(c).strip() in KOSIS_NONLEAF or str(c).startswith("(")]
    if drop:
        print(f"[집계항목 제외] {len(drop)}개: {drop}")
    return df.drop(columns=drop)


def _parse_kosis(js, cls: str = "C1_NM") -> pd.DataFrame:
    """KOSIS JSON -> wide DataFrame.

    표준 필드: PRD_DE(기간), DT(값), 그리고 분류축 하나.
    cls 로 어느 축을 컬럼으로 펼칠지 고른다.
      - DT_1J22112: C1=시도별, C2=품목별  -> cls="C2_NM"
    스키마가 다르면 여기만 고치면 된다.
    """
    if isinstance(js, dict) and "err" in js:
        raise RuntimeError(f"KOSIS 오류: {js}")
    rec = pd.DataFrame(js)
    need = {"PRD_DE", cls, "DT"}
    if not need.issubset(rec.columns):
        raise RuntimeError(f"KOSIS 스키마 불일치. 받은 컬럼: {list(rec.columns)}. "
                           "probe('kosis') 로 원본 확인 후 _parse_kosis 수정")
    rec["DT"] = pd.to_numeric(rec["DT"], errors="coerce")
    out = rec.pivot_table(index="PRD_DE", columns=cls, values="DT",
                          aggfunc="first")
    out.index = pd.to_datetime(out.index, format="%Y%m")
    return out.sort_index()


# ------------------------------------------------- 성질 패널 / 가중치 복원
# KOSIS 는 품목별 가중치를 공표하지 않는다. 대신 공표 성질지수와 총지수
# 사이의 라스파이레스 항등식이 과대결정계라, 가중치를 '추정'이 아니라
# '복원'할 수 있다. 최근 36개월 창으로 NNLS + 합=1000 제약.
#
# 검증(2026-08 캐시 기준): 복원 가중치로 총지수를 재구성했을 때
#   최근 24개월 전월비 평균절대오차 0.0039%p  (실제 전월비 sd 0.330%p)
#
# 한계 — 반드시 알고 쓸 것:
#   1) 공업제품 내부(가공식품/석유류/잔여) 분해만 적합도가 나쁘다.
#      잔여 지수가 공표되지 않아 동일가중 근사를 썼다. 헤드라인은
#      항등식 역산으로 정확하지만, 이 셋 사이의 기여도 배분은 못 믿는다.
#   2) 집세와 공공서비스는 서로 공선성이 높아 개별 배분이 불안정하다.
#   3) 공표 가중치를 구하면 즉시 교체할 것.
AGRI_SUB = ["(농산물)곡물", "(농산물)과실", "(농산물)채소", "(농산물)기타농산물"]
L1_COMP = ["농축수산물", "공업제품", "전기 · 가스 · 수도",
           "집세", "공공서비스", "개인서비스"]


def _nnls_share(df: pd.DataFrame, target: str, parts: list[str],
                total: float):
    from scipy.optimize import nnls
    X = np.column_stack([df[p].values for p in parts])
    w, _ = nnls(X, df[target].values * total)
    if w.sum() <= 0:
        raise RuntimeError(f"가중치 복원 실패: {target}")
    return w * total / w.sum()


def recover_nature(raw: pd.DataFrame, items: pd.DataFrame,
                   window: int = 36):
    """공표 지수에서 11성질 패널과 가중치를 복원한다.

    raw: 집계항목이 아직 남아있는 원본 CPI 패널 (캐시 그대로).
    반환: (nature_panel, nature_weights)
    """
    need = set(L1_COMP + AGRI_SUB) | {"총지수", "축산물", "수산물",
                                      "외식", "외식제외", "가공식품", "석유류"}
    miss = need - set(raw.columns)
    if miss:
        raise RuntimeError(f"성질 복원에 필요한 공표지수 없음: {sorted(miss)}")

    d = raw.iloc[-window:]
    w1 = dict(zip(L1_COMP, _nnls_share(d, "총지수", L1_COMP, 1000.0)))
    ag = _nnls_share(d, "농축수산물",
                     AGRI_SUB + ["축산물", "수산물"], w1["농축수산물"])
    pers = _nnls_share(d, "개인서비스", ["외식", "외식제외"], w1["개인서비스"])

    # 공업제품 잔여: 공표 지수가 없어 동일가중 품목평균으로 근사해 가중치만 뽑고,
    # 지수 자체는 항등식에서 역산한다(헤드라인 정합성 보장).
    n2n = dict(zip(items["name"], items["nature"]))
    agg_names = need | set(AGRI_SUB) | {"내구재", "상품", "서비스"}
    ind = [c for c in raw.columns
           if c not in agg_names and n2n.get(c) == "공업제품"]
    if not ind:
        raise RuntimeError("공업제품 leaf 품목을 못 찾음")
    proxy = d[ind].mean(axis=1).rename("_proxy")
    wi = _nnls_share(pd.concat([d[["공업제품", "가공식품", "석유류"]], proxy],
                               axis=1),
                     "공업제품", ["가공식품", "석유류", "_proxy"],
                     w1["공업제품"])

    aw = ag[:4]
    agri = (raw[AGRI_SUB].values @ aw) / aw.sum()
    resid = (w1["공업제품"] * raw["공업제품"].values
             - wi[0] * raw["가공식품"].values
             - wi[1] * raw["석유류"].values) / wi[2]

    panel = pd.DataFrame({
        "농산물": agri, "축산물": raw["축산물"], "수산물": raw["수산물"],
        "전기가스수도": raw["전기 · 가스 · 수도"], "집세": raw["집세"],
        "공공서비스": raw["공공서비스"], "외식": raw["외식"],
        "개인서비스": raw["외식제외"], "가공식품": raw["가공식품"],
        "석유류": raw["석유류"], "공업제품": resid}, index=raw.index)
    weights = pd.Series({
        "농산물": aw.sum(), "축산물": ag[4], "수산물": ag[5],
        "전기가스수도": w1["전기 · 가스 · 수도"], "집세": w1["집세"],
        "공공서비스": w1["공공서비스"], "외식": pers[0],
        "개인서비스": pers[1], "가공식품": wi[0], "석유류": wi[1],
        "공업제품": wi[2]})

    if (panel <= 0).any().any():
        raise RuntimeError("복원된 성질지수에 0 이하 값이 있다. 확인 필요")

    rec = (panel * weights).sum(axis=1) / weights.sum()
    err = ((rec.pct_change() - raw["총지수"].pct_change()).abs() * 100
           ).iloc[-24:].mean()
    print(f"[가중치 복원] 11성질, 합계 {weights.sum():.1f}‰, "
          f"총지수 재구성 전월비 오차 {err:.4f}%p (최근 24개월)")
    if err > 0.05:
        print("[경고] 재구성 오차가 크다. 복원 가중치를 신뢰하지 말 것.")
    return panel, weights


def fetch_weights() -> pd.Series:
    """품목별 공표 가중치(‰)."""
    f = CACHE / "kosis_weights.csv"
    if f.exists():
        s = pd.read_csv(f, index_col=0).iloc[:, 0]
        return s
    key = _env("KOSIS_KEY")
    if not key:
        raise RuntimeError("KOSIS_KEY 없음")
    r = _get("https://kosis.kr/openapi/Param/statisticsParameterData.do",
             {"method": "getList", "apiKey": key, "itmId": "T+",
              "objL1": "ALL", "format": "json", "jsonVD": "Y", "prdSe": "Y",
              "newEstPrdCnt": "1", "orgId": "101", "tblId": KOSIS_WEIGHT_TBL})
    df = _parse_kosis(r.json())
    s = df.iloc[-1]
    ensure_writable(f)
    s.to_csv(f)
    return s


# ------------------------------------------------------------------ 오피넷
OPINET_BOOTSTRAP = "주유소_평균판매가격_제품별.csv"


def _opinet_bootstrap() -> pd.Series:
    """오피넷 국내유가통계 CSV(수동 다운로드)를 읽는다.

    무료 API 는 최근 5일이 상한이라 전가 커널 회귀에 필요한 36개월을
    못 채운다. 웹 화면의 '평균판매가격 > 제품별 > 일간' CSV 를
    cache/ 에 넣어두면 히스토리로 쓴다. 일회성이며, 이후는 API 가
    매일 이어받는다.
    """
    p = CACHE / OPINET_BOOTSTRAP
    if not p.exists():
        return pd.Series(dtype=float)
    for enc in ("cp949", "utf-8-sig", "utf-8"):
        try:
            df = pd.read_csv(p, encoding=enc)
            break
        except Exception:
            df = None
    if df is None or df.empty:
        print(f"[경고] {OPINET_BOOTSTRAP} 를 읽지 못했다")
        return pd.Series(dtype=float)
    dcol = df.columns[0]
    pcol = next((c for c in df.columns if "보통휘발유" in str(c)), None)
    if pcol is None:
        print(f"[경고] {OPINET_BOOTSTRAP} 에 '보통휘발유' 열이 없다: "
              f"{list(df.columns)}")
        return pd.Series(dtype=float)
    dt = pd.to_datetime(
        df[dcol].astype(str).str.replace("년", "-", regex=False)
                .str.replace("월", "-", regex=False)
                .str.replace("일", "", regex=False).str.strip(),
        errors="coerce")
    s = pd.Series(pd.to_numeric(df[pcol], errors="coerce").values, index=dt)
    s = s[(s > 0)].dropna().sort_index()
    s = s[~s.index.duplicated(keep="last")]
    if len(s):
        print(f"[유가 부트스트랩] {len(s)}일 "
              f"{s.index.min():%Y-%m-%d}~{s.index.max():%Y-%m-%d}")
    return s


# 오피넷 제품코드. avgRecentPrice.do 는 prodcd 를 바꾸면 제품별로 준다.
# 예전에는 보통휘발유(B027) 하나만 API 로 받고 경유·등유는 웹에서 수동
# 내려받기에 의존했다. 그래서 제품별 파일이 25일씩 밀렸고, 그동안 경유·
# 등유는 보통휘발유 비율로 연장 추정됐다 — 경유 dYoY MAE 13.9 로
# 품목군 중 최악이었다 (2026-09-04 진단).
OPINET_PRODUCTS = {
    "gasoline":         "B027",   # 보통휘발유
    "gasoline_premium": "B034",   # 고급휘발유
    "diesel":           "D047",   # 자동차용 경유
    "kerosene":         "C004",   # 실내등유
    "lpg":              "K015",   # 자동차용 부탄 (CPI 자동차용LPG, 2026-10-06 추가)
}

#: 오피넷 웹 '평균판매가격 > 제품별 > 일간' CSV 의 열 이름 -> 캐시 열.
#: 웹에서는 2008년부터 내려받을 수 있다. API 는 최근 7일뿐이라
#: 과거 히스토리는 이 CSV 로만 채울 수 있다 (2026-10-06).
OPINET_WEB_COLS = {
    "고급휘발유": "gasoline_premium", "보통휘발유": "gasoline",
    "자동차용경유": "diesel", "경유": "diesel",
    "실내등유": "kerosene", "등유": "kerosene",
    "자동차용부탄": "lpg", "부탄": "lpg",
}


def _opinet_products_bootstrap() -> pd.DataFrame:
    """수동 내려받은 오피넷 제품별 일간 CSV -> 제품별 열 DataFrame.

    cache/ 의 OPINET_BOOTSTRAP 파일과 cache/opinet_hist*.csv 를 모두 읽는다
    (기간을 나눠 여러 번 받아도 된다). 날짜 형식 '2021년01월01일' 처리.
    """
    files = [CACHE / OPINET_BOOTSTRAP] + sorted(CACHE.glob("opinet_hist*.csv"))
    parts = []
    for p in files:
        if not p.exists():
            continue
        df = None
        for enc in ("cp949", "utf-8-sig", "utf-8"):
            try:
                df = pd.read_csv(p, encoding=enc)
                break
            except Exception:                            # noqa: BLE001
                df = None
        if df is None or df.empty:
            print(f"  [경고] {p.name} 를 읽지 못했다")
            continue
        dt = pd.to_datetime(
            df[df.columns[0]].astype(str).str.replace("년", "-", regex=False)
            .str.replace("월", "-", regex=False).str.replace("일", "", regex=False)
            .str.strip(), errors="coerce")
        got = {}
        for c in df.columns[1:]:
            key = OPINET_WEB_COLS.get(str(c).replace(" ", "").strip())
            if key and key not in got:
                v = pd.to_numeric(df[c].astype(str).str.replace(",", ""), errors="coerce")
                got[key] = pd.Series(v.values, index=dt)
        if not got:
            print(f"  [경고] {p.name}: 제품 열을 못 찾았다 {list(df.columns)}")
            continue
        x = pd.DataFrame(got)
        x = x[x.index.notna()]
        x = x.where(x > 0)
        parts.append(x)
        print(f"  [오피넷 웹 CSV] {p.name}: {len(x)}일 {x.index.min():%Y-%m-%d}~"
              f"{x.index.max():%Y-%m-%d} {list(x.columns)}")
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts).sort_index()
    return out[~out.index.duplicated(keep="last")]


def _opinet_recent(key: str, prodcd: str) -> pd.Series | None:
    """avgRecentPrice.do 한 제품. 최근 7일치만 준다."""
    try:
        r = _get("https://www.opinet.co.kr/api/avgRecentPrice.do",
                 {"code": key, "out": "json", "prodcd": prodcd})
        rows = r.json().get("RESULT", {}).get("OIL", [])
    except Exception:                                    # noqa: BLE001
        return None
    if not rows:
        return None
    df = pd.DataFrame(rows)
    dcol = next((c for c in df.columns if c.upper() in ("DATE", "TRADE_DT")), None)
    pcol = next((c for c in df.columns if c.upper() in ("PRICE", "AVG_PRICE")), None)
    if dcol is None or pcol is None:
        return None
    return pd.Series(pd.to_numeric(df[pcol]).values,
                     index=pd.to_datetime(df[dcol], format="%Y%m%d")).sort_index()


def fetch_opinet_products() -> pd.DataFrame:
    """제품별 일별 평균가 -> cache/opinet_products.csv (누적 병합).

    API 가 최근 7일만 주므로 **매일 돌려야 이어진다.** 기존 캐시와 합치되
    같은 날짜는 새 값을 우선한다. 과거 공백은 오피넷 웹의
    '평균판매가격 > 제품별 > 일간' CSV 를 수동으로 넣어 메운다.
    """
    f = CACHE / "opinet_products.csv"
    key = _env("OPINET_KEY")
    if not key:
        if f.exists():
            print("  [경고] OPINET_KEY 없음. 제품별 캐시를 그대로 둔다.")
            return pd.read_csv(f, index_col=0, parse_dates=True)
        raise RuntimeError("OPINET_KEY 없음")
    got = {}
    for name, code in OPINET_PRODUCTS.items():
        s = _opinet_recent(key, code)
        if s is None or s.empty:
            print(f"  [안내] {name}({code}): 응답 없음 — 제품코드 확인")
            continue
        got[name] = s
        print(f"  {name:18s} {len(s)}일  {s.index[0]:%Y-%m-%d}~{s.index[-1]:%Y-%m-%d}")
    if not got:
        raise RuntimeError("오피넷 제품별 응답이 모두 비었다")
    new = pd.DataFrame(got).sort_index()
    boot = _opinet_products_bootstrap()
    if len(boot):
        # API 값이 우선, 웹 CSV 는 비어 있는 날짜·제품만 채운다
        new = new.combine_first(boot)
    if f.exists():
        old = pd.read_csv(f, index_col=0, parse_dates=True)
        n0 = len(old)
        new = new.combine_first(old).sort_index()
        new.update(pd.DataFrame(got))
        print(f"  병합: 기존 {n0}행 -> {len(new)}행")
    new.index.name = "date"          # 기존 파일 헤더와 맞춘다
    ensure_writable(f)
    new.to_csv(f)
    return new


def fetch_opinet(days: int = 400) -> pd.Series:
    """전국 일별 평균 휘발유 가격."""
    f = CACHE / "opinet_daily.csv"
    if _fresh_daily(f):
        return pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
    key = _env("OPINET_KEY")
    if not key:
        if f.exists():
            print("[경고] OPINET_KEY 없음. 낡은 유가 캐시를 쓴다.")
            return pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
        raise RuntimeError("OPINET_KEY 없음 또는 cache/opinet_daily.csv 준비")
    r = _get("https://www.opinet.co.kr/api/avgRecentPrice.do",
             {"code": key, "out": "json", "prodcd": "B027"})
    js = r.json()
    rows = js.get("RESULT", {}).get("OIL", [])
    if not rows:
        raise RuntimeError(f"오피넷 응답 비어있음: {str(js)[:300]}")
    df = pd.DataFrame(rows)
    dcol = next((c for c in df.columns if c.upper() in ("DATE", "TRADE_DT")), None)
    pcol = next((c for c in df.columns if c.upper() in ("PRICE", "AVG_PRICE")), None)
    if dcol is None or pcol is None:
        raise RuntimeError(f"오피넷 스키마 불일치: {list(df.columns)}")
    s = pd.Series(pd.to_numeric(df[pcol]).values,
                  index=pd.to_datetime(df[dcol], format="%Y%m%d"), name="oil")
    s = s.sort_index()

    # avgRecentPrice 는 최근 7일만 준다. 예전에는 이걸 그대로 덮어써서
    # 캐시가 영원히 7일치였고, 전가 커널 브리지가 회귀할 히스토리가
    # 없어 LAPACK 특이행렬 경고가 났다. 기존 캐시와 합쳐 누적한다.
    if f.exists():
        try:
            old = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
            s = pd.concat([old, s])
            s = s[~s.index.duplicated(keep="last")].sort_index()
        except Exception:
            pass
    # 수동 다운로드 히스토리를 앞에 붙인다. API 값이 항상 우선.
    boot = _opinet_bootstrap()
    if len(boot):
        s = pd.concat([boot, s])
        s = s[~s.index.duplicated(keep="last")].sort_index()

    # pandas 3.0 에서 Series.last() 가 제거됐다. 인덱스로 직접 자른다.
    # days 는 API 누적분만 자르기 위한 값이었는데, 히스토리를 붙인
    # 뒤에는 잘라내면 커널 회귀용 과거가 날아간다. 전체를 남긴다.
    s.name = "oil"
    ensure_writable(f)
    s.to_csv(f)
    return s


# ------------------------------------------------------------- 가락시장
# 서울시농수산식품공사 공공데이터. KAMIS 대체 농산물 일별 피드.
#   data52 = (신)유통정보 주요 품목 가격  (하루치, 품목/등급/단위별 평균가)
#   data53 = (신)유통정보 품목별 최근 5개년 가격 (히스토리용, 미구현)
#
# 인증은 id/passwd 를 쿼리스트링에 싣는 방식이다. 평문 http 이므로
# 사내망 프록시 로그에 남을 수 있다. 값은 .env 에서만 읽고 절대
# 소스나 로그에 찍지 않는다.
#
# 주의: 아직 실응답을 못 봤다. 반드시 `python cli.py probe --source garak`
# 로 원본을 먼저 확인하고 _parse_garak_day 를 대조할 것.
GARAK_BASE = "http://www.garak.co.kr/homepage/publicdata/dataJsonOpen.do"
GARAK_DAILY_DATAID = "data52"
GARAK_DAILY_ID = "10875"          # data52 전용 (문서상 수정불가)
GARAK_HIST_DATAID = "data53"      # 품목별 최근 5개년 가격
GARAK_HIST_ID = "10876"
GARAK_HIST_ITEMS = 60             # 히스토리를 받아올 상위 품목 수
BASE_DAYS = 60                    # 고정기준 지수의 기준기간(일)
GARAK_MIN_MATCHED = 50            # 이보다 적게 매칭되면 그날은 결측 처리


def _garak_params(dataid: str, gid: str, **extra) -> dict:
    pw = _env("GARAK_PW")
    if not pw:
        raise RuntimeError("GARAK_PW 없음. .env 에 넣을 것")
    p = {"id": _env("GARAK_ID") or gid, "passwd": pw, "dataid": dataid,
         "pagesize": "500", "pageidx": "1", "portal.templet": "false"}
    p.update(extra)
    return p


def _garak_page(dataid: str, gid: str, **extra) -> list:
    """한 페이지 호출 -> row 리스트.

    실응답 확인(2026-08-07): {"resultData":[{...}, ...]}
    휴장일에는 JSON 이 아니라 빈 본문/HTML 이 와서 파싱이 깨진다.
    """
    r = _get(GARAK_BASE, _garak_params(dataid, gid, **extra))
    try:
        js = r.json()
    except Exception:
        r.encoding = "euc-kr"
        try:
            js = json.loads(r.text)
        except Exception:
            return []                      # 휴장일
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


def _garak_rows(dataid: str, gid: str, page_size: int = 500,
                max_pages: int = 20, **extra) -> list:
    """페이지를 끝까지 훑어 전체 row 를 모은다.

    pagesize 상한이 문서에 없어서(코드값 조회만 10개 제한) 실제 반환
    개수로 판단한다. 한 페이지가 꽉 차 오면 다음 페이지를 더 본다.
    """
    out: list = []
    for page in range(1, max_pages + 1):
        rows = _garak_page(dataid, gid, pagesize=str(page_size),
                           pageidx=str(page), **extra)
        if not rows:
            break
        out.extend(rows)
        if len(rows) < page_size:
            break
    return out


def _parse_garak_day(rows: list) -> pd.Series:
    """하루치 rows -> Series[key -> price].

    주의: 문서에는 UNIT_QTY 가 '거래수량'이라고 돼 있지만 실응답은
    포장 규격(예: "  10" = 10키로상자)이다. **거래량 정보가 없다.**
    따라서 가치가중이 불가능하고, 기초지수 표준인 제본스(기하평균)를
    쓴다. 거래량이 생기면 라스파이레스로 바꿀 것.
    """
    need = {"PUM_CD", "AV_P_A"}
    df = pd.DataFrame(rows)
    if df.empty or not need.issubset(df.columns):
        raise RuntimeError(
            f"가락 스키마 불일치. 받은 컬럼: {list(df.columns)[:15]}. "
            "probe('garak') 로 원본 확인 후 _parse_garak_day 수정")
    for c in ("GRADE_CD", "UNIT_CD"):
        if c not in df.columns:
            df[c] = ""
    key = (df["PUM_CD"].astype(str).str.strip() + "|" +
           df["GRADE_CD"].astype(str).str.strip() + "|" +
           df["UNIT_CD"].astype(str).str.strip())
    price = pd.to_numeric(df["AV_P_A"], errors="coerce")
    s = pd.Series(price.values, index=key.values)
    s = s[s > 0]
    return s.groupby(level=0).mean()


def fetch_garak(days: int = 10) -> pd.Series:
    """가락시장 청과 일별 가격지수 (연쇄, 거래대금 가중).

    구성이 매일 바뀌므로 전일과 **양일 모두 존재하는 품목만** 매칭해
    전일 거래대금으로 가중한 가격비를 연쇄한다. 단순 평균을 쓰면
    비싼 품목이 들고나는 것만으로 지수가 튄다.
    """
    # v2: 거래대금 가중(잘못) -> 제본스로 바꾸면서 파일명을 올렸다.
    # garak_daily.csv 는 폐기. 지우지 않고 두되 쓰지 않는다.
    f = CACHE / "garak_daily_v2.csv"
    if _fresh_daily(f):
        return pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]

    today = pd.Timestamp.today().normalize()
    frames: dict[pd.Timestamp, pd.Series] = {}
    for i in range(days):
        d = today - pd.Timedelta(days=i)
        try:
            rows = _garak_rows(GARAK_DAILY_DATAID, GARAK_DAILY_ID,
                               p_ymd=d.strftime("%Y%m%d"),
                               p_jymd=(d - pd.Timedelta(days=1)).strftime("%Y%m%d"),
                               p_jjymd=(d - pd.DateOffset(years=1)).strftime("%Y%m%d"),
                               d_cd="2", p_pos_gubun="1", pum_nm="")
            if rows:
                day = _parse_garak_day(rows)
                print(f"[가락] {d:%Y-%m-%d} {len(rows)}행 / {len(day)}키")
                # 휴장일은 1860행이 와도 가격이 전부 0이라 키가 0개다.
                # 빈 프레임을 연쇄 기준일로 잡으면 이후 전부 매칭 0이
                # 되어 지수가 통째로 날아간다. 실제로 겪은 버그다.
                if len(day):
                    frames[d] = day
        except Exception as e:
            print(f"[가락] {d:%Y-%m-%d} 실패: {e}")

    if not frames:
        if f.exists():
            print("[경고] 가락시장 갱신 실패. 낡은 캐시를 쓴다.")
            return pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
        raise RuntimeError("가락시장 응답 없음. probe('garak') 로 확인할 것")

    # 연쇄 제본스 지수 (최초일 = 100).
    # 건너뛴 날을 prev 로 삼으면 KeyError 가 난다. 마지막으로 성공한
    # 날을 따로 들고 다니며 연쇄한다.
    dates = sorted(frames)
    idx = {dates[0]: 100.0}
    prev = dates[0]
    for cur in dates[1:]:
        a, b = frames[prev], frames[cur]
        common = a.index.intersection(b.index)
        if len(common) < GARAK_MIN_MATCHED:
            print(f"[가락] {cur:%Y-%m-%d} 매칭 {len(common)}개뿐 — 건너뜀")
            continue
        rel = (b[common] / a[common]).replace([np.inf, -np.inf], np.nan).dropna()
        # 입력 오류 방어: 하루 ±50% 밖 가격비는 버린다.
        rel = rel[(rel > 0.5) & (rel < 2.0)]
        if len(rel) < GARAK_MIN_MATCHED:
            print(f"[가락] {cur:%Y-%m-%d} 유효 가격비 {len(rel)}개뿐 — 건너뜀")
            continue
        idx[cur] = idx[prev] * float(np.exp(np.log(rel).mean()))
        prev = cur
    s = pd.Series(idx, name="agri").sort_index()

    if f.exists():
        try:
            old = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
            if len(old):
                # 겹치는 날의 레벨에 맞춰 접합
                ov = old.index.intersection(s.index)
                if len(ov):
                    s = s * float(old[ov].iloc[-1] / s[ov].iloc[-1])
                s = pd.concat([old, s])
                s = s[~s.index.duplicated(keep="last")].sort_index()
        except Exception:
            pass
    s.name = "agri"
    ensure_writable(f)
    s.to_csv(f)
    return s


# ------------------------------------------- 가락시장 히스토리 (data53)
# 브리지 전가 커널은 36개월 이상 드라이버가 있어야 식별된다. 매일
# 쌓아서는 3년이 걸리므로 5개년 API 로 한 번에 채운다.
#
# 응답 스키마 미확인. `python cli.py probe --source garak5` 로 원본을
# 먼저 보고 _parse_garak_hist 를 대조할 것. 추측으로 쓰지 말 것.
def _parse_garak_hist(rows: list, ref_year: int) -> pd.Series:
    """data53 rows -> 일별 가격 Series.

    문서상 태그: YMD(검색년월일), MD(검색월일), YY_0..YY_5(연도),
    AVG_0(검색년도 평균가), AVG_P1..AVG_P5(각 과거연도 평균가).
    즉 한 행이 '어떤 월일'에 대해 6개 연도의 가격을 담고 있다.
    """
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.Series(dtype=float)
    have = set(df.columns)
    pairs = [("AVG_0", "YY_0"), ("AVG_P1", "YY_1"), ("AVG_P2", "YY_2"),
             ("AVG_P3", "YY_3"), ("AVG_P4", "YY_4"), ("AVG_P5", "YY_5")]
    if "MD" not in have and "YMD" not in have:
        raise RuntimeError(
            f"data53 스키마 불일치. 받은 컬럼: {sorted(have)[:20]}. "
            "probe('garak5') 로 원본 확인 후 _parse_garak_hist 수정")

    md = (df["MD"] if "MD" in have else
          df["YMD"].astype(str).str[-4:]).astype(str).str.replace(
              r"[^0-9]", "", regex=True).str.zfill(4)

    out: dict[pd.Timestamp, float] = {}
    for acol, ycol in pairs:
        if acol not in have:
            continue
        vals = pd.to_numeric(df[acol], errors="coerce")
        if ycol in have:
            # 실응답은 "2026년도" 같은 문자열이다. 숫자만 뽑는다.
            yrs = pd.to_numeric(
                df[ycol].astype(str).str.extract(r"(\d{4})")[0],
                errors="coerce")
        else:
            off = 0 if acol == "AVG_0" else int(acol[-1])
            yrs = pd.Series(ref_year - off, index=df.index)
        for y, m, v in zip(yrs, md, vals):
            if not (v and v > 0) or pd.isna(y):
                continue
            try:
                out[pd.Timestamp(f"{int(y):04d}-{m[:2]}-{m[2:]}")] = float(v)
            except Exception:
                continue
    return pd.Series(out).sort_index()


def fetch_garak_history(items: int = GARAK_HIST_ITEMS,
                        years: int = 6) -> pd.Series:
    """data53 로 농산물 일별 지수 히스토리를 만든다 (제본스 연쇄)."""
    f = CACHE / "garak_hist.csv"
    if f.exists() and not _forced():
        return pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]

    # data52 로 (품목, 등급, 단위) 조합을 얻는다.
    # 휴장일은 1860행이 와도 가격이 전부 0이다. 어제가 일요일이면
    # 목록이 통째로 비어 반복문이 한 번도 안 돈다. 실제로 겪은 버그다.
    # 유효 가격이 나올 때까지 최대 10일 거슬러 올라간다.
    cat = None
    base = pd.Timestamp.today().normalize()
    for back in range(1, 11):
        d0 = base - pd.Timedelta(days=back)
        rows = _garak_rows(GARAK_DAILY_DATAID, GARAK_DAILY_ID,
                           p_ymd=d0.strftime("%Y%m%d"),
                           p_jymd=(d0 - pd.Timedelta(days=1)).strftime("%Y%m%d"),
                           p_jjymd=(d0 - pd.DateOffset(years=1)).strftime("%Y%m%d"),
                           d_cd="2", p_pos_gubun="1", pum_nm="")
        if not rows:
            continue
        c0 = pd.DataFrame(rows)
        for c in ("PUM_CD", "GRADE_CD", "UNIT_CD", "UNIT_QTY", "AV_P_A"):
            if c not in c0.columns:
                raise RuntimeError(f"data52 에 {c} 없음")
        c0["price"] = pd.to_numeric(c0["AV_P_A"], errors="coerce")
        c0 = c0[c0["price"] > 0]
        if len(c0) >= GARAK_MIN_MATCHED:
            print(f"[가락5] 품목목록 기준일 {d0:%Y-%m-%d} ({len(c0)}건)")
            cat = c0
            break
    if cat is None:
        raise RuntimeError("최근 10일 내 유효 시세일을 못 찾았다")
    # 등급 '상'(1) 우선, 없으면 첫 등급. 품목당 하나만.
    cat["g"] = pd.to_numeric(cat["GRADE_CD"], errors="coerce").fillna(9)
    cat = cat.sort_values("g").drop_duplicates("PUM_CD").head(items)

    ref_year = pd.Timestamp.today().year
    series: dict[str, pd.Series] = {}
    diag = 0
    for _, r in cat.iterrows():
        pum = str(r["PUM_CD"]).strip()
        try:
            hrows = _garak_rows(
                GARAK_HIST_DATAID, GARAK_HIST_ID,
                p_fymd=f"{ref_year}0101", p_tymd=f"{ref_year}1231",
                p_pum_cd=pum,
                p_unit_qty=str(r["UNIT_QTY"]).strip(),
                p_unit_cd=str(r["UNIT_CD"]).strip(),
                p_grade=str(r["GRADE_CD"]).strip(),
                d_cd="2", p_pos_gubun="1")
            s = _parse_garak_hist(hrows, ref_year)
            if diag < 3:
                diag += 1
                rng = (f"{s.index.min():%Y-%m-%d}~{s.index.max():%Y-%m-%d}"
                       if len(s) else "-")
                print(f"[가락5:진단] {pum} rows={len(hrows)} pts={len(s)} {rng}")
            if len(s) > 100:
                series[pum] = s
        except Exception as e:
            print(f"[가락5] {pum} 실패: {e}")
    if len(series) < 10:
        raise RuntimeError(f"히스토리 확보 품목 {len(series)}개뿐. "
                           "probe('garak5') 로 응답 확인할 것")

    panel = pd.DataFrame(series).sort_index()
    print(f"[가락5] {len(series)}품목 x {len(panel)}일")

    # 고정기준 제본스. 연쇄를 쓰면 안 된다.
    # 가락시장은 날마다 거래 품목 구성이 바뀌는데, 그 상태로 1,700번을
    # 전일 대비로 연쇄하면 체인 드리프트가 누적된다. 실제로 하루 -0.13%
    # 수준의 미세 편의가 쌓여 5년 만에 지수가 100 -> 9.7 로 내려갔다.
    # 드라이버에 가짜 추세가 실리면 브리지 계수가 통째로 오염된다.
    # 기준기간 가격을 고정해 각 날을 독립적으로 비교하면 누적이 없다.
    base = panel.iloc[:BASE_DAYS].median(skipna=True)
    base = base[base > 0]
    if len(base) < 10:
        raise RuntimeError("기준기간 유효 품목 부족")

    idx = {}
    for t, row in panel.iterrows():
        common = base.index.intersection(row.dropna().index)
        if len(common) < 10:
            continue
        rel = (row[common] / base[common]).astype(float)
        rel = rel[(rel > 0.2) & (rel < 5.0)]      # 입력오류 방어
        if len(rel) < 10:
            continue
        idx[t] = 100.0 * float(np.exp(np.log(rel).mean()))
    s = pd.Series(idx, name="agri").sort_index()
    if len(s):
        r = s.pct_change().abs()
        print(f"[가락5] 지수 {s.iloc[0]:.1f} -> {s.iloc[-1]:.1f}, "
              f"일간변동 중앙 {r.median()*100:.2f}%")
    ensure_writable(f)
    s.to_csv(f)
    return s


# ------------------------------------------------------------------- KAMIS
KAMIS_CATEGORIES = {"100": "식량작물", "200": "채소류", "300": "특용작물",
                    "400": "과일류"}


def fetch_kamis(category: str = "200", days: int = 400) -> pd.Series:
    """농산물 도매가 일별 지수."""
    f = CACHE / f"kamis_{category}.csv"
    if f.exists():
        return pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
    ck, ci = _env("KAMIS_CERT_KEY"), _env("KAMIS_CERT_ID")
    if not (ck and ci):
        raise RuntimeError(f"KAMIS 키 없음 또는 cache/kamis_{category}.csv 준비")
    end = pd.Timestamp.today()
    start = end - pd.Timedelta(days=days)
    r = _get("https://www.kamis.or.kr/service/price/xml.do",
             {"action": "periodProductList", "p_cert_key": ck, "p_cert_id": ci,
              "p_returntype": "json", "p_productclscode": "01",
              "p_startday": start.strftime("%Y-%m-%d"),
              "p_endday": end.strftime("%Y-%m-%d"),
              "p_itemcategorycode": category, "p_convert_kg_yn": "Y"})
    js = r.json()
    rows = js.get("data", {}).get("item", [])
    if not rows:
        raise RuntimeError(f"KAMIS 응답 비어있음: {str(js)[:300]}")
    df = pd.DataFrame(rows)
    if "yyyy" in df.columns and "regday" in df.columns:
        dt = pd.to_datetime(df["yyyy"].astype(str) + "-" +
                            df["regday"].astype(str).str.replace("/", "-"),
                            errors="coerce")
    else:
        raise RuntimeError(f"KAMIS 스키마 불일치: {list(df.columns)}")
    price = pd.to_numeric(df["price"].astype(str).str.replace(",", ""),
                          errors="coerce")
    s = pd.Series(price.values, index=dt).dropna().sort_index()
    s = s.groupby(s.index).mean()
    ensure_writable(f)
    s.to_csv(f)
    return s


# --------------------------------------------------------------- 통합 로더
def load_live(items: pd.DataFrame, offline: bool = False) -> dict:
    """실데이터를 합성 데이터와 동일한 dict 구조로 반환.

    반환 키는 synthetic.generate() 와 동일: monthly / daily / events / items
    따라서 backtest.run() 에 그대로 넣을 수 있다.
    """
    if offline:
        os.environ["KCPI_OFFLINE"] = "1"
    cpi = fetch_cpi_items()

    # 공표 성질지수에서 11성질 패널/가중치 복원.
    # 품목을 동일가중으로 재집계해 성질지수를 만들면 전월비 오차가
    # 0.15%p 나온다(신호의 45%). 공표 지수를 그대로 쓰면 0.004%p.
    nature_panel = nature_weights = headline = None
    try:
        raw = pd.read_csv(CACHE / "kosis_cpi.csv", index_col=0,
                          parse_dates=True)
        nature_panel, nature_weights = recover_nature(raw, items)
        # 공표 총지수 레벨. YoY 는 반드시 이걸 기준으로 계산한다.
        # 복원 품목집계 레벨은 품목 균등배분 근사라 12개월 누적
        # 드리프트가 YoY 에 -0.3%p 수준으로 실린다.
        # 2026-08 실측: 공표 기준 +3.08% vs 재구성 기준 +2.76%.
        headline = raw["총지수"].astype(float)
    except Exception as e:
        print(f"[경고] 성질 패널 복원 실패 ({e}). "
              "품목 재집계로 대체 — 정확도가 크게 떨어진다.")

    # 품목명 -> code 매핑
    name2code = items.set_index("name")["code"].to_dict()
    cols, unmatched = {}, []
    for c in cpi.columns:
        code = name2code.get(str(c).strip())
        if code:
            cols[c] = code
        else:
            unmatched.append(c)
    monthly = cpi[list(cols)].rename(columns=cols)
    if unmatched:
        print(f"[경고] 미매칭 품목 {len(unmatched)}개: {unmatched[:8]} ...")

    def _agri():
        """농산물 일별 드라이버.

        data53 히스토리(수년치) + data52 최근치를 이어붙인다. 브리지
        전가 커널은 36개월 이상 있어야 식별되므로 히스토리가 필수다.
        히스토리가 없으면 최근치만 쓰고, 그 경우 models 쪽 가드가
        브리지를 막고 SAR 로 떨어뜨린다.
        """
        recent = None
        try:
            recent = fetch_garak()
        except Exception as e:
            print(f"[가락 최근치 실패] {e}")
        try:
            hist = fetch_garak_history()
        except Exception as e:
            print(f"[가락 히스토리 실패] {e}")
            hist = None
        if hist is not None and recent is not None and len(hist) and len(recent):
            ov = hist.index.intersection(recent.index)
            if len(ov):                       # 겹치는 날 레벨에 맞춰 접합
                recent = recent * float(hist[ov].iloc[-1] / recent[ov].iloc[-1])
            s = pd.concat([hist, recent])
            return s[~s.index.duplicated(keep="last")].sort_index()
        if hist is not None and len(hist):
            return hist
        if recent is not None and len(recent):
            return recent
        print("[가락 전부 실패] -> KAMIS 시도")
        return fetch_kamis("200")

    daily = {}
    for name, fn in (("oil", fetch_opinet), ("agri", _agri)):
        try:
            daily[name] = fn()
        except Exception as e:
            print(f"[경고] {name} 일별 데이터 실패 ({e}). 해당 브리지는 SAR로 대체된다.")
    daily = pd.DataFrame(daily).ffill() if daily else pd.DataFrame()

    # 이벤트: 기존 성질-level 역사 이벤트 + 운영용 품목-level tariff 이벤트.
    # 품목 이벤트는 known_date 이후부터 당월 nowcast에 직접 반영된다.
    evf = pathlib.Path("config/events.csv")
    if evf.exists():
        events = pd.read_csv(evf, parse_dates=["month"])
    else:
        events = pd.DataFrame(columns=["month", "nature", "shock"])

    tf = pathlib.Path("config/tariff_events.csv")
    if tf.exists():
        try:
            te = pd.read_csv(tf, comment="#")
            if len(te):
                te["date"] = pd.to_datetime(te["date"], errors="coerce")
                te = te.dropna(subset=["date", "item", "pct"]).copy()
                te["month"] = te["date"].dt.to_period("M").dt.to_timestamp()
                te["shock"] = pd.to_numeric(te["pct"], errors="coerce")
                te["known_date"] = pd.to_datetime(
                    te["known_date"] if "known_date" in te.columns else te["date"],
                    errors="coerce")
                cols = [c for c in ["month", "nature", "item", "shock",
                                     "known_date", "source", "note"] if c in te.columns]
                item_events = te[cols].dropna(subset=["shock"])
                events = pd.concat([events, item_events], ignore_index=True, sort=False)
        except Exception as e:
            print(f"[경고] tariff_events.csv 로딩 실패 ({e}). 품목 이벤트는 미반영.")

    return {"monthly": monthly, "daily": daily, "events": events,
            "items": items[items["code"].isin(monthly.columns)].copy(),
            "nature_panel": nature_panel, "nature_weights": nature_weights,
            "headline": headline}
