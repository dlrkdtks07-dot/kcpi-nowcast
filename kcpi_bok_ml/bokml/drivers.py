"""품목군별 전용 드라이버 지정.

왜 필요한가
-----------
논문의 상향식이 통하는 이유는 "품목군마다 **그 품목군과 연관성이 높은**
정보가 붙기 때문"이다([그림8], [표3]). 그런데 확보한 외생변수를 전부
하나의 공용 풀에 넣고 보루타에게 고르라고 하면, 표본이 짧을 때는 역효과가
난다.

실측(2023-01~, 5단계): 오피넷 제품별(고급휘발유·보통휘발유·경유·등유)을
공용 풀에 추가했더니 **휘발유 MAE 3.223 -> 3.428, 경유 4.449 -> 4.625 로
오히려 나빠졌다.** 네 계열의 상관이 0.95 이상이라 보루타가 중요도를
나눠 갖고, 62개 관측짜리 트리 모형에 공선성 노이즈만 늘었기 때문이다.
개선된 건 등유가 처음 붙은 기타석유류(2.395 -> 2.239)뿐이었다.

해결
----
품목과 1:1 로 대응하는 드라이버는 **그 품목군에만** 보여준다.
거시변수(금리·PPI·환율 등)처럼 특정 품목군에 귀속되지 않는 변수는
전 품목군 공용으로 둔다. 이 파일이 그 귀속표다.
"""
from __future__ import annotations

# 품목군 -> 전용 외생변수 접두어. 여기 나열된 변수는 해당 품목군의
# 후보에만 들어간다. 어느 품목군에도 귀속되지 않은 외생변수는 공용이다.
GROUP_DRIVERS: dict[str, list[str]] = {
    # 석유류 — 오피넷 제품별
    "gasoline":   ["OIL_gasoline", "OIL_gasoline_premium"],
    "diesel":     ["OIL_diesel"],
    "oil_other":  ["OIL_kerosene"],
    # 농산물 — 가락시장 품목군별 (garak_items.csv 수집 후 활성화)
    "grain":      ["AGRI_grain_rice", "AGRI_grain_exrice", "AGRI_garak"],
    "grain_rice": ["AGRI_grain_rice", "AGRI_garak"],
    "grain_exrice": ["AGRI_grain_exrice", "AGRI_garak"],
    "veg":        ["AGRI_veg_top", "AGRI_veg_rest", "AGRI_garak"],
    "veg_top":    ["AGRI_veg_top", "AGRI_garak"],
    "veg_rest":   ["AGRI_veg_rest", "AGRI_garak"],
    "fruit":      ["AGRI_fruit_top", "AGRI_fruit_rest", "AGRI_garak"],
    "fruit_top":  ["AGRI_fruit_top", "AGRI_garak"],
    "fruit_rest": ["AGRI_fruit_rest", "AGRI_garak"],
    "agri_other": ["AGRI_agri_other", "AGRI_garak"],
    "herb":       ["AGRI_herb", "AGRI_garak"],
}

# 기상(WX_*) 은 농축수산물 품목군에만 노출한다. 논문 [표3] 에서 농산물의
# 1순위 설명변수가 지역별 기온·강수량이다. 서비스·공업제품에까지 뿌리면
# 짧은 표본에서 잡음만 는다.
_WX_GROUPS = ["grain", "grain_rice", "grain_exrice", "veg", "veg_top",
              "veg_rest", "fruit", "fruit_top", "fruit_rest", "agri_other",
              "herb", "livestock", "fish", "proc_noncore"]

# FRED 계열의 귀속. fetch_fred.SERIES 의 4번째 필드와 같은 내용을 여기에
# 둔다 (수집 파일이 없어도 규칙은 항상 정의돼 있어야 하므로).
_FRED_GROUPS: dict[str, list[str]] = {
    "OILW_brent":  ["gasoline", "diesel", "oil_other"],
    "OILW_wti":    ["gasoline", "diesel", "oil_other"],
    "FOOD_all":    ["proc_noncore", "proc_core"],
    "FOOD_rice":   ["proc_noncore", "grain", "grain_rice"],
    "FOOD_maize":  ["proc_noncore", "livestock"],
    "FOOD_wheat":  ["proc_noncore", "grain_exrice"],
    "FOOD_soy":    ["proc_noncore", "livestock"],
    "FOOD_sugar":  ["proc_noncore"],
    "FOOD_beef":   ["livestock"],
    "FOOD_poultry": ["livestock"],
    "FOOD_fish":   ["fish"],
    "COMM_all":    ["indust_other"],
    "COMM_metal":  ["indust_other", "durable_exveh"],
}

# ECOS 생산자물가·수입물가의 귀속 (2026-09-02 추가).
# 상류 가격이므로 대응하는 품목군에만 노출한다. PPI 총지수·수입물가 총지수
# 같은 공용 변수는 접두어를 MAC_ 로 두어 여기 나열하지 않는다.
_ECOS_GROUPS: dict[str, list[str]] = {
    # 생산자물가 — 국내 상류
    "PPI_agri":   ["grain", "grain_rice", "grain_exrice", "veg", "veg_top",
                   "veg_rest", "fruit", "fruit_top", "fruit_rest",
                   "agri_other", "herb"],
    "PPI_live":   ["livestock"],
    "PPI_fish":   ["fish"],
    "PPI_food":   ["proc_noncore", "proc_core", "dining"],
    "PPI_petro":  ["gasoline", "diesel", "oil_other"],
    "PPI_chem":   ["indust_other"],
    "PPI_metal":  ["indust_other", "durable_exveh", "vehicle"],
    # 수입물가 — 해외 상류
    "IPI_crude":  ["gasoline", "diesel", "oil_other"],
    "IPI_agri":   ["proc_noncore", "livestock", "fish"],
    "IPI_grain":  ["grain", "grain_rice", "grain_exrice", "proc_noncore"],
    "IPI_meat":   ["livestock"],
    "IPI_manu":   ["indust_other", "durable_exveh", "vehicle", "textile"],
}

# KOSIS 서비스업생산·주택가격의 귀속 (2026-09-02 추가).
# 처음에는 공용으로 뒀는데, 축산물이 '미용 욕탕 및 유사 서비스업' 을,
# 도시가스가 '음식점 및 주점업' 을 top5 로 잡았다. 품목군별 오차는
# 줄었지만 가중합산 헤드라인은 오히려 나빠졌다(CatBoost +0.018%p).
# REPORT 3절의 교훈 그대로다 — 공용 풀 투입은 짧은 표본에서 역효과.
# 열 이름은 cache/macro_kosis.csv 의 컬럼명에 KS_ 접두어가 붙은 것이다.
_SVC = "KS_SvcProd_{}_불변지수"
_ECOS_GROUPS.update({
    _SVC.format("음식점 및 주점업"):                  ["dining"],
    _SVC.format("숙박업"):                           ["persvc_exdin"],
    _SVC.format("교육 서비스업"):                     ["persvc_exdin"],
    _SVC.format("보건업"):                           ["persvc_exdin", "pubsvc1"],
    _SVC.format("예술 스포츠 및 여가 관련 서비스업"):   ["persvc_exdin"],
    _SVC.format("협회 및 단체 수리  및 기타 개인 서비스업"): ["persvc_exdin"],
    _SVC.format("미용 욕탕 및 유사 서비스업"):          ["persvc_exdin"],
    _SVC.format("운수 및 창고업"):                    ["pubsvc1", "pubsvc2"],
    _SVC.format("부동산업"):                         ["jeonse", "wolse"],
    "KS_JeonsePrice_전국_종합_주택전세가격지수":        ["jeonse"],
    "KS_WolsePrice_전국_종합_주택월세가격지수":         ["wolse"],
})
# KS_SvcProd_총지수 · KS_IIP_* · KS_Retail_* · KS_Unemp_* · KS_BizCycle_*
# 는 거시변수라 공용으로 남긴다.

# FRED 계열별 tcode (레벨 계열은 5=전월비, 금리는 2=차분)
FRED_TCODE = {
    "US_GS10": 2, "US_GS1": 2,
}

# ECOS(macro_ecos.csv) 계열별 tcode. 여기 없으면 5(전월비)로 본다.
# 물가지수는 전월비가 맞지만 '기대인플레이션율' 은 이미 % 단위 수준값이라
# 전월비를 다시 잡으면 의미가 없다 — 차분(2)이어야 한다.
ECOS_TCODE = {
    "MAC_expinf": 2,
}

for _v, _gs in _FRED_GROUPS.items():
    for _g in _gs:
        GROUP_DRIVERS.setdefault(_g, []).append(_v)
for _v, _gs in _ECOS_GROUPS.items():
    for _g in _gs:
        GROUP_DRIVERS.setdefault(_g, []).append(_v)
for _g in _WX_GROUPS:
    GROUP_DRIVERS.setdefault(_g, []).append("WX")   # 접두어 매칭용 표식

# 어느 품목군에 귀속되는지 판단할 때 쓰는 접두어. 이 접두어로 시작하는
# 외생변수는 '전용' 후보이며, GROUP_DRIVERS 에 없는 품목군에는 안 보인다.
EXCLUSIVE_PREFIXES = ("OIL_", "AGRI_", "WX_", "OILW_", "FOOD_", "COMM_",
                      "PPI_", "IPI_")

# --- 환율 귀속 실험 (2026-09-02, 기본 꺼둠) ---------------------------------
# 지금 환율 7종은 공용이라 30개 품목군 전부의 후보에 들어간다. 그 결과
# `wolse`(월세) top5 가 파운드·유로·프랑·엔 환율로 채워졌다 — 인과가 없다.
# KOSIS 에서 겪은 것과 같은 문제지만, 환율은 ②단계 개선의 주역이라
# 함부로 좁히면 그 이득까지 잃을 수 있다. **백테스트로 검증한 뒤 켤 것.**
#
# 켜는 법: FX_DEDICATED = True 로 바꾸고
#          KCPI.bat monthly -> KCPI.bat backtest.
#          기준선은 3모형 평균 0.1551 (2024-01~2026-07).
FX_DEDICATED = False
_FX_GROUPS = {
    # 수입 비중이 커서 환율 전가가 실제로 있는 품목군만
    "FX_USD": ["gasoline", "diesel", "oil_other", "proc_noncore", "proc_core",
               "indust_other", "durable_exveh", "vehicle", "textile",
               "livestock", "fish", "grain", "fruit"],
    "FX_CNY": ["indust_other", "durable_exveh", "textile", "proc_noncore",
               "veg", "fruit", "fish"],
    "FX_JPY": ["vehicle", "durable_exveh", "indust_other"],
    "FX_EUR": ["vehicle", "cosmetics", "indust_other"],
}
if FX_DEDICATED:
    EXCLUSIVE_PREFIXES = EXCLUSIVE_PREFIXES + ("FX_",)
    for _v, _gs in _FX_GROUPS.items():
        for _g in _gs:
            GROUP_DRIVERS.setdefault(_g, []).append(_v)


# 귀속표에 이름이 올라 있는 변수는 접두어와 무관하게 전용으로 본다.
# KOSIS 는 같은 KS_SvcProd_ 접두어 안에 전용(음식점->외식)과 공용(총지수)이
# 섞여 있어 접두어만으로는 가를 수 없다.
_NAMED_EXCLUSIVE = {v for vs in _ECOS_GROUPS for v in [vs]}


def owned_by_any(var: str) -> bool:
    """이 외생변수가 특정 품목군에 귀속되는가."""
    return var.startswith(EXCLUSIVE_PREFIXES) or var in _NAMED_EXCLUSIVE


def allowed(var_base: str, group: str) -> bool:
    """품목군 group 의 후보에 외생변수 var_base 를 넣어도 되는가."""
    if not owned_by_any(var_base):
        return True                       # 거시변수: 전 품목군 공용
    allow = GROUP_DRIVERS.get(group, [])
    if var_base in allow:
        return True
    # 기상은 변수가 많아 개별 나열 대신 접두어 표식('WX')으로 허용한다
    return var_base.startswith("WX_") and "WX" in allow


def filter_columns(columns, group: str, exog_names: set[str]) -> list[str]:
    """설명변수 열 목록에서 이 품목군이 볼 수 없는 전용 드라이버를 뺀다.

    열 이름은 ``<변수명>__L<시차>`` 형태다. CPI 자기시차·계절더미는
    전부 통과시킨다.
    """
    out = []
    for c in columns:
        base = c.split("__L")[0]
        # 열 이름은 <외생변수명>_<변환>__L<시차> 이므로 변환 접미어를 벗긴다
        owner = next((e for e in exog_names if base.startswith(e + "_")), None)
        if owner is not None and not allowed(owner, group):
            continue
        out.append(c)
    return out

# ------------------------------------------------------------------ 공표시차
# 계열별로 "예측월 t 시점에 최신으로 기대되는 관측월" 이 t 에서 몇 달 전인가.
# 이걸 지정하지 않으면 정상적으로 두 달 늦게 나오는 자료가 전부 '낡음' 으로
# 뜬다 (2026-09-02 실측: 41개 경고 중 37개가 오경보였고, 그 속에 진짜 문제
# 3건 — CN_CPI 2025-04 단종, 전세·월세 2026-01 정지 — 이 묻혔다).
#
#   0 = 일별 자료. 예측월 당월 관측이 있어야 정상
#   1 = 익월 초 공표 (CPI 계열)
#   2 = 익월 하순~익익월 공표 (PPI·수입물가·서비스업생산·미 CPI·IMF 원자재)
PUBLICATION_LAG_DEFAULT = 1
PUBLICATION_LAG: dict[str, int] = {}


def _lag_by_prefix(var: str) -> int:
    """접두어로 공표시차(개월)를 정한다."""
    if var in PUBLICATION_LAG:
        return PUBLICATION_LAG[var]
    # 일별 수집 — 당월 관측이 있어야 한다
    if var.startswith(("OIL_", "AGRI_", "FX_", "YT_")):
        return 0
    # 월별 공표 자료 — 두 달 지연이 정상
    if var.startswith(("PPI_", "IPI_", "US_", "CN_", "FOOD_", "COMM_",
                       "OILW_", "MAC_", "KS_")):
        return 2
    # 기상은 익월 초에 확정된다
    if var.startswith("WX_"):
        return 1
    return PUBLICATION_LAG_DEFAULT


def freshness_state(var: str, last_month, when) -> str:
    """드라이버 하나의 신선도 상태.

    last_month 가 None/NaT 이면 '없음'. 그 외에는 계열별 공표시차를 감안해
    '당월' / '공표시차(정상)' / '낡음' 으로 가른다.
    """
    import pandas as pd
    if last_month is None or pd.isna(last_month):
        return "없음"
    if last_month >= when:
        return "당월"
    lag = _lag_by_prefix(var)
    if lag > 0 and last_month >= when - pd.DateOffset(months=lag):
        return "공표시차(정상)"
    return "낡음"
