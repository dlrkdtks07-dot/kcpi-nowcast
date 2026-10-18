"""BOK 이슈노트 2024-25 <참고1> 상향식 단계별 품목군(Level 1~6) 정의.

458개 공식 대표품목을 논문 [표 A.1]의 계층으로 배정한다.
기존 kcpi 파이프라인의 성질별(11분류) 라우팅은 쓰지 않는다 —
이 모듈이 유일한 분류 근거다.

검증 원칙
---------
KOSIS DT_1J22112 는 개별 품목지수와 함께 23개 집계지수를 함께 공표한다.
여기서 정의한 품목군 구성원의 가중 전월비가 공표 집계지수 전월비를
재현하는지 ``bokml.validate`` 로 상시 검증한다. 통계청은 품목군별
가중치를 공표하지 않으므로 구성원 판정은 (a) 12대 지출목적별 분류,
(b) 품목명, (c) 공표 집계지수와의 재현 상관 세 가지로 교차 확인했다.

담배
----
논문과 동일하게 담배는 관리품목으로 예측 대상에서 제외한다.
"""
from __future__ import annotations

import pandas as pd

# ---------------------------------------------------------------- 농축수산물
GRAIN = ["쌀", "현미", "찹쌀", "보리쌀", "콩", "혼식곡"]
GRAIN_RICE = ["쌀"]
GRAIN_EXRICE = [x for x in GRAIN if x not in GRAIN_RICE]

VEG = [
    "배추", "상추", "시금치", "양배추", "미나리", "깻잎", "부추", "무", "열무",
    "당근", "감자", "고구마", "도라지", "콩나물", "버섯", "오이", "풋고추",
    "호박", "가지", "토마토", "파", "양파", "마늘", "브로콜리", "고사리",
    "파프리카",
]
VEG_TOP = ["배추", "토마토", "마늘"]
VEG_REST = [x for x in VEG if x not in VEG_TOP]

FRUIT = [
    "사과", "배", "복숭아", "포도", "밤", "감", "귤", "오렌지", "참외", "수박",
    "딸기", "바나나", "키위", "블루베리", "망고", "체리", "아보카도",
    "파인애플", "아몬드",
]
FRUIT_TOP = ["사과", "포도", "귤", "딸기"]
FRUIT_REST = [x for x in FRUIT if x not in FRUIT_TOP]

AGRI_OTHER_HERB = ["인삼", "화초"]            # 근원 잔류(식료품 제외 대상 아님)
AGRI_OTHER_REST = ["땅콩", "고춧가루", "참깨", "생강"]

LIVESTOCK = ["국산쇠고기", "수입쇠고기", "돼지고기", "닭고기", "달걀"]
FISH = [
    "갈치", "명태", "조기", "고등어", "오징어", "게", "굴", "조개", "전복",
    "새우", "마른멸치", "마른오징어", "낙지", "김", "미역",
]

# ---------------------------------------------------------------- 에너지/수도
ELECTRIC = ["전기료"]
CITYGAS = ["도시가스"]
DISTHEAT = ["지역난방비"]
GASOLINE = ["휘발유"]
DIESEL = ["경유"]
OIL_OTHER = ["등유", "자동차용LPG"]
WATER = ["상수도료"]

# ---------------------------------------------------------------- 서비스
RENT_JEONSE = ["전세"]
RENT_WOLSE = ["월세"]

# 논문 주석: 공공서비스1 = 가중치가 높은 외래진료비·입원진료비·휴대전화료·시내버스료
PUBSVC1 = ["외래진료비", "입원진료비", "휴대전화료", "시내버스료"]
PUBSVC_ALL = PUBSVC1 + [
    "치과진료비", "한방진료비", "건강검진비", "병원검사료", "약국조제료",
    "유치원납입금", "전문대학납입금", "국공립대학교납입금", "사립대학교납입금",
    "국공립대학원납입금", "사립대학원납입금",
    "시외버스료", "도시철도료", "택시료", "열차료", "도로통행료",
    "유선전화료", "우편료",
    "하수도료", "쓰레기봉투료", "정화조청소료", "방송수신료",
    "행정수수료", "보육시설이용료", "요양시설이용료",
]

LODGING = ["호텔숙박료", "여관숙박료", "콘도이용료", "학교기숙사비", "휴양시설이용료"]

# ---------------------------------------------------------------- 공업제품 세부
SHOES = ["아동화", "구두", "운동화", "실내화"]      # 공표 섬유제품에서 제외됨
TEXTILE_SERVICE = ["의복수선료", "세탁료"]

DURABLE_VEHICLE = [
    "소형승용차", "중형승용차", "대형승용차", "경승용차", "다목적승용차",
    "수입승용차", "전기동력차", "자전거",
]
DURABLE_OTHER = [
    "장롱", "침대", "거실장", "소파", "책상", "의자", "식탁", "싱크대",
    "전기밥솥", "가스레인지", "전자레인지", "전기레인지", "냉장고",
    "김치냉장고", "에어컨", "선풍기", "공기청정기", "세탁기", "의류건조기",
    "식기세척기", "청소기", "소형주방가전", "보온매트", "보일러",
    "TV", "영상음향기기", "컴퓨터", "휴대용멀티미디어기기", "저장장치",
    "악기", "헬스기구", "휴대전화기", "손목시계",
]

PUBLICATION = [
    "유아용학습교재", "초등학교학습서", "중학교학습서", "고등학교학습서",
    "대학교재", "서적", "신문",
]
MEDICINE_RX = ["조제약"]
MEDICINE_OTC = [
    "감기약", "진통제", "소화제", "위장약", "진해거담제", "소염진통제",
    "피부질환제", "치과구강용약", "한방약", "비타민제",
]
COSMETICS = [
    "기초화장품", "기능성화장품", "색조화장품", "모발염색약", "샴푸", "바디워시",
]

TOBACCO = ["담배"]

# ---------------------------------------------------------------- Level 정의
# (key, 한글명, level4, level3)
LEVEL5 = [
    # Level4 에서 차량/차량제외 내구재는 아직 분리되어 있고 (23개 품목군),
    # Level3 에서 '내구재' 로 합쳐진다 (9개 품목군).
    ("vehicle",       "차량",                   "vehicle",       "durable"),
    ("durable_exveh", "차량제외 내구재",         "durable_exveh", "durable"),
    ("textile",       "섬유제품",               "textile",      "textile"),
    ("jeonse",        "전세",                   "rent",         "rent"),
    ("wolse",         "월세",                   "rent",         "rent"),
    ("pubsvc1",       "공공서비스1",             "pubsvc",       "pubsvc"),
    ("pubsvc2",       "공공서비스2",             "pubsvc",       "pubsvc"),
    ("dining",        "외식",                   "dining",       "dining"),
    ("persvc_exdin",  "외식제외 개인서비스",      "persvc",       "persvc"),
    ("publication",   "출판물",                 "publication",  "coregoods"),
    ("med_rx",        "조제약",                 "medicine",     "coregoods"),
    ("med_otc",       "조제약제외 의약품",        "medicine",     "coregoods"),
    ("cosmetics",     "화장품",                 "cosmetics",    "coregoods"),
    ("indust_other",  "기타공업제품",            "indust_other", "coregoods"),
    ("proc_core",     "근원가공식품",            "proc_core",    "coregoods"),
    ("herb",          "화초·인삼",              "herb",         "coregoods"),
    ("water",         "상수도료",               "water",        "coregoods"),
    ("proc_noncore",  "비근원가공식품",          "proc_noncore", "food"),
    ("agri_other",    "화초·인삼 제외 기타농산물", "agri_other",  "food"),
    ("grain",         "곡물",                   "grain",        "food"),
    ("veg",           "채소",                   "veg",          "food"),
    ("fruit",         "과실",                   "fruit",        "food"),
    ("livestock",     "축산물",                 "livestock",    "food"),
    ("fish",          "수산물",                 "fish",         "food"),
    ("electric",      "전기료",                 "egh",          "energy"),
    ("citygas",       "도시가스",               "egh",          "energy"),
    ("distheat",      "지역난방비",             "egh",          "energy"),
    ("gasoline",      "휘발유",                 "petro",        "energy"),
    ("diesel",        "경유",                   "petro",        "energy"),
    ("oil_other",     "휘발유·경유 제외 석유류",  "petro",        "energy"),
]

LEVEL6_SPLIT = {
    "grain": [("grain_rice", "쌀", GRAIN_RICE),
              ("grain_exrice", "쌀 제외 곡물", GRAIN_EXRICE)],
    "veg":   [("veg_top", "배추·토마토·마늘", VEG_TOP),
              ("veg_rest", "기타 채소", VEG_REST)],
    "fruit": [("fruit_top", "사과·포도·귤·딸기", FRUIT_TOP),
              ("fruit_rest", "기타 과실", FRUIT_REST)],
}

LEVEL3_NAMES = {
    "durable": "내구재", "textile": "섬유제품", "rent": "집세",
    "pubsvc": "공공서비스", "dining": "외식", "persvc": "외식제외 개인서비스",
    "coregoods": "기타근원상품", "food": "식료품", "energy": "에너지",
}
LEVEL2_OF_LEVEL3 = {
    "durable": "core", "textile": "core", "rent": "core", "pubsvc": "core",
    "dining": "core", "persvc": "core", "coregoods": "core",
    "food": "noncore", "energy": "noncore",
}

# 공표 집계지수로 재현 검증이 가능한 품목군: (레벨, 그룹키) -> KOSIS 컬럼명
PUBLISHED_CHECK = {
    ("l5", "grain"): "(농산물)곡물",
    ("l5", "veg"): "(농산물)채소",
    ("l5", "fruit"): "(농산물)과실",
    ("l5", "livestock"): "축산물",
    ("l5", "fish"): "수산물",
    ("l5", "publication"): "출판물",
    ("l5", "cosmetics"): "화장품",
    ("l5", "textile"): "섬유제품",
    ("l5", "dining"): "외식",
    ("l3", "durable"): "내구재",
    ("l4", "medicine"): "의약품",
    ("l4", "rent"): "집세",
    ("l4", "pubsvc"): "공공서비스",
    ("l4", "petro"): "석유류",
    ("l3", "persvc"): "외식제외",
    ("l1", "total"): "총지수",
}


# ---------------------------------------------------------------- 배정
def assign(items: pd.DataFrame) -> pd.DataFrame:
    """items.csv(458품목: name/group/weight) -> Level1~6 배정표.

    반환 컬럼: name, weight, group, l6, l5, l4, l3, l2, l1, excluded
    """
    x = items.copy()
    x["name"] = x["name"].astype(str)
    names = set(x["name"])
    gmap = x.set_index("name")["group"].astype(str).to_dict()
    known: set[str] = set()
    a: dict[str, str] = {}

    def put(key: str, cands: list[str]) -> None:
        for c in cands:
            if c in names and c not in known:
                known.add(c)
                a[c] = key

    def in_group(code: str) -> list[str]:
        return [n for n in x["name"] if gmap[n].startswith(code) and n not in known]

    # 담배는 예측 대상에서 제외 (관리품목)
    excluded = {t for t in TOBACCO if t in names}
    known |= excluded

    # 1) 농축수산물
    put("grain", GRAIN); put("veg", VEG); put("fruit", FRUIT)
    put("herb", AGRI_OTHER_HERB); put("agri_other", AGRI_OTHER_REST)
    put("livestock", LIVESTOCK); put("fish", FISH)
    # 2) 에너지/수도
    put("electric", ELECTRIC); put("citygas", CITYGAS); put("distheat", DISTHEAT)
    put("gasoline", GASOLINE); put("diesel", DIESEL); put("oil_other", OIL_OTHER)
    put("water", WATER)
    # 3) 집세
    put("jeonse", RENT_JEONSE); put("wolse", RENT_WOLSE)
    # 4) 공공서비스 (개인서비스보다 먼저 잡아야 한다)
    put("pubsvc1", PUBSVC1); put("pubsvc2", PUBSVC_ALL)
    # 5) 공업제품 세부
    put("vehicle", DURABLE_VEHICLE); put("durable_exveh", DURABLE_OTHER)
    put("publication", PUBLICATION)
    put("med_rx", MEDICINE_RX); put("med_otc", MEDICINE_OTC)
    put("cosmetics", COSMETICS)
    # 6) 섬유제품 = 03 의류·신발 중 서비스·신발 제외
    put("textile", [n for n in in_group("03")
                    if n not in TEXTILE_SERVICE and n not in SHOES])
    # 7) 외식 = 11 음식·숙박 중 숙박 제외 (숙박은 개인서비스로 남긴다)
    put("dining", [n for n in in_group("11") if n not in LODGING])
    # 8) 가공식품: 01 잔여 = 비근원(식료품), 02 주류 = 근원
    put("proc_noncore", in_group("01"))
    put("proc_core", in_group("02"))
    # 9) 잔여를 서비스/공업제품으로 분리
    rest = [n for n in x["name"] if n not in known]
    put("persvc_exdin", [n for n in rest if _is_service(n)])
    put("indust_other", [n for n in x["name"] if n not in known])

    left = [n for n in x["name"] if n not in a and n not in excluded]
    if left:
        raise ValueError(f"미배정 품목 {len(left)}개: {left[:20]}")

    meta = {k: (nm, l4, l3) for k, nm, l4, l3 in LEVEL5}
    rows = []
    for _, r in x.iterrows():
        n = r["name"]
        if n in excluded:
            rows.append(dict(name=n, weight=float(r["weight"]), group=r["group"],
                             l6="", l5="", l4="", l3="", l2="", l1="total",
                             excluded=True))
            continue
        l5 = a[n]
        _nm, l4, l3 = meta[l5]
        l6 = l5
        for parent, parts in LEVEL6_SPLIT.items():
            if l5 == parent:
                for key, _n2, mem in parts:
                    if n in mem:
                        l6 = key
        rows.append(dict(name=n, weight=float(r["weight"]), group=r["group"],
                         l6=l6, l5=l5, l4=l4, l3=l3,
                         l2=LEVEL2_OF_LEVEL3[l3], l1="total", excluded=False))
    return pd.DataFrame(rows)


_SERVICE_SUFFIX = (
    "료", "비", "수수료", "이용료", "관람료", "강습료", "진료비", "임차료",
    "납입금", "서비스료", "교체료", "보철료", "전형료", "관리비",
)
_SERVICE_EXPLICIT = {
    "가사도우미료", "간병도우미료", "가전제품수리비", "가전제품렌탈비",
    "건강기기렌탈비", "컴퓨터수리비", "휴대전화기수리비", "자동차수리비",
    "설비수리비", "국내단체여행비", "해외단체여행비", "독서실비", "장례비",
    "산후조리원이용료", "반려동물관리비", "세탁료", "의복수선료",
} | set(LODGING)
_GOODS_EXPLICIT = {
    # 명칭이 '료/비'로 끝나지만 재화인 품목
    "치료재료", "병원약품", "종이기저귀", "화장지", "건전지",
}


def _is_service(name: str) -> bool:
    if name in _GOODS_EXPLICIT:
        return False
    if name in _SERVICE_EXPLICIT:
        return True
    return name.endswith(_SERVICE_SUFFIX)


def level_names() -> dict[str, str]:
    d = {k: nm for k, nm, *_ in LEVEL5}
    d.update(LEVEL3_NAMES)
    for parts in LEVEL6_SPLIT.values():
        for key, nm, _ in parts:
            d[key] = nm
    d.update({"durable": "내구재", "rent": "집세", "pubsvc": "공공서비스",
              "medicine": "의약품", "egh": "전기·가스·난방", "petro": "석유류",
              "publication": "출판물", "cosmetics": "화장품",
              "indust_other": "기타공업제품", "proc_core": "근원가공식품",
              "proc_noncore": "비근원가공식품", "herb": "화초·인삼",
              "water": "상수도료", "agri_other": "화초·인삼 제외 기타농산물",
              "grain": "곡물", "veg": "채소", "fruit": "과실",
              "livestock": "축산물", "fish": "수산물", "textile": "섬유제품",
              "dining": "외식", "persvc": "외식제외 개인서비스",
              "core": "근원", "noncore": "비근원", "total": "총지수"})
    return d


def summary(assigned: pd.DataFrame) -> pd.DataFrame:
    live = assigned[~assigned["excluded"]]
    out = []
    for lv in ["l1", "l2", "l3", "l4", "l5", "l6"]:
        gs = live.groupby(lv)["weight"].agg(["count", "sum"])
        out.append(dict(level=lv, n_groups=len(gs),
                        n_items=int(gs["count"].sum()),
                        weight=round(float(gs["sum"].sum()), 3)))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- 검증
def validate(cpi: pd.DataFrame, assigned: pd.DataFrame) -> pd.DataFrame:
    """구성원 판정을 공표 집계지수로 교차검증한다.

    단순 상관만 보면 오판한다. 세 가지를 함께 본다.

    1) ``corr_fixed`` — 공식 2022 가중치로 재구성한 전월비와 공표지수의 상관.
       공표지수는 자체 가중구조로 연쇄되므로 가중치 차이만으로도 낮아진다.
    2) ``corr_nnls``  — 구성원은 그대로 두고 가중치만 비음수 최소제곱으로
       추정했을 때의 상관. 이게 크게 오르면 문제는 가중치지 구성원이 아니다.
    3) ``w_corr``     — 추정 가중치와 공식 가중치의 상관. **구성원 판정의
       진짜 지표.** 높으면 구성원이 맞다는 뜻이다.

    여기에 목표계열의 변동성(``sd``)과 무변동 월 비중(``zero_share``)을
    함께 낸다. 출판물처럼 가격이 경직적인(전월비 0인 달 50%) 품목군은
    상관계수 자체가 신뢰할 수 없는 지표다.

    주의: 구성원 수가 많으면(20개 이상) NNLS 가 불안정해져 ``w_corr`` 가
    낮게 나올 수 있다. 그 경우 세 지표를 함께 보고 판단할 것 —
    구성원을 상관 극대화로 탐색하면 반드시 과적합한다(실제로 시도했다가
    책상·청소기가 빠지고 수저·선글라스가 들어오는 결과가 나왔다).
    """
    import numpy as np
    from scipy.optimize import nnls

    live = assigned[~assigned["excluded"]]
    mom = cpi.pct_change()
    rows = []
    for (lv, key), pub in PUBLISHED_CHECK.items():
        if pub not in cpi.columns:
            continue
        sub = live[live[lv] == key]
        mem = [m for m in sub["name"] if m in cpi.columns]
        if not mem:
            continue
        ww = sub.set_index("name")["weight"].reindex(mem).to_numpy(float)
        A = mom[mem].dropna()
        y = mom[pub].reindex(A.index)
        A, y = A[y.notna()], y[y.notna()]
        if len(A) < 24:
            continue
        fixed = (A.to_numpy(float) @ ww) / ww.sum()
        c_fix = float(np.corrcoef(fixed, y)[0, 1])
        try:
            sol, _ = nnls(A.to_numpy(float), y.to_numpy(float))
            c_nnls = float(np.corrcoef(A.to_numpy(float) @ sol, y)[0, 1])
            w_corr = float(np.corrcoef(sol, ww)[0, 1]) if sol.std() > 0 else np.nan
        except Exception:
            c_nnls, w_corr = np.nan, np.nan
        sd = float(y.std() * 100)
        zero = float((y.abs() < 1e-9).mean())
        if c_fix > 0.95 or (w_corr == w_corr and w_corr > 0.85) or zero > 0.3:
            verdict = "OK"
        elif c_fix > 0.85:
            verdict = "확인필요"
        else:
            verdict = "불일치"
        rows.append(dict(level=lv, group=key, 공표지수=pub, n=len(mem),
                         weight=round(float(ww.sum()), 1),
                         corr_fixed=round(c_fix, 4),
                         corr_nnls=round(c_nnls, 4),
                         w_corr=round(w_corr, 3),
                         sd=round(sd, 3), zero=f"{zero:.0%}",
                         판정=verdict))
    return pd.DataFrame(rows)
