"""대시보드용 산출물 — 공표지수 분해와 나우캐스트 결과의 직렬화.

왜 별도 모듈인가
----------------
`cli.py cmd_nowcast` 는 콘솔 출력에 특화돼 있어서 화면에 찍고 버리는 값이
많다. 대시보드는 그 값들이 다시 필요하다. 예측을 두 번 돌리지 않기 위해
nowcast 가 끝날 때 여기로 직렬화해 두고, `tools/make_dashboard.py` 가 그
JSON 만 읽어 HTML 을 만든다.

기여도 분해 규칙
----------------
과거 구간은 **공표 집계지수** 로 분해한다. 458품목 지수를 고정가중으로
직접 합산하면 연쇄·반올림 때문에 총지수와 최대 0.2%p 어긋난다(실측).
공표 집계지수를 쓰면 잔차가 평균 0.055%p 로 줄어든다. 남는 잔차는 감추지
않고 '기타·잔차' 막대로 그대로 표시한다 — 합이 안 맞는 그림은 신뢰를
잃는다.

예측월 막대만 모형 산출(품목군별 dYoY)로 만든다. 담배는 관리품목이라
모형 대상이 아니므로 예측월에는 dYoY=0(전년동월비 유지)으로 둔다.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

# (표시명, l5 품목군 키, 색) — 과거·예측 구간에 동일하게 적용한다.
BUCKETS: list[tuple[str, list[str], str]] = [
    ("농축수산물",           ["grain", "veg", "fruit", "livestock", "fish",
                              "agri_other", "herb"],                    "#2f6fb2"),
    ("석유류",               ["gasoline", "diesel", "oil_other"],        "#d1332e"),
    ("석유류 제외 공업제품",  ["vehicle", "durable_exveh", "textile",
                              "publication", "med_rx", "med_otc",
                              "cosmetics", "indust_other", "proc_core",
                              "proc_noncore"],                          "#0089a8"),
    ("전기·가스·수도",       ["electric", "citygas", "distheat"],        "#57a12b"),
    ("집세+공공서비스",       ["jeonse", "wolse", "pubsvc1", "pubsvc2",
                              "water"],                                 "#8d5bc8"),
    ("외식",                 ["dining"],                                 "#b06a1f"),
    ("외식 제외 서비스",      ["persvc_exdin"],                          "#c9166b"),
]
RESID_LABEL = "기타·잔차"
RESID_COLOR = "#9aa0a6"

# 담배(관리품목)는 hierarchy 에서 excluded 라 l5 가 비어 있다. 과거 분해에서는
# 공업제품 안에 이미 들어가 있으므로 가중치만 공업제품 버킷에 얹는다.
TOBACCO_BUCKET = "석유류 제외 공업제품"

# 버킷 -> 공표 집계지수 조합. (컬럼, 그 컬럼이 차지하는 l5 키들)
# 공표지수가 버킷과 1:1 이 아닌 곳만 조합으로 푼다.
_PUB = {
    "농축수산물":          [("농축수산물", None)],
    "석유류":              [("석유류", None)],
    "전기·가스·수도":      [("전기 · 가스 · 수도", None)],
    "집세+공공서비스":     [("집세", ["jeonse", "wolse"]),
                            ("공공서비스", ["pubsvc1", "pubsvc2", "water"])],
    "외식":                [("외식", None)],
    "외식 제외 서비스":     [("외식제외", None)],
}


def bucket_weights(assigned: pd.DataFrame) -> dict[str, float]:
    """버킷별 가중치(합 1000). hierarchy 배정표에서 만든다."""
    w5 = assigned.groupby("l5")["weight"].sum()
    out: dict[str, float] = {}
    for name, keys, _c in BUCKETS:
        out[name] = float(sum(float(w5.get(k, 0.0)) for k in keys))
    tob = float(assigned[assigned["excluded"]]["weight"].sum())
    out[TOBACCO_BUCKET] = out[TOBACCO_BUCKET] + tob
    return out


def published_decomposition(cpi: pd.DataFrame, assigned: pd.DataFrame,
                            lag: int) -> pd.DataFrame:
    """공표 집계지수 기반 기여도 분해. lag=12 -> YoY, lag=1 -> MoM.

    반환: index=월, 열=버킷명 + '기타·잔차' + '총지수'(공표 실적).
    각 버킷 열의 합 + 잔차 = 총지수. 정의상 정확히 맞는다.
    """
    W = bucket_weights(assigned)
    w5 = assigned.groupby("l5")["weight"].sum()

    def chg(col: str) -> pd.Series:
        s = cpi[col].astype(float)
        return (s / s.shift(lag) - 1.0) * 100.0

    out: dict[str, pd.Series] = {}
    for name, keys, _c in BUCKETS:
        if name == TOBACCO_BUCKET:
            continue                       # 아래에서 잔여로 계산
        parts = _PUB[name]
        acc = None
        for col, sub in parts:
            wk = W[name] if sub is None else float(sum(float(w5.get(k, 0.0))
                                                       for k in sub))
            term = chg(col) * wk / 1000.0
            acc = term if acc is None else acc + term
        out[name] = acc

    # 석유류 제외 공업제품 = 공업제품 전체 기여 - 석유류 기여
    w_ind = W[TOBACCO_BUCKET] + W["석유류"]
    out[TOBACCO_BUCKET] = chg("공업제품") * w_ind / 1000.0 - out["석유류"]

    df = pd.DataFrame(out)[[n for n, _k, _c in BUCKETS]]
    total = chg("총지수")
    df[RESID_LABEL] = total - df.sum(axis=1)
    df["총지수"] = total
    return df


def core_index(cpi: pd.DataFrame, assigned: pd.DataFrame) -> pd.Series:
    """근원(식료품·에너지 제외) 재구성 지수.

    통계청은 이 정의의 집계지수를 DT_1J22112 로 공표하지 않는다. 그래서
    l2=='core' 품목을 고정가중으로 합산해 만든다. **공표 근원지수와 수준
    차이가 있을 수 있으므로 방향과 변화폭만 볼 것.**
    """
    live = assigned[~assigned["excluded"]]
    core = live[live["l2"] == "core"]
    cols = [n for n in core["name"] if n in cpi.columns]
    w = core.set_index("name")["weight"].reindex(cols).astype(float)
    idx = cpi[cols].astype(float).mul(w, axis=1).sum(axis=1) / w.sum()
    return idx.rename("근원")


# ------------------------------------------------------------------ 직렬화
def dump_nowcast(outdir: pathlib.Path, when: pd.Timestamp,
                 table: pd.DataFrame, prev_pub: float,
                 meta: pd.DataFrame, chg_all: dict[str, pd.Series],
                 base: pd.DataFrame | None, freshness: pd.DataFrame,
                 be_rows: list[dict], be_delta: float,
                 level: str, fname: str = "nowcast_latest.json",
                 history: bool = True) -> pathlib.Path:
    """nowcast 결과를 대시보드가 읽을 JSON 으로 떨군다."""
    outdir.mkdir(parents=True, exist_ok=True)
    w = meta.set_index("group")["weight"].astype(float)

    groups: list[dict] = []
    if chg_all:
        avg = pd.concat(chg_all.values(), axis=1).mean(axis=1)
        for g, v in avg.items():
            # 직전월 YoY. base.shift(1).get(when) 는 base 인덱스가 예측월까지
            # 확장돼 있어야만 값을 준다 — 호출부에 그 확장을 기대면 조용히
            # None 이 된다. 직전월을 직접 조회한다.
            prev = np.nan
            if base is not None and g in base.columns:
                prev = float(base[g].get(when - pd.DateOffset(months=1),
                                         np.nan))
            wg = float(w.get(g, np.nan))
            groups.append(dict(
                group=str(g), dyoy=_f(v), prev_yoy=_f(prev),
                yoy=_f(prev + v) if np.isfinite(prev) else None,
                weight=_f(wg),
                contrib=_f((prev + v) * wg / 1000.0)
                if np.isfinite(prev) and np.isfinite(wg) else None,
            ))

    st = freshness["상태"].value_counts().to_dict() if len(freshness) else {}
    payload = dict(
        생성시각=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        예측월=f"{when:%Y-%m}",
        직전실적YoY=_f(prev_pub),
        레벨=level,
        모형=[{k: _f(v) if isinstance(v, (int, float, np.floating)) else str(v)
               for k, v in r.items()} for r in table.to_dict("records")],
        평균=dict(
            headline=_f(table["headline"].mean()),
            MoM=_f(table["MoM"].mean()),
            근원=_f(table["근원"].mean()),
        ) if len(table) else {},
        품목군=groups,
        드라이버=dict(총계=int(len(freshness)),
                      당월=int(st.get("당월", 0)),
                      공표시차=int(st.get("전월(공표시차)", 0)),
                      낡음=int(st.get("낡음", 0)),
                      없음=int(st.get("없음", 0)),
                      문제목록=[r["드라이버"] for r in
                                freshness.to_dict("records")
                                if r["상태"] in ("낡음", "없음")][:20]),
        기저효과=dict(항목=be_rows, 조정=_f(be_delta)),
    )
    p = outdir / fname
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                 encoding="utf-8")
    if history:
        _append_history(outdir, payload)
    return p


def _append_history(outdir: pathlib.Path, payload: dict) -> None:
    """실행할 때마다 예측을 한 줄씩 쌓는다 -> out/nowcast_history.csv.

    CPI 실적은 월 1회만 바뀌므로 대시보드의 '품목별 전월비' 는 한 달 내내
    같은 그림이다. 매일 돌리는 사람에게 정작 필요한 건 **어제 대비 오늘
    예측이 얼마나 움직였는가** 다. 같은 (예측월, 날짜) 는 덮어쓴다.
    """
    avg = payload.get("평균") or {}
    if avg.get("headline") is None:
        return
    row = dict(실행일=pd.Timestamp.now().strftime("%Y-%m-%d"),
               예측월=payload.get("예측월"),
               headline=avg.get("headline"), MoM=avg.get("MoM"),
               근원=avg.get("근원"), 앵커=payload.get("직전실적YoY"),
               당월드라이버=(payload.get("드라이버") or {}).get("당월"))
    f = outdir / "nowcast_history.csv"
    try:
        old = pd.read_csv(f) if f.exists() else pd.DataFrame()
        d = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
        d = d.drop_duplicates(subset=["실행일", "예측월"], keep="last")
        d = d.sort_values(["예측월", "실행일"])
        d.to_csv(f, index=False, encoding="utf-8-sig")
    except Exception:                                   # noqa: BLE001
        pd.DataFrame([row]).to_csv(f, index=False, encoding="utf-8-sig")


def _f(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(f) else round(f, 4)
