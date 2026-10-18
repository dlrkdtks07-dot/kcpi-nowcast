#!/usr/bin/env python3
"""CPI 공표 리뷰 (2026-10-07) — 공표 실적 vs 공표 직전 최종 예측.

무엇을 하나
-----------
1. 괴리 분해 (항등식, tools/error_trace.py 와 같은 식)
       전년비 오차 = (H_{t-1}/H_{t-12}) x [ Σ_성질 (c_k - a_k) + 복원잔차 ]
   c_k = 예측 기여도(전월비 %p), a_k = 실적 기여도(같은 가중치·같은 직전월 수준)
2. 품목 이례 변동 — 각 품목 전월비를 '평년 동월'(직전 5년 같은 달 중앙값)과
   비교해 총지수 기준 %p 로 환산. 괴리 방향을 설명하는 품목을 위로 올린다.
3. 원인 판정 (규칙 기반, 성질마다)
       미등록고시  공공요금 성질/품목이 크게 움직였는데 tariff_events.csv 에 없음
       품목충격    괴리 설명분의 절반 이상이 한 품목
       드라이버    브리지 성질에서 드라이버 신호와 실적의 방향·크기 불일치
       계절이탈    실적이 평년 동월 분포(평균±2σ) 밖
       광범위      성질 내 다수 품목이 같은 방향으로 평년 이탈 (기조 변화)
       편향지속    같은 방향 오차 3개월 이상 연속 (인과 백테스트 D=25)
4. 산출물 (out/review/)
       review_YYYY-MM.html   보고서
       review_YYYY-MM.md     요약 텍스트 (브리핑·Claude 입력용)
       review_YYYY-MM.csv    성질별 분해표
       review_history.csv    월별 적중 이력 (매달 한 줄)
       index.html            이력 목록 — 매달 보고서로 링크

예측값 출처 (우선순위)
    1) out/archive/nowcast_YYYYMM_*.json  — 운영 나우캐스트 스냅샷(성질 분해 포함).
       2026-10-07 부터 cli.py nowcast 가 매번 남긴다. 예측월의 마지막 스냅샷 = 공표 직전 최종.
    2) out/nowcast_history.csv            — 헤드라인·전월비·근원만 있음.
       이 경우 성질 분해는 '재현'(지금 자료로 같은 시점 규율 D=31 재계산)으로 하고,
       운영값과 재현값 차이는 '재현차이'(자료 수정·코드 변경) 막대로 따로 둔다.

    python tools/release_review.py                   # 최신 공표월
    python tools/release_review.py --month 2026-09   # 지정 월
    python tools/release_review.py --auto --open     # 새 공표월이 있을 때만 생성 후 열기
"""
from __future__ import annotations

import argparse
import html as _html
import json
import pathlib
import re
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from bokml import data, hierarchy                                  # noqa: E402
from bokml.routed import data as rd, engine                        # noqa: E402
from bokml.routed.core import _group_mom, core_level, core_members  # noqa: E402
from bokml.routed.nature import contributions, recover_nature      # noqa: E402
from bokml.routed.tariff import L5_NATURE                          # noqa: E402

OUT = ROOT / "out"
RDIR = OUT / "review"
ARC = OUT / "archive"
TCSV = data.CONFIG / "tariff_events.csv"
CONS = data.CONFIG / "consensus.csv"

AGRI_L5 = {"grain": "곡물", "veg": "채소", "fruit": "과실",
           "agri_other": "기타농산물", "herb": "기타농산물"}
EVENT_NAT = ("전기가스수도", "공공서비스")
TARIFF_L5 = ("electric", "citygas", "distheat", "water", "pubsvc1", "pubsvc2", "med_rx")
FRESH = ("곡물", "과실", "채소", "기타농산물", "축산물", "수산물")
OIL_ITEMS = ("휘발유", "경유", "등유", "자동차용LPG")

DRV_LABEL = {
    "oil": "오피넷 휘발유(합성)", "gasoline": "오피넷 휘발유", "diesel": "오피넷 경유",
    "kerosene": "오피넷 등유", "lpg": "오피넷 LPG", "agri": "가락 농산물(합성)",
    "veg": "가락 채소", "fruit": "가락 과실", "grain": "가락 곡물",
    "kamis_veg": "KAMIS 채소 소매", "kamis_fruit": "KAMIS 과일 소매",
    "kamis_grain": "KAMIS 식량 소매", "kamis_other": "KAMIS 특용 소매",
    "kamis_livestock": "KAMIS 축산 소매", "kamis_fish": "KAMIS 수산 소매",
}
CORE_LABEL = {
    "persvc_exdin": "개인서비스(외식 제외)", "dining": "외식", "vehicle": "자동차",
    "durable_exveh": "내구재(자동차 제외)", "textile": "섬유제품", "publication": "출판물",
    "med_otc": "일반의약품", "med_rx": "조제약", "cosmetics": "화장품",
    "indust_other": "기타 공업제품", "proc_core": "가공식품(근원)", "jeonse": "전세",
    "wolse": "월세", "pubsvc1": "공공서비스1", "pubsvc2": "공공서비스2", "water": "상수도",
    "electric": "전기", "citygas": "도시가스", "distheat": "지역난방",
}
TAG_ORDER = ["미등록고시", "고시오차", "품목충격", "드라이버괴리", "드라이버미포착",
             "전가과소", "전가과대", "계절이탈", "계절크기", "광범위", "편향지속", "정상범위", "기타"]
TAG_DESC = {
    "미등록고시": "공공요금·정책 가격 변동이 고시 등록부에 없어 예측에 미반영",
    "고시오차": "고시는 반영했으나 반영폭·시점이 실적과 다름",
    "품목충격": "괴리의 절반 이상이 단일 품목 — 1회성 가능성",
    "드라이버괴리": "일별 드라이버와 CPI 조사가격 방향이 상반",
    "드라이버미포착": "드라이버 무신호 상태에서 CPI 변동 발생",
    "전가과소": "드라이버 방향은 맞았으나 전가 크기 과소",
    "전가과대": "드라이버 변동을 과대 전가",
    "계절이탈": "실적이 평년 동월 분포 밖 — 모형은 평년 계절성 기준",
    "계절크기": "품목 이례 변동 없이 계절 변동 크기만 빗나감 — 계절 SAR 계수 추정오차",
    "광범위": "성질 내 다수 품목이 같은 방향 이탈 — 기조 변화 가능성",
    "편향지속": "같은 방향 오차가 3개월 이상 연속 — 체계적 편향",
    "정상범위": "평소 오차 범위 내 잡음",
    "기타": "규칙상 특정 원인 미식별",
}


# ----------------------------------------------------------------- 유틸
def esc(x) -> str:
    return _html.escape(str(x))


def f(v, d=2, sign=True) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "–"
    if not np.isfinite(v):
        return "–"
    return f"{v:+.{d}f}" if sign else f"{v:.{d}f}"


def nature_of(l5: str) -> str | None:
    return AGRI_L5.get(l5) or L5_NATURE.get(l5)


def _mstr(t) -> str:
    return f"{pd.Timestamp(t):%Y-%m}"


# ----------------------------------------------------------------- 예측값 출처
def load_live(M: pd.Timestamp) -> tuple[dict | None, pd.DataFrame]:
    snaps = sorted(ARC.glob(f"nowcast_{M:%Y%m}_*.json")) if ARC.exists() else []
    snap = None
    if snaps:
        try:
            snap = json.loads(snaps[-1].read_text(encoding="utf-8"))
            snap["_file"] = snaps[-1].name
        except Exception:                                   # noqa: BLE001
            snap = None
    hp = OUT / "nowcast_history.csv"
    hist = pd.DataFrame()
    if hp.exists():
        hist = pd.read_csv(hp, encoding="utf-8-sig")
        hist.columns = [c.strip().lstrip("﻿") for c in hist.columns]
        hist = hist[hist["예측월"].astype(str) == _mstr(M)].sort_values("실행일")
    return snap, hist


def load_consensus(M: pd.Timestamp) -> dict | None:
    if not CONS.exists():
        return None
    try:
        c = pd.read_csv(CONS, comment="#", encoding="utf-8-sig")
        c = c[c["month"].astype(str).str[:7] == _mstr(M)]
        if c.empty:
            return None
        r = c.iloc[-1]
        return dict(yoy=float(r["consensus_yoy"]),
                    note=str(r.get("note", "")) if pd.notna(r.get("note", "")) else "")
    except Exception:                                       # noqa: BLE001
        return None


# ----------------------------------------------------------------- 계산
def item_table(raw: pd.DataFrame, asg: pd.DataFrame, M: pd.Timestamp,
               years: int = 5) -> pd.DataFrame:
    prev = M - pd.DateOffset(months=1)
    live = asg[(~asg["excluded"]) & asg["name"].isin(raw.columns) & (asg["weight"] > 0)]
    live = live.drop_duplicates("name").set_index("name")
    I = raw[live.index].astype(float)
    mom_all = (I / I.shift(1) - 1) * 100
    p0, p1 = I.loc[prev], I.loc[M]
    ok = p0.notna() & p1.notna() & (p0 > 0)
    val = (live["weight"] * p0).where(ok)
    share = val / val.sum()
    past = [M - pd.DateOffset(years=k) for k in range(1, years + 1)]
    pm = mom_all.reindex(past)
    t = pd.DataFrame({
        "l5": live["l5"], "weight": live["weight"],
        "mom": mom_all.loc[M], "norm": pm.median(), "sd": pm.std(),
        "share": share,
    })
    t["nature"] = [nature_of(x) for x in t["l5"]]
    t["contrib"] = t["share"] * t["mom"]
    t["anom"] = t["share"] * (t["mom"] - t["norm"].fillna(0))
    return t[ok]


def nature_season(pan: pd.DataFrame, nat: str, M: pd.Timestamp, years: int = 5):
    lv = pan[nat].astype(float)
    m = (lv / lv.shift(1) - 1) * 100
    v = m.reindex([M - pd.DateOffset(years=k) for k in range(1, years + 1)]).dropna()
    if len(v) < 3:
        return np.nan, np.nan
    return float(v.mean()), float(v.std())


def driver_signals(used: str) -> list[tuple[str, int, float]]:
    return [(c, int(h), float(x)) for c, h, x in
            re.findall(r"([A-Za-z_]+) hl(\d+) ([+-]\d+\.\d+)", used or "")]


def oil_item_preds(used: str) -> dict[str, float]:
    return {k: float(v) for k, v in re.findall(r"([가-힣A-Za-z]+) ([+-]\d+\.\d+)<", used or "")}


def tariff_rows(M: pd.Timestamp) -> pd.DataFrame:
    if not TCSV.exists():
        return pd.DataFrame()
    t = pd.read_csv(TCSV, comment="#", encoding="utf-8-sig")
    if t.empty:
        return t
    t["date"] = pd.to_datetime(t["date"], errors="coerce")
    m0 = t["date"].dt.to_period("M").dt.to_timestamp()
    return t[(m0 == M) | (m0 == M - pd.DateOffset(months=1))]


def history_errors(raw, asg, daily, M, months: int = 12) -> pd.DataFrame | None:
    """M 직전 months 개월 + M 의 인과 백테스트(D=25) 성질별 YoY 기여 오차."""
    try:
        bt = engine.backtest(raw.loc[:M], asg, daily,
                             start=str((M - pd.DateOffset(months=months)).date()),
                             day=25, tariff_csv=TCSV)
    except Exception as e:                                  # noqa: BLE001
        print(f"  (이력 백테스트 생략: {e})")
        return None
    H = raw["총지수"].astype(float)
    sc = pd.Series({t: H[t - pd.DateOffset(months=1)] / H[t - pd.DateOffset(months=12)]
                    for t in bt.index})
    nats = [c[2:] for c in bt.columns if c.startswith("c_")]
    e = pd.DataFrame({k: (bt[f"c_{k}"] - bt[f"a_{k}"]) * sc for k in nats})
    e["_yoy"] = bt["yoy"] - bt["actual_yoy"]
    return e


# ----------------------------------------------------------------- 원인 판정
def diagnose(nat: str, row: dict, items: pd.DataFrame, pan: pd.DataFrame,
             M: pd.Timestamp, scale: float, hist: pd.DataFrame | None,
             trows: pd.DataFrame, K, hz: float, raw: pd.DataFrame) -> dict:
    gap = row["gap_yoy"]
    pred, act = row["pred_mom"], row["act_mom"]
    under = gap < 0
    tags, lines = [], []
    lines.append(f"예측 {f(pred)}% → 실적 {f(act)}% (성질 전월비). "
                 f"총지수 YoY 기여 괴리 {f(gap, 3)}%p, {'과소' if under else '과대'}예측.")

    # 품목
    it = items[items["nature"] == nat].copy()
    it["expl"] = -np.sign(gap) * it["anom"] * scale       # 괴리 방향을 설명하면 +
    top = it.sort_values("expl", ascending=False)
    pos = top[top["expl"] > 0]
    top_items = []
    for name, r in top.head(4).iterrows():
        if r["expl"] < 0.0005:
            break
        top_items.append(dict(name=name, mom=r["mom"], norm=r["norm"],
                              expl=r["expl"], w=r["weight"]))

    # 고시
    tr_nat = trows[trows["item"].isin(it.index)] if len(trows) else trows
    # 평년 동월 대비 1%p 이상 벗어난 요금 품목만 (여름 전기료 환원 같은 계절 변동 제외)
    big_tariff = it[it["l5"].isin(TARIFF_L5)
                    & ((it["mom"] - it["norm"].fillna(0)).abs() >= 1.0)]
    tariff_items = []
    if nat in EVENT_NAT or len(big_tariff):
        if len(tr_nat):
            for _, r in tr_nat.iterrows():
                a = it["mom"].get(r["item"], np.nan)
                lines.append(f"고시 등록부 반영: {r['item']} {f(r['pct'], 1)}% "
                             f"(시행 {r['date']:%Y-%m-%d}) — 실적 품목 전월비 {f(a, 1)}%.")
            if abs(gap) >= 0.01:
                tags.append("고시오차")
        else:
            cand = big_tariff.reindex(big_tariff["mom"].abs().sort_values(ascending=False).index)
            if len(cand) and abs(gap) >= 0.01:
                tags.append("미등록고시")
                for name, r in cand.head(3).iterrows():
                    tariff_items.append(name)
                    lines.append(f"고시 등록부 미등록 변동: {name} 전월비 {f(r['mom'], 1)}% "
                                 f"(평년 동월 {f(r['norm'], 1)}%, 가중치 {r['weight']:.1f}).")

    # 품목 집중도 / 광범위
    if len(pos):
        s1 = pos["expl"].iloc[0] / pos["expl"].sum()
        n_dir = int(((it["mom"] - it["norm"].fillna(0)) * (-np.sign(gap)) > 0).sum())
        if s1 >= 0.5 and pos["expl"].iloc[0] >= 0.005:
            tags.append("품목충격")
            r = pos.iloc[0]
            lines.append(f"단일 품목 주도: {pos.index[0]} 전월비 {f(r['mom'], 1)}% "
                         f"(평년 동월 {f(r['norm'], 1)}%) — 괴리 설명분 {s1 * 100:.0f}%.")
        elif len(it) >= 5 and n_dir / len(it) >= 0.6:
            tags.append("광범위")
            lines.append(f"광범위 이탈: {n_dir}/{len(it)} 품목이 평년 동월을 "
                         f"{'상회' if under else '하회'}.")

    # 드라이버
    sig = driver_signals(row["used"])
    if nat == "석유류":
        ip = oil_item_preds(row["used"])
        parts = []
        for k in OIL_ITEMS:
            if k in raw.columns and k in ip:
                a = (raw[k][M] / raw[k][M - pd.DateOffset(months=1)] - 1) * 100
                parts.append(f"{k} 예측 {f(ip[k])}%/실적 {f(a)}%")
        if parts:
            lines.append("품목별: " + ", ".join(parts) + ".")
    if sig:
        desc = []
        for c, hl, x in sig:
            col = c if c in DRV_LABEL else c
            n_obs = ""
            kc = c if K.has(c) else ("agri_" + c if K.has("agri_" + c) else
                                     ("opi_" + c if K.has("opi_" + c) else None))
            if kc is not None:
                last = K.last.get(kc)
                n = sum(1 for d in (5, 15, 25)
                        if last is not None and M + pd.Timedelta(days=d - 1) <= last)
                n_obs = f", 조사일 {n}/3"
            desc.append(f"{DRV_LABEL.get(col, col)} {f(x)}% (hl{hl}{n_obs})")
        lines.append("드라이버 당월 신호: " + "; ".join(desc) + ".")
        c0, _, x0 = max(sig, key=lambda s: abs(s[2]))
        if nat != "석유류" and abs(act - pred) >= 0.3:
            if abs(x0) < 0.1:
                tags.append("드라이버미포착")
            elif np.sign(x0) != np.sign(act) and abs(act) >= 0.3:
                tags.append("드라이버괴리")
                lines.append(f"{DRV_LABEL.get(c0, c0)} 방향({f(x0)}%)과 CPI 실적({f(act)}%) 상반 — "
                             "소매 조사품목·조사시점·규격 차이 점검 대상.")
            elif abs(pred) < abs(act):
                tags.append("전가과소")
            else:
                tags.append("전가과대")
        elif nat == "석유류" and abs(gap) >= 0.01:
            tags.append("전가과소" if abs(pred) < abs(act) else "전가과대")

    # 계절
    mu, sd = nature_season(pan, nat, M)
    if np.isfinite(mu):
        lines.append(f"평년 동월(최근 5년) {f(mu)}% ± {f(sd, 2, False)}.")
        if abs(act - mu) > max(2 * sd, 0.3) and abs(pred - mu) < abs(act - mu):
            tags.append("계절이탈")
        elif abs(mu) >= 0.5 and abs(act - pred) >= 0.3 and not top_items_sig(it, gap):
            tags.append("계절크기")
            lines.append("품목 단위 이례 변동 없음 — 평년 범위 내 계절 변동 크기 추정 오차.")
    if nat in FRESH and hz > 0:
        lines.append(f"명절 노출월(조사일 기준 {hz:.2f}) — 명절 수요 효과 추정오차 가능.")

    # 이력
    ratio = np.nan
    streak = 0
    if hist is not None and nat in hist.columns:
        h = hist[nat]
        past = h[h.index < M].dropna()
        if len(past) >= 6:
            mae = float(past.abs().mean())
            ratio = abs(gap) / mae if mae > 0 else np.nan
            lines.append(f"최근 {len(past)}개월 인과 백테스트 MAE {mae:.3f}%p — 이번 괴리 {ratio:.1f}배.")
        streak = 1
        for v in reversed(past.tail(6).tolist()):
            if np.sign(v) == np.sign(gap) and v != 0:
                streak += 1
            else:
                break
        if streak >= 3:
            tags.append("편향지속")
            lines.append(f"{streak}개월 연속 {'과소' if under else '과대'}예측.")
    if not tags:
        tags.append("정상범위" if (np.isfinite(ratio) and ratio < 1.2) else "기타")
    tags = sorted(set(tags), key=TAG_ORDER.index)
    return dict(nature=nat, tags=tags, lines=lines, top_items=top_items, ratio=ratio,
                tariff_items=tariff_items,
                reason=plain_reason(tags, top_items, sig, pred, act, under, streak,
                                    tariff_items))


def _items_txt(top_items, n=2) -> str:
    return ", ".join(f"{x['name']} {x['mom']:+.1f}%" for x in top_items[:n])


def plain_reason(tags, top_items, sig, pred, act, under, streak, tariff_items) -> str:
    """한 줄 설명 (요약 화면용)."""
    t = set(tags)
    if "미등록고시" in t:
        return f"{', '.join(tariff_items[:2])} 요금 변동이 예측에 안 들어감"
    if "품목충격" in t and top_items:
        x = top_items[0]
        r = f"{x['name']} {x['mom']:+.1f}% (평소 {x['norm']:+.1f}%)"
        if "드라이버괴리" in t and sig:
            c, _, v = max(sig, key=lambda s: abs(s[2]))
            r += f" — {DRV_LABEL.get(c, c)}({v:+.1f}%)는 반대로 움직여 못 잡음"
        return r
    if ("드라이버괴리" in t or "드라이버미포착" in t) and sig:
        c, _, v = max(sig, key=lambda s: abs(s[2]))
        return f"{DRV_LABEL.get(c, c)} {v:+.1f}% 인데 실제 {act:+.1f}% — 지표가 못 잡음"
    if ("전가과소" in t or "전가과대" in t) and sig:
        c, _, v = max(sig, key=lambda s: abs(s[2]))
        how = "덜" if "전가과소" in t else "더"
        return f"{DRV_LABEL.get(c, c)} {v:+.1f}% 를 {how} 반영 (예측 {pred:+.1f}% vs 실제 {act:+.1f}%)"
    if "계절이탈" in t and top_items:
        return f"평소 이맘때와 달리 {'올랐음' if act > pred else '내렸음'}: {_items_txt(top_items)}"
    if "계절크기" in t:
        return f"계절 변동 폭을 {'작게' if under else '크게'} 봄 (예측 {pred:+.1f}% vs 실제 {act:+.1f}%)"
    if "광범위" in t:
        return f"품목 전반이 {'더 오름' if under else '더 내림'}: {_items_txt(top_items)}"
    if "편향지속" in t:
        r = f"{streak}개월 연속 {'낮게' if under else '높게'} 예측"
        return r + (f": {_items_txt(top_items)}" if top_items else "")
    if top_items:
        return _items_txt(top_items)
    return f"예측 {pred:+.2f}% vs 실제 {act:+.2f}%"


def top_items_sig(it: pd.DataFrame, gap: float) -> bool:
    """괴리 방향으로 0.005%p 이상 설명하는 품목이 있나."""
    return bool(((-np.sign(gap) * it["anom"]) >= 0.005).any())


# ----------------------------------------------------------------- 메인 계산
def review(M: pd.Timestamp | None = None, with_hist: bool = True) -> dict:
    print("[리뷰] 자료 적재")
    asg = hierarchy.assign(data.load_items())
    raw = rd.load_raw()
    daily = rd.load_daily(refresh_recent_agri=False)
    last = raw["총지수"].dropna().index.max()
    M = last if M is None else pd.Timestamp(M)
    if M > last:
        raise SystemExit(f"{_mstr(M)} 실적이 아직 없다 (최신 공표 {_mstr(last)}).")
    prev = M - pd.DateOffset(months=1)
    raw_m = raw.loc[:M]
    H = raw["총지수"].astype(float)
    scale = float(H[prev] / H[M - pd.DateOffset(months=12)])
    act_mom = float((H[M] / H[prev] - 1) * 100)
    act_yoy = float((H[M] / H[M - pd.DateOffset(months=12)] - 1) * 100)

    print(f"[리뷰] {_mstr(M)} 재현 예측 (D=31, 시점 규율 동일)")
    K = engine.Kernels(daily, raw_m.index)
    rep = engine.predict_month(raw_m, asg, M, 31, K, tariff_csv=TCSV)
    w = rep["weights"]
    pan, _, _ = recover_nature(raw_m, asg, fit_end=prev)
    act_n = np.log(pan.loc[M] / pan.loc[prev]) * 100
    a_c = contributions(act_n, pan.loc[prev], w)

    snap, hist_rows = load_live(M)
    src = "replay"
    c_live = rep["contrib"].copy()
    pred_live = rep["pred"].copy()
    used = dict(rep["used"])
    live_yoy, live_mom = rep["yoy"], rep["mom"]
    live_core = rep["core"]["yoy"] if rep.get("core") else np.nan
    live_date = None
    if snap is not None:
        src = "archive"
        g = {d["group"]: d for d in snap.get("품목군", [])}
        c_live = pd.Series({k: float(g[k]["contrib_mom"]) for k in w.index if k in g})
        pred_live = pd.Series({k: float(np.log1p(g[k]["mom"] / 100) * 100)
                               for k in w.index if k in g})
        used.update({k: g[k].get("used", used.get(k, "")) for k in g})
        live_yoy = float(snap["평균"]["headline"])
        live_mom = float(snap["평균"]["MoM"])
        live_core = float(snap["평균"].get("근원") or np.nan)
        live_date = snap.get("실행일") or snap.get("생성시각", "")[:10]
    elif len(hist_rows):
        src = "history"
        r0 = hist_rows.iloc[-1]
        live_yoy, live_mom = float(r0["headline"]), float(r0["MoM"])
        live_core = float(r0["근원"])
        live_date = str(r0["실행일"])

    # 성질 분해표
    nat_rows = []
    for k in w.index:
        c = float(c_live.get(k, rep["contrib"][k]))
        nat_rows.append(dict(
            nature=k, weight=float(w[k]),
            pred_mom=float(np.expm1(pred_live.get(k, rep["pred"][k]) / 100) * 100),
            act_mom=float(np.expm1(act_n[k] / 100) * 100),
            c=c, a=float(a_c[k]), gap_mom=c - float(a_c[k]),
            gap_yoy=(c - float(a_c[k])) * scale, used=str(used.get(k, ""))))
    nt = pd.DataFrame(nat_rows).set_index("nature")
    resid = -(act_mom - float(a_c.sum())) * scale
    total_gap = live_yoy - act_yoy
    vint = total_gap - float(nt["gap_yoy"].sum()) - resid   # 운영값과 재현 분해 차이
    extra = {"복원잔차": resid}
    if abs(vint) >= 0.0005:
        extra["재현차이"] = vint

    # 근원
    core = None
    if rep.get("core"):
        C = core_level(raw_m, asg)
        cs = float(C[prev] / C[M - pd.DateOffset(months=12)])
        act_core_yoy = float((C[M] / C[M - pd.DateOffset(months=12)] - 1) * 100)
        act_core_mom = float((C[M] / C[prev] - 1) * 100)
        mem = core_members(asg, raw_m.columns)
        L = pd.Series({g: float((raw_m.loc[prev, wg.index] * wg).sum()) for g, wg in mem.items()})
        sh = L / L.sum()
        rows = []
        cd = (snap or {}).get("근원분해") or {}
        c_src = pd.Series(cd.get("contrib") or rep["core"]["contrib"])
        p_src = pd.Series(cd.get("pred") or rep["core"]["pred"])
        u_src = cd.get("used") or rep["core"]["used"]
        for g, wg in mem.items():
            am = float(_group_mom(raw_m, wg).loc[M])
            pc = float(c_src.get(g, np.nan))
            pm = float(np.expm1(p_src.get(g, np.nan) / 100) * 100)
            rows.append(dict(group=g, label=CORE_LABEL.get(g, g), pred_mom=pm, act_mom=am,
                             c=pc, a=float(sh[g] * am), gap_yoy=(pc - float(sh[g] * am)) * cs,
                             used=u_src.get(g, "")))
        ct = pd.DataFrame(rows).set_index("group").sort_values("gap_yoy", key=abs, ascending=False)
        core = dict(pred_yoy=live_core, replay_yoy=rep["core"]["yoy"], act_yoy=act_core_yoy,
                    pred_mom=float(cd.get("mom", rep["core"]["mom"])), act_mom=act_core_mom,
                    table=ct, src="archive" if cd else "replay")

    items = item_table(raw_m, asg, M)
    hist = history_errors(raw, asg, daily, M) if with_hist else None
    trows = tariff_rows(M)
    try:
        from bokml.routed.holidays import holiday_exposure
        hz = float(holiday_exposure(pd.DatetimeIndex([M])).iloc[0, 0])
    except Exception:                                       # noqa: BLE001
        hz = 0.0

    # 진단 대상: |괴리| 큰 순, 누적 85% 또는 0.01%p 이상, 최대 6개
    order = nt["gap_yoy"].abs().sort_values(ascending=False)
    tot = order.sum()
    picks, cum = [], 0.0
    for k, v in order.items():
        if v < 0.008 or len(picks) >= 6:
            break
        picks.append(k)
        cum += v
        if tot > 0 and cum / tot >= 0.85 and len(picks) >= 3:
            break
    diag = [diagnose(k, nt.loc[k].to_dict(), items, pan, M, scale, hist, trows, K, hz, raw)
            for k in picks]
    nt["판정"] = ""
    for d in diag:
        nt.loc[d["nature"], "판정"] = ", ".join(d["tags"])

    band80 = None
    if hist is not None and "_yoy" in hist:
        past = hist["_yoy"][hist.index < M].dropna()
        if len(past) >= 6:
            band80 = float(past.abs().quantile(0.8))

    return dict(M=M, prev=prev, scale=scale, act_yoy=act_yoy, act_mom=act_mom,
                live_yoy=live_yoy, live_mom=live_mom, live_core=live_core,
                replay_yoy=rep["yoy"], replay_mom=rep["mom"], src=src, live_date=live_date,
                snap_file=(snap or {}).get("_file"), hist_rows=hist_rows, nt=nt,
                extra=extra, core=core, items=items, diag=diag, hist=hist,
                band80=band80, cons=load_consensus(M), trows=trows, hz=hz)


# ----------------------------------------------------------------- 서술
def narrative(R: dict) -> dict:
    M = R["M"]
    gap = R["live_yoy"] - R["act_yoy"]
    nt = R["nt"]
    head = (f"{M:%Y년 %-m월}" if sys.platform != "win32" else f"{M.year}년 {M.month}월")
    s = [f"{head} 소비자물가 전년동월비 {R['act_yoy']:.2f}% (공표 기준 {R['act_yoy']:.1f}%). "
         f"모형 최종 예측 {R['live_yoy']:.2f}% ({R['live_yoy']:.1f}%), 괴리 {f(gap)}%p — "
         f"{'과소' if gap < 0 else '과대'}예측."]
    if round(R["act_yoy"], 1) == round(R["live_yoy"], 1):
        s.append("소수 첫째 자리 기준 적중.")
    if R["band80"] is not None:
        s.append(f"최근 12개월 인과 백테스트 80% 오차폭 ±{R['band80']:.2f}%p "
                 f"{'이내' if abs(gap) <= R['band80'] else '초과'}.")
    if R["cons"]:
        cg = R["cons"]["yoy"] - R["act_yoy"]
        s.append(f"컨센서스 {R['cons']['yoy']:.2f}% (괴리 {f(cg)}%p) — "
                 f"{'모형 우위' if abs(gap) < abs(cg) else ('동률' if abs(gap) == abs(cg) else '컨센서스 우위')}.")
    same = nt[np.sign(nt["gap_yoy"]) == np.sign(gap)].sort_values("gap_yoy", key=abs, ascending=False)
    opp = nt[np.sign(nt["gap_yoy"]) != np.sign(gap)].sort_values("gap_yoy", key=abs, ascending=False)
    dmap = {d["nature"]: d for d in R["diag"]}

    def lab(k):
        d = dmap.get(k)
        t = f" [{', '.join(d['tags'])}]" if d else ""
        ti = ""
        if d and d["top_items"]:
            ti = " — " + ", ".join(f"{x['name']} {f(x['mom'], 1)}%(평년 {f(x['norm'], 1)}%)"
                                   for x in d["top_items"][:2])
        return f"{k} {f(nt.loc[k, 'gap_yoy'], 3)}%p{t}{ti}"

    drivers = [lab(k) for k in same.index[:3] if abs(same.loc[k, "gap_yoy"]) >= 0.005]
    offs = [lab(k) for k in opp.index[:2] if abs(opp.loc[k, "gap_yoy"]) >= 0.005]
    if drivers:
        s.append("주요인: " + "; ".join(drivers) + ".")
    if offs:
        s.append("상쇄: " + "; ".join(offs) + ".")
    if "재현차이" in R["extra"]:
        s.append(f"운영 예측과 현재 자료 재현 간 차이 {f(R['extra']['재현차이'], 3)}%p "
                 "(공표 후 드라이버 소급 수집·코드 변경분).")
    if R["core"]:
        c = R["core"]
        cg = c["pred_yoy"] - c["act_yoy"]
        tg = c["table"].index[0]
        s.append(f"근원(재구성) {c['act_yoy']:.2f}% vs 예측 {c['pred_yoy']:.2f}% ({f(cg)}%p), "
                 f"최대 괴리 {c['table'].loc[tg, 'label']} {f(c['table'].loc[tg, 'gap_yoy'], 3)}%p.")

    # 조치
    acts = []
    for d in R["diag"]:
        k, t = d["nature"], d["tags"]
        if "미등록고시" in t:
            names = d.get("tariff_items") or [k]
            acts.append(f"{', '.join(names)}: config/tariff_events.csv 사후 등록 — 시행일이 월중이면 "
                        "잔여분이 다음 달로 이월 반영됨.")
        if "품목충격" in t and d["top_items"]:
            x = d["top_items"][0]
            acts.append(f"{x['name']}({k}) 전월비 {f(x['mom'], 1)}% 1회성 여부 확인 — "
                        "다음 달 되돌림 가능성 감안.")
        if "드라이버괴리" in t or "드라이버미포착" in t:
            acts.append(f"{k}: 드라이버 매핑·조사시점 점검 (tools/kamis_coverage.py, "
                        "config/garak_map.csv).")
        if "편향지속" in t:
            acts.append(f"{k}: 같은 방향 오차 지속 — 계절 SAR 수준 이동 또는 브리지 계수 점검 "
                        "(python tools/error_trace.py 로 장기 확인).")
        if "전가과소" in t or "전가과대" in t:
            acts.append(f"{k}: 브리지 전가 {'과소' if '전가과소' in t else '과대'} — 드라이버 당월 신호 대비 "
                        "예측 크기 확인, 반복 시 반감기·계수 점검.")
        if "계절이탈" in t:
            acts.append(f"{k}: 평년 계절성 이탈 — 다음 달 같은 방향 지속 여부 모니터.")
    if not acts:
        acts.append("특이 조치 없음 — 평소 오차 범위 내.")
    return dict(summary=s, actions=list(dict.fromkeys(acts)))


# ----------------------------------------------------------------- 차트
def svg_gap(nt: pd.DataFrame, extra: dict) -> str:
    s = pd.concat([nt["gap_yoy"], pd.Series(extra)])
    s = s.reindex(s.abs().sort_values(ascending=False).index)
    n = len(s)
    W, rh, L, Rm = 640, 22, 110, 70
    Hh = n * rh + 30
    m = max(float(s.abs().max()), 0.02) * 1.35   # 값 라벨 자리
    cx = L + (W - L - Rm) / 2
    sx = (W - L - Rm) / 2 / m
    o = [f'<svg class="chart" viewBox="0 0 {W} {Hh}" role="img">']
    for i, (k, v) in enumerate(s.items()):
        y = 8 + i * rh
        x0, x1 = (cx, cx + v * sx) if v >= 0 else (cx + v * sx, cx)
        cls = "bar-up" if v > 0 else "bar-dn"
        if k in extra:
            cls += " bar-x"
        o.append(f'<text class="itemlab" x="{L - 8}" y="{y + 14}">{esc(k)}</text>')
        o.append(f'<rect class="{cls}" x="{x0:.1f}" y="{y + 3}" width="{max(x1 - x0, 0.8):.1f}" '
                 f'height="{rh - 8}" rx="2"><title>{esc(k)} {v:+.3f}%p</title></rect>')
        tx = x1 + 5 if v >= 0 else x0 - 5
        anc = "start" if v >= 0 else "end"
        o.append(f'<text class="val" x="{tx:.1f}" y="{y + 14}" text-anchor="{anc}">{v:+.3f}</text>')
    o.append(f'<line x1="{cx}" x2="{cx}" y1="4" y2="{Hh - 22}" class="axis"/>')
    o.append(f'<text class="tick" x="{L}" y="{Hh - 6}">← 과소예측 (실적 &gt; 예측)</text>')
    o.append(f'<text class="tick" x="{W - Rm}" y="{Hh - 6}" text-anchor="end">과대예측 →</text>')
    o.append("</svg>")
    return "".join(o)


def svg_path(hr: pd.DataFrame, act: float) -> str:
    if hr is None or len(hr) < 2:
        return '<p class="muted">예측 이력이 2회 미만이라 추이 생략.</p>'
    d = hr[["실행일", "headline"]].dropna()
    vals = list(d["headline"].astype(float)) + [act]
    lo, hi = min(vals) - 0.05, max(vals) + 0.05
    W, Hh, L, B, T, Rm = 640, 200, 44, 28, 12, 60
    n = len(d)
    X = lambda i: L + (W - L - Rm) * (i / max(n - 1, 1))
    Y = lambda v: T + (Hh - T - B) * (1 - (v - lo) / (hi - lo))
    o = [f'<svg class="chart" viewBox="0 0 {W} {Hh}">']
    for t in np.linspace(lo, hi, 5):
        o.append(f'<line class="grid" x1="{L}" x2="{W - Rm}" y1="{Y(t):.1f}" y2="{Y(t):.1f}"/>'
                 f'<text class="tick" x="{L - 6}" y="{Y(t) + 3:.1f}" text-anchor="end">{t:.2f}</text>')
    o.append(f'<line class="act" x1="{L}" x2="{W - Rm}" y1="{Y(act):.1f}" y2="{Y(act):.1f}"/>'
             f'<text class="endlab" x="{W - Rm + 4}" y="{Y(act) + 4:.1f}">실적 {act:.2f}</text>')
    pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(d["headline"].astype(float)))
    o.append(f'<polyline class="line-head" points="{pts}"/>')
    for i, (dt, v) in enumerate(zip(d["실행일"], d["headline"].astype(float))):
        o.append(f'<circle class="line-head-dot" cx="{X(i):.1f}" cy="{Y(v):.1f}" r="3">'
                 f'<title>{esc(dt)} {v:.2f}%</title></circle>')
        if i in (0, n - 1) or n <= 8:
            o.append(f'<text class="tick" x="{X(i):.1f}" y="{Hh - 8}" text-anchor="middle">{esc(str(dt)[5:])}</text>')
    o.append("</svg>")
    return "".join(o)


# ----------------------------------------------------------------- 출력
CSS = """
:root{--bg:#fcfcfb;--card:#fff;--ink:#1a1a19;--ink2:#4a4a48;--muted:#7a7a78;--line:#e3e3e0;
 --grid:#ececea;--up:#d1332e;--down:#2f6fb2;--warnbg:#fff7e6;--warnln:#e0a800;--tag:#f1f1ee}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#1a1a19;--card:#232322;
 --ink:#f2f2f0;--ink2:#c8c8c4;--muted:#9a9a96;--line:#3a3a38;--grid:#333331;--up:#f0736e;
 --down:#7aa8dd;--warnbg:#33290f;--tag:#2e2e2c}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
 font:14px/1.6 "Malgun Gothic","맑은 고딕",-apple-system,"Noto Sans KR",sans-serif}
.wrap{max-width:1000px;margin:0 auto;padding:28px 16px 56px}
h1{font-size:20px;margin:0 0 2px}.sub{color:var(--muted);font-size:12.5px;margin-bottom:18px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:18px}
@media(max-width:760px){.kpis{grid-template-columns:repeat(2,1fr)}}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.kpi-l{font-size:12px;color:var(--muted)}.kpi-v{font-size:26px;font-weight:650;line-height:1.2}
.kpi-s{font-size:11.5px;color:var(--muted);margin-top:4px}
.up{color:var(--up)}.down{color:var(--down)}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px 12px;margin-bottom:16px}
.card h2{font-size:14.5px;margin:0 0 4px}.note{font-size:11.5px;color:var(--muted);margin:0 0 10px}
.chart{width:100%;height:auto;display:block}
.tick{font-size:10.5px;fill:var(--muted)}.val{font-size:10px;fill:var(--ink2)}
.itemlab{font-size:11px;fill:var(--ink2);text-anchor:end}
.bar-up{fill:var(--up)}.bar-dn{fill:var(--down)}.bar-x{opacity:.45}
.axis{stroke:var(--ink2);stroke-width:1}.grid{stroke:var(--grid)}
.act{stroke:var(--up);stroke-width:1.5;stroke-dasharray:5 3}
.line-head{fill:none;stroke:var(--ink);stroke-width:2}.line-head-dot{fill:var(--ink)}
.endlab{font-size:11px;fill:var(--up);font-weight:600}
.tbl{width:100%;border-collapse:collapse;font-size:12px}
.tbl th,.tbl td{padding:5px 7px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
.tbl th:first-child,.tbl td:first-child{text-align:left}
.tbl td.l{text-align:left;white-space:normal;color:var(--ink2);font-size:11px}
.tbl th{color:var(--muted);font-weight:550;font-size:11px}
.scroll{overflow-x:auto}
ul.sum{margin:0;padding-left:18px}ul.sum li{margin:3px 0}
.dg{border-top:1px solid var(--line);padding:10px 0 6px}.dg:first-of-type{border-top:0}
.dg h3{font-size:13.5px;margin:0 0 4px}.dg ul{margin:4px 0;padding-left:18px;font-size:12.5px;color:var(--ink2)}
.tag{display:inline-block;background:var(--tag);border:1px solid var(--line);border-radius:4px;
 padding:0 6px;font-size:11px;margin-left:4px;font-weight:500}
.warn{background:var(--warnbg);border-left:3px solid var(--warnln);padding:8px 12px;border-radius:0 6px 6px 0;font-size:12.5px;margin-bottom:14px}
.muted{color:var(--muted);font-size:12.5px}
footer{color:var(--muted);font-size:11.5px;margin-top:22px;line-height:1.7}
a{color:var(--down)}
"""


def _cls(v):
    return "up" if v > 0 else ("down" if v < 0 else "")


def render_detail(R: dict, N: dict) -> str:
    M, nt = R["M"], R["nt"]
    gap = R["live_yoy"] - R["act_yoy"]
    src_txt = {"archive": f"운영 스냅샷 {R['snap_file']}",
               "history": f"운영 이력 {R['live_date']} 실행분 (성질 분해는 재현값)",
               "replay": "운영 기록 없음 — 재현값"}[R["src"]]
    kpi = [
        ("실적 YoY", f"{R['act_yoy']:.2f}%", f"공표 기준 {R['act_yoy']:.1f}% · 전월비 {f(R['act_mom'])}%"),
        ("최종 예측 YoY", f"{R['live_yoy']:.2f}%",
         f"괴리 <b class='{_cls(gap)}'>{f(gap)}%p</b> · 전월비 {f(R['live_mom'])}%"),
    ]
    if R["core"]:
        c = R["core"]
        cg = c["pred_yoy"] - c["act_yoy"]
        kpi.append(("근원(재구성) 실적/예측", f"{c['act_yoy']:.2f}%",
                    f"예측 {c['pred_yoy']:.2f}% · 괴리 <b class='{_cls(cg)}'>{f(cg)}%p</b>"))
    if R["cons"]:
        cg = R["cons"]["yoy"] - R["act_yoy"]
        kpi.append(("컨센서스", f"{R['cons']['yoy']:.2f}%", f"괴리 {f(cg)}%p"))
    else:
        b = R["band80"]
        kpi.append(("평소 오차(80%)", f"±{b:.2f}" if b is not None else "–",
                    "최근 12개월 인과 백테스트" + (" · 이번 달 초과" if b is not None and abs(gap) > b else "")))
    kpis = "".join(f'<div class="kpi"><div class="kpi-l">{a}</div><div class="kpi-v">{b}</div>'
                   f'<div class="kpi-s">{c}</div></div>' for a, b, c in kpi)

    rows = ""
    for k, r in nt.sort_values("gap_yoy", key=abs, ascending=False).iterrows():
        rows += (f"<tr><td>{esc(k)}</td><td>{r['weight']:.1f}</td><td>{f(r['pred_mom'])}</td>"
                 f"<td>{f(r['act_mom'])}</td><td>{f(r['c'], 3)}</td><td>{f(r['a'], 3)}</td>"
                 f"<td class='{_cls(r['gap_yoy'])}'><b>{f(r['gap_yoy'], 3)}</b></td>"
                 f"<td class='l'>{esc(r['판정'])}</td><td class='l'>{esc(r['used'])[:90]}</td></tr>")
    for k, v in R["extra"].items():
        rows += (f"<tr><td>{esc(k)}</td><td colspan=5 class='l'>"
                 f"{'성질 지수 NNLS 복원 오차 (모형 탓 아님)' if k == '복원잔차' else '운영 예측 − 현재 자료 재현 (자료 소급·코드 변경)'}"
                 f"</td><td class='{_cls(v)}'><b>{f(v, 3)}</b></td><td></td><td></td></tr>")
    rows += (f"<tr><td><b>합계</b></td><td></td><td></td><td></td><td></td><td></td>"
             f"<td class='{_cls(gap)}'><b>{f(gap, 3)}</b></td><td></td><td></td></tr>")

    dg = ""
    for d in R["diag"]:
        tags = "".join(f'<span class="tag" title="{esc(TAG_DESC[t])}">{esc(t)}</span>' for t in d["tags"])
        li = "".join(f"<li>{esc(x)}</li>" for x in d["lines"])
        ti = ""
        if d["top_items"]:
            ti = ("<table class='tbl'><thead><tr><th>설명 품목</th><th>가중치</th><th>전월비 %</th>"
                  "<th>평년 동월 %</th><th>괴리 설명분 %p</th></tr></thead><tbody>"
                  + "".join(f"<tr><td>{esc(x['name'])}</td><td>{x['w']:.1f}</td><td>{f(x['mom'], 1)}</td>"
                            f"<td>{f(x['norm'], 1)}</td><td>{f(x['expl'], 3)}</td></tr>"
                            for x in d["top_items"]) + "</tbody></table>")
        dg += f'<div class="dg"><h3>{esc(d["nature"])} {tags}</h3><ul>{li}</ul>{ti}</div>'
    if not dg:
        dg = '<p class="muted">0.008%p 이상 괴리 성질 없음.</p>'

    core = ""
    if R["core"]:
        ct = R["core"]["table"]
        core = "".join(
            f"<tr><td>{esc(r['label'])}</td><td>{f(r['pred_mom'])}</td><td>{f(r['act_mom'])}</td>"
            f"<td class='{_cls(r['gap_yoy'])}'><b>{f(r['gap_yoy'], 3)}</b></td><td class='l'>{esc(r['used'])}</td></tr>"
            for _, r in ct.head(10).iterrows())
        core = (f"<div class='card'><h2>근원 품목군 괴리</h2><p class='note'>재구성 근원지수(식료품·에너지 제외) 기준, "
                f"{'운영 스냅샷' if R['core'].get('src') == 'archive' else '재현 예측(D=31)'} 대비. 괴리 = 예측 − 실적 기여(근원 YoY %p).</p><div class='scroll'>"
                f"<table class='tbl'><thead><tr><th>품목군</th><th>예측 전월비</th><th>실적 전월비</th>"
                f"<th>괴리 %p</th><th>경로</th></tr></thead><tbody>{core}</tbody></table></div></div>")

    it = R["items"].copy()
    it["anom_y"] = it["anom"] * R["scale"]
    top = it.reindex(it["anom_y"].abs().sort_values(ascending=False).index).head(12)
    itrows = "".join(
        f"<tr><td>{esc(n)}</td><td>{esc(r['nature'] or '')}</td><td>{r['weight']:.1f}</td>"
        f"<td>{f(r['mom'], 1)}</td><td>{f(r['norm'], 1)}</td><td class='{_cls(r['anom_y'])}'>{f(r['anom_y'], 3)}</td></tr>"
        for n, r in top.iterrows())

    warn = ""
    if R["src"] != "archive":
        warn = ('<div class="warn">이 달은 운영 스냅샷이 없어 성질 분해를 현재 자료 재현값으로 했다. '
                '운영값과의 차이는 \'재현차이\' 행에 따로 둔다. 2026-10-07 이후 예측월부터는 '
                '운영 스냅샷(out/archive)으로 분해한다.</div>')
    summ = "".join(f"<li>{esc(x)}</li>" for x in N["summary"])
    acts = "".join(f"<li>{esc(x)}</li>" for x in N["actions"])
    tagdef = "".join(f"<li><b>{esc(k)}</b> — {esc(v)}</li>" for k, v in TAG_DESC.items())
    mtxt = f"{M.year}년 {M.month}월"
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CPI 공표 리뷰 {M:%Y-%m}</title><style>{CSS}</style></head><body><div class="wrap">
<h1>CPI 공표 리뷰 — {mtxt}</h1>
<div class="sub">예측 출처: {esc(src_txt)} · 보고서 생성 {pd.Timestamp.now():%Y-%m-%d %H:%M} ·
 <a href="index.html">월별 이력</a> · <a href="../dashboard.html">대시보드</a></div>
{warn}
<div class="kpis">{kpis}</div>
<div class="card"><h2>요약</h2><ul class="sum">{summ}</ul></div>
<div class="card"><h2>성질별 괴리 분해 (총지수 YoY 기여 %p)</h2>
<p class="note">괴리 = 예측 기여 − 실적 기여, 전년비 환산. 막대 합 = 총 괴리(항등식).
 빨강 = 과대예측, 파랑 = 과소예측. 흐린 막대는 모형 외 항목.</p>
{svg_gap(nt, R['extra'])}
<details><summary class="muted">표로 보기</summary><div class="scroll"><table class="tbl"><thead><tr>
<th>성질</th><th>가중치</th><th>예측 전월비</th><th>실적 전월비</th><th>예측 기여</th><th>실적 기여</th>
<th>괴리 %p</th><th>판정</th><th>경로</th></tr></thead><tbody>{rows}</tbody></table></div></details></div>
<div class="card"><h2>원인 진단</h2><p class="note">괴리 상위 성질. 판정 태그는 규칙 기반이며 마우스를 올리면 정의가 나온다.</p>{dg}</div>
{core}
<div class="card"><h2>품목 이례 변동 상위</h2><p class="note">평년 동월 = 직전 5년 같은 달 전월비 중앙값.
 이례 기여 = 총지수 비중 × (실적 − 평년), YoY %p 환산. 모형 오차가 아니라 '평소와 다른 움직임'의 크기.</p>
<div class="scroll"><table class="tbl"><thead><tr><th>품목</th><th>성질</th><th>가중치</th><th>전월비 %</th>
<th>평년 동월 %</th><th>이례 기여 %p</th></tr></thead><tbody>{itrows}</tbody></table></div></div>
<div class="card"><h2>예측 추이 — {M:%Y-%m} 대상 실행 이력</h2>
<p class="note">매일 실행한 헤드라인 예측. 점선 = 공표 실적.</p>{svg_path(R['hist_rows'], R['act_yoy'])}</div>
<div class="card"><h2>조치 사항</h2><ul class="sum">{acts}</ul></div>
<footer><details><summary>판정 태그 정의</summary><ul>{tagdef}</ul></details>
분해식: 전년비 오차 = (H<sub>t-1</sub>/H<sub>t-12</sub>) × [Σ(예측 기여 − 실적 기여) + 복원잔차].
실적 기여는 예측과 같은 성질 가중치(t-1까지 추정)·같은 직전월 수준으로 환산.
생성: <code>tools/release_review.py</code></footer>
</div></body></html>"""


def render_html(R: dict, N: dict) -> str:
    """요약 화면 — 숫자 3개, 이유 표 하나, 체크 3개. 상세는 접어 둔다."""
    M, nt = R["M"], R["nt"]
    gap = R["live_yoy"] - R["act_yoy"]
    word = "낮게" if gap < 0 else "높게"
    dmap = {d["nature"]: d for d in R["diag"]}
    s = nt["gap_yoy"].copy()
    for k, v in R["extra"].items():
        s[k] = v
    s = s.reindex(s.abs().sort_values(ascending=False).index)
    top = [k for k in s.index[:5] if abs(s[k]) >= 0.01 and k not in R["extra"]]
    rest = float(s.drop(top).sum())
    mx = max(float(s.abs().max()), 0.02)
    rows = ""
    for k in top:
        v = float(s[k])
        wpx = abs(v) / mx * 100
        why = dmap[k]["reason"] if k in dmap else ""
        rows += (f"<tr><td class='nm'>{esc(k)}</td>"
                 f"<td class='v {_cls(v)}'>{v:+.2f}</td>"
                 f"<td class='bar'><i class='{'bu' if v > 0 else 'bd'}' style='width:{wpx:.0f}%'></i></td>"
                 f"<td class='why'>{esc(why)}</td></tr>")
    rows += (f"<tr class='rest'><td class='nm'>나머지</td><td class='v'>{rest:+.2f}</td>"
             f"<td></td><td class='why'></td></tr>")
    core = ""
    if R["core"]:
        c = R["core"]
        core = f"<div class='k'><span>근원 실제 / 예측</span><b>{c['act_yoy']:.2f} / {c['pred_yoy']:.2f}</b></div>"
    cons = ""
    if R["cons"]:
        cons = f"<div class='k'><span>컨센서스</span><b>{R['cons']['yoy']:.2f}</b></div>"
    # 다음 달 체크: 짧은 문구로
    nxt = []
    for d in R["diag"]:
        k, t = d["nature"], set(d["tags"])
        if "품목충격" in t and d["top_items"]:
            nxt.append(f"{d['top_items'][0]['name']} 다음 달 되돌림 여부")
        elif "편향지속" in t:
            nxt.append(f"{k} 계속 {'낮게' if dmap[k]['nature'] and nt.loc[k, 'gap_yoy'] < 0 else '높게'} 보는 중 — 보정 검토")
        elif "미등록고시" in t:
            nxt.append(f"{', '.join(d['tariff_items'][:2])} 고시 등록")
        elif "드라이버괴리" in t or "전가과소" in t or "전가과대" in t:
            nxt.append(f"{k} 가격지표 반영 방식 점검")
    nxt = list(dict.fromkeys(nxt))[:3] or ["특이사항 없음"]
    nx = "".join(f"<li>{esc(x)}</li>" for x in nxt)
    mtxt = f"{M.year}년 {M.month}월"
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CPI 리뷰 {M:%Y-%m}</title><style>{CSS}
.hero{{display:flex;flex-wrap:wrap;gap:28px;align-items:flex-end;margin:6px 0 22px}}
.k span{{display:block;font-size:12px;color:var(--muted)}}.k b{{font-size:30px;font-weight:650}}
.k.g b{{font-size:30px}}
.why-t{{width:100%;border-collapse:collapse}}
.why-t td{{padding:9px 6px;border-bottom:1px solid var(--line);vertical-align:middle}}
.why-t .nm{{font-weight:600;white-space:nowrap;width:90px}}
.why-t .v{{text-align:right;font-weight:650;width:56px;white-space:nowrap}}
.why-t .bar{{width:110px}}.why-t .bar i{{display:block;height:10px;border-radius:2px}}
.bu{{background:var(--up)}}.bd{{background:var(--down)}}
.why-t .why{{color:var(--ink2);font-size:13px}}
.why-t tr.rest td{{color:var(--muted);font-weight:400}}
.lg2{{font-size:12px;color:var(--muted);margin-top:8px}}
ul.nx{{margin:0;padding-left:18px}}ul.nx li{{margin:4px 0}}
details.full>summary{{font-size:13px;color:var(--muted);cursor:pointer;margin:6px 0 12px}}
</style></head><body><div class="wrap">
<h1>{mtxt} CPI — 예측 vs 실제</h1>
<div class="sub"><a href="index.html">지난 달들</a> · <a href="../dashboard.html">대시보드</a></div>
<div class="hero">
 <div class="k"><span>실제</span><b>{R['act_yoy']:.2f}%</b></div>
 <div class="k"><span>예측</span><b>{R['live_yoy']:.2f}%</b></div>
 <div class="k g"><span>차이</span><b class="{_cls(gap)}">{gap:+.2f}%p</b></div>
 {core}{cons}
</div>
<div class="card"><h2>{abs(gap):.2f}%p {word} 본 이유</h2>
<table class="why-t">{rows}</table>
<div class="lg2"><b class="down">파랑</b> = 실제가 더 높았음 · <b class="up">빨강</b> = 실제가 더 낮았음 · 숫자 = 헤드라인에 준 영향(%p)</div></div>
<div class="card"><h2>다음 달 체크</h2><ul class="nx">{nx}</ul></div>
<details class="full"><summary>상세 분석 펼치기</summary>
{render_detail(R, N).split('<div class="wrap">', 1)[1].rsplit('</div></body>', 1)[0]}
</details>
</div></body></html>"""


def render_md(R: dict, N: dict) -> str:
    M, nt = R["M"], R["nt"]
    L = [f"# CPI 공표 리뷰 {M:%Y-%m}", "", "## 요약"] + [f"- {x}" for x in N["summary"]]
    L += ["", "## 성질별 괴리 (YoY %p, 예측−실적)", "",
          "| 성질 | 예측 전월비 | 실적 전월비 | 괴리 %p | 판정 |", "|---|---:|---:|---:|---|"]
    for k, r in nt.sort_values("gap_yoy", key=abs, ascending=False).iterrows():
        L.append(f"| {k} | {f(r['pred_mom'])} | {f(r['act_mom'])} | {f(r['gap_yoy'], 3)} | {r['판정']} |")
    for k, v in R["extra"].items():
        L.append(f"| {k} | | | {f(v, 3)} | |")
    L += ["", "## 원인 진단"]
    for d in R["diag"]:
        L.append(f"### {d['nature']} [{', '.join(d['tags'])}]")
        L += [f"- {x}" for x in d["lines"]]
        if d["top_items"]:
            L.append("- 설명 품목: " + ", ".join(
                f"{x['name']} {f(x['mom'], 1)}%(평년 {f(x['norm'], 1)}%, {f(x['expl'], 3)}%p)"
                for x in d["top_items"]))
    L += ["", "## 조치"] + [f"- {x}" for x in N["actions"]]
    return "\n".join(L) + "\n"


def update_history(R: dict, N: dict) -> pd.DataFrame:
    p = RDIR / "review_history.csv"
    top = [f"{d['nature']}({R['nt'].loc[d['nature'], 'gap_yoy']:+.3f}:{'/'.join(d['tags'])})"
           for d in R["diag"][:3]]
    row = dict(month=_mstr(R["M"]), 생성일=f"{pd.Timestamp.now():%Y-%m-%d}",
               예측출처=R["src"], 예측YoY=round(R["live_yoy"], 4), 실적YoY=round(R["act_yoy"], 4),
               괴리=round(R["live_yoy"] - R["act_yoy"], 4),
               적중_1자리=round(R["live_yoy"], 1) == round(R["act_yoy"], 1),
               예측근원=round(R["live_core"], 4) if np.isfinite(R["live_core"]) else np.nan,
               실적근원=round(R["core"]["act_yoy"], 4) if R["core"] else np.nan,
               컨센서스=R["cons"]["yoy"] if R["cons"] else np.nan,
               주요괴리=" ; ".join(top))
    old = pd.read_csv(p, encoding="utf-8-sig") if p.exists() else pd.DataFrame()
    h = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
    h = h.drop_duplicates("month", keep="last").sort_values("month")
    h.to_csv(p, index=False, encoding="utf-8-sig")
    return h


def render_index(h: pd.DataFrame) -> str:
    rows = ""
    for _, r in h.sort_values("month", ascending=False).iterrows():
        g = float(r["괴리"])
        rows += (f"<tr><td><a href='review_{r['month']}.html'>{r['month']}</a></td>"
                 f"<td>{float(r['예측YoY']):.2f}</td><td>{float(r['실적YoY']):.2f}</td>"
                 f"<td class='{_cls(g)}'><b>{g:+.2f}</b></td><td>{'O' if str(r['적중_1자리']) == 'True' else 'X'}</td>"
                 f"<td>{f(r.get('예측근원'), 2, False)} / {f(r.get('실적근원'), 2, False)}</td>"
                 f"<td>{f(r.get('컨센서스'), 2, False)}</td><td class='l'>{esc(r['주요괴리'])}</td></tr>")
    g = h["괴리"].astype(float)
    stat = (f"리뷰 {len(h)}개월 · MAE {g.abs().mean():.3f}%p · 평균 편향 {g.mean():+.3f}%p · "
            f"소수 첫째 자리 적중 {(h['적중_1자리'].astype(str) == 'True').mean() * 100:.0f}%")
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>CPI 공표 리뷰 이력</title>
<style>{CSS}</style></head><body><div class="wrap"><h1>CPI 공표 리뷰 이력</h1>
<div class="sub">{stat} · <a href="../dashboard.html">대시보드</a></div>
<div class="card"><div class="scroll"><table class="tbl"><thead><tr><th>월</th><th>예측</th><th>실적</th>
<th>괴리 %p</th><th>1자리 적중</th><th>근원 예측/실적</th><th>컨센서스</th><th>주요 괴리 (성질 %p : 판정)</th></tr></thead>
<tbody>{rows}</tbody></table></div></div></div></body></html>"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", default=None, help="YYYY-MM (기본: 최신 공표월)")
    ap.add_argument("--auto", action="store_true", help="이미 리뷰한 월이면 건너뜀")
    ap.add_argument("--open", action="store_true", help="브라우저로 열기")
    ap.add_argument("--no-hist", action="store_true", help="이력 백테스트 생략(빠름)")
    a = ap.parse_args(argv)
    RDIR.mkdir(parents=True, exist_ok=True)
    M = pd.Timestamp(a.month + "-01") if a.month else None
    if a.auto:
        raw = rd.load_raw()
        last = raw["총지수"].dropna().index.max()
        if (RDIR / f"review_{_mstr(last)}.html").exists():
            print(f"[리뷰] {_mstr(last)} 리뷰 이미 있음 — 건너뜀 (다음 공표 대기)")
            return 0
        print(f"[리뷰] 새 공표월 {_mstr(last)} 감지 — 공표 리뷰 생성")
        M = last
    R = review(M, with_hist=not a.no_hist)
    N = narrative(R)
    ms = _mstr(R["M"])
    (RDIR / f"review_{ms}.html").write_text(render_html(R, N), encoding="utf-8")
    (RDIR / f"review_{ms}.md").write_text(render_md(R, N), encoding="utf-8")
    R["nt"].to_csv(RDIR / f"review_{ms}.csv", encoding="utf-8-sig")
    h = update_history(R, N)
    (RDIR / "index.html").write_text(render_index(h), encoding="utf-8")
    (RDIR / "latest.json").write_text(json.dumps(dict(
        month=ms, pred=R["live_yoy"], actual=R["act_yoy"], gap=R["live_yoy"] - R["act_yoy"],
        summary=N["summary"][:3]), ensure_ascii=False, indent=1), encoding="utf-8")
    print()
    for x in N["summary"]:
        print("  " + x)
    print("\n  조치:")
    for x in N["actions"]:
        print("   - " + x)
    p = RDIR / f"review_{ms}.html"
    print(f"\n-> {p}")
    if a.open:
        import webbrowser
        webbrowser.open(p.resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
