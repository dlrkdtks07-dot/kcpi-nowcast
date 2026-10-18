"""운영 나우캐스트 (라우팅 엔진) — 산출물 저장과 대시보드용 직렬화."""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

from . import data as rd
from .engine import Kernels, backtest, band_quantiles, band_sd, predict_month

#: 성질 -> 대시보드 기여도 버킷 (bokml.report.BUCKETS 이름)
NATURE_BUCKET = {
    "농산물": "농축수산물", "축산물": "농축수산물", "수산물": "농축수산물",
    "채소": "농축수산물", "과실": "농축수산물", "곡물": "농축수산물",
    "기타농산물": "농축수산물",
    "석유류": "석유류",
    "가공식품": "석유류 제외 공업제품", "공업제품": "석유류 제외 공업제품",
    "전기가스수도": "전기·가스·수도",
    "집세": "집세+공공서비스", "공공서비스": "집세+공공서비스",
    "외식": "외식", "개인서비스": "외식 제외 서비스",
}


def run(assigned: pd.DataFrame, asof: pd.Timestamp | None = None,
        day: int | None = None, refresh_recent_agri: bool = True,
        band_months: int = 36) -> dict:
    """asof 날짜 기준 당월(=마지막 공표월 다음 달) 나우캐스트."""
    raw = rd.load_raw()
    daily = rd.load_daily(refresh_recent_agri=refresh_recent_agri)
    last = raw["총지수"].dropna().index.max()
    target = last + pd.DateOffset(months=1)
    asof = pd.Timestamp(asof) if asof is not None else pd.Timestamp.today().normalize()
    if day is None:
        # 예측월 안이면 오늘 날짜, 예측월이 이미 지났으면(공표 전 월초) 월말 정보 전부
        day = int(asof.day) if (asof.year, asof.month) == (target.year, target.month) else 31
    months = raw.index.union([target])
    K = Kernels(daily, months)
    raw_ext = raw.reindex(months)
    tcsv = rd.CONFIG / "tariff_events.csv"
    r = predict_month(raw_ext, assigned, target, day, K, tariff_csv=tcsv)

    # 예측구간: 최근 band_months 개월 표본외(인과) 오차, 같은 D 로
    bt = backtest(raw, assigned, daily,
                  start=str((last - pd.DateOffset(months=band_months - 1)).date()),
                  day=min(day, 25), tariff_csv=tcsv)
    sd = band_sd(bt)
    band = band_quantiles(bt)
    band_core = band_quantiles(bt, "core_yoy", "actual_core_yoy")

    # 드라이버 신선도
    drv = {}
    for c in daily.columns:
        s = daily[c].dropna()
        if s.empty:
            continue
        lastd = s.index.max()
        n_month = int(((s.index >= target) & (s.index <= target + pd.offsets.MonthEnd(0))).sum())
        drv[c] = dict(last=str(lastd.date()), 당월관측일=n_month,
                      낡음=bool(K.is_stale(c, target, day)))
    r.update(asof=asof, last_actual=last, sd=sd, band=band, band_core=band_core,
             band_bt=bt, drivers=drv,
             prev_yoy=float((raw["총지수"][last] / raw["총지수"][last - pd.DateOffset(months=12)] - 1) * 100))
    return r


def report_text(r: dict) -> str:
    L = ["=" * 62,
         f"  한국 CPI Nowcast (라우팅)   기준 {r['asof']:%Y-%m-%d}",
         f"  대상월 {r['target']:%Y년 %m월}   조사일 D={r['day']}   공표 실적 {r['last_actual']:%Y-%m} 까지",
         "=" * 62,
         f"  전년동월비 {r['yoy']:+.2f} %   (직전 실적 {r['prev_yoy']:+.2f} %)",
         f"  전월비     {r['mom']:+.3f} %"]
    c = r.get("core")
    if c:
        L.append(f"  근원 YoY   {c['yoy']:+.2f} %   (직전 {c['prev_yoy']:+.2f} %, 전월비 {c['mom']:+.3f} %,"
                 f" 80% ±{r['band_core']['80']:.2f})")
        L.append("             식료품·에너지 제외 재구성지수 — 공표 근원지수와 수준 차이 가능")
    for k, v in r["band"].items():
        L.append(f"    {k}% 구간(YoY)  [{r['yoy'] - v:+.2f}, {r['yoy'] + v:+.2f}]"
                 f"   (±{v:.2f})")
    L += ["", "  ── 성질별 전월비 기여도 (%p) " + "─" * 28]
    for k, v in r["contrib"].sort_values(ascending=False).items():
        L.append(f"   {k:<8s} {v:+7.3f}  {'█' * int(min(abs(v) / 0.01, 28))}  {r['used'].get(k, '')}")
    L.append(f"   {'합계':<8s} {r['contrib'].sum():+7.3f}")
    if c:
        L += ["", "  ── 근원 품목군 전월비 기여도 상위 (%p) " + "─" * 20]
        cc = c["contrib"].reindex(c["contrib"].abs().sort_values(ascending=False).index)
        for k, v in cc.head(6).items():
            L.append(f"   {k:<14s} {v:+7.3f}  {c['used'].get(k, '')}")
    dv = r.get("drivers", {})
    L += ["", "  드라이버: " + ", ".join(f"{k} 마지막 {v['last']} (당월 {v['당월관측일']}일)"
                                     for k, v in dv.items() if k in ("oil", "agri"))]
    old = {k: v["last"] for k, v in dv.items() if v.get("낡음")}
    n_now = sum(1 for v in dv.values() if v["당월관측일"] > 0)
    L.append(f"            일별 계열 {len(dv)}개 중 당월 관측 {n_now}개")
    if old:
        L.append("  ** 낡은 드라이버 (당월 신호 0 처리): "
                 + ", ".join(f"{k}({v})" for k, v in old.items()))
    if r.get("shocks"):
        L.append("  반영 고시: " + ", ".join(f"{k} {v:+.2f}%" for k, v in r["shocks"].items()))
    L += ["  주: 구간 = 최근 24개월 인과 백테스트 |오차| 의 실측 분위수.",
          "=" * 62]
    return "\n".join(L)


def save(r: dict, outdir: pathlib.Path) -> pathlib.Path:
    """nowcast_YYYYMM.csv / routed_report.txt / nowcast_latest.json(대시보드) / 이력."""
    from bokml import report
    outdir.mkdir(parents=True, exist_ok=True)
    tgt = r["target"]
    core_yoy = r["core"]["yoy"] if r.get("core") else np.nan
    tab = pd.DataFrame([dict(모형="Routed(성질11)", headline=round(r["yoy"], 3),
                             MoM=round(r["mom"], 3), 근원=round(core_yoy, 3),
                             sd=round(r["sd"], 3),
                             학습시점=f"{r['last_actual']:%Y-%m}")])
    tab.to_csv(outdir / f"nowcast_{tgt:%Y%m}.csv", index=False, encoding="utf-8-sig")
    (outdir / "routed_report.txt").write_text(report_text(r), encoding="utf-8")

    # 버킷별 전년동월비 기여 '변화분' — 대시보드 예측월 막대를 직전 공표 분해에
    # 더해 쌓는다. 성질 가치가중 기여의 t vs t-1 차이로 계산한다.
    P, w = r["panel"], r["weights"]
    prev = r["target"] - pd.DateOffset(months=1)
    lv_t = P.loc[prev] * (1 + np.expm1(r["pred"] / 100.0))
    b12 = P.loc[r["target"] - pd.DateOffset(months=12)]
    b13 = P.loc[prev - pd.DateOffset(months=12)]
    c_t = w * (lv_t - b12) / float((w * b12).sum()) * 100
    c_p = w * (P.loc[prev] - b13) / float((w * b13).sum()) * 100
    groups = [dict(group=n, bucket=NATURE_BUCKET[n], dcontrib=report._f(c_t[n] - c_p[n]),
                   mom=report._f(r["pred"][n]), contrib_mom=report._f(r["contrib"][n]),
                   weight=report._f(w[n])) for n in w.index]
    n_now = sum(1 for v in r["drivers"].values() if v["당월관측일"] > 0)
    payload = dict(
        생성시각=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        예측월=f"{tgt:%Y-%m}", 직전실적YoY=report._f(r["prev_yoy"]), 레벨="nature",
        엔진="routed",
        모형=[{k: (report._f(v) if isinstance(v, (int, float, np.floating)) else str(v))
               for k, v in rec.items()} for rec in tab.to_dict("records")],
        평균=dict(headline=report._f(r["yoy"]), MoM=report._f(r["mom"]), 근원=report._f(core_yoy)),
        품목군=groups,
        드라이버=dict(총계=len(r["drivers"]), 당월=n_now, 공표시차=0,
                      낡음=sum(1 for v in r["drivers"].values() if v.get("낡음")), 없음=0,
                      문제목록=[k for k, v in r["drivers"].items()
                               if v.get("낡음") or v["당월관측일"] == 0]),
        기저효과=dict(항목=[], 조정=0.0),
    )
    p = outdir / "nowcast_latest.json"
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    report._append_history(outdir, payload)
    _archive(r, payload, groups, outdir)
    return p


def _archive(r: dict, payload: dict, groups: list, outdir: pathlib.Path) -> None:
    """공표 리뷰용 스냅샷 (2026-10-07, tools/release_review.py).

    out/archive/nowcast_YYYYMM_YYYYMMDD.json — 예측월·실행일별 한 장. 같은 날은
    덮어쓴다. 예측월의 마지막 파일 = 공표 직전 최종 예측으로 쓰인다.
    성질별 전월비·기여도·경로(드라이버 신호 포함)와 근원 품목군 분해를 남긴다.
    """
    try:
        arc = outdir / "archive"
        arc.mkdir(parents=True, exist_ok=True)
        now = pd.Timestamp.now()
        snap = dict(payload)
        snap["실행일"] = now.strftime("%Y-%m-%d")
        snap["조사일"] = int(r.get("day") or 0)
        snap["품목군"] = [dict(g, used=str(r["used"].get(g["group"], ""))) for g in groups]
        snap["고시"] = {str(k): float(v) for k, v in (r.get("shocks") or {}).items()}
        c = r.get("core")
        if c:
            snap["근원분해"] = dict(
                mom=float(c["mom"]), yoy=float(c["yoy"]),
                contrib={str(k): float(v) for k, v in c["contrib"].items()},
                pred={str(k): float(v) for k, v in c["pred"].items()},
                used={str(k): str(v) for k, v in c["used"].items()})
        p = arc / f"nowcast_{r['target']:%Y%m}_{now:%Y%m%d}.json"
        p.write_text(json.dumps(snap, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception as e:                                  # noqa: BLE001
        print(f"  (스냅샷 저장 실패: {e})")
