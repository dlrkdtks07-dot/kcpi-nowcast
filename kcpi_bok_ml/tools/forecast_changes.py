#!/usr/bin/env python3
"""이번 달 예측 변동 요인 (2026-10-26).

같은 예측월에 대해 매일 남는 스냅샷(out/archive/nowcast_YYYYMM_YYYYMMDD.json)을
이어 붙여, 헤드라인이 실행마다 왜 바뀌었는지 성질(묶음)별로 나눈다.

    ΔYoY ≈ Σ_k Δ(전월비 기여_k) × (1+YoY)/(1+MoM)        (같은 예측월 안에서 앵커 고정)

각 성질 줄에는 그 성질이 쓴 일별 드라이버의 당월 신호가 어떻게 바뀌었는지
(예: 가락 채소 −8.1% → −13.0%)를 함께 붙인다. 대시보드 '예측 변동 요인' 카드가 쓴다.

    python tools/forecast_changes.py [--month 2026-10]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
ARC = ROOT / "out" / "archive"

DRV_LABEL = {
    "veg": "가락 채소", "fruit": "가락 과실", "agri": "가락 합성", "grain": "가락 곡물",
    "kamis_veg": "KAMIS 채소", "kamis_fruit": "KAMIS 과일", "kamis_grain": "KAMIS 곡물",
    "kamis_other": "KAMIS 특용", "kamis_livestock": "KAMIS 축산", "kamis_fish": "KAMIS 수산",
    "gasoline": "휘발유", "diesel": "경유", "kerosene": "등유", "lpg": "LPG", "oil": "휘발유(합성)",
}
_TOK = re.compile(r"([a-z_]+) hl(\d+) ([+-]\d+(?:\.\d+)?)")
EPS = 0.001          # 이보다 작은 성질 변화는 '기타'로 묶는다 (%p)


def _drivers(used: str) -> dict[str, tuple[int, float]]:
    """'bridge_veg(veg hl12 -8.13, kamis_veg hl1 -9.90)' -> {veg: (12, -8.13), ...}"""
    out = {}
    for name, hl, v in _TOK.findall(used or ""):
        out.setdefault(name, (int(hl), float(v)))     # 석유류 LPG 대용 휘발유 중복은 첫 값
    return out


def load_runs(month: str) -> list[dict]:
    runs = []
    for f in sorted(ARC.glob(f"nowcast_{month.replace('-', '')}_*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:                                   # noqa: BLE001
            continue
        avg = d.get("평균", {})
        if avg.get("headline") is None or avg.get("MoM") is None:
            continue
        nat = {g["group"]: dict(c=float(g.get("contrib_mom") or 0.0), used=g.get("used", ""))
               for g in d.get("품목군", []) if g.get("group")}
        runs.append(dict(date=str(d.get("실행일") or f.stem[-8:]), day=d.get("조사일"),
                         yoy=float(avg["headline"]), mom=float(avg["MoM"]),
                         core=avg.get("근원"), shocks=d.get("고시") or {}, nat=nat))
    return runs


def _scale(r: dict) -> float:
    return (1 + r["yoy"] / 100) / (1 + r["mom"] / 100)


def _drv_text(a: dict, b: dict) -> str:
    """두 실행 사이 드라이버 신호 변화 문구."""
    da, db = _drivers(a.get("used", "")), _drivers(b.get("used", ""))
    parts = []
    for k, (hl, v) in db.items():
        lab = DRV_LABEL.get(k, k)
        if k not in da:
            parts.append(f"{lab} {v:+.1f}% (새로 반영)")
            continue
        hl0, v0 = da[k]
        if abs(v - v0) < 0.05 and hl == hl0:
            continue
        note = f", 반감기 {hl0}→{hl}일 재선택" if hl != hl0 else ""
        parts.append(f"{lab} {v0:+.1f}% → {v:+.1f}%{note}")
    if not parts and a.get("used") != b.get("used"):
        parts.append("드라이버 소폭 변동(±0.05%p 미만)")
    return "; ".join(parts)


def decompose(a: dict, b: dict) -> dict:
    """a(이전) -> b(현재) 헤드라인 YoY 변화를 성질별로 나눈다."""
    sc = _scale(b)
    rows = []
    for k in sorted(set(a["nat"]) | set(b["nat"])):
        ca = a["nat"].get(k, {}).get("c", 0.0)
        cb = b["nat"].get(k, {}).get("c", 0.0)
        d = (cb - ca) * sc
        rows.append(dict(nature=k, prev=ca, now=cb, dyoy=d,
                         why=_drv_text(a["nat"].get(k, {}), b["nat"].get(k, {}))))
    rows.sort(key=lambda r: -abs(r["dyoy"]))
    total = b["yoy"] - a["yoy"]
    big = [r for r in rows if abs(r["dyoy"]) >= EPS]
    rest = total - sum(r["dyoy"] for r in big)
    notes = []
    if a.get("shocks") != b.get("shocks"):
        notes.append("공공요금 고시 반영 변경")
    return dict(prev=a["date"], now=b["date"], total=total, rows=big, rest=rest, notes=notes)


def build(month: str) -> dict | None:
    runs = load_runs(month)
    if len(runs) < 2:
        return dict(month=month, runs=runs, steps=[], last=None, since_first=None)
    steps = [decompose(a, b) for a, b in zip(runs[:-1], runs[1:])]
    return dict(month=month, runs=runs, steps=steps,
                last=steps[-1], since_first=decompose(runs[0], runs[-1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", default=None)
    a = ap.parse_args()
    month = a.month
    if month is None:
        fs = sorted(ARC.glob("nowcast_*_*.json"))
        if not fs:
            print("out/archive 스냅샷 없음")
            return 1
        m = fs[-1].stem.split("_")[1]
        month = f"{m[:4]}-{m[4:]}"
    r = build(month)
    print(f"[예측 변동 요인] {month} · 실행 {len(r['runs'])}회")
    for s in r["steps"]:
        top = s["rows"][0] if s["rows"] else None
        tt = f"{top['nature']} {top['dyoy']:+.3f} ({top['why'] or '-'})" if top else "-"
        print(f"  {s['prev']} → {s['now']}  {s['total']:+.3f}%p  | {tt}")
    if r["since_first"]:
        s = r["since_first"]
        print(f"\n  첫 실행 {s['prev']} 대비 {s['total']:+.3f}%p")
        for x in s["rows"]:
            print(f"    {x['nature']:<8} {x['dyoy']:+.3f}  {x['why']}")
        print(f"    기타·반올림 {s['rest']:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
