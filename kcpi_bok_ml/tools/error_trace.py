#!/usr/bin/env python3
"""괴리 역추적 (2026-10-02). 라우팅 인과 백테스트의 월별 오차를 성질별로 분해한다.

항등식 (예측월 t, 예측·실적 모두 t-1 가중치·t-1 수준으로 환산):
    전월비 오차   = Σ_성질 (c_k - a_k) + 복원잔차
    전년비 오차   = (H_{t-1}/H_{t-12}) × 전월비 오차
    c_k = 예측 기여도, a_k = 실적 기여도(engine.backtest 의 a_* 열)
    복원잔차 = 공표 총지수 전월비 - Σ a_k  (성질 NNLS 복원 오차, 모형 탓 아님)

결과: out/research/error_trace_D{day}.csv (월 × 성질 YoY 기여 오차 + 경로)
      out/research/error_trace.html        (끝에 tools/error_trace_page.py 를 자동 실행)

    python tools/error_trace.py              # D=25
    python tools/error_trace.py --day 15
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bokml import data, hierarchy                      # noqa: E402
from bokml.routed import data as rd, engine            # noqa: E402
from bokml.routed.events import manual_events          # noqa: E402
from bokml.routed.nature import recover_nature         # noqa: E402


def run(day: int, start: str) -> pd.DataFrame:
    asg = hierarchy.assign(data.load_items())
    raw = rd.load_raw()
    daily = rd.load_daily(refresh_recent_agri=False)
    _, w, _ = recover_nature(raw, asg)
    man = manual_events(data.CONFIG / "tariff_events.csv", w)
    bt = engine.backtest(raw, asg, daily, start=start, day=day, manual=man,
                         tariff_csv=data.CONFIG / "tariff_events.csv")
    H = raw["총지수"].astype(float)
    scale = pd.Series({t: H[t - pd.DateOffset(months=1)] / H[t - pd.DateOffset(months=12)]
                       for t in bt.index})
    nats = [c[2:] for c in bt.columns if c.startswith("c_")]
    out = pd.DataFrame(index=bt.index)
    out["yoy_pred"], out["yoy_act"] = bt["yoy"], bt["actual_yoy"]
    out["yoy_err"] = bt["yoy"] - bt["actual_yoy"]
    out["mom_pred"], out["mom_act"] = bt["mom"], bt["actual_mom"]
    for k in nats:
        out[f"e_{k}"] = (bt[f"c_{k}"] - bt[f"a_{k}"]) * scale      # YoY %p
        out[f"c_{k}"], out[f"a_{k}"] = bt[f"c_{k}"], bt[f"a_{k}"]  # MoM 기여 %p
        if f"u_{k}" in bt:
            out[f"u_{k}"] = bt[f"u_{k}"]
    asum = bt[[f"a_{k}" for k in nats]].sum(axis=1)
    out["e_복원잔차"] = -(bt["actual_mom"] - asum) * scale
    chk = out["yoy_err"] - out[[f"e_{k}" for k in nats] + ["e_복원잔차"]].sum(axis=1)
    print(f"항등식 검증 max|오차| = {chk.abs().max():.2e} %p")
    for c in ("core_yoy", "actual_core_yoy"):
        if c in bt:
            out[c] = bt[c]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", type=int, default=25)
    ap.add_argument("--start", default="2020-01-01")
    a = ap.parse_args(argv)
    tr = run(a.day, a.start)
    p = ROOT / "out" / "research" / f"error_trace_D{a.day}.csv"; p.parent.mkdir(parents=True, exist_ok=True)
    tr.to_csv(p, encoding="utf-8-sig")
    e = tr[[c for c in tr.columns if c.startswith("e_")]]
    for lab, s0, s1 in (("2020-01~", None, None), ("2023-01~", "2023-01", None),
                        ("2024-01~2026-07", "2024-01", "2026-07")):
        print(f"헤드라인 YoY MAE {lab}: {tr['yoy_err'].loc[s0:s1].abs().mean():.4f}")
    print(f"저장: {p}")
    print("\n성질별 YoY 기여 오차 (2023-01~): MAE·편향·제곱오차 비중")
    x = e.loc["2023-01":]
    t = pd.DataFrame({"MAE": x.abs().mean(), "bias": x.mean(),
                      "SSE%": (x ** 2).sum() / (x ** 2).sum().sum() * 100})
    print(t.sort_values("MAE", ascending=False).round(4).to_string())
    import importlib.util
    spec = importlib.util.spec_from_file_location("etp", ROOT / "tools" / "error_trace_page.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); m.main()


if __name__ == "__main__":
    sys.exit(main())
