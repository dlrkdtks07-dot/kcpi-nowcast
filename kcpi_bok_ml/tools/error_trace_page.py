#!/usr/bin/env python3
"""괴리 역추적 화면 생성. tools/error_trace.py 가 만든 out/research/error_trace_D*.csv 를
읽어 tools/error_trace_template.html 에 넣고 out/research/error_trace.html 로 쓴다.

    python tools/error_trace_page.py
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _num(v):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), 5)


def pack(p: pathlib.Path) -> dict:
    t = pd.read_csv(p, index_col=0, encoding="utf-8-sig")
    nats = [c[2:] for c in t.columns if c.startswith("e_") and c != "e_복원잔차"]
    col = lambda c: [_num(v) for v in t[c]] if c in t else None
    return dict(
        months=[str(m)[:7] for m in t.index],
        yoy_pred=col("yoy_pred"), yoy_act=col("yoy_act"), yoy_err=col("yoy_err"),
        mom_pred=col("mom_pred"), mom_act=col("mom_act"),
        nats=nats,
        e={k: col(f"e_{k}") for k in nats + ["복원잔차"]},
        c={k: col(f"c_{k}") for k in nats},
        a={k: col(f"a_{k}") for k in nats},
        u={k: [str(v) if isinstance(v, str) else "" for v in t[f"u_{k}"]]
           for k in nats if f"u_{k}" in t},
    )


def main():
    out = ROOT / "out" / "research"
    files = sorted(out.glob("error_trace_D*.csv"))
    if not files:
        print("out/research/error_trace_D*.csv 없음 — 먼저 python tools/error_trace.py")
        return 1
    data = {f.stem.split("_")[-1]: pack(f) for f in files}
    stamp = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    tpl = (ROOT / "tools" / "error_trace_template.html").read_text(encoding="utf-8")
    html = tpl.replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False)) \
              .replace("__STAMP__", stamp)
    dst = out / "error_trace.html"
    dst.write_text(html, encoding="utf-8")
    print(f"저장: {dst}  ({', '.join(data)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
