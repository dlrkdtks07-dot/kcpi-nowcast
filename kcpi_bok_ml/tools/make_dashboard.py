#!/usr/bin/env python3
"""out/dashboard.html 생성 — 브라우저로 바로 보는 한 장짜리 요약.

    python tools/make_dashboard.py [--months 32] [--open]

입력
----
cache/kosis_cpi.csv       공표 지수 (과거 구간 전부)
config/items.csv          458품목 가중치
out/nowcast_latest.json   `cli.py nowcast` 가 떨군 예측 (없으면 실적만 그린다)

출력
----
out/dashboard.html        외부 리소스 0. 사내망·오프라인에서도 열린다.

차트는 순수 SVG 로 직접 그린다. matplotlib PNG 로 만들면 값을 짚어볼 수
없고 한글 폰트 문제가 OS 마다 다르게 터진다. 라이브러리 CDN 은 사내망에서
막힌다. 결국 인라인 SVG 가 유일하게 어디서나 같은 그림을 준다.
"""
from __future__ import annotations

import argparse
import html
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from bokml import hierarchy, report                       # noqa: E402

OUT = ROOT / "out"
GRID = "var(--grid)"


# ------------------------------------------------------------------ 유틸
def esc(x) -> str:
    return html.escape(str(x), quote=True)


def fmt(v, digits: int = 2, sign: bool = False) -> str:
    if v is None or (isinstance(v, float) and v != v):
        return "–"
    s = f"{float(v):+.{digits}f}" if sign else f"{float(v):.{digits}f}"
    return s


def _nice(lo: float, hi: float, target: int = 6,
          zero_base: bool = True) -> tuple[float, float, float]:
    """축 범위와 눈금 간격.

    zero_base=True 면 0 을 반드시 포함한다(기여도·전월비처럼 부호가 의미
    있는 차트). 예측 추이처럼 좁은 대역을 보는 차트는 False 로 둬야 선이
    화면 위쪽에 몰리지 않는다.
    """
    if zero_base:
        lo, hi = min(lo, 0.0), max(hi, 0.0)
    span = hi - lo
    if span <= 0:
        return -1.0, 1.0, 0.5
    raw = span / target
    mag = 10.0 ** _floor_log10(raw)
    step = mag
    for m in (1, 2, 2.5, 5, 10):
        step = m * mag
        if raw <= step:
            break
    lo = step * _floor(lo / step)
    hi = step * _ceil(hi / step)
    return float(lo), float(hi), float(step)


def _floor_log10(x: float) -> int:
    import math
    return int(math.floor(math.log10(x))) if x > 0 else 0


def _floor(x: float) -> int:
    import math
    return int(math.floor(x))


def _ceil(x: float) -> int:
    import math
    return int(math.ceil(x))


# ------------------------------------------------------------------ 차트 1
def chart_contrib(dec: pd.DataFrame, core_yoy: pd.Series,
                  fc: dict | None, months: int) -> str:
    """기여도 누적막대 + 소비자물가·근원 선. 예측월은 빗금으로 구분한다."""
    d = dec.dropna(subset=["총지수"]).tail(months).copy()
    labels = [f"{i.year % 100}.{i.month}" for i in d.index]
    cats = [(n, c) for n, _k, c in report.BUCKETS]
    cats.append((report.RESID_LABEL, report.RESID_COLOR))

    rows = []                       # (label, {cat: value}, total, core, is_fc)
    for i, m in enumerate(d.index):
        rows.append(dict(label=labels[i],
                         vals={n: float(d[n].get(m, 0.0)) for n, _c in cats},
                         total=float(d["총지수"].get(m)),
                         core=(float(core_yoy.get(m))
                               if m in core_yoy.index
                               and pd.notna(core_yoy.get(m)) else None),
                         fc=False))
    if fc:
        rows.append(fc)

    lo = min(min(sum(v for v in r["vals"].values() if v < 0) for r in rows),
             min(r["total"] for r in rows), 0.0)
    hi = max(max(sum(v for v in r["vals"].values() if v > 0) for r in rows),
             max(r["total"] for r in rows), 0.0)
    y0, y1, step = _nice(lo - 0.15, hi + 0.15)

    W, H = 1000, 380
    ML, MR, MT, MB = 46, 12, 14, 34
    pw, ph = W - ML - MR, H - MT - MB
    n = len(rows)
    slot = pw / n
    bw = min(slot * 0.68, 26)

    def X(i):
        return ML + slot * (i + 0.5)

    def Y(v):
        return MT + ph * (y1 - v) / (y1 - y0)

    p = [f'<svg viewBox="0 0 {W} {H}" role="img" '
         f'aria-label="품목군별 소비자물가 기여도" class="chart">']
    # 눈금
    t = y0
    while t <= y1 + 1e-9:
        yy = Y(t)
        p.append(f'<line x1="{ML}" x2="{W-MR}" y1="{yy:.1f}" y2="{yy:.1f}" '
                 f'stroke="{GRID}" stroke-width="{2 if abs(t)<1e-9 else 1}"/>')
        p.append(f'<text x="{ML-8}" y="{yy+4:.1f}" text-anchor="end" '
                 f'class="tick">{t:g}</text>')
        t += step
    # 막대
    for i, r in enumerate(rows):
        x = X(i) - bw / 2
        up = dn = 0.0
        for name, col in cats:
            v = r["vals"].get(name, 0.0)
            if abs(v) < 1e-9:
                continue
            if v > 0:
                y_top, y_bot = Y(up + v), Y(up)
                up += v
            else:
                y_top, y_bot = Y(dn), Y(dn + v)
                dn += v
            h = max(abs(y_bot - y_top) - 2, 0.5)     # 2px 면 간격
            op = ' opacity="0.78"' if r["fc"] else ''
            lab, tot_y = esc(r["label"]), min(y_top, y_bot)
            p.append(
                f'<rect x="{x:.1f}" y="{tot_y:.1f}" width="{bw:.1f}" '
                f'height="{h:.1f}" fill="{col}"{op}>'
                f'<title>{lab} · {esc(name)} '
                f'{fmt(v, 2, True)}%p</title></rect>')
        if r["fc"]:
            p.append(f'<rect x="{x-2:.1f}" y="{MT}" width="{bw+4:.1f}" '
                     f'height="{ph}" fill="none" stroke="var(--fc)" '
                     f'stroke-dasharray="3 3" stroke-width="1"/>')
    # 선
    for key, cls, lab in (("total", "line-head", "소비자물가"),
                          ("core", "line-core", "근원(재구성)")):
        pts = [(X(i), Y(r[key])) for i, r in enumerate(rows)
               if r.get(key) is not None]
        if len(pts) > 1:
            p.append('<polyline class="%s" points="%s"/>'
                     % (cls, " ".join(f"{a:.1f},{b:.1f}" for a, b in pts)))
    # x 라벨 (3개월 간격)
    for i, r in enumerate(rows):
        if i % 3 and i != len(rows) - 1:
            continue
        p.append(f'<text x="{X(i):.1f}" y="{H-12}" text-anchor="middle" '
                 f'class="tick">{esc(r["label"])}</text>')
    p.append('</svg>')
    return "\n".join(p)


# ------------------------------------------------------------------ 차트 2
def chart_item_mom(cpi: pd.DataFrame, asg: pd.DataFrame, top: int = 14) -> str:
    """직전 실적월 품목별 전월비 상·하위."""
    live = asg[~asg["excluded"]]
    cols = [n for n in live["name"] if n in cpi.columns]
    mom = (cpi[cols] / cpi[cols].shift(1) - 1) * 100
    last = mom.dropna(how="all").index.max()
    s = mom.loc[last].dropna().sort_values(ascending=False)
    sel = pd.concat([s.head(top), s.tail(top)])
    sel = sel[sel.abs() > 1e-9]
    if sel.empty:
        return "<p class='muted'>전월비 데이터가 없다.</p>"
    W, H = 1000, 366
    ML, MR, MT, MB = 12, 12, 14, 104
    pw, ph = W - ML - MR, H - MT - MB
    y0, y1, step = _nice(min(sel.min(), 0) * 1.15, max(sel.max(), 0) * 1.15)
    n = len(sel)
    slot = pw / n
    bw = min(slot * 0.66, 28)

    def Y(v):
        return MT + ph * (y1 - v) / (y1 - y0)

    p = [f'<svg viewBox="0 0 {W} {H}" role="img" '
         f'aria-label="품목별 전월비" class="chart">']
    t = y0
    while t <= y1 + 1e-9:
        yy = Y(t)
        p.append(f'<line x1="{ML}" x2="{W-MR}" y1="{yy:.1f}" y2="{yy:.1f}" '
                 f'stroke="{GRID}" stroke-width="{2 if abs(t)<1e-9 else 1}"/>')
        t += step
    for i, (name, v) in enumerate(sel.items()):
        x = ML + slot * (i + 0.5) - bw / 2
        yb, yv = Y(0), Y(v)
        col = "var(--up)" if v > 0 else "var(--down)"
        p.append(f'<rect x="{x:.1f}" y="{min(yb,yv):.1f}" width="{bw:.1f}" '
                 f'height="{abs(yb-yv):.1f}" rx="3" fill="{col}">'
                 f'<title>{esc(name)} {fmt(v,1,True)}%</title></rect>')
        ly = (yv - 5) if v > 0 else (yv + 13)
        p.append(f'<text x="{x+bw/2:.1f}" y="{ly:.1f}" text-anchor="middle" '
                 f'class="val">{v:+.1f}</text>')
        p.append(f'<text x="{x+bw/2:.1f}" y="{H-MB+16:.1f}" class="itemlab" '
                 f'transform="rotate(-60 {x+bw/2:.1f} {H-MB+16:.1f})">'
                 f'{esc(name)}</text>')
    p.append('</svg>')
    return "\n".join(p)


# ------------------------------------------------------------------ 차트 3
def chart_track(hist: pd.DataFrame, fmonth: str) -> str:
    """이번 예측월에 대한 예측이 날짜별로 어떻게 움직였는가.

    CPI 실적은 월 1회만 바뀌므로 다른 차트는 한 달 내내 정지해 있다.
    매일 돌리는 사람에게 유일하게 매일 변하는 그림이다.
    """
    d = hist[hist["예측월"] == fmonth].dropna(subset=["headline"])
    if len(d) < 2:
        return ('<p class="muted">아직 이 달 실행이 한 번뿐이다. 매일 돌리면 '
                '예측이 어떻게 수렴하는지 여기 쌓인다.</p>')
    W, H = 1000, 220
    ML, MR, MT, MB = 48, 96, 16, 30      # MR: 끝점 라벨('헤드라인 2.24') 자리
    pw, ph = W - ML - MR, H - MT - MB
    ys = list(d["headline"]) + list(d["근원"].dropna())
    pad = max((max(ys) - min(ys)) * 0.25, 0.06)
    y0, y1, step = _nice(min(ys) - pad, max(ys) + pad, target=4,
                         zero_base=False)
    n = len(d)

    def X(i):
        return ML + (pw * i / max(n - 1, 1))

    def Y(v):
        return MT + ph * (y1 - v) / (y1 - y0)

    p = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" '
         f'aria-label="예측 추이">']
    t = y0
    while t <= y1 + 1e-9:
        yy = Y(t)
        p.append(f'<line x1="{ML}" x2="{W-MR}" y1="{yy:.1f}" y2="{yy:.1f}" '
                 f'stroke="{GRID}" stroke-width="1"/>')
        p.append(f'<text x="{ML-8}" y="{yy+4:.1f}" text-anchor="end" '
                 f'class="tick">{t:g}</text>')
        t += step
    for key, cls, lab in (("headline", "line-head", "헤드라인"),
                          ("근원", "line-core", "근원")):
        pts = [(X(i), Y(v)) for i, v in enumerate(d[key])
               if v == v]
        if len(pts) < 2:
            continue
        p.append('<polyline class="%s" points="%s"/>'
                 % (cls, " ".join(f"{a:.1f},{b:.1f}" for a, b in pts)))
        for a, b in pts:
            p.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3.5" '
                     f'class="{cls}-dot"/>')
        lx, ly = pts[-1]
        lastv = d[key].dropna().iloc[-1]          # 라우팅 엔진은 근원을 내지 않는다
        p.append(f'<text x="{lx+8:.1f}" y="{ly+4:.1f}" class="endlab">'
                 f'{esc(lab)} {lastv:.2f}</text>')
    for i, (_, r) in enumerate(d.iterrows()):
        if n > 8 and i % max(n // 8, 1) and i != n - 1:
            continue
        p.append(f'<text x="{X(i):.1f}" y="{H-10}" text-anchor="middle" '
                 f'class="tick">{esc(str(r["실행일"])[5:])}</text>')
    p.append('</svg>')
    first, last = d["headline"].iloc[0], d["headline"].iloc[-1]
    p.append(f'<p class="note">첫 실행 {first:.2f}% → 현재 {last:.2f}% '
             f'({last-first:+.2f}%p) · 실행 {n}회 · 당월 관측 드라이버 '
             f'{int(d["당월드라이버"].iloc[-1]) if d["당월드라이버"].notna().iloc[-1] else "?"}개</p>')
    return "\n".join(p)


# ------------------------------------------------------------ 이전 달 예측 성과
def _sg(v, d=2):
    """부호 붙은 값 + 색 (과대=up, 과소=down). 색만으로 읽지 않도록 부호를 항상 쓴다."""
    if v is None or v != v:
        return "–"
    if abs(v) < 0.5 * 10 ** -d:
        return f"{0:.{d}f}"
    cls = "up" if v > 0.0005 else ("down" if v < -0.0005 else "")
    return f'<span class="{cls}">{v:+.{d}f}</span>'


def chart_track_record(rows: list) -> str:
    """월별 실적(실선) vs 인과 재현 예측(회색 점선) + 아래 괴리 막대."""
    rows = rows[::-1]                                   # 왼쪽이 과거
    n = len(rows)
    if n < 2:
        return ""
    W, H1, H2 = 1000, 200, 110
    ML, MR, MT, MB = 48, 20, 14, 8
    pw = W - ML - MR
    act = [r["act_yoy"] for r in rows]
    pred = [r["pred_yoy"] for r in rows]
    gaps = [r["gap"] for r in rows]
    lo, hi = min(act + pred), max(act + pred)
    pad = max((hi - lo) * 0.12, 0.05)
    y0, y1, st = _nice(lo - pad, hi + pad, target=4, zero_base=False)
    gm = max(max(abs(g) for g in gaps), 0.05) * 1.15

    def X(i):
        return ML + pw * (i + 0.5) / n

    def Y(v):
        return MT + (H1 - MT - MB) * (y1 - v) / (y1 - y0)

    G0 = H1 + 14                                        # 괴리 패널 위쪽
    gh = H2 - 44

    def YG(v):
        return G0 + gh / 2 - (gh / 2) * v / gm

    p = [f'<svg viewBox="0 0 {W} {H1 + H2}" class="chart" role="img" '
         f'aria-label="월별 예측 대 실적">']
    t = y0
    while t <= y1 + 1e-9:
        yy = Y(t)
        p.append(f'<line x1="{ML}" x2="{W-MR}" y1="{yy:.1f}" y2="{yy:.1f}" '
                 f'stroke="{GRID}" stroke-width="1"/>')
        p.append(f'<text x="{ML-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{t:g}</text>')
        t += st
    for vals, cls in ((act, "tr-act"), (pred, "tr-pred")):
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals))
        p.append(f'<polyline class="{cls}" points="{pts}"/>')
        for i, v in enumerate(vals):
            p.append(f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="4" class="{cls}-dot"/>')
    # 괴리 패널: 0선 + 막대 (단위 %p, 패널 제목으로 축 구분)
    p.append(f'<text x="{ML}" y="{G0-2:.1f}" class="tick">괴리 (예측-실적, %p)</text>')
    p.append(f'<line x1="{ML}" x2="{W-MR}" y1="{YG(0):.1f}" y2="{YG(0):.1f}" '
             f'stroke="var(--line)" stroke-width="1"/>')
    bw = min(pw / n * 0.42, 28)
    for i, g in enumerate(gaps):
        y_a, y_b = sorted((YG(0), YG(g)))
        col = "var(--up)" if g > 0 else "var(--down)"
        p.append(f'<rect x="{X(i)-bw/2:.1f}" y="{y_a:.1f}" width="{bw:.1f}" '
                 f'height="{max(y_b-y_a, 1):.1f}" rx="2" fill="{col}"/>')
        ty = (y_a - 4) if g > 0 else (y_b + 11)
        gl = "0.00" if abs(g) < 0.005 else f"{g:+.2f}"
        p.append(f'<text x="{X(i):.1f}" y="{ty:.1f}" text-anchor="middle" class="val">{gl}</text>')
    for i, r in enumerate(rows):
        p.append(f'<text x="{X(i):.1f}" y="{H1+H2-4}" text-anchor="middle" class="tick">'
                 f'{esc(r["month"][2:].replace("-", "."))}</text>')
        tip = (f'{r["month"]}  실적 {r["act_yoy"]:.2f}% · 예측 {r["pred_yoy"]:.2f}% · '
               f'괴리 {r["gap"]:+.2f}%p')
        if r.get("live_yoy") is not None:
            tip += f' · 운영 최종 {r["live_yoy"]:.2f}%'
        tip += "\n성질: " + ", ".join(f'{x["nature"]} {x["gap_yoy"]:+.3f}' for x in r["natures"][:3])
        p.append(f'<rect x="{X(i)-pw/n/2:.1f}" y="0" width="{pw/n:.1f}" height="{H1+H2}" '
                 f'class="hit"><title>{esc(tip)}</title></rect>')
    p.append("</svg>")
    return "\n".join(p)


def card_track_record() -> str:
    try:
        import track_record
        tr = track_record.build()
    except Exception as e:                              # noqa: BLE001
        return f'<p class="muted">이전 달 성과 계산 실패 — {esc(type(e).__name__)}: {esc(str(e)[:120])}</p>'
    rows, s = tr["rows"], tr["summary"]
    if not rows:
        return '<p class="muted">공표월이 없다.</p>'
    live = (f' · 운영 최종 MAE <b>{s["mae_live"]:.3f}</b> ({s["n_live"]}개월)'
            if s.get("mae_live") is not None else "")
    head = (f'<div class="trsum">최근 {s["n"]}개월 전년동월비 MAE <b>{s["mae"]:.3f}</b>%p '
            f'(랜덤워크 {s["mae_rw"]:.3f}) · 편향 {s["bias"]:+.3f} · 소수 첫째 자리 적중 '
            f'<b>{s["hit"]}/{s["n"]}</b> · 전월비 MAE {s.get("mae_mom") or 0:.3f} · 근원 MAE {s["mae_core"]:.3f}'
            f' · 근원 전월비 MAE {s.get("mae_core_mom") or 0:.3f}{live}</div>')
    # 1) 월별 요약표
    th = ("<tr><th>월</th><th>예측</th><th>운영<br>최종</th><th>실적</th><th>괴리</th>"
          "<th>근원<br>예측</th><th>근원<br>실적</th><th>전월비<br>예측</th><th>전월비<br>실적</th>"
          "<th>근원 전월비<br>예측</th><th>근원 전월비<br>실적</th>"
          "<th class='l'>크게 빗나간 성질 (%p)</th><th class='l'>원인 후보 품목 — 전월비 (평년 동월)</th></tr>")
    tb = ""
    for r in rows:
        nat = ", ".join(f'{esc(x["nature"])} {_sg(x["gap_yoy"], 3)}' for x in r["natures"][:2])
        why = ", ".join(f'{esc(w["item"])} {w["mom"]:+.1f}% ({w["norm"]:+.1f})'
                        for w in r["why"] if w["mom"] is not None and w["norm"] is not None)
        lv = f'{r["live_yoy"]:.2f}' if r.get("live_yoy") is not None else "–"
        tb += (f'<tr><td class="nw">{r["month"]}</td><td>{r["pred_yoy"]:.2f}</td><td>{lv}</td>'
               f'<td><b>{r["act_yoy"]:.2f}</b></td><td>{_sg(r["gap"])}</td>'
               f'<td>{fmt(r["pred_core"])}</td><td>{fmt(r["act_core"])}</td>'
               f'<td>{r["pred_mom"]:+.2f}</td><td>{r["act_mom"]:+.2f}</td>'
               f'<td>{fmt(r.get("pred_core_mom"), 2, True)}</td><td>{fmt(r.get("act_core_mom"), 2, True)}</td>'
               f'<td class="l">{nat}</td><td class="l">{why or "–"}</td></tr>')
    t1 = f'<div class="scroll"><table class="tbl"><thead>{th}</thead><tbody>{tb}</tbody></table></div>'

    # 2) 성질별 괴리 추이 (행 = 성질, 열 = 월)
    ms = [r["month"] for r in rows[::-1]]
    nats = [x["nature"] for x in rows[0]["natures"]]
    mat = {r["month"]: {x["nature"]: x["gap_yoy"] for x in r["natures"]} for r in rows}
    order = sorted(nats, key=lambda k: -np.nanmean([abs(mat[m].get(k) or 0) for m in ms]))
    th2 = "<tr><th>성질</th>" + "".join(f"<th>{m[2:].replace('-', '.')}</th>" for m in ms) + \
          "<th>평균|괴리|</th></tr>"
    tb2 = ""
    for k in order:
        v = [mat[m].get(k) for m in ms]
        tb2 += (f"<tr><td>{esc(k)}</td>" + "".join(f"<td>{_sg(x, 3)}</td>" for x in v)
                + f"<td>{np.nanmean([abs(x or 0) for x in v]):.3f}</td></tr>")
    t2 = f'<div class="scroll"><table class="tbl"><thead>{th2}</thead><tbody>{tb2}</tbody></table></div>'

    # 3) 월별 품목 상세
    det = ""
    for r in rows:
        it = "".join(
            f'<tr><td>{esc(x["item"])}</td><td class="l">{esc(x["nature"] or "")}</td>'
            f'<td>{fmt(x["mom"], 1, True)}%</td><td>{fmt(x["norm"], 1, True)}%</td>'
            f'<td>{_sg(x["contrib"], 3)}</td><td>{_sg(x["anom"], 3)}</td></tr>'
            for x in r["items"])
        nt = "".join(
            f'<tr><td>{esc(x["nature"])}</td><td>{fmt(x["pred"], 3, True)}</td>'
            f'<td>{fmt(x["act"], 3, True)}</td><td>{_sg(x["gap_yoy"], 3)}</td></tr>'
            for x in r["natures"][:6])
        det += (f'<details><summary>{r["month"]} — 예측 {r["pred_yoy"]:.2f} / 실적 '
                f'{r["act_yoy"]:.2f} (괴리 {(r["gap"] if abs(r["gap"]) >= 0.005 else 0.0):+.2f}%p)</summary><div class="trdet">'
                '<div><div class="trh">성질 기여 (총지수 전월비 %p, 괴리는 전년비 환산)</div>'
                '<table class="tbl"><thead><tr><th>성질</th><th>예측</th><th>실적</th><th>괴리</th></tr>'
                f'</thead><tbody>{nt}</tbody></table></div>'
                '<div><div class="trh">총지수 기여 상위 품목</div>'
                '<table class="tbl"><thead><tr><th>품목</th><th class="l">성질</th><th>전월비</th>'
                '<th>평년 동월</th><th>기여 %p</th><th>이례 %p</th></tr>'
                f'</thead><tbody>{it}</tbody></table></div></div></details>')
    legend = ('<div class="legend"><span class="lg"><i class="ln"></i>실적 (공표 총지수)</span>'
              '<span class="lg"><i class="ln pred"></i>예측 (인과 재현 D=25)</span>'
              '<span class="lg"><i style="background:var(--up)"></i>과대예측</span>'
              '<span class="lg"><i style="background:var(--down)"></i>과소예측</span></div>')
    return (head + chart_track_record(rows) + legend + t1
            + '<details open><summary>성질별 괴리 추이 (전년비 %p, + = 과대예측)</summary>'
            + t2 + '</details>'
            + '<div class="trh" style="margin-top:12px">월별 상세 — 성질·품목</div>' + det
            + f'<p class="note">예측 = 그 달 25일까지의 정보로 지금 엔진을 다시 돌린 값(운영과 같은 함수, '
              f'미래 자료 차단). 운영 최종 = 공표 직전 마지막 실제 실행값(2026-09부터 기록). '
              f'평년 동월 = 직전 5년 같은 달 전월비 중앙값, 이례 = 총지수 비중 × (전월비 − 평년). '
              f'계산 {esc(tr["built"])} · 다음 공표 때 자동 갱신.</p>')


# ------------------------------------------------------------ 예측 변동 요인
def card_changes(fmonth: str) -> str:
    """같은 예측월의 실행 스냅샷을 이어 '왜 바뀌었나'를 성질별로 보여준다 (2026-10-26)."""
    try:
        import forecast_changes as fc
        r = fc.build(fmonth)
    except Exception as e:                              # noqa: BLE001
        return f'<p class="muted">변동 요인 계산 실패 — {esc(type(e).__name__)}: {esc(str(e)[:120])}</p>'
    runs = r["runs"]
    if len(runs) < 2:
        return ('<p class="muted">이번 달 실행이 아직 1회 이하라 비교할 대상이 없다. '
                '내일 다시 돌리면 무엇이 바뀌었는지 여기에 나온다.</p>')

    def d8(x: str) -> str:
        x = x.replace("-", "")
        return f"{int(x[4:6])}/{int(x[6:8])}"

    def cls(v: float) -> str:
        return "up" if v > 0.0005 else ("down" if v < -0.0005 else "")

    first, last = runs[0], runs[-1]
    sf, lt = r["since_first"], r["last"]
    top = sf["rows"][0] if sf["rows"] else None
    share = (f' 그중 <b>{esc(top["nature"])} {top["dyoy"]:+.3f}%p</b>'
             f'({abs(top["dyoy"]) / max(abs(sf["total"]), 1e-9) * 100:.0f}%)가 가장 크다.'
             if top and abs(sf["total"]) >= 0.0005 else "")
    head = (f'<p class="trsum">이번 달 첫 실행 <b>{d8(first["date"])}</b> {first["yoy"]:.2f}% → '
            f'최신 <b>{d8(last["date"])}</b> {last["yoy"]:.2f}% : '
            f'<b class="{cls(sf["total"])}">{sf["total"]:+.3f}%p</b>.{share} '
            f'직전 실행({d8(lt["prev"])}) 대비는 <b class="{cls(lt["total"])}">{lt["total"]:+.3f}%p</b>.</p>')

    # 첫 실행 대비 성질별 막대 (가로 막대, HTML)
    rows = sf["rows"] + ([dict(nature="기타·반올림", dyoy=sf["rest"], why="")]
                         if abs(sf["rest"]) >= 0.0005 else [])
    mx = max([abs(x["dyoy"]) for x in rows] + [0.005])
    bars = ""
    for x in rows:
        w = abs(x["dyoy"]) / mx * 50
        side = (f'left:50%;width:{w:.1f}%' if x["dyoy"] >= 0 else f'left:{50 - w:.1f}%;width:{w:.1f}%')
        col = "var(--up)" if x["dyoy"] >= 0 else "var(--down)"
        bars += (f'<div class="chg"><div class="chg-n">{esc(x["nature"])}</div>'
                 f'<div class="chg-b"><i class="chg-0"></i><i style="{side};background:{col}"></i></div>'
                 f'<div class="chg-v {cls(x["dyoy"])}">{x["dyoy"]:+.3f}</div>'
                 f'<div class="chg-w">{esc(x["why"]) or "&nbsp;"}</div></div>')
    if not bars:
        bars = '<p class="muted">성질별로 0.001%p 넘게 바뀐 곳이 없다.</p>'

    # 실행별 기록
    trs = []
    prev_core = None
    for i, rr in enumerate(runs):
        core = rr.get("core")
        dcore = (f"{core - prev_core:+.3f}" if core is not None and prev_core is not None
                 and abs(core - prev_core) >= 0.0005 else ("·" if i else ""))
        if i == 0:
            trs.append(f'<tr><td>{d8(rr["date"])}</td><td>{rr.get("day") or ""}</td>'
                   f'<td>{rr["yoy"]:.2f}</td><td></td>'
                   f'<td>{"" if core is None else f"{core:.2f}"}</td><td></td>'
                   f'<td class="l muted">이번 달 첫 실행</td></tr>')
        else:
            s = r["steps"][i - 1]
            t = s["rows"][0] if s["rows"] else None
            why = (f'<b>{esc(t["nature"])} {t["dyoy"]:+.3f}</b> — {esc(t["why"]) or "-"}' if t
                   else '<span class="muted">변화 없음</span>')
            if len(s["rows"]) > 1:
                t2 = s["rows"][1]
                why += f'<br><span class="muted">{esc(t2["nature"])} {t2["dyoy"]:+.3f}</span>'
            if s["notes"]:
                why += f'<br><span class="muted">{esc(" · ".join(s["notes"]))}</span>'
            trs.append(f'<tr><td>{d8(rr["date"])}</td><td>{rr.get("day") or ""}</td>'
                   f'<td>{rr["yoy"]:.2f}</td><td class="{cls(s["total"])}">{s["total"]:+.3f}</td>'
                   f'<td>{"" if core is None else f"{core:.2f}"}</td><td>{dcore}</td>'
                   f'<td class="l">{why}</td></tr>')
        prev_core = core if core is not None else prev_core
    log = ('<div class="scroll"><table class="tbl chgt"><thead><tr><th>실행일</th><th>조사일</th>'
           '<th>헤드라인</th><th>전회 대비</th><th>근원</th><th>전회 대비</th>'
           '<th class="l">가장 크게 움직인 성질 — 드라이버 변화</th></tr></thead>'
           f'<tbody>{"".join(reversed(trs))}</tbody></table></div>')

    return (head
            + f'<div class="trh">첫 실행({d8(first["date"])}) 대비 성질별 기여 변화 (전년동월비 %p) · 왜 바뀌었나</div>'
            + bars
            + '<div class="trh" style="margin-top:14px">실행별 기록 (최신이 위)</div>' + log)


# ------------------------------------------------------------ 전월비 시나리오표
def card_scenario(nc: dict | None) -> str:
    try:
        import scenario_table
        sc = scenario_table.build()
    except Exception as e:                              # noqa: BLE001
        return f'<p class="muted">시나리오표 계산 실패 — {esc(type(e).__name__)}: {esc(str(e)[:120])}</p>'
    cols = sc["scen"]

    def lab(m: str, first: bool) -> str:
        y, mm = int(m[2:4]), int(m[5:7])
        return f"{y}.{mm}월" if (first or mm == 1) else f"{mm}월"

    def pct(v) -> str:
        return "" if v is None or v != v else f"{v:.2f}%"

    def one(o: dict) -> str:
        th = ('<tr class="sc-h"><th>mom</th>'
              + "".join(f"<th>{float(c):.2f}%</th>" for c in cols)
              + "<th>평년</th></tr>")
        tb = ""
        for i, r in enumerate(o["rows"]):
            cls = ' class="sc-last"' if r["month"] == o["last"] else (
                ' class="sc-act"' if r["kind"] == "실적" else "")
            pm = (f'<div class="sc-n">{r["평년_mom"]:+.2f}</div>'
                  if r.get("평년_mom") is not None and r["평년_mom"] == r["평년_mom"] else "")
            tb += (f"<tr{cls}><td>{lab(r['month'], i == 0)}</td>"
                   + "".join(f"<td>{pct(r[c])}</td>" for c in cols)
                   + f"<td>{pct(r['평년'])}{pm}</td></tr>")
        return (f'<div><div class="sc-t">{esc(o["label"])}</div>'
                f'<div class="scroll"><table class="tbl sc">'
                f'<thead>{th}</thead><tbody>{tb}</tbody></table></div></div>')

    hint = ""
    if nc and (nc.get("평균") or {}).get("MoM") is not None:
        hint = (f' 이번 달({esc(nc.get("예측월", ""))}) 모형 전월비 예측은 '
                f'<b>{float(nc["평균"]["MoM"]):+.2f}%</b>.')
    return (f'<div class="scgrid">{one(sc["headline"])}{one(sc["core"])}</div>'
            f'<p class="note">열 = 다음 달부터 매달 같은 전월비가 이어질 때의 전년동월비(%). '
            f'평년 = 직전 5년 같은 달 전월비 중앙값을 매달 적용(작은 숫자가 그 달 전월비).'
            f'{hint} 노란 줄이 최신 실적월(그 위는 실적, 아래가 시나리오). '
            f'엑셀: <code>out\\scenario_YYYYMM.xlsx</code> · CSV: <code>out\\scenario_YYYYMM.csv</code></p>')


# ------------------------------------------------------------------ 조립
def build(months: int = 32) -> pathlib.Path:
    cpi = pd.read_csv(ROOT / "cache" / "kosis_cpi.csv",
                      index_col=0, parse_dates=True).sort_index()
    asg = hierarchy.assign(pd.read_csv(ROOT / "config" / "items.csv"))
    dec = report.published_decomposition(cpi, asg, 12)
    core = report.core_index(cpi, asg)
    core_yoy = (core / core.shift(12) - 1) * 100
    last_act = cpi["총지수"].dropna().index.max()

    nc = None
    jp = OUT / "nowcast_latest.json"
    if jp.exists():
        nc = json.loads(jp.read_text(encoding="utf-8"))

    # --- 예측월 막대 --------------------------------------------------
    # 헤드라인이 `앵커(직전 공표 YoY) + Σw·예측dYoY` 로 만들어지므로, 막대도
    # 같은 방식으로 쌓는다. 즉 직전 실적월의 공표 분해에 품목군별 예측
    # 변화분(dYoY)의 기여만 더한다. 이렇게 해야 막대 합이 헤드라인과 정확히
    # 일치한다. 품목군 YoY 레벨을 그대로 합산하면 재구성 편의(+0.26%p) 때문에
    # 잔차 막대가 커진다 — 실제로 그렇게 만들었다가 되돌렸다.
    fc_row = None
    if nc and nc.get("품목군") and last_act in dec.index:
        key2buck = {k: name for name, keys, _c in report.BUCKETS for k in keys}
        prev = dec.loc[last_act]
        vals = {name: float(prev.get(name, 0.0))
                for name, _k, _c in report.BUCKETS}
        vals[report.RESID_LABEL] = float(prev.get(report.RESID_LABEL, 0.0))
        wsum = sum(float(g.get("weight") or 0.0) for g in nc["품목군"]
                   if g.get("dyoy") is not None)
        if nc.get("레벨") == "nature":
            # 라우팅 엔진(성질 11개): 버킷별 전년동월비 기여 변화분을 직접 준다.
            # 복원 오차로 합이 헤드라인과 조금 어긋나는 몫은 잔차 막대에 둔다.
            add = 0.0
            for g in nc["품목군"]:
                if g.get("bucket") in vals and g.get("dcontrib") is not None:
                    vals[g["bucket"]] += float(g["dcontrib"])
                    add += float(g["dcontrib"])
            head0 = nc.get("평균", {}).get("headline")
            if head0 is not None:
                vals[report.RESID_LABEL] += (float(head0) - float(prev.get("총지수", 0.0))
                                             - add)
        elif wsum > 0:
            for g in nc["품목군"]:
                b = key2buck.get(g["group"])
                if b is None or g.get("dyoy") is None:
                    continue
                vals[b] += g["dyoy"] * float(g.get("weight") or 0.0) / wsum
        head = nc.get("평균", {}).get("headline")
        m = pd.Timestamp(nc["예측월"] + "-01")
        fc_row = dict(label=f"{m.year % 100}.{m.month}E", vals=vals,
                      total=head if head is not None else sum(vals.values()),
                      core=nc.get("평균", {}).get("근원"), fc=True)

    # --- KPI ----------------------------------------------------------
    act_yoy = float(dec["총지수"].get(last_act))
    act_mom = float((cpi["총지수"] / cpi["총지수"].shift(1) - 1).get(last_act) * 100)
    act_core_yoy = float(core_yoy.get(last_act))
    core_mom = (core / core.shift(1) - 1) * 100
    act_core_mom = float(core_mom.get(last_act))
    avg = (nc or {}).get("평균", {})
    fmonth = (nc or {}).get("예측월", "–")

    # 근원 MoM 예측 — 헤드라인 MoM 과 같은 정확식으로 재구성 지수에서 역산한다.
    #   P_t = P_{t-12} x (1 + YoY_t),  MoM_t = P_t / P_{t-1} - 1
    pred_core_mom = None
    if avg.get("근원") is not None and nc:
        wm = pd.Timestamp(nc["예측월"] + "-01")
        c12, c1 = core.get(wm - pd.DateOffset(months=12)), core.get(
            wm - pd.DateOffset(months=1))
        if c12 is not None and c1 is not None and pd.notna(c12) and pd.notna(c1):
            pred_core_mom = (c12 * (1 + avg["근원"] / 100.0) / c1 - 1) * 100.0

    cards = [
        ("헤드라인 YoY", avg.get("headline"), act_yoy, "%"),
        ("헤드라인 MoM", avg.get("MoM"), act_mom, "%"),
        ("근원 YoY", avg.get("근원"), act_core_yoy, "%"),
        ("근원 MoM", pred_core_mom, act_core_mom, "%"),
    ]
    kpi = []
    for lab, pred, act, unit in cards:
        if pred is None:
            body = (f'<div class="kpi-v muted-v">{fmt(act)}<span>{unit}</span></div>'
                    f'<div class="kpi-sub">실적 {last_act:%Y-%m} · 예측 미산출</div>')
        else:
            diff = pred - act
            body = (f'<div class="kpi-v">{fmt(pred)}<span>{unit}</span></div>'
                    f'<div class="kpi-sub">{fmonth} 예측 · 실적 {last_act:%Y-%m} '
                    f'{fmt(act)}{unit} '
                    f'<b class="{"up" if diff>=0 else "down"}">'
                    f'{fmt(diff,2,True)}%p</b></div>')
        kpi.append(f'<div class="kpi"><div class="kpi-l">{esc(lab)}</div>{body}</div>')

    # --- 모형표 -------------------------------------------------------
    mtab = ""
    if nc and nc.get("모형"):
        head = "".join(f"<th>{esc(k)}</th>" for k in
                       ["모형", "headline", "MoM", "근원", "sd", "학습시점"])
        body = ""
        for r in nc["모형"]:
            body += ("<tr>" + "".join(
                f"<td>{esc(r.get(k)) if k in ('모형','학습시점') else fmt(r.get(k),3)}</td>"
                for k in ["모형", "headline", "MoM", "근원", "sd", "학습시점"])
                + "</tr>")
        mtab = (f'<table class="tbl"><thead><tr>{head}</tr></thead>'
                f'<tbody>{body}</tbody></table>')

    # --- 경고 ---------------------------------------------------------
    warn = ""
    if nc:
        dv = nc.get("드라이버", {})
        bad = int(dv.get("낡음", 0)) + int(dv.get("없음", 0))
        if bad:
            warn += (f'<div class="warn">드라이버 {dv.get("총계")}개 중 '
                     f'{bad}개가 낡았거나 비어 있다 — '
                     f'{esc(", ".join(dv.get("문제목록", [])[:6]))}'
                     f'{" 외" if bad > 6 else ""}. 해당 품목군은 시차 정보만으로 '
                     f'예측됐다.</div>')
        bd = nc.get("기저효과", {}).get("조정")
        if bd is not None and abs(bd) >= 0.05:
            warn += (f'<div class="warn">기저효과 반복 가정이 남아 있다. '
                     f'모두 계절 중앙값으로 되돌리면 헤드라인 '
                     f'{fmt(bd,3,True)}%p.</div>')
    else:
        warn = ('<div class="warn">예측 결과(out/nowcast_latest.json)가 없다. '
                '실적만 표시한다. <code>python cli.py nowcast</code> 를 먼저 '
                '돌릴 것.</div>')

    legend = "".join(
        f'<span class="lg"><i style="background:{c}"></i>{esc(n)}</span>'
        for n, _k, c in report.BUCKETS)
    legend += (f'<span class="lg"><i style="background:{report.RESID_COLOR}">'
               f'</i>{report.RESID_LABEL}</span>'
               '<span class="lg"><i class="ln head"></i>소비자물가</span>'
               '<span class="lg"><i class="ln core"></i>근원(재구성)</span>')

    # --- 표 보기 (색만으로 읽지 않도록) --------------------------------
    tail = dec.dropna(subset=["총지수"]).tail(13)
    cols = [n for n, _k, _c in report.BUCKETS] + [report.RESID_LABEL, "총지수"]
    thead = "".join(f"<th>{esc(c)}</th>" for c in ["월"] + cols)
    tbody = ""
    for m, r in tail.iterrows():
        tbody += (f"<tr><td>{m:%Y-%m}</td>"
                  + "".join(f"<td>{fmt(r[c])}</td>" for c in cols) + "</tr>")

    hp = OUT / "nowcast_history.csv"
    hist = pd.read_csv(hp) if hp.exists() else pd.DataFrame()
    track = (chart_track(hist, fmonth) if len(hist) and fmonth != "–"
             else '<p class="muted">예측 이력이 아직 없다. '
                  'KCPI.bat 을 돌릴 때마다 쌓인다.</p>')

    # 최근 공표 리뷰 링크 (tools/release_review.py, 2026-10-07)
    rv = OUT / "review" / "latest.json"
    if rv.exists():
        try:
            j = json.loads(rv.read_text(encoding="utf-8"))
            warn += ('<div class="warn" style="border-left-color:var(--down)">'
                     f'최근 공표 리뷰 <a href="review/review_{esc(j["month"])}.html">'
                     f'{esc(j["month"])}</a> — 예측 {j["pred"]:.2f}% / 실적 {j["actual"]:.2f}%'
                     f' (괴리 {j["gap"]:+.2f}%p) · <a href="review/index.html">월별 이력</a></div>')
        except Exception:                               # noqa: BLE001
            pass
    gen = (nc or {}).get("생성시각", "–")
    doc = HTML.format(
        kpi="".join(kpi), legend=legend, warn=warn,
        c1=chart_contrib(dec, core_yoy, fc_row, months),
        c2=chart_item_mom(cpi, asg),
        track=track,
        chg=card_changes(fmonth) if fmonth != "–" else '',
        trec=card_track_record(),
        scen=card_scenario(nc),
        mtab=mtab or '<p class="muted">예측 결과 없음.</p>',
        thead=thead, tbody=tbody,
        last_act=f"{last_act:%Y-%m}", fmonth=esc(fmonth), gen=esc(gen),
        built=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
    )
    OUT.mkdir(exist_ok=True)
    p = OUT / "dashboard.html"
    p.write_text(doc, encoding="utf-8")
    return p


HTML = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>KCPI Nowcast</title>
<style>
:root{{
  --bg:#fcfcfb; --card:#fff; --ink:#1a1a19; --ink2:#4a4a48; --muted:#7a7a78;
  --line:#e3e3e0; --grid:#e8e8e5; --up:#d1332e; --down:#2f6fb2; --fc:#8a8a88;
  --warnbg:#fff7e6; --warnln:#e0a800;
}}
@media (prefers-color-scheme:dark){{:root:not([data-theme=light]){{
  --bg:#1a1a19; --card:#232322; --ink:#f2f2f0; --ink2:#c8c8c4; --muted:#9a9a96;
  --line:#3a3a38; --grid:#333331; --up:#f0736e; --down:#7aa8dd; --fc:#8a8a88;
  --warnbg:#33290f; --warnln:#e0a800;
}}}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--ink);
 font:14px/1.55 "Malgun Gothic","맑은 고딕",-apple-system,"Noto Sans KR",sans-serif}}
.wrap{{max-width:1080px;margin:0 auto;padding:28px 20px 56px}}
h1{{font-size:20px;margin:0 0 2px;letter-spacing:-.01em}}
.sub{{color:var(--muted);font-size:12.5px;margin-bottom:20px}}
.kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:18px}}
@media(max-width:760px){{.kpis{{grid-template-columns:repeat(2,1fr)}}}}
.kpi{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}}
.kpi-l{{font-size:12px;color:var(--muted);margin-bottom:6px}}
.kpi-v{{font-size:30px;font-weight:650;letter-spacing:-.02em;line-height:1.1}}
.kpi-v span{{font-size:15px;font-weight:500;color:var(--muted);margin-left:2px}}
.muted-v{{color:var(--ink2)}}
.kpi-sub{{font-size:11.5px;color:var(--muted);margin-top:6px}}
.up{{color:var(--up)}} .down{{color:var(--down)}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;
 padding:16px 18px 10px;margin-bottom:18px}}
.card h2{{font-size:14px;margin:0 0 2px;font-weight:620}}
.card .note{{font-size:11.5px;color:var(--muted);margin:0 0 12px}}
.chart{{width:100%;height:auto;display:block;overflow:visible}}
.tick{{font-size:10.5px;fill:var(--muted)}}
.val{{font-size:9.5px;fill:var(--ink2)}}
.itemlab{{font-size:10px;fill:var(--ink2);text-anchor:end}}
.line-head{{fill:none;stroke:var(--ink);stroke-width:2;stroke-linejoin:round}}
.line-core{{fill:none;stroke:var(--up);stroke-width:2;stroke-dasharray:5 3;
 stroke-linejoin:round}}
.line-head-dot{{fill:var(--ink)}} .line-core-dot{{fill:var(--up)}}
.endlab{{font-size:11px;fill:var(--ink2);font-weight:600}}
.legend{{display:flex;flex-wrap:wrap;gap:6px 16px;margin:10px 0 4px;font-size:11.5px;
 color:var(--ink2)}}
.lg{{display:inline-flex;align-items:center;gap:6px}}
.lg i{{width:11px;height:11px;border-radius:2px;display:inline-block}}
.lg i.ln{{height:0;border-top:2px solid var(--ink);border-radius:0;width:16px}}
.lg i.ln.core{{border-top:2px dashed var(--up)}}
.tbl{{width:100%;border-collapse:collapse;font-size:12px}}
.tbl th,.tbl td{{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right}}
.tbl th:first-child,.tbl td:first-child{{text-align:left}}
.tbl th{{color:var(--muted);font-weight:550;font-size:11px}}
.tbl td.l,.tbl th.l{{text-align:left}}
.tbl td.nw{{white-space:nowrap}}
.tr-act{{fill:none;stroke:var(--ink);stroke-width:2;stroke-linejoin:round}}
.tr-pred{{fill:none;stroke:var(--fc);stroke-width:2;stroke-dasharray:5 3;stroke-linejoin:round}}
.tr-act-dot{{fill:var(--ink);stroke:var(--card);stroke-width:2}}
.tr-pred-dot{{fill:var(--card);stroke:var(--fc);stroke-width:2}}
.hit{{fill:transparent}} .hit:hover{{fill:var(--grid);fill-opacity:.35}}
.lg i.ln.pred{{border-top:2px dashed var(--fc)}}
.trsum{{font-size:12.5px;margin:0 0 8px;color:var(--ink2)}}
.trh{{font-size:11.5px;color:var(--muted);margin:6px 0 4px;font-weight:550}}
.scgrid{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}
@media(max-width:760px){{.scgrid{{grid-template-columns:1fr}}}}
.tbl.sc td,.tbl.sc th{{padding:4px 6px}}
.tbl.sc tr.sc-act td{{color:var(--muted)}}
.tbl.sc tr.sc-last td{{background:var(--warnbg);color:var(--ink);font-weight:600}}
.sc-n{{font-size:10px;color:var(--muted);font-weight:400}}
.tbl.sc{{font-variant-numeric:tabular-nums}}
.tbl.sc thead tr.sc-h th{{background:var(--grid);color:var(--ink);font-weight:650;text-align:center}}
.tbl.sc td{{text-align:center}} .tbl.sc td:first-child{{text-align:left;font-weight:600}}
.sc-t{{font-size:13px;font-weight:650;margin:2px 0 6px}}
.trdet{{display:grid;grid-template-columns:1fr 1.4fr;gap:16px;margin:6px 0 10px}}
@media(max-width:760px){{.trdet{{grid-template-columns:1fr}}}}
.chg{{display:grid;grid-template-columns:90px 1fr 62px 2.2fr;gap:10px;align-items:center;
 font-size:12px;padding:4px 0;border-bottom:1px solid var(--line)}}
@media(max-width:760px){{.chg{{grid-template-columns:76px 1fr 56px}}.chg-w{{grid-column:1/-1}}}}
.chg-n{{font-weight:600}} .chg-v{{text-align:right;font-variant-numeric:tabular-nums;font-weight:600}}
.chg-b{{position:relative;height:12px}}
.chg-b i{{position:absolute;top:0;height:12px;border-radius:2px}}
.chg-b i.chg-0{{left:50%;width:1px;background:var(--muted);top:-2px;height:16px}}
.chg-w{{color:var(--ink2);font-size:11.5px}}
.tbl.chgt td{{vertical-align:top}}
.scroll{{overflow-x:auto}}
.warn{{background:var(--warnbg);border-left:3px solid var(--warnln);
 padding:9px 12px;border-radius:0 6px 6px 0;font-size:12.5px;margin-bottom:12px}}
.muted{{color:var(--muted);font-size:12.5px}}
details{{margin-top:10px}} summary{{cursor:pointer;font-size:12px;color:var(--muted)}}
footer{{color:var(--muted);font-size:11.5px;margin-top:24px;line-height:1.7}}
code{{background:var(--grid);padding:1px 5px;border-radius:3px;font-size:11.5px}}
</style></head><body><div class="wrap">
<h1>한국 소비자물가 Nowcast</h1>
<div class="sub">공표 실적 {last_act} 까지 · 예측 대상 {fmonth} · 예측 산출 {gen}
 · 문서 생성 {built}</div>
{warn}
<div class="kpis">{kpi}</div>

<div class="card">
  <h2>품목군별 기여도 (전년동월비)</h2>
  <p class="note">막대 = 각 품목군이 총지수 상승률에 더한 %p. 실선 = 공표
   소비자물가, 점선 = 근원(식료품·에너지 제외, 재구성). 점선 테두리 막대가
   예측월이다. 막대에 마우스를 올리면 값이 나온다.</p>
  {c1}
  <div class="legend">{legend}</div>
  <details><summary>표로 보기 (최근 13개월, %p)</summary>
   <div class="scroll"><table class="tbl"><thead><tr>{thead}</tr></thead>
   <tbody>{tbody}</tbody></table></div></details>
</div>

<div class="card">
  <h2>예측 추이 — 이번 달 실행 이력</h2>
  <p class="note">같은 예측월에 대해 매일 다시 계산한 값. 월초에는 일별
   드라이버가 며칠치뿐이라 거칠고, 월말로 갈수록 유가·환율·농산물 정보가
   쌓여 수렴한다. <b>이 카드만 매일 바뀐다.</b></p>
  {track}
</div>

<div class="card">
  <h2>예측 변동 요인 — 이번 달 예측이 왜 바뀌었나</h2>
  <p class="note">매일 남는 실행 스냅샷을 비교해 헤드라인 변화를 성질별 기여로 나눴다.
   오른쪽 글은 그 성질이 쓰는 일별 가격(가락·KAMIS·오피넷)의 이번 달 변화율이 어떻게 바뀌었는지다.
   빨강 = 예측을 올림, 파랑 = 내림.</p>
  {chg}
</div>

<div class="card">
  <h2>이전 달 예측 성과 — 월별 예측 vs 실적</h2>
  <p class="note">공표된 달마다 예측이 얼마나 맞았는지, 어느 성질·품목에서 빗나갔는지.
   그래프 위에 마우스를 올리면 그 달 성질별 괴리가 나온다.</p>
  {trec}
</div>

<div class="card">
  <h2>전월비 시나리오 — 앞으로 매달 전월비가 x%면 전년동월비는?</h2>
  <p class="note">최신 실적 지수에서 출발해 남은 달의 전년동월비 경로를 계산. 기저효과로 같은 전월비라도
   달마다 전년동월비가 크게 달라지는 것을 한눈에 본다.</p>
  {scen}
</div>

<div class="card">
  <h2>품목별 전월비 — {last_act} 실적 상·하위</h2>
  <p class="note">공표 458품목 중 전월비 상위 14개와 하위 14개.
   <b>예측이 아니라 실적이고, CPI 공표 주기에 따라 월 1회만 바뀐다.</b>
   다음 갱신은 다음 달 공표일(익월 2일경)이다.</p>
  {c2}
</div>

<div class="card">
  <h2>모형별 예측</h2>
  <p class="note">headline·근원은 전년동월비(%), MoM 은 전월비(%). sd 는 인샘플
   잔차 기준이라 낙관적이다 — 실제 구간은 백테스트 표본외 오차를 쓸 것.</p>
  {mtab}
</div>

<footer>
헤드라인은 공표 총지수 YoY 를 앵커로 삼고 모형의 예측 변화분을 더한 값이다.
근원은 재구성 지수라 공표 근원지수와 수준 차이가 있을 수 있다 — 방향과
변화폭을 볼 것.<br>
기여도의 과거 구간은 공표 집계지수로 분해했다. 연쇄·반올림 때문에 남는
차이는 '기타·잔차' 막대로 그대로 표시한다(최근 평균 0.06%p).<br>
자세한 계산 방식은 <code>docs/SPEC.md</code>.
</footer>
</div></body></html>
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", type=int, default=32)
    ap.add_argument("--open", action="store_true", help="브라우저로 열기")
    a = ap.parse_args()
    p = build(a.months)
    print(f"-> {p}")
    if a.open:
        import webbrowser
        webbrowser.open(p.resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
