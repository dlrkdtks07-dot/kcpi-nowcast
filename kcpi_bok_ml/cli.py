#!/usr/bin/env python3
"""kcpi_bok_ml — BOK 이슈노트 2024-25 상향식 머신러닝 예측 프레임워크.

사용법
------
  python cli.py hierarchy      # Level1~6 배정 + 공표지수 재현 검증
  python cli.py features       # 설명변수 커버리지 점검
  python cli.py selftest       # 전 모듈 스모크 테스트 (오프라인)
  python cli.py backtest --level l5 --models RF,LGBM,CatBoost [--transformer]
  python cli.py compare        # 단계별(1~6) x 모형별 오차표 = 논문 [표1]
  python cli.py gaps           # 미확보 설명변수 목록 = 보고용
  python cli.py train          # 운영 모형 학습·저장 (월 1회)
  python cli.py nowcast        # 저장된 모형으로 당월/익월 예측 (매일)
"""
from __future__ import annotations

import argparse
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

from bokml import data, drivers, evaluate, features, hierarchy, panel  # noqa: E402
from bokml.news import build_news  # noqa: E402
from bokml.backtest import benchmarks, errors, run_backtest  # noqa: E402

LEVELS = ["l1", "l2", "l3", "l4", "l5", "l6"]
LEVEL_LABEL = {"l1": "1단계(=직접예측)", "l2": "2단계", "l3": "3단계",
               "l4": "4단계", "l5": "5단계", "l6": "6단계"}


def _setup(level: str, asof_day: int | None, target: str = "dyoy"):
    """target='dyoy' 이면 Y 는 YoY 차분, base 는 복원용 YoY 레벨."""
    items = data.load_items()
    asg = hierarchy.assign(items)
    cpi = data.load_cpi()
    pan, meta = panel.group_index(cpi, asg, level)
    exog = data.load_exog(pan.index, asof_day)
    fs = features.FeatureSet(pan, exog, lags=3)
    X, Y = fs.build(target)
    base = (pan.pct_change(12) * 100.0) if target == "dyoy" else None
    news = build_news(str(data.CONFIG / "events.csv"), pan.index)
    news = news[[c for c in news.columns if c in Y.columns]]
    # 공표 총지수 YoY — 헤드라인 앵커 (표류 제거, 공표치와 직접 비교 가능)
    anchor = (cpi["총지수"].pct_change(12) * 100.0) if "총지수" in cpi.columns else None
    return asg, cpi, pan, meta, X, Y, base, set(exog), news, anchor


def _news_fn(Y: pd.DataFrame):
    """백테스트용 뉴스변수: 매 시점 train_end 까지 공표지수로 재구성."""
    from bokml.news import news_asof
    f = news_asof(data.load_cpi(), data.load_items(), Y.index)

    def g(asof):
        N = f(asof)
        return N[[c for c in N.columns if c in Y.columns]]
    return g


# ------------------------------------------------------------------ commands
def cmd_hierarchy(a):
    items = data.load_items()
    asg = hierarchy.assign(items)
    if getattr(a, "quiet", False):
        return _hierarchy_check(asg)
    nm = hierarchy.level_names()
    print("== 단계별 구성 (논문 [표 A.1] 대조) ==")
    print(hierarchy.summary(asg).to_string(index=False))
    print("\n기대값: 1/2/9/23/30/33개 품목군, 457품목(담배 제외), 가중치 990.7\n")
    live = asg[~asg.excluded]
    t = live.groupby("l5")["weight"].agg(["count", "sum"]).sort_values(
        "sum", ascending=False)
    t.insert(0, "품목군", [nm.get(i, i) for i in t.index])
    print("== 5단계 30개 품목군 ==")
    print(t.to_string())

    cpi = data.load_cpi()
    print("\n== 공표 집계지수 재현 검증 ==")
    print("  corr_fixed=공식가중치 재구성 / corr_nnls=가중치만 재추정 /")
    print("  w_corr=추정가중치 vs 공식가중치 (구성원 판정의 핵심 지표) /")
    print("  sd=목표 전월비 표준편차 %p / zero=전월비 0인 달 비중")
    print(hierarchy.validate(cpi, asg).to_string(index=False))
    out = data.CONFIG / "items_bok_levels.csv"
    asg.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n배정표 저장: {out}")
    return _hierarchy_check(asg, cpi, verbose=False)


def _hierarchy_check(asg, cpi=None, verbose: bool = True) -> int:
    """품목군 구조(1/2/9/23/30/33, 457품목, 990.7) + 공표지수 재현 '불일치' 0건이면 0.

    KCPI.bat 이 매 실행 조용히 부른다 (1초). 통계청 기준 개편·items.csv 손상을 잡는다.
    """
    s = hierarchy.summary(asg).set_index("level")["n_groups"].to_dict()
    live = asg[~asg.excluded]
    bad = []
    got = [s.get(k) for k in ("l1", "l2", "l3", "l4", "l5", "l6")]
    if got != [1, 2, 9, 23, 30, 33]:
        bad.append(f"품목군 수 {got}")
    if len(live) != 457:
        bad.append(f"품목 {len(live)}개")
    if abs(live.weight.sum() - 990.7) >= 0.05:
        bad.append(f"가중치 {live.weight.sum():.1f}")
    v = hierarchy.validate(cpi if cpi is not None else data.load_cpi(), asg)
    mis = v[v["판정"] == "불일치"]
    if len(mis):
        bad.append("재현 불일치 " + ", ".join(mis["group"].astype(str)))
    if bad:
        print("[품목군 검증 실패] " + " / ".join(bad)
              + "  -> python cli.py hierarchy 로 표를 볼 것 (기준 개편 의심)")
        return 1
    if verbose:
        print("  품목군 검증 OK (1/2/9/23/30/33 품목군, 457품목, 가중치 990.7, 재현 불일치 0)")
    return 0


def cmd_features(a):
    _, _, pan, meta, X, Y, base, exn, news, anchor = _setup(a.level, a.day, a.target)
    print(f"품목군 {Y.shape[1]}개, 설명변수 {X.shape[1]}개, "
          f"표본 {X.index.min():%Y-%m} ~ {X.index.max():%Y-%m} ({len(X)}개월)")
    print(f"\n품목군 지수 출처:\n{meta['source'].value_counts().to_string()}")
    cov = features.coverage_report(X)
    print("\n== 변수 블록별 유효 시작월 ==")
    cov["block"] = cov["var"].str.split("__").str[0].str.rsplit("_", n=1).str[0]
    g = cov.groupby("block").agg(n_vars=("var", "size"), start=("start", "max"),
                                 na=("na_ratio", "mean"))
    print(g.sort_values("start").to_string())
    binding = cov["start"].max()
    print(f"\n※ 모든 변수가 동시에 관측되는 최초 시점: {binding:%Y-%m} "
          f"→ 완전 표본 {int((X.index > binding).sum())}개월")
    print("  (논문은 2005-01~2024-06, 234개월. 표본 확장이 최우선 과제)")


def cmd_gaps(a):
    t = data.missing_table()
    print("== 논문 <참고2> 대비 미확보 설명변수 ==")
    print(t.to_string(index=False))
    p = data.ROOT / "out" / "diag" / "missing_vars.csv"; p.parent.mkdir(parents=True, exist_ok=True)
    p.parent.mkdir(exist_ok=True)
    t.to_csv(p, index=False, encoding="utf-8-sig")
    print(f"\n저장: {p}")


def cmd_backtest(a):
    if a.engine == "routed":
        return cmd_backtest_routed(a)
    models = tuple(m.strip() for m in a.models.split(",") if m.strip())
    _, _, pan, meta, X, Y, base, exn, news, anchor = _setup(a.level, a.day, a.target)
    print(f"[{LEVEL_LABEL[a.level]}] 품목군 {Y.shape[1]}개 · 설명변수 {X.shape[1]}개 "
          f"· 시계 h={a.horizon} · 평가 {a.start}~")
    res = run_backtest(X, Y, meta, horizon=a.horizon, start=a.start,
                       models=models, use_transformer=a.transformer,
                       reselect_every=a.reselect, refit_every=a.refit,
                       base=base, exog_names=exn,
                       news=None if a.no_news else _news_fn(Y),
                       anchor=anchor, levels=pan, verbose=not a.quiet)
    bm = benchmarks(X, Y, meta, horizon=a.horizon, start=a.start,
                    base=base, anchor=anchor)
    head = res["head"].copy()
    for k, v in bm.items():
        head[k] = panel.headline_from_dyoy(v[0], pan, meta, anchor, a.horizon) \
            if isinstance(v, tuple) else panel.aggregate(v, meta)
    err = errors(head, res["actual"], since=a.start)
    print("\n== 상향식 headline 예측오차 (전년동월비 %p) ==")
    print(err.to_string(index=False))
    print("\n== Giacomini-White 검정 (MAE 손실, 열=B모형이 행=A모형보다 우수) ==")
    preds = {c: head[c] for c in head.columns}
    print(evaluate.gw_matrix(res["actual"], preds).to_string())
    outdir = data.ROOT / "out" / "research"
    outdir.mkdir(parents=True, exist_ok=True)
    head.assign(actual=res["actual"]).to_csv(
        outdir / f"backtest_{a.level}_h{a.horizon}_{a.target}_{a.start[:7]}.csv", encoding="utf-8-sig")
    for m, p in res["preds"].items():
        p.to_csv(outdir / f"pred_{a.level}_h{a.horizon}_{a.target}_{m}.csv",
                 encoding="utf-8-sig")
    print(f"\n저장: {outdir}")


def cmd_compare(a):
    """논문 [표1] — 세분화 단계 x 모형 오차표."""
    models = tuple(m.strip() for m in a.models.split(",") if m.strip())
    rows = []
    for lv in a.levels.split(","):
        lv = lv.strip()
        _, _, pan, meta, X, Y, base, exn, news, anchor = _setup(lv, a.day, a.target)
        res = run_backtest(X, Y, meta, horizon=a.horizon, start=a.start,
                           models=models, reselect_every=a.reselect,
                           refit_every=a.refit, base=base,
                           exog_names=exn,
                           news=None if a.no_news else _news_fn(Y),
                           anchor=anchor, levels=pan, verbose=False)
        bm = benchmarks(X, Y, meta, horizon=a.horizon, start=a.start,
                    base=base, anchor=anchor)
        head = res["head"].copy()
        for k, v in bm.items():
            head[k] = panel.headline_from_dyoy(v[0], pan, meta, anchor, a.horizon) \
                if isinstance(v, tuple) else panel.aggregate(v, meta)
        e = errors(head, res["actual"], since=a.start).set_index("model")
        for m in e.index:
            rows.append(dict(단계=LEVEL_LABEL[lv], 품목군수=Y.shape[1], 모형=m,
                             MAE=e.loc[m, "MAE"], MSE=e.loc[m, "MSE"]))
        print(f"  {LEVEL_LABEL[lv]} 완료 ({Y.shape[1]}개 품목군)")
    t = pd.DataFrame(rows)
    piv = t.pivot(index="모형", columns="단계", values="MAE")
    print("\n== [표1] 모형 및 세분화 단계별 예측오차 (MAE, %p) ==")
    print(piv.to_string())
    outdir = data.ROOT / "out" / "research"
    outdir.mkdir(parents=True, exist_ok=True)
    t.to_csv(outdir / f"compare_h{a.horizon}.csv", index=False,
             encoding="utf-8-sig")


def cmd_train(a):
    """운영 모형 학습·저장. 월 1회, CPI 공표 직후에 돌리면 된다."""
    from bokml.nowcast import NowcastModel
    asg, cpi, pan, meta, X, Y, base, exn, news, anchor = _setup(a.level, a.day, a.target)
    from bokml.selection import select_all, selection_summary
    mdir = data.ROOT / "models"
    train_end = Y.dropna(how="all").index.max()
    print(f"보루타 변수선택 (기준 {train_end:%Y-%m}) …")
    sel = select_all(X, Y, asof=train_end, exog_names=exn,
                     n_iter=25, n_estimators=150, max_features=40)
    n = sum(len(v) for v in sel.values()) / max(len(sel), 1)
    print(f"  품목군 평균 {n:.1f}개 변수 선택\n")
    for name in [m.strip() for m in a.models.split(",") if m.strip()]:
        nm = NowcastModel(a.level, a.target, name, Y.index.max())
        nm.fit(X, Y, exog_names=exn, news=None if a.no_news else news, sel=sel)
        nm.save(mdir / f"{a.level}_{a.target}_{name}.joblib")
    selection_summary(sel).to_csv(data.ROOT / "out" / "research" / "selection.csv",
                                  index=False, encoding="utf-8-sig")
    print(f"저장: {mdir}  (선택변수 목록: out/research/selection.csv)")


def cmd_nowcast(a):
    """운영 나우캐스트. 기본은 라우팅 엔진(infomax 방식), --engine ml 은 연구용."""
    if a.engine == "routed":
        return cmd_nowcast_routed(a)
    return cmd_nowcast_ml(a)


def cmd_nowcast_routed(a):
    from bokml.routed import nowcast as rn
    asg = hierarchy.assign(data.load_items())
    r = rn.run(asg, asof=a.asof, day=a.routed_day,
               refresh_recent_agri=not a.offline)
    print(rn.report_text(r))
    jp = rn.save(r, data.ROOT / "out")
    print(f"\n저장: out/nowcast_{r['target']:%Y%m}.csv · out/routed_report.txt · {jp.name}")
    return 0


def cmd_backtest_routed(a):
    from bokml.routed import data as rd, engine
    asg = hierarchy.assign(data.load_items())
    raw = rd.load_raw()
    daily = rd.load_daily(refresh_recent_agri=False)
    from bokml.routed.events import manual_events
    from bokml.routed.nature import recover_nature
    _, w, _ = recover_nature(raw, asg)
    man = manual_events(data.CONFIG / "tariff_events.csv", w)
    start = a.start if a.start != "2019-01-01" else "2020-01-01"
    bt = engine.backtest(raw, asg, daily, start=start, day=a.day, manual=man,
                         tariff_csv=data.CONFIG / "tariff_events.csv")
    print(f"[라우팅 인과 백테스트] {bt.index.min():%Y-%m}~{bt.index.max():%Y-%m}, D={a.day}")
    print("  매월 t-1 까지 공표지수로 가중치·이벤트 재추정, 역산 당월충격 미사용")
    print("  채점: 공표 총지수 전년동월비 (RW = 직전월 YoY 유지)\n")
    for lab, s0, s1 in (("전체", None, None), ("2023-01~", "2023-01", None),
                        ("2024-01~2026-07", "2024-01", "2026-07")):
        print(f"-- {lab}")
        print(engine.score(bt, s0, s1).to_string(index=False))
    out = data.ROOT / "out" / "research" / f"backtest_routed_D{a.day}.csv"; out.parent.mkdir(parents=True, exist_ok=True)
    bt.to_csv(out, encoding="utf-8-sig")
    print(f"\n저장: {out}")
    return 0


def cmd_tariff(a):
    """공공요금 고시 등록부 점검 — 검증 + 다음 예측월 반영분."""
    from bokml.routed import data as rd, tariff
    from bokml.routed.nature import recover_nature
    asg = hierarchy.assign(data.load_items())
    raw = rd.load_raw()
    _, w, _ = recover_nature(raw, asg)
    rows = tariff.load(data.CONFIG / "tariff_events.csv", asg, w)
    last = raw["총지수"].dropna().index.max()
    target = last + pd.DateOffset(months=1)
    day = int(a.day)
    print(f"등록부: {data.CONFIG / 'tariff_events.csv'}  ({len(rows)}행)")
    if not len(rows):
        print("  등록된 고시 없음 — 정책 요금은 계절 SAR 로만 예측된다.")
    else:
        show = rows[["date", "item", "pct", "known_date", "nature", "l5",
                     "item_weight", "core", "issue"]].copy()
        show["date"] = show["date"].dt.strftime("%Y-%m-%d")
        show["known_date"] = show["known_date"].dt.strftime("%Y-%m-%d")
        print(show.to_string(index=False))
        bad = rows[rows["issue"] != ""]
        if len(bad):
            print(f"\n[경고] 문제 {len(bad)}행 — 고치기 전에는 예측에 반영되지 않는다.")
            for _, r in bad.iterrows():
                print(f"  {r['date']:%Y-%m-%d} {r['item']}: {r['issue']}")
    nat_s, grp_s, used = tariff.shocks(rows, target, day)
    print(f"\n== {target:%Y-%m} 예측(D={day})에 반영되는 고시 ==")
    if not nat_s and not grp_s:
        print("  없음")
    else:
        for k, v in sorted(nat_s.items(), key=lambda x: -abs(x[1])):
            print(f"  성질 {k:<10s} {v:+.3f}%  (기여 {v * float(w[k]) / 1000:+.3f}%p)")
        for k, v in sorted(grp_s.items(), key=lambda x: -abs(x[1])):
            print(f"  근원 품목군 {k:<14s} {v:+.3f}%")
    print("\n점검 목록 (등록 안 하면 모형은 계절 SAR 로만 본다)")
    print("  · 전기: 분기별 연료비조정단가 — 3·6·9·12월 하순 발표")
    print("  · 도시가스: 도매(월초 고시) / 소매공급비용(지역별 7~8월)")
    print("  · 대중교통·상하수도·조제약·대학등록금 등 지자체·부처 고시")
    return 1 if len(rows) and (rows["issue"] != "").any() else 0


def cmd_nowcast_ml(a):
    """[연구용] 저장된 ML 모형 + 오늘까지의 MTD 드라이버로 예측."""
    from bokml.nowcast import NowcastModel, assemble, base_effect_check
    asg, cpi, pan, meta, X, Y, base, exn, news, anchor = _setup(a.level, a.day, a.target)
    mdir = data.ROOT / "models"
    names = [m.strip() for m in a.models.split(",") if m.strip()]
    paths = {n: mdir / f"{a.level}_{a.target}_{n}.joblib" for n in names}
    missing = [n for n, p in paths.items() if not p.exists()]
    if missing:
        raise SystemExit(f"모형 없음: {missing}. 먼저 `python cli.py train` 을 돌릴 것")

    last_obs = pan.dropna(how="all").index.max()
    when = (last_obs + pd.DateOffset(months=1 + a.horizon)) if a.horizon >= 0 \
        else last_obs
    if when not in X.index:                 # 예측 시점 행을 확장한다
        X = X.reindex(X.index.union([when]))
        base = base.reindex(base.index.union([when])) if base is not None else None
        exog = data.load_exog(X.index, a.day)
        fs = features.FeatureSet(pan.reindex(X.index), exog, lags=3)
        X, _ = fs.build(a.target)

    # --- 드라이버 신선도 점검 (오래된 캐시로 예측하면 조용히 틀린다) ---
    fresh = []
    exog_now = data.load_exog(X.index, a.day)
    for k, (sv, _tc) in exog_now.items():
        # 전부 결측인 계열은 .max() 가 None 이 아니라 **NaT** 를 준다.
        # `is not None` 로만 걸러면 f"{NaT:%Y-%m}" 에서 터진다 (실제로 겪음).
        lastm = sv.dropna().index.max() if sv.notna().any() else None
        has = lastm is not None and pd.notna(lastm)
        # 계열마다 공표시차가 다르다. PPI·수입물가·서비스업생산은 두 달
        # 늦게 나오는 게 정상인데 한 달 기준으로 재면 매달 무더기로 '낡음' 이
        # 뜬다. drivers.freshness_state 가 접두어별 시차를 안다.
        state = drivers.freshness_state(k, lastm if has else None, when)
        fresh.append(dict(드라이버=k,
                          마지막월=f"{lastm:%Y-%m}" if has else "없음",
                          상태=state))
    ft = pd.DataFrame(fresh)
    lagged = ft[ft["상태"] == "공표시차(정상)"]
    stale = ft[ft["상태"] == "낡음"]
    empty = ft[ft["상태"] == "없음"]
    of = data.oil_freshness()
    if of.get("extended_days", 0) > 0:
        print(f"[알림] 오피넷 제품별 원자료는 {of['products_last']:%Y-%m-%d} 까지. "
              f"경유·등유는 보통휘발유({of['gasoline_last']:%Y-%m-%d}) 대비 "
              f"비율로 {of['extended_days']}일 연장했다.")
    n_now = int((ft["상태"] == "당월").sum())
    print(f"[드라이버] {len(ft)}개 중 당월 관측 {n_now}개"
          + (f", 전월까지 {len(lagged)}개(공표시차·정상)" if len(lagged) else "")
          + (f", 낡음 {len(stale)}개" if len(stale) else "")
          + (f", 데이터없음 {len(empty)}개" if len(empty) else ""))
    if len(stale) or len(empty):
        bad = pd.concat([stale, empty])
        print(f"[경고] 조치 필요 — {', '.join(bad['드라이버'].head(6))}"
              + (" 외" if len(bad) > 6 else ""))
        print("       해당 품목군은 시차 정보만으로 예측된다. 캐시를 갱신할 것.")
    (data.ROOT / "out" / "diag").mkdir(parents=True, exist_ok=True)
    ft.sort_values("상태").to_csv(data.ROOT / "out" / "diag" / "driver_freshness.csv",
                                  index=False, encoding="utf-8-sig")
    if len(stale) or len(empty):
        print("       전체 목록: out/diag/driver_freshness.csv")
    print()

    prev_pub = float(anchor.dropna().iloc[-1]) if anchor is not None else float("nan")
    print(f"기준: CPI 실적 {last_obs:%Y-%m} 까지(공표 총지수 YoY {prev_pub:.2f}%) · "
          f"조사일 D={a.day} · 예측 대상 {when:%Y-%m}\n")
    # 헤드라인은 공표 총지수 YoY 를 앵커로 삼고 예측 변화분을 더한다.
    # 고정가중 재구성 레벨을 그대로 쓰면 공표치보다 평균 +0.26%p 높게 나온다.
    a_prev = float(anchor.dropna().iloc[-1]) if anchor is not None else None
    tot = cpi["총지수"] if "총지수" in cpi.columns else None
    rows = []
    chg_all = {}
    for n, p in paths.items():
        m = NowcastModel.load(p)
        pred_chg = m.predict(X, when, base=None)      # dYoY 그대로
        pred = m.predict(X, when, base=base)          # 품목군 레벨(기여도용)
        if pred.empty:
            print(f"  {n}: 예측 불가 (드라이버 결측)")
            continue
        r = assemble(pred, meta, asg, a.level)
        rc = assemble(pred_chg, meta, asg, a.level)
        chg_all[n] = pred_chg["pred"]
        if a_prev is not None:
            # 가치가중 합산 (panel.headline_from_dyoy) — 고정가중은 기저효과 달에 틀린다
            dy = pd.DataFrame([pred_chg["pred"]], index=[when])
            hv = panel.headline_from_dyoy(dy, pan, meta, anchor).iloc[0]
            head = float(hv) if pd.notna(hv) else a_prev + rc["headline"]
        else:
            head = r["headline"]
        # 전월비(MoM)는 공표 지수 레벨에서 정확히 역산한다.
        #   P_t = P_{t-12} x (1 + YoY_t),  MoM_t = P_t / P_{t-1} - 1
        # dYoY 에 MoM_{t-12} 를 더하는 근사가 아니라 정확식이다.
        mom = float("nan")
        if tot is not None:
            p12 = tot.get(when - pd.DateOffset(months=12))
            p1 = tot.get(when - pd.DateOffset(months=1))
            if p12 is not None and p1 is not None and pd.notna(p12) and pd.notna(p1):
                mom = (p12 * (1 + head / 100.0) / p1 - 1) * 100.0
        rows.append(dict(모형=n, headline=round(head, 3),
                         MoM=round(mom, 3), 근원=round(r["core"], 3),
                         sd=round(r["sd"], 3), 학습시점=str(m.asof)[:7]))
        if n == names[0]:
            top = r["contrib"].head(10)[["예측(%)", "가중치", "기여도(%p)"]]
            top.index = [hierarchy.level_names().get(i, i) for i in top.index]
    t = pd.DataFrame(rows)
    print("== 예측 ==")
    print("  headline/근원 = 전년동월비(%),  MoM = 전월비(%)")
    print(t.to_string(index=False))
    if len(t) > 1:
        print(f"\n단순평균  YoY {t['headline'].mean():.3f}%  ·  "
              f"MoM {t['MoM'].mean():+.3f}%  ·  근원 {t['근원'].mean():.3f}%")
    # 참고: 전월 실적과 같은 달 계절패턴
    if tot is not None:
        prev_mom = (tot.pct_change() * 100)
        same = prev_mom[prev_mom.index.month == when.month].dropna().tail(5)
        print(f"\n참고 · 직전 실적 YoY {a_prev:.2f}% "
              f"(전월비 {prev_mom.dropna().iloc[-1]:+.2f}%)")
        print(f"참고 · 최근 5년 {when.month}월 전월비: "
              + ", ".join(f"{v:+.2f}" for v in same.values))
    # --- 기저효과 점검 (12개월 전 일회성 충격의 되돌림) ---------------
    be_rows, be_delta_v = [], 0.0
    if chg_all:
        avg_chg = pd.concat(chg_all.values(), axis=1).mean(axis=1)
        be, be_delta = base_effect_check(pan, meta, avg_chg, when)
        if not be.empty:
            be = be.copy()
            be["품목군"] = [hierarchy.level_names().get(g, g)
                            for g in be["품목군"]]
            print("\n== 기저효과 점검 ==")
            print("  작년 같은 달에 일회성 충격이 있었고 그 다음달 되돌린 "
                  "품목군만 표시한다.")
            print("  모형함의_MoM = 예측 dYoY + 전년동월 MoM. 이 값이 작년 "
                  "충격과 같은 부호면")
            print("  모형이 '올해도 반복된다'고 본 것이다 — 정책 일회성이면 "
                  "거의 확실히 틀렸다.")
            print(be.to_string(index=False))
            if abs(be_delta) >= 0.05:
                alt = t["headline"].mean() + be_delta
                alt_mom = float("nan")
                if tot is not None:
                    p12 = tot.get(when - pd.DateOffset(months=12))
                    p1 = tot.get(when - pd.DateOffset(months=1))
                    if p12 is not None and p1 is not None \
                            and pd.notna(p12) and pd.notna(p1):
                        alt_mom = (p12 * (1 + alt / 100.0) / p1 - 1) * 100.0
                print(f"\n  [경고] 반복 가정으로 표시된 품목군이 있다. "
                      f"모두 계절 중앙값으로 되돌리면")
                print(f"         headline {t['headline'].mean():.3f}% "
                      f"-> {alt:.3f}%  ({be_delta:+.3f}%p), "
                      f"MoM {alt_mom:+.3f}%")
                print("         config/events_group.csv 에 해당 충격이 "
                      "등록돼 있는지 먼저 확인할 것.")
            be.to_csv(data.ROOT / "out" / "research" / f"base_effect_{when:%Y%m}.csv",
                      index=False, encoding="utf-8-sig")
            be_rows = be.to_dict("records")
            be_delta_v = float(be_delta)
    print(f"\n== 기여도 상위 10 ({names[0]}) ==")
    print(top.round(3).to_string())
    print("\n※ headline 은 공표 총지수 YoY 앵커 + 예측 변화분. 근원은 재구성"
          " 레벨이라 공표 근원지수와 수준 차이가 있을 수 있다.")
    print("※ sd 는 인샘플 잔차 기반이라 낙관적이다. 실제 구간은 "
          "backtest 의 표본외 오차로 잡을 것.")
    outdir = data.ROOT / "out"
    outdir.mkdir(exist_ok=True)
    t.to_csv(outdir / f"nowcast_ml_{when:%Y%m}.csv", index=False,
             encoding="utf-8-sig")

    # --- 대시보드용 직렬화 (실패해도 예측 자체는 이미 끝났다) ---------
    try:
        from bokml import report
        jp = report.dump_nowcast(outdir, when, t, prev_pub, meta, chg_all,
                                 base, ft, be_rows, be_delta_v, a.level,
                                 fname="nowcast_ml_latest.json", history=False)
        print(f"\n대시보드 입력: {jp}")
    except Exception as e:                       # noqa: BLE001
        print(f"[안내] 대시보드용 JSON 저장 실패 — {type(e).__name__}: {e}")


def cmd_selftest(a):
    ok = True

    def chk(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")

    items = data.load_items()
    asg = hierarchy.assign(items)
    s = hierarchy.summary(asg).set_index("level")["n_groups"].to_dict()
    chk("Level 품목군 수 1/2/9/23/30/33",
        [s["l1"], s["l2"], s["l3"], s["l4"], s["l5"], s["l6"]] ==
        [1, 2, 9, 23, 30, 33], str(s))
    live = asg[~asg.excluded]
    chk("담배 제외 457품목", len(live) == 457, f"n={len(live)}")
    chk("가중치 990.7", abs(live.weight.sum() - 990.7) < 0.05,
        f"{live.weight.sum():.1f}")
    chk("미배정 없음", live[["l3", "l4", "l5", "l6"]].ne("").all().all())

    cpi = data.load_cpi()
    pan, meta = panel.group_index(cpi, asg, "l5")
    chk("l5 패널 30열", pan.shape[1] == 30, str(pan.shape))
    ex = data.load_exog(pan.index, 25)
    chk("외생변수 적재", len(ex) >= 6, f"{len(ex)}개: {list(ex)[:4]}…")
    X, Y = features.FeatureSet(pan, ex, 3).build("yoy")
    chk("설명변수 행렬", X.shape[1] > 200 and X.shape[0] == len(pan), str(X.shape))
    agg = panel.aggregate(Y, meta)
    pub = cpi["총지수"].pct_change(12) * 100
    d = pd.concat([agg, pub], axis=1).dropna()
    c = float(np.corrcoef(d.iloc[:, 0], d.iloc[:, 1])[0, 1])
    chk("상향식 합산이 공표 총지수 YoY 재현", c > 0.98, f"corr={c:.4f}")

    from bokml.models import LGBM, RF, CatBoost
    g = "dining"
    cols = [c for c in X.columns if c.startswith("g_yoy_")][:30]
    tr = Y[g].dropna().index[:-6]
    for M in (RF, LGBM, CatBoost):
        try:
            m = M().fit(X.loc[tr, cols], Y[g].loc[tr])
            p = m.predict(X.loc[Y[g].dropna().index[-6:], cols])
            chk(f"{M.name} 학습/예측", np.isfinite(p).all(), f"pred[0]={p[0]:.3f}")
        except Exception as e:
            chk(f"{M.name} 학습/예측", False, repr(e)[:80])

    try:
        from bokml.models import PanelTransformer
        feat = {gg: cols[:20] for gg in Y.columns}
        tt = PanelTransformer(seq_len=12, epochs=30)
        tt.fit(X.loc[X.index <= Y.index[-7]], Y.loc[Y.index <= Y.index[-7]], feat)
        pp = tt.predict_panel(X, Y.index[-6:])
        chk("Transformer 학습/예측", pp.notna().sum().sum() > 0,
            f"유효예측 {int(pp.notna().sum().sum())}개")
    except ImportError:
        print("  [SKIP] Transformer — torch 미설치")
    except Exception as e:
        chk("Transformer 학습/예측", False, repr(e)[:80])

    from bokml.news import build_news
    N = build_news(str(data.CONFIG / "events.csv"), pan.index)
    chk("뉴스변수 생성", N.abs().sum().sum() > 0, f"비영 {int((N != 0).sum().sum())}개월")

    # --- 뉴스변수 회귀 설계 (2026-08 기저효과 사고 재발 방지) --------------
    from bokml.news import NewsAdjuster, NEWS_LAGS
    chk("뉴스 시차에 12(기저효과) 포함", 12 in NEWS_LAGS, str(NEWS_LAGS))
    chk("뉴스 당월(L0) 역산충격 미사용", 0 not in NEWS_LAGS, str(NEWS_LAGS))

    # 시점별 뉴스 재구성: asof 이후 공표지수가 과거 충격 판정에 영향 없어야 한다
    from bokml.news import build_group_shocks
    cut = pd.Timestamp("2024-12-01")
    e_cut = build_group_shocks(cpi.loc[:cut], items)
    fut = cpi.copy()
    fut.loc[fut.index > cut, "휴대전화료"] = fut.loc[fut.index > cut, "휴대전화료"] * 0.5
    e_fut = build_group_shocks(fut.loc[:cut], items)
    chk("뉴스 재구성 시점 규율 (asof 이후 자료 무관)", e_cut.equals(e_fut))
    full_ev = build_group_shocks(cpi, items)
    try:
        saved = pd.read_csv(data.CONFIG / "events_group.csv", encoding="utf-8-sig")
        chk("events_group.csv 가 재구성 함수와 일치",
            len(saved) == len(full_ev), f"{len(saved)} vs {len(full_ev)}행")
    except FileNotFoundError:
        pass

    # 가치가중 헤드라인: 품목군 실적 dYoY 를 넣으면 공표치를 재현해야 한다
    yy = pan.pct_change(12, fill_method=None) * 100.0
    anc = cpi["총지수"].pct_change(12, fill_method=None) * 100.0
    hv = panel.headline_from_dyoy(yy.diff().loc["2023-01":], pan, meta, anc)
    ev_ = (hv - anc).dropna()
    fixed = (anc.shift(1) + (yy.diff() * meta.set_index("group")["weight"]
             .reindex(yy.columns)).sum(axis=1) / meta["weight"].sum() - anc).loc["2023-01":]
    chk("헤드라인 가치가중 합산 재현오차 < 고정가중",
        ev_.abs().mean() < 0.03 and ev_.abs().mean() < fixed.abs().mean(),
        f"MAE {ev_.abs().mean():.4f} (고정가중 {fixed.abs().mean():.4f})")

    # 시차를 날짜로 맞추는가. shift() 는 위치 기준이라 예측월 행이 뉴스
    # 프레임에 없으면 L12 가 조용히 0 이 된다 — 실제로 그렇게 죽었다.
    nxt = N.index.max() + pd.DateOffset(months=1)
    adj_t = NewsAdjuster(N)
    d = adj_t._design("pubsvc1", pd.DatetimeIndex([nxt]))
    want = float(N["pubsvc1"].get(nxt - pd.DateOffset(months=12), 0.0))
    chk("뉴스 시차가 날짜 기준(예측월 L12 살아있음)",
        abs(float(d["L12"].iloc[0]) - want) < 1e-9,
        f"L12={float(d['L12'].iloc[0]):.3f} 기대 {want:.3f}")

    # 등급화를 끄고 원값을 쓰는가 (등급화하면 정수만 나온다).
    nz = N.to_numpy()[N.to_numpy() != 0]
    chk("뉴스변수 원값 사용(등급화 아님)",
        nz.size > 0 and not np.allclose(nz, np.round(nz)),
        f"비영 {nz.size}개 중 비정수 {int((np.abs(nz - np.round(nz)) > 1e-9).sum())}개")

    # L0 가 L1(논문 원형)보다 목표와 잘 맞아야 한다. 반대면 이벤트 파일의
    # 날짜 규약이 바뀐 것이니 시차를 다시 정해야 한다.
    dy = (pan.pct_change(12) * 100.0).diff()
    bad = []
    for g in [c for c in N.columns if c in dy.columns and N[c].abs().sum() > 0]:
        y = dy[g].dropna()
        c0 = np.corrcoef(y, N[g].reindex(y.index))[0, 1]
        c1 = np.corrcoef(y, N[g].shift(1).reindex(y.index).fillna(0))[0, 1]
        if not (c0 > 0.2 and c0 > c1):
            bad.append(f"{g}(L0 {c0:+.2f} vs L1 {c1:+.2f})")
    chk("뉴스 L0 상관 > L1 상관", not bad, ", ".join(bad) or "전 품목군 통과")

    # --- 라우팅 엔진 (운영) : 미래정보 누수 회귀 방지 ------------------------
    from bokml.routed import data as rd, engine as reng
    raw = rd.load_raw()
    daily = rd.load_daily(refresh_recent_agri=False)
    t0 = pd.Timestamp("2025-09-01")
    K_full = reng.Kernels(daily, raw.index)
    cut = daily[daily.index <= t0 + pd.Timedelta(days=14)]      # D=15 까지만
    K_cut = reng.Kernels(cut, raw.index)
    r_full = reng.predict_month(raw, asg, t0, 15, K_full)          # 미래 공표지수 포함
    r_cut = reng.predict_month(raw.loc[:t0 - pd.DateOffset(months=1)]
                               .reindex(raw.index[raw.index <= t0]), asg, t0, 15, K_cut)
    chk("라우팅: t월 이후 공표지수·D일 이후 일별자료가 예측에 영향 없음",
        abs(r_full["mom"] - r_cut["mom"]) < 1e-9
        and abs(r_full["core"]["mom"] - r_cut["core"]["mom"]) < 1e-9,
        f"전월비 {r_full['mom']:+.4f} vs 절단 {r_cut['mom']:+.4f}, "
        f"근원 {r_full['core']['mom']:+.4f} vs {r_cut['core']['mom']:+.4f}")
    # 수집 공백: 조사일에 행이 없어도(직전값 유지) 당월 신호가 살아 있어야 한다
    gap = daily[~((daily.index >= t0 + pd.Timedelta(days=2))
                  & (daily.index <= t0 + pd.Timedelta(days=6)))]
    r_gap = reng.predict_month(raw, asg, t0, 15, reng.Kernels(gap, raw.index), core=False)
    chk("라우팅: 조사일 수집 공백에도 당월 브리지 신호 유지",
        "당월 +0.00" not in r_gap["used"].get("석유류", ""), r_gap["used"].get("석유류", ""))
    # 고시 등록부: 품목명·가중치가 items.csv 와 맞는지 (틀리면 조용히 무시된다)
    from bokml.routed import tariff as _tariff
    _trows = _tariff.load(data.CONFIG / "tariff_events.csv", asg, None)
    chk("고시 등록부 검증", not len(_trows) or (_trows["issue"] == "").all(),
        f"{len(_trows)}행, 문제 {int((_trows['issue'] != '').sum()) if len(_trows) else 0}건")

    # 명절 노출도: 음력 표가 예측월을 덮는지, 값이 0~1 인지, 조사일 기준인지
    from bokml.routed.holidays import holiday_exposure
    nxt = pan.index.max() + pd.DateOffset(months=1)
    hz = holiday_exposure(pan.index.union([nxt]))
    chk("명절 표가 예측월까지 덮는다", nxt in hz.index and hz.notna().all().all(),
        f"{nxt:%Y-%m} hol_pre={float(hz.loc[nxt, 'hol_pre']):.2f}")
    chk("명절 노출도 0~1", float(hz.max().max()) <= 1.0 and float(hz.min().min()) >= 0.0)
    # 2024 추석 9/17 -> 조사일 5·15 가 명절 전 2주에 든다(0.67), 2025 추석 10/6 -> 25일만(0.33)
    chk("명절 노출도 계산 (2024-09 0.67 / 2025-09 0.33)",
        abs(float(hz.loc["2024-09-01", "hol_pre"]) - 2 / 3) < 1e-9
        and abs(float(hz.loc["2025-09-01", "hol_pre"]) - 1 / 3) < 1e-9)

    from bokml.routed.nature import recover_nature as _rn
    _, w_a, _ = _rn(raw.loc[:"2024-12"], asg)
    _, w_b, _ = _rn(raw, asg, fit_end=pd.Timestamp("2024-12-01"))
    chk("라우팅: 성질 가중치가 fit_end 이후 자료를 보지 않음",
        float((w_a - w_b).abs().max()) < 1e-9)
    chk("라우팅: 성질 복원 재구성 오차 < 0.02%p", r_full["rec_err"] < 0.02,
        f"{r_full['rec_err']:.4f}")
    bt_r = reng.backtest(raw, asg, daily, start="2024-01-01", end="2026-07-01")
    sc = reng.score(bt_r).set_index("model")
    chk("라우팅: 인과 백테스트가 RW 대비 우위 (2024-01~2026-07)",
        sc.loc["routed", "MAE"] < sc.loc["RW", "MAE"],
        f"MAE {sc.loc['routed', 'MAE']:.4f} vs RW {sc.loc['RW', 'MAE']:.4f}")

    r = evaluate.gw_test(agg.dropna(), agg.dropna() + 0.3, agg.dropna() + 0.05)
    chk("GW 검정 동작", np.isfinite(r["stat"]) and r["stat"] > 0, str(r))

    print(f"\n=== {'ALL PASS' if ok else '실패 있음'} ===")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    hh = sub.add_parser("hierarchy"); hh.set_defaults(func=cmd_hierarchy)
    hh.add_argument("--quiet", action="store_true", help="검증 결과 한 줄만 (KCPI.bat 용)")
    sub.add_parser("gaps").set_defaults(func=cmd_gaps)
    sub.add_parser("selftest").set_defaults(func=cmd_selftest)

    f = sub.add_parser("features"); f.set_defaults(func=cmd_features)
    f.add_argument("--level", default="l5", choices=LEVELS)
    f.add_argument("--day", type=int, default=25, help="조사시점(월중 D일)")
    f.add_argument("--target", default="dyoy", choices=["yoy", "dyoy", "mom"])

    b = sub.add_parser("backtest"); b.set_defaults(func=cmd_backtest)
    b.add_argument("--engine", default="routed", choices=["routed", "ml"],
                   help="routed=운영(infomax 방식, 인과) / ml=연구용 품목군 머신러닝")
    b.add_argument("--level", default="l5", choices=LEVELS)
    b.add_argument("--models", default="RF,LGBM,CatBoost")
    b.add_argument("--horizon", type=int, default=0, help="0=당월, 1=익월")
    b.add_argument("--start", default="2019-01-01")
    b.add_argument("--day", type=int, default=25)
    b.add_argument("--reselect", type=int, default=12)
    b.add_argument("--refit", type=int, default=1, help="N개월마다 재적합")
    b.add_argument("--target", default="dyoy", choices=["yoy", "dyoy", "mom"],
                   help="dyoy=YoY차분 예측 후 복원(권장), yoy=논문 원형")
    b.add_argument("--transformer", action="store_true")
    b.add_argument("--quiet", action="store_true")
    b.add_argument("--no-news", action="store_true",
                   help="<참고3> 공공요금 뉴스변수 분해를 끄고 비교")

    tr = sub.add_parser("train"); tr.set_defaults(func=cmd_train)
    tr.add_argument("--level", default="l5", choices=LEVELS)
    tr.add_argument("--models", default="RF,LGBM,CatBoost")
    tr.add_argument("--target", default="dyoy", choices=["yoy", "dyoy", "mom"])
    tr.add_argument("--day", type=int, default=25)
    tr.add_argument("--no-news", action="store_true")

    tf = sub.add_parser("tariff"); tf.set_defaults(func=cmd_tariff)
    tf.add_argument("--day", type=int, default=25, help="조사일 D (known_date 판정)")

    nc = sub.add_parser("nowcast"); nc.set_defaults(func=cmd_nowcast)
    nc.add_argument("--engine", default="routed", choices=["routed", "ml"])
    nc.add_argument("--asof", default=None, help="기준일 YYYY-MM-DD (routed)")
    nc.add_argument("--routed-day", type=int, default=None,
                    help="조사일 D 강제 (routed). 기본은 기준일의 날짜")
    nc.add_argument("--offline", action="store_true",
                    help="가락 최근치 수집을 건너뜀 (routed)")
    nc.add_argument("--level", default="l5", choices=LEVELS)
    nc.add_argument("--models", default="RF,LGBM,CatBoost")
    nc.add_argument("--target", default="dyoy", choices=["yoy", "dyoy", "mom"])
    nc.add_argument("--day", type=int, default=25)
    nc.add_argument("--horizon", type=int, default=0)
    nc.add_argument("--no-news", action="store_true")

    c = sub.add_parser("compare"); c.set_defaults(func=cmd_compare)
    c.add_argument("--levels", default="l1,l2,l3,l4,l5,l6")
    c.add_argument("--models", default="RF,LGBM,CatBoost")
    c.add_argument("--horizon", type=int, default=0)
    c.add_argument("--start", default="2019-01-01")
    c.add_argument("--day", type=int, default=25)
    c.add_argument("--reselect", type=int, default=24)
    c.add_argument("--refit", type=int, default=3)
    c.add_argument("--target", default="dyoy", choices=["yoy", "dyoy", "mom"])
    c.add_argument("--no-news", action="store_true")

    a = ap.parse_args()
    sys.exit(a.func(a) or 0)


if __name__ == "__main__":
    main()
