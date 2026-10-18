#!/usr/bin/env python3
"""공공요금 뉴스변수를 품목군 단위로 재구성 — 논문 <참고3> ① 단계.

왜 다시 만드는가
----------------
기존 `config/events.csv` 는 성질 레벨(전기가스수도 / 공공서비스)이라
**전기료·도시가스·지역난방비가 같은 등급을 받는다.** 실제로는 셋의 고시
시점과 폭이 전혀 다르다(전기 3분기 동결 / 가스 도매 14개월 동결 /
지하철 2025-06 +10.7%). 품목군 단위로 쪼개야 뉴스변수가 의미를 갖는다.

방법
----
관리품목 각각에 대해 공표 품목지수의 전월비에서 **계절성분을 제거한
잔차** 를 구하고, 임계치를 넘는 달을 고시 이벤트로 본다.

    MoM_t = a + Σ_m b_m·D_{m,t} + e_t          (월 더미 회귀)
    shock_t = e_t   if |e_t| > k·σ(e)  else 0

계절더미는 이벤트가 오염시키므로 **2단계로 적합한다**: 1차 적합의 잔차가
큰 달을 빼고 다시 적합한 뒤 최종 잔차를 쓴다. (하계 전기요금처럼 매년
같은 달에 반복되는 변동은 계절성분으로 흡수돼야 하고, 고시 인상은
잔차로 남아야 한다.)

품목군 shock 은 구성 품목 shock 의 가중평균이다.

한계 (반드시 보고서에 남길 것)
------------------------------
이 값은 **공표지수 사후 역산** 이다. 실시간으로는 고시 발표 시점에야
알 수 있으므로, 백테스트에서 이 값을 쓰면 결과는 '상한 해석'이다.
실운용에서는 `config/tariff_events.csv` 에 고시를 직접 등록해
known_date 기준으로만 반영해야 한다.
"""
from __future__ import annotations

import argparse
import pathlib


ROOT = pathlib.Path(__file__).resolve().parents[1]

def build(cpi, items, k: float = 2.0):
    from bokml.news import build_group_shocks
    return build_group_shocks(cpi, items, k).sort_values(["month", "group"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=float, default=2.0, help="이벤트 판정 임계 (표준편차 배수)")
    a = ap.parse_args()
    import sys
    sys.path.insert(0, str(ROOT))
    from bokml import data

    cpi = data.load_cpi()
    items = data.load_items()
    ev = build(cpi, items, a.k)
    out = ROOT / "config" / "events_group.csv"
    ev.to_csv(out, index=False, encoding="utf-8-sig")
    print(ev.groupby("group").agg(n=("shock", "size"),
                                  min=("shock", "min"),
                                  max=("shock", "max")).to_string())
    print(f"\n{len(ev)}행 -> {out}")
    print("주의: 사후 역산이므로 백테스트에서는 상한 해석. 실운용은 "
          "config/tariff_events.csv 의 known_date 기준으로 쓸 것.")


if __name__ == "__main__":
    main()
