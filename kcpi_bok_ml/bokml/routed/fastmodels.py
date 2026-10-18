"""numpy 전용 고속 경로.

models.py 의 pandas 구현과 수치적으로 동일하되, 백테스트에서
458품목 x 수십개월 x 회귀 재적합을 감당할 수 있게 오버헤드를 제거했다.
로그차분 행렬을 한 번만 계산하고 슬라이스만 넘긴다.

계약: d 는 로그차분(%) 1차원 배열, mons 는 같은 길이의 월(1~12) 배열,
tgt 는 예측 대상 월(1~12). NaN 은 호출 전에 제거되어 있어야 한다.
"""
from __future__ import annotations

import numpy as np

SURVEY_DAYS = (5, 15, 25)

#: 계절더미·드라이버 회귀의 릿지 강도 (2026-09-21 에 1.0 -> 0.5).
#: 전 구간 인과 백테스트 스윕 (headline / 근원 YoY MAE):
#:   릿지   2020~22        2023~           2024-01~2026-07
#:   0.1    0.2776/0.2185  0.1307/0.1110   0.1144/0.1249
#:   0.3    0.2760/0.2214  0.1298/0.1128   0.1119/0.1265
#:   0.5    0.2745/0.2246  0.1298/0.1145   0.1109/0.1281
#:   1.0    0.2717/0.2311  0.1334/0.1186   0.1144/0.1317
#: 근원은 전 구간에서 유의하게 개선되고(DM p=0.004/0.002/0.017),
#: 헤드라인은 2023년 이후 개선(p=0.086), 2020~22 만 +0.003 나빠진다(비유의).
#: 곡면이 0.3~0.7 에서 평평해 경계값이 아닌 0.5 를 골랐다.
_RIDGE = 0.5

#: 관측 감쇠 반감기(개월). None 이면 균등가중(2026-09-21 이전 동작).
#: 계절더미·드라이버 회귀는 10년치를 균등가중해 왔다. 2016년 물가체제와
#: 올해가 같은 무게를 갖는다는 뜻이다. 가중최소제곱으로 오래된 달의 무게를
#: 반감기로 줄인다. 전 구간 인과 백테스트 스윕 (headline/근원 YoY MAE):
#:   반감기   전체           2023-01~        2024-01~2026-07
#:   없음    0.1949/0.1640  0.1298/0.1145   0.1109/0.1281
#:   30개월  0.1897/0.1588  0.1276/0.1064   0.1076/0.1214
#:   36개월  0.1900/0.1592  0.1271/0.1070   0.1072/0.1219
#:   48개월  0.1910/0.1600  0.1273/0.1080   0.1078/0.1230
#:   72개월  0.1923/0.1609  0.1279/0.1093   0.1087/0.1244
#: 근원은 전 구간에서 유의하게 개선된다(DM p=0.001~0.008). 헤드라인은
#: 개선 방향이지만 비유의. 곡면이 30~72 에서 평평해 경계가 아닌 48 을 골랐다.
_DECAY_HL: float | None = 48.0


def _wls(X: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray | None:
    """감쇠가중 릿지 해. _DECAY_HL 이 None 이면 균등가중과 완전히 동일하다."""
    n, k = X.shape
    if _DECAY_HL:
        w = 0.5 ** ((n - 1 - np.arange(n)) / float(_DECAY_HL))
        # 릿지를 유효표본에 비례시켜 반감기를 바꿔도 정규화 강도가 유지되게 한다.
        ridge = ridge * float(w.sum()) / n
        Xw = X * w[:, None]
        A, bb = Xw.T @ X, Xw.T @ y
    else:
        A, bb = X.T @ X, X.T @ y
    A = A.copy()
    A.flat[:: k + 1] += ridge
    try:
        return np.linalg.solve(A, bb)
    except np.linalg.LinAlgError:
        return None


def sar(d: np.ndarray, mons: np.ndarray, tgt: int,
        xz: np.ndarray | None = None, z_now: np.ndarray | None = None) -> float:
    """계절더미 + AR(1) 릿지 회귀.

    xz/z_now 는 추가 설명변수(현재는 명절 노출도 2열, holidays.py).
    계절더미가 평균 계절성을, 추가열이 그 해의 명절 위치 편차를 맡는다.
    """
    n = len(d)
    if n < 36:
        return snaive(d, mons, tgt)
    y = d[1:]
    lag = d[:-1]
    m = mons[1:]
    Z = None if xz is None else np.asarray(xz, float)[1:]
    if Z is not None and (Z.shape[0] != n - 1 or z_now is None
                          or not np.all(np.isfinite(Z))):
        Z, z_now = None, None
    k = 0 if Z is None else Z.shape[1]
    D = np.zeros((n - 1, 13 + k))
    D[np.arange(n - 1), m - 1] = 1.0
    D[:, 12] = lag
    if k:
        D[:, 13:] = Z
    b = _wls(D, y, _RIDGE)
    if b is None:
        return snaive(d, mons, tgt)
    out = float(b[tgt - 1] + b[12] * d[-1])
    if k:
        out += float(np.asarray(z_now, float) @ b[13:])
    return out


def snaive(d: np.ndarray, mons: np.ndarray, tgt: int) -> float:
    if len(d) < 12:
        return 0.0
    hits = np.where(mons == tgt)[0]
    return float(d[hits[-1]]) if len(hits) else 0.0


def rw(d, mons, tgt) -> float:
    return 0.0


def ar_persist(d: np.ndarray, mons: np.ndarray, tgt: int) -> float:
    n = len(d)
    if n < 24:
        return float(d[-6:].mean()) if n else 0.0
    y, x = d[1:], d[:-1]
    X = np.column_stack([np.ones(n - 1), x])
    try:
        b = np.linalg.solve(X.T @ X + 1e-6 * np.eye(2), X.T @ y)
    except np.linalg.LinAlgError:
        return float(d[-6:].mean())
    return float(b[0] + b[1] * d[-1])


def event(d: np.ndarray, mons: np.ndarray, tgt: int,
          shock: float | None = None,
          drop: np.ndarray | None = None,
          xz: np.ndarray | None = None,
          z_now: np.ndarray | None = None) -> float:
    """공공요금 고시가 알려져 있으면 그 값을 그대로 쓴다.

    고시가 없는 달의 폴백은 12개월 중앙값이 아니라 **계절 SAR**.
    전기가스수도는 7월 -5~-12% / 9월 +5~+9% 의 하계요금 패턴이 매년
    반복되는데, 중앙값 폴백(~0)은 이걸 통째로 놓친다. 실측 성질
    기여오차 3위(0.097%p)가 대부분 여기서 나왔다.

    drop: 이벤트로 설명되는 과거 월 마스크(d 와 같은 길이). 일회성
    쇼크(예: 2025-08 통신비 지원)를 계절더미 적합에서 제외해 해당 월의
    더미 오염을 막는다.
    """
    if shock is not None:
        return float(shock)
    if drop is not None and len(drop) == len(d) and bool(np.any(drop)):
        keep = ~drop
        zz = None if xz is None else np.asarray(xz, float)[keep]
        return sar(d[keep], mons[keep], tgt, zz, z_now)
    return sar(d, mons, tgt, xz, z_now)


#: False 면 대칭(석유류) 브리지를 단일절편으로 적합. True = 2026-09-29 이전 동작.
OIL_SEASONAL = False


def bridge(d: np.ndarray, mons: np.ndarray, tgt: int,
           xk: np.ndarray, x_now: float, asym: bool = False,
           xz: np.ndarray | None = None,
           z_now: np.ndarray | None = None) -> float:
    """드라이버 커널 회귀.

    xk  : 과거 각 월의 커널 로그차분(%), d 와 같은 길이.
          드라이버가 없는 달은 NaN 이어야 한다 (0 으로 채우지 말 것).
    x_now : 당월 커널 로그차분(%). 확보된 조사 회차만큼 이미 축소됨.
    """
    if not asym and not OIL_SEASONAL:
        # 석유류(유일한 대칭 브리지)는 월 더미 12개 대신 절편 1개 (2026-09-30).
        # 유가 전월비에 계절성은 없는데 더미가 감쇠가중 표본의 잡음을 흡수해
        # 2026-09 는 9월 더미가 커널(-0.29)을 -0.09 로 깎았다. 단일절편이면
        # 전가계수 0.98. 헤드라인 MAE 0.1833->0.1821 / 2023~ 0.1199->0.1150 /
        # 2024-01~2026-07 0.1072->0.1044 (DM p=0.18~0.41, 세 구간 개선).
        mons = np.ones_like(np.asarray(mons))
        tgt = 1
    n = len(d)
    XK = np.asarray(xk, float)
    if XK.ndim == 1:
        XK = XK[:, None]
    x_now_v = np.atleast_1d(np.asarray(x_now, float))
    if XK.shape[0] != n or XK.shape[1] != len(x_now_v):
        return sar(d, mons, tgt, xz, z_now)
    # 드라이버 부재 월을 0으로 채워 회귀하면 커널 계수가 0쪽으로
    # 끌려간다. 실측에서 72/138개월이 가짜 0이 되어 농산물 계수가
    # 3배 축소됐던 실제 버그다. 실측 커버리지 달만 적합한다
    # (models.py 실운용 경로와 동일).
    ok = np.isfinite(XK).all(axis=1) & np.isfinite(d)
    if n < 36 or int(ok.sum()) < 36:
        return sar(d, mons, tgt, xz, z_now)
    dd, xx, mm = d[ok], XK[ok], mons[ok]
    Z = None if xz is None else np.asarray(xz, float)[ok]
    if Z is not None and (z_now is None or not np.all(np.isfinite(Z))):
        Z, z_now = None, None
    kz = 0 if Z is None else Z.shape[1]
    kd = xx.shape[1]                      # 드라이버 열 수 (채소·과실 분리 시 2 이상)
    m = len(dd)
    ncol = 12 + kd * (2 if asym else 1) + kz
    X = np.zeros((m, ncol))
    X[np.arange(m), mm - 1] = 1.0
    if asym:
        X[:, 12:12 + kd] = np.maximum(xx, 0.0)
        X[:, 12 + kd:12 + 2 * kd] = np.minimum(xx, 0.0)
    else:
        X[:, 12:12 + kd] = xx
    kx = 12 + kd * (2 if asym else 1)
    if kz:
        X[:, kx:] = Z
    b = _wls(X, dd, _RIDGE)
    if b is None:
        return sar(d, mons, tgt)
    v = b[tgt - 1]
    if asym:
        v += float(np.maximum(x_now_v, 0.0) @ b[12:12 + kd]
                   + np.minimum(x_now_v, 0.0) @ b[12 + kd:12 + 2 * kd])
    else:
        v += float(x_now_v @ b[12:12 + kd])
    if kz:
        v += float(np.asarray(z_now, float) @ b[kx:])
    return float(v)


def bic_halflife(d: np.ndarray, kernels: dict[float, np.ndarray]) -> float:
    """반감기 후보별 BIC 비교. kernels[hl] 은 d 와 같은 길이의 로그차분.

    드라이버 부재 월(NaN)은 제외하고 적합한다. 예전에는 NaN 이 0으로
    들어와 std=0 처리로 후보가 전부 탈락, 기본값 6에 고정됐다.
    유효 관측 24개월 미만이면 후보에서 제외한다.
    """
    best, best_bic = 6.0, np.inf
    n = len(d)
    for hl, xk in kernels.items():
        if len(xk) != n:
            continue
        ok = np.isfinite(xk) & np.isfinite(d)
        if int(ok.sum()) < 24:
            continue
        xx, dd = xk[ok], d[ok]
        if np.allclose(xx.std(), 0):
            continue
        X = np.column_stack([np.ones(len(xx)), xx])
        try:
            b = np.linalg.solve(X.T @ X + 1e-8 * np.eye(2), X.T @ dd)
        except np.linalg.LinAlgError:
            continue
        r = dd - X @ b
        m = len(dd)
        s2 = max(float(r @ r) / m, 1e-12)
        bic = m * np.log(s2) + 2 * np.log(m)
        if np.isfinite(bic) and bic < best_bic:
            best_bic, best = bic, float(hl)
    return best


DISPATCH = {"rw": rw, "snaive": snaive, "sar": sar, "ar_persist": ar_persist}

#: 브리지별 릿지 강도 (2026-10-08). 없으면 _RIDGE(0.5).
#: 과실·KAMIS 브리지(곡물·기타농산물·축산·수산)는 비대칭 계수 2~4개 + 월더미 12개를
#: 짧은 드라이버 이력으로 맞춰 계수가 흔들린다. 릿지 2 로 성질 기여오차 MAE
#: (2020-22 / 2023~ / 2024~, D=25):
#:   과실   0.0498/0.0386/0.0383 -> 0.0461/0.0368/0.0372  (D=15 도 세 구간 개선)
#:   축산물 0.0345/0.0179/0.0164 -> 0.0326/0.0176/0.0156
#: 채소는 D=15 에서 나빠져 제외. 헤드라인은 ±0.001 이내(불변).
BRIDGE_RIDGE = {"bridge_fruit": 2.0, "bridge_agri": 2.0}


def call(key: str, d: np.ndarray, mons: np.ndarray, tgt: int,
         extra: dict | None = None) -> float:
    extra = extra or {}
    xz, z_now = extra.get("xz"), extra.get("z_now")
    if key in BRIDGE_RIDGE:
        global _RIDGE
        old = _RIDGE
        _RIDGE = BRIDGE_RIDGE[key]
        try:
            return call("_" + key, d, mons, tgt, extra)
        finally:
            _RIDGE = old
    if key.startswith("_bridge_"):
        key = key[1:]
    if key.startswith("bridge_"):
        xk = extra.get("xk")
        if xk is None:                      # 드라이버 캐시가 없으면 계절 SAR
            v = sar(d, mons, tgt, xz, z_now)
        else:
            # 비대칭(상승/하락 계수 분리)은 농산물 계열에만 쓴다. 산지가격이
            # 오를 때와 내릴 때 소매 전가가 다르다는 것이 원 모형의 가정.
            v = bridge(d, mons, tgt, xk, extra.get("x_now", 0.0),
                       asym=(key != "bridge_oil"), xz=xz, z_now=z_now)
    elif key == "event":
        v = event(d, mons, tgt, extra.get("shock"), extra.get("drop"),
                  xz=xz, z_now=z_now)
    elif key == "sar":
        v = sar(d, mons, tgt, xz, z_now)
    else:
        v = DISPATCH.get(key, sar)(d, mons, tgt)
    if not np.isfinite(v):
        return 0.0
    return float(np.clip(v, -30.0, 30.0))
