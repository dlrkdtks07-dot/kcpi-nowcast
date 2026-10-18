"""모형 zoo — RandomForest / LightGBM / CatBoost / Transformer + 벤치마크.

모든 모형은 동일한 인터페이스를 따른다.

    m = Model(); m.fit(X, y); yhat = m.predict(Xnew)

트리계열 3종은 품목군마다 독립 학습한다(논문과 동일).
Transformer 는 월별 표본이 짧아(2015~ 기준 140개월) 품목군마다 따로
학습하면 확실히 과적합한다. 그래서 **모든 품목군을 함께 학습하는
pooled panel** 방식으로 쓴다: 품목군 임베딩 + 최근 L개월 시퀀스를 입력해
한 모형이 전 품목군을 예측한다. 표본이 30배로 늘어 학습이 가능해진다.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

warnings.filterwarnings("ignore", category=UserWarning)


# ------------------------------------------------------------------ 공통
class BaseModel:
    name = "base"

    def fit(self, X: pd.DataFrame, y: pd.Series):  # pragma: no cover
        raise NotImplementedError

    def predict(self, X: pd.DataFrame) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    @staticmethod
    def _clean(X, y=None):
        if y is None:
            return X.astype(float).fillna(0.0).to_numpy()
        d = pd.concat([X, y.rename("__y__")], axis=1).dropna(subset=["__y__"])
        d = d.dropna(axis=0, how="any")
        return d[X.columns].to_numpy(float), d["__y__"].to_numpy(float)


# ------------------------------------------------------------------ 벤치마크
class RandomWalk(BaseModel):
    """RW: 직전 관측 상승률을 그대로 예측 (논문 벤치마크)."""
    name = "RW"

    def fit(self, X, y):
        self._last = float(y.dropna().iloc[-1]) if y.dropna().size else 0.0
        return self

    def predict(self, X):
        return np.full(len(X), self._last)


class AR(BaseModel):
    """AR(p): 자기회귀 벤치마크. X 에서 자기 시차만 골라 OLS."""
    name = "AR"

    def __init__(self, own_prefix: str, p: int = 3):
        self.own_prefix, self.p = own_prefix, p

    def fit(self, X, y):
        cols = [c for c in X.columns
                if c.startswith(self.own_prefix)
                and int(c.rsplit("__L", 1)[1]) <= self.p]
        self.cols = cols or list(X.columns[:self.p])
        A, b = self._clean(X[self.cols], y)
        A = np.column_stack([np.ones(len(A)), A])
        self.beta, *_ = np.linalg.lstsq(A, b, rcond=None)
        return self

    def predict(self, X):
        A = self._clean(X[self.cols])
        A = np.column_stack([np.ones(len(A)), A])
        return A @ self.beta


# ------------------------------------------------------------------ 트리계열
class RF(BaseModel):
    name = "RF"

    def __init__(self, n_estimators=300, random_state=0, **kw):
        self.kw = dict(n_estimators=n_estimators, random_state=random_state,
                       n_jobs=-1, min_samples_leaf=2, max_features="sqrt", **kw)

    def fit(self, X, y):
        A, b = self._clean(X, y)
        self.m = RandomForestRegressor(**self.kw).fit(A, b)
        return self

    def predict(self, X):
        return self.m.predict(self._clean(X))


class LGBM(BaseModel):
    name = "LGBM"

    def __init__(self, **kw):
        self.kw = dict(n_estimators=400, learning_rate=0.05, num_leaves=15,
                       min_child_samples=5, subsample=0.8, subsample_freq=1,
                       colsample_bytree=0.7, reg_lambda=1.0, verbose=-1,
                       random_state=0, **kw)

    def fit(self, X, y):
        import lightgbm as lgb
        A, b = self._clean(X, y)
        self.m = lgb.LGBMRegressor(**self.kw).fit(A, b)
        return self

    def predict(self, X):
        return self.m.predict(self._clean(X))


class CatBoost(BaseModel):
    name = "CatBoost"

    def __init__(self, **kw):
        self.kw = dict(iterations=300, learning_rate=0.05, depth=4,
                       l2_leaf_reg=6.0, loss_function="RMSE",
                       random_seed=0, verbose=False, allow_writing_files=False,
                       **kw)

    def fit(self, X, y):
        from catboost import CatBoostRegressor
        A, b = self._clean(X, y)
        self.m = CatBoostRegressor(**self.kw).fit(A, b)
        return self

    def predict(self, X):
        return self.m.predict(self._clean(X))


# ------------------------------------------------------------------ 앙상블
class Ensemble(BaseModel):
    """단순평균 또는 가중평균 결합."""
    name = "Ensemble"

    def __init__(self, models: list[BaseModel], weights=None):
        self.models, self.weights = models, weights

    def fit(self, X, y):
        for m in self.models:
            m.fit(X, y)
        return self

    def predict(self, X):
        P = np.column_stack([m.predict(X) for m in self.models])
        w = np.ones(P.shape[1]) / P.shape[1] if self.weights is None \
            else np.asarray(self.weights, float)
        return P @ (w / w.sum())


# ------------------------------------------------------------------ Transformer
class PanelTransformer:
    """품목군 pooled 시퀀스 트랜스포머.

    입력  : 각 (품목군 g, 시점 t) 에 대해 과거 L개월 특징 시퀀스
    출력  : π_{g,t}
    구조  : 선형 임베딩 + 학습형 위치인코딩 + 품목군 임베딩
            + TransformerEncoder(2층, 4헤드) + 평균풀링 + 선형 헤드

    표본이 짧으므로 기본값을 작게 잡고(d_model=32) dropout·early stopping
    으로 과적합을 억제한다. 그래도 표본 대비 파라미터가 많다는 점은
    보고서에 한계로 명시한다.
    """

    name = "Transformer"

    def __init__(self, seq_len: int = 12, d_model: int = 32, nhead: int = 4,
                 layers: int = 2, dropout: float = 0.2, epochs: int = 300,
                 lr: float = 1e-3, patience: int = 30, seed: int = 0,
                 device: str | None = None):
        self.seq_len, self.d_model, self.nhead = seq_len, d_model, nhead
        self.layers, self.dropout = layers, dropout
        self.epochs, self.lr, self.patience, self.seed = epochs, lr, patience, seed
        self.device = device

    # -- 시퀀스 텐서 만들기 -------------------------------------------------
    def _tensors(self, X: pd.DataFrame, Y: pd.DataFrame, groups: list[str],
                 feat: dict[str, list[str]], fit: bool):
        import torch
        L = self.seq_len
        xs, gs, ys, keys = [], [], [], []
        for gi, g in enumerate(groups):
            cols = feat[g]
            F = X[cols].astype(float)
            F = (F - self.mu_[g]) / self.sd_[g] if not fit else F
            if fit:
                self.mu_[g] = X[cols].mean()
                self.sd_[g] = X[cols].std().replace(0, 1.0)
                F = (X[cols].astype(float) - self.mu_[g]) / self.sd_[g]
            F = F.fillna(0.0)
            arr = F.to_numpy(np.float32)
            n = len(F)
            for t in range(L - 1, n):
                yv = Y[g].iloc[t] if Y is not None else np.nan
                if fit and not np.isfinite(yv):
                    continue
                xs.append(arr[t - L + 1:t + 1])
                gs.append(gi)
                ys.append(np.float32(yv if np.isfinite(yv) else 0.0))
                keys.append((g, F.index[t]))
        if not xs:
            return None
        return (torch.tensor(np.stack(xs)), torch.tensor(np.array(gs)),
                torch.tensor(np.array(ys)), keys)

    def _pad(self, X, feat, groups):
        self.n_feat_ = max(len(feat[g]) for g in groups)
        for g in groups:                       # 품목군마다 변수 수가 다르므로 패딩
            miss = self.n_feat_ - len(feat[g])
            if miss:
                feat[g] = feat[g] + [feat[g][i % len(feat[g])] for i in range(miss)]
        return feat

    def fit(self, X: pd.DataFrame, Y: pd.DataFrame, feat: dict[str, list[str]]):
        import torch
        from torch import nn
        torch.manual_seed(self.seed)
        self.groups_ = list(Y.columns)
        self.mu_, self.sd_ = {}, {}
        self.feat_ = self._pad(X, {g: list(feat[g]) for g in self.groups_},
                               self.groups_)
        pack = self._tensors(X, Y, self.groups_, self.feat_, fit=True)
        if pack is None:
            raise RuntimeError("학습 시퀀스를 만들 수 없다 (표본 부족)")
        xb, gb, yb, _ = pack
        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dev_ = dev

        d = self.d_model
        self.net_ = _TxNet(self.n_feat_, len(self.groups_), d, self.nhead,
                           self.layers, self.dropout, self.seq_len).to(dev)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr,
                                weight_decay=1e-2)
        xb, gb, yb = xb.to(dev), gb.to(dev), yb.to(dev)
        n = len(yb)
        cut = max(int(n * 0.85), n - 60)
        idx = torch.arange(n, device=dev)
        tr, va = idx[:cut], idx[cut:]
        lossf = nn.HuberLoss(delta=1.0)
        best, best_state, bad = np.inf, None, 0
        for ep in range(self.epochs):
            self.net_.train()
            opt.zero_grad()
            loss = lossf(self.net_(xb[tr], gb[tr]), yb[tr])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
            opt.step()
            if len(va) == 0:
                continue
            self.net_.eval()
            with torch.no_grad():
                vl = float(lossf(self.net_(xb[va], gb[va]), yb[va]))
            if vl < best - 1e-6:
                best, bad = vl, 0
                best_state = {k: v.detach().clone()
                              for k, v in self.net_.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state:
            self.net_.load_state_dict(best_state)
        return self

    def predict_panel(self, X: pd.DataFrame, index) -> pd.DataFrame:
        """주어진 시점들에 대한 품목군별 예측을 DataFrame 으로 반환."""
        import torch
        pack = self._tensors(X, None, self.groups_, self.feat_, fit=False)
        if pack is None:
            return pd.DataFrame(index=index, columns=self.groups_, dtype=float)
        xb, gb, _, keys = pack
        self.net_.eval()
        with torch.no_grad():
            p = self.net_(xb.to(self.dev_), gb.to(self.dev_)).cpu().numpy()
        out = pd.DataFrame(index=X.index, columns=self.groups_, dtype=float)
        for (g, t), v in zip(keys, p):
            out.at[t, g] = float(v)
        return out.reindex(index)


def _tx_net_cls():
    from torch import nn
    import torch

    class TxNet(nn.Module):
        def __init__(self, n_feat, n_groups, d, nhead, layers, dropout, seq_len):
            super().__init__()
            self.inp = nn.Linear(n_feat, d)
            self.pos = nn.Parameter(torch.zeros(1, seq_len, d))
            self.gemb = nn.Embedding(n_groups, d)
            enc = nn.TransformerEncoderLayer(d, nhead, dim_feedforward=4 * d,
                                             dropout=dropout, batch_first=True,
                                             norm_first=True)
            self.enc = nn.TransformerEncoder(enc, layers)
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(dropout),
                                      nn.Linear(d, 1))

        def forward(self, x, g):
            h = self.inp(x) + self.pos + self.gemb(g).unsqueeze(1)
            h = self.enc(h)
            return self.head(h.mean(dim=1)).squeeze(-1)

    return TxNet


class _TxNetProxy:
    def __call__(self, *a, **kw):
        return _tx_net_cls()(*a, **kw)


_TxNet = _TxNetProxy()


TREE_MODELS = {"RF": RF, "LGBM": LGBM, "CatBoost": CatBoost}
