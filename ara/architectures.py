"""Alternative model architectures, selected with `--model`.

Each one is measured against the gradient-boosted control (`hgb`, the v8
model) on identical data by .github/workflows/ara-experiments.yml, with a
paired daily-IC test. A candidate replaces the default only on a measured win
(docs/ARCHITECTURES.md has the rule and the results).

    hgb        HistGradientBoosting regression, 3 seeds (control; lives in model.py)
    lgbm_rank  LightGBM LambdaRank on per-day query groups. Optimises the ranking
               itself rather than squared error. NDCG is top-heavy, so two rankers
               are trained (winners up, losers up) and their scores subtracted,
               which treats the long and short tails symmetrically.
    ridge      Linear model on per-day rank-gauss features. Strong, cheap baseline
               for weak signals; if trees cannot beat it, they are fitting noise.
    mlp        Neural net (2 hidden layers, SiLU, dropout, AdamW, 5-seed ensemble)
               on per-day rank-gauss features, trained in torch, served in numpy.
    blend      hgb + mlp + ridge, each scaled to unit prediction sd, averaged.
               Different model classes make different mistakes.

The cross-sectional models (ridge, mlp) see each feature as its within-day
rank mapped through the inverse normal CDF, and learn a per-day standardised
target. That makes inputs and outputs scale-free across volatility regimes,
which neural nets need and trees do not.

Every model's `predict` takes the feature frame (with `date`), because the
per-day normalisation needs the whole day's cross-section. Trained models
hold only numpy arrays (plus LightGBM boosters), so scoring needs no torch.
"""

from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

MODELS = ("hgb", "lgbm_rank", "ridge", "mlp", "blend")


# --------------------------------------------------------------------------
# Shared preprocessing
# --------------------------------------------------------------------------


def xs_gauss(data: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Per-day rank-gauss of every feature column, float32 [n, len(cols)].

    A column that is constant within a day (calendar features) maps to 0.
    """
    from scipy.special import ndtri

    day = data["date"]
    r = data[cols].groupby(day).rank(method="average")
    n = day.groupby(day).transform("size").to_numpy(np.float64)[:, None]
    pct = (r.to_numpy(np.float64) - 0.5) / n
    return ndtri(pct).astype(np.float32)


def xs_target(data: pd.DataFrame) -> np.ndarray:
    """The training target as a per-day z-score, clipped at 4 sigma.

    A rank-gauss target is already per-day N(0,1) and passes through unchanged
    (up to the clip).
    """
    day = data["date"]
    y = data["target"].astype(np.float64)
    g = y.groupby(day)
    z = (y - g.transform("mean")) / g.transform("std").replace(0.0, np.nan)
    return z.fillna(0.0).clip(-4.0, 4.0).to_numpy(np.float64)


def _day_codes(data: pd.DataFrame) -> np.ndarray:
    return pd.factorize(data["date"])[0]


# --------------------------------------------------------------------------
# HistGradientBoosting (the v8 control), reusable as a blend component
# --------------------------------------------------------------------------


def fit_hgb(X: np.ndarray, y: np.ndarray, seed: int, max_iter: int, n_seeds: int) -> list:
    from sklearn.ensemble import HistGradientBoostingRegressor

    models = []
    for i in range(n_seeds):
        m = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=max_iter,
            learning_rate=0.03,
            max_leaf_nodes=15,
            min_samples_leaf=200,
            l2_regularization=1.0,
            max_features=0.7,
            early_stopping=False,  # sklearn's split is random, which leaks across time
            random_state=seed + i,
        )
        m.fit(X, y)
        models.append(m)
    return models


class HGB:
    """The control, wrapped for use inside a blend."""

    kind = "hgb"

    def __init__(self, seed=0, max_iter=400, n_seeds=3):
        self.seed, self.max_iter, self.n_seeds = seed, max_iter, n_seeds

    def fit(self, data, cols):
        X = data[cols].to_numpy(np.float32)
        self.models = fit_hgb(X, xs_target(data), self.seed, self.max_iter, self.n_seeds)
        return self

    def predict(self, data, cols):
        X = data[cols].to_numpy(np.float32)
        return np.mean([m.predict(X) for m in self.models], axis=0)


# --------------------------------------------------------------------------
# LightGBM LambdaRank
# --------------------------------------------------------------------------


class LGBMRank:
    kind = "lgbm_rank"
    LEVELS = 20  # relevance grades per day (per-day quantile of the residual)

    def __init__(self, seed=0, max_iter=400, n_seeds=3):
        self.seed, self.max_iter, self.n_seeds = seed, max_iter, n_seeds

    def _params(self, seed):
        return {
            "objective": "lambdarank",
            "label_gain": list(range(self.LEVELS)),  # linear gain: every grade matters
            "lambdarank_truncation_level": 1000,  # all pairs in the day, not just the top
            "learning_rate": 0.03,
            "num_leaves": 15,
            "min_data_in_leaf": 200,
            "lambda_l2": 1.0,
            "feature_fraction": 0.7,
            "seed": seed,
            "deterministic": True,
            "verbose": -1,
        }

    def fit(self, data, cols):
        import lightgbm as lgb

        X = data[cols].to_numpy(np.float32)
        codes = _day_codes(data)
        if np.any(np.diff(codes) < 0):
            raise ValueError("lgbm_rank needs rows grouped by date (make_dataset sorts them)")
        group = np.bincount(codes)
        y = data["target"]
        pct = y.groupby(data["date"]).rank(method="first", pct=True).to_numpy()
        up = np.minimum((pct * self.LEVELS).astype(int), self.LEVELS - 1)
        self.up, self.down = [], []
        for i in range(self.n_seeds):
            for labels, store in ((up, self.up), (self.LEVELS - 1 - up, self.down)):
                ds = lgb.Dataset(X, label=labels, group=group, free_raw_data=True)
                store.append(
                    lgb.train(self._params(self.seed + i), ds, num_boost_round=self.max_iter)
                )
        return self

    def predict(self, data, cols):
        X = data[cols].to_numpy(np.float32)
        u = np.mean([b.predict(X) for b in self.up], axis=0)
        d = np.mean([b.predict(X) for b in self.down], axis=0)
        return u - d


# --------------------------------------------------------------------------
# Ridge on cross-sectional ranks
# --------------------------------------------------------------------------


class Ridge:
    kind = "ridge"

    def __init__(self, alpha_per_row: float = 0.05, **_):
        self.alpha_per_row = alpha_per_row

    def fit(self, data, cols):
        X = xs_gauss(data, cols).astype(np.float64)
        y = xs_target(data)
        n, d = X.shape
        mu = X.mean(axis=0)
        Xc = X - mu
        A = Xc.T @ Xc + self.alpha_per_row * n * np.eye(d)
        self.w = np.linalg.solve(A, Xc.T @ (y - y.mean()))
        self.b = float(y.mean() - mu @ self.w)
        return self

    def predict(self, data, cols):
        return xs_gauss(data, cols).astype(np.float64) @ self.w + self.b


# --------------------------------------------------------------------------
# MLP: torch to train, numpy to serve
# --------------------------------------------------------------------------


def _silu(h):
    return h / (1.0 + np.exp(-h))


class MLP:
    kind = "mlp"

    def __init__(
        self,
        seed=0,
        n_nets=5,
        hidden=(128, 64),
        epochs=6,
        batch=4096,
        lr=2e-3,
        weight_decay=1e-4,
        dropout=0.1,
        **_,
    ):
        self.seed, self.n_nets, self.hidden = seed, n_nets, tuple(hidden)
        self.epochs, self.batch, self.lr = epochs, batch, lr
        self.weight_decay, self.dropout = weight_decay, dropout

    def fit(self, data, cols):
        import torch
        from torch import nn

        torch.set_num_threads(max(1, os.cpu_count() or 1))
        X = torch.from_numpy(xs_gauss(data, cols))
        y = torch.from_numpy(xs_target(data).astype(np.float32))
        n, d = X.shape
        steps = self.epochs * max(1, (n + self.batch - 1) // self.batch)
        self.layers = []  # per net: [(W [out,in], b [out]), ...] as float32 numpy
        for k in range(self.n_nets):
            torch.manual_seed(self.seed + k)
            mods, width = [], d
            for h in self.hidden:
                mods += [nn.Linear(width, h), nn.SiLU(), nn.Dropout(self.dropout)]
                width = h
            mods.append(nn.Linear(width, 1))
            net = nn.Sequential(*mods)
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps)
            net.train()
            for _ in range(self.epochs):
                perm = torch.randperm(n)
                for i in range(0, n, self.batch):
                    idx = perm[i : i + self.batch]
                    loss = nn.functional.mse_loss(net(X[idx]).squeeze(1), y[idx])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    sched.step()
            lin = [m for m in net if isinstance(m, nn.Linear)]
            self.layers.append(
                [(m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy()) for m in lin]
            )
        return self

    def predict(self, data, cols):
        X = xs_gauss(data, cols)
        outs = []
        for layers in self.layers:
            h = X
            for j, (W, b) in enumerate(layers):
                h = h @ W.T + b
                if j < len(layers) - 1:
                    h = _silu(h)
            outs.append(h[:, 0])
        return np.mean(outs, axis=0).astype(np.float64)


# --------------------------------------------------------------------------
# Blend of model classes
# --------------------------------------------------------------------------


class Blend:
    kind = "blend"

    def __init__(self, seed=0, max_iter=400, n_seeds=3):
        self.parts = [
            HGB(seed=seed, max_iter=max_iter, n_seeds=n_seeds),
            MLP(seed=seed),
            Ridge(),
        ]

    def fit(self, data, cols):
        self.scales = []
        for p in self.parts:
            t0 = time.time()
            p.fit(data, cols)
            sd = float(np.std(p.predict(data, cols)))
            self.scales.append(sd if sd > 0 else 1.0)
            print(f"    blend part {p.kind}: {time.time() - t0:.1f}s, train pred sd {sd:.3g}")
        return self

    def predict(self, data, cols):
        return np.mean([p.predict(data, cols) / s for p, s in zip(self.parts, self.scales)], axis=0)


_REGISTRY = {"lgbm_rank": LGBMRank, "ridge": Ridge, "mlp": MLP, "blend": Blend}


def build(kind: str, seed: int = 0, max_iter: int = 400, n_seeds: int = 3):
    if kind not in _REGISTRY:
        raise ValueError(f"unknown model {kind!r}; choose from {MODELS}")
    return _REGISTRY[kind](seed=seed, max_iter=max_iter, n_seeds=n_seeds)
