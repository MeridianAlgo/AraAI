"""Ara.AI v8 — cross-sectional gradient-boosted stock model.

Candidate upgrades are built in behind switches, each measurable against v8
on identical data by .github/workflows/ara-experiments.yml:

* `--model`  the architecture: hgb (v8), lgbm_rank, ridge, mlp, blend
             (ara/architectures.py, docs/ARCHITECTURES.md)

* `--universe v9`  399 names instead of 99
* `--features v9`  + market regime, rolling beta, idiosyncratic returns
* `--target rank`  per-day rank-gauss residual instead of the winsorized one

None of them beat v8 like for like in the 2026-12 run (docs/V9_EXPERIMENTS.md),
so the defaults stay v8. The shipped model also exports to ONNX as plain tensor
ops (ara/onnx_export.py) and runs on a Snapdragon Hexagon NPU (ara/npu.py).

What changed from v7 and why
----------------------------
v7 was a 433K-parameter transformer (GQA + MoE + RoPE) trained to predict each
symbol's *absolute* next-day return. Honest out-of-sample result: 50.23%
direction accuracy against a 51.44% always-up baseline, with return MAE sitting
exactly on the zero-prediction floor. It learned nothing, in 7 minutes of CPU
per run, 24 runs a day.

Two things were wrong, and neither was the model size:

1. **The target.** Most of a stock's next-day return is the market's next-day
   return, which daily OHLCV cannot predict. v8 predicts the *cross-sectional
   residual* — return minus the universe mean that day — so the model spends
   its capacity on the part that is actually forecastable, and the tradable
   output is a dollar-neutral long/short ranking.
2. **The model class.** ~40 weak, noisy tabular features is the exact regime
   where gradient-boosted trees dominate deep nets. `HistGradientBoosting`
   trains on the full panel in seconds on two CI cores, with no torch, no
   accelerate, and no GPU.

The metric changed too. Direction accuracy on raw returns is dominated by
market drift (that is why always-up "wins"), so it measures almost nothing.
v8 reports **daily rank IC** and **long/short decile spread**, which are the
standard cross-sectional measures and cannot be gamed by drift.
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import universe as U
from .features import build_features, feature_cols

MODEL_VERSION = "8.1.0"
ARCHITECTURE_NAME = "AraAI-v8-CrossSectional"

TARGETS = ("resid", "rank")
# Defaults are the v8 recipe: the v9 candidates did not beat it like for
# like (docs/V9_EXPERIMENTS.md). Change a default only on a measured win.
DEFAULT_TARGET = "resid"
DEFAULT_FEATURES = "v8"
DEFAULT_UNIVERSE = "v8"
# Architecture (ara/architectures.py). "hgb" is the v8 booster; the others are
# candidates measured against it in ara-experiments.yml.
DEFAULT_MODEL = "hgb"

# A day needs enough names for a cross-sectional rank to mean anything.
MIN_UNIVERSE = 10
# Winsorize the target at +/- N per-day sigma. Daily equity returns are fat
# tailed; without this a handful of earnings gaps drive the whole fit.
WINSOR_SIGMA = 4.0
# Boosters averaged per fit. 3 kills most of the seed lottery; more barely moves
# IC and multiplies CI time.
N_SEEDS = 3


@dataclass
class TrainResult:
    # HistGradientBoostingRegressor instances. sklearn/scipy are imported
    # lazily so scoring with the ONNX model (ara.npu) needs neither.
    models: list
    features: list[str]
    n_train: int
    train_seconds: float
    meta: dict = field(default_factory=dict)


def load_panel(
    db_file: str | Path, asset_type: str = "stock", universe: str | None = None
) -> pd.DataFrame:
    """Read daily bars straight out of the training DB.

    `universe` ("v8"/"v9") restricts to that symbol list, so a DB fetched for
    the big universe can still reproduce a small-universe run exactly.
    """
    with sqlite3.connect(str(db_file)) as conn:
        df = pd.read_sql_query(
            "SELECT symbol, date, open, high, low, close, volume FROM market_data "
            "WHERE asset_type = ? AND interval = '1d' ORDER BY symbol, date",
            conn,
            params=(asset_type,),
        )
    if universe is not None:
        df = df[df["symbol"].isin(U.get(universe))].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"no {asset_type} 1d rows in {db_file}")
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df


def make_dataset(
    df: pd.DataFrame, target: str = DEFAULT_TARGET, feature_set: str = DEFAULT_FEATURES
) -> pd.DataFrame:
    """Features + cross-sectional residual target, cleaned and date-sorted.

    target="resid": the residual return winsorized at 4 per-day sigma (v8).
    target="rank":  the residual's within-day rank mapped through the inverse
                    normal CDF. Each day contributes the same N(0,1)-shaped
                    target whatever its volatility, so one crash day cannot
                    dominate the squared-error fit, and the loss lines up with
                    the rank IC the model is judged on.
    Scoring always uses the raw residual (from `fwd_ret`), whatever the target.
    """
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}; choose from {TARGETS}")
    f = build_features(df, feature_set=feature_set)
    cols = feature_cols(f)
    f = f[np.isfinite(f["fwd_ret"]) & f[cols].notna().all(axis=1)]

    # Drop thin days before demeaning — a 3-name "universe" mean is noise.
    counts = f.groupby("date")["symbol"].transform("size")
    f = f[counts >= MIN_UNIVERSE].copy()

    grp = f.groupby("date")["fwd_ret"]
    resid = f["fwd_ret"] - grp.transform("mean")
    sd = grp.transform("std")
    if target == "resid":
        f["target"] = resid.clip(-WINSOR_SIGMA * sd, WINSOR_SIGMA * sd)
    else:
        from scipy.special import ndtri

        n = grp.transform("size")
        pct = (resid.groupby(f["date"]).rank(method="average") - 0.5) / n
        f["target"] = ndtri(pct.to_numpy())
    out = f.sort_values("date", kind="stable").reset_index(drop=True)
    out.attrs["target_kind"] = target
    out.attrs["feature_set"] = feature_set
    # Typical cross-sectional residual sd: maps rank-gauss scores back to
    # return units at predict time.
    out.attrs["resid_sd"] = float(sd.groupby(f["date"]).first().median())
    return out


def make_inference_frame(df: pd.DataFrame, feature_set: str = DEFAULT_FEATURES) -> pd.DataFrame:
    """Features for scoring, INCLUDING the latest bar.

    make_dataset() needs a known next-day return, so it always drops the most
    recent day — the one you actually want to rank. (v8's `predict` used it and
    so printed the previous session's ranking.) This keeps every row whose
    features are complete, on days with a usable cross-section.
    """
    f = build_features(df, feature_set=feature_set)
    cols = feature_cols(f)
    f = f[f[cols].notna().all(axis=1) & np.isfinite(f[cols]).all(axis=1)]
    counts = f.groupby("date")["symbol"].transform("size")
    return f[counts >= MIN_UNIVERSE].sort_values("date", kind="stable").reset_index(drop=True)


def train(
    data: pd.DataFrame,
    seed: int = 0,
    max_iter: int = 400,
    n_seeds: int = N_SEEDS,
    model: str = DEFAULT_MODEL,
) -> TrainResult:
    """Fit `model` on every row of `data` (already time-filtered by caller).

    For hgb, trains `n_seeds` boosters and averages them at predict time. The signal here
    is weak enough that a single seed's IC swings +0.010 to +0.016 on the same
    data - the spread between seeds is ~60% of the effect. Averaging costs a few
    seconds and removes the lottery.
    """
    cols = feature_cols(data)
    target_kind = data.attrs.get("target_kind", "resid")
    t0 = time.time()
    if model != "hgb":
        from .architectures import build

        est = build(model, seed=seed, max_iter=max_iter, n_seeds=n_seeds).fit(data, cols)
        raw = est.predict(data, cols)
        # These models output a score, not a return. One least-squares slope
        # onto the training target (in return units) maps it to residual
        # return for display. abs(): a scale must never flip the ranking,
        # which is all that is evaluated.
        r = data["target"].to_numpy(np.float64)
        if target_kind == "rank":
            r = r * float(data.attrs.get("resid_sd", 0.015))
        out_scale = abs(float(raw @ r / max(float(raw @ raw), 1e-12))) or 1e-12
        models = [est]
    else:
        models, out_scale = _train_hgb(data, cols, target_kind, seed, max_iter, n_seeds)
    return TrainResult(
        models=models,
        features=cols,
        n_train=len(data),
        train_seconds=time.time() - t0,
        meta={
            "model_version": MODEL_VERSION,
            "architecture": ARCHITECTURE_NAME,
            "model": model,
            "trained_at": pd.Timestamp.now("UTC").isoformat(),
            "train_start": str(data["date"].min().date()),
            "train_end": str(data["date"].max().date()),
            "n_symbols": int(data["symbol"].nunique()),
            "seed": seed,
            "n_seeds": n_seeds,
            "max_iter": max_iter,
            "target": target_kind,
            "feature_set": data.attrs.get("feature_set", "v8"),
            "n_features": len(cols),
            # Mean raw model output x out_scale = residual return. Stored so
            # an exported model (ONNX) reproduces predict() exactly.
            "out_scale": out_scale,
        },
    )


def _train_hgb(data, cols, target_kind, seed, max_iter, n_seeds):
    from .architectures import fit_hgb

    X = data[cols].to_numpy(np.float32)
    if target_kind == "resid":
        # Target is ~1e-2; scale to percent so tree split gains are not
        # denormal. predict() multiplies back by out_scale.
        y = data["target"].to_numpy(np.float64) * 100.0
        out_scale = 0.01
    else:
        # Rank-gauss target is already O(1); one unit of it is roughly one
        # daily cross-sectional sd of residual return.
        y = data["target"].to_numpy(np.float64)
        out_scale = float(data.attrs.get("resid_sd", 0.015))
    return fit_hgb(X, y, seed, max_iter, n_seeds), out_scale


def predict(res: TrainResult, data: pd.DataFrame) -> np.ndarray:
    """Predicted residual return (in return units, not percent).

    Non-hgb models normalise features within each day, so `data` should hold
    whole days (it always does in predict/evaluate).
    """
    if res.meta.get("model", "hgb") != "hgb":
        raw = res.models[0].predict(data, res.features)
        return raw * float(res.meta["out_scale"])
    X = data[res.features].to_numpy(np.float32)
    raw = np.mean([m.predict(X) for m in res.models], axis=0)
    # v8 checkpoints predate out_scale; they were trained on percent targets.
    return raw * float(res.meta.get("out_scale", 0.01))


# --------------------------------------------------------------------------
# Evaluation — cross-sectional metrics, plus the v7 metrics for continuity.
# --------------------------------------------------------------------------


def _daily_ic(dates: pd.Series, pred: np.ndarray, y: np.ndarray) -> pd.Series:
    d = pd.DataFrame({"d": dates.values, "p": pred, "y": y})
    r = d.groupby("d")[["p", "y"]].rank()
    r["d"] = d["d"].values
    return r.groupby("d").apply(lambda x: x["p"].corr(x["y"]), include_groups=False).dropna()


def _long_short(dates: pd.Series, pred: np.ndarray, y: np.ndarray, k: int = 5) -> pd.Series:
    """Daily P&L of longing the top-k and shorting the bottom-k by prediction."""
    d = pd.DataFrame({"d": dates.values, "p": pred, "y": y})

    def leg(x):
        if len(x) < 2 * k:
            return np.nan
        s = x.sort_values("p")
        return s["y"].tail(k).mean() - s["y"].head(k).mean()

    return d.groupby("d")[["p", "y"]].apply(leg).dropna()


def _t_stat(s: pd.Series) -> float:
    return float(s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))) if len(s) > 1 and s.std() else 0.0


def _sharpe(s: pd.Series) -> float:
    return float(s.mean() / s.std(ddof=1) * np.sqrt(252)) if len(s) > 1 and s.std() else 0.0


def evaluate(
    res: TrainResult, test: pd.DataFrame, k: int = 5, eval_symbols: tuple[str, ...] | None = None
) -> dict:
    # Predict on the full cross-section (per-day normalisation must see the
    # same peers as in training), then score only the requested names.
    pred = predict(res, test)
    if eval_symbols is not None:
        keep = test["symbol"].isin(eval_symbols).to_numpy()
        test, pred = test[keep], pred[keep]
    y_resid = test["fwd_ret"].to_numpy() - test.groupby("date")["fwd_ret"].transform("mean")
    y_raw = test["fwd_ret"].to_numpy()

    ic = _daily_ic(test["date"], pred, y_resid.to_numpy())
    ls = _long_short(test["date"], pred, y_resid.to_numpy(), k=k)

    # Baseline: naive 1-day reversal (yesterday's loser is today's winner). If
    # the booster cannot beat one negated column, it has learned nothing worth
    # 400 trees.
    rev = -test["ret_1"].to_numpy()
    ic_rev = _daily_ic(test["date"], rev, y_resid.to_numpy())
    ls_rev = _long_short(test["date"], rev, y_resid.to_numpy(), k=k)

    ic_t = _t_stat(ic)
    sharpe = _sharpe(ls)

    return {
        "_ic": ic,  # daily series, pooled across folds by walk_forward
        "_ls": ls,
        "_ic_rev": ic_rev,
        "_ls_rev": ls_rev,
        "baseline_reversal_ic": float(ic_rev.mean()),
        "baseline_reversal_ls_daily": float(ls_rev.mean()),
        "n_test": int(len(test)),
        "n_days": int(len(ic)),
        "test_start": str(test["date"].min().date()),
        "test_end": str(test["date"].max().date()),
        # --- primary metrics ---
        "mean_ic": float(ic.mean()),
        "ic_t_stat": ic_t,
        "ic_hit_rate": float((ic > 0).mean()),
        "ls_mean_daily": float(ls.mean()),
        "ls_sharpe_annual": sharpe,
        "ls_win_rate": float((ls > 0).mean()),
        # --- continuity with the v7 report ---
        "direction_accuracy_residual": float(((pred > 0) == (y_resid > 0)).mean() * 100),
        "direction_accuracy_raw": float(((pred > 0) == (y_raw > 0)).mean() * 100),
        "baseline_always_up_raw": float((y_raw > 0).mean() * 100),
        "mae_residual": float(np.abs(pred - y_resid).mean()),
        "mae_zero_pred_residual": float(np.abs(y_resid).mean()),
        "pred_std": float(pred.std()),
    }


def walk_forward(
    data: pd.DataFrame,
    start: str,
    folds: int = 4,
    embargo_days: int = 1,
    seed: int = 0,
    max_iter: int = 400,
    n_seeds: int = N_SEEDS,
    eval_symbols: tuple[str, ...] | None = None,
    model: str = DEFAULT_MODEL,
) -> dict:
    """Expanding-window backtest: retrain before each fold, never look ahead.

    Fold i trains on everything up to (fold start - embargo) and tests on the
    fold. This is the honest number; a single split can get lucky on one regime.

    `eval_symbols` scores only those names (training still sees everything).
    That is how a bigger-universe model is compared with v8 like for like:
    same 99 names, same days, so a higher IC cannot come from a denser
    cross-section alone.
    """
    cut = pd.Timestamp(start)
    days = np.array(sorted(data.loc[data["date"] >= cut, "date"].unique()))
    if len(days) < folds * 5:
        raise ValueError(f"only {len(days)} test days on/after {start}")
    bounds = np.array_split(days, folds)

    per_fold, total_train_s, scored = [], 0.0, []
    for i, chunk in enumerate(bounds):
        f0, f1 = chunk[0], chunk[-1]
        tr = data[data["date"] < f0 - pd.Timedelta(days=embargo_days)]
        te = data[(data["date"] >= f0) & (data["date"] <= f1)]
        if tr.empty or te.empty:
            continue
        res = train(tr, seed=seed, max_iter=max_iter, n_seeds=n_seeds, model=model)
        total_train_s += res.train_seconds
        te_scored = te if eval_symbols is None else te[te["symbol"].isin(eval_symbols)]
        scored.append(te_scored.groupby("date").size())
        m = evaluate(res, te, eval_symbols=eval_symbols)
        m["fold"] = i
        m["n_train"] = res.n_train
        m["train_seconds"] = round(res.train_seconds, 2)
        per_fold.append(m)

    # Pool the DAILY series across folds before computing t-stat/Sharpe. The
    # mean of four per-fold t-stats is not a t-stat; 250 pooled days is the
    # sample that actually decides whether the edge is real.
    ic = pd.concat([f.pop("_ic") for f in per_fold])
    ls = pd.concat([f.pop("_ls") for f in per_fold])
    ic_rev = pd.concat([f.pop("_ic_rev") for f in per_fold])
    ls_rev = pd.concat([f.pop("_ls_rev") for f in per_fold])

    return {
        "architecture": ARCHITECTURE_NAME,
        "model_version": MODEL_VERSION,
        "model": model,
        # The universe defines what "cross-sectional" means, so it belongs in
        # the report: two runs on different symbol sets are not comparable, and
        # that is not visible from the metrics alone.
        "n_symbols": int(data["symbol"].nunique()),
        "n_samples": int(len(data)),
        "median_universe_per_day": float(data.groupby("date").size().median()),
        "target": data.attrs.get("target_kind", "resid"),
        "feature_set": data.attrs.get("feature_set", "v8"),
        "n_features": len(feature_cols(data)),
        "n_seeds": n_seeds,
        "max_iter": max_iter,
        "eval_symbols": None if eval_symbols is None else len(eval_symbols),
        # Names actually scored per test day: the size of each daily IC sample.
        "n_test_per_day": float(pd.concat(scored).median()),
        "folds": per_fold,
        "pooled": {
            "n_days": int(len(ic)),
            "mean_ic": float(ic.mean()),
            "ic_t_stat": _t_stat(ic),
            "ic_hit_rate": float((ic > 0).mean()),
            "ls_mean_daily": float(ls.mean()),
            "ls_sharpe_annual": _sharpe(ls),
            "ls_win_rate": float((ls > 0).mean()),
            "ls_t_stat": _t_stat(ls),
            "baseline_reversal_ic": float(ic_rev.mean()),
            "baseline_reversal_ic_t": _t_stat(ic_rev),
            "baseline_reversal_ls_daily": float(ls_rev.mean()),
            "baseline_reversal_ls_sharpe": _sharpe(ls_rev),
            "direction_accuracy_residual": float(
                np.mean([f["direction_accuracy_residual"] for f in per_fold])
            ),
            "direction_accuracy_raw": float(
                np.mean([f["direction_accuracy_raw"] for f in per_fold])
            ),
            "baseline_always_up_raw": float(
                np.mean([f["baseline_always_up_raw"] for f in per_fold])
            ),
        },
        "total_train_seconds": round(total_train_s, 2),
        # Per-day IC, so two runs on the same names and days can be compared
        # with a paired test: daily IC differences are far less noisy than
        # either model's IC on its own.
        "daily_ic": {str(pd.Timestamp(d).date()): round(float(v), 6) for d, v in ic.items()},
    }


# --------------------------------------------------------------------------
# Persistence — joblib payload, no custom checkpoint format.
# --------------------------------------------------------------------------


def save(res: TrainResult, path: str | Path, extra: dict | None = None) -> Path:
    import joblib

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {**res.meta, "n_train": res.n_train, **(extra or {})}
    joblib.dump({"models": res.models, "features": res.features, "meta": meta}, path, compress=3)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return path


def load(path: str | Path) -> TrainResult:
    import joblib

    p = joblib.load(str(path))
    return TrainResult(
        models=p["models"],
        features=p["features"],
        n_train=p["meta"].get("n_train", 0),
        train_seconds=0.0,
        meta=p["meta"],
    )
