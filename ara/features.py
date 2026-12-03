"""Ara.AI v8 feature engineering — vectorized over the whole panel.

v7 built features with a per-symbol Python loop and 30-day tensor windows
(44 floats x 30 steps per sample). v8 uses one row per (symbol, date) with
pandas groupby ops over the entire panel: ~40x less memory, seconds instead
of minutes, and the same information — a tree model reads lagged returns
directly, it does not need the raw window.

Every feature is scale-invariant (returns, ratios, z-scores, cross-sectional
ranks). No price or volume LEVELS: those encode symbol identity, which is
the leak that pinned v6 at coin-flip.

The v9 candidate set adds two universe-aware families (opt-in via
`feature_set="v9"`; measured, not shipped — docs/V9_EXPERIMENTS.md):

* `mkt_*`  — day-level regime: the equal-weight universe return over several
  horizons, its realized vol, and cross-sectional dispersion. Identical for
  every name on a day, so on their own they cannot rank anything; their value
  is as *interactions* (reversal is stronger in high-dispersion, high-vol
  tape, momentum in calm trending tape), which is exactly what trees find.
* `beta_63`, `idio_*` — each name's rolling beta to the universe and its
  beta-adjusted (idiosyncratic) return and volatility. Residual momentum and
  residual reversal are cleaner signals than their raw-return versions
  because the market component has been taken out of the input, the same way
  v8 took it out of the target.

Both are built from bars up to and including day t only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Trailing windows for momentum/reversal. 252 = 1 trading year.
_RET_WINDOWS = (2, 5, 10, 21, 63, 126, 252)
_SMA_WINDOWS = (5, 20, 50, 200)

# Features that also get a cross-sectional (within-day) rank. Ranking removes
# the market factor: what matters is whether a name is cheap RELATIVE to its
# peers today, not its absolute reading.
_RANKED = ("ret_1", "ret_5", "ret_21", "ret_252", "vol_21", "volume_z", "close_vs_sma_50", "rsi_14")
# v9: residual-return ranks. A name that fell with a falling market is not the
# same setup as one that fell alone.
_RANKED_V9 = ("idio_ret_1", "idio_ret_5", "idio_ret_21")

FEATURE_SETS = ("v8", "v9")
# Universe-dependent columns: legitimately change when peers are added or
# removed. Every other feature must depend on the symbol's own bars only.
UNIVERSE_PREFIXES = ("xs_", "mkt_", "beta_", "idio_")


def _roll(s: pd.Series, sym: pd.Series, w: int, how: str = "mean") -> pd.Series:
    r = s.groupby(sym, sort=False).rolling(w, min_periods=w)
    return getattr(r, how)().reset_index(level=0, drop=True).sort_index()


def build_features(df: pd.DataFrame, feature_set: str = "v8") -> pd.DataFrame:
    """Panel in (symbol, date, open, high, low, close, volume) -> features + fwd_ret.

    Rows are sorted by (symbol, date). Every feature at row t uses bars up to
    and including t; `fwd_ret` is the t -> t+1 close-to-close return and is the
    ONLY column containing future information.
    """
    df = df.sort_values(["symbol", "date"], kind="stable").reset_index(drop=True)
    sym = df["symbol"]
    c, h, lo, o, v = df["close"], df["high"], df["low"], df["open"], df["volume"]
    g = df.groupby("symbol", sort=False)

    f = pd.DataFrame(index=df.index)
    r1 = g["close"].pct_change()
    f["ret_1"] = r1
    for k in _RET_WINDOWS:
        f[f"ret_{k}"] = g["close"].pct_change(k)

    # Realized volatility and volatility-normalized shock — the single most
    # useful transform on daily bars: a 2% move means different things in a
    # calm vs a stressed name.
    vol21 = _roll(r1, sym, 21, "std")
    vol63 = _roll(r1, sym, 63, "std")
    f["vol_21"] = vol21
    f["vol_63"] = vol63
    f["vol_ratio"] = vol21 / (vol63 + 1e-8)
    f["shock_1"] = r1 / (vol21 + 1e-8)
    f["shock_5"] = f["ret_5"] / (vol21 * np.sqrt(5) + 1e-8)

    for k in _SMA_WINDOWS:
        f[f"close_vs_sma_{k}"] = c / (_roll(c, sym, k) + 1e-10) - 1.0

    # Intraday structure: where the close sat in the day's range, the gap, and
    # the range itself (a cheap volatility/liquidity proxy).
    rng = (h - lo).replace(0, np.nan)
    f["close_pos"] = (c - lo) / rng
    f["hl_range"] = rng / c
    f["gap"] = o / (g["close"].shift(1) + 1e-10) - 1.0
    f["body"] = (c - o) / (rng + 1e-10)

    prev_c = g["close"].shift(1)
    tr = pd.concat([h - lo, (h - prev_c).abs(), (lo - prev_c).abs()], axis=1).max(axis=1)
    f["atr_pct"] = _roll(tr, sym, 14) / c

    # Wilder RSI via EWM (alpha = 1/period).
    up = r1.clip(lower=0)
    dn = (-r1).clip(lower=0)
    au = up.groupby(sym, sort=False).transform(lambda s: s.ewm(alpha=1 / 14, min_periods=14).mean())
    ad = dn.groupby(sym, sort=False).transform(lambda s: s.ewm(alpha=1 / 14, min_periods=14).mean())
    f["rsi_14"] = 100 - 100 / (1 + au / (ad + 1e-10))

    # Volume in units of its own trailing distribution.
    lv = np.log1p(v.astype("float64"))
    f["volume_z"] = (lv - _roll(lv, sym, 21)) / (_roll(lv, sym, 21, "std") + 1e-8)
    f["volume_ratio"] = _roll(lv, sym, 5) / (_roll(lv, sym, 21) + 1e-10) - 1.0
    f["dollar_vol_z"] = (
        np.log1p(v.astype("float64") * c) - _roll(np.log1p(v.astype("float64") * c), sym, 63)
    ) / (_roll(np.log1p(v.astype("float64") * c), sym, 63, "std") + 1e-8)

    f["dist_high_252"] = c / (_roll(c, sym, 252, "max") + 1e-10) - 1.0
    f["dist_low_252"] = c / (_roll(c, sym, 252, "min") + 1e-10) - 1.0
    f["zscore_20"] = (c - _roll(c, sym, 20)) / (_roll(c, sym, 20, "std") + 1e-10)

    # Calendar: weekday and month-phase carry real (small) daily seasonality.
    dt = pd.to_datetime(df["date"])
    f["dow"] = dt.dt.day_of_week.astype("float32")
    f["dom"] = dt.dt.day.astype("float32")

    f["date"] = df["date"].values
    f["symbol"] = sym.values

    # Cross-sectional ranks, centered on 0. This is the v8 idea: the model is
    # asked which names outperform TODAY'S universe, not where the market goes.
    for col in _RANKED:
        f[f"xs_{col}"] = f.groupby("date")[col].rank(pct=True) - 0.5

    if feature_set == "v9":
        _add_v9(f, sym)
    elif feature_set != "v8":
        raise ValueError(f"unknown feature_set {feature_set!r}; choose from {FEATURE_SETS}")

    f["fwd_ret"] = g["close"].shift(-1) / c - 1.0
    return f


def _add_v9(f: pd.DataFrame, sym: pd.Series) -> None:
    """Market regime + beta/idiosyncratic features, in place. Uses day-t data only."""
    by_day = f.groupby("date", sort=False)

    # Equal-weight universe return each day. Mapped back by date so every row
    # of a day sees the same value. The rolling vol runs over the DAY series
    # (sorted by date), not over the panel rows.
    m1 = by_day["ret_1"].transform("mean")
    day = pd.DataFrame({"date": f["date"], "m1": m1}).drop_duplicates("date")
    day = day.sort_values("date").set_index("date")["m1"]
    day_vol = day.rolling(21, min_periods=21).std()
    day_cum5 = day.rolling(5, min_periods=5).sum()
    day_cum21 = day.rolling(21, min_periods=21).sum()

    f["mkt_ret_1"] = m1
    f["mkt_ret_5"] = f["date"].map(day_cum5).astype("float64")
    f["mkt_ret_21"] = f["date"].map(day_cum21).astype("float64")
    f["mkt_vol_21"] = f["date"].map(day_vol).astype("float64")
    f["mkt_disp_1"] = by_day["ret_1"].transform("std")
    f["mkt_disp_21"] = by_day["ret_21"].transform("std")
    # Breadth: share of names above their 50-day average. A crowded, extended
    # tape mean-reverts differently from a washed-out one.
    sma50 = f["close_vs_sma_50"]
    above = (sma50 > 0).astype("float64").where(sma50.notna())
    f["mkt_breadth_50"] = above.groupby(f["date"]).transform("mean")

    # Rolling 63-day beta to the universe, by moments: cov = E[rm] - E[r]E[m].
    r = f["ret_1"]
    e_r = _roll(r, sym, 63)
    e_m = _roll(m1, sym, 63)
    e_rm = _roll(r * m1, sym, 63)
    e_mm = _roll(m1 * m1, sym, 63)
    var_m = (e_mm - e_m * e_m).clip(lower=1e-10)
    beta = ((e_rm - e_r * e_m) / var_m).clip(-3.0, 5.0)
    f["beta_63"] = beta

    # Idiosyncratic return = own return minus beta x universe return. beta is
    # the trailing estimate known at t (it includes t, as every feature does).
    idio1 = r - beta * m1
    f["idio_ret_1"] = idio1
    f["idio_ret_5"] = f["ret_5"] - beta * f["mkt_ret_5"]
    f["idio_ret_21"] = f["ret_21"] - beta * f["mkt_ret_21"]
    f["idio_vol_63"] = _roll(idio1, sym, 63, "std")
    f["idio_shock_1"] = idio1 / (f["idio_vol_63"] + 1e-8)

    for col in _RANKED_V9:
        f[f"xs_{col}"] = f.groupby("date")[col].rank(pct=True) - 0.5


NON_FEATURES = ("date", "symbol", "fwd_ret", "target")


def feature_cols(f: pd.DataFrame) -> list[str]:
    """Model inputs = every built column except the keys and the target."""
    return [c for c in f.columns if c not in NON_FEATURES]


def is_universe_dependent(col: str) -> bool:
    return col.startswith(UNIVERSE_PREFIXES)
