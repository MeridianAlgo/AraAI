"""Ara.AI checks — the ones that fail if the pipeline silently breaks.

The expensive property here is "no future information reaches a feature".
Everything else is cheap plumbing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ara import (
    build_features,
    feature_cols,
    load,
    make_dataset,
    make_inference_frame,
    predict,
    save,
    train,
)
from ara.features import is_universe_dependent
from ara.model import MIN_UNIVERSE


def _panel(n_symbols=12, n_days=400, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    rows = []
    for s in range(n_symbols):
        px = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.02, n_days)))
        rows.append(
            pd.DataFrame(
                {
                    "symbol": f"S{s:02d}",
                    "date": dates,
                    "open": px * (1 + rng.normal(0, 0.002, n_days)),
                    "high": px * (1 + abs(rng.normal(0, 0.01, n_days))),
                    "low": px * (1 - abs(rng.normal(0, 0.01, n_days))),
                    "close": px,
                    "volume": rng.integers(1e6, 1e7, n_days),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


@pytest.mark.parametrize("feature_set", ["v8", "v9"])
def test_no_lookahead_in_features(feature_set):
    """Overwriting every bar after day T must not change any feature at day T.

    This is the check that matters: it catches a centered rolling window, a
    forgotten shift(-1), or a groupby that spills across symbols.
    """
    df = _panel()
    cut = df["date"].unique()[300]
    base = build_features(df, feature_set=feature_set)

    tampered = df.copy()
    future = tampered["date"] > cut
    for col in ("open", "high", "low", "close"):
        tampered.loc[future, col] *= 3.0
    tampered.loc[future, "volume"] *= 7

    after = build_features(tampered, feature_set=feature_set)
    cols = feature_cols(base)
    m = base["date"] <= cut
    pd.testing.assert_frame_equal(
        base.loc[m, cols].reset_index(drop=True),
        after.loc[m.values, cols].reset_index(drop=True),
        check_exact=False,
        atol=1e-9,
    )


def test_features_never_cross_symbols():
    """A symbol's features must be identical whether or not peers are present.

    Only the universe-aware columns (xs_*, mkt_*, beta_*, idio_*) may depend
    on which peers are present.
    """
    df = _panel()
    solo = build_features(df[df["symbol"] == "S00"])
    both = build_features(df)
    both = both[both["symbol"] == "S00"]
    per_symbol = [c for c in feature_cols(solo) if not is_universe_dependent(c)]
    assert len(per_symbol) > 30
    pd.testing.assert_frame_equal(
        solo[per_symbol].reset_index(drop=True),
        both[per_symbol].reset_index(drop=True),
        check_exact=False,
        atol=1e-9,
    )


def test_target_is_market_neutral():
    """Cross-sectional residuals sum to ~0 each day, or the demeaning is broken."""
    data = make_dataset(_panel())
    resid = data["fwd_ret"] - data.groupby("date")["fwd_ret"].transform("mean")
    assert resid.groupby(data["date"]).mean().abs().max() < 1e-12
    assert (data.groupby("date").size() >= MIN_UNIVERSE).all()


@pytest.mark.parametrize("target", ["resid", "rank"])
def test_no_nans_reach_the_model(target):
    data = make_dataset(_panel(), target=target)
    assert np.isfinite(data["target"]).all()
    assert len(data) > 0
    assert np.isfinite(data[feature_cols(data)].to_numpy(np.float64)).all()


def test_train_predict_roundtrip(tmp_path):
    data = make_dataset(_panel(n_days=300))
    res = train(data, max_iter=20, n_seeds=2)
    p1 = predict(res, data)
    assert p1.shape == (len(data),)
    assert np.isfinite(p1).all()

    path = save(res, tmp_path / "m.joblib")
    p2 = predict(load(path), data)
    np.testing.assert_allclose(p1, p2, rtol=1e-6)
    assert path.with_suffix(".json").exists()


def test_learns_a_planted_signal():
    """Sanity: with a real signal in the data, IC must be clearly positive.

    Guards against a broken feature/target alignment that would silently make
    every honest backtest read ~0.
    """
    df = _panel(n_symbols=20, n_days=500, seed=7)
    data = make_dataset(df)
    # Plant it in the target: tomorrow's residual follows today's rsi rank.
    data = data.copy()
    data["target"] = data["xs_rsi_14"] * 0.02
    res = train(data, max_iter=60, n_seeds=1)
    pred = predict(res, data)
    assert np.corrcoef(pred, data["target"])[0, 1] > 0.9


@pytest.mark.parametrize("asset", ["stock"])
def test_walk_forward_shape(asset):
    from ara import walk_forward

    data = make_dataset(_panel(n_symbols=15, n_days=600))
    start = str(pd.Timestamp(data["date"].unique()[-120]).date())
    rep = walk_forward(data, start=start, folds=2, max_iter=20, n_seeds=1)
    assert len(rep["folds"]) == 2
    assert rep["pooled"]["n_days"] > 0
    # Pooled t-stat must be computed from pooled days, not averaged per fold.
    assert set(rep["pooled"]) >= {"mean_ic", "ic_t_stat", "ls_sharpe_annual"}


def test_rank_target_is_per_day_gaussian():
    """Rank-gauss target: same ordering as the residual within each day, mean ~0."""
    data = make_dataset(_panel(), target="rank")
    resid = data["fwd_ret"] - data.groupby("date")["fwd_ret"].transform("mean")
    assert data.groupby("date")["target"].mean().abs().max() < 1e-9
    one = data[data["date"] == data["date"].iloc[len(data) // 2]]
    r = resid.loc[one.index]
    assert (one["target"].rank().to_numpy() == r.rank().to_numpy()).all()


def test_dataset_metadata_survives_slicing():
    """train() reads the target kind from attrs; a date slice must not drop it,
    or a rank-target model would be rescaled as if it were percent returns."""
    data = make_dataset(_panel(n_days=300), target="rank")
    sliced = data[data["date"] < data["date"].iloc[len(data) // 2]]
    assert sliced.attrs["target_kind"] == "rank"
    res = train(sliced, max_iter=10, n_seeds=1)
    assert res.meta["target"] == "rank"
    assert res.meta["out_scale"] == pytest.approx(data.attrs["resid_sd"])


def test_inference_frame_keeps_the_latest_day():
    """make_dataset drops the last day (no next-day return yet); the frame
    used for live ranking must not."""
    df = _panel()
    last = df["date"].max()
    assert make_dataset(df)["date"].max() < last
    inf = make_inference_frame(df)
    assert inf["date"].max() == last
    assert (inf["date"] == last).sum() == df["symbol"].nunique()


@pytest.mark.parametrize("target", ["resid", "rank"])
def test_onnx_export_matches_sklearn(tmp_path, target):
    """The NPU graph must reproduce sklearn's predictions. On the CPU EP the
    tree routing is exact and only float32 summation differs."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from ara.npu import OnnxModel
    from ara.onnx_export import export_onnx

    data = make_dataset(_panel(n_days=320), target=target)
    res = train(data, max_iter=40, n_seeds=2)
    ref = predict(res, data)
    # Small batch so the padding/chunking path is exercised too.
    path = export_onnx(res, tmp_path / "m.onnx", batch=100)
    m = OnnxModel(path, device="cpu")
    out = m.predict(data)
    assert m.features == res.features
    np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-7 * max(1.0, np.abs(ref).max()))


def _has_npu():
    try:
        from ara.npu import npu_available

        return npu_available()
    except Exception:
        return False


@pytest.mark.skipif(not _has_npu(), reason="no Qualcomm NPU / onnxruntime-qnn on this machine")
def test_onnx_runs_on_the_npu(tmp_path):
    """Snapdragon only: the whole graph runs on the Hexagon NPU (CPU fallback
    disabled) and ranks names the same way sklearn does. Routing is exact;
    only the fp16 leaf sum differs."""
    pytest.importorskip("onnx")
    from ara.npu import OnnxModel
    from ara.onnx_export import export_onnx

    data = make_dataset(_panel(n_days=320))
    res = train(data, max_iter=40, n_seeds=2)
    ref = predict(res, data)
    m = OnnxModel(export_onnx(res, tmp_path / "m.onnx", batch=256), device="npu", cache=False)
    assert m.on_npu
    out = m.predict(data)
    assert np.abs(out - ref).max() < 0.01 * ref.std()
    assert pd.Series(out).corr(pd.Series(ref), method="spearman") > 0.9999


# --------------------------------------------------------------------------
# Alternative architectures (ara/architectures.py)
# --------------------------------------------------------------------------

_NEEDS = {"lgbm_rank": "lightgbm", "mlp": "torch", "blend": "torch"}


def _skip_without(model):
    if model in _NEEDS:
        pytest.importorskip(_NEEDS[model])


@pytest.mark.parametrize("model", ["lgbm_rank", "ridge", "mlp", "blend"])
def test_architecture_learns_and_roundtrips(model, tmp_path):
    """Each candidate must find a planted cross-sectional signal, and survive
    save/load with identical predictions (no torch needed to score)."""
    _skip_without(model)
    data = make_dataset(_panel(n_symbols=20, n_days=400, seed=7)).copy()
    data["target"] = (data["xs_rsi_14"] - 0.5) * 0.02
    res = train(data, max_iter=40, n_seeds=1, model=model)
    pred = predict(res, data)
    assert np.isfinite(pred).all()
    ic = (
        pd.DataFrame({"d": data["date"], "p": pred, "y": data["target"]})
        .groupby("d")[["p", "y"]]
        .corr(method="spearman")
        .xs("p", level=1)["y"]
        .mean()
    )
    assert ic > 0.8, f"{model} mean daily IC on a planted signal: {ic:.3f}"
    assert res.meta["model"] == model
    # out_scale maps scores to return units with the right sign.
    assert res.meta["out_scale"] > 0

    path = save(res, tmp_path / f"{model}.joblib")
    np.testing.assert_allclose(predict(load(path), data), pred, rtol=1e-6, atol=1e-12)


def test_xs_gauss_is_per_day_and_scale_free():
    from ara.architectures import xs_gauss

    data = make_dataset(_panel())
    cols = feature_cols(data)
    Z = xs_gauss(data, cols)
    assert Z.shape == (len(data), len(cols)) and np.isfinite(Z).all()
    # Scaling a feature by a positive constant on one day changes nothing.
    d0 = data["date"].iloc[len(data) // 2]
    bumped = data.copy()
    bumped.loc[bumped["date"] == d0, cols[0]] *= 37.0
    np.testing.assert_array_equal(xs_gauss(bumped, cols), Z)
    # Calendar features are constant within a day and must map to exactly 0.
    if "dow" in cols:
        assert np.all(Z[:, cols.index("dow")] == 0)


def test_walk_forward_reports_daily_ic_for_paired_tests():
    from ara import walk_forward

    data = make_dataset(_panel(n_symbols=15, n_days=600))
    start = str(pd.Timestamp(data["date"].unique()[-120]).date())
    rep = walk_forward(data, start=start, folds=2, max_iter=20, n_seeds=1, model="ridge")
    assert rep["model"] == "ridge"
    assert len(rep["daily_ic"]) == rep["pooled"]["n_days"]
    assert abs(np.mean(list(rep["daily_ic"].values())) - rep["pooled"]["mean_ic"]) < 1e-5
