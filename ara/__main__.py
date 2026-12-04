"""Ara.AI CLI:  python -m ara train|eval|export|predict

Training and the walk-forward backtest are meant for CI (GitHub Actions does
them daily). On a laptop the intended command is `predict`, which downloads the
CI-trained model, fetches ~2 years of bars, and scores the latest day — on the
NPU if there is one:

    python -m ara predict --from-hf --fetch --device npu
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from . import model as M
from . import universe as U
from .architectures import MODELS
from .features import FEATURE_SETS

HF_REPO = "meridianal/ARA.AI"


def _panel(args, universe):
    df = M.load_panel(args.db_file, args.asset, universe=universe)
    print(f"  loaded {len(df):,} bars / {df['symbol'].nunique()} symbols")
    return df


def _dataset(args):
    data = M.make_dataset(
        _panel(args, args.universe), target=args.target, feature_set=args.features
    )
    print(
        f"  usable samples {len(data):,}  ({data['date'].min().date()} -> {data['date'].max().date()})"
        f"  target={args.target} features={args.features}({len(M.feature_cols(data))})"
    )
    return data


def cmd_train(args):
    data = _dataset(args)
    if args.train_end:
        data = data[data["date"] < pd.Timestamp(args.train_end)]
        print(f"  train cutoff {args.train_end}: {len(data):,} samples")
    res = M.train(
        data, seed=args.seed, max_iter=args.max_iter, n_seeds=args.n_seeds, model=args.model
    )
    res.meta["universe"] = args.universe
    out = M.save(res, args.output)
    print(f"  trained {args.model}: {res.n_train:,} samples in {res.train_seconds:.1f}s -> {out}")
    if args.onnx_out:
        _export(res, args.onnx_out, args.batch)
    return 0


def _export(res, path, batch):
    from .onnx_export import export_onnx

    if res.meta.get("model", "hgb") != "hgb":
        print(f"  ONNX export supports the hgb model only; skipped for {res.meta['model']}")
        return None

    p = export_onnx(res, path, batch=batch)
    print(f"  exported ONNX ({p.stat().st_size / 1e6:.1f} MB, batch {batch}) -> {p}")
    return p


def cmd_export(args):
    _export(M.load(args.model_path), args.output, args.batch)
    return 0


def cmd_eval(args):
    data = _dataset(args)
    eval_syms = U.get(args.eval_universe) if args.eval_universe else None
    report = M.walk_forward(
        data,
        start=args.holdout_start,
        folds=args.folds,
        seed=args.seed,
        max_iter=args.max_iter,
        n_seeds=args.n_seeds,
        eval_symbols=eval_syms,
        model=args.model,
    )
    report["universe"] = args.universe
    report["eval_universe"] = args.eval_universe or args.universe
    m = report["pooled"]
    print("-" * 66)
    print(
        f"  universe: {report['n_symbols']} symbols, "
        f"median {report['median_universe_per_day']:.0f} names/day"
        + (f"  (scored on the {args.eval_universe} names only)" if eval_syms else "")
    )
    for f in report["folds"]:
        print(
            f"  fold {f['fold']} {f['test_start']}->{f['test_end']}  "
            f"IC {f['mean_ic']:+.4f} (t {f['ic_t_stat']:+.2f})  "
            f"L/S {f['ls_mean_daily'] * 1e4:+.1f}bp/d  Sharpe {f['ls_sharpe_annual']:+.2f}"
        )
    print("-" * 66)
    print(f"  pooled over {m['n_days']} test days")
    print(f"  mean daily rank IC   : {m['mean_ic']:+.4f}   (t-stat {m['ic_t_stat']:+.2f})")
    print(f"  IC hit rate          : {m['ic_hit_rate'] * 100:.1f}% of days positive")
    print(
        f"  long/short spread    : {m['ls_mean_daily'] * 1e4:+.2f} bp/day  "
        f"(Sharpe {m['ls_sharpe_annual']:+.2f}, win {m['ls_win_rate'] * 100:.1f}%)"
    )
    print(
        f"  vs 1-day reversal    : IC {m['baseline_reversal_ic']:+.4f} "
        f"(t {m['baseline_reversal_ic_t']:+.2f}), "
        f"L/S {m['baseline_reversal_ls_daily'] * 1e4:+.2f} bp/d "
        f"(Sharpe {m['baseline_reversal_ls_sharpe']:+.2f})"
    )
    print(f"  direction (residual) : {m['direction_accuracy_residual']:.2f}%   [50.00% = no skill]")
    print(
        f"  direction (raw)      : {m['direction_accuracy_raw']:.2f}%   "
        f"[always-up {m['baseline_always_up_raw']:.2f}%]"
    )
    print(
        f"  total train time     : {report['total_train_seconds']}s for {len(report['folds'])} folds"
    )
    print("-" * 66)
    beats_rev = m["mean_ic"] > m["baseline_reversal_ic"]
    verdict = "EDGE" if m["ic_t_stat"] > 2 and beats_rev else "NO significant edge"
    print(f"  VERDICT: {verdict} (needs pooled IC t > 2 AND beating 1-day reversal)")

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(report, indent=2))
        print(f"  wrote {args.json_out}")

    # Universe gate first: a shrunken universe invalidates the IC gate below
    # rather than failing it, so it has to be its own check.
    if args.min_symbols is not None and report["n_symbols"] < args.min_symbols:
        print(f"  GATE FAILED: {report['n_symbols']} symbols < {args.min_symbols} expected")
        return 1
    if args.min_ic is not None and m["mean_ic"] < args.min_ic:
        print(f"  GATE FAILED: mean IC {m['mean_ic']:.4f} < {args.min_ic}")
        return 1
    return 0


def _download_from_hf(filename: str) -> Path:
    from huggingface_hub import hf_hub_download

    print(f"  downloading {HF_REPO}/{filename}")
    return Path(hf_hub_download(repo_id=HF_REPO, filename=filename))


def _drop_unfinished_session(df: pd.DataFrame) -> pd.DataFrame:
    """Drop today's bar while the US session is still open.

    During market hours Yahoo returns today's bar as a running snapshot. Every
    feature computed from it (ret_1, close_pos, volume_z, the xs_ ranks) would
    describe a half-finished day the model never trained on.
    """
    now = pd.Timestamp.now(tz="America/New_York")
    today = now.tz_localize(None).normalize()
    if df["date"].max() == today and now.hour * 60 + now.minute < 16 * 60 + 15:
        print(f"  US session still open ({now:%H:%M} ET): ignoring today's partial bar")
        return df[df["date"] < today]
    return df


def cmd_predict(args):
    path = args.model_path
    if args.from_hf:
        path = _download_from_hf(f"models/{Path(path).name}")
    path = Path(path)

    if path.suffix == ".onnx":
        from .npu import OnnxModel

        model = OnnxModel(path, device=args.device)
        meta, scorer = model.meta, model.predict
        print(f"  device: {model.device}")
    else:
        if args.device == "npu":
            print(
                "  --device npu needs the .onnx model (python -m ara export); using sklearn on CPU"
            )
        res = M.load(path)
        meta, scorer = res.meta, (lambda d: M.predict(res, d))

    universe = meta.get("universe", "v8" if meta.get("feature_set", "v8") == "v8" else "v9")
    if args.fetch:
        from .data import fetch

        syms = U.get(universe)
        print(f"  fetching ~2y of daily bars for {len(syms)} symbols -> {args.db_file}")
        stored = fetch(args.db_file, syms, period="2y", log=lambda *_: None)
        print(f"  fetched {sum(1 for n in stored.values() if n)}/{len(syms)} symbols")

    df = _drop_unfinished_session(_panel(args, universe))
    feats = M.make_inference_frame(df, feature_set=meta.get("feature_set", "v8"))
    day = feats[feats["date"] == feats["date"].max()].copy()
    day["pred"] = scorer(day)
    day = day.sort_values("pred", ascending=False)
    print(
        f"\n  ranking from {day['date'].iloc[0].date()} closes ({len(day)} names), "
        f"for the next session\n"
    )
    rows = day if not args.top else pd.concat([day.head(args.top), day.tail(args.top)])
    for i, (_, r) in enumerate(rows.iterrows()):
        if args.top and i == args.top:
            print("    ...")
        print(f"    {r['symbol']:<8} {r['pred'] * 100:+7.3f}%  (vs universe)")
    return 0


def main(argv=None):
    # Shared flags live on a parent parser so they work before OR after the
    # subcommand — `-m ara eval --db-file x` is what everyone types first.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db-file", default="training.db")
    common.add_argument("--asset", default="stock", choices=["stock", "forex"])
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--max-iter", type=int, default=400)
    common.add_argument("--n-seeds", type=int, default=M.N_SEEDS)
    common.add_argument("--universe", default=M.DEFAULT_UNIVERSE, choices=sorted(U.UNIVERSES))
    common.add_argument("--features", default=M.DEFAULT_FEATURES, choices=FEATURE_SETS)
    common.add_argument("--target", default=M.DEFAULT_TARGET, choices=M.TARGETS)
    common.add_argument(
        "--model", default=M.DEFAULT_MODEL, choices=MODELS, help="architecture (train/eval)"
    )

    ap = argparse.ArgumentParser(
        prog="ara", parents=[common], description="Ara.AI cross-sectional stock model"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser(
        "train", parents=[common], help="fit on all data (optionally before --train-end) and save"
    )
    t.add_argument("--output", default="models/ara_v8_stocks.joblib")
    t.add_argument("--train-end", help="train only on data strictly before this date")
    t.add_argument("--onnx-out", help="also export an NPU-ready ONNX model here")
    t.add_argument("--batch", type=int, default=512, help="ONNX fixed batch size")
    t.set_defaults(fn=cmd_train)

    e = sub.add_parser("eval", parents=[common], help="expanding-window walk-forward backtest")
    e.add_argument("--holdout-start", default="2025-06-01")
    e.add_argument("--folds", type=int, default=4)
    e.add_argument("--json-out")
    e.add_argument(
        "--eval-universe",
        choices=sorted(U.UNIVERSES),
        help="score only this universe's names (train still uses --universe)",
    )
    e.add_argument("--min-ic", type=float, help="exit 1 if mean IC is below this (CI gate)")
    e.add_argument(
        "--min-symbols", type=int, help="exit 1 if the universe is smaller than this (CI gate)"
    )
    e.set_defaults(fn=cmd_eval)

    x = sub.add_parser("export", parents=[common], help="convert a .joblib model to NPU-ready ONNX")
    x.add_argument("--model-path", default="models/ara_v8_stocks.joblib")
    x.add_argument("--output", default="models/ara_v8_stocks.onnx")
    x.add_argument("--batch", type=int, default=512)
    x.set_defaults(fn=cmd_export)

    p = sub.add_parser("predict", parents=[common], help="rank the latest day in the DB")
    p.add_argument("--model-path", default="models/ara_v8_stocks.onnx")
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "npu", "cpu"],
        help="ONNX models only: npu = Snapdragon Hexagon via QNN, no CPU fallback",
    )
    p.add_argument("--fetch", action="store_true", help="fetch ~2y of bars into --db-file first")
    p.add_argument(
        "--from-hf", action="store_true", help=f"download the latest model from {HF_REPO}"
    )
    p.add_argument("--top", type=int, help="print only the top and bottom N")
    p.set_defaults(fn=cmd_predict)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
