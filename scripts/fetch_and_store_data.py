#!/usr/bin/env python3
"""Fetch daily bars into the SQLite training DB.

    python scripts/fetch_and_store_data.py --db-file training.db --asset-type stock
    python scripts/fetch_and_store_data.py --db-file training.db --asset-type stock --universe v8

The symbol lists live in `ara/universe.py` (the model and the fetcher must
agree on the universe). Daily bars only: earlier versions mixed hourly and
weekly bars into the same table, and "next-step returns" across those
boundaries poisoned the target.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from ara import universe  # noqa: E402
from ara.data import fetch  # noqa: E402

FOREX_PAIRS = (
    # fmt: off
    "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "NZDUSD", "EURGBP", "EURJPY",
    "GBPJPY", "CHFJPY", "EURCHF", "AUDJPY", "NZDJPY", "CADJPY", "EURAUD", "EURCAD",
    "GBPAUD", "GBPCAD", "AUDCAD", "AUDNZD", "EURNZD", "GBPNZD",
    # fmt: on
)


def main():
    ap = argparse.ArgumentParser(description="Fetch and store market data")
    ap.add_argument("--db-file", required=True, help="Database file path")
    ap.add_argument("--asset-type", choices=["stock", "forex"], required=True)
    ap.add_argument(
        "--universe",
        default="v9",
        choices=sorted(universe.UNIVERSES),
        help="stock symbol list (ara/universe.py)",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Fetch only the first N symbols of the list (default: all). For local "
        "testing only — a partial universe changes what a cross-sectional model sees.",
    )
    ap.add_argument("--period", default="max", help="history to fetch (yfinance period)")
    ap.add_argument("--interval", default="1d", help="bar interval")
    ap.add_argument("--workers", type=int, default=4, help="concurrent downloads")
    args = ap.parse_args()

    symbols = list(universe.get(args.universe) if args.asset_type == "stock" else FOREX_PAIRS)
    # No shuffling, ever. An earlier version shuffled and took the first N, so
    # every CI run trained on a different random half of the universe.
    if args.limit:
        symbols = symbols[: args.limit]

    print(
        f"Fetching {args.asset_type} data for {len(symbols)} symbols ({args.period}/{args.interval})"
    )
    stored = fetch(
        args.db_file,
        symbols,
        asset_type=args.asset_type,
        period=args.period,
        interval=args.interval,
        workers=args.workers,
    )
    ok = sum(1 for n in stored.values() if n)
    print(f"\nSummary: {ok}/{len(symbols)} symbols, {sum(stored.values())} total rows stored")
    if ok == 0:
        print("[WARNING] No data was stored")


if __name__ == "__main__":
    main()
