"""Daily-bar ingestion into the SQLite training DB.

One implementation for CI (full history, whole universe) and for local use
(`python -m ara predict --fetch`, ~2 years, just enough for the 252-day
features). Network-bound: a few threads overlap the HTTP waits, a second pass
retries whatever failed (Yahoo rate-limits bursts), and rows go in with one
executemany per symbol instead of a Python loop per row.
"""

from __future__ import annotations

import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS market_data (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    date TEXT NOT NULL,
    open REAL,
    high REAL,
    low REAL,
    close REAL,
    volume INTEGER,
    asset_type TEXT,
    timeframe TEXT,
    interval TEXT,
    fetch_date TEXT,
    UNIQUE(symbol, date, interval)
)
"""


def init_db(db_file: str) -> None:
    with sqlite3.connect(db_file) as conn:
        conn.execute(SCHEMA)


def _download(ticker: str, period: str, interval: str) -> pd.DataFrame:
    import yfinance as yf

    # auto_adjust=True: split/dividend adjusted, so a 4:1 split is not a fake
    # -75% "return" in the training data.
    df = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=True)
    return df if df is not None else pd.DataFrame()


def _rows(df: pd.DataFrame, symbol: str, asset_type: str, period: str, interval: str):
    df = df.reset_index()
    dcol = "Date" if "Date" in df.columns else "Datetime"
    dates = pd.to_datetime(df[dcol]).dt.strftime("%Y-%m-%d %H:%M:%S")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    vol = df["Volume"] if "Volume" in df.columns else 0
    out = pd.DataFrame(
        {
            "symbol": symbol,
            "date": dates,
            "open": df["Open"].astype(float),
            "high": df["High"].astype(float),
            "low": df["Low"].astype(float),
            "close": df["Close"].astype(float),
            "volume": pd.Series(vol, index=df.index).fillna(0).astype("int64"),
            "asset_type": asset_type,
            "timeframe": period,
            "interval": interval,
            "fetch_date": now,
        }
    )
    out = out.dropna(subset=["open", "high", "low", "close"])
    return list(out.itertuples(index=False, name=None))


def fetch(
    db_file: str,
    symbols,
    asset_type: str = "stock",
    period: str = "max",
    interval: str = "1d",
    workers: int = 4,
    retries: int = 2,
    log=print,
) -> dict[str, int]:
    """Fetch `symbols` into `db_file`. Returns rows stored per symbol (0 = failed)."""
    init_db(db_file)

    def ticker_of(s):
        return f"{s}=X" if asset_type == "forex" and not s.endswith("=X") else s

    def one(sym):
        try:
            return sym, _download(ticker_of(sym), period, interval), None
        except Exception as e:  # network / rate limit / delisted
            return sym, pd.DataFrame(), e

    stored: dict[str, int] = {}
    todo = list(symbols)
    for attempt in range(retries + 1):
        if not todo:
            break
        if attempt:
            wait = 20 * attempt
            log(f"  retrying {len(todo)} symbols in {wait}s (pass {attempt + 1})")
            time.sleep(wait)
        failed = []
        with ThreadPoolExecutor(max_workers=workers) as pool, sqlite3.connect(db_file) as conn:
            for sym, df, err in pool.map(one, todo):
                if df.empty:
                    failed.append(sym)
                    if attempt == retries:
                        log(f"  [SKIP] {sym}: {err or 'no data'}")
                    continue
                name = ticker_of(sym) if asset_type == "forex" else sym
                rows = _rows(df, name, asset_type, period, interval)
                conn.executemany(
                    "INSERT OR REPLACE INTO market_data (symbol, date, open, high, low, close, "
                    "volume, asset_type, timeframe, interval, fetch_date) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    rows,
                )
                stored[sym] = len(rows)
                log(f"  [OK] {sym}: {len(rows)} rows")
        todo = failed
    for sym in todo:
        stored[sym] = 0
    return stored
