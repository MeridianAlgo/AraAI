---
library_name: sklearn
license: mit
tags:
- finance
- trading
- time-series
- stock-prediction
- gradient-boosting
- cross-sectional
---

# Ara.AI — Stock Ranking Models

This repository hosts two generations of model. **v8 is current**; the v7
transformer checkpoints are kept for reproducibility only.

| file | model | status |
|---|---|---|
| `models/ara_v8_stocks.joblib` | Ara.AI v8, cross-sectional gradient-boosted ranker | **current** |
| `models/ara_v8_stocks.onnx` | the same model as a dense-tensor ONNX graph, for Snapdragon NPUs and ONNX Runtime | **current** |
| `models/ara_v8_stocks.json` | v8 training metadata | current |
| `models/Meridian.AI_Stocks.pt` | v7 transformer, absolute next-day return | frozen |
| `models/Meridian.AI_Forex.pt` | v7 transformer, forex | frozen |

Source: <https://github.com/MeridianAlgo/AraAI> · Design notes:
[`docs/ARA_V8.md`](https://github.com/MeridianAlgo/AraAI/blob/main/docs/ARA_V8.md)

## What v8 predicts

For each stock on each day, the **next-day return relative to the universe
average that day** — not the absolute return. The output is a ranking; the
intended use is a dollar-neutral long/short book (long the top names, short the
bottom ones).

This matters for reading the numbers: a score of `+0.004` means "expected to
beat the universe average by about 40 bp tomorrow", not "expected to rise
0.4%". A market-neutral model does not forecast market direction and should not
be compared against an always-up baseline.

## Architecture

- `HistGradientBoostingRegressor` × 3 seeds, averaged (400 iterations, 15 leaf
  nodes, lr 0.03, L2 1.0, `max_features` 0.7, no early stopping)
- ~40 scale-invariant daily features per (symbol, date): multi-horizon returns,
  realized vol and vol-normalized shocks, SMA distances, intraday range/gap
  structure, ATR, Wilder RSI, volume z-scores, 52-week distances, calendar
- 8 of those additionally as cross-sectional within-day percentile ranks
- Target: cross-sectionally demeaned forward return, winsorized at 4 per-day σ
- No price or volume levels anywhere (they encode symbol identity, not signal)

## Performance

Expanding-window walk-forward, 4 folds over 2025-06-02 → 2026-12-02, retrained
from scratch before each fold with a 1-day embargo between train and test.
98 symbols, median 70 names per day, 379 test days. CI re-measures this on
every daily run and publishes nothing when the IC is negative.

| metric | value | reference |
|---|---|---|
| mean daily rank IC | +0.0208 | 0.0 = no skill |
| IC t-statistic | +2.51 | > 2 is the significance bar |
| IC hit rate | 57.0% of days | 50% = no skill |
| long/short spread, top-5 vs bottom-5 | +16.3 bp/day | — |
| long/short Sharpe, annualized, **pre-cost** | +1.24 | — |
| 1-day reversal baseline | IC +0.0087, −1.8 bp/day | v8 beats it |
| direction accuracy on residual | 50.98% | 50% = no skill |

The IC is positive in all four folds (+0.016 to +0.033), but no fold is
significant on its own (t 0.98 to 1.83); the pooled t is what clears the bar.
The long/short spread ranges from −3 to +30 bp/day across folds. It is
pre-cost, and it would not survive daily turnover on a five-name-per-side book
at retail commissions. Treat this as a small measured edge, not a trading
system.

### v7, for comparison

Trained on data before 2025-06-01 and evaluated on the year after:

| v7 model | direction accuracy | always-up baseline | return MAE | zero-pred MAE |
|---|---|---|---|---|
| Stocks | 50.23% | 51.44% | 0.0127 | 0.0127 |
| Forex (1-day embargo) | 48.68% | 52.02% | 0.0031 | 0.0030 |

v7 had no edge and its magnitude forecast sat exactly on the
zero-prediction floor. Any higher figure in older documentation came from a CI
checkpoint that had trained through its own evaluation window.

## Limitations

- **Stocks only.** 22 FX pairs is too thin a cross-section to rank, and the
  source FX daily bars leak next-day information through day-t high/low.
- **99-name universe.** Median 70 tradeable names per day and 5 per side means
  few independent bets, which is why the long/short P&L is much noisier than
  the rank IC.
- **Daily close-to-close only.** No intraday, no multi-day horizon.
- **Pre-cost.** No transaction costs, slippage, borrow, or capacity modeling.
- **Survivorship.** The symbol list is today's large caps; delisted names are
  absent from the history.

## Usage

```python
import joblib

p = joblib.load("ara_v8_stocks.joblib")   # {"models": [...], "features": [...], "meta": {...}}
# Build features with `ara.make_dataset` from the repo, then:
# scores = np.mean([m.predict(X) for m in p["models"]], axis=0) / 100.0
```

The repository provides the whole path: download this model, fetch bars, and
rank the latest session.

```bash
pip install -r requirements.txt
python -m ara predict --from-hf --fetch --top 10
```

### ONNX / Snapdragon NPU

`ara_v8_stocks.onnx` encodes the same trees as five dense tensor ops (Gather,
Less, MatMul, Equal, MatMul) over **bin indices**, so it runs on NPUs that have
no tree-ensemble op. The feature order, bin edges and output scale are stored
in the model's `metadata_props`, so the file is self-contained. The batch size
is fixed at 512 rows; pad shorter inputs. CI checks it against the joblib model
on every run (latest max error 5e-9). On a Snapdragon X Elite Hexagon NPU in
fp16, it ranks identically to sklearn (Spearman 1.0000000, max error 7e-6) in
about 8 ms per call.

```bash
pip install -r requirements-npu.txt       # needs a native ARM64 Python
python -m ara predict --from-hf --fetch --device npu --top 10
```

```python
from ara import load_panel, make_inference_frame
from ara.npu import OnnxModel

m = OnnxModel("ara_v8_stocks.onnx", device="auto")   # NPU if present, else CPU
f = make_inference_frame(load_panel("training.db"), m.meta["feature_set"])
today = f[f["date"] == f["date"].max()].copy()
today["score"] = m.predict(today)
```

See [`docs/NPU.md`](https://github.com/MeridianAlgo/AraAI/blob/main/docs/NPU.md).

## Disclaimer

Research and educational use only. Not financial advice. Past performance does
not guarantee future results, and the figures above are pre-cost and not
statistically significant. Never trade with money you cannot afford to lose.
