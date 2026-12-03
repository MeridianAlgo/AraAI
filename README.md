# Ara.AI

### Cross-sectional daily stock ranking

![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Version](https://img.shields.io/badge/version-2.1.0-green.svg)
![Model](https://img.shields.io/badge/model-v8.1-blue.svg)
![NPU](https://img.shields.io/badge/runs%20on-Snapdragon%20NPU-red.svg)
[![Ara.AI](https://github.com/MeridianAlgo/AraAI/actions/workflows/ara.yml/badge.svg)](https://github.com/MeridianAlgo/AraAI/actions/workflows/ara.yml)
[![Lint](https://github.com/MeridianAlgo/AraAI/actions/workflows/lint.yml/badge.svg)](https://github.com/MeridianAlgo/AraAI/actions/workflows/lint.yml)

## Overview

Ara.AI v8 ranks a universe of stocks by their expected **next-day return
relative to each other**, and holds that view as a dollar-neutral long/short
book. It is a gradient-boosted tree ensemble over ~40 scale-free daily
features. All training runs on GitHub Actions: fetch, four-fold walk-forward
backtest, final fit, ONNX export and publish take about five minutes on a
standard runner. Your machine only downloads the published model and scores
the latest day, on a **Snapdragon NPU** if you have one
([docs/NPU.md](docs/NPU.md)).

It replaces v7, a 433K-parameter transformer that predicted each stock's
absolute next-day return, retrained hourly, and had **no measured edge**:
50.23% direction accuracy against a 51.44% always-up baseline. The full
rationale, the diagnosis, and every number are in
**[docs/ARA_V8.md](docs/ARA_V8.md)**. The v7 stack is frozen under
[`legacy/`](legacy/README.md) and still runs on demand.

Trained models: [meridianal/ARA.AI](https://huggingface.co/meridianal/ARA.AI).

## What changed, in one paragraph

Most of a stock's next-day return is the *market's* next-day return, which
daily OHLCV cannot predict — so a model trained on absolute returns spends all
its capacity on noise, and "always up" beats it because the market drifts up.
v8 subtracts the universe's mean return out of the label and predicts only the
residual: which names beat their peers. That target is forecastable, the
baseline it must beat is a true 50%, and the natural output is a ranking rather
than a price. Switching from a transformer to gradient-boosted trees followed
from the same honesty: ~40 weak tabular features is the regime where trees win,
and they cost seconds instead of minutes.

## Performance

Expanding-window walk-forward, 4 folds over 2025-06-02 → 2026-12-02, retrained
before each fold with a 1-day embargo. 98 symbols, median 70 names per day,
379 test days. Out-of-sample, from the CI run on 2026-12-03 and reproducible
with the command in [Quick Start](#quick-start).

| metric | v8 | reference |
|---|---|---|
| mean daily rank IC | **+0.0208** | 0.0 = no skill |
| IC t-statistic | **+2.51** | > 2 is the significance bar |
| IC hit rate | 57.0% of days | 50% = no skill |
| long/short spread (top-5 vs bottom-5) | **+16.3 bp/day** | — |
| long/short Sharpe (annualized, pre-cost) | +1.24 | — |
| 1-day reversal baseline | IC +0.0087, −1.8 bp/day | v8 beats it |

**Read this carefully.** The IC is positive in all four folds (+0.016 to
+0.033) and beats the naive reversal baseline. No single fold is significant
on its own (t 0.98 to 1.83); the pooled t of 2.51 is what clears the bar.
The long/short spread is pre-cost and swings from −3 to +30 bp/day across
folds, because ten names a day is far noisier than the IC it comes from. Trust
the IC and treat the P&L as an illustration. This is a small measured edge, not
a trading system.

Earlier versions of this table reported IC +0.0126 (t 1.08) on 50 symbols.
Those numbers were measured on a randomly drawn *half* of the universe — the
data fetcher shuffled its symbol list, so every run saw different names. That
is fixed; [docs/ARA_V8.md](docs/ARA_V8.md) has the before/after and separates
how much of the improvement is more data versus a more precise measurement.

### What did not make the cut

Three v9 candidates were built and A/B tested on GitHub Actions: a 396-name
universe, market-regime and idiosyncratic-return features, and a rank-gauss
target. Combined, they reach IC +0.0228 (t 3.15) on 394 names. But when
scored on the same 98 names as v8 they reach only +0.0176, so the higher t
comes from scoring more names per day, not from ranking better. The rule, set
before the run, was that a candidate ships only if it beats v8 like for like,
and none did. The defaults stay on v8. The full table and the harness are in
[docs/V9_EXPERIMENTS.md](docs/V9_EXPERIMENTS.md). Every switch is still
available (`--universe v9 --features v9 --target rank`).

## Quick Start

**Requirements:** Python 3.9+. No GPU, no torch.

```bash
git clone https://github.com/MeridianAlgo/AraAI.git
cd AraAI
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Today's ranking (no training)

```bash
python -m ara predict --from-hf --fetch --top 10
```

This downloads the model CI published to Hugging Face, fetches about two years
of daily bars, and ranks the latest completed session. It takes about 30 s and
is mostly network time. During US market hours, today's partial bar is ignored
until 16:15 ET.

### On a Snapdragon NPU

On a Snapdragon X laptop with a native ARM64 Python, the same command runs the
model on the Hexagon NPU, with CPU fallback switched off:

```bash
pip install -r requirements-npu.txt
python -m ara predict --from-hf --fetch --device npu --top 10
```

The tree ensemble is compiled into five dense tensor ops, so it fits what an
NPU can run. It ranks identically to sklearn (Spearman 1.0000000, max error
7e-6) in about 8 ms per call. Setup, internals and troubleshooting are in
**[docs/NPU.md](docs/NPU.md)**.

### Reproducing the backtest

This is what CI runs. It is CPU-heavy, so it belongs on a runner or a
plugged-in desktop rather than a laptop on battery.

```bash
python scripts/fetch_and_store_data.py --db-file training.db --asset-type stock --universe v8
python -m ara eval  --db-file training.db --holdout-start 2025-06-01 --folds 4
python -m ara train --db-file training.db --output models/ara_v8_stocks.joblib \
                    --onnx-out models/ara_v8_stocks.onnx
python -m ara predict --model-path models/ara_v8_stocks.onnx
```

### From Python

```python
from ara import load, load_panel, make_inference_frame, predict

model = load("models/ara_v8_stocks.joblib")
feats = make_inference_frame(load_panel("training.db", "stock"))
today = feats[feats["date"] == feats["date"].max()].copy()

today["score"] = predict(model, today)          # expected return vs the universe
print(today.sort_values("score", ascending=False)[["symbol", "score"]].head(10))
```

Use `make_inference_frame`, not `make_dataset`. `make_dataset` needs
tomorrow's return as the label, so it drops the latest day, which is the one
you want to rank.

`score` is a predicted **residual** return: +0.004 means "expected to beat the
universe average by ~40 bp tomorrow", not "expected to rise 0.4%".

## How it works

```
daily OHLCV panel  ->  build_features()  ->  one row per (symbol, date):
                                             ~40 scale-free features + xs_* day-ranks
                                                        |
                             target = fwd_ret - universe_mean(fwd_ret), winsorized at 4σ
                                                        |
                                       3x HistGradientBoosting (seed-averaged)
                                                        |
                                     predicted residual return -> daily ranking
```

Every feature is a return, ratio, z-score, or within-day rank — no price or
volume **levels**, which encode symbol identity rather than signal. Eight
features additionally carry a cross-sectional percentile rank so the model can
ask whether a name is stretched *relative to its peers today*.

The v7 pipeline fed a 30×44 tensor per sample; v8 feeds one row with lagged
returns as columns, since a tree reads `ret_21` directly and never needed the
window. That is most of the 40× memory reduction and the speedup.

## Efficiency vs v7

| | v7 | v8 |
|---|---|---|
| training time | ~7 min (2000 steps, CPU) | **~44 s** for 1M samples on a CI runner |
| CI dependencies | torch, accelerate, comet-ml (~200 MB) | numpy, pandas, scikit-learn (~50 MB) |
| CI runs per day | 48 (hourly stocks + forex) | **1** |
| model | 433,059 parameters | 3 × 400 trees, 15 leaves |

Daily bars change once a day, so 23 of every 24 hourly runs retrained on
identical data. The daily schedule is not a compromise; it is the correct one.

## The CI gate

`ara.yml` runs the walk-forward backtest **before** fitting the shipped
model. It fails the run if mean IC is negative (`--min-ic 0.0`) or if the
fetch came back with fewer than 90 symbols (`--min-symbols 90`). After the
final fit it exports the ONNX model and checks that it matches sklearn on the
real cross-section (max error below 1e-4 of a prediction sd; the latest run
measured 5e-9). Nothing reaches Hugging Face unless both checks pass. Without
the gate, v7 published an edgeless checkpoint every hour for months.

Model changes go through `ara-experiments.yml` first. It fetches the data once,
backtests each variant in parallel on identical data, and tabulates the
results. Run it from the Actions tab, or add the `experiments` label to a PR.

## Project Structure

```
ara/
  features.py              Vectorized panel feature engineering (v8 and v9 sets)
  model.py                 Dataset, training, evaluation, walk-forward, persistence
  universe.py              Symbol universes (v8: 99 names, v9: 396)
  data.py                  Parallel yfinance fetch into SQLite
  onnx_export.py           Tree ensemble -> dense-tensor ONNX graph for NPUs
  npu.py                   ONNX Runtime scorer: Snapdragon NPU (QNN) or CPU
  __main__.py              CLI: python -m ara train|eval|export|predict
scripts/
  fetch_and_store_data.py  Market data ingestion into SQLite
  push_to_hf.py            Uploads models (joblib, json, onnx) to Hugging Face
  hf_download.py           429-aware model download
tests/
  test_ara.py              Lookahead, symbol isolation, targets, ONNX/NPU parity
.github/workflows/
  ara.yml                  Daily backtest gate + train + ONNX export + publish
  ara-experiments.yml      A/B harness for model changes (manual / PR label)
  lint.yml                 Formatting and lint
  stocks.yml / forex.yml   Legacy v7 pipelines, dispatch-only
legacy/                    Frozen v7 transformer stack — see legacy/README.md
```

## Documentation

- **[Ara.AI v8](docs/ARA_V8.md)** — design rationale, measured numbers, limits
- **[Snapdragon NPU](docs/NPU.md)**: setup, how the trees run as tensor ops, measured parity
- [v9 experiments](docs/V9_EXPERIMENTS.md): what was tried, the ship rule, why it did not ship
- [Legacy v7](legacy/README.md) — what it was, why it was retired, how to run it
- [Local Benchmark Report](LOCAL_BENCHMARK_REPORT.md) — the v6/v7 audit that motivated v8
- [Quick Start](docs/QUICK_START.md), [FAQ](docs/FAQ.md), [Model Card](docs/MODEL_CARD.md)
- [Changelog](docs/CHANGELOG.md)

## Forex

v8 is stocks-only. A 22-pair cross-section is too thin to rank, and the source
FX bars leak next-day information through day-t high/low — a plain regression
on day-t OHL ratios "achieves" 81% sign accuracy on that data, none of it real.
The v7 forex pipeline is frozen and dispatch-only rather than ported. Details
in [LOCAL_BENCHMARK_REPORT.md](LOCAL_BENCHMARK_REPORT.md).

## Disclaimer

This software is for research and educational purposes only. It is not
financial advice.

Trading financial instruments carries significant risk. Every prediction is a
probabilistic forecast based on historical data, and past performance does not
guarantee future results. Markets can behave in ways no model expects during
sudden shocks, liquidity crises, or structural shifts. The performance figures
above are pre-cost, pre-slippage, and not statistically significant.

You should never trade with money you cannot afford to lose. Any trading
decision you make is yours alone. MeridianAlgo and its contributors are not
liable for any financial loss that results from using this software.

The software is provided as is, without warranty of any kind. By using it you
agree to hold MeridianAlgo and all contributors harmless from any claim that
arises from your use of it. You are responsible for following all financial
regulations that apply to you.

## License

Released under the MIT License. See [LICENSE](LICENSE) for the full text.

Made with care by [MeridianAlgo](https://github.com/MeridianAlgo)
