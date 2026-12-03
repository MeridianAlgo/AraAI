# Running Ara.AI on a Snapdragon NPU

Ara.AI's daily ranking runs on the Qualcomm Hexagon NPU in Snapdragon X
laptops (Windows on ARM), through ONNX Runtime's QNN execution provider. The
whole model executes on the NPU: CPU fallback is switched off in `--device npu`
mode, so if anything cannot run there you get an error rather than a quiet
fallback to the CPU.

**Training does not happen on your machine.** GitHub Actions retrains,
backtests and publishes the model every weekday (`.github/workflows/ara.yml`).
Your laptop downloads that model and scores the latest day. NPUs run models,
they do not train them, and gradient boosting is not matrix work an NPU could
speed up anyway.

## Setup (once)

The Qualcomm runtime is native ARM64 code. An x64 Python, which is what many
Windows-on-ARM machines have by default and which runs under emulation, cannot
load it. Check with
`python -c "import platform; print(platform.machine())"`: you need `ARM64`.

With [uv](https://docs.astral.sh/uv/):

```bash
uv python install cpython-3.12-windows-aarch64-none
uv venv .venv-npu --python cpython-3.12-windows-aarch64-none
uv pip install --python .venv-npu -r requirements-npu.txt
```

Without uv, install the **ARM64** build of Python 3.11+ from python.org and
`pip install -r requirements-npu.txt` into a venv made with it.

Check that the NPU is visible:

```bash
.venv-npu\Scripts\python -c "from ara.npu import npu_available; print(npu_available())"
```

## Daily use

```bash
.venv-npu\Scripts\python -m ara predict --from-hf --fetch --device npu --top 10
```

- `--from-hf` downloads the latest CI-trained `models/ara_v8_stocks.onnx`
  from [meridianal/ARA.AI](https://huggingface.co/meridianal/ARA.AI).
- `--fetch` pulls about 2 years of daily bars for the universe into
  `training.db`. That is just enough for the 252-day features. This step is
  network-bound and takes most of the ~30 s a run needs.
- `--device npu` scores on the Hexagon NPU only. `auto` uses the NPU when it is
  there and the CPU otherwise. `cpu` forces ONNX Runtime on the CPU.

During US market hours Yahoo returns today's bar as a running snapshot.
`predict` ignores it until 16:15 ET and ranks from the last completed close.

From Python:

```python
from ara import load_panel, make_inference_frame
from ara.npu import OnnxModel

m = OnnxModel("models/ara_v8_stocks.onnx", device="npu")
f = make_inference_frame(load_panel("training.db"), m.meta["feature_set"])
today = f[f["date"] == f["date"].max()].copy()
today["score"] = m.predict(today)        # residual return vs the universe
print(m.device, today.nlargest(10, "score")[["symbol", "score"]])
```

## How a tree model runs on an NPU

ONNX's standard `TreeEnsembleRegressor` op is branchy pointer-chasing code, and
NPUs do not implement it. `ara/onnx_export.py` instead compiles all ~1,200
trees into five dense tensor operations, the GEMM strategy from Microsoft's
Hummingbird:

| step | op | shape | meaning |
|---|---|---|---|
| 1 | Gather | [B, T·I] | each internal node's feature, per row |
| 2 | Less | [B, T·I] | 1 = go left at that node |
| 3 | MatMul | [T, B, L] | path agreement per leaf, all trees batched |
| 4 | Equal | [T, B, L] | one-hot: the leaf each row lands in |
| 5 | MatMul | [B] | sum of leaf values, averaged over seeds |

The graph's inputs are **bin indices**, not raw feature values.
`HistGradientBoosting` already splits on bins (`x <= threshold` is exactly
`bin(x) <= bin_threshold`), and bin indices are small integers. Every
comparison and intermediate sum in the graph is an integer below 2048, which
fp16, the NPU's native precision, represents exactly. So tree routing on the
NPU matches sklearn bit for bit. Only the final sum of leaf values carries
fp16 rounding. The host does the binning, one `searchsorted` per feature,
which takes microseconds.

Measured on a Snapdragon X Elite (X1E78100) against the production model on
live data:

| | max \|sklearn − device\| | rank correlation with sklearn |
|---|---|---|
| ONNX Runtime CPU | 4 × 10⁻⁹ | 1.0000000 |
| Hexagon NPU (QNN, fp16) | 7 × 10⁻⁶ | 1.0000000 |

(prediction sd 1.2 × 10⁻³)

The NPU compiles the graph on the first run, which takes about 5 s. The
compiled context is cached next to the model as `*.qnn_ctx.onnx`, and later
runs load it in under a second. Scoring 400 names takes about 8 ms, host-side
binning included. The HTP runs in `power_saver` mode because the workload is
far too small to benefit from burst clocks.

## Troubleshooting

| symptom | cause |
|---|---|
| `No Qualcomm NPU found` | x64 Python (check `platform.machine()`), or `onnxruntime-qnn` not installed |
| `ModuleNotFoundError: onnxruntime_qnn` | installed plain `onnxruntime`; install `onnxruntime-qnn` (it pulls the right `onnxruntime`) |
| first run is slow | one-time HTP compile; the `.qnn_ctx.onnx` cache makes later runs fast |
| stale results after a model update | the cache is rebuilt automatically when the `.onnx` is newer; delete `*.qnn_ctx.onnx` to force it |
