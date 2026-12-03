"""Run an exported Ara.AI model on a Snapdragon NPU (or any ONNX Runtime device).

    from ara.npu import OnnxModel
    m = OnnxModel("models/ara_v9_stocks.onnx", device="npu")
    scores = m.predict(today[m.features])        # residual returns, like ara.predict
    print(m.device)                              # "npu (QNNExecutionProvider)"

device:
  "npu"  Hexagon NPU through the QNN execution provider, and *only* there: CPU
         fallback is disabled, so if any op cannot run on the NPU the session
         fails loudly instead of quietly burning CPU.
  "auto" NPU when available, otherwise CPU.
  "cpu"  ONNX Runtime CPU.

Needs only numpy + onnxruntime. On Windows on Snapdragon that means a native
ARM64 Python with `onnxruntime-qnn` installed; see docs/NPU.md. sklearn is not
needed: the bin edges travel inside the .onnx file.

Power: the HTP runs in `power_saver` mode by default. The whole model is ~1 ms
of NPU work for 400 names, so there is nothing to gain from burst clocks.
The first NPU session compiles the graph for the HTP (a few seconds) and caches
the compiled context next to the model, so later runs skip that step.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np

QNN = "QNNExecutionProvider"
DEVICES = ("auto", "npu", "cpu")


_registered: bool | None = None


def _register_qnn_plugin(ort) -> bool:
    """Register the onnxruntime-qnn plugin EP (ORT >= 1.22), once per process.

    Registering a second time leaves later sessions in a state where ORT adds
    the CPU EP explicitly, which then conflicts with disabling CPU fallback, so
    the outcome is remembered rather than retried.
    """
    global _registered
    if _registered is not None:
        return _registered
    try:
        import onnxruntime_qnn as q

        if not any(d.ep_name == QNN for d in ort.get_ep_devices()):
            ort.register_execution_provider_library(q.get_ep_name(), q.get_library_path())
        _registered = True
    except Exception:
        _registered = False
    return _registered


def _npu_devices(ort):
    if not hasattr(ort, "get_ep_devices"):
        return []
    return [
        d
        for d in ort.get_ep_devices()
        if d.ep_name == QNN and d.device.type == ort.OrtHardwareDeviceType.NPU
    ]


def npu_available() -> bool:
    try:
        import onnxruntime as ort
    except ImportError:
        return False
    if _register_qnn_plugin(ort) and _npu_devices(ort):
        return True
    return QNN in ort.get_available_providers()


class OnnxModel:
    def __init__(
        self,
        path: str | Path,
        device: str = "auto",
        perf_mode: str = "power_saver",
        cache: bool = True,
    ):
        import onnxruntime as ort

        if device not in DEVICES:
            raise ValueError(f"device must be one of {DEVICES}")
        self.path = Path(path)
        so = ort.SessionOptions()
        so.log_severity_level = 3
        providers = None
        want_npu = device in ("npu", "auto")
        on_npu = False
        model_path = self.path

        if want_npu:
            qnn_opts = {"htp_performance_mode": perf_mode, "enable_htp_fp16_precision": "1"}
            ctx = self.path.with_name(self.path.stem + ".qnn_ctx.onnx")
            # Plugin first: once the plugin is registered, get_available_providers()
            # lists QNN too, so testing that first would misroute plugin installs
            # onto the legacy path below.
            if _register_qnn_plugin(ort) and (devs := _npu_devices(ort)):
                so.add_provider_for_devices(devs, qnn_opts)
                on_npu = True
            elif QNN in ort.get_available_providers():
                # Older onnxruntime-qnn (< 2.0) with the EP compiled in. Listing
                # the CPU EP explicitly conflicts with disabled CPU fallback.
                providers = [(QNN, {"backend_path": "QnnHtp.dll", **qnn_opts})]
                if device == "auto":
                    providers.append("CPUExecutionProvider")
                on_npu = True
            if on_npu:
                if device == "npu":
                    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
                if cache:
                    if ctx.exists() and ctx.stat().st_mtime >= self.path.stat().st_mtime:
                        model_path = ctx
                    else:
                        so.add_session_config_entry("ep.context_enable", "1")
                        so.add_session_config_entry("ep.context_file_path", str(ctx))
            elif device == "npu":
                raise RuntimeError(
                    "No Qualcomm NPU found through ONNX Runtime. Needs Windows on "
                    "Snapdragon, a native ARM64 Python, and `pip install onnxruntime-qnn`. "
                    "Use device='auto' or 'cpu' to run elsewhere."
                )
        if not on_npu:
            providers = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(str(model_path), sess_options=so, providers=providers)
        self.on_npu = on_npu
        self.device = f"npu ({QNN})" if on_npu else "cpu (CPUExecutionProvider)"

        # The compiled-context file carries no custom metadata, so always read
        # it from the original model.
        meta = self._read_meta(ort)
        info = json.loads(meta["ara_info"])
        self.features: list[str] = info["features"]
        self.meta: dict = info["meta"]
        self.batch: int = int(info["batch"])
        self.n_models: int = int(info["n_models"])
        self.out_scale: float = float(info["out_scale"])
        z = np.load(io.BytesIO(base64.b64decode(meta["ara_bins"])))
        edges, off = z["edges"], z["offsets"]
        self._edges = [edges[off[i] : off[i + 1]] for i in range(len(off) - 1)]
        self._input = self.session.get_inputs()[0].name

    def _read_meta(self, ort) -> dict:
        m = self.session.get_modelmeta().custom_metadata_map
        if "ara_info" in m:
            return m
        cpu = ort.InferenceSession(str(self.path), providers=["CPUExecutionProvider"])
        return cpu.get_modelmeta().custom_metadata_map

    def bin(self, X: np.ndarray) -> np.ndarray:
        """Raw features [N, F] -> per-model bin indices [N, M*F], as float32.

        Same rule as sklearn's _BinMapper: bin = number of edges strictly below x.
        """
        X = np.asarray(X, np.float32).astype(np.float64)
        if X.ndim != 2 or X.shape[1] != len(self.features):
            raise ValueError(f"expected [N, {len(self.features)}] features, got {X.shape}")
        if not np.isfinite(X).all():
            raise ValueError("non-finite feature values; make_dataset() drops these rows")
        nf = len(self.features)
        out = np.empty((len(X), self.n_models * nf), np.float32)
        for k, e in enumerate(self._edges):
            out[:, k] = np.searchsorted(e, X[:, k % nf], side="left")
        return out

    def predict_raw(self, X) -> np.ndarray:
        b = self.bin(X)
        n = len(b)
        out = np.empty(n, np.float32)
        for s in range(0, n, self.batch):
            chunk = b[s : s + self.batch]
            pad = np.zeros((self.batch, b.shape[1]), np.float32)
            pad[: len(chunk)] = chunk
            out[s : s + len(chunk)] = self.session.run(None, {self._input: pad})[0][: len(chunk)]
        return out

    def predict(self, X) -> np.ndarray:
        """Predicted residual return, same units as ara.predict()."""
        if hasattr(X, "loc"):  # DataFrame: select and order the model's columns
            X = X[self.features].to_numpy(np.float32)
        return self.predict_raw(X).astype(np.float64) * self.out_scale
