"""Ara.AI v8 — cross-sectional gradient-boosted daily stock model.

Predicts each name's next-day return *relative to the day's universe* and
ranks the universe long/short. See `docs/ARA_V8.md` for the design,
`docs/V9_EXPERIMENTS.md` for the upgrades that were tried and not shipped,
and `docs/NPU.md` for running it on a Snapdragon NPU.

    python -m ara eval    --db-file training.db --holdout-start 2025-06-01
    python -m ara train   --db-file training.db --onnx-out models/ara_v8_stocks.onnx
    python -m ara predict --from-hf --fetch --device npu
"""

from .features import build_features, feature_cols
from .model import (
    ARCHITECTURE_NAME,
    MODEL_VERSION,
    load,
    load_panel,
    make_dataset,
    make_inference_frame,
    predict,
    save,
    train,
    walk_forward,
)

__version__ = MODEL_VERSION
__all__ = [
    "ARCHITECTURE_NAME",
    "MODEL_VERSION",
    "build_features",
    "feature_cols",
    "load",
    "load_panel",
    "make_dataset",
    "make_inference_frame",
    "predict",
    "save",
    "train",
    "walk_forward",
]
