"""Compile the boosted-tree ensemble into an NPU-friendly ONNX graph.

Why not the standard ONNX tree op
---------------------------------
ONNX has `ai.onnx.ml.TreeEnsembleRegressor`, but NPUs (Qualcomm Hexagon via
QNN, and most others) do not implement it: it is branchy, pointer-chasing
code, the opposite of what a matrix engine does. Exported that way the model
would silently fall back to the CPU, which is the thing we are trying to avoid.

So every tree is rewritten as dense linear algebra (the "GEMM" strategy from
Microsoft's Hummingbird paper), batched over all trees at once:

    g   = bins[:, split_feature]            Gather      [B, T*I]
    go  = g < split_bin + 0.5               Less        1 = go left
    s   = go @ C                            MatMul      [T, B, L]  per tree
    hit = (s == D)                          Equal       one-hot leaf per tree
    out = hit @ leaf_value + bias           MatMul      [B]

T trees, I internal nodes and L leaves per tree (padded to the max). C[i, l]
is +1 if leaf l sits under node i's left child, -1 under its right child, 0
otherwise; D[l] counts l's left-turn ancestors. A row reaches leaf l exactly
when s[l] == D[l]. Every op here (Gather, Less, Cast, Reshape, Transpose,
MatMul, Equal, Add) runs on the Hexagon HTP.

Why bins, not raw features
--------------------------
HistGradientBoosting already splits on *bin indices*: `x <= threshold` is
exactly `bin(x) <= bin_threshold`. The NPU computes in fp16, where a raw
threshold like 0.012345 vs a feature of 0.012351 can compare wrong. Bin
indices are small integers (0..255) and every comparison and sum in the graph
is an integer below 2048, so fp16 represents all of them exactly. The tree
routing on the NPU is therefore bit-identical to sklearn's; only the final
leaf-value sum carries fp16 rounding. Binning (a searchsorted per feature,
microseconds) happens on the host, in `ara.npu`.

The graph has a fixed batch size because QNN compiles static shapes; the
runtime pads. Everything the runtime needs (feature order, bin edges, output
scale, training metadata) is embedded in the ONNX file's metadata, so one
file is the whole model and the runtime needs neither sklearn nor joblib.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np

DEFAULT_BATCH = 512  # one call covers the whole 399-name universe
OPSET = 17


def _tree_tables(nodes: np.ndarray):
    """(internal node ids, leaf ids, C, D) for one sklearn TreePredictor."""
    internal = [i for i in range(len(nodes)) if not nodes[i]["is_leaf"]]
    leaves = [i for i in range(len(nodes)) if nodes[i]["is_leaf"]]
    pos_i = {n: k for k, n in enumerate(internal)}
    pos_l = {n: k for k, n in enumerate(leaves)}
    C = np.zeros((len(internal), len(leaves)), np.float32)
    D = np.zeros(len(leaves), np.float32)

    def walk(n, path):
        if nodes[n]["is_leaf"]:
            for anc, went_left in path:
                C[pos_i[anc], pos_l[n]] = 1.0 if went_left else -1.0
            D[pos_l[n]] = sum(1 for _, left in path if left)
            return
        walk(int(nodes[n]["left"]), path + [(n, True)])
        walk(int(nodes[n]["right"]), path + [(n, False)])

    walk(0, [])
    return internal, leaves, C, D


def _pack_bins(models) -> tuple[np.ndarray, np.ndarray]:
    """All models' bin edges as one flat float64 array + offsets [M*F + 1]."""
    edges, offsets = [], [0]
    for m in models:
        for th in m._bin_mapper.bin_thresholds_:
            edges.append(np.asarray(th, np.float64))
            offsets.append(offsets[-1] + len(th))
    return np.concatenate(edges), np.asarray(offsets, np.int64)


def _b64_npz(**arrays) -> str:
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_graph(res, batch: int = DEFAULT_BATCH):
    """Return an onnx.ModelProto for a TrainResult. Needs the `onnx` package."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    models = res.models
    n_models, n_feat = len(models), len(res.features)
    for m in models:
        if getattr(m, "is_categorical_", None) is not None and np.any(m.is_categorical_):
            raise ValueError("categorical splits are not supported by the NPU export")

    trees = []
    for mi, m in enumerate(models):
        for per_iter in m._predictors:
            trees.append((mi, per_iter[0].nodes))
    T = len(trees)
    tables = [_tree_tables(nodes) for _, nodes in trees]
    I = max(1, max(len(t[0]) for t in tables))  # noqa: E741
    L = max(len(t[1]) for t in tables)

    idx = np.zeros((T, I), np.int64)
    thr = np.zeros((T, I), np.float32)
    C = np.zeros((T, I, L), np.float32)
    D = np.full((T, 1, L), -1.0, np.float32)  # -1: padding leaves never match
    V = np.zeros((T, L), np.float32)
    for t, ((mi, nodes), (internal, leaves, c, d)) in enumerate(zip(trees, tables)):
        for k, n in enumerate(internal):
            idx[t, k] = mi * n_feat + int(nodes[n]["feature_idx"])
            # bins are integers, so `bin <= b` is `bin < b + 0.5`: Less is the
            # comparison every backend supports.
            thr[t, k] = float(nodes[n]["bin_threshold"]) + 0.5
        C[t, : c.shape[0], : c.shape[1]] = c
        D[t, 0, : len(d)] = d
        # Average over seeds by pre-dividing each model's leaves.
        V[t, : len(leaves)] = [nodes[n]["value"] / n_models for n in leaves]
    bias = np.float32(np.mean([float(np.ravel(m._baseline_prediction)[0]) for m in models]))

    inits = [
        numpy_helper.from_array(idx.reshape(-1), "split_col"),
        numpy_helper.from_array(thr.reshape(-1), "split_bin"),
        numpy_helper.from_array(C, "path"),
        numpy_helper.from_array(D, "left_turns"),
        numpy_helper.from_array(V.reshape(-1, 1), "leaf_value"),
        numpy_helper.from_array(np.array([bias], np.float32), "bias"),
        numpy_helper.from_array(np.array([batch, T, I], np.int64), "shape_bti"),
        numpy_helper.from_array(np.array([batch, T * L], np.int64), "shape_btl"),
        numpy_helper.from_array(np.array([batch], np.int64), "shape_b"),
    ]
    nodes = [
        helper.make_node("Gather", ["bins", "split_col"], ["g"], axis=1),
        helper.make_node("Less", ["g", "split_bin"], ["go_b"]),
        helper.make_node("Cast", ["go_b"], ["go"], to=TensorProto.FLOAT),
        helper.make_node("Reshape", ["go", "shape_bti"], ["go3"]),
        helper.make_node("Transpose", ["go3"], ["go_t"], perm=[1, 0, 2]),
        helper.make_node("MatMul", ["go_t", "path"], ["s"]),
        helper.make_node("Equal", ["s", "left_turns"], ["hit_b"]),
        helper.make_node("Cast", ["hit_b"], ["hit"], to=TensorProto.FLOAT),
        helper.make_node("Transpose", ["hit"], ["hit_t"], perm=[1, 0, 2]),
        helper.make_node("Reshape", ["hit_t", "shape_btl"], ["hit2"]),
        helper.make_node("MatMul", ["hit2", "leaf_value"], ["sum"]),
        helper.make_node("Add", ["sum", "bias"], ["sum_b"]),
        helper.make_node("Reshape", ["sum_b", "shape_b"], ["score"]),
    ]
    graph = helper.make_graph(
        nodes,
        "ara_tree_ensemble",
        [helper.make_tensor_value_info("bins", TensorProto.FLOAT, [batch, n_models * n_feat])],
        [helper.make_tensor_value_info("score", TensorProto.FLOAT, [batch])],
        initializer=inits,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", OPSET)],
        producer_name="ara-ai",
        producer_version=str(res.meta.get("model_version", "")),
    )
    # Pin IR version for older runtimes (ORT 1.17+ reads IR 9).
    model.ir_version = min(model.ir_version, 9)

    edges, offsets = _pack_bins(models)
    info = {
        "features": list(res.features),
        "n_models": n_models,
        "batch": batch,
        "n_trees": T,
        "out_scale": float(res.meta.get("out_scale", 0.01)),
        "meta": {k: v for k, v in res.meta.items() if _jsonable(v)},
    }
    for k, v in {
        "ara_info": json.dumps(info),
        "ara_bins": _b64_npz(edges=edges, offsets=offsets),
    }.items():
        p = model.metadata_props.add()
        p.key, p.value = k, v
    onnx.checker.check_model(model)
    return model


def _jsonable(v) -> bool:
    try:
        json.dumps(v)
        return True
    except TypeError:
        return False


def export_onnx(res, path: str | Path, batch: int = DEFAULT_BATCH) -> Path:
    import onnx

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(build_graph(res, batch=batch), str(path))
    return path
