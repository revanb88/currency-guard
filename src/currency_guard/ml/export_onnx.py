from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def export_sklearn_pipelines_to_onnx(
    *, denom_joblib: Path, counterfeit_joblib: Path, denom_out: Path, counterfeit_out: Path
) -> None:
    """Export linear pipelines to ONNX for portable inference.

    This scaffold uses pure-numpy models serialized as `.pkl`. ONNX export requires `onnx`.
    """
    try:
        import onnx
        from onnx import TensorProto, helper, numpy_helper
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("Missing optional dependency. Install: pip install -e '.[onnx]'") from e

    denom = pickle.loads(denom_joblib.read_bytes())
    counterfeit = pickle.loads(counterfeit_joblib.read_bytes())

    # Our feature vectors are 64 dims: 3*16 + 16
    D = 64

    denom_graph = _build_softmax_onnx(denom, D=D, helper=helper, numpy_helper=numpy_helper, TensorProto=TensorProto)
    counterfeit_graph = _build_binary_onnx(
        counterfeit, D=D, helper=helper, numpy_helper=numpy_helper, TensorProto=TensorProto
    )

    denom_onnx = onnx.helper.make_model(denom_graph, opset_imports=[helper.make_opsetid("", 13)])
    denom_onnx.ir_version = 8
    counterfeit_onnx = onnx.helper.make_model(counterfeit_graph, opset_imports=[helper.make_opsetid("", 13)])
    counterfeit_onnx.ir_version = 8

    denom_out.parent.mkdir(parents=True, exist_ok=True)
    counterfeit_out.parent.mkdir(parents=True, exist_ok=True)
    denom_out.write_bytes(denom_onnx.SerializeToString())
    counterfeit_out.write_bytes(counterfeit_onnx.SerializeToString())

    log.info("Exported denom ONNX: %s", denom_out)
    log.info("Exported counterfeit ONNX: %s", counterfeit_out)


def _build_softmax_onnx(*args, **kwargs):  # type: ignore[no-untyped-def]
    # Local import avoidance in type checking; built with injected onnx symbols above.
    pipeline = args[0]
    D = kwargs["D"]
    helper = kwargs["helper"]
    numpy_helper = kwargs["numpy_helper"]
    TensorProto = kwargs["TensorProto"]

    scaler = pipeline.scaler
    model = pipeline.model
    W = model.W.astype(np.float32)  # (K,D)
    b = model.b.astype(np.float32)  # (K,)
    mean = scaler.mean_.astype(np.float32)
    scale = scaler.scale_.astype(np.float32)

    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, D])
    label = helper.make_tensor_value_info("label", TensorProto.INT64, [None])
    proba = helper.make_tensor_value_info("proba", TensorProto.FLOAT, [None, W.shape[0]])

    init = [
        numpy_helper.from_array(mean, name="mean"),
        numpy_helper.from_array(scale, name="scale"),
        numpy_helper.from_array(W, name="W"),
        numpy_helper.from_array(b, name="b"),
    ]

    nodes = [
        helper.make_node("Sub", ["X", "mean"], ["Xm"]),
        helper.make_node("Div", ["Xm", "scale"], ["Xs"]),
        helper.make_node("Gemm", ["Xs", "W", "b"], ["logits"], transB=1),
        helper.make_node("Softmax", ["logits"], ["proba"], axis=1),
        helper.make_node("ArgMax", ["proba"], ["label"], axis=1, keepdims=0),
    ]

    return helper.make_graph(nodes, "denom_pipeline", [X], [label, proba], initializer=init)


def _build_binary_onnx(*args, **kwargs):  # type: ignore[no-untyped-def]
    pipeline = args[0]
    D = kwargs["D"]
    helper = kwargs["helper"]
    numpy_helper = kwargs["numpy_helper"]
    TensorProto = kwargs["TensorProto"]

    scaler = pipeline.scaler
    model = pipeline.model
    w = model.w.astype(np.float32)  # (D,)
    b = np.array([model.b], dtype=np.float32)  # (1,)
    mean = scaler.mean_.astype(np.float32)
    scale = scaler.scale_.astype(np.float32)

    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, D])
    label = helper.make_tensor_value_info("label", TensorProto.INT64, [None])
    proba = helper.make_tensor_value_info("proba", TensorProto.FLOAT, [None, 2])

    init = [
        numpy_helper.from_array(mean, name="mean"),
        numpy_helper.from_array(scale, name="scale"),
        numpy_helper.from_array(w.reshape(1, -1), name="w"),  # (1,D)
        numpy_helper.from_array(b, name="b"),
        numpy_helper.from_array(np.array([1.0], dtype=np.float32), name="one"),
    ]

    nodes = [
        helper.make_node("Sub", ["X", "mean"], ["Xm"]),
        helper.make_node("Div", ["Xm", "scale"], ["Xs"]),
        helper.make_node("Gemm", ["Xs", "w", "b"], ["logit"], transB=1),  # (N,1)
        helper.make_node("Sigmoid", ["logit"], ["p1"]),
        helper.make_node("Sub", ["one", "p1"], ["p0"]),
        helper.make_node("Concat", ["p0", "p1"], ["proba"], axis=1),
        helper.make_node("ArgMax", ["proba"], ["label"], axis=1, keepdims=0),
    ]

    return helper.make_graph(nodes, "counterfeit_pipeline", [X], [label, proba], initializer=init)

