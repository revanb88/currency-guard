from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from currency_guard.data.dataset import load_rgb
from currency_guard.ml.features import featurize_rgb01
from currency_guard.ml.schemas import Prediction

log = logging.getLogger(__name__)


class _ProbaModel(Protocol):
    def predict(self, X: np.ndarray) -> np.ndarray: ...

    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class ModelPaths:
    denom_onnx_path: Path
    denom_joblib_path: Path
    counterfeit_onnx_path: Path
    counterfeit_joblib_path: Path


class CurrencyRecognizer:
    """Inference wrapper that can run from joblib or ONNXRuntime."""

    def __init__(self, paths: ModelPaths, *, use_onnx_if_available: bool = True):
        self._paths = paths
        self._use_onnx_if_available = use_onnx_if_available
        self._denom = self._load_model(kind="denom")
        self._cf = self._load_model(kind="counterfeit")

    @classmethod
    def from_config(cls, cfg: dict[str, Any], repo_root: Path) -> "CurrencyRecognizer":
        inf = cfg.get("inference", {})
        denom = inf.get("denom_model", {})
        cf = inf.get("counterfeit_model", {})
        return cls(
            ModelPaths(
                denom_onnx_path=(repo_root / denom.get("onnx_path", "")).resolve(),
                denom_joblib_path=(repo_root / denom.get("joblib_path", "")).resolve(),
                counterfeit_onnx_path=(repo_root / cf.get("onnx_path", "")).resolve(),
                counterfeit_joblib_path=(repo_root / cf.get("joblib_path", "")).resolve(),
            ),
            use_onnx_if_available=bool(inf.get("use_onnx_if_available", True)),
        )

    def predict_image_path(self, image_path: Path) -> Prediction:
        x = load_rgb(image_path)
        return self.predict_rgb01(x)

    def predict_rgb01(self, x: np.ndarray) -> Prediction:
        feats = featurize_rgb01(x)[None, :].astype(np.float32)

        denom_label, denom_conf = self._predict_denom(feats)
        risk = self._predict_risk(feats)
        return Prediction(
            denomination=int(denom_label),
            denomination_confidence=float(denom_conf),
            counterfeit_risk=float(risk),
        )

    def _load_model(self, *, kind: str) -> Any:
        if kind == "denom":
            onnx_path = self._paths.denom_onnx_path
            joblib_path = self._paths.denom_joblib_path
        elif kind == "counterfeit":
            onnx_path = self._paths.counterfeit_onnx_path
            joblib_path = self._paths.counterfeit_joblib_path
        else:
            raise ValueError(f"Unknown kind: {kind}")

        if self._use_onnx_if_available and onnx_path.exists():
            try:
                import onnxruntime as ort
            except ImportError:  # pragma: no cover
                log.warning("ONNX model exists but onnxruntime is not installed; falling back to joblib")
            else:
                log.info("Loading ONNX model: %s", onnx_path)
                return _OnnxPipeline(ort.InferenceSession(str(onnx_path)))

        if joblib_path.exists():
            log.info("Loading joblib model: %s", joblib_path)
            return pickle.loads(joblib_path.read_bytes())

        raise FileNotFoundError(f"Missing model for {kind}: {onnx_path} / {joblib_path}")

    def _predict_denom(self, feats: np.ndarray) -> tuple[int, float]:
        m = self._denom
        if isinstance(m, _OnnxPipeline):
            pred, proba = m.predict_and_proba(feats)
        else:
            pred = m.predict(feats)
            proba = m.predict_proba(feats)
        label = int(pred[0])
        conf = float(np.max(proba[0]))
        return label, conf

    def _predict_risk(self, feats: np.ndarray) -> float:
        m = self._cf
        if isinstance(m, _OnnxPipeline):
            _, proba = m.predict_and_proba(feats)
        else:
            proba = m.predict_proba(feats)
        return float(proba[0, 1])


class _OnnxPipeline:
    """Minimal ONNX wrapper to mirror sklearn predict/predict_proba behavior."""

    def __init__(self, session: Any):
        self._sess = session
        self._input_name = session.get_inputs()[0].name

    def predict_and_proba(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        outs = self._sess.run(None, {self._input_name: X.astype(np.float32)})
        # skl2onnx usually returns: [label, probabilities]
        if len(outs) < 2:
            raise RuntimeError("Unexpected ONNX outputs (expected label + proba).")
        label = outs[0]
        proba = outs[1]
        return np.asarray(label), np.asarray(proba)

