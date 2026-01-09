from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class StandardScaler:
    mean_: np.ndarray | None = None
    scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0) + 1e-8
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Scaler not fitted")
        return (X - self.mean_) / self.scale_


@dataclass
class SoftmaxClassifier:
    """Simple linear softmax classifier trained with SGD."""

    W: np.ndarray | None = None  # (K, D)
    b: np.ndarray | None = None  # (K,)
    classes_: np.ndarray | None = None  # (K,)

    def fit(self, X: np.ndarray, y: np.ndarray, *, lr: float = 0.1, epochs: int = 50) -> "SoftmaxClassifier":
        classes = np.unique(y)
        K = len(classes)
        N, D = X.shape
        y_idx = np.searchsorted(classes, y)

        rng = np.random.default_rng(7)
        self.W = (0.01 * rng.standard_normal((K, D))).astype(np.float32)
        self.b = np.zeros((K,), dtype=np.float32)
        self.classes_ = classes

        for _ in range(epochs):
            logits = X @ self.W.T + self.b
            probs = _softmax(logits)
            grad = probs
            grad[np.arange(N), y_idx] -= 1.0
            grad /= float(N)
            dW = grad.T @ X
            db = grad.sum(axis=0)
            self.W -= lr * dW.astype(np.float32)
            self.b -= lr * db.astype(np.float32)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.W is None or self.b is None:
            raise RuntimeError("Model not fitted")
        logits = X @ self.W.T + self.b
        return _softmax(logits)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("Model not fitted")
        p = self.predict_proba(X)
        return self.classes_[np.argmax(p, axis=1)]


@dataclass
class LogisticBinaryClassifier:
    """Simple linear logistic regression trained with SGD."""

    w: np.ndarray | None = None  # (D,)
    b: float = 0.0

    def fit(
        self, X: np.ndarray, y: np.ndarray, *, lr: float = 0.1, epochs: int = 80
    ) -> "LogisticBinaryClassifier":
        N, D = X.shape
        rng = np.random.default_rng(7)
        self.w = (0.01 * rng.standard_normal((D,))).astype(np.float32)
        self.b = 0.0

        y = y.astype(np.float32)
        for _ in range(epochs):
            logits = X @ self.w + self.b
            p = _sigmoid(logits)
            # gradients
            err = (p - y) / float(N)
            dw = X.T @ err
            db = float(err.sum())
            self.w -= lr * dw.astype(np.float32)
            self.b -= lr * db
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.w is None:
            raise RuntimeError("Model not fitted")
        p1 = _sigmoid(X @ self.w + self.b).reshape(-1, 1)
        p0 = 1.0 - p1
        return np.concatenate([p0, p1], axis=1).astype(np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)[:, 1]
        return (proba >= 0.5).astype(np.int64)


@dataclass
class Pipeline:
    scaler: StandardScaler
    model: object

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: object) -> "Pipeline":
        self.scaler.fit(X)
        Xt = self.scaler.transform(X)
        # type: ignore[call-arg]
        self.model.fit(Xt, y, **kwargs)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xt = self.scaler.transform(X)
        # type: ignore[misc]
        return self.model.predict(Xt)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xt = self.scaler.transform(X)
        # type: ignore[misc]
        return self.model.predict_proba(Xt)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return (e / np.sum(e, axis=1, keepdims=True)).astype(np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)

