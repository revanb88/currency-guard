from __future__ import annotations

import numpy as np

from currency_guard.cv.preprocess import PreprocessSpec, preprocess_rgb01


def featurize_rgb01(x: np.ndarray) -> np.ndarray:
    """Turn an RGB image into a compact numeric feature vector.

    This is a placeholder for a CNN embedding. It is deliberately simple:
      - resize
      - per-channel color histogram
      - edge magnitude histogram (Sobel-like finite differences)
    """
    x = preprocess_rgb01(x, PreprocessSpec(out_size=(128, 64)))
    feats: list[np.ndarray] = []

    # Color histogram per channel
    for c in range(3):
        h, _ = np.histogram(x[..., c], bins=16, range=(0.0, 1.0), density=True)
        feats.append(h.astype(np.float32))

    # Edge magnitude histogram
    gx = np.diff(x, axis=1, append=x[:, -1:, :])
    gy = np.diff(x, axis=0, append=x[-1:, :, :])
    mag = np.sqrt((gx**2 + gy**2).sum(axis=2))
    eh, _ = np.histogram(mag, bins=16, range=(0.0, 1.5), density=True)
    feats.append(eh.astype(np.float32))

    return np.concatenate(feats, axis=0)

