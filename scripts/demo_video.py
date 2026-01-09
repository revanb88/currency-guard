from __future__ import annotations

import argparse
from pathlib import Path

from currency_guard.config import load_config
from currency_guard.logging_utils import setup_logging
from currency_guard.ml.infer import CurrencyRecognizer
from currency_guard.utils.paths import repo_root_from_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config (e.g., configs/demo.yaml)")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    try:
        import cv2
        import numpy as np
    except ImportError as e:
        raise RuntimeError("demo_video requires OpenCV. Install: pip install -e '.[video]'") from e

    repo_root = repo_root_from_file(__file__)
    cfg = load_config(repo_root / Path(args.config))
    setup_logging(cfg)
    rec = CurrencyRecognizer.from_config(cfg, repo_root=repo_root)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera")

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        x = frame_rgb.astype(np.float32) / 255.0
        pred = rec.predict_rgb01(x)

        overlay = (
            f"denom={pred.denomination} "
            f"conf={pred.denomination_confidence:.2f} "
            f"risk={pred.counterfeit_risk:.2f}"
        )
        cv2.putText(frame_bgr, overlay, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 3)
        cv2.putText(frame_bgr, overlay, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1)
        cv2.imshow("Currency Guard (demo)", frame_bgr)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

