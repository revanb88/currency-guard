from __future__ import annotations

import argparse
from pathlib import Path

from currency_guard.config import load_config
from currency_guard.logging_utils import setup_logging
from currency_guard.ml.infer import CurrencyRecognizer
from currency_guard.utils.paths import repo_root_from_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--config", required=True, help="Path to YAML config (e.g., configs/demo.yaml)")
    args = parser.parse_args()

    repo_root = repo_root_from_file(__file__)
    cfg = load_config(repo_root / Path(args.config))
    setup_logging(cfg)

    rec = CurrencyRecognizer.from_config(cfg, repo_root=repo_root)
    image_path = Path(args.image)
    if not image_path.is_absolute():
        image_path = repo_root / image_path
    pred = rec.predict_image_path(image_path)
    print(
        {
            "denomination": pred.denomination,
            "denomination_confidence": round(pred.denomination_confidence, 4),
            "counterfeit_risk": round(pred.counterfeit_risk, 4),
        }
    )


if __name__ == "__main__":
    main()

