from __future__ import annotations

import argparse
from pathlib import Path

from currency_guard.config import load_config, parse_paths
from currency_guard.logging_utils import setup_logging
from currency_guard.ml.train import train_models
from currency_guard.utils.paths import repo_root_from_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config (e.g., configs/train.yaml)")
    args = parser.parse_args()

    repo_root = repo_root_from_file(__file__)
    cfg = load_config(repo_root / Path(args.config))
    setup_logging(cfg)
    paths = parse_paths(cfg, repo_root=repo_root)

    # By default, train on synthetic dataset
    train_models(dataset_dir=paths.synth_dir, artifacts_dir=paths.artifacts_dir, cfg=cfg)


if __name__ == "__main__":
    main()

