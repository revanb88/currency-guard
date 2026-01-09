from __future__ import annotations

import argparse
from pathlib import Path

from currency_guard.config import load_config, parse_paths
from currency_guard.data.synthetic import SyntheticSpec, generate_synthetic_dataset
from currency_guard.logging_utils import setup_logging
from currency_guard.utils.paths import repo_root_from_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config (e.g., configs/train.yaml)")
    args = parser.parse_args()

    repo_root = repo_root_from_file(__file__)
    cfg = load_config(repo_root / args.config)
    setup_logging(cfg)
    paths = parse_paths(cfg, repo_root=repo_root)

    sd = cfg["synthetic_data"]
    spec = SyntheticSpec(
        seed=int(sd["seed"]),
        denominations=[int(x) for x in sd["denominations"]],
        images_per_denom=int(sd["images_per_denom"]),
        image_size=(int(sd["image_size"][0]), int(sd["image_size"][1])),
        counterfeit_rate=float(sd["counterfeit_rate"]),
    )

    paths.synth_dir.mkdir(parents=True, exist_ok=True)
    generate_synthetic_dataset(paths.synth_dir, spec)


if __name__ == "__main__":
    main()

