#!/usr/bin/env python
"""Evaluate trained CNN models.

Usage:
    python scripts/eval_cnn.py --config configs/train.yaml --model denom
    python scripts/eval_cnn.py --config configs/train.yaml --model auth
    python scripts/eval_cnn.py --config configs/train.yaml --model both

Requires: pip install torch torchvision
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from currency_guard.config import load_config, parse_paths
from currency_guard.data.dataset import load_rgb, read_labels_csv
from currency_guard.logging_utils import setup_logging
from currency_guard.utils.paths import repo_root_from_file

log = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CNN models")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument(
        "--model",
        choices=["denom", "auth", "both"],
        default="both",
        help="Which model(s) to evaluate",
    )
    parser.add_argument("--device", default="cpu", help="Device (cpu/cuda)")
    args = parser.parse_args()

    repo_root = repo_root_from_file(__file__)
    cfg = load_config(repo_root / args.config)
    setup_logging(cfg)
    paths = parse_paths(cfg, repo_root=repo_root)

    # Import torch-dependent modules
    try:
        from currency_guard.ml.cnn_models import (
            evaluate_auth_model,
            evaluate_denom_model,
            load_auth_model,
            load_denom_model,
        )
    except ImportError as e:
        log.error("PyTorch required. Install with: pip install torch torchvision")
        raise SystemExit(1) from e

    # Load dataset
    items = read_labels_csv(paths.synth_dir)
    if not items:
        raise ValueError(f"No labeled examples found in {paths.synth_dir}")

    # Load images and labels
    images = [load_rgb(it.path) for it in items]
    denom_labels = [it.denomination for it in items]
    auth_labels = [it.counterfeit for it in items]

    # Map denomination values to class indices
    denoms = tuple(sorted(set(denom_labels)))
    denom_to_idx = {d: i for i, d in enumerate(denoms)}
    denom_idx_labels = [denom_to_idx[d] for d in denom_labels]

    # Use full dataset for evaluation (or load a separate test set)
    train_cfg = cfg.get("train", {})
    test_size = float(train_cfg.get("test_size", 0.2))
    random_state = int(train_cfg.get("random_state", 7))

    rng = np.random.default_rng(random_state)
    indices = np.arange(len(items))
    rng.shuffle(indices)
    n_val = max(1, int(len(items) * test_size))
    test_indices = indices[:n_val]

    test_denom_data = [(images[i], denom_idx_labels[i]) for i in test_indices]
    test_auth_data = [(images[i], auth_labels[i]) for i in test_indices]

    log.info("Evaluating on %d test samples", len(test_indices))

    artifacts_dir = paths.artifacts_dir
    results = {}

    # Evaluate denomination model
    if args.model in ("denom", "both"):
        denom_path = artifacts_dir / "denom_cnn.pt"
        if denom_path.exists():
            log.info("Loading denomination model from %s", denom_path)
            denom_model = load_denom_model(denom_path, device=args.device)
            metrics = evaluate_denom_model(denom_model, test_denom_data, device=args.device)
            results["denom"] = metrics
            log.info("Denomination CNN metrics:")
            for k, v in metrics.items():
                log.info("  %s: %.4f", k, v)
        else:
            log.warning("Denomination model not found at %s", denom_path)

    # Evaluate authenticity model
    if args.model in ("auth", "both"):
        auth_path = artifacts_dir / "auth_cnn.pt"
        if auth_path.exists():
            log.info("Loading authenticity model from %s", auth_path)
            auth_model = load_auth_model(auth_path, device=args.device)
            metrics = evaluate_auth_model(auth_model, test_auth_data, device=args.device)
            results["auth"] = metrics
            log.info("Authenticity CNN metrics:")
            for k, v in metrics.items():
                log.info("  %s: %.4f", k, v)
        else:
            log.warning("Authenticity model not found at %s", auth_path)

    # Save combined results
    if results:
        results_path = artifacts_dir / "cnn_eval_results.json"
        results_path.write_text(json.dumps(results, indent=2))
        log.info("Results saved to %s", results_path)


if __name__ == "__main__":
    main()
