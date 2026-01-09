#!/usr/bin/env python
"""Train CNN models for denomination classification and authenticity scoring.

Usage:
    python scripts/train_cnn.py --config configs/train.yaml --model denom
    python scripts/train_cnn.py --config configs/train.yaml --model auth
    python scripts/train_cnn.py --config configs/train.yaml --model both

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
    parser = argparse.ArgumentParser(description="Train CNN models")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument(
        "--model",
        choices=["denom", "auth", "both"],
        default="both",
        help="Which model(s) to train",
    )
    parser.add_argument("--device", default="cpu", help="Training device (cpu/cuda)")
    args = parser.parse_args()

    repo_root = repo_root_from_file(__file__)
    cfg = load_config(repo_root / args.config)
    setup_logging(cfg)
    paths = parse_paths(cfg, repo_root=repo_root)

    # Import torch-dependent modules
    try:
        from currency_guard.ml.cnn_models import (
            CNNConfig,
            TrainingConfig,
            evaluate_auth_model,
            evaluate_denom_model,
            save_model,
            train_auth_model,
            train_denom_model,
        )
    except ImportError as e:
        log.error("PyTorch required. Install with: pip install torch torchvision")
        raise SystemExit(1) from e

    # Load dataset
    log.info("Loading dataset from %s", paths.synth_dir)
    items = read_labels_csv(paths.synth_dir)
    if not items:
        raise ValueError(f"No labeled examples found in {paths.synth_dir}")

    # Load images and labels
    log.info("Loading %d images...", len(items))
    images = [load_rgb(it.path) for it in items]
    denom_labels = [it.denomination for it in items]
    auth_labels = [it.counterfeit for it in items]

    # Map denomination values to class indices
    denoms = tuple(sorted(set(denom_labels)))
    denom_to_idx = {d: i for i, d in enumerate(denoms)}
    denom_idx_labels = [denom_to_idx[d] for d in denom_labels]

    log.info("Denominations: %s", denoms)
    log.info("Class distribution: %s", {d: denom_labels.count(d) for d in denoms})

    # Train/val split
    train_cfg = cfg.get("train", {})
    test_size = float(train_cfg.get("test_size", 0.2))
    random_state = int(train_cfg.get("random_state", 7))

    rng = np.random.default_rng(random_state)
    indices = np.arange(len(items))
    rng.shuffle(indices)
    n_val = max(1, int(len(items) * test_size))
    val_indices = indices[:n_val]
    train_indices = indices[n_val:]

    # Prepare data tuples
    train_denom_data = [(images[i], denom_idx_labels[i]) for i in train_indices]
    val_denom_data = [(images[i], denom_idx_labels[i]) for i in val_indices]
    train_auth_data = [(images[i], auth_labels[i]) for i in train_indices]
    val_auth_data = [(images[i], auth_labels[i]) for i in val_indices]

    log.info("Train: %d samples, Val: %d samples", len(train_indices), len(val_indices))

    # CNN config from YAML
    cnn_cfg = cfg.get("cnn", {})
    config = CNNConfig(
        input_size=(
            int(cnn_cfg.get("input_height", 64)),
            int(cnn_cfg.get("input_width", 128)),
        ),
        base_channels=int(cnn_cfg.get("base_channels", 32)),
        num_blocks=int(cnn_cfg.get("num_blocks", 3)),
        dropout=float(cnn_cfg.get("dropout", 0.3)),
    )

    train_config = TrainingConfig(
        epochs=int(cnn_cfg.get("epochs", 50)),
        batch_size=int(cnn_cfg.get("batch_size", 32)),
        learning_rate=float(cnn_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(cnn_cfg.get("weight_decay", 1e-4)),
        lr_scheduler=str(cnn_cfg.get("lr_scheduler", "cosine")),
        early_stopping_patience=int(cnn_cfg.get("early_stopping_patience", 10)),
    )

    artifacts_dir = paths.artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # Train denomination model
    if args.model in ("denom", "both"):
        log.info("=" * 60)
        log.info("Training Denomination CNN...")
        log.info("=" * 60)

        denom_model, denom_history = train_denom_model(
            train_data=train_denom_data,
            val_data=val_denom_data,
            config=config,
            train_config=train_config,
            denominations=denoms,
            device=args.device,
        )

        # Save model
        denom_path = artifacts_dir / "denom_cnn.pt"
        save_model(
            denom_model,
            denom_path,
            config=config,
            metadata={"history": denom_history, "denominations": denoms},
        )

        # Evaluate
        test_data = [(images[i], denom_idx_labels[i]) for i in val_indices]
        metrics = evaluate_denom_model(denom_model, test_data, device=args.device)
        log.info("Denom CNN metrics: %s", json.dumps(metrics, indent=2))

        # Save metrics
        metrics_path = artifacts_dir / "denom_cnn_metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2))

    # Train authenticity model
    if args.model in ("auth", "both"):
        log.info("=" * 60)
        log.info("Training Authenticity CNN...")
        log.info("=" * 60)

        auth_model, auth_history = train_auth_model(
            train_data=train_auth_data,
            val_data=val_auth_data,
            config=config,
            train_config=train_config,
            device=args.device,
        )

        # Save model
        auth_path = artifacts_dir / "auth_cnn.pt"
        save_model(
            auth_model,
            auth_path,
            config=config,
            metadata={"history": auth_history},
        )

        # Evaluate
        test_data = [(images[i], auth_labels[i]) for i in val_indices]
        metrics = evaluate_auth_model(auth_model, test_data, device=args.device)
        log.info("Auth CNN metrics: %s", json.dumps(metrics, indent=2))

        # Save metrics
        metrics_path = artifacts_dir / "auth_cnn_metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2))

    log.info("Training complete. Artifacts saved to %s", artifacts_dir)


if __name__ == "__main__":
    main()
