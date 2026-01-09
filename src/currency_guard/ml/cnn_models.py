"""PyTorch CNN models for denomination classification and authenticity scoring.

This module provides:
  - SimpleCNN: Lightweight CNN architecture for both tasks.
  - DenomCNN: Denomination classifier using SimpleCNN backbone.
  - AuthCNN: Authenticity scorer using SimpleCNN backbone.
  - Training and evaluation utilities.

Requires: pip install torch torchvision
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

# Lazy import torch to make it optional
_torch_available = False
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _torch_available = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


def _check_torch() -> None:
    """Raise error if torch is not available."""
    if not _torch_available:
        raise ImportError(
            "PyTorch is required for CNN models. Install with: pip install torch torchvision"
        )


# ---------------------------------------------------------------------------
# Model Configuration
# ---------------------------------------------------------------------------


@dataclass
class CNNConfig:
    """Configuration for CNN models.

    Attributes:
        input_size: Input image size (H, W).
        in_channels: Number of input channels (3 for RGB).
        base_channels: Base number of filters (doubled at each stage).
        num_blocks: Number of conv blocks.
        dropout: Dropout rate for regularization.
    """

    input_size: tuple[int, int] = (64, 128)  # (H, W)
    in_channels: int = 3
    base_channels: int = 32
    num_blocks: int = 3
    dropout: float = 0.3


@dataclass
class TrainingConfig:
    """Configuration for training.

    Attributes:
        epochs: Number of training epochs.
        batch_size: Training batch size.
        learning_rate: Initial learning rate.
        weight_decay: L2 regularization weight.
        lr_scheduler: Learning rate scheduler type.
        early_stopping_patience: Epochs without improvement before stopping.
    """

    epochs: int = 50
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    lr_scheduler: str = "cosine"  # "cosine", "step", "none"
    early_stopping_patience: int = 10


# ---------------------------------------------------------------------------
# CNN Architecture
# ---------------------------------------------------------------------------


if _torch_available:

    class ConvBlock(nn.Module):
        """Convolutional block: Conv -> BatchNorm -> ReLU -> MaxPool."""

        def __init__(self, in_channels: int, out_channels: int, pool: bool = True):
            super().__init__()
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
            self.bn = nn.BatchNorm2d(out_channels)
            self.pool = nn.MaxPool2d(2) if pool else nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.conv(x)
            x = self.bn(x)
            x = F.relu(x)
            x = self.pool(x)
            return x

    class SimpleCNN(nn.Module):
        """Simple CNN backbone for currency note analysis.

        Architecture:
          - Multiple ConvBlocks with increasing channels.
          - Global average pooling.
          - Fully connected layers for classification.
        """

        def __init__(self, config: CNNConfig, num_classes: int):
            super().__init__()
            self.config = config

            # Build conv blocks
            layers: list[nn.Module] = []
            in_ch = config.in_channels
            out_ch = config.base_channels

            for i in range(config.num_blocks):
                pool = i < config.num_blocks - 1  # No pool on last block
                layers.append(ConvBlock(in_ch, out_ch, pool=pool))
                in_ch = out_ch
                out_ch = min(out_ch * 2, 256)  # Cap at 256 channels

            self.features = nn.Sequential(*layers)

            # Global average pooling
            self.gap = nn.AdaptiveAvgPool2d(1)

            # Classifier head
            self.classifier = nn.Sequential(
                nn.Dropout(config.dropout),
                nn.Linear(in_ch, 128),
                nn.ReLU(),
                nn.Dropout(config.dropout),
                nn.Linear(128, num_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.features(x)
            x = self.gap(x)
            x = x.view(x.size(0), -1)
            x = self.classifier(x)
            return x

        def extract_features(self, x: torch.Tensor) -> torch.Tensor:
            """Extract feature embeddings before classifier."""
            x = self.features(x)
            x = self.gap(x)
            x = x.view(x.size(0), -1)
            return x

    class DenomCNN(nn.Module):
        """Denomination classifier using SimpleCNN.

        Input: RGB image (B, 3, H, W)
        Output: Class logits (B, num_classes)
        """

        def __init__(
            self,
            config: CNNConfig,
            num_classes: int = 5,
            denominations: tuple[int, ...] = (10, 20, 50, 100, 200),
        ):
            super().__init__()
            self.backbone = SimpleCNN(config, num_classes)
            self.denominations = denominations
            self.num_classes = num_classes

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.backbone(x)

        def predict_with_confidence(
            self, x: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Predict denomination with confidence.

            Returns:
                Tuple of (predicted_class, confidence).
            """
            logits = self.forward(x)
            probs = F.softmax(logits, dim=1)
            confidence, predicted = probs.max(dim=1)
            return predicted, confidence

    class AuthCNN(nn.Module):
        """Authenticity scorer using SimpleCNN for binary classification.

        Input: RGB image (B, 3, H, W)
        Output: Risk score (B, 1) in [0, 1]
        """

        def __init__(self, config: CNNConfig):
            super().__init__()
            self.backbone = SimpleCNN(config, num_classes=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            logits = self.backbone(x)
            return torch.sigmoid(logits)

        def predict_risk(self, x: torch.Tensor) -> torch.Tensor:
            """Predict counterfeit risk score."""
            return self.forward(x).squeeze(1)

else:
    # Stubs when torch is not available
    class SimpleCNN:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _check_torch()

    class DenomCNN:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _check_torch()

    class AuthCNN:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _check_torch()


# ---------------------------------------------------------------------------
# Model I/O
# ---------------------------------------------------------------------------


def save_model(
    model: Any,
    path: Path,
    config: CNNConfig | None = None,
    metadata: dict | None = None,
) -> None:
    """Save PyTorch model to file.

    Args:
        model: PyTorch model to save.
        path: Output path (.pt or .pth).
        config: Model configuration.
        metadata: Additional metadata (e.g., training info).
    """
    _check_torch()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "state_dict": model.state_dict(),
        "config": config,
        "metadata": metadata or {},
    }

    # Include model-specific attributes
    if hasattr(model, "denominations"):
        checkpoint["denominations"] = model.denominations
    if hasattr(model, "num_classes"):
        checkpoint["num_classes"] = model.num_classes

    torch.save(checkpoint, path)
    log.info("Saved model to %s", path)


def load_denom_model(path: Path, device: str = "cpu") -> "DenomCNN":
    """Load DenomCNN from checkpoint.

    Args:
        path: Path to checkpoint file.
        device: Device to load model on ("cpu" or "cuda").

    Returns:
        Loaded DenomCNN model.
    """
    _check_torch()
    checkpoint = torch.load(path, map_location=device, weights_only=False)

    config = checkpoint.get("config", CNNConfig())
    num_classes = checkpoint.get("num_classes", 5)
    denominations = checkpoint.get("denominations", (10, 20, 50, 100, 200))

    model = DenomCNN(config, num_classes, denominations)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    log.info("Loaded DenomCNN from %s", path)
    return model


def load_auth_model(path: Path, device: str = "cpu") -> "AuthCNN":
    """Load AuthCNN from checkpoint.

    Args:
        path: Path to checkpoint file.
        device: Device to load model on ("cpu" or "cuda").

    Returns:
        Loaded AuthCNN model.
    """
    _check_torch()
    checkpoint = torch.load(path, map_location=device, weights_only=False)

    config = checkpoint.get("config", CNNConfig())

    model = AuthCNN(config)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    log.info("Loaded AuthCNN from %s", path)
    return model


# ---------------------------------------------------------------------------
# Training Utilities
# ---------------------------------------------------------------------------


def train_denom_model(
    train_data: list[tuple[np.ndarray, int]],
    val_data: list[tuple[np.ndarray, int]] | None = None,
    config: CNNConfig | None = None,
    train_config: TrainingConfig | None = None,
    denominations: tuple[int, ...] = (10, 20, 50, 100, 200),
    device: str = "cpu",
) -> tuple["DenomCNN", dict]:
    """Train denomination classifier.

    Args:
        train_data: List of (image, label_idx) tuples. Images are (H,W,3) float32 [0,1].
        val_data: Optional validation data.
        config: CNN architecture config.
        train_config: Training hyperparameters.
        denominations: Denomination values.
        device: Training device.

    Returns:
        Tuple of (trained_model, training_history).
    """
    _check_torch()

    config = config or CNNConfig()
    train_config = train_config or TrainingConfig()
    num_classes = len(denominations)

    # Create model
    model = DenomCNN(config, num_classes, denominations)
    model.to(device)

    # Create data loaders
    train_loader = _create_data_loader(train_data, train_config.batch_size, shuffle=True)
    val_loader = _create_data_loader(val_data, train_config.batch_size) if val_data else None

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )

    # Learning rate scheduler
    scheduler = _create_scheduler(optimizer, train_config, len(train_loader))

    # Training loop
    history: dict[str, list[float]] = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    best_state = None
    patience_counter = 0

    for epoch in range(train_config.epochs):
        # Train
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            train_correct += (predicted == labels).sum().item()
            train_total += images.size(0)

        if scheduler:
            scheduler.step()

        train_loss /= train_total
        train_acc = train_correct / train_total
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)

        # Validate
        if val_loader:
            model.eval()
            val_loss, val_correct, val_total = 0.0, 0, 0

            with torch.no_grad():
                for images, labels in val_loader:
                    images = images.to(device)
                    labels = labels.to(device)
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                    val_loss += loss.item() * images.size(0)
                    _, predicted = outputs.max(1)
                    val_correct += (predicted == labels).sum().item()
                    val_total += images.size(0)

            val_loss /= val_total
            val_acc = val_correct / val_total
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            # Early stopping
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = model.state_dict().copy()
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= train_config.early_stopping_patience:
                log.info("Early stopping at epoch %d", epoch + 1)
                break

            log.info(
                "Epoch %d/%d: train_loss=%.4f, train_acc=%.4f, val_loss=%.4f, val_acc=%.4f",
                epoch + 1, train_config.epochs, train_loss, train_acc, val_loss, val_acc,
            )
        else:
            log.info(
                "Epoch %d/%d: train_loss=%.4f, train_acc=%.4f",
                epoch + 1, train_config.epochs, train_loss, train_acc,
            )

    # Restore best model
    if best_state:
        model.load_state_dict(best_state)

    model.eval()
    return model, history


def train_auth_model(
    train_data: list[tuple[np.ndarray, int]],
    val_data: list[tuple[np.ndarray, int]] | None = None,
    config: CNNConfig | None = None,
    train_config: TrainingConfig | None = None,
    device: str = "cpu",
) -> tuple["AuthCNN", dict]:
    """Train authenticity scorer (binary classification).

    Args:
        train_data: List of (image, label) tuples. Labels: 0=authentic, 1=counterfeit.
        val_data: Optional validation data.
        config: CNN architecture config.
        train_config: Training hyperparameters.
        device: Training device.

    Returns:
        Tuple of (trained_model, training_history).
    """
    _check_torch()

    config = config or CNNConfig()
    train_config = train_config or TrainingConfig()

    # Create model
    model = AuthCNN(config)
    model.to(device)

    # Create data loaders
    train_loader = _create_data_loader(train_data, train_config.batch_size, shuffle=True)
    val_loader = _create_data_loader(val_data, train_config.batch_size) if val_data else None

    # Loss and optimizer (weighted for class imbalance)
    criterion = nn.BCELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )

    scheduler = _create_scheduler(optimizer, train_config, len(train_loader))

    # Training loop
    history: dict[str, list[float]] = {"train_loss": [], "train_auc": [], "val_loss": [], "val_auc": []}
    best_val_auc = 0.0
    best_state = None
    patience_counter = 0

    for epoch in range(train_config.epochs):
        model.train()
        train_loss = 0.0
        train_preds: list[float] = []
        train_labels: list[int] = []

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.float().to(device)

            optimizer.zero_grad()
            outputs = model(images).squeeze(1)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            train_preds.extend(outputs.detach().cpu().numpy().tolist())
            train_labels.extend(labels.cpu().numpy().astype(int).tolist())

        if scheduler:
            scheduler.step()

        train_loss /= len(train_labels)
        train_auc = _compute_auc(train_labels, train_preds)
        history["train_loss"].append(train_loss)
        history["train_auc"].append(train_auc)

        # Validate
        if val_loader:
            model.eval()
            val_loss = 0.0
            val_preds: list[float] = []
            val_labels: list[int] = []

            with torch.no_grad():
                for images, labels in val_loader:
                    images = images.to(device)
                    labels = labels.float().to(device)
                    outputs = model(images).squeeze(1)
                    loss = criterion(outputs, labels)

                    val_loss += loss.item() * images.size(0)
                    val_preds.extend(outputs.cpu().numpy().tolist())
                    val_labels.extend(labels.cpu().numpy().astype(int).tolist())

            val_loss /= len(val_labels)
            val_auc = _compute_auc(val_labels, val_preds)
            history["val_loss"].append(val_loss)
            history["val_auc"].append(val_auc)

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_state = model.state_dict().copy()
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= train_config.early_stopping_patience:
                log.info("Early stopping at epoch %d", epoch + 1)
                break

            log.info(
                "Epoch %d/%d: train_loss=%.4f, train_auc=%.4f, val_loss=%.4f, val_auc=%.4f",
                epoch + 1, train_config.epochs, train_loss, train_auc, val_loss, val_auc,
            )
        else:
            log.info(
                "Epoch %d/%d: train_loss=%.4f, train_auc=%.4f",
                epoch + 1, train_config.epochs, train_loss, train_auc,
            )

    if best_state:
        model.load_state_dict(best_state)

    model.eval()
    return model, history


def _create_data_loader(
    data: list[tuple[np.ndarray, int]] | None,
    batch_size: int,
    shuffle: bool = False,
) -> Any:
    """Create PyTorch DataLoader from numpy data."""
    if data is None or len(data) == 0:
        return None

    # Convert to tensors
    images = torch.stack([
        torch.from_numpy(img.transpose(2, 0, 1))  # HWC -> CHW
        for img, _ in data
    ])
    labels = torch.tensor([label for _, label in data], dtype=torch.long)

    dataset = torch.utils.data.TensorDataset(images, labels)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def _create_scheduler(
    optimizer: Any,
    config: TrainingConfig,
    steps_per_epoch: int,
) -> Any:
    """Create learning rate scheduler."""
    if config.lr_scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.epochs
        )
    elif config.lr_scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=config.epochs // 3, gamma=0.1
        )
    return None


def _compute_auc(labels: list[int], scores: list[float]) -> float:
    """Compute AUC-ROC score."""
    if len(set(labels)) < 2:
        return 0.5  # Undefined for single class

    # Simple AUC computation using ranking
    pairs = list(zip(scores, labels))
    pairs.sort(key=lambda x: x[0], reverse=True)

    n_pos = sum(labels)
    n_neg = len(labels) - n_pos

    if n_pos == 0 or n_neg == 0:
        return 0.5

    auc = 0.0
    tp = 0
    for score, label in pairs:
        if label == 1:
            tp += 1
        else:
            auc += tp

    return auc / (n_pos * n_neg)


# ---------------------------------------------------------------------------
# Evaluation Utilities
# ---------------------------------------------------------------------------


def evaluate_denom_model(
    model: "DenomCNN",
    test_data: list[tuple[np.ndarray, int]],
    device: str = "cpu",
) -> dict[str, float]:
    """Evaluate denomination classifier.

    Args:
        model: Trained DenomCNN.
        test_data: List of (image, label_idx) tuples.
        device: Evaluation device.

    Returns:
        Dictionary with metrics: accuracy, top3_accuracy, per_class_accuracy.
    """
    _check_torch()
    model.eval()
    model.to(device)

    test_loader = _create_data_loader(test_data, batch_size=32)
    if test_loader is None:
        return {"accuracy": 0.0, "top3_accuracy": 0.0}

    correct = 0
    top3_correct = 0
    total = 0
    class_correct: dict[int, int] = {}
    class_total: dict[int, int] = {}

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)

            _, predicted = outputs.max(1)
            correct += (predicted == labels).sum().item()

            _, top3_preds = outputs.topk(min(3, outputs.size(1)), dim=1)
            for i, label in enumerate(labels):
                if label in top3_preds[i]:
                    top3_correct += 1
                class_total[label.item()] = class_total.get(label.item(), 0) + 1
                if predicted[i] == label:
                    class_correct[label.item()] = class_correct.get(label.item(), 0) + 1

            total += images.size(0)

    metrics = {
        "accuracy": correct / total if total > 0 else 0.0,
        "top3_accuracy": top3_correct / total if total > 0 else 0.0,
    }

    # Per-class accuracy
    for cls in class_total:
        metrics[f"class_{cls}_accuracy"] = (
            class_correct.get(cls, 0) / class_total[cls]
            if class_total[cls] > 0
            else 0.0
        )

    return metrics


def evaluate_auth_model(
    model: "AuthCNN",
    test_data: list[tuple[np.ndarray, int]],
    device: str = "cpu",
    threshold: float = 0.5,
) -> dict[str, float]:
    """Evaluate authenticity scorer.

    Args:
        model: Trained AuthCNN.
        test_data: List of (image, label) tuples. Labels: 0=authentic, 1=counterfeit.
        device: Evaluation device.
        threshold: Classification threshold for binary prediction.

    Returns:
        Dictionary with metrics: auc, accuracy, precision, recall, f1.
    """
    _check_torch()
    model.eval()
    model.to(device)

    test_loader = _create_data_loader(test_data, batch_size=32)
    if test_loader is None:
        return {"auc": 0.0, "accuracy": 0.0}

    all_preds: list[float] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images).squeeze(1)
            all_preds.extend(outputs.cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())

    # Compute metrics
    auc = _compute_auc(all_labels, all_preds)

    # Binary predictions
    binary_preds = [1 if p >= threshold else 0 for p in all_preds]
    tp = sum(1 for p, l in zip(binary_preds, all_labels) if p == 1 and l == 1)
    fp = sum(1 for p, l in zip(binary_preds, all_labels) if p == 1 and l == 0)
    fn = sum(1 for p, l in zip(binary_preds, all_labels) if p == 0 and l == 1)
    tn = sum(1 for p, l in zip(binary_preds, all_labels) if p == 0 and l == 0)

    accuracy = (tp + tn) / len(all_labels) if all_labels else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "auc": auc,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
