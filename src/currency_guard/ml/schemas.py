from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Prediction:
    denomination: int
    denomination_confidence: float
    counterfeit_risk: float  # 0..1

