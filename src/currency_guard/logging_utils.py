from __future__ import annotations

import logging
import sys
from typing import Any


def setup_logging(cfg: dict[str, Any]) -> None:
    """Configure logging for CLI scripts."""
    level = str(cfg.get("logging", {}).get("level", "INFO")).upper()
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
        stream=sys.stdout,
    )

