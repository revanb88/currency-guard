"""Console UI utilities for demo output.

Provides formatted console output with:
  - Color-coded results (authentic=green, suspicious=yellow, counterfeit=red)
  - Warning display with severity indicators
  - Reason explanations for counterfeit detection
  - Progress indicators for batch processing
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any

from currency_guard.version import __version__


# ANSI color codes (works in most modern terminals)
class Colors:
    """ANSI color codes for terminal output."""

    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"

    # Foreground colors
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    WHITE = "\033[97m"

    # Background colors
    BG_RED = "\033[41m"
    BG_GREEN = "\033[42m"
    BG_YELLOW = "\033[43m"


def supports_color() -> bool:
    """Check if terminal supports color output."""
    if not hasattr(sys.stdout, "isatty"):
        return False
    if not sys.stdout.isatty():
        return False
    return True


@dataclass
class ConsoleUI:
    """Console UI for demo applications.

    Attributes:
        use_color: Whether to use ANSI color codes.
        verbose: Whether to show detailed output.
        model_version: Model version string to display.
    """

    use_color: bool = True
    verbose: bool = False
    model_version: str = __version__

    def __post_init__(self) -> None:
        if self.use_color and not supports_color():
            self.use_color = False

    def _color(self, text: str, color: str) -> str:
        """Apply color to text if color is enabled."""
        if self.use_color:
            return f"{color}{text}{Colors.RESET}"
        return text

    def header(self, title: str) -> None:
        """Print a header."""
        line = "=" * 60
        print(self._color(line, Colors.CYAN))
        print(self._color(f"  {title}", Colors.BOLD + Colors.CYAN))
        print(self._color(f"  Model Version: {self.model_version}", Colors.DIM))
        print(self._color(line, Colors.CYAN))

    def subheader(self, text: str) -> None:
        """Print a subheader."""
        print(self._color(f"\n--- {text} ---", Colors.BLUE))

    def info(self, message: str) -> None:
        """Print info message."""
        print(self._color(f"ℹ {message}", Colors.BLUE))

    def success(self, message: str) -> None:
        """Print success message."""
        print(self._color(f"✓ {message}", Colors.GREEN))

    def warning(self, message: str) -> None:
        """Print warning message."""
        print(self._color(f"⚠ {message}", Colors.YELLOW))

    def error(self, message: str) -> None:
        """Print error message."""
        print(self._color(f"✗ {message}", Colors.RED))

    def print_prediction(
        self,
        filename: str,
        denomination: int,
        confidence: float,
        risk_score: float,
        warnings: list[dict] | None = None,
        reasons: list[dict] | None = None,
    ) -> None:
        """Print a formatted prediction result.

        Args:
            filename: Source file name.
            denomination: Predicted denomination.
            confidence: Classification confidence.
            risk_score: Counterfeit risk score [0, 1].
            warnings: Quality warnings (list of dicts with 'issue', 'severity', 'message').
            reasons: Counterfeit reasons (list of dicts with 'feature', 'contribution', 'description').
        """
        # Determine risk level and color
        if risk_score < 0.3:
            risk_color = Colors.GREEN
            risk_label = "AUTHENTIC"
            risk_icon = "✓"
        elif risk_score < 0.7:
            risk_color = Colors.YELLOW
            risk_label = "SUSPICIOUS"
            risk_icon = "?"
        else:
            risk_color = Colors.RED
            risk_label = "COUNTERFEIT"
            risk_icon = "✗"

        # File header
        print(f"\n{self._color(filename, Colors.BOLD)}")

        # Denomination
        conf_bar = self._confidence_bar(confidence)
        print(f"  Denomination: {self._color(f'₹{denomination}', Colors.CYAN)} {conf_bar} ({confidence:.1%})")

        # Risk score
        risk_bar = self._risk_bar(risk_score)
        print(f"  Authenticity: {self._color(f'{risk_icon} {risk_label}', risk_color)} {risk_bar} (risk: {risk_score:.2%})")

        # Quality warnings
        if warnings:
            print(f"  {self._color('Quality Warnings:', Colors.YELLOW)}")
            for w in warnings:
                severity = w.get("severity", 0.5)
                issue = w.get("issue", "unknown")
                message = w.get("message", "")
                sev_icon = "⚠" if severity > 0.5 else "○"
                print(f"    {sev_icon} {issue}: {message}")

        # Counterfeit reasons (if suspicious/counterfeit)
        if reasons and risk_score >= 0.3:
            print(f"  {self._color('Risk Factors:', Colors.RED)}")
            for r in reasons:
                feature = r.get("feature", "unknown")
                contribution = r.get("contribution", 0.0)
                description = r.get("description", "")
                contrib_pct = f"{contribution:.0%}" if contribution else ""
                print(f"    • {feature} {contrib_pct}: {description}")

    def _confidence_bar(self, value: float, width: int = 10) -> str:
        """Create a confidence bar."""
        filled = int(value * width)
        empty = width - filled
        if self.use_color:
            return f"[{Colors.GREEN}{'█' * filled}{Colors.DIM}{'░' * empty}{Colors.RESET}]"
        return f"[{'█' * filled}{'░' * empty}]"

    def _risk_bar(self, value: float, width: int = 10) -> str:
        """Create a risk bar (inverse - more is worse)."""
        filled = int(value * width)
        empty = width - filled
        if value < 0.3:
            color = Colors.GREEN
        elif value < 0.7:
            color = Colors.YELLOW
        else:
            color = Colors.RED

        if self.use_color:
            return f"[{color}{'█' * filled}{Colors.DIM}{'░' * empty}{Colors.RESET}]"
        return f"[{'█' * filled}{'░' * empty}]"

    def print_summary(
        self,
        total: int,
        authentic: int,
        suspicious: int,
        counterfeit: int,
        processing_time: float,
    ) -> None:
        """Print batch processing summary.

        Args:
            total: Total images processed.
            authentic: Count classified as authentic.
            suspicious: Count classified as suspicious.
            counterfeit: Count classified as counterfeit.
            processing_time: Total processing time in seconds.
        """
        print(self._color("\n" + "=" * 60, Colors.CYAN))
        print(self._color("  SUMMARY", Colors.BOLD + Colors.CYAN))
        print(self._color("=" * 60, Colors.CYAN))

        print(f"  Total processed: {total}")
        print(f"  {self._color(f'✓ Authentic: {authentic}', Colors.GREEN)}")
        print(f"  {self._color(f'? Suspicious: {suspicious}', Colors.YELLOW)}")
        print(f"  {self._color(f'✗ Counterfeit: {counterfeit}', Colors.RED)}")
        print(f"  Processing time: {processing_time:.2f}s ({total/processing_time:.1f} img/s)")

    def progress(self, current: int, total: int, filename: str = "") -> None:
        """Print progress indicator.

        Args:
            current: Current item number.
            total: Total items.
            filename: Current file being processed.
        """
        pct = current / total * 100
        bar_width = 20
        filled = int(current / total * bar_width)
        bar = f"[{'█' * filled}{'░' * (bar_width - filled)}]"

        # Truncate filename if too long
        if len(filename) > 30:
            filename = "..." + filename[-27:]

        line = f"\r  {bar} {pct:5.1f}% ({current}/{total}) {filename}"
        sys.stdout.write(line.ljust(80))
        sys.stdout.flush()

        if current == total:
            print()  # Newline at end


def print_prediction(result: dict[str, Any], use_color: bool = True) -> None:
    """Convenience function to print a single prediction.

    Args:
        result: Prediction result dictionary.
        use_color: Whether to use color output.
    """
    ui = ConsoleUI(use_color=use_color)
    ui.print_prediction(
        filename=result.get("filename", "unknown"),
        denomination=result.get("denomination", 0),
        confidence=result.get("confidence", 0.0),
        risk_score=result.get("risk_score", 0.0),
        warnings=result.get("warnings"),
        reasons=result.get("reasons"),
    )
