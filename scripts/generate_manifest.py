#!/usr/bin/env python
"""Generate sample manifest and directory structure for real data collection.

This script:
  1. Creates the standard folder structure for real data collection.
  2. Generates a sample manifest CSV with example entries.
  3. Validates an existing directory and creates manifest from it.

Usage:
    # Create empty directory structure for data collection
    python scripts/generate_manifest.py --create-structure

    # Scan existing directory and generate manifest
    python scripts/generate_manifest.py --scan data/raw --output data/raw/manifest.csv

    # Generate sample manifest with example entries
    python scripts/generate_manifest.py --sample --output data/raw/sample_manifest.csv

    # Validate existing manifest
    python scripts/generate_manifest.py --validate data/raw/manifest.csv
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from currency_guard.data.manifest import (
    SUPPORTED_CURRENCIES,
    SUPPORTED_DENOMINATIONS,
    Authenticity,
    CounterfeitType,
    LightingCondition,
    Manifest,
    ManifestEntry,
    validate_manifest,
)
from currency_guard.logging_utils import setup_logging
from currency_guard.utils.paths import repo_root_from_file

log = logging.getLogger(__name__)


# Standard folder structure
FOLDER_STRUCTURE = """
data/raw/
├── <currency>/          # e.g., INR, USD
│   ├── <denomination>/  # e.g., 10, 20, 50, 100, 200
│   │   ├── authentic/
│   │   │   ├── <device>/     # e.g., iphone14, pixel7, scanner
│   │   │   │   ├── daylight/
│   │   │   │   ├── indoor/
│   │   │   │   ├── flash/
│   │   │   │   └── lowlight/
│   │   │   └── ...
│   │   └── counterfeit/
│   │       ├── <device>/
│   │       │   ├── daylight/
│   │       │   └── ...
│   │       └── ...
│   └── ...
└── manifest.csv
"""


def create_directory_structure(
    data_root: Path,
    currencies: list[str] | None = None,
    denominations: dict[str, list[int]] | None = None,
    devices: list[str] | None = None,
    lightings: list[str] | None = None,
) -> None:
    """Create the standard directory structure for data collection.

    Args:
        data_root: Root directory (e.g., data/raw/).
        currencies: List of currency codes to create.
        denominations: Dict mapping currency to denomination list.
        devices: List of device identifiers.
        lightings: List of lighting conditions.
    """
    currencies = currencies or ["INR"]
    denominations = denominations or {"INR": [10, 20, 50, 100, 200]}
    devices = devices or ["iphone14", "pixel7", "scanner", "unknown"]
    lightings = lightings or ["daylight", "indoor", "flash", "lowlight"]

    log.info("Creating directory structure at %s", data_root)
    data_root.mkdir(parents=True, exist_ok=True)

    for currency in currencies:
        denoms = denominations.get(currency, [100])
        for denom in denoms:
            for auth in ["authentic", "counterfeit"]:
                for device in devices:
                    for lighting in lightings:
                        dir_path = (
                            data_root
                            / currency
                            / str(denom)
                            / auth
                            / device
                            / lighting
                        )
                        dir_path.mkdir(parents=True, exist_ok=True)

    # Create README
    readme_path = data_root / "README.md"
    readme_content = f"""# Currency Note Dataset

## Folder Convention

{FOLDER_STRUCTURE}

## Adding Real Data

1. **Organize images** into the folder structure:
   - `<currency>/<denomination>/<authentic|counterfeit>/<device>/<lighting>/`
   - Example: `INR/100/authentic/iphone14/daylight/IMG_001.jpg`

2. **Generate manifest** from directory:
   ```bash
   python scripts/generate_manifest.py --scan data/raw --output data/raw/manifest.csv
   ```

3. **Validate manifest**:
   ```bash
   python scripts/generate_manifest.py --validate data/raw/manifest.csv
   ```

## Image Requirements

- **Format**: JPEG or PNG
- **Resolution**: Minimum 640x480, recommended 1280x720+
- **Orientation**: Note should be roughly aligned (not upside down)
- **Quality**: In-focus, good lighting, no heavy occlusions

## Labeling Guidelines

- **authentic**: Genuine currency notes
- **counterfeit**: Known fake notes (for research only)

### Counterfeit Types (if known):
- `scan_print`: Scanned and printed
- `inkjet`: Inkjet printer
- `laser`: Laser printer
- `offset`: Offset printing
- `washed`: Washed/bleached notes
- `altered_denomination`: Denomination altered

## Metadata Fields

| Field | Description | Required |
|-------|-------------|----------|
| image_path | Relative path to image | Yes |
| currency | ISO 4217 code (e.g., INR) | Yes |
| denomination | Note value (e.g., 100) | Yes |
| authenticity | authentic/counterfeit | Yes |
| device | Capture device | Yes |
| lighting | Lighting condition | Yes |
| counterfeit_type | Type of counterfeit | No |
| quality | Image quality 1-5 | No |
| notes | Additional notes | No |

## Privacy & Legal

- Do NOT include personally identifiable information in images
- Ensure compliance with local laws regarding currency images
- Counterfeit data should only be used for authorized research
"""
    readme_path.write_text(readme_content)
    log.info("Created README at %s", readme_path)

    log.info("Directory structure created. Add images to the appropriate folders.")


def generate_sample_manifest(output_path: Path, num_samples: int = 20) -> Manifest:
    """Generate a sample manifest with example entries.

    This creates placeholder entries showing the expected format.
    The actual image files do not exist - this is for demonstration.

    Args:
        output_path: Output path for manifest CSV.
        num_samples: Number of sample entries to generate.

    Returns:
        Generated manifest.
    """
    import random

    random.seed(42)

    entries: list[ManifestEntry] = []

    currencies = ["INR"]
    denominations = {"INR": [10, 20, 50, 100, 200]}
    devices = ["iphone14", "pixel7", "samsung_s23", "scanner_flatbed"]
    lightings = list(LightingCondition)
    lightings = [l for l in lightings if l != LightingCondition.UNKNOWN]

    for i in range(num_samples):
        currency = random.choice(currencies)
        denom = random.choice(denominations[currency])
        auth = random.choice([Authenticity.AUTHENTIC, Authenticity.COUNTERFEIT])
        device = random.choice(devices)
        lighting = random.choice(lightings)

        # Counterfeit type for counterfeit notes
        if auth == Authenticity.COUNTERFEIT:
            cf_type = random.choice([
                CounterfeitType.SCAN_PRINT,
                CounterfeitType.INKJET,
                CounterfeitType.UNKNOWN,
            ])
        else:
            cf_type = CounterfeitType.NONE

        # Construct path following convention
        auth_str = "authentic" if auth == Authenticity.AUTHENTIC else "counterfeit"
        image_name = f"IMG_{i:04d}.jpg"
        image_path = f"{currency}/{denom}/{auth_str}/{device}/{lighting.value}/{image_name}"

        entry = ManifestEntry(
            image_path=image_path,
            currency=currency,
            denomination=denom,
            authenticity=auth,
            device=device,
            lighting=lighting,
            counterfeit_type=cf_type,
            quality=random.randint(3, 5),
            notes="Sample entry - image does not exist",
        )
        entries.append(entry)

    manifest = Manifest(entries=entries, data_root=output_path.parent)
    manifest.to_csv(output_path)

    log.info("Generated sample manifest with %d entries at %s", len(entries), output_path)
    return manifest


def scan_directory_and_create_manifest(
    data_root: Path,
    output_path: Path,
    pattern: str = "**/*.jpg",
) -> Manifest:
    """Scan directory and create manifest from folder structure.

    Args:
        data_root: Root directory to scan.
        output_path: Output path for manifest CSV.
        pattern: Glob pattern for image files.

    Returns:
        Generated manifest.
    """
    # Also scan for PNG files
    patterns = ["**/*.jpg", "**/*.jpeg", "**/*.png", "**/*.JPG", "**/*.JPEG", "**/*.PNG"]

    all_entries: list[ManifestEntry] = []
    errors: list[str] = []

    for pat in patterns:
        for path in sorted(data_root.glob(pat)):
            if not path.is_file():
                continue
            try:
                entry = ManifestEntry.from_path(path, data_root)
                all_entries.append(entry)
            except (ValueError, IndexError) as e:
                errors.append(f"{path}: {e}")

    if errors:
        log.warning("Scan errors (%d):", len(errors))
        for err in errors[:10]:
            log.warning("  %s", err)
        if len(errors) > 10:
            log.warning("  ... and %d more", len(errors) - 10)

    manifest = Manifest(entries=all_entries, data_root=data_root)
    manifest.to_csv(output_path)

    # Print statistics
    stats = manifest.statistics()
    log.info("Manifest statistics:")
    log.info("  Total images: %d", stats["total"])
    log.info("  By currency: %s", stats["by_currency"])
    log.info("  By denomination: %s", stats["by_denomination"])
    log.info("  By authenticity: %s", stats["by_authenticity"])
    log.info("  By device: %s", stats["by_device"])

    return manifest


def validate_manifest_file(manifest_path: Path) -> bool:
    """Validate a manifest file.

    Args:
        manifest_path: Path to manifest CSV.

    Returns:
        True if valid, False otherwise.
    """
    manifest = Manifest.from_csv(manifest_path)
    errors = validate_manifest(manifest, manifest.data_root)

    if errors:
        log.error("Validation failed with %d errors:", len(errors))
        for err in errors[:20]:
            log.error("  %s", err)
        if len(errors) > 20:
            log.error("  ... and %d more", len(errors) - 20)
        return False
    else:
        log.info("Manifest is valid! %d entries", len(manifest))
        stats = manifest.statistics()
        log.info("Statistics: %s", stats)
        return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate and validate dataset manifests",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Folder Convention:
{FOLDER_STRUCTURE}

Examples:
  # Create directory structure for data collection
  python scripts/generate_manifest.py --create-structure

  # Scan existing directory and generate manifest
  python scripts/generate_manifest.py --scan data/raw --output data/raw/manifest.csv

  # Generate sample manifest (for reference)
  python scripts/generate_manifest.py --sample --output data/raw/sample_manifest.csv

  # Validate existing manifest
  python scripts/generate_manifest.py --validate data/raw/manifest.csv
""",
    )

    parser.add_argument(
        "--create-structure",
        action="store_true",
        help="Create standard directory structure for data collection",
    )
    parser.add_argument(
        "--scan",
        type=Path,
        metavar="DIR",
        help="Scan directory and create manifest from folder structure",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Generate sample manifest with example entries",
    )
    parser.add_argument(
        "--validate",
        type=Path,
        metavar="MANIFEST",
        help="Validate existing manifest file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        metavar="PATH",
        help="Output path for manifest CSV",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Data root directory (default: data/raw)",
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging({"logging": {"level": "INFO"}})

    repo_root = repo_root_from_file(__file__)
    data_root = args.data_root or repo_root / "data" / "raw"

    if args.create_structure:
        create_directory_structure(data_root)

    elif args.scan:
        output = args.output or (args.scan / "manifest.csv")
        scan_directory_and_create_manifest(args.scan, output)

    elif args.sample:
        output = args.output or (data_root / "sample_manifest.csv")
        generate_sample_manifest(output)

    elif args.validate:
        success = validate_manifest_file(args.validate)
        raise SystemExit(0 if success else 1)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
