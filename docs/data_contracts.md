# Data Contracts & Dataset Pipeline

## Folder Convention

Real data should follow this directory structure:

```
data/raw/
├── <currency>/              # ISO 4217 code (INR, USD, EUR)
│   ├── <denomination>/      # Note value (10, 20, 50, 100, 200)
│   │   ├── authentic/
│   │   │   ├── <device>/    # Capture device (iphone14, pixel7, scanner)
│   │   │   │   ├── daylight/
│   │   │   │   ├── indoor/
│   │   │   │   ├── flash/
│   │   │   │   └── lowlight/
│   │   │   └── ...
│   │   └── counterfeit/
│   │       └── ...
│   └── ...
└── manifest.csv
```

### Example Paths

```
data/raw/INR/100/authentic/iphone14/daylight/IMG_0001.jpg
data/raw/INR/50/counterfeit/pixel7/indoor/scan_0042.png
data/raw/USD/20/authentic/scanner_flatbed/daylight/note_123.jpg
```

---

## Manifest Schema

The manifest CSV contains metadata for all images:

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `image_path` | string | Yes | Relative path from data root |
| `currency` | string | Yes | ISO 4217 code (INR, USD, EUR) |
| `denomination` | int | Yes | Note value (10, 20, 50, 100, 200) |
| `authenticity` | string | Yes | "authentic" or "counterfeit" |
| `device` | string | Yes | Capture device identifier |
| `lighting` | string | Yes | Lighting condition |
| `counterfeit_type` | string | No | Type of counterfeit |
| `quality` | int | No | Image quality score 1-5 |
| `notes` | string | No | Additional notes |

### Example Manifest CSV

```csv
image_path,currency,denomination,authenticity,device,lighting,counterfeit_type,quality,notes
INR/100/authentic/iphone14/daylight/IMG_0001.jpg,INR,100,authentic,iphone14,daylight,none,5,
INR/50/counterfeit/pixel7/indoor/scan_0042.png,INR,50,counterfeit,pixel7,indoor,scan_print,4,poor quality print
```

---

## Supported Values

### Currencies

- `INR` - Indian Rupee (10, 20, 50, 100, 200, 500, 2000)
- `USD` - US Dollar (1, 2, 5, 10, 20, 50, 100)
- `EUR` - Euro (5, 10, 20, 50, 100, 200, 500)
- Additional currencies can be added to `manifest.py`

### Lighting Conditions

| Value | Description |
|-------|-------------|
| `daylight` | Natural daylight |
| `indoor` | Indoor ambient lighting |
| `flash` | Camera flash |
| `lowlight` | Low light / dark conditions |
| `fluorescent` | Fluorescent lighting |
| `led` | LED lighting |
| `mixed` | Mixed lighting sources |
| `unknown` | Unknown / unspecified |

### Counterfeit Types

| Value | Description |
|-------|-------------|
| `none` | Authentic note |
| `scan_print` | Scanned and printed |
| `inkjet` | Inkjet printer |
| `laser` | Laser printer |
| `offset` | Offset printing |
| `washed` | Washed/bleached note |
| `altered_denomination` | Denomination altered |
| `unknown` | Unknown type |

### Known Devices

- Mobile: `iphone14`, `iphone15`, `pixel7`, `pixel8`, `samsung_s23`, etc.
- Scanners: `scanner_flatbed`, `scanner_adf`
- Other: `webcam`, `dslr`, `mirrorless`, `unknown`

---

## Adding Real Data

### Step 1: Create Directory Structure

```bash
python scripts/generate_manifest.py --create-structure
```

This creates the standard folder structure at `data/raw/`.

### Step 2: Add Images

Place images in the appropriate folders:

```bash
# Example: Add authentic INR 100 note captured on iPhone in daylight
cp IMG_0001.jpg data/raw/INR/100/authentic/iphone14/daylight/
```

### Step 3: Generate Manifest

```bash
# Scan directory and generate manifest
python scripts/generate_manifest.py --scan data/raw --output data/raw/manifest.csv
```

### Step 4: Validate Manifest

```bash
python scripts/generate_manifest.py --validate data/raw/manifest.csv
```

### Step 5: Use in Training

```python
from currency_guard.data import Manifest, create_data_loaders

# Load manifest
manifest = Manifest.from_csv("data/raw/manifest.csv")

# Print statistics
print(manifest.statistics())

# Create data loaders
train_loader, val_loader = create_data_loaders(manifest, train_ratio=0.8)

# Iterate over batches
for images, labels in train_loader:
    print(images.shape, labels["denomination"])
```

---

## Augmentation Pipeline

The augmentation pipeline simulates real-world mobile capture conditions:

### Geometric Transforms
- **Rotation**: ±15° (simulates camera angle)
- **Scale**: 0.85-1.15x (simulates distance variation)
- **Perspective**: Subtle warp (simulates non-perpendicular capture)

### Photometric Transforms
- **Brightness**: ±0.2 (simulates lighting variation)
- **Contrast**: 0.8-1.2x (simulates display/capture quality)
- **Saturation**: 0.8-1.2x (simulates color accuracy)
- **Hue shift**: ±10° (simulates white balance)

### Quality Degradation
- **Blur**: Gaussian σ 0.5-2.0 (simulates motion/focus blur)
- **Noise**: Gaussian σ 0.01-0.05 (simulates sensor noise)
- **JPEG artifacts**: Quality 50-90 (simulates compression)

### Occlusion
- **Random rectangles**: Up to 20% area (simulates fingers/folds)
- **Shadows**: Gradient shadows (simulates lighting shadows)

### Configuration

```python
from currency_guard.data import AugmentationConfig, AugmentationPipeline

# Custom augmentation config
config = AugmentationConfig(
    rotation_range=20.0,
    brightness_range=0.3,
    blur_prob=0.4,
    noise_prob=0.4,
)

# Or use presets
from currency_guard.data import LIGHT_AUGMENTATION, HEAVY_AUGMENTATION

pipeline = AugmentationPipeline(HEAVY_AUGMENTATION, seed=42)
augmented = pipeline(image)
```

---

## Image Requirements

| Requirement | Value |
|-------------|-------|
| **Format** | JPEG, PNG |
| **Resolution** | Minimum 640×480, recommended 1280×720+ |
| **Orientation** | Note roughly aligned (not upside down) |
| **Focus** | Sharp, in-focus |
| **Lighting** | Adequate, no heavy shadows |
| **Occlusion** | Minimal (note fully visible) |
| **Background** | Any (detector should handle) |

---

## Privacy & Legal Considerations

1. **No PII**: Do not include serial numbers that could identify transactions
2. **Compliance**: Ensure compliance with local laws regarding currency images
3. **Counterfeit data**: Only use for authorized research purposes
4. **Consent**: Obtain proper consent for data collection
5. **Storage**: Secure storage with access controls

---

## Data Validation

The manifest system includes strict schema validation:

```python
from currency_guard.data import Manifest, validate_manifest

manifest = Manifest.from_csv("data/raw/manifest.csv")

# Validate entries and check file existence
errors = validate_manifest(manifest, data_root=Path("data/raw"))

if errors:
    print(f"Validation failed: {len(errors)} errors")
    for err in errors[:10]:
        print(f"  {err}")
else:
    print("Manifest is valid!")
```

Validation checks:
- Required fields present
- Currency codes valid
- Denominations valid for currency
- Authenticity values valid
- File existence
- Counterfeit type consistency
