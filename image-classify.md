# Grocery Image Classifier

A powerful image classification system to identify grocery items like vegetables, fruits, spices and condiments. The classifier uses both **visual recognition** (ImageNet) and **OCR text detection** to accurately identify items from images, even on labeled containers and packages.

## Features

✅ **Dual Recognition System**
- Visual classification using pre-trained ResNet50 (ImageNet)
- OCR text detection for reading labels on containers
- Fuzzy text matching to handle OCR errors

✅ **Custom Labels Support**
- Define your own list of items
- Much more accurate than generic categories
- Simple text or JSON format

✅ **Advanced OCR**
- 5 image preprocessing strategies for better text detection
- Handles curved surfaces (bottle caps, jar lids)
- Works with challenging text colors and angles
- Multi-word label matching ("fennel seed", "mustard seed")

✅ **Live Camera Integration** 🆕
- Real-time camera-based classification
- One-key capture and classify
- Automatic robot organization via LeRobot
- See [LIVE_CAMERA.md](LIVE_CAMERA.md) for details

✅ **Production Ready**
- GPU acceleration (CUDA)
- Batch processing
- Confidence scores
- JSON export
- Verbose debugging mode

## Installation

```bash
# Install dependencies (use uv pip if using virtual environment)
uv pip install -r requirements.txt

# Or with regular pip
pip install -r requirements.txt
```

## Quick Start

### 1. Create Your Labels File

Create a `labels.txt` file with your grocery items (one per line):

```text
fennel seed
mustard seed
cumin
paprika
turmeric
olive oil
soy sauce
honey
```

### 2. Classify an Image

**Basic usage (recommended):**
```bash
python grocery_classifier.py images/spice.jpg --labels labels.txt
```

**Batch process multiple images:**
```bash
python grocery_classifier.py images/ --labels labels.txt
```

**With verbose output (shows OCR detections):**
```bash
python grocery_classifier.py images/spice.jpg --labels labels.txt --verbose
```

### 3. Live Camera Mode (Optional) 🎥

**For real-time classification with robot integration:**

```bash
# Install camera support
uv pip uninstall opencv-python-headless
uv pip install opencv-python>=4.8.0

# Run live camera organizer
python live_camera_organizer.py
```

See [LIVE_CAMERA.md](LIVE_CAMERA.md) for full documentation.

## Usage Examples

### Classify Single Image with Custom Labels
```bash
python grocery_classifier.py images/fennel.jpg --labels labels.txt
```

**Output:**
```
Results:
  fennel seed (custom): 90.00% [OCR]
  Bottlecap: 51.98% [Vision]
```

### Classify All Images in Directory
```bash
python grocery_classifier.py images/ --labels labels.txt
```

### Save Results to JSON
```bash
python grocery_classifier.py images/spice.jpg --labels labels.txt --output results.json
```

### Visual-Only Mode (Disable OCR)
```bash
python grocery_classifier.py images/strawberry.jpg --no-ocr
```

### Show Top 10 Predictions
```bash
python grocery_classifier.py images/item.jpg --labels labels.txt --top-k 10
```

### Debug Mode (Show All OCR Detections)
```bash
python grocery_classifier.py images/spice.jpg --labels labels.txt --verbose
```

## Command Line Options

| Option | Description |
|--------|-------------|
| `IMAGE_PATH` | Path to image file or directory |
| `--labels FILE` | Custom labels file (text or JSON) |
| `--verbose` | Show detailed OCR and matching info |
| `--output FILE` | Save results to JSON file |
| `--top-k N` | Number of predictions to show (default: 5) |
| `--no-ocr` | Disable OCR, use only visual recognition |
| `--category-mode` | Use broad categories instead of specific items |
| `--model FILE` | Path to custom trained model weights |

## Labels File Format

### Text Format (Simple)
One item per line:
```text
fennel seed
mustard seed
chipotle chili pepper
ginger ground
olive oil
soy sauce
```

### JSON Format
```json
[
  "fennel seed",
  "mustard seed",
  "chipotle chili pepper",
  "ginger ground"
]
```

Or with categories:
```json
{
  "labels": ["fennel seed", "mustard seed", "cumin"],
  "description": "Kitchen spices"
}
```

## How It Works

1. **OCR Text Detection**: Multiple preprocessing strategies extract text from images
2. **Fuzzy Matching**: Handles OCR errors (e.g., "muslard" → "mustard")
3. **Multi-Word Matching**: Matches phrases like "fennel seed" even if detected separately
4. **Visual Fallback**: Uses ImageNet classification if OCR doesn't find matches
5. **Confidence Scoring**: 
   - 90%+: All words matched (exact or fuzzy)
   - 70-85%: Partial match
   - 95%: Exact text match

## Tips for Best Results

📷 **Taking Photos**
- Direct, overhead angle works best for lids and caps
- Good lighting reduces shadows
- Avoid glare on shiny surfaces
- Close-up shots capture text better

📝 **Labels File**
- Include the exact product names as they appear on labels
- Multi-word items work great ("fennel seed", "olive oil")
- Add common variations if needed

🔍 **Troubleshooting**
- Use `--verbose` to see what text is being detected
- If OCR struggles, try better lighting or angle
- Custom labels dramatically improve accuracy over generic categories

## Examples

### Spice Container Detection
```bash
$ python grocery_classifier.py images/fennel.jpg --labels labels.txt

Results:
  fennel seed (custom): 90.00% [OCR]
  mustard seed (custom): 77.50% [OCR]
  Bottlecap: 51.98% [Vision]
```

### Fresh Produce
```bash
$ python grocery_classifier.py images/strawberry.jpg

Results:
  Strawberry: 48.27% [Vision]
  Tray: 0.69% [Vision]
```

## Advanced Usage

### Programmatic Use
```python
from grocery_classifier import GroceryClassifier

# Initialize with custom labels
classifier = GroceryClassifier(
    enable_ocr=True,
    custom_labels=["fennel seed", "mustard seed", "cumin"]
)

# Classify an image
results = classifier.classify("image.jpg", verbose=False)

for item_name, confidence, source in results:
    print(f"{item_name}: {confidence:.2f}% [{source}]")
```

## Technical Details

- **Model**: ResNet50 pre-trained on ImageNet (1000 classes)
- **OCR Engine**: EasyOCR with GPU acceleration
- **Image Preprocessing**: 5 strategies (CLAHE, adaptive threshold, Otsu, etc.)
- **Fuzzy Matching**: Levenshtein distance (max distance: 2)
- **Supported Formats**: JPG, PNG, BMP, WebP

## Requirements

See `requirements.txt`:
- torch==2.7.1
- torchvision==0.22.1
- Pillow==12.0.0
- easyocr==1.7.2
- scipy>=1.7.0
- scikit-image>=0.19.0
- python-bidi>=0.4.2
- pyclipper>=1.3.0
