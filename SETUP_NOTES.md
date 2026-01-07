# Setup Notes and Rules

## Package Manager
**Always use `uv pip` instead of `pip` in this project**

```bash
# ✅ Correct
uv pip install package_name
uv pip list
uv pip uninstall package_name

# ❌ Wrong
pip install package_name
```

## OpenCV Requirements

### For Standard Classifier (No Camera)
- Use `opencv-python-headless` (comes with easyocr)
- No GUI dependencies needed

### For Live Camera Mode
- Need full `opencv-python` with GUI support
- Requires system dependencies

## Live Camera Setup Checklist

### 1. Install System Dependencies (Ubuntu/Debian)
```bash
sudo apt-get update
sudo apt-get install -y \
    libgtk2.0-dev \
    pkg-config \
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev
```

### 2. Switch to Full OpenCV
```bash
# From image-classification directory
source ../.venv/bin/activate

# ⚠️  IMPORTANT: Remove headless version first
# Having both opencv-python and opencv-python-headless causes conflicts!
uv pip uninstall opencv-python-headless

# Install full version with GUI support
uv pip install opencv-python>=4.8.0

# Verify only opencv-python is installed (not headless)
uv pip list | grep opencv
# Should show ONLY: opencv-python (not opencv-python-headless)
```

**Note**: `uv pip uninstall` does NOT use `-y` flag (unlike regular pip)

### 3. Verify Installation
```bash
uv pip list | grep opencv
# Should show: opencv-python (not headless)

# Test in Python
python -c "import cv2; print(cv2.__version__)"
```

## Torch Version Compatibility

**IMPORTANT**: This project uses specific torch versions compatible with lerobot

- torch==2.7.1
- torchvision==0.22.1

**Never** let packages auto-upgrade these versions!

When installing new packages:
```bash
# ✅ Install without dependencies first, then add needed deps
uv pip install package_name --no-deps

# ✅ Or use constraints
uv pip install package_name
```

## Common Issues

### Issue: OpenCV GUI Error
```
error: The function is not implemented. Rebuild the library with Windows, GTK+ 2.x or Cocoa support.
```

**Solution**: 
1. Install system GTK dependencies (see above)
2. Switch from opencv-python-headless to opencv-python

### Issue: Camera Not Found
```
RuntimeError: Could not open camera 0
```

**Solution**:
```bash
# List available cameras
ls /dev/video*

# Try different camera ID
python live_camera_organizer.py --camera 1

# Check permissions
sudo usermod -a -G video $USER
# Then logout and login
```

### Issue: Torch Version Mismatch
```
ImportError: cannot import name 'xxx' from 'torch'
```

**Solution**:
```bash
# Check current versions
uv pip list | grep torch

# Should match:
# torch==2.7.1
# torchvision==0.22.1

# If wrong, reinstall
uv pip install torch==2.7.1 torchvision==0.22.1
```

## Project Structure

```
image-classification/
├── grocery_classifier.py      # Core classifier
├── live_camera_organizer.py   # Live camera mode
├── labels.txt                 # Auto-loaded by default
├── lerobot_config.json        # Robot integration config
├── requirements.txt           # Base requirements
├── requirements-live.txt      # Camera-specific
├── captures/                  # Saved camera captures
└── SETUP_NOTES.md            # This file
```

## Installation Order

1. **Base system**: Python 3.10+ with venv
2. **System packages**: GTK, video codecs (for camera)
3. **Python base**: `uv pip install -r requirements.txt`
4. **Camera support**: Follow "Live Camera Setup Checklist" above
5. **Test**: Run `python grocery_classifier.py images/strawberry.jpg`
6. **Test camera**: Run `python live_camera_organizer.py`

## Environment Setup

```bash
# Always activate venv first
cd /home/sitaram/projects/stick/bimanual-arms
source .venv/bin/activate

# Then cd to image-classification
cd image-classification

# Now run commands
python grocery_classifier.py ...
```

## Reminders

- ✅ Use `uv pip` not `pip`
- ✅ Check torch version before installing packages
- ✅ Test imports after installing new packages
- ✅ Keep captures/ directory for debugging
- ✅ Update labels.txt for new items
- ✅ Record LeRobot datasets for each label

## Quick Commands Reference

```bash
# Check environment
uv pip list | grep -E "(opencv|torch|easyocr)"

# Test classifier
python grocery_classifier.py images/test-spice.jpg

# Test with verbose
python grocery_classifier.py images/test-spice.jpg --verbose

# Test camera
python live_camera_organizer.py

# Capture single image from camera for testing
python -c "import cv2; cam = cv2.VideoCapture(0); ret, img = cam.read(); cv2.imwrite('test_capture.jpg', img) if ret else print('Failed')"
```

## Performance Optimization

- Use GPU (CUDA) for faster classification
- Lower camera resolution for faster processing (640x480)
- Disable OCR if only using fresh produce (`--no-ocr`)
- Preprocess images for better OCR results
- Cache classifier instance for multiple classifications

## Security Notes

- Camera permissions required (`/dev/video*`)
- Capture images saved to `captures/` directory
- No network transmission of images
- All processing done locally

