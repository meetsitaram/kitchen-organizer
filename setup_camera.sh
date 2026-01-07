#!/bin/bash
# Setup script for live camera mode
# This installs system dependencies and switches to full OpenCV

set -e  # Exit on error

echo "=========================================="
echo "Live Camera Setup"
echo "=========================================="
echo ""

# Check if running in virtual environment
if [ -z "$VIRTUAL_ENV" ]; then
    echo "❌ Error: Virtual environment not activated"
    echo ""
    echo "Please run:"
    echo "  cd /home/sitaram/projects/stick/bimanual-arms"
    echo "  source .venv/bin/activate"
    echo "  cd image-classification"
    echo "  bash setup_camera.sh"
    exit 1
fi

echo "✓ Virtual environment active: $VIRTUAL_ENV"
echo ""

# Step 1: Install system dependencies
echo "Step 1: Installing system dependencies..."
echo "  (This requires sudo)"
echo ""

sudo apt-get update
sudo apt-get install -y \
    libgtk2.0-dev \
    pkg-config \
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev \
    libv4l-dev \
    v4l-utils

echo "✓ System dependencies installed"
echo ""

# Step 2: Check camera
echo "Step 2: Checking for cameras..."
if ls /dev/video* 1> /dev/null 2>&1; then
    echo "✓ Cameras found:"
    ls -l /dev/video*
else
    echo "⚠️  No cameras detected at /dev/video*"
    echo "   You may need to:"
    echo "   - Connect a camera"
    echo "   - Check camera permissions"
    echo "   - Reboot after driver installation"
fi
echo ""

# Step 3: Switch OpenCV
echo "Step 3: Installing OpenCV with GUI support..."

# Check current opencv installation
CURRENT_OPENCV=$(uv pip list | grep opencv || echo "none")
echo "  Current: $CURRENT_OPENCV"

# Uninstall headless if present
if echo "$CURRENT_OPENCV" | grep -q "opencv-python-headless"; then
    echo "  Removing opencv-python-headless..."
    uv pip uninstall -y opencv-python-headless
fi

# Install full opencv
echo "  Installing opencv-python..."
uv pip install opencv-python>=4.8.0

echo "✓ OpenCV installed"
echo ""

# Step 4: Verify installation
echo "Step 4: Verifying installation..."

# Check opencv version
OPENCV_VERSION=$(python -c "import cv2; print(cv2.__version__)" 2>/dev/null || echo "failed")
if [ "$OPENCV_VERSION" = "failed" ]; then
    echo "❌ OpenCV import failed"
    exit 1
else
    echo "✓ OpenCV version: $OPENCV_VERSION"
fi

# Check if GUI is available
GUI_CHECK=$(python -c "
import cv2
try:
    cv2.namedWindow('test', cv2.WINDOW_NORMAL)
    cv2.destroyAllWindows()
    print('available')
except:
    print('not available')
" 2>/dev/null || echo "failed")

if [ "$GUI_CHECK" = "available" ]; then
    echo "✓ OpenCV GUI support: working"
elif [ "$GUI_CHECK" = "not available" ]; then
    echo "⚠️  OpenCV GUI support: not available"
    echo "   You may need to install additional system packages"
else
    echo "❌ Could not check GUI support"
fi

echo ""

# Step 5: Test camera access
echo "Step 5: Testing camera access..."
CAMERA_TEST=$(python -c "
import cv2
cam = cv2.VideoCapture(0)
if cam.isOpened():
    ret, frame = cam.read()
    cam.release()
    print('works' if ret else 'failed to read')
else:
    print('cannot open')
" 2>/dev/null || echo "error")

if [ "$CAMERA_TEST" = "works" ]; then
    echo "✓ Camera 0: accessible"
elif [ "$CAMERA_TEST" = "cannot open" ]; then
    echo "⚠️  Camera 0: cannot open"
    echo "   Try: sudo usermod -a -G video $USER"
    echo "   Then logout and login again"
elif [ "$CAMERA_TEST" = "failed to read" ]; then
    echo "⚠️  Camera 0: opened but cannot read frames"
else
    echo "❌ Camera test failed: $CAMERA_TEST"
fi

echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "  1. If camera access failed, run:"
echo "     sudo usermod -a -G video $USER"
echo "     Then logout and login"
echo ""
echo "  2. Test the live camera:"
echo "     python live_camera_organizer.py"
echo ""
echo "  3. Configure LeRobot integration:"
echo "     Edit lerobot_config.json"
echo ""

# Summary
echo "Summary:"
uv pip list | grep -E "(opencv|torch|easyocr)" | sed 's/^/  /'
echo ""


