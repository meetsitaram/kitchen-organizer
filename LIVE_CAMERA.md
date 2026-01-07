# Live Camera Grocery Organizer

Real-time camera-based grocery item classification and organization using LeRobot.

## Overview

This system captures live video from a camera, classifies grocery items on key press, and automatically triggers robot organization tasks using LeRobot replay.

## Features

- 📹 **Live camera feed** with overlay UI
- 🎯 **Center crosshair** for item positioning
- 🔍 **Real-time classification** on demand (SPACE key)
- 🤖 **Automatic robot control** via LeRobot integration
- 💾 **Capture history** saves all classified images

## Installation

### 1. Install Base Requirements
```bash
uv pip install -r requirements.txt
```

### 2. Install OpenCV with GUI Support

```bash
# Uninstall headless version first
uv pip uninstall opencv-python-headless

# Install full OpenCV
uv pip install opencv-python>=4.8.0
```

### 3. Configure LeRobot Integration

Edit `lerobot_config.json` to map your items to LeRobot datasets/policies:

```json
{
  "lerobot_path": "../lerobot",
  "robot_config": "path/to/your/robot/config.yaml",
  "item_datasets": {
    "fennel seed": {
      "dataset": "organize_fennel_seed",
      "policy": "path/to/fennel_policy",
      "episode": 0
    }
  }
}
```

## Usage

### Basic Usage

```bash
python live_camera_organizer.py
```

### With Options

```bash
# Specify camera
python live_camera_organizer.py --camera 0

# Use custom labels
python live_camera_organizer.py --labels my_items.txt

# Specify lerobot path
python live_camera_organizer.py --lerobot-path /path/to/lerobot

# Disable OCR (vision only)
python live_camera_organizer.py --no-ocr
```

## Controls

| Key | Action |
|-----|--------|
| **SPACE** | Capture image and classify item |
| **O** | Organize the last detected item (trigger robot) |
| **Q** or **ESC** | Quit application |

## Workflow

1. **Position item** in the center crosshair
2. **Press SPACE** to capture and classify
3. **Review result** shown at bottom of screen
4. **Press O** to trigger robot organization
5. Robot executes the organization task via LeRobot replay

## UI Elements

```
┌─────────────────────────────────────────────┐
│ Grocery Organizer - Live Camera            │
│ SPACE: Capture | O: Organize | Q: Quit     │
├─────────────────────────────────────────────┤
│                                             │
│              ┼ (crosshair)                  │
│                                             │
├─────────────────────────────────────────────┤
│ Last: fennel seed (90.0%)                  │
└─────────────────────────────────────────────┘
```

## Camera Setup Tips

### Positioning
- Mount camera above the item placement area
- Ensure good, even lighting
- Avoid shadows and glare
- Keep background simple and contrasting

### Focus
- Position camera 30-50cm from items
- Ensure text on labels is readable
- Test with a sample item first

### Lighting
- Use diffused lighting to avoid glare
- Ensure consistent lighting across capture area
- Avoid backlighting

## LeRobot Integration

### Dataset Structure

For each grocery item in your `labels.txt`, create a corresponding LeRobot dataset:

```
lerobot_data/
├── organize_fennel_seed/
│   ├── episode_0.parquet
│   └── meta.json
├── organize_mustard_seed/
│   └── ...
└── organize_bell_pepper/
    └── ...
```

### Recording Organization Tasks

Record how the robot should organize each item:

```bash
# Record organizing fennel seed
cd ../lerobot
python examples/record.py \
  --robot-path <your_robot> \
  --repo-id organize_fennel_seed \
  --num-episodes 5

# Repeat for each item type
```

### Organization Function

The `organize_item()` function executes:

```bash
python lerobot/examples/replay.py replay \
  --robot-path <robot_config> \
  --dataset organize_<item_name> \
  --episode 0
```

You can customize this in `live_camera_organizer.py` to match your LeRobot setup.

## Captured Images

All captured images are saved to `captures/` directory:

```
captures/
├── capture_20260107_143022_0001.jpg
├── capture_20260107_143045_0002.jpg
└── ...
```

## Troubleshooting

### Camera Not Found
```bash
# List available cameras
ls /dev/video*

# Try different camera ID
python live_camera_organizer.py --camera 1
```

### OpenCV Display Issues
```bash
# Ensure full opencv-python is installed
uv pip list | grep opencv

# Should show:
# opencv-python    4.8.0 (or higher)

# NOT:
# opencv-python-headless
```

### Classification Issues
```bash
# Enable verbose mode in code for debugging
# Edit live_camera_organizer.py:
# results = self.classifier.classify(..., verbose=True)
```

### LeRobot Connection Issues
```bash
# Verify lerobot path
ls -la ../lerobot

# Check robot config
cat path/to/robot/config.yaml

# Test lerobot replay manually
cd ../lerobot
python examples/replay.py --help
```

## Advanced Configuration

### Custom Organization Logic

Edit `organize_item()` method in `live_camera_organizer.py`:

```python
def organize_item(self, item_label):
    """Custom organization logic"""
    
    # Load config
    config = json.load(open("lerobot_config.json"))
    
    # Get item-specific settings
    item_config = config["item_datasets"].get(item_label)
    
    # Execute custom command
    # ...
```

### Multi-Camera Setup

```python
# In code, create multiple organizers
organizer1 = LiveGroceryOrganizer(camera_id=0)
organizer2 = LiveGroceryOrganizer(camera_id=1)
```

### Auto-Organization Mode

```python
# Auto-organize on classification
auto_organize = True  # Set this flag

if auto_organize and top_result:
    self.organize_item(top_result[0])
```

## Performance Tips

- **Resolution**: Lower resolution (640x480) for faster processing
- **OCR**: Disable if only using fresh produce (`--no-ocr`)
- **GPU**: Ensure CUDA is available for faster classification
- **Preprocessing**: Adjust camera settings for better text visibility

## Example Session

```bash
$ python live_camera_organizer.py

============================================================
🎥 Live Grocery Organizer Started
============================================================

Controls:
  SPACE - Capture and classify item
  O     - Organize last detected item
  Q     - Quit

Position item in center crosshair for best results
============================================================

[Camera feed appears...]

[User presses SPACE]
📸 Captured: captures/capture_20260107_143022_0001.jpg
🔍 Classifying...

📊 Results:
  1. fennel seed (custom): 90.0% [OCR]
  2. mustard seed (custom): 77.5% [OCR]

[User presses O]
🤖 Organizing: fennel seed
📋 Command: python ../lerobot/examples/replay.py replay --robot-path default --dataset organize_fennel_seed
✓ Organization complete!
```

## Integration with Existing Systems

### ROS Integration
```python
import rospy
from std_msgs.msg import String

def organize_item(self, item_label):
    pub = rospy.Publisher('/organize_item', String, queue_size=10)
    pub.publish(item_label)
```

### REST API
```python
import requests

def organize_item(self, item_label):
    requests.post('http://robot-api/organize', 
                  json={'item': item_label})
```

## See Also

- [Main Classifier Documentation](image-classify.md)
- [LeRobot Documentation](../lerobot/README.md)
- [Example Labels File](labels.txt)
- [Configuration Template](lerobot_config.json)


