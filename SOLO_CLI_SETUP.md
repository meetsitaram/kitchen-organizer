# Solo-CLI Integration Setup

Guide for configuring solo-cli replay mode with the grocery organizer.

## Overview

The camera organizer uses `solo robo --replay` with command-line arguments to trigger robot organization tasks. This is **fully non-interactive** - no prompts or configuration files needed!

## Quick Start

### 1. Install Solo-CLI (Modified Version)

The modified solo-cli adds non-interactive replay arguments:

```bash
cd /home/sitaram/projects/stick/bimanual-arms/solo-cli
source ../.venv/bin/activate
uv pip install -e . --no-deps
```

### 2. Verify Installation

```bash
solo robo --help
```

You should see the new replay arguments:
```
--dataset              TEXT     Dataset repository ID for replay
--episode              INTEGER  Episode number to replay (default: 0)
--follower-id          TEXT     Follower arm ID for replay
--fps                  INTEGER  Frames per second for replay (default: 30)
```

### 3. Record Datasets

For each item in your `labels.txt`, record an organization demonstration:

```bash
# Activate environment
cd /home/sitaram/projects/stick/bimanual-arms
source .venv/bin/activate

# Record organization for fennel seed
solo robo --record

# When prompted, specify:
# - Dataset name: organize_fennel_seed
# - Number of episodes: 1-5 (for reliability)
# - Then demonstrate the organization task
```

Repeat for each item in your labels.txt:
- organize_mustard_seed
- organize_ginger_ground
- organize_bell_pepper
- organize_strawberry

### 4. Test Replay Manually

Before using with the camera, test each replay with the new CLI arguments:

```bash
# Test fennel seed organization (fully non-interactive)
solo robo --replay \
  --dataset organize_fennel_seed \
  --episode 0 \
  --fps 30

# Test with specific follower arm
solo robo --replay \
  --dataset organize_fennel_seed \
  --episode 0 \
  --follower-id follower_right \
  --fps 30

# Verify it replays correctly without any prompts!
```

### 5. Label to Dataset Mapping

The camera organizer converts labels to dataset names automatically:
- "fennel seed" → `organize_fennel_seed`
- "mustard seed" → `organize_mustard_seed`
- "ginger ground" → `organize_ginger_ground`
- "bell pepper" → `organize_bell_pepper`

**Rule**: Spaces become underscores, lowercase, with "organize_" prefix added.

## Workflow

### Camera Capture → Classification → Organization

1. **Position item** in camera view
2. **Press SPACE** - captures and classifies
3. **System detects** "fennel seed" (for example)
4. **Press O** - triggers organization
5. **Solo-CLI executes** (fully non-interactive):
   ```bash
   solo robo --replay \
     --dataset organize_fennel_seed \
     --episode 0 \
     --fps 30
   ```
6. **Robot replays** the pre-recorded organization task
7. **Done!** No prompts, fully automated

## Advanced Configuration

### Multiple Episodes

If you recorded multiple episodes, specify which one using the `--episode` argument:

```bash
# Use first episode (default)
solo robo --replay --dataset organize_fennel_seed --episode 0

# Use second episode
solo robo --replay --dataset organize_fennel_seed --episode 1

# Use third episode
solo robo --replay --dataset organize_fennel_seed --episode 2
```

To customize in Python, pass the episode parameter:

```python
# In your camera organizer
organizer.organize_item("fennel seed", episode=1, fps=30)
```

### Custom Dataset Names

If you want different dataset names than the auto-generated ones, modify the `organize_item()` function:

```python
# In live_camera_organizer.py or headless_camera_organizer.py
def organize_item(self, item_label, episode=0, fps=30):
    # Custom mapping
    dataset_map = {
        "fennel seed": "my_custom_fennel_dataset",
        "mustard seed": "my_custom_mustard_dataset",
    }
    dataset_name = dataset_map.get(item_label, item_label.replace(" ", "_").lower())
    
    # Build command with custom dataset name
    cmd = [
        "solo", "robo", "--replay",
        "--dataset", dataset_name,
        "--episode", str(episode),
        "--fps", str(fps)
    ]
    # ... rest of function
```

### Different Robots / Follower Arms

For bimanual setups or specific follower arms, use `--follower-id`:

```bash
# Use right arm
solo robo --replay \
  --dataset organize_fennel_seed \
  --episode 0 \
  --follower-id follower_right \
  --fps 30

# Use left arm
solo robo --replay \
  --dataset organize_fennel_seed \
  --episode 0 \
  --follower-id follower_left \
  --fps 30
```

In Python, pass the robot_config during initialization:

```python
organizer = LiveCameraOrganizer(
    robot_config="follower_right"  # or "follower_left"
)
```

## Troubleshooting

### Error: "solo command not found"

```bash
# Install solo-cli
cd /home/sitaram/projects/stick/bimanual-arms/solo-cli
pip install -e .

# Verify installation
solo --version
```

### Error: "No replay configuration found"

Check that your config file has the replay section:
```bash
cat ~/.config/solo/config.yaml | grep -A 10 "replay:"
```

### Replay Prompts for Input

If replay still asks for input, ensure:
1. `--auto-use` flag is present
2. Config has complete replay settings
3. Dataset exists and is specified in config

### Dataset Not Found

```bash
# List available datasets
solo robot --lerobot --list-datasets

# Re-record if missing
solo robot --lerobot --record
```

## Testing Workflow

### Test End-to-End

```bash
# 1. Start camera organizer
cd /home/sitaram/projects/stick/bimanual-arms/image-classification
python live_camera_organizer.py

# 2. Position fennel seed container in view
# 3. Press SPACE to capture
# 4. Verify it detects "fennel seed"
# 5. Press O to organize
# 6. Watch robot execute organization
```

### Debug Mode

Add verbose output to see what's happening:

```python
# In organize_item() function, after cmd definition:
print(f"📋 Command: {' '.join(cmd)}")
print(f"🔍 Check config at: ~/.config/solo/config.yaml")
```

## Configuration Templates

### Minimal Config

```yaml
lerobot:
  robot_type: "so100"
  follower_port: "/dev/ttyACM1"
  
  replay:
    follower_port: "/dev/ttyACM1"
    dataset_repo_id: "organize_fennel_seed"  # Default dataset
    episode: 0
```

### Full Config Example

```yaml
lerobot:
  robot_type: "so100"
  leader_port: "/dev/ttyACM0"
  follower_port: "/dev/ttyACM1"
  leader_id: "leader_right"
  follower_id: "follower_right"
  
  cameras:
    - name: "phone"
      id: 0
    - name: "webcam"
      id: 1
  
  replay:
    follower_port: "/dev/ttyACM1"
    follower_id: "follower_right"
    dataset_repo_id: "organize_fennel_seed"
    episode: 0
    fps: 30
    play_sounds: true
```

## Next Steps

1. ✅ Configure solo-cli replay settings
2. ✅ Record organization datasets for each item
3. ✅ Test manual replay with `--auto-use`
4. ✅ Test with camera organizer
5. ✅ Adjust timing/FPS if needed
6. ✅ Add more items to labels.txt and record their datasets

## References

- [Solo-CLI Documentation](../solo-cli/README.md)
- [LeRobot Recording Guide](../solo-cli/solo/commands/robots/lerobot/README.md)
- [Camera Organizer Docs](LIVE_CAMERA.md)
- [Labels Configuration](labels.txt)

