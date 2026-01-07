#!/usr/bin/env python3
"""
Headless Camera Grocery Organizer

Captures images from camera and classifies without GUI.
Works on headless servers and systems without display.
"""

import cv2
import os
import time
import subprocess
from pathlib import Path
from grocery_classifier import GroceryClassifier


class HeadlessCameraOrganizer:
    """Camera organizer that works without GUI"""
    
    def __init__(
        self, 
        camera_id=0,
        labels_file="labels.txt",
        lerobot_path="../lerobot",
        robot_config=None,
        capture_dir="captures",
        enable_ocr=True
    ):
        """Initialize the headless organizer"""
        self.camera_id = camera_id
        self.lerobot_path = Path(lerobot_path)
        self.robot_config = robot_config
        self.capture_dir = Path(capture_dir)
        self.capture_dir.mkdir(exist_ok=True)
        
        # Initialize classifier
        print("Initializing classifier...")
        self.classifier = GroceryClassifier(
            labels_file=labels_file,
            enable_ocr=enable_ocr
        )
        
        # Initialize camera
        print(f"Opening camera {camera_id}...")
        self.camera = cv2.VideoCapture(camera_id)
        
        if not self.camera.isOpened():
            raise RuntimeError(f"Could not open camera {camera_id}")
        
        # Set camera properties
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.camera.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        
        print("✓ Camera ready")
        print("✓ Classifier ready")
        
        self.capture_count = 0
    
    def capture_and_classify(self):
        """Capture current frame and classify it"""
        # Read frame
        ret, frame = self.camera.read()
        if not ret:
            print("❌ Failed to capture frame")
            return None, None
        
        # Save captured image
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        image_path = self.capture_dir / f"capture_{timestamp}_{self.capture_count:04d}.jpg"
        cv2.imwrite(str(image_path), frame)
        self.capture_count += 1
        
        print(f"\n📸 Captured: {image_path}")
        print("🔍 Classifying...")
        
        # Classify
        try:
            results = self.classifier.classify(str(image_path), top_k=5, verbose=False)
            
            if results:
                top_result = results[0]
                
                # Display results
                print("\n📊 Results:")
                for i, item in enumerate(results[:3], 1):
                    if len(item) == 3:
                        name, conf, source = item
                        print(f"  {i}. {name}: {conf:.1f}% [{source}]")
                    else:
                        name, conf = item
                        print(f"  {i}. {name}: {conf:.1f}%")
                
                return top_result, results
            else:
                print("❌ No items detected")
                return None, None
                
        except Exception as e:
            print(f"❌ Classification error: {e}")
            return None, None
    
    def organize_item(self, item_label, episode=0, fps=30):
        """
        Organize the detected item using solo-cli replay (non-interactive)
        
        Args:
            item_label: The label of the item to organize (e.g., "fennel seed")
            episode: Episode number to replay (default: 0)
            fps: Frames per second for replay (default: 30)
        
        Returns:
            bool: True if successful, False otherwise
        """
        print(f"\n🤖 Organizing: {item_label}")
        
        # Extract base label name (remove " (custom)" suffix if present)
        if " (custom)" in item_label:
            item_label = item_label.replace(" (custom)", "")
        
        # Convert label to dataset name (replace spaces with underscores)
        dataset_name = item_label.replace(" ", "_").lower()
        dataset_repo_id = f"organize_{dataset_name}"
        
        # Build solo-cli replay command with all arguments (fully non-interactive)
        cmd = [
            "solo",
            "robo",
            "--replay",
            "--dataset", dataset_repo_id,
            "--episode", str(episode),
            "--fps", str(fps)
        ]
        
        # Add follower-id if configured
        if self.robot_config:
            cmd.extend(["--follower-id", self.robot_config])
        
        print(f"📋 Command: {' '.join(cmd)}")
        
        try:
            # Execute the replay command
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=120  # Increased timeout for robot operations
            )
            
            if result.returncode == 0:
                print("✓ Organization complete!")
                # Show last part of output
                if result.stdout:
                    lines = result.stdout.strip().split('\n')
                    for line in lines[-5:]:  # Last 5 lines
                        if line.strip():
                            print(f"   {line}")
                return True
            else:
                print(f"❌ Organization failed (exit code: {result.returncode})")
                if result.stderr:
                    # Show relevant error lines
                    error_lines = result.stderr.strip().split('\n')
                    for line in error_lines[-3:]:  # Last 3 error lines
                        if line.strip():
                            print(f"   {line}")
                
                # Check for common errors
                if "Repository Not Found" in result.stderr or "404" in result.stderr:
                    print(f"\n💡 Tip: Dataset '{dataset_repo_id}' not found.")
                    print(f"   Record it first with: solo robo --record")
                
                return False
                
        except subprocess.TimeoutExpired:
            print("⏱️  Organization timed out (>120s)")
            return False
        except FileNotFoundError:
            print("❌ 'solo' command not found. Is solo-cli installed?")
            print("   Install: cd solo-cli && uv pip install -e .")
            return False
        except Exception as e:
            print(f"❌ Error executing organization: {e}")
            return False
    
    def run_interactive(self):
        """Run in interactive mode with text prompts"""
        print("\n" + "="*60)
        print("🎥 Headless Camera Organizer (Interactive Mode)")
        print("="*60)
        print("\nCommands:")
        print("  c - Capture and classify item")
        print("  o - Organize last detected item")
        print("  q - Quit")
        print("="*60 + "\n")
        
        last_result = None
        
        try:
            while True:
                cmd = input("\nCommand (c/o/q): ").strip().lower()
                
                if cmd == 'q':
                    print("\n👋 Quitting...")
                    break
                
                elif cmd == 'c':
                    top_result, all_results = self.capture_and_classify()
                    last_result = top_result
                    
                    if top_result:
                        auto = input("\n❓ Organize this item? (y/n): ").strip().lower()
                        if auto == 'y':
                            if len(top_result) >= 1:
                                item_name = top_result[0]
                                self.organize_item(item_name)
                
                elif cmd == 'o':
                    if last_result:
                        item_name = last_result[0] if len(last_result) >= 1 else None
                        if item_name:
                            self.organize_item(item_name)
                    else:
                        print("⚠️  No item classified yet. Use 'c' to capture.")
                
                else:
                    print("❓ Unknown command. Use c/o/q")
        
        finally:
            self.camera.release()
            print("\n✓ Camera released")
    
    def run_auto(self, interval=5, auto_organize=False):
        """Run in automatic mode with interval"""
        print("\n" + "="*60)
        print("🎥 Headless Camera Organizer (Auto Mode)")
        print("="*60)
        print(f"\nCapture interval: {interval} seconds")
        print(f"Auto-organize: {'Yes' if auto_organize else 'No'}")
        print("Press Ctrl+C to stop")
        print("="*60 + "\n")
        
        try:
            while True:
                top_result, all_results = self.capture_and_classify()
                
                if top_result and auto_organize:
                    item_name = top_result[0] if len(top_result) >= 1 else None
                    if item_name:
                        self.organize_item(item_name)
                
                print(f"\n⏳ Waiting {interval} seconds...")
                time.sleep(interval)
        
        except KeyboardInterrupt:
            print("\n\n👋 Stopped by user")
        finally:
            self.camera.release()
            print("✓ Camera released")


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Headless camera grocery organizer (no GUI required)"
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device ID (default: 0)"
    )
    parser.add_argument(
        "--labels",
        type=str,
        default="labels.txt",
        help="Path to labels file"
    )
    parser.add_argument(
        "--lerobot-path",
        type=str,
        default="../lerobot",
        help="Path to lerobot directory"
    )
    parser.add_argument(
        "--robot-config",
        type=str,
        default=None,
        help="Robot configuration path"
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Disable OCR text detection"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=['interactive', 'auto'],
        default='interactive',
        help="Run mode: interactive (manual) or auto (timed)"
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=5,
        help="Capture interval in seconds (auto mode only)"
    )
    parser.add_argument(
        "--auto-organize",
        action="store_true",
        help="Automatically organize detected items (auto mode only)"
    )
    
    args = parser.parse_args()
    
    # Create organizer
    organizer = HeadlessCameraOrganizer(
        camera_id=args.camera,
        labels_file=args.labels,
        lerobot_path=args.lerobot_path,
        robot_config=args.robot_config,
        enable_ocr=not args.no_ocr
    )
    
    # Run in selected mode
    if args.mode == 'interactive':
        organizer.run_interactive()
    else:
        organizer.run_auto(
            interval=args.interval,
            auto_organize=args.auto_organize
        )


if __name__ == "__main__":
    main()

