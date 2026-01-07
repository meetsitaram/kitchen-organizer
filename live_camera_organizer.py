#!/usr/bin/env python3
"""
Live Camera Grocery Organizer

Captures images from camera, classifies grocery items, and triggers
robot organization using LeRobot replay.
"""

import cv2
import os
import time
import subprocess
from pathlib import Path
from grocery_classifier import GroceryClassifier


class LiveGroceryOrganizer:
    """Live camera-based grocery item organizer"""
    
    def __init__(
        self, 
        camera_id=0,
        labels_file="labels.txt",
        lerobot_path="../lerobot",
        robot_config=None,
        capture_dir="captures",
        enable_ocr=True
    ):
        """
        Initialize the live organizer
        
        Args:
            camera_id: Camera device ID (default: 0)
            labels_file: Path to labels file
            lerobot_path: Path to lerobot directory
            robot_config: Robot configuration path (optional)
            capture_dir: Directory to save captured images
            enable_ocr: Enable OCR text detection
        """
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
        
        # Set camera properties for better quality
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.camera.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        
        print("✓ Camera ready")
        print("✓ Classifier ready")
        
        # State
        self.last_classification = None
        self.capture_count = 0
    
    def capture_and_classify(self):
        """
        Capture current frame and classify it
        
        Returns:
            Tuple of (image_path, top_result, all_results) or (None, None, None) if failed
        """
        # Read frame
        ret, frame = self.camera.read()
        if not ret:
            print("Failed to capture frame")
            return None, None, None
        
        # Save captured image
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        image_path = self.capture_dir / f"capture_{timestamp}_{self.capture_count:04d}.jpg"
        cv2.imwrite(str(image_path), frame)
        self.capture_count += 1
        
        print(f"\n📸 Captured: {image_path}")
        print("🔍 Classifying...")
        
        # Classify the image
        try:
            results = self.classifier.classify(str(image_path), top_k=5, verbose=False)
            
            if results:
                top_result = results[0]
                self.last_classification = top_result
                
                # Display results
                print("\n📊 Results:")
                for i, item in enumerate(results[:3], 1):
                    if len(item) == 3:
                        name, conf, source = item
                        print(f"  {i}. {name}: {conf:.1f}% [{source}]")
                    else:
                        name, conf = item
                        print(f"  {i}. {name}: {conf:.1f}%")
                
                return image_path, top_result, results
            else:
                print("❌ No items detected")
                return image_path, None, None
                
        except Exception as e:
            print(f"❌ Classification error: {e}")
            return image_path, None, None
    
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
    
    def draw_overlay(self, frame):
        """Draw UI overlay on the frame"""
        height, width = frame.shape[:2]
        
        # Draw semi-transparent overlay at top
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, 100), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Draw instructions
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, "Grocery Organizer - Live Camera", (10, 30), 
                    font, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, "SPACE: Capture & Classify | O: Organize | Q: Quit", 
                    (10, 60), font, 0.6, (255, 255, 255), 1)
        
        # Draw crosshair in center
        center_x, center_y = width // 2, height // 2
        cv2.line(frame, (center_x - 30, center_y), (center_x + 30, center_y), 
                 (0, 255, 0), 2)
        cv2.line(frame, (center_x, center_y - 30), (center_x, center_y + 30), 
                 (0, 255, 0), 2)
        
        # Show last classification
        if self.last_classification:
            if len(self.last_classification) == 3:
                name, conf, source = self.last_classification
                text = f"Last: {name} ({conf:.1f}%)"
            else:
                name, conf = self.last_classification
                text = f"Last: {name} ({conf:.1f}%)"
            
            cv2.rectangle(frame, (10, height - 60), (width - 10, height - 10), 
                         (0, 0, 0), -1)
            cv2.putText(frame, text, (20, height - 30), font, 0.7, 
                       (0, 255, 0), 2)
        
        return frame
    
    def run(self):
        """Run the live camera organizer"""
        print("\n" + "="*60)
        print("🎥 Live Grocery Organizer Started")
        print("="*60)
        print("\nControls:")
        print("  SPACE - Capture and classify item")
        print("  O     - Organize last detected item")
        print("  Q     - Quit")
        print("\nPosition item in center crosshair for best results")
        print("="*60 + "\n")
        
        try:
            while True:
                # Read frame
                ret, frame = self.camera.read()
                if not ret:
                    print("Failed to read frame")
                    break
                
                # Draw UI overlay
                display_frame = self.draw_overlay(frame.copy())
                
                # Show frame
                cv2.imshow("Grocery Organizer", display_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == 27:  # Q or ESC
                    print("\n👋 Quitting...")
                    break
                
                elif key == ord(' '):  # SPACE
                    image_path, top_result, all_results = self.capture_and_classify()
                    
                    if top_result:
                        # Ask if user wants to organize immediately
                        print("\n❓ Press 'O' to organize this item, or any other key to skip")
                
                elif key == ord('o') or key == ord('O'):  # O
                    if self.last_classification:
                        if len(self.last_classification) == 3:
                            item_name = self.last_classification[0]
                        else:
                            item_name = self.last_classification[0]
                        
                        self.organize_item(item_name)
                    else:
                        print("⚠️  No item classified yet. Press SPACE to capture.")
        
        finally:
            # Cleanup
            self.camera.release()
            cv2.destroyAllWindows()
            print("\n✓ Camera released")


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Live camera grocery organizer with LeRobot integration"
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
        help="Path to labels file (default: labels.txt)"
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
    
    args = parser.parse_args()
    
    # Create and run organizer
    organizer = LiveGroceryOrganizer(
        camera_id=args.camera,
        labels_file=args.labels,
        lerobot_path=args.lerobot_path,
        robot_config=args.robot_config,
        enable_ocr=not args.no_ocr
    )
    
    organizer.run()


if __name__ == "__main__":
    main()

