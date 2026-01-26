#!/usr/bin/env python3
"""
Real-time AnyPlace Inference with RealSense RGBD Camera
"""

import argparse
import numpy as np
import cv2
import torch
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

try:
    import pyrealsense2 as rs
    REALSENSE_AVAILABLE = True
except ImportError:
    REALSENSE_AVAILABLE = False
    print("Warning: pyrealsense2 not installed. Install with: pip install pyrealsense2")


def setup_realsense_camera(width=640, height=480, fps=30):
    """Initialize RealSense camera pipeline"""
    if not REALSENSE_AVAILABLE:
        raise RuntimeError("pyrealsense2 not available. Install it first.")
    
    pipeline = rs.pipeline()
    config = rs.config()
    
    # Configure RGB and Depth streams
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    
    # Align depth to color
    align_to = rs.stream.color
    aligner = rs.align(align_to)
    
    # Start pipeline
    profile = pipeline.start(config)
    
    # Get depth scale
    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale = depth_sensor.get_depth_scale()
    
    print(f"✓ RealSense camera initialized: {width}x{height} @ {fps}fps")
    print(f"  Depth scale: {depth_scale}")
    
    return pipeline, aligner, depth_scale


def get_rgbd_frame(pipeline, aligner):
    """Capture RGBD frame from camera"""
    frames = pipeline.wait_for_frames()
    aligned_frames = aligner.process(frames)
    
    color_frame = aligned_frames.get_color_frame()
    depth_frame = aligned_frames.get_depth_frame()
    
    if not color_frame or not depth_frame:
        return None, None
    
    color_image = np.asarray(color_frame.get_data())
    depth_image = np.asarray(depth_frame.get_data())
    
    return color_image, depth_image


def check_gpu():
    """Check GPU availability"""
    if torch.cuda.is_available():
        print(f"✓ GPU Available: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA Version: {torch.version.cuda}")
        return True
    else:
        print("⚠ GPU not available, using CPU (slower)")
        return False


def visualize_placement_poses(image, poses, colors=None):
    """
    Visualize predicted placement poses on image
    poses: list of (x, y, angle) tuples in image space
    """
    display = image.copy()
    
    if colors is None:
        colors = [(0, 255, 0), (0, 165, 255), (255, 0, 0)]  # Green, Orange, Red
    
    for idx, (x, y, angle) in enumerate(poses):
        color = colors[idx % len(colors)]
        
        # Draw circle at pose location
        cv2.circle(display, (int(x), int(y)), 10, color, -1)
        cv2.circle(display, (int(x), int(y)), 12, color, 2)
        
        # Draw orientation arrow
        arrow_len = 30
        end_x = int(x + arrow_len * np.cos(angle))
        end_y = int(y + arrow_len * np.sin(angle))
        cv2.arrowedLine(display, (int(x), int(y)), (end_x, end_y), color, 2, tipLength=0.3)
        
        # Label
        cv2.putText(display, f"Pose {idx+1}", (int(x)+15, int(y)-15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    return display


def simulate_inference(color_image, depth_image):
    """
    Simulate AnyPlace inference with dummy predictions
    In practice, this would call the actual model
    """
    h, w = color_image.shape[:2]
    
    # Generate 3 random placement poses for demonstration
    poses = []
    for _ in range(3):
        x = np.random.randint(50, w - 50)
        y = np.random.randint(50, h - 50)
        angle = np.random.uniform(0, 2 * np.pi)
        poses.append((x, y, angle))
    
    return poses


def main():
    parser = argparse.ArgumentParser(description="Real-time AnyPlace Inference with RealSense")
    parser.add_argument("--width", type=int, default=640, help="Camera width")
    parser.add_argument("--height", type=int, default=480, help="Camera height")
    parser.add_argument("--fps", type=int, default=30, help="Camera FPS")
    parser.add_argument("--no-gpu", action="store_true", help="Disable GPU")
    parser.add_argument("--model-path", type=str, default=None, help="Path to AnyPlace model checkpoint")
    parser.add_argument("--config-path", type=str, default=None, help="Path to AnyPlace config YAML")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("AnyPlace Inference with RealSense RGBD Camera")
    print("=" * 60)
    
    # Check GPU
    use_gpu = not args.no_gpu and check_gpu()
    device = "cuda" if use_gpu else "cpu"
    
    # Initialize camera
    print("\n[1/3] Initializing RealSense camera...")
    try:
        pipeline, aligner, depth_scale = setup_realsense_camera(
            width=args.width, 
            height=args.height, 
            fps=args.fps
        )
    except Exception as e:
        print(f"✗ Failed to initialize camera: {e}")
        return
    
    # Load AnyPlace model
    print("\n[2/3] Loading AnyPlace model...")
    model = None
    try:
        import anyplace
        print("✓ AnyPlace imported successfully")
        print(f"  Device: {device}")
        
        if args.model_path and args.config_path:
            print(f"  Loading checkpoint: {args.model_path}")
            print(f"  Config: {args.config_path}")
            # TODO: Load actual model here
            # model = anyplace.load_model(args.model_path, args.config_path, device=device)
        else:
            print("  ⚠ No model checkpoint specified - using demo mode")
            print("    Run with --model-path and --config-path to load actual model")
    except Exception as e:
        print(f"✗ Failed to load AnyPlace: {e}")
        pipeline.stop()
        return
    
    print("\n[3/3] Starting inference loop...")
    print("Controls:")
    print("  SPACE - Run inference & visualize predictions")
    print("  'S'   - Save current RGBD frame")
    print("  'Q'   - Quit")
    print("-" * 60)
    
    try:
        frame_count = 0
        inference_count = 0
        
        while True:
            # Get frame from camera
            color_image, depth_image = get_rgbd_frame(pipeline, aligner)
            
            if color_image is None:
                continue
            
            frame_count += 1
            
            # Display input
            display_image = color_image.copy()
            
            # Add frame info
            cv2.putText(display_image, f"Frame: {frame_count}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display_image, f"Inferences: {inference_count}", (10, 65),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display_image, "Press SPACE for inference, 's' to save, 'q' to quit", (10, 460),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Display depth map
            depth_display = cv2.applyColorMap(
                cv2.convertScaleAbs(depth_image, alpha=0.03),
                cv2.COLORMAP_JET
            )
            
            # Combine for display
            combined = np.hstack([display_image, depth_display])
            
            cv2.imshow("AnyPlace Inference - RealSense RGBD", combined)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\nShutting down...")
                break
            elif key == ord('s'):
                # Save frame
                cv2.imwrite(f"realsense_frame_{frame_count:06d}.png", color_image)
                cv2.imwrite(f"realsense_depth_{frame_count:06d}.png", depth_image)
                print(f"✓ Saved frame {frame_count}")
            elif key == ord(' '):
                # Run inference
                inference_count += 1
                print(f"\n[Inference {inference_count}] Processing frame {frame_count}...")
                print(f"  Input - Color: {color_image.shape}, Depth: {depth_image.shape}")
                
                try:
                    # Run inference (use actual model if loaded, otherwise simulate)
                    if model is not None:
                        poses = model.predict(color_image, depth_image)
                    else:
                        poses = simulate_inference(color_image, depth_image)
                    
                    # Visualize predictions
                    viz_image = visualize_placement_poses(display_image, poses)
                    
                    # Save visualization
                    cv2.imwrite(f"inference_result_{inference_count:06d}.png", viz_image)
                    print(f"  ✓ Generated {len(poses)} placement predictions")
                    print(f"  ✓ Saved visualization: inference_result_{inference_count:06d}.png")
                    
                    # Display result temporarily
                    result_display = np.hstack([viz_image, depth_display])
                    cv2.imshow("AnyPlace Inference - RealSense RGBD", result_display)
                    cv2.waitKey(1000)  # Show for 1 second
                    
                except Exception as e:
                    print(f"  ✗ Inference failed: {e}")
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        print("✓ Camera closed")


if __name__ == "__main__":
    main()
