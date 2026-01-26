#!/usr/bin/env python3
"""
Object Segmentation Module for AnyPlace
Uses SAM (Segment Anything Model) to segment objects from RGBD images
and extract point clouds for pose prediction.
"""

import numpy as np
import cv2
import torch
from typing import Optional, Tuple, List

# Try to import SAM
try:
    from segment_anything import sam_model_registry, SamPredictor, SamAutomaticMaskGenerator
    SAM_AVAILABLE = True
except ImportError:
    SAM_AVAILABLE = False
    print("Warning: segment_anything not installed. Run: pip install git+https://github.com/facebookresearch/segment-anything.git")


class ObjectSegmenter:
    """
    Segments objects from RGBD images using SAM and extracts point clouds.
    
    Two modes:
    1. Click-based: User clicks on object → segment that specific object
    2. Auto-detect: Automatically find objects on table surface
    """
    
    def __init__(self, 
                 sam_checkpoint: str = "sam_weights/sam_vit_b_01ec64.pth",
                 model_type: str = "vit_b",
                 device: str = "cuda"):
        """
        Initialize SAM model.
        
        Args:
            sam_checkpoint: Path to SAM weights
            model_type: "vit_h", "vit_l", or "vit_b" (smallest)
            device: "cuda" or "cpu"
        """
        self.device = device
        self.sam = None
        self.predictor = None
        self.mask_generator = None
        
        if not SAM_AVAILABLE:
            print("  ⚠ SAM not available, using depth-based segmentation fallback")
            return
        
        try:
            print(f"  Loading SAM ({model_type})...")
            self.sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
            self.sam.to(device)
            self.sam.eval()
            
            # Predictor for point/box prompts
            self.predictor = SamPredictor(self.sam)
            
            # Auto mask generator for automatic segmentation
            self.mask_generator = SamAutomaticMaskGenerator(
                self.sam,
                points_per_side=16,  # Fewer points = faster
                pred_iou_thresh=0.88,
                stability_score_thresh=0.92,
                min_mask_region_area=500,  # Filter tiny masks
            )
            print(f"  ✓ SAM loaded successfully")
            
        except Exception as e:
            print(f"  ⚠ Failed to load SAM: {e}")
            self.sam = None
    
    def set_image(self, image: np.ndarray):
        """Set the image for segmentation (call before segment_at_point)"""
        if self.predictor is not None:
            # SAM expects RGB
            if image.shape[2] == 3:
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                rgb = image
            self.predictor.set_image(rgb)
    
    def segment_at_point(self, 
                         point: Tuple[int, int],
                         image: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """
        Segment object at a specific point (e.g., where user clicked).
        
        Args:
            point: (x, y) pixel coordinates
            image: Optional image (if not already set with set_image)
            
        Returns:
            Binary mask of the segmented object
        """
        if self.predictor is None:
            return None
        
        if image is not None:
            self.set_image(image)
        
        # Point prompt
        input_point = np.array([[point[0], point[1]]])
        input_label = np.array([1])  # 1 = foreground
        
        masks, scores, _ = self.predictor.predict(
            point_coords=input_point,
            point_labels=input_label,
            multimask_output=True
        )
        
        # Return best mask
        best_idx = np.argmax(scores)
        return masks[best_idx]
    
    def segment_objects_on_table(self,
                                  color_image: np.ndarray,
                                  depth_image: np.ndarray,
                                  table_depth_range: Tuple[float, float] = (0.2, 1.5),
                                  min_object_height: float = 0.005,  # 0.5cm above table
                                  max_object_height: float = 0.4,   # 40cm above table
                                  ) -> List[dict]:
        """
        Automatically detect and segment objects on the table surface.
        
        Strategy:
        1. Use SAM automatic mask generator to find all objects
        2. Filter masks by depth to keep only objects on table
        3. Return filtered object masks
        
        Args:
            color_image: BGR image
            depth_image: Depth in mm (uint16)
            table_depth_range: Valid depth range for table (meters)
            min_object_height: Minimum object height above table (meters)
            max_object_height: Maximum object height above table (meters)
            
        Returns:
            List of dicts with 'mask', 'bbox', 'point_cloud', 'centroid'
        """
        depth_m = depth_image.astype(np.float32) / 1000.0
        h, w = depth_image.shape[:2]
        
        # Step 1: Find table surface depth
        valid_mask = (depth_m > table_depth_range[0]) & (depth_m < table_depth_range[1])
        if valid_mask.sum() < 1000:
            print("    ⚠ Not enough valid depth data")
            return []
        
        table_depth = np.median(depth_m[valid_mask])
        print(f"    📏 Detected table depth: {table_depth:.3f}m")
        
        objects = []
        
        # For angled camera view, estimate table region
        # Table typically occupies lower half of image
        table_region_top = int(h * 0.25)  # Objects should be below this line
        
        # ============================================
        # Method 1: SAM Automatic Mask Generation
        # ============================================
        if self.mask_generator is not None:
            print("    🔍 Running SAM automatic segmentation...")
            
            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
            
            # Generate all masks
            try:
                masks = self.mask_generator.generate(image_rgb)
                print(f"    SAM found {len(masks)} masks")
                
                # Filter masks by depth (objects on/above table)
                for mask_data in masks:
                    mask = mask_data['segmentation']
                    area = mask_data['area']
                    bbox = mask_data['bbox']  # x, y, w, h
                    x, y, bw, bh = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                    
                    # ============ FILTERING RULES ============
                    # 1. Skip very small masks
                    if area < 500:
                        continue
                    
                    # 2. Skip very large masks (likely background/monitor)
                    #    Max 15% of image area for tabletop objects
                    if area > (h * w * 0.15):
                        continue
                    
                    # 3. Skip masks with extreme aspect ratios (monitors, walls)
                    aspect_ratio = max(bw, bh) / (min(bw, bh) + 1)
                    if aspect_ratio > 5.0:  # Very elongated = likely not a typical object
                        continue
                    
                    # 4. Skip masks near image edges (likely background/walls)
                    cx = x + bw // 2
                    cy = y + bh // 2
                    edge_margin = 30
                    if cx < edge_margin or cx > w - edge_margin:
                        continue
                    
                    # 5. Skip objects in top region of image (likely monitors/background)
                    #    For angled camera, table objects are typically in lower 75%
                    if cy < table_region_top:
                        continue
                    
                    # 6. Get depth values in this mask region
                    mask_depths = depth_m[mask]
                    valid_depths = mask_depths[(mask_depths > 0.1) & (mask_depths < 2.0)]
                    
                    if len(valid_depths) < 50:
                        continue
                    
                    mask_median_depth = np.median(valid_depths)
                    
                    # 7. Check if object is above table (closer to camera = smaller depth)
                    height_above_table = table_depth - mask_median_depth
                    
                    # Must be ABOVE table (positive height) and within reasonable range
                    if min_object_height < height_above_table < max_object_height:
                        # Get centroid
                        ys, xs = np.where(mask)
                        cx, cy = int(np.mean(xs)), int(np.mean(ys))
                        
                        objects.append({
                            'mask': mask,
                            'bbox': (x, y, bw, bh),
                            'centroid': (cx, cy),
                            'area': area,
                            'depth': mask_median_depth,
                            'height_above_table': height_above_table
                        })
                
                # Sort by height above table (tallest/closest objects first)
                objects.sort(key=lambda x: x['height_above_table'], reverse=True)
                
            except Exception as e:
                print(f"    ⚠ SAM auto-segmentation failed: {e}")
        
        # ============================================
        # Method 2: Fallback - Depth-based detection + SAM refinement
        # ============================================
        if not objects:
            print("    📦 Fallback: depth-based object detection...")
            
            # Find regions above table by depth
            object_mask = (
                (depth_m > 0.1) &
                (depth_m < table_depth - min_object_height) &
                (depth_m > table_depth - max_object_height)
            )
            
            if object_mask.sum() < 100:
                # Try alternative: find regions with different depth than table
                depth_diff = np.abs(depth_m - table_depth)
                object_mask = (depth_m > 0.1) & (depth_diff > 0.02) & (depth_diff < max_object_height)
            
            if object_mask.sum() >= 100:
                # Clean up
                object_mask_uint8 = object_mask.astype(np.uint8) * 255
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                object_mask_uint8 = cv2.morphologyEx(object_mask_uint8, cv2.MORPH_OPEN, kernel)
                object_mask_uint8 = cv2.morphologyEx(object_mask_uint8, cv2.MORPH_CLOSE, kernel)
                
                # Find contours
                contours, _ = cv2.findContours(object_mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                for contour in contours:
                    area = cv2.contourArea(contour)
                    if area < 300:
                        continue
                    
                    x, y, bw, bh = cv2.boundingRect(contour)
                    
                    M = cv2.moments(contour)
                    if M["m00"] > 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                    else:
                        cx, cy = x + bw // 2, y + bh // 2
                    
                    # Refine with SAM point prompt
                    if self.predictor is not None:
                        self.set_image(color_image)
                        refined_mask = self.segment_at_point((cx, cy))
                        if refined_mask is not None:
                            mask = refined_mask
                        else:
                            mask = np.zeros((h, w), dtype=bool)
                            cv2.drawContours(mask.view(np.uint8), [contour], -1, 1, -1)
                    else:
                        mask = np.zeros((h, w), dtype=bool)
                        cv2.drawContours(mask.view(np.uint8), [contour], -1, 1, -1)
                    
                    objects.append({
                        'mask': mask,
                        'bbox': (x, y, bw, bh),
                        'centroid': (cx, cy),
                        'area': area
                    })
        
        # Sort by area (largest first)
        objects.sort(key=lambda x: x['area'], reverse=True)
        
        print(f"    ✓ Found {len(objects)} object(s) on table")
        return objects
    
    def extract_point_cloud(self,
                            depth_image: np.ndarray,
                            mask: np.ndarray,
                            fx: float = 615.0,
                            fy: float = 615.0,
                            cx: Optional[float] = None,
                            cy: Optional[float] = None,
                            n_points: int = 1024) -> np.ndarray:
        """
        Extract point cloud from depth image using object mask.
        
        Args:
            depth_image: Depth in mm (uint16)
            mask: Binary mask of the object
            fx, fy: Focal lengths
            cx, cy: Principal point (default: image center)
            n_points: Number of points to sample
            
        Returns:
            Point cloud as (N, 3) numpy array
        """
        h, w = depth_image.shape[:2]
        if cx is None:
            cx = w / 2.0
        if cy is None:
            cy = h / 2.0
        
        depth_m = depth_image.astype(np.float32) / 1000.0
        
        # Create meshgrid
        u = np.arange(w)
        v = np.arange(h)
        u, v = np.meshgrid(u, v)
        
        # Apply mask
        valid = mask & (depth_m > 0.05) & (depth_m < 2.0)
        
        z = depth_m[valid]
        u_valid = u[valid]
        v_valid = v[valid]
        
        # Back-project to 3D
        x = (u_valid - cx) * z / fx
        y = (v_valid - cy) * z / fy
        
        points = np.stack([x, y, z], axis=1).astype(np.float32)
        
        if len(points) == 0:
            print("    ⚠ No valid points in mask")
            return np.zeros((n_points, 3), dtype=np.float32)
        
        # Sample to fixed size
        if len(points) >= n_points:
            indices = np.random.choice(len(points), n_points, replace=False)
        else:
            indices = np.random.choice(len(points), n_points, replace=True)
        
        return points[indices]
    
    def get_largest_object_pointcloud(self,
                                       color_image: np.ndarray,
                                       depth_image: np.ndarray,
                                       n_points: int = 1024) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Convenience function: Detect objects and return point cloud of the largest one.
        
        Returns:
            (point_cloud, mask) or (None, None) if no object found
        """
        objects = self.segment_objects_on_table(color_image, depth_image)
        
        if not objects:
            return None, None
        
        # Get largest object
        largest = objects[0]
        
        # Extract point cloud
        pcd = self.extract_point_cloud(depth_image, largest['mask'], n_points=n_points)
        
        return pcd, largest['mask']


def visualize_segmentation(image: np.ndarray, 
                           mask: np.ndarray, 
                           alpha: float = 0.5) -> np.ndarray:
    """Overlay segmentation mask on image for visualization"""
    overlay = image.copy()
    
    # Create colored mask (green)
    colored_mask = np.zeros_like(image)
    colored_mask[mask] = [0, 255, 0]
    
    # Blend
    result = cv2.addWeighted(overlay, 1 - alpha, colored_mask, alpha, 0)
    
    # Draw contour
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result, contours, -1, (0, 255, 255), 2)
    
    return result


# Quick test
if __name__ == "__main__":
    print("Testing ObjectSegmenter...")
    
    segmenter = ObjectSegmenter(
        sam_checkpoint="sam_weights/sam_vit_b_01ec64.pth",
        model_type="vit_b",
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    
    # Create dummy data for testing
    dummy_color = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    dummy_depth = np.ones((480, 640), dtype=np.uint16) * 500  # 50cm
    
    # Add a "object" region (closer to camera)
    dummy_depth[200:300, 250:350] = 400  # 40cm (object)
    
    objects = segmenter.segment_objects_on_table(dummy_color, dummy_depth)
    print(f"Found {len(objects)} objects")
    
    if objects:
        pcd = segmenter.extract_point_cloud(dummy_depth, objects[0]['mask'])
        print(f"Point cloud shape: {pcd.shape}")
