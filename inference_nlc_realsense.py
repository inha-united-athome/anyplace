#!/usr/bin/env python3
"""
AnyPlace Inference for RealSense Camera

Simple inference script based on the original AnyPlace implementation.
Supports both live RealSense camera and saved RGBD data.
Optionally uses Molmo VLM for natural language placement commands.

Usage:
    # Live RealSense camera
    python inference_nlc_realsense.py --checkpoint <ckpt> --live
    
    # With natural language prompt
    python inference_nlc_realsense.py --checkpoint <ckpt> --live --prompt "Place in the empty slot"
    
    # From saved files
    python inference_nlc_realsense.py --checkpoint <ckpt> --parent_pcd <pcd> --child_pcd <pcd>
    
    # With pipeline visualization
    python inference_nlc_realsense.py --checkpoint <ckpt> --live -V
"""

import os
import argparse
import numpy as np
import torch
import cv2
from scipy.spatial.transform import Rotation as R
from typing import List, Tuple, Optional


# ============================================================================
# Utility Functions
# ============================================================================

def fps_downsample_np(points: np.ndarray, n_samples: int) -> np.ndarray:
    """Farthest Point Sampling for numpy arrays."""
    if len(points) <= n_samples:
        if len(points) < n_samples:
            idx = np.random.choice(len(points), n_samples, replace=True)
            return points[idx]
        return points
    
    n_points = len(points)
    selected = np.zeros(n_samples, dtype=np.int64)
    distances = np.full(n_points, np.inf)
    
    selected[0] = np.random.randint(n_points)
    
    for i in range(1, n_samples):
        last_selected = selected[i - 1]
        dist_to_last = np.linalg.norm(points - points[last_selected], axis=1)
        distances = np.minimum(distances, dist_to_last)
        selected[i] = np.argmax(distances)
    
    return points[selected]


def depth_to_pointcloud(depth_image: np.ndarray, 
                        fx: float, fy: float, 
                        cx: float, cy: float) -> np.ndarray:
    """Convert depth image to 3D point cloud."""
    h, w = depth_image.shape
    u = np.arange(w)
    v = np.arange(h)
    u, v = np.meshgrid(u, v)
    
    z = depth_image.astype(np.float32) / 1000.0
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    
    points = np.stack([x, y, z], axis=-1)
    return points


def crop_pointcloud(points: np.ndarray, center: np.ndarray, size: float) -> np.ndarray:
    """Crop point cloud around a center location."""
    half = size / 2
    mask = (
        (points[:, 0] >= center[0] - half) & (points[:, 0] <= center[0] + half) &
        (points[:, 1] >= center[1] - half) & (points[:, 1] <= center[1] + half) &
        (points[:, 2] >= center[2] - half) & (points[:, 2] <= center[2] + half)
    )
    return points[mask]


# ============================================================================
# Occupancy Detection & Free Space Finding
# ============================================================================

class OccupancyDetector:
    """
    Detect occupied regions on table and find free placement locations.
    
    Uses 2D image-space analysis for accurate occupancy detection:
    1. Use table mask to define table region in image space
    2. Compare depth values to find objects above table
    3. Create occupancy grid aligned with image pixels
    """
    
    def __init__(self, 
                 grid_resolution: int = 20,  # Grid cells per dimension (image-based)
                 height_threshold: float = 0.02,  # 2cm above table = occupied
                 min_clearance: int = 1,  # Grid cells clearance
                 verbose: bool = True):
        self.grid_resolution = grid_resolution
        self.height_threshold = height_threshold
        self.min_clearance = min_clearance
        self.verbose = verbose
    
    def detect_occupancy_from_mask(self, 
                                    depth_image: np.ndarray,
                                    table_mask: np.ndarray,
                                    table_height: float) -> Tuple[np.ndarray, dict]:
        """
        Detect occupied regions using 2D mask - follows mask shape (non-rectangular).
        Number of sample points is proportional to mask area.
        
        Args:
            depth_image: Depth image in mm
            table_mask: Binary mask of table region (H, W)
            table_height: Table height in meters
        
        Returns:
            occupancy_grid: Downscaled mask with occupancy info
            grid_info: Dict with grid metadata including sample points
        """
        h, w = depth_image.shape
        depth_m = depth_image.astype(np.float32) / 1000.0
        mask_bool = table_mask > 0
        
        mask_area = mask_bool.sum()
        if mask_area < 100:
            return np.zeros((1, 1), dtype=np.uint8), {'valid': False}
        
        # Calculate step based on mask AREA (proportional sampling)
        # Target: ~1 point per 'points_per_area' pixels
        # Smaller areas get fewer points, larger areas get more points
        points_per_area = 500  # 1 point per 500 pixels
        target_points = max(10, int(mask_area / points_per_area))  # At least 10 points
        target_points = min(target_points, 200)  # At most 200 points
        
        # Calculate step size from target points
        # step^2 ≈ mask_area / target_points
        step = int(np.sqrt(mask_area / target_points))
        step = max(step, 5)  # Minimum 5 pixels per cell
        
        mask_coords = np.where(mask_bool)
        y_min, y_max = mask_coords[0].min(), mask_coords[0].max()
        x_min, x_max = mask_coords[1].min(), mask_coords[1].max()
        
        if self.verbose:
            print(f"[Occupancy] Mask area: {mask_area} px, target points: {target_points}, step: {step} px")
        
        # Calculate global table surface depth using robust statistics
        valid_depth_in_mask = (depth_m > 0.1) & (depth_m < 2.0) & mask_bool
        if valid_depth_in_mask.sum() < 10:
            return np.zeros((1, 1), dtype=np.uint8), {'valid': False}
        
        valid_depths = depth_m[valid_depth_in_mask]
        
        # Use median as table surface (robust to outliers)
        median_depth = np.median(valid_depths)
        # Calculate MAD (Median Absolute Deviation) for noise estimation
        mad = np.median(np.abs(valid_depths - median_depth))
        # Table surface = median + 2*MAD (allows for surface variation)
        global_table_depth = median_depth + 2 * mad
        
        # Dynamic threshold: at least 3cm or 3*MAD (whichever is larger)
        dynamic_threshold = max(0.03, 3 * mad)
        
        if self.verbose:
            print(f"[Occupancy] Depth stats: median={median_depth:.3f}m, MAD={mad:.4f}m")
            print(f"[Occupancy] Table surface: {global_table_depth:.3f}m, object threshold: {dynamic_threshold:.3f}m")
        
        # Sample points within the mask
        sample_points = []  # List of (x, y, occupied) tuples
        occupied_count = 0
        free_count = 0
        
        for y in range(y_min, y_max + 1, step):
            for x in range(x_min, x_max + 1, step):
                # Check if this point is within mask
                if not mask_bool[y, x]:
                    continue
                
                # Get local region around this point
                half_step = step // 2
                y_start = max(0, y - half_step)
                y_end = min(h, y + half_step + 1)
                x_start = max(0, x - half_step)
                x_end = min(w, x + half_step + 1)
                
                cell_mask = mask_bool[y_start:y_end, x_start:x_end]
                cell_depth = depth_m[y_start:y_end, x_start:x_end]
                
                # Get valid depth within mask
                cell_valid = (cell_depth > 0.1) & (cell_depth < 2.0) & cell_mask
                if cell_valid.sum() < 3:
                    sample_points.append((x, y, -1))  # Invalid
                    continue
                
                # Check for objects: depth < global_table_depth - threshold (closer to camera)
                # Using global table depth instead of local, so objects don't mask themselves
                object_mask = (cell_depth > 0.1) & (cell_depth < global_table_depth - dynamic_threshold) & cell_mask
                object_ratio = object_mask.sum() / cell_valid.sum()
                
                is_occupied = object_ratio > 0.15  # 15% of cell has object
                sample_points.append((x, y, 1 if is_occupied else 0))
                
                if is_occupied:
                    occupied_count += 1
                else:
                    free_count += 1
        
        total_valid = occupied_count + free_count
        occupied_ratio = occupied_count / total_valid if total_valid > 0 else 0
        
        if self.verbose:
            print(f"[Occupancy] Mask-based: {len(sample_points)} sample points")
            print(f"[Occupancy] Occupied: {occupied_count}/{total_valid} ({occupied_ratio*100:.1f}%)")
        
        grid_info = {
            'valid': True,
            'sample_points': sample_points,  # List of (x, y, status)
            'x_min': x_min, 'x_max': x_max,
            'y_min': y_min, 'y_max': y_max,
            'step': step,
            'table_height': table_height,
            'occupied_ratio': occupied_ratio,
            'occupied_count': occupied_count,
            'free_count': free_count
        }
        
        # Return dummy grid for compatibility
        return np.zeros((1, 1), dtype=np.uint8), grid_info
    
    def detect_occupancy(self, 
                         table_pcd: np.ndarray,
                         full_pcd: np.ndarray,
                         table_height: float = None) -> Tuple[np.ndarray, dict]:
        """
        Legacy method for backward compatibility.
        Uses 3D point cloud based detection.
        """
        if table_height is None:
            table_height = np.median(table_pcd[:, 2])
        
        # Get table bounds
        x_min, x_max = table_pcd[:, 0].min(), table_pcd[:, 0].max()
        y_min, y_max = table_pcd[:, 1].min(), table_pcd[:, 1].max()
        
        # Create grid
        resolution = 0.02  # 2cm
        nx = max(1, int((x_max - x_min) / resolution) + 1)
        ny = max(1, int((y_max - y_min) / resolution) + 1)
        occupancy_grid = np.zeros((ny, nx), dtype=np.uint8)
        
        # Find points above table (objects)
        z_threshold = table_height - self.height_threshold
        above_table = full_pcd[
            (full_pcd[:, 2] < z_threshold) &
            (full_pcd[:, 2] > table_height - 0.4) &
            (full_pcd[:, 2] > 0.1) &
            (full_pcd[:, 0] >= x_min) & (full_pcd[:, 0] <= x_max) &
            (full_pcd[:, 1] >= y_min) & (full_pcd[:, 1] <= y_max)
        ]
        
        # Count points per cell
        point_counts = np.zeros((ny, nx), dtype=np.int32)
        for pt in above_table:
            ix = int((pt[0] - x_min) / resolution)
            iy = int((pt[1] - y_min) / resolution)
            if 0 <= ix < nx and 0 <= iy < ny:
                point_counts[iy, ix] += 1
        
        # Mark occupied (need at least 5 points)
        occupancy_grid[point_counts >= 5] = 1
        
        grid_info = {
            'x_min': x_min, 'x_max': x_max,
            'y_min': y_min, 'y_max': y_max,
            'resolution': resolution,
            'nx': nx, 'ny': ny,
            'table_height': table_height,
            'occupied_ratio': occupancy_grid.sum() / (nx * ny) if (nx * ny) > 0 else 0
        }
        
        return occupancy_grid, grid_info
    
    def visualize_occupancy_2d(self,
                               color_image: np.ndarray,
                               occupancy_grid: np.ndarray,
                               grid_info: dict) -> np.ndarray:
        """Visualize occupancy following mask shape (non-rectangular)."""
        if not grid_info.get('valid', False):
            return color_image.copy()
        
        display = color_image.copy()
        h, w = display.shape[:2]
        
        sample_points = grid_info.get('sample_points', [])
        
        # Draw sample points following mask shape
        for x, y, status in sample_points:
            if not (0 <= x < w and 0 <= y < h):
                continue
            
            if status == 1:  # Occupied
                cv2.circle(display, (x, y), 8, (0, 0, 0), -1)
                cv2.circle(display, (x, y), 6, (0, 0, 255), -1)
            elif status == 0:  # Free
                cv2.circle(display, (x, y), 6, (0, 0, 0), -1)
                cv2.circle(display, (x, y), 4, (0, 255, 0), -1)
            # status == -1: invalid, don't draw
        
        # Info text
        cv2.putText(display, f"2e. Occupancy Map (Mask-based)", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display, f"Occupied: {grid_info['occupied_ratio']*100:.1f}%", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(display, f"Points: {len(sample_points)} ({grid_info.get('occupied_count', 0)} occ, {grid_info.get('free_count', 0)} free)", 
                    (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return display
    
    def find_free_locations(self,
                            occupancy_grid: np.ndarray,
                            grid_info: dict,
                            object_radius: float = 0.03,
                            n_candidates: int = 10) -> List[np.ndarray]:
        """
        Find free locations on table for placing an object.
        
        Args:
            occupancy_grid: Binary occupancy grid
            grid_info: Grid metadata
            object_radius: Approximate object radius for collision check
            n_candidates: Number of candidate locations to return
        
        Returns:
            List of (x, y, z) free locations
        """
        # Check object footprint (dilate free space check)
        obj_cells = int(object_radius / grid_info['resolution'])
        if obj_cells > 0:
            kernel = np.ones((obj_cells*2+1, obj_cells*2+1), dtype=np.uint8)
            check_grid = cv2.dilate(occupancy_grid, kernel, iterations=1)
        else:
            check_grid = occupancy_grid
        
        # Find free cells
        free_cells = np.where(check_grid == 0)
        if len(free_cells[0]) == 0:
            print("[OccupancyDetector] Warning: No free space found!")
            # Return table center as fallback
            cx = (grid_info['x_min'] + grid_info['x_max']) / 2
            cy = (grid_info['y_min'] + grid_info['y_max']) / 2
            return [np.array([cx, cy, grid_info['table_height']])]
        
        # Convert to 3D coordinates
        free_locations = []
        for iy, ix in zip(free_cells[0], free_cells[1]):
            x = grid_info['x_min'] + ix * grid_info['resolution']
            y = grid_info['y_min'] + iy * grid_info['resolution']
            z = grid_info['table_height']
            free_locations.append(np.array([x, y, z]))
        
        # Sample candidates - prefer WIDE open spaces
        if len(free_locations) > n_candidates:
            # Compute local free space around each point using distance transform
            from scipy import ndimage
            # Distance to nearest occupied cell (higher = more open space)
            inverted = (check_grid == 0).astype(np.float32)
            dist_transform = ndimage.distance_transform_edt(inverted)
            
            scores = []
            for loc in free_locations:
                # Convert back to grid coords
                ix = int((loc[0] - grid_info['x_min']) / grid_info['resolution'])
                iy = int((loc[1] - grid_info['y_min']) / grid_info['resolution'])
                ix = np.clip(ix, 0, dist_transform.shape[1] - 1)
                iy = np.clip(iy, 0, dist_transform.shape[0] - 1)
                
                # Local openness (distance to nearest obstacle)
                openness = dist_transform[iy, ix]
                
                # Distance to edge (avoid table edges)
                dist_to_edge = min(
                    loc[0] - grid_info['x_min'],
                    grid_info['x_max'] - loc[0],
                    loc[1] - grid_info['y_min'],
                    grid_info['y_max'] - loc[1]
                )
                edge_score = min(dist_to_edge / 0.1, 1.0)  # Normalize to [0, 1]
                
                # Primary: openness (how far from obstacles)
                # Secondary: edge avoidance
                score = openness * 10.0 + edge_score
                scores.append(score)
            
            # Select top candidates (widest open spaces)
            indices = np.argsort(scores)[-n_candidates:]
            free_locations = [free_locations[i] for i in indices]
        
        return free_locations
    
    def find_best_free_location(self,
                                 table_pcd: np.ndarray,
                                 full_pcd: np.ndarray,
                                 object_pcd: np.ndarray = None,
                                 table_height: float = None,
                                 preferred_xy: np.ndarray = None) -> np.ndarray:
        """
        Find the best free location for placing an object.
        
        Args:
            table_pcd: Table surface points
            full_pcd: All scene points
            object_pcd: Object to place (for size estimation)
            table_height: Known table height
            preferred_xy: Preferred (x, y) location (checks if free, otherwise finds nearest free)
        
        Returns:
            (x, y, z) best placement location
        """
        # Estimate object radius
        if object_pcd is not None:
            obj_radius = np.linalg.norm(object_pcd[:, :2], axis=1).max()
        else:
            obj_radius = 0.03  # Default 3cm
        
        # Detect occupancy
        occupancy_grid, grid_info = self.detect_occupancy(table_pcd, full_pcd, table_height)
        
        print(f"[OccupancyDetector] Table: {grid_info['nx']}x{grid_info['ny']} grid, "
              f"{grid_info['occupied_ratio']*100:.1f}% occupied")
        
        # If preferred location given, check if free
        if preferred_xy is not None:
            ix = int((preferred_xy[0] - grid_info['x_min']) / grid_info['resolution'])
            iy = int((preferred_xy[1] - grid_info['y_min']) / grid_info['resolution'])
            
            # Check area around preferred location
            obj_cells = int(obj_radius / grid_info['resolution'])
            ix_min = max(0, ix - obj_cells)
            ix_max = min(grid_info['nx'], ix + obj_cells + 1)
            iy_min = max(0, iy - obj_cells)
            iy_max = min(grid_info['ny'], iy + obj_cells + 1)
            
            if 0 <= ix < grid_info['nx'] and 0 <= iy < grid_info['ny']:
                region = occupancy_grid[iy_min:iy_max, ix_min:ix_max]
                if region.sum() == 0:  # Free!
                    print(f"[OccupancyDetector] Preferred location is FREE")
                    return np.array([preferred_xy[0], preferred_xy[1], grid_info['table_height']])
                else:
                    print(f"[OccupancyDetector] Preferred location is OCCUPIED, finding nearest free...")
        
        # Find free locations
        candidates = self.find_free_locations(occupancy_grid, grid_info, obj_radius, n_candidates=20)
        
        if preferred_xy is not None:
            # Return nearest free to preferred
            distances = [np.linalg.norm(c[:2] - preferred_xy) for c in candidates]
            best = candidates[np.argmin(distances)]
        else:
            # Return best overall (last in sorted list = highest score)
            best = candidates[-1] if candidates else np.array([
                (grid_info['x_min'] + grid_info['x_max']) / 2,
                (grid_info['y_min'] + grid_info['y_max']) / 2,
                grid_info['table_height']
            ])
        
        print(f"[OccupancyDetector] Selected free location: [{best[0]:.3f}, {best[1]:.3f}]")
        return best
    
    def visualize_occupancy(self,
                            color_image: np.ndarray,
                            occupancy_grid: np.ndarray,
                            grid_info: dict,
                            processor=None) -> np.ndarray:
        """Wrapper for backward compatibility - uses 2D visualization."""
        return self.visualize_occupancy_2d(color_image, occupancy_grid, grid_info)


# ============================================================================
# Normal-Based Placement (Lightweight Alternative to Diffusion)
# ============================================================================

class NormalBasedPlacement:
    """
    Lightweight placement using depth-based surface normal alignment.
    
    For flat table placements, this is much faster than diffusion:
    - Extract table plane normal from depth (RANSAC)
    - Extract object bottom normal (PCA)
    - Align normals for rotation
    - Snap to table height for translation
    
    ⚡ CPU only, ~1ms inference (vs diffusion ~100ms+)
    """
    
    def __init__(self, 
                 ransac_iterations: int = 100,
                 ransac_threshold: float = 0.005,  # 5mm
                 yaw_candidates: int = 8):
        """
        Args:
            ransac_iterations: Number of RANSAC iterations for plane fitting
            ransac_threshold: Inlier threshold for RANSAC (meters)
            yaw_candidates: Number of yaw angles to try (for collision avoidance)
        """
        self.ransac_iterations = ransac_iterations
        self.ransac_threshold = ransac_threshold
        self.yaw_candidates = yaw_candidates
    
    def fit_plane_ransac(self, points: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Fit plane to point cloud using RANSAC.
        
        Returns:
            normal: (3,) unit normal vector pointing "up"
            d: plane distance from origin
        """
        best_inliers = 0
        best_normal = np.array([0, 0, 1])
        best_d = 0
        
        n_points = len(points)
        if n_points < 3:
            return best_normal, 0.0
        
        for _ in range(self.ransac_iterations):
            # Random 3 points
            idx = np.random.choice(n_points, 3, replace=False)
            p1, p2, p3 = points[idx]
            
            # Compute normal
            v1 = p2 - p1
            v2 = p3 - p1
            normal = np.cross(v1, v2)
            norm = np.linalg.norm(normal)
            if norm < 1e-6:
                continue
            normal = normal / norm
            
            # Ensure normal points "up" (positive z in camera frame, or negative y in some frames)
            if normal[2] < 0:
                normal = -normal
            
            # Plane: normal · (p - p1) = 0  =>  normal · p = d
            d = np.dot(normal, p1)
            
            # Count inliers
            distances = np.abs(np.dot(points, normal) - d)
            inliers = np.sum(distances < self.ransac_threshold)
            
            if inliers > best_inliers:
                best_inliers = inliers
                best_normal = normal
                best_d = d
        
        return best_normal, best_d
    
    def get_object_bottom_normal(self, object_pcd: np.ndarray) -> np.ndarray:
        """
        Get object's "bottom" direction.
        
        For most objects captured by camera, the bottom is simply -Z direction
        (objects are typically upright when captured).
        
        Returns:
            normal: (3,) unit normal of object's presumed bottom face
        """
        # Simple assumption: object is upright, bottom faces -Z
        # This works for most real-world scenarios
        return np.array([0.0, 0.0, -1.0])
    
    def rotation_align_normals(self, 
                                object_normal: np.ndarray, 
                                table_normal: np.ndarray,
                                yaw: float = 0.0) -> np.ndarray:
        """
        Compute rotation matrix that aligns object_normal to -table_normal.
        
        Object bottom should face down onto table (opposite to table normal).
        
        Args:
            object_normal: Object's bottom face normal
            table_normal: Table surface normal (pointing up)
            yaw: Additional rotation around table normal (radians)
        
        Returns:
            R: (3, 3) rotation matrix
        """
        # Target: object_normal → -table_normal (bottom faces down)
        src = object_normal / np.linalg.norm(object_normal)
        dst = -table_normal / np.linalg.norm(table_normal)
        
        # Rotation from src to dst
        v = np.cross(src, dst)
        c = np.dot(src, dst)
        
        if np.linalg.norm(v) < 1e-6:
            # Vectors are parallel
            if c > 0:
                R_align = np.eye(3)
            else:
                # Opposite direction - rotate 180° around any perpendicular axis
                perp = np.array([1, 0, 0]) if abs(src[0]) < 0.9 else np.array([0, 1, 0])
                R_align = R.from_rotvec(np.pi * perp).as_matrix()
        else:
            # Rodrigues' rotation formula
            vx = np.array([
                [0, -v[2], v[1]],
                [v[2], 0, -v[0]],
                [-v[1], v[0], 0]
            ])
            R_align = np.eye(3) + vx + vx @ vx * (1 / (1 + c))
        
        # Add yaw rotation around table normal
        R_yaw = R.from_rotvec(yaw * table_normal).as_matrix()
        
        return R_yaw @ R_align
    
    def predict(self, 
                table_pcd: np.ndarray, 
                object_pcd: np.ndarray,
                placement_xy: np.ndarray = None,
                full_pcd: np.ndarray = None,
                avoid_occupied: bool = True,
                verbose: bool = False) -> np.ndarray:
        """
        Predict placement pose using normal alignment.
        
        Args:
            table_pcd: (N, 3) table/parent point cloud
            object_pcd: (M, 3) object/child point cloud
            placement_xy: (2,) optional x,y placement location
            full_pcd: (K, 3) full scene point cloud (for occupancy detection)
            avoid_occupied: If True, check occupancy and find free location
            verbose: Print debug info
        
        Returns:
            transform: (4, 4) SE(3) transformation matrix
        """
        # 1. Fit table plane
        table_normal, table_d = self.fit_plane_ransac(table_pcd)
        table_height = table_d / np.linalg.norm(table_normal)  # Distance along normal
        
        if verbose:
            print(f"[NormalPlacement] Table normal: [{table_normal[0]:.3f}, {table_normal[1]:.3f}, {table_normal[2]:.3f}]")
            print(f"[NormalPlacement] Table height: {table_height:.4f}m")
        
        # 2. Get object bottom normal
        object_bottom = self.get_object_bottom_normal(object_pcd)
        
        if verbose:
            print(f"[NormalPlacement] Object bottom: [{object_bottom[0]:.3f}, {object_bottom[1]:.3f}, {object_bottom[2]:.3f}]")
        
        # 3. Occupancy check and find free location
        if avoid_occupied and full_pcd is not None:
            occupancy_detector = OccupancyDetector()
            free_location = occupancy_detector.find_best_free_location(
                table_pcd=table_pcd,
                full_pcd=full_pcd,
                object_pcd=object_pcd,
                table_height=table_height,
                preferred_xy=placement_xy
            )
            tx, ty = free_location[0], free_location[1]
            if verbose:
                print(f"[NormalPlacement] Free location: [{tx:.4f}, {ty:.4f}]")
        elif placement_xy is not None:
            tx, ty = placement_xy
        else:
            # Default: center of table
            tx, ty = table_pcd[:, 0].mean(), table_pcd[:, 1].mean()
        
        # 4. Compute rotation (align object bottom to table)
        # For mostly-flat tables (normal close to [0,0,1]), use minimal rotation
        table_tilt = np.arccos(np.clip(table_normal[2], -1, 1)) * 180 / np.pi
        
        if table_tilt < 15:  # Table is nearly horizontal (< 15 degrees tilt)
            # No rotation needed - just translate
            rotation = np.eye(3)
            if verbose:
                print(f"[NormalPlacement] Table tilt: {table_tilt:.1f}° - using identity rotation")
        else:
            # Table is tilted - align object to table surface
            yaw_angles = np.linspace(0, 2*np.pi, self.yaw_candidates, endpoint=False)
            best_yaw = yaw_angles[0]  # Default: no yaw
            rotation = self.rotation_align_normals(object_bottom, table_normal, best_yaw)
            if verbose:
                print(f"[NormalPlacement] Table tilt: {table_tilt:.1f}° - aligning to surface")
        
        # 5. Compute translation
        object_centroid = object_pcd.mean(axis=0)
        rotated_object = (rotation @ object_pcd.T).T
        
        # Find lowest point of rotated object
        rotated_min_z = rotated_object[:, 2].min()
        
        # z: place object so its bottom touches table
        tz = table_height - rotated_min_z + 0.001  # 1mm clearance
        
        # Translation: move rotated object centroid to target
        rotated_centroid = rotation @ object_centroid
        translation = np.array([tx, ty, tz]) - rotated_centroid
        
        # 6. Build transform
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = translation
        
        if verbose:
            euler = R.from_matrix(rotation).as_euler('xyz', degrees=True)
            print(f"[NormalPlacement] Translation: [{translation[0]:.4f}, {translation[1]:.4f}, {translation[2]:.4f}]")
            print(f"[NormalPlacement] Rotation (deg): [{euler[0]:.1f}, {euler[1]:.1f}, {euler[2]:.1f}]")
        
        return transform
    
    def predict_with_yaw_search(self,
                                 table_pcd: np.ndarray,
                                 object_pcd: np.ndarray,
                                 placement_xy: np.ndarray = None,
                                 collision_check_fn=None,
                                 verbose: bool = False) -> Tuple[np.ndarray, float]:
        """
        Predict placement with yaw search for collision avoidance.
        
        Args:
            collision_check_fn: Optional function(transform) -> bool (True if collision)
        
        Returns:
            transform: Best collision-free transform
            yaw: Selected yaw angle
        """
        table_normal, table_d = self.fit_plane_ransac(table_pcd)
        table_height = table_d / np.linalg.norm(table_normal)
        object_bottom = self.get_object_bottom_normal(object_pcd)
        
        yaw_angles = np.linspace(0, 2*np.pi, self.yaw_candidates, endpoint=False)
        
        for yaw in yaw_angles:
            rotation = self.rotation_align_normals(object_bottom, table_normal, yaw)
            
            object_centroid = object_pcd.mean(axis=0)
            rotated_object = (rotation @ object_pcd.T).T
            rotated_min_z = rotated_object[:, 2].min()
            
            if placement_xy is not None:
                tx, ty = placement_xy
            else:
                tx, ty = table_pcd[:, 0].mean(), table_pcd[:, 1].mean()
            
            tz = table_height - rotated_min_z + 0.001
            rotated_centroid = rotation @ object_centroid
            translation = np.array([tx, ty, tz]) - rotated_centroid
            
            transform = np.eye(4)
            transform[:3, :3] = rotation
            transform[:3, 3] = translation
            
            # Check collision
            if collision_check_fn is None or not collision_check_fn(transform):
                if verbose:
                    print(f"[NormalPlacement] Selected yaw: {np.degrees(yaw):.1f}°")
                return transform, yaw
        
        # Fallback: return first candidate
        if verbose:
            print("[NormalPlacement] Warning: All yaw candidates have collision")
        return transform, yaw_angles[0]


# ============================================================================
# SAM (Segment Anything Model) for Object Segmentation
# ============================================================================

class SAMSegmenter:
    """
    SAM for click-based object segmentation.
    Used to extract Child PCD from camera view.
    """
    
    def __init__(self, checkpoint_path: str = "sam_weights/sam_vit_b_01ec64.pth",
                 model_type: str = "vit_b", device: str = "cuda"):
        self.checkpoint_path = checkpoint_path
        self.model_type = model_type
        self.device = device
        self.sam = None
        self.predictor = None
        self.current_image = None
        self.size_preference = 'largest'  # Default: largest mask (best for multi-color objects)
        
    def load(self):
        """Load SAM model."""
        if self.sam is not None:
            return self
        
        print("Loading SAM...")
        
        try:
            from segment_anything import sam_model_registry, SamPredictor
            
            if not os.path.exists(self.checkpoint_path):
                print(f"  ⚠ SAM checkpoint not found: {self.checkpoint_path}")
                return self
            
            self.sam = sam_model_registry[self.model_type](checkpoint=self.checkpoint_path)
            self.sam.to(self.device)
            self.predictor = SamPredictor(self.sam)
            
            print("✓ SAM loaded successfully")
            
        except ImportError:
            print("  ⚠ segment_anything not installed. Run: pip install segment-anything")
        except Exception as e:
            print(f"  ⚠ Failed to load SAM: {e}")
        
        return self
    
    def set_image(self, image: np.ndarray):
        """Set image for segmentation (BGR format from OpenCV)."""
        if self.predictor is None:
            return
        
        self.current_image = image
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self.predictor.set_image(image_rgb)
    
    def segment_at_point(self, point: Tuple[int, int], 
                         multimask: bool = True,
                         size_preference: str = 'largest') -> Optional[np.ndarray]:
        """
        Segment object at given point.
        
        Args:
            point: (x, y) pixel coordinates
            multimask: If True, returns multiple masks and picks based on size_preference
            size_preference: 'largest', 'smallest', 'medium', or 'best_score'
                           - 'largest': Best for multi-colored objects (rubiks cube)
                           - 'smallest': Best for small precise regions
                           - 'medium': Balanced
                           - 'best_score': Original SAM behavior (highest confidence)
            
        Returns:
            Binary mask (H, W) or None if failed
        """
        if self.predictor is None:
            print("  ⚠ SAM not loaded")
            return None
        
        try:
            input_point = np.array([[point[0], point[1]]])
            input_label = np.array([1])  # 1 = foreground
            
            masks, scores, logits = self.predictor.predict(
                point_coords=input_point,
                point_labels=input_label,
                multimask_output=multimask
            )
            
            if multimask:
                # Pick mask based on size preference
                # SAM returns 3 masks: small, medium, large
                # For objects like rubiks cube, we want the largest one
                mask_sizes = [m.sum() for m in masks]
                
                if size_preference == 'largest':
                    best_idx = np.argmax(mask_sizes)
                elif size_preference == 'smallest':
                    best_idx = np.argmin(mask_sizes)
                elif size_preference == 'medium':
                    # Pick middle-sized mask
                    sorted_indices = np.argsort(mask_sizes)
                    best_idx = sorted_indices[len(sorted_indices) // 2]
                else:  # 'best_score' - original behavior
                    best_idx = np.argmax(scores)
                
                mask = masks[best_idx]
                print(f"    SAM masks: {[int(s) for s in mask_sizes]} px, selected: {size_preference} ({int(mask_sizes[best_idx])} px)")
            else:
                mask = masks[0]
            
            return mask.astype(np.uint8)
            
        except Exception as e:
            print(f"  ⚠ SAM segmentation error: {e}")
            return None
    
    def extract_pointcloud(self, mask: np.ndarray, depth_image: np.ndarray,
                           fx: float, fy: float, cx: float, cy: float,
                           depth_min: float = 0.1, depth_max: float = 2.0) -> np.ndarray:
        """
        Extract point cloud from masked region.
        
        Args:
            mask: Binary mask (H, W)
            depth_image: Depth image in mm
            fx, fy, cx, cy: Camera intrinsics
            
        Returns:
            Point cloud (N, 3) centered at origin
        """
        # Get points from depth
        points = depth_to_pointcloud(depth_image, fx, fy, cx, cy)
        
        # Apply mask
        mask_bool = mask.astype(bool)
        masked_points = points[mask_bool].reshape(-1, 3)
        
        # Filter by depth
        valid = (masked_points[:, 2] > depth_min) & (masked_points[:, 2] < depth_max)
        masked_points = masked_points[valid]
        
        if len(masked_points) < 10:
            print(f"  ⚠ Too few points in mask: {len(masked_points)}")
            return np.array([])
        
        # Center at origin (for AnyPlace)
        centroid = masked_points.mean(axis=0)
        centered_points = masked_points - centroid
        
        # Downsample if too many points
        if len(centered_points) > 4096:
            centered_points = fps_downsample_np(centered_points, 4096)
        
        return centered_points.astype(np.float32)
    
    def visualize_mask(self, image: np.ndarray, mask: np.ndarray, 
                       color: Tuple[int, int, int] = (0, 255, 0),
                       alpha: float = 0.5) -> np.ndarray:
        """Overlay mask on image."""
        display = image.copy()
        mask_bool = mask.astype(bool)
        
        overlay = display.copy()
        overlay[mask_bool] = color
        
        cv2.addWeighted(overlay, alpha, display, 1 - alpha, 0, display)
        
        # Draw contour
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(display, contours, -1, color, 2)
        
        return display


# ============================================================================
# Smart Table Extraction with SAM + VLM
# ============================================================================

class SmartTableExtractor:
    """
    Smart Surface Extraction using SAM + Molmo VLM.
    
    Automatically determines the placement surface based on prompt:
    - No prompt or "on the table" → table is the surface
    - "on the rubiks cube" → rubiks cube is the surface  
    - "on top of the box" → box is the surface
    
    Benefits:
    - No parameter tuning needed
    - Robust to lighting, texture, clutter
    - Works with any surface shape/material
    - Automatically adapts to prompt context
    """
    
    def __init__(self, sam: 'SAMSegmenter', vlm: 'MolmoVLM'):
        self.sam = sam
        self.vlm = vlm
        self.last_table_mask = None
        self.last_table_center = None
        self.last_surface_name = "table"  # Name of detected surface
    
    def parse_surface_from_prompt(self, prompt: str) -> str:
        """
        Extract placement surface from natural language prompt.
        
        Examples:
            "on the rubiks cube" → "rubiks cube"
            "place it on top of the box" → "box"
            "on the red book" → "red book"
            "next to the bottle" → "table" (default, placement is beside not on)
            "on table between cube and keyboard" → "table" (between = on table surface)
            None → "table"
        """
        if prompt is None:
            return "table"
        
        prompt_lower = prompt.lower().strip()
        
        import re
        
        # Special case: "between X and Y" → placement is on table surface between objects
        # The actual objects are reference points, not the placement surface
        if 'between' in prompt_lower:
            # Check if there's a surface mentioned before "between"
            # e.g., "on table between" → table is the surface
            # e.g., "between cube and keyboard" → default to table
            surface_before_between = re.search(r'on\s+(?:the\s+)?(\w+)\s+between', prompt_lower)
            if surface_before_between:
                return surface_before_between.group(1)
            return "table"
        
        # Patterns that indicate surface: "on the X", "on top of the X", "onto the X"
        # Match patterns like "on the X", "on top of the X", "onto the X", "upon the X"
        patterns = [
            r'on\s+top\s+of\s+(?:the\s+)?(.+?)(?:\s*$|\s*,|\s+and\s+)',
            r'onto\s+(?:the\s+)?(.+?)(?:\s*$|\s*,|\s+and\s+)',
            r'upon\s+(?:the\s+)?(.+?)(?:\s*$|\s*,|\s+and\s+)',
            r'on\s+(?:the\s+)?(.+?)(?:\s*$|\s*,|\s+and\s+)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, prompt_lower)
            if match:
                surface = match.group(1).strip()
                # Clean up common trailing words
                surface = re.sub(r'\s+(please|now|here)$', '', surface)
                if surface and surface != "table":
                    return surface
        
        # Default to table
        return "table"
    
    def extract_surface(self, color_image: np.ndarray, depth_image: np.ndarray,
                        fx: float, fy: float, cx: float, cy: float,
                        depth_min: float = 0.1, depth_max: float = 2.0,
                        prompt: str = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Extract placement surface point cloud using SAM + VLM.
        
        Automatically determines surface from prompt context.
        
        Args:
            color_image: BGR image
            depth_image: Depth in mm
            fx, fy, cx, cy: Camera intrinsics
            depth_min, depth_max: Depth range filter (meters)
            prompt: Natural language placement prompt (e.g., "on the rubiks cube")
            
        Returns:
            (surface_points, surface_mask) - point cloud and 2D mask
        """
        if self.vlm is None or self.vlm.model is None:
            print("  ⚠ VLM not loaded, falling back to RANSAC")
            return np.array([]), None
            
        if self.sam is None or self.sam.predictor is None:
            print("  ⚠ SAM not loaded, falling back to RANSAC")
            return np.array([]), None
        
        # Step 1: Determine surface from prompt
        surface_name = self.parse_surface_from_prompt(prompt)
        self.last_surface_name = surface_name
        
        # For "table", use free space detection instead of VLM pointing
        # VLM often fails to point at generic surfaces like "table"
        if surface_name == "table":
            print(f"  Surface: 'table' - using free space detection (not VLM)")
            # Return empty to trigger RANSAC fallback, which works better for tables
            return np.array([]), None
        
        # Create VLM prompt to find surface center
        vlm_prompt = f"Point to the center of the top surface of the {surface_name}"
        
        print(f"  Surface: '{surface_name}' (from prompt: '{prompt}')")
        
        # Step 2: Ask VLM to point to surface center
        surface_center = self.vlm.predict_placement_location(color_image, vlm_prompt)
        
        if surface_center is None:
            print(f"  ⚠ VLM couldn't find '{surface_name}'")
            # Fallback to table if specific surface not found
            if surface_name != "table":
                print("  Falling back to table...")
                return self.extract_surface(color_image, depth_image, fx, fy, cx, cy,
                                            depth_min, depth_max, prompt=None)
            return np.array([]), None
        
        self.last_table_center = surface_center
        print(f"  VLM found '{surface_name}' center: {surface_center}")
        
        # Step 3: Set image and segment with SAM
        self.sam.set_image(color_image)
        surface_mask = self.sam.segment_at_point(surface_center, multimask=True,
                                                   size_preference=self.sam.size_preference)
        
        if surface_mask is None:
            print("  ⚠ SAM segmentation failed")
            return np.array([]), None
        
        self.last_table_mask = surface_mask
        
        # Step 4: Extract point cloud from mask
        h, w = depth_image.shape
        
        # Create full point cloud
        points = depth_to_pointcloud(depth_image, fx, fy, cx, cy)
        depth_m = depth_image.astype(np.float32) / 1000.0
        
        # Get reference depth at the clicked point (table surface height)
        cx_int, cy_int = int(surface_center[0]), int(surface_center[1])
        ref_depth = depth_m[cy_int, cx_int]
        
        if ref_depth > 0.1:
            # Filter mask to only include pixels at similar depth (same surface)
            # This removes objects on the table and other surfaces at different heights
            depth_tolerance = 0.03  # 3cm tolerance for table surface
            same_surface = np.abs(depth_m - ref_depth) < depth_tolerance
            
            # Combine with SAM mask - keep only pixels that are both in mask AND at same depth
            refined_mask = surface_mask.astype(bool) & same_surface
            
            # Check if refined mask is not too small
            if refined_mask.sum() > 1000:
                surface_mask = (refined_mask * 255).astype(np.uint8)
                print(f"  ✓ Refined mask to same surface (depth tolerance: {depth_tolerance*100:.0f}cm)")
        
        points = points.reshape(-1, 3)
        
        # Apply mask
        mask_flat = surface_mask.reshape(-1).astype(bool)
        surface_points = points[mask_flat]
        
        # Filter by depth
        valid = (surface_points[:, 2] > depth_min) & (surface_points[:, 2] < depth_max)
        surface_points = surface_points[valid]
        
        self.last_table_mask = surface_mask  # Update to refined mask
        
        print(f"  ✓ '{surface_name}' extracted: {len(surface_points)} points")
        
        return surface_points, surface_mask
    
    # Keep backward compatibility
    def extract_table(self, color_image: np.ndarray, depth_image: np.ndarray,
                      fx: float, fy: float, cx: float, cy: float,
                      depth_min: float = 0.1, depth_max: float = 2.0,
                      prompt: str = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Backward compatible alias for extract_surface."""
        return self.extract_surface(color_image, depth_image, fx, fy, cx, cy,
                                    depth_min, depth_max, prompt)
    
    def get_table_height(self, table_points: np.ndarray) -> float:
        """Get average surface height (z coordinate in camera frame)."""
        if len(table_points) == 0:
            return 0.7  # Default
        return table_points[:, 2].mean()
    
    def visualize(self, image: np.ndarray) -> np.ndarray:
        """Visualize surface mask and center on image."""
        display = image.copy()
        
        if self.last_table_mask is not None:
            # Use different colors for different surfaces
            if self.last_surface_name == "table":
                color = (255, 165, 0)  # Orange for table
            else:
                color = (255, 0, 255)  # Magenta for other surfaces
            display = self.sam.visualize_mask(display, self.last_table_mask, 
                                              color=color, alpha=0.3)
        
        if self.last_table_center is not None:
            cx, cy = self.last_table_center
            cv2.circle(display, (cx, cy), 10, (0, 255, 255), -1)  # Yellow center
            cv2.putText(display, self.last_surface_name.title(), (cx + 15, cy), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        return display


# ============================================================================
# Molmo VLM for Natural Language Placement
# ============================================================================

class MolmoVLM:
    """
    Molmo Vision-Language Model for pointing-based placement location prediction.
    
    Molmo can "point" to locations in images, which we use to determine
    where objects should be placed based on natural language commands.
    """
    
    def __init__(self, device: str = 'cuda', use_4bit: bool = True):
        self.device = device
        self.model = None
        self.processor = None
        self.use_4bit = use_4bit
        self.sam = None  # Optional SAM reference for edge-based between detection
    
    def set_sam(self, sam_segmenter):
        """Set SAM segmenter for edge-based between detection."""
        self.sam = sam_segmenter
        
    def load(self):
        """Load Molmo model."""
        if self.model is not None:
            return self
        
        print("Loading Molmo VLM...")
        
        try:
            from transformers import AutoModelForCausalLM, AutoProcessor
            
            if self.use_4bit:
                model_name = "cyan2k/molmo-7B-D-bnb-4bit"
                print(f"  Loading 4-bit quantized: {model_name}")
            else:
                model_name = "allenai/Molmo-7B-D-0924"
                print(f"  Loading full precision: {model_name}")
            
            self.processor = AutoProcessor.from_pretrained(
                model_name,
                trust_remote_code=True,
                torch_dtype='auto',
                device_map='auto'
            )
            
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                trust_remote_code=True,
                torch_dtype='auto',
                device_map='auto'
            )
            
            print("✓ Molmo VLM loaded successfully")
            return self
            
        except Exception as e:
            print(f"⚠ Failed to load Molmo: {e}")
            print("  VLM features will be disabled")
            return self
    
    def predict_placement_location(self, image: np.ndarray, prompt: str) -> tuple:
        """
        Predict placement location from image and natural language prompt.
        
        Args:
            image: BGR image from camera
            prompt: Natural language placement instruction
            
        Returns:
            (x, y) pixel coordinates or None if failed
        """
        if self.model is None or self.processor is None:
            print("⚠ VLM not loaded")
            return None
        
        try:
            from PIL import Image as PILImage
            import re
            
            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = PILImage.fromarray(image_rgb)
            h, w = image.shape[:2]
            
            # Create pointing prompt - handle spatial relations like "between A and B"
            prompt_lower = prompt.lower()
            
            # Check for "between A and B" pattern - use two-point midpoint method
            between_match = re.search(r'between\s+(?:the\s+)?(\w+)\s+and\s+(?:the\s+)?(\w+)', prompt_lower)
            if between_match:
                object_a = between_match.group(1)
                object_b = between_match.group(2)
                print(f"  [BETWEEN MODE] Finding gap between '{object_a}' and '{object_b}'")
                midpoint = self.find_midpoint_between(image, object_a, object_b, sam_segmenter=self.sam)
                if midpoint:
                    return midpoint
                else:
                    print("  ⚠ Midpoint method failed, falling back to direct prompt")
            
            # Check for spatial relation patterns
            if 'between' in prompt_lower:
                # "place between A and B" → more explicit prompt
                vlm_prompt = f"Look at the image. I want to {prompt}. Point to the exact center point of that location. Just point to one spot."
            elif any(word in prompt_lower for word in ['next to', 'beside', 'near', 'left of', 'right of', 'in front of', 'behind']):
                # Spatial relation with single object
                vlm_prompt = f"Look at the image. I want to {prompt}. Point to where I should place the object. Just point to one location."
            elif any(word in prompt_lower for word in ['on', 'on top of', 'above']):
                # Surface placement
                vlm_prompt = f"Point to the center of the surface where I should {prompt}. Just point to the single best location."
            else:
                # Default prompt
                vlm_prompt = f"Point to the location where I should {prompt}. Just point to the single best location."
            
            print(f"  VLM prompt: {vlm_prompt}")
            
            # Process inputs
            inputs = self.processor.process(
                images=[pil_image],
                text=vlm_prompt
            )
            inputs = {k: v.to(self.model.device).unsqueeze(0) for k, v in inputs.items()}
            
            # Get tokenizer (handle different processor types)
            tokenizer = getattr(self.processor, 'tokenizer', None)
            if tokenizer is None:
                # Some processors have tokenizer as a property
                tokenizer = self.processor
            
            # Create generation config (per official example)
            from transformers import GenerationConfig
            gen_config = GenerationConfig(
                max_new_tokens=200,
                stop_strings="<|endoftext|>"
            )
            
            # Generate response (GenerationConfig is 2nd positional arg!)
            with torch.no_grad():
                output = self.model.generate_from_batch(
                    inputs,
                    gen_config,
                    tokenizer=tokenizer
                )
            
            # Decode response
            generated_tokens = output[0, inputs['input_ids'].size(1):]
            response = self.processor.tokenizer.decode(generated_tokens, skip_special_tokens=True)
            
            print(f"  VLM response: {response[:100]}...")
            
            # Parse pointing coordinates from Molmo output
            # Molmo outputs points as <point x="XX.X" y="XX.X" alt="description"/>
            # Coordinates are in 0-100 range (percentage of image dimensions)
            
            # Try XML format first
            point_match = re.search(r'<point.*?x="([\d.]+)".*?y="([\d.]+)"', response)
            if point_match:
                x_val = float(point_match.group(1))
                y_val = float(point_match.group(2))
                
                # Molmo uses 0-100 range
                if x_val > 1.0 or y_val > 1.0:
                    x = int(x_val * w / 100.0)
                    y = int(y_val * h / 100.0)
                else:
                    x = int(x_val * w)
                    y = int(y_val * h)
                
                # Clamp to valid range
                x = max(0, min(w-1, x))
                y = max(0, min(h-1, y))
                
                print(f"  ✓ Parsed point (XML): raw=({x_val}, {y_val}) → pixel=({x}, {y})")
                return (x, y)
            
            # Try coordinate patterns
            coord_patterns = [
                r'\(([\d.]+),\s*([\d.]+)\)',  # (0.45, 0.62) or (320, 240)
                r'x[=:]\s*([\d.]+).*?y[=:]\s*([\d.]+)',  # x=0.45, y=0.62
                r'([\d.]+)\s*,\s*([\d.]+)',  # 0.45, 0.62
            ]
            
            for pattern in coord_patterns:
                match = re.search(pattern, response, re.IGNORECASE)
                if match:
                    x_val = float(match.group(1))
                    y_val = float(match.group(2))
                    
                    # Determine coordinate type and convert
                    if x_val <= 1.0 and y_val <= 1.0:
                        # Normalized 0-1
                        x = int(x_val * w)
                        y = int(y_val * h)
                    elif x_val <= 100.0 and y_val <= 100.0:
                        # Percentage 0-100
                        x = int(x_val * w / 100.0)
                        y = int(y_val * h / 100.0)
                    else:
                        # Pixel coordinates
                        x = int(x_val)
                        y = int(y_val)
                    
                    # Clamp to valid range
                    x = max(0, min(w-1, x))
                    y = max(0, min(h-1, y))
                    
                    if 0 <= x < w and 0 <= y < h:
                        print(f"  ✓ Parsed point: raw=({x_val}, {y_val}) → pixel=({x}, {y})")
                        return (x, y)
            
            print("  ⚠ Could not parse coordinates from response")
            return None
            
        except Exception as e:
            print(f"  ⚠ VLM inference error: {e}")
            return None
    
    def find_midpoint_between(self, image: np.ndarray, object_a: str, object_b: str, 
                                sam_segmenter=None) -> tuple:
        """
        Find the midpoint between two objects using their edges (not centers).
        
        Uses SAM to segment each object and finds the gap between their bounding boxes.
        
        Args:
            image: BGR image
            object_a: First object name (e.g., "cube")
            object_b: Second object name (e.g., "keyboard")
            sam_segmenter: Optional SAM segmenter for edge detection
            
        Returns:
            (x, y) pixel coordinates of midpoint between edges, or None if failed
        """
        if self.model is None or self.processor is None:
            return None
        
        try:
            from PIL import Image as PILImage
            import re
            
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = PILImage.fromarray(image_rgb)
            h, w = image.shape[:2]
            
            def get_point(obj_name):
                """Get center point of an object"""
                prompt = f"Point to the center of the {obj_name}. Just point to one spot."
                
                inputs = self.processor.process(images=[pil_image], text=prompt)
                inputs = {k: v.to(self.model.device).unsqueeze(0) for k, v in inputs.items()}
                
                tokenizer = getattr(self.processor, 'tokenizer', self.processor)
                
                from transformers import GenerationConfig
                gen_config = GenerationConfig(max_new_tokens=200, stop_strings="<|endoftext|>")
                
                with torch.no_grad():
                    output = self.model.generate_from_batch(inputs, gen_config, tokenizer=tokenizer)
                
                generated_tokens = output[0, inputs['input_ids'].size(1):]
                response = self.processor.tokenizer.decode(generated_tokens, skip_special_tokens=True)
                
                # Parse point
                point_match = re.search(r'<point.*?x="([\d.]+)".*?y="([\d.]+)"', response)
                if point_match:
                    x_pct = float(point_match.group(1))
                    y_pct = float(point_match.group(2))
                    x = int(x_pct * w / 100.0)
                    y = int(y_pct * h / 100.0)
                    return (x, y)
                return None
            
            # Find both objects
            print(f"  Finding '{object_a}'...")
            point_a = get_point(object_a)
            print(f"  Finding '{object_b}'...")
            point_b = get_point(object_b)
            
            if point_a is None:
                print(f"  ⚠ Could not find '{object_a}'")
                return None
            if point_b is None:
                print(f"  ⚠ Could not find '{object_b}'")
                return None
            
            print(f"  ✓ {object_a} center: {point_a}, {object_b} center: {point_b}")
            
            # If SAM is available, find edges using segmentation
            if sam_segmenter is not None and sam_segmenter.predictor is not None:
                try:
                    sam_segmenter.set_image(image)
                    
                    # Segment object A
                    mask_a = sam_segmenter.segment_at_point(point_a, multimask=True, size_preference='medium')
                    # Segment object B
                    mask_b = sam_segmenter.segment_at_point(point_b, multimask=True, size_preference='medium')
                    
                    if mask_a is not None and mask_b is not None:
                        # Get bounding boxes
                        def get_bbox(mask):
                            coords = np.where(mask > 0)
                            if len(coords[0]) == 0:
                                return None
                            y_min, y_max = coords[0].min(), coords[0].max()
                            x_min, x_max = coords[1].min(), coords[1].max()
                            return (x_min, y_min, x_max, y_max)
                        
                        bbox_a = get_bbox(mask_a)
                        bbox_b = get_bbox(mask_b)
                        
                        if bbox_a and bbox_b:
                            # Determine which object is left/right (based on x center)
                            center_a_x = (bbox_a[0] + bbox_a[2]) // 2
                            center_b_x = (bbox_b[0] + bbox_b[2]) // 2
                            
                            if center_a_x < center_b_x:
                                # A is left, B is right
                                edge_a = bbox_a[2]  # right edge of A
                                edge_b = bbox_b[0]  # left edge of B
                            else:
                                # B is left, A is right
                                edge_a = bbox_a[0]  # left edge of A
                                edge_b = bbox_b[2]  # right edge of B
                            
                            # Midpoint between edges
                            mid_x = (edge_a + edge_b) // 2
                            # Y: average of both centers
                            mid_y = (point_a[1] + point_b[1]) // 2
                            
                            print(f"  ✓ Edge-based: A bbox={bbox_a}, B bbox={bbox_b}")
                            print(f"  ✓ Gap midpoint: ({mid_x}, {mid_y})")
                            
                            return (mid_x, mid_y)
                except Exception as e:
                    print(f"  ⚠ SAM edge detection failed: {e}, using center fallback")
            
            # Fallback: simple center midpoint
            mid_x = (point_a[0] + point_b[0]) // 2
            mid_y = (point_a[1] + point_b[1]) // 2
            
            print(f"  ✓ Center midpoint (fallback): ({mid_x}, {mid_y})")
            
            return (mid_x, mid_y)
            
        except Exception as e:
            print(f"  ⚠ Midpoint finding error: {e}")
            return None
    
    def __enter__(self):
        return self.load()
    
    def __exit__(self, *args):
        pass


# ============================================================================
# Model Loading
# ============================================================================

class SinusoidalPosEmb(torch.nn.Module):
    """Sinusoidal positional embedding for timestep conditioning."""
    def __init__(self, dim: int, max_pos: int = None):
        super().__init__()
        self.dim = dim
        self.max_pos = max_pos

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        half_dim = self.dim // 2
        emb = np.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, :, None] * emb[None, None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


def load_anyplace_model(checkpoint_path: str, device: str = 'cuda'):
    """Load AnyPlace model from checkpoint."""
    print(f"Loading AnyPlace model from: {checkpoint_path}")
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    # Try anyplace_inference module first
    try:
        from anyplace_inference.pose_model import build_model_from_checkpoint
        model = build_model_from_checkpoint(checkpoint_path, device=device)
        print("✓ Model loaded via anyplace_inference")
        return model
    except ImportError:
        pass
    
    # Try original AnyPlace
    try:
        from anyplace_official.anyplace.model.transformer.policy import (
            NSMTransformerSingleTransformationRegression
        )
        
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        args = checkpoint.get('args', {})
        model_args = args.get('model', {}).get('nsm_transformer', {})
        
        model = NSMTransformerSingleTransformationRegression(
            feat_dim=model_args.get('feat_dim', 3),
            hidden_dim=model_args.get('hidden_dim', 256),
            n_heads=model_args.get('n_heads', 4),
            n_blocks=model_args.get('n_blocks', 4),
            n_pts=model_args.get('n_pts', 512),
            pn_pts=model_args.get('pn_pts', 1024),
            cn_pts=model_args.get('cn_pts', 1024),
            use_timestep_emb=True,
            max_timestep=5,
            mc_vis=None
        ).to(device)
        
        model.load_state_dict(checkpoint['refine_pose_model_state_dict'])
        model.eval()
        print("✓ Model loaded via anyplace_official")
        return model
        
    except Exception as e:
        print(f"Error loading model: {e}")
        raise


# ============================================================================
# AnyPlace Inference
# ============================================================================

class AnyPlaceInference:
    """
    AnyPlace inference class for object placement prediction.
    
    Based on the original AnyPlace diffusion-style iterative refinement:
    - Takes parent (scene) and child (object) point clouds
    - Runs n_iters iterations with timestep conditioning
    - Outputs 4x4 transformation matrix
    """
    
    def __init__(self, checkpoint_path: str, device: str = 'cuda',
                 n_iters: int = 50, n_crop: int = 1024):
        self.device = device
        self.n_iters = n_iters
        self.n_crop = n_crop
        
        self.model = load_anyplace_model(checkpoint_path, device)
        self.model.eval()
        
        if hasattr(self.model, 'pos_emb_max_timestep') and self.model.pos_emb_max_timestep:
            self.n_diff_steps = self.model.pos_emb_max_timestep
        else:
            self.n_diff_steps = 5
        
        self.use_timestep_emb = getattr(self.model, 'use_timestep_emb', True)
        self._compute_timestep_schedule()
        
        print(f"AnyPlace initialized: n_iters={self.n_iters}, n_diff_steps={self.n_diff_steps}")
    
    def _compute_timestep_schedule(self, decay_factor: int = 20):
        """Compute timestep embedding schedule."""
        factor = decay_factor ** np.arange(1, 1 + self.n_diff_steps)
        nom = np.ceil((factor / factor.sum()) * self.n_iters).astype(int)
        scale = self.n_iters / nom.sum()
        nom = np.ceil(scale * nom).astype(int)[::-1]
        nom[0] -= nom.sum() - self.n_iters
        per_temb = nom[::-1]
        
        self.iter_to_temb = []
        for ii in range(self.n_diff_steps):
            for _ in range(per_temb[ii]):
                self.iter_to_temb.append(np.clip(self.n_diff_steps - ii - 1, 0, None))
        
        while len(self.iter_to_temb) < self.n_iters:
            self.iter_to_temb.append(0)
    
    def predict(self, parent_pcd: np.ndarray, child_pcd: np.ndarray,
                init_position: np.ndarray = None, init_rotation: np.ndarray = None,
                verbose: bool = True) -> np.ndarray:
        """
        Predict placement pose.
        
        Args:
            parent_pcd: Scene point cloud (N x 3)
            child_pcd: Object point cloud (M x 3)
            init_position: Initial position (default: parent mean)
            init_rotation: Initial rotation 3x3 (default: identity)
            
        Returns:
            4x4 transformation matrix
        """
        N_crop = self.n_crop
        
        # If init_position is specified, crop parent_pcd around that location
        # This constrains the model to place the object near the target location
        if init_position is not None:
            crop_radius = 0.15  # 15cm radius around target
            dists = np.linalg.norm(parent_pcd - init_position, axis=1)
            mask = dists < crop_radius
            if mask.sum() > 100:
                parent_pcd = parent_pcd[mask]
                if verbose:
                    print(f"  Cropped parent to {len(parent_pcd)} pts around target")
        
        # Downsample
        parent_pcd = fps_downsample_np(parent_pcd.astype(np.float32), N_crop)
        child_pcd = fps_downsample_np(child_pcd.astype(np.float32), N_crop)
        
        # Compute means
        parent_mean = parent_pcd.mean(axis=0)
        child_mean = child_pcd.mean(axis=0)
        
        # Center
        parent_cent = parent_pcd - parent_mean
        child_cent = child_pcd - child_mean
        
        # Initial state
        # init_position is in world coordinates
        # The model expects child_start_pcd_mean to be in world coordinates
        if init_position is None:
            # Default: start at parent center
            init_position = parent_mean.copy()
        
        if init_rotation is None:
            init_rotation = np.eye(3)
        
        if verbose and init_position is not None:
            print(f"  Init position (world): [{init_position[0]:.4f}, {init_position[1]:.4f}, {init_position[2]:.4f}]")
        
        # To torch
        parent_t = torch.from_numpy(parent_cent).float().unsqueeze(0).to(self.device)
        child_t = torch.from_numpy(child_cent).float().unsqueeze(0).to(self.device)
        parent_mean_t = torch.from_numpy(parent_mean).float().unsqueeze(0).to(self.device)
        
        # child_mean_current is in WORLD coordinates (model expects this)
        child_mean_current = torch.from_numpy(init_position).float().unsqueeze(0).to(self.device)
        init_rot_t = torch.from_numpy(init_rotation).float().unsqueeze(0).to(self.device)
        child_current = torch.bmm(init_rot_t, child_t.transpose(1, 2)).transpose(1, 2)
        
        cumulative_rot = init_rot_t.clone()
        
        if verbose:
            print(f"Running {self.n_iters} iterations...")
        
        with torch.no_grad():
            for ii in range(self.n_iters):
                model_input = {
                    'parent_start_pcd': parent_t,
                    'child_start_pcd': child_current,
                    'parent_start_pcd_mean': parent_mean_t,
                    'child_start_pcd_mean': child_mean_current,
                }
                
                if self.use_timestep_emb and hasattr(self.model, 'pos_emb'):
                    temb = self.iter_to_temb[ii]
                    timestep = torch.ones((1, 1)).float().to(self.device) * temb
                    model_input['timestep_emb'] = self.model.pos_emb(timestep)
                
                output = self.model(model_input)
                
                rot_mat = output['rot_mat']
                trans = output['trans']
                
                if rot_mat.dim() == 4:
                    rot_mat = rot_mat[:, 0, :, :]
                if trans.dim() == 3:
                    trans = trans[:, 0, :]
                
                step_size = 1.0 * (self.n_iters - ii) / self.n_iters
                
                child_current = torch.bmm(rot_mat, child_current.transpose(1, 2)).transpose(1, 2)
                cumulative_rot = torch.bmm(rot_mat, cumulative_rot)
                # Reduce translation step to keep near init_position (0.1 = 10% of model output)
                trans_scale = 0.1
                child_mean_current = child_mean_current + trans * step_size * trans_scale
        
        # Build output transform
        final_rot = cumulative_rot.squeeze().cpu().numpy()
        
        # child_mean_current is already in world coordinates
        final_trans = child_mean_current.squeeze().cpu().numpy()
        
        tmat = np.eye(4)
        tmat[:3, :3] = final_rot
        tmat[:3, 3] = final_trans
        
        # Account for original child mean
        tf_cent = np.eye(4)
        tf_cent[:3, 3] = -child_mean
        tmat = np.matmul(tmat, tf_cent)
        
        if verbose:
            euler = R.from_matrix(final_rot).as_euler('xyz', degrees=True)
            print(f"Position: [{final_trans[0]:.4f}, {final_trans[1]:.4f}, {final_trans[2]:.4f}]")
            print(f"Rotation: [{euler[0]:.1f}°, {euler[1]:.1f}°, {euler[2]:.1f}°]")
        
        return tmat


# ============================================================================
# RealSense Processing
# ============================================================================

class RealSenseCamera:
    """Live RealSense camera interface."""
    
    def __init__(self, width: int = 640, height: int = 480, fps: int = 30):
        self.width = width
        self.height = height
        self.fps = fps
        self.pipeline = None
        self.align = None
        self.intrinsics = None
        
    def start(self):
        """Start RealSense camera stream."""
        try:
            import pyrealsense2 as rs
        except ImportError:
            raise ImportError("pyrealsense2 not installed. Run: pip install pyrealsense2")
        
        self.pipeline = rs.pipeline()
        config = rs.config()
        
        # Enable streams
        config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        
        # Start streaming
        profile = self.pipeline.start(config)
        
        # Get depth scale
        depth_sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()
        
        # Align depth to color
        self.align = rs.align(rs.stream.color)
        
        # Get intrinsics
        color_profile = profile.get_stream(rs.stream.color)
        self.intrinsics = color_profile.as_video_stream_profile().get_intrinsics()
        
        print(f"RealSense started: {self.width}x{self.height}@{self.fps}fps")
        print(f"Intrinsics: fx={self.intrinsics.fx:.1f}, fy={self.intrinsics.fy:.1f}")
        print(f"            cx={self.intrinsics.ppx:.1f}, cy={self.intrinsics.ppy:.1f}")
        
        return self
    
    def stop(self):
        """Stop RealSense camera stream."""
        if self.pipeline:
            self.pipeline.stop()
            print("RealSense stopped")
    
    def get_frames(self):
        """
        Capture aligned color and depth frames.
        
        Returns:
            color_image: BGR image (H x W x 3)
            depth_image: Depth in mm (H x W), uint16
        """
        import pyrealsense2 as rs
        
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)
        
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()
        
        if not depth_frame or not color_frame:
            return None, None
        
        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())
        
        return color_image, depth_image
    
    def get_intrinsics(self):
        """Return camera intrinsics as dict."""
        if self.intrinsics:
            return {
                'fx': self.intrinsics.fx,
                'fy': self.intrinsics.fy,
                'cx': self.intrinsics.ppx,
                'cy': self.intrinsics.ppy
            }
        return {'fx': 615.0, 'fy': 615.0, 'cx': 320.0, 'cy': 240.0}
    
    def __enter__(self):
        return self.start()
    
    def __exit__(self, *args):
        self.stop()


class RealSenseProcessor:
    """Process RealSense RGBD data."""
    
    def __init__(self, fx: float = 615.0, fy: float = 615.0,
                 cx: float = 320.0, cy: float = 240.0,
                 table_height: float = 0.75):
        self.fx, self.fy = fx, fy
        self.cx, self.cy = cx, cy
        self.table_height = table_height  # Default table height in meters
    
    def set_intrinsics(self, fx, fy, cx, cy):
        """Update camera intrinsics."""
        self.fx, self.fy = fx, fy
        self.cx, self.cy = cx, cy
    
    def extract_table_pointcloud(self, depth_image: np.ndarray,
                                  depth_min: float = 0.3, depth_max: float = 1.5,
                                  table_tolerance: float = 0.015) -> np.ndarray:
        """
        Extract table surface point cloud using RANSAC plane fitting.
        
        Table is the largest horizontal plane in the scene.
        """
        points = depth_to_pointcloud(depth_image, self.fx, self.fy, self.cx, self.cy)
        points = points.reshape(-1, 3)
        
        valid = (points[:, 2] > depth_min) & (points[:, 2] < depth_max)
        points = points[valid]
        
        if len(points) < 1000:
            return points
        
        # Downsample for faster RANSAC
        if len(points) > 50000:
            indices = np.random.choice(len(points), 50000, replace=False)
            points_sample = points[indices]
        else:
            points_sample = points
        
        # RANSAC plane fitting
        best_inliers = None
        best_plane = None
        best_count = 0
        
        n_iterations = 100
        for _ in range(n_iterations):
            # Random 3 points
            idx = np.random.choice(len(points_sample), 3, replace=False)
            p1, p2, p3 = points_sample[idx]
            
            # Compute plane normal
            v1 = p2 - p1
            v2 = p3 - p1
            normal = np.cross(v1, v2)
            norm = np.linalg.norm(normal)
            if norm < 1e-6:
                continue
            normal = normal / norm
            
            # Check if roughly horizontal (normal points up/down in camera frame)
            # In camera coords, Y is down, so horizontal plane has normal ~[0, ±1, 0]
            # But table viewed from above: normal ~[0, 0, 1] or small angle
            if abs(normal[2]) < 0.7:  # Not horizontal enough
                continue
            
            d = -np.dot(normal, p1)
            
            # Count inliers
            distances = np.abs(np.dot(points_sample, normal) + d)
            inliers = distances < table_tolerance
            count = inliers.sum()
            
            if count > best_count:
                best_count = count
                best_plane = (normal, d)
                best_inliers = inliers
        
        if best_plane is None:
            # Fallback: use median depth
            table_depth = np.median(points[:, 2])
            self.table_height = table_depth
            return points[np.abs(points[:, 2] - table_depth) < table_tolerance]
        
        # Get all inliers from full point set
        normal, d = best_plane
        distances = np.abs(np.dot(points, normal) + d)
        table_mask = distances < table_tolerance
        table_points = points[table_mask]
        
        # Update table height (z coordinate of plane)
        if len(table_points) > 0:
            self.table_height = table_points[:, 2].mean()
        
        return table_points
    
    def extract_object_pointcloud(self, color_image: np.ndarray,
                                   depth_image: np.ndarray,
                                   mask: np.ndarray = None) -> np.ndarray:
        """Extract object point cloud."""
        points = depth_to_pointcloud(depth_image, self.fx, self.fy, self.cx, self.cy)
        
        if mask is not None:
            obj_points = points[mask.astype(bool)].reshape(-1, 3)
        else:
            depth_m = depth_image.astype(np.float32) / 1000.0
            valid = (depth_m > 0.1) & (depth_m < 1.5)
            if valid.sum() < 100:
                return np.zeros((0, 3))
            table_depth = np.median(depth_m[valid])
            obj_mask = (depth_m > 0.1) & (depth_m < table_depth - 0.02)
            obj_points = points[obj_mask].reshape(-1, 3)
        
        return obj_points[obj_points[:, 2] > 0.1]
    
    def project_to_2d(self, point_3d: np.ndarray) -> tuple:
        """Project 3D to 2D."""
        x, y, z = point_3d
        if z <= 0:
            return None
        return (int(x * self.fx / z + self.cx), int(y * self.fy / z + self.cy))


# ============================================================================
# Pipeline Visualization
# ============================================================================

class PipelineVisualizer:
    """Visualize internal pipeline stages."""
    
    def __init__(self, processor: RealSenseProcessor, save_dir: str = None):
        self.processor = processor
        self.save_dir = save_dir
        self.stages = {}  # Store visualization at each stage
        self.enabled = True
        
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
    
    def clear(self):
        """Clear all stored stages."""
        self.stages = {}
    
    def add_stage(self, name: str, image: np.ndarray, title: str = None):
        """Add a visualization stage."""
        if not self.enabled:
            return
        self.stages[name] = {
            'image': image.copy(),
            'title': title or name
        }
    
    # -------------------------------------------------------------------------
    # Stage 1: Input Visualization
    # -------------------------------------------------------------------------
    def vis_input_rgb(self, color_image: np.ndarray):
        """Stage 1a: Original RGB input."""
        display = color_image.copy()
        cv2.putText(display, "1a. Input RGB", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        self.add_stage('1a_input_rgb', display, "Input RGB")
        return display
    
    def vis_input_depth(self, depth_image: np.ndarray):
        """Stage 1b: Depth colormap."""
        # Normalize and colormap
        valid = depth_image > 0
        depth_vis = np.zeros_like(depth_image, dtype=np.float32)
        if valid.any():
            min_d, max_d = depth_image[valid].min(), depth_image[valid].max()
            depth_vis[valid] = (depth_image[valid] - min_d) / (max_d - min_d + 1e-6)
        
        depth_color = cv2.applyColorMap((depth_vis * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        depth_color[~valid] = 0  # Black for invalid
        
        cv2.putText(depth_color, "1b. Depth Map", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(depth_color, f"Range: {min_d/1000:.2f}m - {max_d/1000:.2f}m", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        self.add_stage('1b_depth', depth_color, "Depth Map")
        return depth_color
    
    def vis_vlm_location(self, color_image: np.ndarray, location: Tuple[int, int], 
                         prompt: str = None):
        """Stage 1c: VLM predicted placement location."""
        display = color_image.copy()
        px, py = location
        
        # Draw crosshair at VLM location
        cv2.circle(display, (px, py), 25, (255, 0, 255), 3)
        cv2.circle(display, (px, py), 8, (255, 0, 255), -1)
        cv2.line(display, (px-40, py), (px+40, py), (255, 0, 255), 2)
        cv2.line(display, (px, py-40), (px, py+40), (255, 0, 255), 2)
        
        cv2.putText(display, "1c. VLM Target Location", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(display, f"Pixel: ({px}, {py})", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        if prompt:
            cv2.putText(display, f"Prompt: {prompt[:50]}", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        self.add_stage('1c_vlm_location', display, "VLM Target")
        return display
    
    # -------------------------------------------------------------------------
    # Stage 2: Point Cloud Extraction
    # -------------------------------------------------------------------------
    def vis_table_mask(self, color_image: np.ndarray, depth_image: np.ndarray,
                       table_height: float, tolerance: float = 0.015,
                       sam_mask: np.ndarray = None, surface_name: str = "Table"):
        """Stage 2a: Table/Surface segmentation mask."""
        display = color_image.copy()
        h, w = depth_image.shape
        
        if sam_mask is not None:
            # Use SAM mask (smart mode)
            table_mask = sam_mask.astype(bool)
            color = (255, 0, 255)  # Magenta for SAM
            mode_str = "SAM"
        else:
            # Fallback: Create table mask from depth (RANSAC mode)
            depth_m = depth_image.astype(np.float32) / 1000.0
            table_mask = np.abs(depth_m - table_height) < tolerance
            color = (255, 100, 0)  # Blue for depth-based
            mode_str = "RANSAC"
        
        # Overlay mask
        overlay = display.copy()
        overlay[table_mask] = color
        display = cv2.addWeighted(display, 0.6, overlay, 0.4, 0)
        
        # Draw table region contours
        contours, _ = cv2.findContours(table_mask.astype(np.uint8), 
                                        cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(display, contours, -1, color, 2)
        
        mask_ratio = table_mask.sum() / (h * w) * 100
        cv2.putText(display, f"2a. {surface_name} Segmentation ({mode_str})", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display, f"Height: {table_height:.3f}m", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(display, f"Coverage: {mask_ratio:.1f}%", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        self.add_stage('2a_table_mask', display, f"{surface_name} Seg")
        return display
    
    def vis_crop_region(self, color_image: np.ndarray, center_3d: np.ndarray,
                        crop_size: float, sam_mask: np.ndarray = None):
        """Stage 2b: Cropped region around target location."""
        display = color_image.copy()
        h, w = color_image.shape[:2]
        
        if sam_mask is not None:
            # Use SAM mask for crop visualization
            overlay = display.copy()
            overlay[sam_mask.astype(bool)] = (0, 255, 255)  # Cyan
            display = cv2.addWeighted(display, 0.6, overlay, 0.4, 0)
            
            # Draw contours
            contours, _ = cv2.findContours(sam_mask.astype(np.uint8), 
                                            cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(display, contours, -1, (0, 255, 255), 3)
            
            mode_str = "SAM Crop"
            mask_pixels = sam_mask.sum()
            info_str = f"{mask_pixels:,} px"
        else:
            # Fallback: Project crop box corners to 2D
            cx, cy, cz = center_3d
            half = crop_size / 2
            
            corners_3d = [
                [cx - half, cy - half, cz],
                [cx + half, cy - half, cz],
                [cx + half, cy + half, cz],
                [cx - half, cy + half, cz],
            ]
            
            corners_2d = []
            for c3d in corners_3d:
                pt = self.processor.project_to_2d(c3d)
                if pt:
                    corners_2d.append(pt)
            
            if len(corners_2d) == 4:
                pts = np.array(corners_2d, dtype=np.int32)
                cv2.polylines(display, [pts], True, (0, 255, 255), 3)
                
                # Fill with transparent overlay
                overlay = display.copy()
                cv2.fillPoly(overlay, [pts], (0, 255, 255))
                display = cv2.addWeighted(display, 0.7, overlay, 0.3, 0)
            
            mode_str = "Fixed Crop"
            info_str = f"{crop_size*100:.0f}cm cube"
        
        # Mark center
        center_2d = self.processor.project_to_2d(center_3d)
        if center_2d:
            cv2.circle(display, center_2d, 10, (0, 255, 255), -1)
            cv2.circle(display, center_2d, 12, (0, 0, 0), 2)
        
        cv2.putText(display, f"2b. {mode_str}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(display, f"Size: {crop_size*100:.0f}cm x {crop_size*100:.0f}cm", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        self.add_stage('2b_crop_region', display, "Crop Region")
        return display
    
    def vis_parent_pointcloud(self, color_image: np.ndarray, parent_pcd: np.ndarray):
        """Stage 2c: Parent point cloud projected to image."""
        display = color_image.copy()
        
        # Project points to 2D and draw
        for i in range(0, len(parent_pcd), max(1, len(parent_pcd) // 2000)):
            pt = self.processor.project_to_2d(parent_pcd[i])
            if pt:
                cv2.circle(display, pt, 2, (255, 128, 0), -1)  # Orange
        
        cv2.putText(display, "2c. Parent Point Cloud", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(display, f"Points: {len(parent_pcd):,}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 128, 0), 2)
        
        # Show point cloud bounds
        if len(parent_pcd) > 0:
            pmin, pmax = parent_pcd.min(axis=0), parent_pcd.max(axis=0)
            cv2.putText(display, f"X: [{pmin[0]:.3f}, {pmax[0]:.3f}]", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 128, 0), 1)
            cv2.putText(display, f"Y: [{pmin[1]:.3f}, {pmax[1]:.3f}]", (10, 115),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 128, 0), 1)
            cv2.putText(display, f"Z: [{pmin[2]:.3f}, {pmax[2]:.3f}]", (10, 140),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 128, 0), 1)
        
        self.add_stage('2c_parent_pcd', display, "Parent PCL")
        return display
    
    def vis_child_pointcloud(self, color_image: np.ndarray, child_pcd: np.ndarray,
                             transform: np.ndarray = None):
        """Stage 2d: Child point cloud (optionally transformed)."""
        display = color_image.copy()
        h, w = display.shape[:2]
        
        if transform is not None:
            # Apply transform
            child_homo = np.concatenate([child_pcd, np.ones((len(child_pcd), 1))], axis=1)
            child_tf = (transform @ child_homo.T).T[:, :3]
            label = "2d. Child PCL (Transformed)"
            
            # Project and draw on main image
            for i in range(0, len(child_tf), max(1, len(child_tf) // 2000)):
                pt = self.processor.project_to_2d(child_tf[i])
                if pt:
                    cv2.circle(display, pt, 2, (0, 128, 255), -1)
        else:
            child_tf = child_pcd
            label = "2d. Child PCL (Original)"
            
            # For original child (at origin), show as mini 3D view in corner
            # Create a small visualization box
            box_size = 150
            box_margin = 10
            box = np.zeros((box_size, box_size, 3), dtype=np.uint8)
            box[:] = (40, 40, 40)  # Dark gray background
            
            # Normalize child to fit in box
            if len(child_pcd) > 0:
                child_centered = child_pcd - child_pcd.mean(axis=0)
                scale = (box_size - 40) / (2 * max(np.abs(child_centered).max(), 0.01))
                
                # Simple orthographic projection (top-down and side view)
                # Top view (X-Y)
                for i in range(0, len(child_centered), max(1, len(child_centered) // 500)):
                    px = int(box_size//4 + child_centered[i, 0] * scale)
                    py = int(box_size//2 + child_centered[i, 1] * scale)
                    if 0 <= px < box_size//2 and 0 <= py < box_size:
                        cv2.circle(box, (px, py), 1, (0, 200, 255), -1)
                
                # Side view (X-Z)
                for i in range(0, len(child_centered), max(1, len(child_centered) // 500)):
                    px = int(box_size*3//4 + child_centered[i, 0] * scale)
                    py = int(box_size - 20 - child_centered[i, 2] * scale)
                    if box_size//2 <= px < box_size and 0 <= py < box_size:
                        cv2.circle(box, (px, py), 1, (0, 200, 255), -1)
                
                # Labels
                cv2.putText(box, "Top", (box_size//4-15, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,200,200), 1)
                cv2.putText(box, "Side", (box_size*3//4-15, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,200,200), 1)
                cv2.line(box, (box_size//2, 0), (box_size//2, box_size), (100,100,100), 1)
            
            # Place box in corner of display
            display[box_margin:box_margin+box_size, w-box_margin-box_size:w-box_margin] = box
        
        cv2.putText(display, label, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(display, f"Points: {len(child_pcd):,}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 128, 255), 2)
        
        # Show child dimensions
        if len(child_pcd) > 0:
            dims = child_pcd.max(axis=0) - child_pcd.min(axis=0)
            cv2.putText(display, f"Size: {dims[0]*100:.1f}x{dims[1]*100:.1f}x{dims[2]*100:.1f}cm", 
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 128, 255), 2)
        
        self.add_stage('2d_child_pcd', display, "Child PCL")
        return display
    
    # -------------------------------------------------------------------------
    # Stage 3: Iterative Refinement
    # -------------------------------------------------------------------------
    def vis_refinement_iteration(self, color_image: np.ndarray, child_pcd: np.ndarray,
                                  transform: np.ndarray, iteration: int, total_iters: int):
        """Stage 3: Single refinement iteration."""
        display = color_image.copy()
        
        # Transform child
        child_homo = np.concatenate([child_pcd, np.ones((len(child_pcd), 1))], axis=1)
        child_tf = (transform @ child_homo.T).T[:, :3]
        
        # Project and draw with color based on iteration
        progress = iteration / total_iters
        color = (
            int(255 * (1 - progress)),  # B: fades out
            int(255 * progress),         # G: fades in
            128                           # R: constant
        )
        
        for i in range(0, len(child_tf), max(1, len(child_tf) // 1000)):
            pt = self.processor.project_to_2d(child_tf[i])
            if pt:
                cv2.circle(display, pt, 2, color, -1)
        
        center = child_tf.mean(axis=0)
        center_2d = self.processor.project_to_2d(center)
        if center_2d:
            cv2.circle(display, center_2d, 8, (0, 255, 0), 2)
        
        cv2.putText(display, f"3. Refinement: {iteration}/{total_iters}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Show translation/rotation
        trans = transform[:3, 3]
        euler = R.from_matrix(transform[:3, :3]).as_euler('xyz', degrees=True)
        cv2.putText(display, f"T: [{trans[0]:.4f}, {trans[1]:.4f}, {trans[2]:.4f}]", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(display, f"R: [{euler[0]:.1f}, {euler[1]:.1f}, {euler[2]:.1f}]", (10, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        self.add_stage(f'3_refine_{iteration:03d}', display, f"Iter {iteration}")
        return display
    
    def vis_refinement_trajectory(self, color_image: np.ndarray, child_pcd: np.ndarray,
                                   transforms: List[np.ndarray]):
        """Visualize entire refinement trajectory."""
        display = color_image.copy()
        
        centers = []
        for i, tf in enumerate(transforms):
            child_homo = np.concatenate([child_pcd, np.ones((len(child_pcd), 1))], axis=1)
            child_tf = (tf @ child_homo.T).T[:, :3]
            center = child_tf.mean(axis=0)
            centers.append(center)
            
            center_2d = self.processor.project_to_2d(center)
            if center_2d:
                # Color gradient from red to green
                progress = i / len(transforms)
                color = (0, int(255 * progress), int(255 * (1 - progress)))
                cv2.circle(display, center_2d, 4, color, -1)
        
        # Draw trajectory line
        for i in range(1, len(centers)):
            pt1 = self.processor.project_to_2d(centers[i-1])
            pt2 = self.processor.project_to_2d(centers[i])
            if pt1 and pt2:
                progress = i / len(centers)
                color = (0, int(255 * progress), int(255 * (1 - progress)))
                cv2.line(display, pt1, pt2, color, 1)
        
        cv2.putText(display, "3. Refinement Trajectory", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(display, f"Iterations: {len(transforms)}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        self.add_stage('3_trajectory', display, "Refinement Path")
        return display
    
    # -------------------------------------------------------------------------
    # Stage 4: Final Result
    # -------------------------------------------------------------------------
    def vis_final_result(self, color_image: np.ndarray, child_pcd: np.ndarray,
                         transform: np.ndarray, parent_pcd: np.ndarray = None):
        """Stage 4: Final placement result."""
        display = color_image.copy()
        
        # Draw parent if available
        if parent_pcd is not None:
            for i in range(0, len(parent_pcd), max(1, len(parent_pcd) // 1500)):
                pt = self.processor.project_to_2d(parent_pcd[i])
                if pt:
                    cv2.circle(display, pt, 1, (100, 100, 100), -1)
        
        # Transform and draw child
        child_homo = np.concatenate([child_pcd, np.ones((len(child_pcd), 1))], axis=1)
        child_tf = (transform @ child_homo.T).T[:, :3]
        
        for i in range(0, len(child_tf), max(1, len(child_tf) // 2000)):
            pt = self.processor.project_to_2d(child_tf[i])
            if pt:
                cv2.circle(display, pt, 3, (0, 255, 0), -1)
        
        # Draw coordinate frame
        center = child_tf.mean(axis=0)
        center_2d = self.processor.project_to_2d(center)
        
        if center_2d:
            cv2.circle(display, center_2d, 15, (0, 255, 0), 3)
            
            rotation = transform[:3, :3]
            axis_colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]  # RGB for XYZ
            axis_labels = ['X', 'Y', 'Z']
            
            for i, (color, label) in enumerate(zip(axis_colors, axis_labels)):
                axis_end = center + rotation[:, i] * 0.06
                end_2d = self.processor.project_to_2d(axis_end)
                if end_2d:
                    cv2.line(display, center_2d, end_2d, color, 3)
                    cv2.putText(display, label, (end_2d[0]+5, end_2d[1]),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        cv2.putText(display, "4. Final Result", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        trans = transform[:3, 3]
        euler = R.from_matrix(transform[:3, :3]).as_euler('xyz', degrees=True)
        cv2.putText(display, f"Position: [{trans[0]:.3f}, {trans[1]:.3f}, {trans[2]:.3f}]", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(display, f"Rotation: [{euler[0]:.1f}, {euler[1]:.1f}, {euler[2]:.1f}] deg", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        self.add_stage('4_final', display, "Final Result")
        return display
    
    # -------------------------------------------------------------------------
    # Combined Visualization
    # -------------------------------------------------------------------------
    def create_panel_view(self, stages: List[str] = None, cols: int = 3) -> np.ndarray:
        """Create multi-panel view of specified stages."""
        if stages is None:
            stages = sorted(self.stages.keys())
        
        available = [s for s in stages if s in self.stages]
        if not available:
            return np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Get images and resize to same size
        images = []
        for s in available:
            img = self.stages[s]['image']
            h, w = img.shape[:2]
            # Resize to standard size
            target_w, target_h = 320, 240
            img_resized = cv2.resize(img, (target_w, target_h))
            
            # Add title bar
            title_bar = np.zeros((25, target_w, 3), dtype=np.uint8)
            cv2.putText(title_bar, self.stages[s]['title'], (5, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            img_with_title = np.vstack([title_bar, img_resized])
            images.append(img_with_title)
        
        # Arrange in grid
        rows_needed = (len(images) + cols - 1) // cols
        
        # Pad with black if needed
        cell_h, cell_w = images[0].shape[:2]
        while len(images) < rows_needed * cols:
            images.append(np.zeros((cell_h, cell_w, 3), dtype=np.uint8))
        
        # Build grid
        rows = []
        for r in range(rows_needed):
            row_images = images[r*cols:(r+1)*cols]
            rows.append(np.hstack(row_images))
        
        panel = np.vstack(rows)
        return panel
    
    def save_stages(self, prefix: str = "stage"):
        """Save all stages to files."""
        if not self.save_dir:
            return
        
        for name, data in self.stages.items():
            path = os.path.join(self.save_dir, f"{prefix}_{name}.png")
            cv2.imwrite(path, data['image'])
            print(f"Saved: {path}")
    
    def show_interactive(self, window_name: str = "Pipeline Stages"):
        """Show stages interactively with keyboard navigation."""
        stages = sorted(self.stages.keys())
        if not stages:
            print("No stages to show")
            return
        
        idx = 0
        print("\nPipeline Viewer Controls:")
        print("  LEFT/RIGHT - Navigate stages")
        print("  'p' - Show panel view")
        print("  's' - Save all stages")
        print("  'q' - Quit viewer")
        print(f"\nTotal stages: {len(stages)}")
        
        while True:
            stage_name = stages[idx]
            img = self.stages[stage_name]['image']
            
            # Add navigation info
            display = img.copy()
            h = display.shape[0]
            cv2.putText(display, f"[{idx+1}/{len(stages)}] {stage_name}", (10, h-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            cv2.imshow(window_name, display)
            key = cv2.waitKey(0) & 0xFF
            
            if key == ord('q') or key == 27:  # q or ESC
                break
            elif key == 81 or key == ord('a'):  # LEFT or 'a'
                idx = (idx - 1) % len(stages)
            elif key == 83 or key == ord('d'):  # RIGHT or 'd'
                idx = (idx + 1) % len(stages)
            elif key == ord('p'):
                panel = self.create_panel_view()
                cv2.imshow("Panel View", panel)
            elif key == ord('s'):
                self.save_stages()
        
        cv2.destroyWindow(window_name)


def visualize_result(color_image: np.ndarray, transform: np.ndarray,
                     child_pcd: np.ndarray, processor: RealSenseProcessor) -> np.ndarray:
    """Visualize placement result."""
    display = color_image.copy()
    
    child_homo = np.concatenate([child_pcd, np.ones((len(child_pcd), 1))], axis=1)
    child_tf = (transform @ child_homo.T).T[:, :3]
    
    center_3d = child_tf.mean(axis=0)
    center_2d = processor.project_to_2d(center_3d)
    
    if center_2d:
        u, v = center_2d
        h, w = color_image.shape[:2]
        
        if 0 <= u < w and 0 <= v < h:
            cv2.circle(display, (u, v), 15, (0, 255, 0), 3)
            cv2.circle(display, (u, v), 5, (0, 255, 0), -1)
            
            rotation = transform[:3, :3]
            for i, color in enumerate([(0, 0, 255), (0, 255, 0), (255, 0, 0)]):
                axis_end = center_3d + rotation[:, i] * 0.05
                end_2d = processor.project_to_2d(axis_end)
                if end_2d:
                    cv2.line(display, (u, v), end_2d, color, 2)
            
            euler = R.from_matrix(rotation).as_euler('xyz', degrees=True)
            cv2.putText(display, f"Pos: ({center_3d[0]:.3f}, {center_3d[1]:.3f}, {center_3d[2]:.3f})",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(display, f"Rot: ({euler[0]:.1f}, {euler[1]:.1f}, {euler[2]:.1f})",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    return display


# ============================================================================
# Main
# ============================================================================

def run_inference(checkpoint_path: str,
                  parent_pcd_path: str = None,
                  child_pcd_path: str = None,
                  color_image_path: str = None,
                  depth_image_path: str = None,
                  output_path: str = None,
                  n_iters: int = 50,
                  device: str = 'cuda',
                  visualize_pipeline: bool = False,
                  save_viz_dir: str = None):
    """Run AnyPlace inference with optional pipeline visualization."""
    inference = AnyPlaceInference(checkpoint_path, device, n_iters)
    processor = RealSenseProcessor()
    
    # Initialize visualizer
    viz = PipelineVisualizer(processor, save_dir=save_viz_dir)
    viz.enabled = visualize_pipeline
    
    # Load color image for visualization
    color_image = None
    if color_image_path and os.path.exists(color_image_path):
        color_image = cv2.imread(color_image_path)
    
    # Load depth image
    depth_image = None
    if depth_image_path and os.path.exists(depth_image_path):
        depth_image = cv2.imread(depth_image_path, cv2.IMREAD_UNCHANGED)
    
    # Load parent
    if parent_pcd_path and os.path.exists(parent_pcd_path):
        parent_pcd = np.load(parent_pcd_path)
        print(f"Loaded parent: {parent_pcd.shape}")
    elif depth_image is not None:
        parent_pcd = processor.extract_table_pointcloud(depth_image)
        print(f"Extracted parent from depth: {parent_pcd.shape}")
    else:
        raise ValueError("Need parent_pcd or depth image")
    
    # Load child
    if child_pcd_path and os.path.exists(child_pcd_path):
        child_pcd = np.load(child_pcd_path)
        print(f"Loaded child: {child_pcd.shape}")
    else:
        print("Creating synthetic vial...")
        n = 1024
        theta = np.random.uniform(0, 2*np.pi, n)
        z = np.random.uniform(0, 0.08, n)
        child_pcd = np.stack([0.012*np.cos(theta), 0.012*np.sin(theta), z], axis=1).astype(np.float32)
    
    # Pipeline visualization stages
    if viz.enabled and color_image is not None:
        viz.vis_input_rgb(color_image)
        if depth_image is not None:
            viz.vis_input_depth(depth_image)
            viz.vis_table_mask(color_image, depth_image, processor.table_height)
        viz.vis_parent_pointcloud(color_image, parent_pcd)
        viz.vis_child_pointcloud(color_image, child_pcd)
    
    # Inference
    print("\nRunning inference...")
    transform = inference.predict(parent_pcd, child_pcd)
    
    # Final visualization
    if viz.enabled and color_image is not None:
        viz.vis_final_result(color_image, child_pcd, transform, parent_pcd)
    
    if output_path:
        np.save(output_path, transform)
        print(f"Saved: {output_path}")
    
    # Visualize
    if color_image is not None:
        vis = visualize_result(color_image, transform, child_pcd, processor)
        vis_path = output_path.replace('.npy', '_vis.png') if output_path else 'result.png'
        cv2.imwrite(vis_path, vis)
        print(f"Saved visualization: {vis_path}")
        
        # Show pipeline panel if visualization enabled
        if viz.enabled:
            panel = viz.create_panel_view()
            panel_path = output_path.replace('.npy', '_pipeline.png') if output_path else 'pipeline.png'
            cv2.imwrite(panel_path, panel)
            print(f"Saved pipeline visualization: {panel_path}")
            
            # Save individual stages
            if save_viz_dir:
                viz.save_stages()
            
            cv2.imshow("Pipeline Stages", panel)
        
        cv2.imshow("Result", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    return transform


def run_live_inference(checkpoint_path: str = None,
                       child_pcd_path: str = None,
                       n_iters: int = 50,
                       device: str = 'cuda',
                       continuous: bool = False,
                       prompt: str = None,
                       crop_size: float = 0.15,
                       visualize_pipeline: bool = False,
                       save_viz_dir: str = None,
                       use_normal_placement: bool = False):
    """
    Run AnyPlace inference with live RealSense camera.
    
    Args:
        checkpoint_path: Path to model checkpoint (not needed if use_normal_placement=True)
        child_pcd_path: Path to child/object point cloud (or use synthetic)
        n_iters: Number of refinement iterations
        device: Device for inference
        continuous: If True, run continuously until 'q' is pressed
        prompt: Natural language placement instruction (uses VLM if provided)
        crop_size: Size of region to crop around VLM-predicted location (meters)
        visualize_pipeline: If True, show stage-by-stage pipeline visualization
        save_viz_dir: Directory to save visualization stages (optional)
        use_normal_placement: If True, use fast normal-based placement instead of diffusion
    """
    # Initialize inference
    if use_normal_placement:
        print("\n" + "="*50)
        print("⚡ Using Normal-Based Placement (Fast Mode)")
        print("="*50)
        inference = NormalBasedPlacement()
    else:
        if checkpoint_path is None:
            raise ValueError("checkpoint_path required for diffusion mode")
        inference = AnyPlaceInference(checkpoint_path, device, n_iters)
    
    # Initialize VLM (always load for smart table extraction)
    vlm = None
    print(f"\nInitializing VLM for smart table extraction...")
    vlm = MolmoVLM(device=device)
    vlm.load()
    
    if prompt:
        print(f"Prompt mode: '{prompt}'")
    
    # Load child point cloud
    if child_pcd_path and os.path.exists(child_pcd_path):
        data = np.load(child_pcd_path)
        # Handle both .npy and .npz files
        if isinstance(data, np.ndarray):
            child_pcd = data
        else:
            # NPZ file - get the first array
            keys = list(data.keys())
            child_pcd = data[keys[0]]
        print(f"Loaded child: {child_pcd.shape}")
    else:
        print("Creating synthetic vial...")
        n = 1024
        theta = np.random.uniform(0, 2*np.pi, n)
        z = np.random.uniform(0, 0.08, n)
        child_pcd = np.stack([0.012*np.cos(theta), 0.012*np.sin(theta), z], axis=1).astype(np.float32)
    
    # Initialize SAM for child segmentation
    sam = SAMSegmenter(device=device)
    sam.load()
    sam_mask = None  # Current segmentation mask
    capture_child_mode = False  # Flag for child capture mode
    
    # Connect SAM to VLM for edge-based "between" detection
    if vlm is not None:
        vlm.set_sam(sam)
    
    # Initialize Smart Table Extractor (SAM + VLM)
    # This replaces RANSAC-based table extraction
    smart_table = None
    if vlm is not None and sam.predictor is not None:
        smart_table = SmartTableExtractor(sam, vlm)
        print("✓ Smart table extraction enabled (SAM + VLM)")
    
    table_mask = None  # Current table mask from smart extraction
    use_smart_table = True  # Toggle between smart/RANSAC
    
    # SAM-based crop region (instead of fixed-size cube)
    crop_mask = None  # SAM mask for crop region
    use_sam_crop = True  # Toggle between SAM crop / fixed-size crop
    
    # Mouse click handler
    click_location = [None]  # Use list to allow modification in nested function
    
    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            click_location[0] = (x, y)
            print(f"  Clicked: ({x}, {y})")
    
    # Start camera
    with RealSenseCamera() as camera:
        intrinsics = camera.get_intrinsics()
        processor = RealSenseProcessor(**intrinsics)
        
        # Initialize pipeline visualizer
        viz = PipelineVisualizer(processor, save_dir=save_viz_dir)
        viz.enabled = visualize_pipeline
        
        print("\n" + "="*50)
        print("Live AnyPlace Inference")
        if prompt:
            print(f"Prompt: '{prompt}'")
        print("="*50)
        print("Controls:")
        print("  SPACE      - Run inference on current frame")
        print("  LEFT CLICK - Set placement location (SAM segments clicked region)")
        print("  'c'        - Clear all locations and masks")
        print("  'v'        - Run VLM to get placement location")
        print("  'g'        - Enter CHILD CAPTURE mode (click object to segment)")
        print("  'e'        - Extract surface with SAM+VLM (based on prompt)")
        print("  'r'        - Toggle smart/RANSAC surface extraction")
        print("  'f'        - Toggle SAM/Fixed crop mode")
        print("  'm'        - Toggle SAM mask size (largest/medium/smallest)")
        print("  's'        - Save current frame")
        print("  'p'        - Show pipeline panel view")
        print("  'i'        - Show interactive stage viewer")
        print("  't'        - Toggle pipeline visualization")
        print("  'q'        - Quit")
        if continuous:
            print("  (Running in continuous mode)")
        if visualize_pipeline:
            print("  (Pipeline visualization enabled)")
        if smart_table:
            print("  (Smart table extraction: SAM+VLM)")
        print("  (SAM-based crop: Click → segment → crop)")
        print("="*50 + "\n")
        
        # Set up mouse callback
        cv2.namedWindow("AnyPlace Live")
        cv2.setMouseCallback("AnyPlace Live", mouse_callback)
        
        frame_count = 0
        last_transform = None
        vlm_location = None  # (x, y) pixel location from VLM
        vlm_location_3d = None  # 3D location for cropping
        manual_location = None  # (x, y) pixel location from mouse click
        manual_location_3d = None
        
        # Flag for auto table extraction on first valid frame
        auto_table_extracted = False
        
        while True:
            # Capture frame
            color_image, depth_image = camera.get_frames()
            if color_image is None:
                continue
            
            frame_count += 1
            display = color_image.copy()
            
            # Auto-extract table with SAM+VLM on first valid frame
            if not auto_table_extracted and smart_table is not None and frame_count > 5:
                print("\n[AUTO] Extracting table surface with SAM+VLM...")
                surface_name = smart_table.parse_surface_from_prompt(prompt)
                _, table_mask = smart_table.extract_surface(
                    color_image, depth_image,
                    processor.fx, processor.fy, processor.cx, processor.cy,
                    prompt=prompt
                )
                if table_mask is not None:
                    use_smart_table = True
                    print(f"  ✓ Auto table extraction complete: '{surface_name}'")
                else:
                    print("  ⚠ Auto extraction failed, using RANSAC fallback")
                auto_table_extracted = True
            
            # Handle mouse click - this is handled in key processing section
            # to properly distinguish between placement mode and capture mode
            
            # Get full point cloud
            full_pcd = depth_to_pointcloud(depth_image, processor.fx, processor.fy, 
                                           processor.cx, processor.cy)
            h, w = depth_image.shape
            
            # Determine placement location (priority: manual > VLM > table center)
            active_location = manual_location if manual_location is not None else vlm_location
            active_location_3d = manual_location_3d if manual_location_3d is not None else vlm_location_3d
            
            # Auto-compute table center as fallback location
            auto_location = None
            auto_location_3d = None
            
            # Extract parent point cloud from table (or cropped region if location exists)
            # Get current table mask from smart_table if available
            current_table_mask = smart_table.last_table_mask if smart_table else table_mask
            
            if active_location_3d is not None:
                # Crop around specified location
                full_points = full_pcd.reshape(-1, 3)
                valid = full_points[:, 2] > 0.1
                full_points = full_points[valid]
                
                if crop_mask is not None and use_sam_crop:
                    # SAM-based crop: use segmented region
                    mask_flat = crop_mask.reshape(-1).astype(bool)
                    parent_pcd = full_pcd.reshape(-1, 3)[mask_flat]
                    valid = (parent_pcd[:, 2] > 0.1) & (parent_pcd[:, 2] < 2.0)
                    parent_pcd = parent_pcd[valid]
                    
                    # Fallback to fixed crop if SAM gives too few points
                    if len(parent_pcd) < 100:
                        print(f"  ⚠ SAM crop too small ({len(parent_pcd)} pts), using fixed crop")
                        parent_pcd = crop_pointcloud(full_points, active_location_3d, crop_size)
                        crop_info = f"Fixed Crop (fallback): {len(parent_pcd)} pts"
                    else:
                        crop_info = f"SAM Crop: {len(parent_pcd)} pts"
                else:
                    # Fixed-size cube crop (fallback)
                    parent_pcd = crop_pointcloud(full_points, active_location_3d, crop_size)
                    crop_info = f"Fixed Crop: {len(parent_pcd)} pts"
                    
            elif current_table_mask is not None and use_smart_table:
                # Use smart table mask from SAM+VLM
                full_points = full_pcd.reshape(-1, 3)
                mask_flat = current_table_mask.reshape(-1).astype(bool)
                parent_pcd = full_points[mask_flat]
                valid = (parent_pcd[:, 2] > 0.1) & (parent_pcd[:, 2] < 2.0)
                parent_pcd = parent_pcd[valid]
                if len(parent_pcd) > 0:
                    processor.table_height = parent_pcd[:, 2].mean()
                surface_name = smart_table.last_surface_name if smart_table else "table"
                crop_info = f"Smart {surface_name.title()}: {len(parent_pcd)} pts"
            else:
                # Fallback to RANSAC
                parent_pcd = processor.extract_table_pointcloud(depth_image)
                crop_info = f"RANSAC Table: {len(parent_pcd)} pts"
            
            # Show frame info
            cv2.putText(display, f"Frame: {frame_count}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display, crop_info, (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Show table extraction mode
            mode_str = "Smart (SAM+VLM)" if (use_smart_table and smart_table) else "RANSAC"
            crop_mode_str = "SAM" if use_sam_crop else "Fixed"
            cv2.putText(display, f"Table: {mode_str} | Crop: {crop_mode_str}", (w - 320, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 0), 2)
            
            # Compute table center as fallback location (auto placement)
            if len(parent_pcd) > 100:
                table_center_3d = parent_pcd.mean(axis=0)
                table_center_2d = processor.project_to_2d(table_center_3d)
                if table_center_2d:
                    auto_location = table_center_2d
                    auto_location_3d = table_center_3d
                    
                    # Use auto location if no manual/VLM location
                    if active_location is None:
                        active_location = auto_location
                        active_location_3d = auto_location_3d
                    
                    # Show table center marker
                    if manual_location is None and vlm_location is None:
                        cv2.circle(display, table_center_2d, 12, (0, 255, 255), 2)
                        cv2.putText(display, "Auto Target (center)", (table_center_2d[0]+15, table_center_2d[1]),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            
            # Show smart table mask overlay if available
            if current_table_mask is not None and use_smart_table and smart_table:
                display = smart_table.visualize(display)
            
            # Show depth info
            cv2.putText(display, f"Table z={processor.table_height:.2f}m", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # Show manual location (cyan)
            if manual_location is not None:
                cv2.circle(display, manual_location, 20, (255, 255, 0), 3)
                cv2.circle(display, manual_location, 5, (255, 255, 0), -1)
                cv2.putText(display, "Manual Target", (manual_location[0]+25, manual_location[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # Show VLM location (magenta)
            elif vlm_location is not None:
                cv2.circle(display, vlm_location, 20, (255, 0, 255), 3)
                cv2.circle(display, vlm_location, 5, (255, 0, 255), -1)
                cv2.putText(display, "VLM Target", (vlm_location[0]+25, vlm_location[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
            
            if prompt:
                cv2.putText(display, f"Prompt: {prompt[:40]}...", (10, h-20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            # Run inference in continuous mode or when requested
            run_now = continuous and (frame_count % 10 == 0)
            run_vlm = False
            show_panel = False
            show_interactive = False
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' '):  # Space to run inference
                run_now = True
            elif key == ord('v'):  # V to run VLM (re-run on current frame)
                run_vlm = True
                print("VLM re-run requested...")
            elif key == ord('c'):  # C to clear all target locations
                manual_location = None
                manual_location_3d = None
                vlm_location = None
                vlm_location_3d = None
                sam_mask = None
                table_mask = None
                crop_mask = None
                if smart_table:
                    smart_table.last_table_mask = None
                    smart_table.last_table_center = None
                capture_child_mode = False
                print("Cleared all locations and masks")
            elif key == ord('g'):  # Enter child capture mode
                capture_child_mode = True
                sam_mask = None
                print("\n[CHILD CAPTURE MODE] Click on object to segment...")
                print("  Click object → SAM segments → Child PCD extracted")
                print("  Press 'g' again or 'c' to cancel")
                # Set SAM image
                if sam.predictor is not None:
                    sam.set_image(color_image)
            elif key == ord('e'):  # Extract surface with SAM+VLM (based on prompt)
                if smart_table is not None:
                    surface_name = smart_table.parse_surface_from_prompt(prompt)
                    print(f"\n[SMART SURFACE EXTRACTION] Running SAM+VLM for '{surface_name}'...")
                    parent_pcd, table_mask = smart_table.extract_surface(
                        color_image, depth_image,
                        processor.fx, processor.fy, processor.cx, processor.cy,
                        prompt=prompt  # Pass prompt to determine surface
                    )
                    if table_mask is not None:
                        use_smart_table = True
                        print(f"  ✓ '{surface_name}' mask saved. Press 'r' to toggle RANSAC/Smart mode.")
                    else:
                        print("  ⚠ Smart extraction failed, using RANSAC")
                else:
                    print("  ⚠ Smart surface extractor not available (need VLM + SAM)")
            elif key == ord('r'):  # Toggle smart/RANSAC table extraction
                use_smart_table = not use_smart_table
                mode_str = "Smart (SAM+VLM)" if use_smart_table else "RANSAC"
                print(f"Surface extraction mode: {mode_str}")
                if use_smart_table and table_mask is None:
                    print("  (Press 'e' to extract surface with SAM+VLM first)")
            elif key == ord('f'):  # Toggle SAM/Fixed crop mode
                use_sam_crop = not use_sam_crop
                crop_mode_str = "SAM-based" if use_sam_crop else "Fixed-size"
                print(f"Crop mode: {crop_mode_str}")
                if use_sam_crop:
                    print("  Click location will be segmented with SAM")
                else:
                    print(f"  Click location will use fixed {crop_size*100:.0f}cm cube")
            elif key == ord('m'):  # Toggle SAM mask size preference
                size_options = ['largest', 'medium', 'smallest', 'best_score']
                current_idx = size_options.index(sam.size_preference) if sam.size_preference in size_options else 0
                sam.size_preference = size_options[(current_idx + 1) % len(size_options)]
                print(f"SAM mask size: {sam.size_preference}")
                print("  largest: Full object (rubiks cube)")
                print("  medium: Balanced")
                print("  smallest: Precise (single sticker)")
                print("  best_score: SAM confidence-based")
            elif key == ord('s'):  # Save frame
                cv2.imwrite(f"frame_{frame_count}_color.png", color_image)
                cv2.imwrite(f"frame_{frame_count}_depth.png", depth_image)
                np.save(f"frame_{frame_count}_parent.npy", parent_pcd)
                np.save(f"frame_{frame_count}_child.npy", child_pcd)
                if sam_mask is not None:
                    cv2.imwrite(f"frame_{frame_count}_mask.png", sam_mask * 255)
                if crop_mask is not None:
                    cv2.imwrite(f"frame_{frame_count}_crop_mask.png", crop_mask * 255)
                if viz.enabled:
                    viz.save_stages(f"frame_{frame_count}")
                print(f"Saved frame {frame_count}")
            elif key == ord('p'):  # Show panel view
                show_panel = True
            elif key == ord('i'):  # Show interactive viewer
                show_interactive = True
            elif key == ord('t'):  # Toggle visualization
                viz.enabled = not viz.enabled
                print(f"Pipeline visualization: {'ON' if viz.enabled else 'OFF'}")
            elif key == ord('q'):  # Quit
                break
            
            # Handle click in child capture mode
            if capture_child_mode and click_location[0] is not None:
                click_pt = click_location[0]
                click_location[0] = None  # Reset
                
                print(f"\nSegmenting object at ({click_pt[0]}, {click_pt[1]})...")
                
                if sam.predictor is not None:
                    # Segment at click location
                    sam_mask = sam.segment_at_point(click_pt, size_preference=sam.size_preference)
                    
                    if sam_mask is not None:
                        # Extract child PCD from mask
                        new_child_pcd = sam.extract_pointcloud(
                            sam_mask, depth_image,
                            processor.fx, processor.fy, processor.cx, processor.cy
                        )
                        
                        if len(new_child_pcd) > 100:
                            child_pcd = new_child_pcd
                            print(f"  ✓ Child PCD extracted: {child_pcd.shape}")
                            dims = child_pcd.max(axis=0) - child_pcd.min(axis=0)
                            print(f"  ✓ Size: {dims[0]*100:.1f} x {dims[1]*100:.1f} x {dims[2]*100:.1f} cm")
                            capture_child_mode = False
                            print("  [CHILD CAPTURE COMPLETE] Ready for placement inference")
                        else:
                            print("  ⚠ Too few points, try clicking on a different area")
                    else:
                        print("  ⚠ Segmentation failed")
                else:
                    print("  ⚠ SAM not loaded")
                    capture_child_mode = False
            
            # Handle click for placement location (not in capture mode)
            elif not capture_child_mode and click_location[0] is not None:
                manual_location = click_location[0]
                click_location[0] = None
                # Convert to 3D
                px, py = manual_location
                if 0 <= px < w and 0 <= py < h:
                    depth_val = depth_image[py, px] / 1000.0
                    if depth_val > 0.1:
                        x3d = (px - processor.cx) * depth_val / processor.fx
                        y3d = (py - processor.cy) * depth_val / processor.fy
                        manual_location_3d = np.array([x3d, y3d, depth_val])
                        print(f"  Manual 3D: [{x3d:.3f}, {y3d:.3f}, {depth_val:.3f}]")
                        
                        # SAM-based crop region segmentation
                        if use_sam_crop and sam.predictor is not None:
                            sam.set_image(color_image)
                            crop_mask = sam.segment_at_point(manual_location, multimask=True,
                                                              size_preference=sam.size_preference)
                            if crop_mask is not None:
                                mask_pts = crop_mask.sum()
                                print(f"  ✓ SAM crop region: {mask_pts} pixels")
                            else:
                                print("  ⚠ SAM crop failed, using fixed crop")
            
            # Show capture mode indicator
            if capture_child_mode:
                cv2.putText(display, "[CHILD CAPTURE MODE - Click object]", (10, h-50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Show SAM mask overlay if available (child capture)
            if sam_mask is not None and not capture_child_mode:
                display = sam.visualize_mask(display, sam_mask, color=(0, 255, 0), alpha=0.3)
            
            # Show crop mask overlay (cyan)
            if crop_mask is not None and use_sam_crop and active_location is not None:
                display = sam.visualize_mask(display, crop_mask, color=(255, 255, 0), alpha=0.25)
            
            # Run VLM if requested or in prompt mode on first frame
            if run_vlm or (prompt and vlm_location is None and vlm is not None and vlm.model is not None):
                print(f"\nRunning VLM (frame {frame_count})...")
                loc = vlm.predict_placement_location(color_image, prompt)
                if loc is not None:
                    vlm_location = loc
                    # Add VLM visualization
                    if viz.enabled:
                        viz.vis_vlm_location(color_image, vlm_location, prompt)
                    # Convert to 3D using depth
                    px, py = loc
                    if 0 <= px < w and 0 <= py < h:
                        depth_val = depth_image[py, px] / 1000.0
                        if depth_val > 0.1:
                            x3d = (px - processor.cx) * depth_val / processor.fx
                            y3d = (py - processor.cy) * depth_val / processor.fy
                            vlm_location_3d = np.array([x3d, y3d, depth_val])
                            print(f"  3D location: [{x3d:.3f}, {y3d:.3f}, {depth_val:.3f}]")
                            
                            # SAM-based crop region for VLM location
                            if use_sam_crop and sam.predictor is not None:
                                sam.set_image(color_image)
                                crop_mask = sam.segment_at_point(vlm_location, multimask=True,
                                                                  size_preference=sam.size_preference)
                                if crop_mask is not None:
                                    print(f"  ✓ SAM crop region: {crop_mask.sum()} pixels")
            
            if run_now:
                if len(parent_pcd) > 500:
                    print(f"\nRunning inference (frame {frame_count})...")
                    mode_str = "Normal-based" if use_normal_placement else "Diffusion"
                    print(f"  Mode: {mode_str}")
                    print(f"  Parent PCD: {len(parent_pcd)} points")
                    print(f"  Target location (2D): {active_location}")
                    print(f"  Target location (3D): {active_location_3d}")
                    
                    # Get full point cloud for occupancy detection
                    full_points = full_pcd.reshape(-1, 3)
                    valid_full = full_points[:, 2] > 0.1
                    full_points_valid = full_points[valid_full]
                    
                    # Clear and capture pipeline stages
                    if viz.enabled:
                        viz.clear()
                        viz.vis_input_rgb(color_image)
                        viz.vis_input_depth(depth_image)
                        if active_location is not None:
                            viz.vis_vlm_location(color_image, active_location, prompt or "Manual click")
                        
                        # Table/Surface segmentation with SAM mask if available
                        surface_name = smart_table.last_surface_name.title() if smart_table else "Table"
                        viz.vis_table_mask(color_image, depth_image, processor.table_height,
                                          sam_mask=current_table_mask, surface_name=surface_name)
                        
                        # Crop region with SAM mask if available
                        if active_location_3d is not None:
                            viz.vis_crop_region(color_image, active_location_3d, crop_size,
                                               sam_mask=crop_mask)
                        
                        viz.vis_parent_pointcloud(color_image, parent_pcd)
                        viz.vis_child_pointcloud(color_image, child_pcd)
                        
                        # Visualize occupancy using 2D image-space method
                        if use_normal_placement:
                            occ_detector = OccupancyDetector(grid_resolution=15, height_threshold=0.02)
                            
                            # Get mask for occupancy detection
                            # Use crop_mask if available (matches parent_pcd), otherwise use table mask
                            if crop_mask is not None and use_sam_crop and active_location_3d is not None:
                                # Crop mode: occupancy should match the cropped parent region
                                occ_mask = crop_mask
                                print(f"[Occupancy] Using SAM crop mask (matches parent PCD)")
                            elif current_table_mask is not None and use_smart_table:
                                occ_mask = current_table_mask
                                print(f"[Occupancy] Using SAM table mask")
                            else:
                                # Fallback: create mask from depth
                                depth_m = depth_image.astype(np.float32) / 1000.0
                                occ_mask = (np.abs(depth_m - processor.table_height) < 0.02).astype(np.uint8) * 255
                                print(f"[Occupancy] Using depth-based table mask")
                            
                            # Detect occupancy in 2D image space
                            occ_grid, occ_info = occ_detector.detect_occupancy_from_mask(
                                depth_image, occ_mask, processor.table_height
                            )
                            
                            if occ_info.get('valid', False):
                                occ_vis = occ_detector.visualize_occupancy_2d(
                                    color_image, occ_grid, occ_info
                                )
                                viz.add_stage('2e_occupancy', occ_vis, "Occupancy Map")
                    
                    try:
                        import time
                        t_start = time.time()
                        
                        if use_normal_placement:
                            # Normal-based placement (fast) with occupancy avoidance
                            placement_xy = active_location_3d[:2] if active_location_3d is not None else None
                            transform = inference.predict(
                                parent_pcd, child_pcd, 
                                placement_xy=placement_xy,
                                full_pcd=full_points_valid,  # For occupancy detection
                                avoid_occupied=True,
                                verbose=True
                            )
                        else:
                            # Diffusion-based (AnyPlace)
                            init_pos = active_location_3d if active_location_3d is not None else None
                            transform = inference.predict(parent_pcd, child_pcd, 
                                                          init_position=init_pos, verbose=True)
                        
                        t_elapsed = (time.time() - t_start) * 1000
                        print(f"  Inference time: {t_elapsed:.1f}ms")
                        
                        # Final visualization
                        if viz.enabled:
                            viz.vis_final_result(color_image, child_pcd, transform, parent_pcd)
                        
                        last_transform = transform
                        print("Inference complete!")
                    except Exception as e:
                        print(f"Inference error: {e}")
                        import traceback
                        traceback.print_exc()
                else:
                    # Not enough points
                    print(f"\n⚠ Cannot run inference: only {len(parent_pcd)} points (need >500)")
                    if use_sam_crop and crop_mask is None:
                        print("  Hint: Click on a region first to create SAM crop mask")
                    elif use_sam_crop:
                        print("  Hint: SAM mask may be too small, try clicking on a larger area or press 'f' for fixed crop")
            
            # Visualize last result
            if last_transform is not None:
                display = visualize_result(display, last_transform, child_pcd, processor)
            
            # Show mode indicator
            mode_label = "[NORMAL]" if use_normal_placement else "[DIFFUSION]"
            mode_color = (0, 255, 0) if use_normal_placement else (0, 165, 255)
            cv2.putText(display, mode_label, (w-120, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, mode_color, 2)
            
            # Show visualization status
            if viz.enabled:
                cv2.putText(display, "[VIZ ON]", (w-100, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            cv2.imshow("AnyPlace Live", display)
            
            # Show panel view if requested
            if show_panel and viz.stages:
                panel = viz.create_panel_view()
                cv2.imshow("Pipeline Stages", panel)
            
            # Show interactive viewer if requested
            if show_interactive and viz.stages:
                viz.show_interactive()
        
        cv2.destroyAllWindows()
        
        if last_transform is not None:
            np.save("live_result.npy", last_transform)
            print("Saved last result to live_result.npy")
            return last_transform
    
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AnyPlace Inference")
    parser.add_argument('--checkpoint', '-c', type=str, default=None,
                        help='Path to model checkpoint (not needed for --normal mode)')
    parser.add_argument('--parent_pcd', '-p', type=str, default=None)
    parser.add_argument('--child_pcd', '-o', type=str, default=None)
    parser.add_argument('--color', type=str, default=None)
    parser.add_argument('--depth', '-d', type=str, default=None)
    parser.add_argument('--output', type=str, default='anyplace_output.npy')
    parser.add_argument('--n_iters', type=int, default=50)
    parser.add_argument('--device', type=str, default='cuda')
    
    # Live camera options
    parser.add_argument('--live', action='store_true', help='Use live RealSense camera')
    parser.add_argument('--continuous', action='store_true', help='Continuous inference mode')
    parser.add_argument('--prompt', type=str, default=None, 
                        help='Natural language placement instruction (uses Molmo VLM)')
    parser.add_argument('--crop_size', type=float, default=0.15,
                        help='Size of region to crop around VLM location (meters)')
    parser.add_argument('--visualize', '-V', action='store_true',
                        help='Enable pipeline stage-by-stage visualization')
    parser.add_argument('--save_viz', type=str, default=None,
                        help='Directory to save visualization stages')
    
    # Normal-based placement (fast mode)
    parser.add_argument('--normal', '-N', action='store_true',
                        help='Use fast normal-based placement instead of diffusion (for flat surfaces)')
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.normal and args.checkpoint is None:
        parser.error("--checkpoint is required unless using --normal mode")
    
    if args.live:
        # Live camera mode
        run_live_inference(
            checkpoint_path=args.checkpoint,
            child_pcd_path=args.child_pcd,
            n_iters=args.n_iters,
            device=args.device,
            continuous=args.continuous,
            prompt=args.prompt,
            crop_size=args.crop_size,
            visualize_pipeline=args.visualize,
            save_viz_dir=args.save_viz,
            use_normal_placement=args.normal
        )
    else:
        # File-based mode
        if args.normal:
            # Normal-based placement (no checkpoint needed)
            processor = RealSenseProcessor()
            placer = NormalBasedPlacement()
            
            # Load data
            if args.parent_pcd:
                parent_pcd = np.load(args.parent_pcd)
            elif args.depth:
                depth = cv2.imread(args.depth, cv2.IMREAD_UNCHANGED)
                parent_pcd = processor.extract_table_pointcloud(depth)
            else:
                raise ValueError("Need --parent_pcd or --depth")
            
            if args.child_pcd:
                child_pcd = np.load(args.child_pcd)
            else:
                # Synthetic object
                n = 1024
                theta = np.random.uniform(0, 2*np.pi, n)
                z = np.random.uniform(0, 0.08, n)
                child_pcd = np.stack([0.012*np.cos(theta), 0.012*np.sin(theta), z], axis=1).astype(np.float32)
            
            print("\n⚡ Running Normal-Based Placement...")
            import time
            t0 = time.time()
            transform = placer.predict(parent_pcd, child_pcd, verbose=True)
            print(f"  Time: {(time.time()-t0)*1000:.1f}ms")
            
            np.save(args.output, transform)
            print(f"Saved: {args.output}")
            
            # Visualize if color image available
            if args.color:
                color = cv2.imread(args.color)
                vis = visualize_result(color, transform, child_pcd, processor)
                vis_path = args.output.replace('.npy', '_vis.png')
                cv2.imwrite(vis_path, vis)
                print(f"Saved: {vis_path}")
        else:
            # Diffusion-based (original AnyPlace)
            run_inference(
                checkpoint_path=args.checkpoint,
                parent_pcd_path=args.parent_pcd,
                child_pcd_path=args.child_pcd,
                color_image_path=args.color,
                depth_image_path=args.depth,
                output_path=args.output,
                n_iters=args.n_iters,
                device=args.device,
                visualize_pipeline=args.visualize,
                save_viz_dir=args.save_viz
            )
