#!/usr/bin/env python3
"""
Rule-Based Place Node

평평한 테이블에 물체를 놓기 위한 경량 노드.
AnyPlace 모델 추론 없이 Molmo 포인팅 + 고정 offset으로 EE goal을 계산합니다.

동작 원리:
  1. capture_grasp → EE pose + ee_to_bottom 저장
  2. infer →
     a. Scene merge (MoveIt octomap 갱신)
     b. Molmo → 놓을 위치 pixel
     c. pixel → 3D surface point (camera → base frame)
     d. EE goal 계산:
        - xy = Molmo 지점
        - z  = surface_z + ee_to_bottom + safety_margin
        - rotation = 파지 당시 EE 자세 유지
     e. Yaw 샘플링 → PoseArray 발행

ee_to_bottom 계산 방식:
  A) 정상 grasp (arm_id 비움) → EE_z - child_pcd_bottom_z (자동)
  B) Handover  (arm_id 명시) + child PCD 있음 → gripper_center_offset + obj_height/2
  C) Handover  (arm_id 명시) + child PCD 없음 → fixed_ee_to_bottom (fallback)

서비스:
  /anyplace/capture_grasp (AnyplaceGrasp)
  /anyplace/infer         (AnyplaceInfer)

출력 토픽:
  /anyplace/place_pose    (PoseStamped)  — 물체 놓일 위치
  /anyplace/ee_goal_pose  (PoseArray)    — yaw 샘플링된 EE 목표 (N개)
"""

import threading
import time
import numpy as np
import trimesh.transformations as tra
import json
from pathlib import Path
from datetime import datetime

import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy

from sensor_msgs.msg import PointCloud2, Image, CameraInfo
from geometry_msgs.msg import Pose, PoseStamped, PoseArray
from tf2_msgs.msg import TFMessage
from cv_bridge import CvBridge
from tf2_ros import Buffer, TransformListener

from inha_interfaces.srv import MolmoQuery, AnyplaceObj, AnyplaceGrasp, AnyplaceInfer
from std_srvs.srv import Trigger


# ============================================================================
# 유틸
# ============================================================================
def matrix_to_pose(T: np.ndarray) -> Pose:
    p = Pose()
    p.position.x = float(T[0, 3])
    p.position.y = float(T[1, 3])
    p.position.z = float(T[2, 3])
    q = tra.quaternion_from_matrix(T)
    p.orientation.w = float(q[0])
    p.orientation.x = float(q[1])
    p.orientation.y = float(q[2])
    p.orientation.z = float(q[3])
    return p


def transform_to_matrix(transform) -> np.ndarray:
    q = transform.rotation
    q_norm = np.linalg.norm([q.w, q.x, q.y, q.z])
    if q_norm < 1e-9:
        T = np.eye(4)
    else:
        T = tra.quaternion_matrix([q.w, q.x, q.y, q.z])
    t = transform.translation
    T[0, 3] = t.x
    T[1, 3] = t.y
    T[2, 3] = t.z
    return T


def pc2_to_numpy(msg: PointCloud2) -> np.ndarray:
    n = msg.width * msg.height
    data = np.frombuffer(msg.data, dtype=np.float32)
    stride = msg.point_step // 4
    if stride == 3:
        pc = data.reshape(n, 3).copy()
    else:
        pc = data.reshape(n, stride)[:, :3].copy()
    valid = np.isfinite(pc).all(axis=1)
    return pc[valid]


# ============================================================================
# ROS2 Node
# ============================================================================
class RuleBasedPlaceNode(Node):
    def __init__(self):
        super().__init__('rulebased_place_node')

        # ── Parameters ──
        self.declare_parameter('depth_topic',
            '/camera/camera_head/aligned_depth_to_color/image_raw')
        self.declare_parameter('camera_info_topic',
            '/camera/camera_head/color/camera_info')
        self.declare_parameter('depth_scale', 0.001)
        self.declare_parameter('default_molmo_prompt',
            'Point to an empty and nearest spot to place on the table.')
        self.declare_parameter('robot_base_frame', 'link_torso_5')
        self.declare_parameter('world_frame', 'odom')
        self.declare_parameter('left_ee_frame', 'ee_left')
        self.declare_parameter('right_ee_frame', 'ee_right')
        self.declare_parameter('grasped_object_offsets_topic',
            '/manipulation/grasped_object_offsets')

        # EE→물체바닥 offset 관련
        self.declare_parameter('fixed_ee_to_bottom', 0.1)      # 최종 fallback
        self.declare_parameter('gripper_center_offset', 0.05)   # EE→그리퍼 잡는 지점 거리

        self.declare_parameter('ee_goal_z_offset', 0.015)   # 1.5cm safety
        self.declare_parameter('yaw_sample_count', 72)       # 5도 간격 72개
        self.declare_parameter('debug_save_dir','/home/thor/inha_log/module/perception/place_debug')
        self.declare_parameter('depth_sample_radius', 10)    # Molmo 픽셀 center depth용
        self.declare_parameter('crop_radius', 0.20)           # 3D surface 크롭 반경 (m)

        # read params
        depth_topic = self.get_parameter('depth_topic').value
        info_topic = self.get_parameter('camera_info_topic').value
        self.depth_scale = self.get_parameter('depth_scale').value
        self.default_molmo_prompt = self.get_parameter('default_molmo_prompt').value
        self.robot_base_frame = self.get_parameter('robot_base_frame').value
        self.world_frame = self.get_parameter('world_frame').value
        self.left_ee_frame = self.get_parameter('left_ee_frame').value
        self.right_ee_frame = self.get_parameter('right_ee_frame').value
        offsets_topic = self.get_parameter('grasped_object_offsets_topic').value
        self.fixed_ee_to_bottom = self.get_parameter('fixed_ee_to_bottom').value
        self.gripper_center_offset = self.get_parameter('gripper_center_offset').value
        self.ee_goal_z_offset = self.get_parameter('ee_goal_z_offset').value
        self.yaw_sample_count = self.get_parameter('yaw_sample_count').value
        self.debug_save_dir = Path(
        self.get_parameter('debug_save_dir').value)
        self.debug_save_dir.mkdir(parents=True,exist_ok=True)
        self.depth_sample_radius = self.get_parameter('depth_sample_radius').value
        self.crop_radius = self.get_parameter('crop_radius').value

        # ── State ──
        self.latest_depth = None
        self.latest_depth_header = None
        self.camera_K = None
        self.camera_frame = None
        self._lock = threading.Lock()
        self.bridge = CvBridge()

        # Arm별 데이터
        self.arm_data = {
            'left': {
                'child_pcd': None,
                'child_frame': None,
                'grasp_offset': None,
                'grasp_child_frame': '',
                'T_ee_captured': None,
                'ee_to_bottom': None,
            },
            'right': {
                'child_pcd': None,
                'child_frame': None,
                'grasp_offset': None,
                'grasp_child_frame': '',
                'T_ee_captured': None,
                'ee_to_bottom': None,
            },
        }

        # Infer 결과 캐시
        self.cached_place_pose = None
        self.cached_ee_goal_poses = None
        self.infer_republish_timer = None

        # ── TF ──
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # ── Callback group ──
        self.cb_group = ReentrantCallbackGroup()

        # ── Subscriptions ──
        self.create_subscription(
            Image, depth_topic, self._depth_cb, 10,
            callback_group=self.cb_group)
        self.create_subscription(
            CameraInfo, info_topic, self._camera_info_cb, 10,
            callback_group=self.cb_group)
        self.create_subscription(
            PointCloud2, '/detection/object_pcd', self._object_pcd_cb, 10,
            callback_group=self.cb_group)

        grasp_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1)
        self.create_subscription(
            TFMessage, offsets_topic, self._grasped_object_offsets_cb, grasp_qos,
            callback_group=self.cb_group)

        # ── Service clients ──
        self.molmo_cli = self.create_client(
            MolmoQuery, '/manipulation/molmo/query',
            callback_group=self.cb_group)
        self.scene_merge_cli = self.create_client(
            Trigger, '/scene/trigger_merge',
            callback_group=self.cb_group)

        # ── Publishers ──
        self.place_pub = self.create_publisher(
            PoseStamped, '/anyplace/place_pose', 10)
        self.ee_goal_pub = self.create_publisher(
            PoseArray, '/anyplace/ee_goal_pose', 10)

        # ── Services ──
        self.create_service(
            AnyplaceGrasp, '/anyplace/capture_grasp',
            self._capture_grasp_callback,
            callback_group=self.cb_group)
        self.create_service(
            AnyplaceInfer, '/anyplace/infer',
            self._infer_callback,
            callback_group=self.cb_group)

        self.get_logger().info("=" * 50)
        self.get_logger().info("RuleBasedPlaceNode ready.")
        self.get_logger().info(f"  fixed_ee_to_bottom: {self.fixed_ee_to_bottom:.3f}m")
        self.get_logger().info(f"  gripper_center_offset: {self.gripper_center_offset:.3f}m")
        self.get_logger().info(f"  z_offset: {self.ee_goal_z_offset*100:.1f}cm")
        self.get_logger().info(f"  yaw_samples: {self.yaw_sample_count}")
        self.get_logger().info("=" * 50)

    # ================================================================
    # Topic Callbacks
    # ================================================================
    def _depth_cb(self, msg: Image):
        try:
            self.latest_depth = self.bridge.imgmsg_to_cv2(
                msg, desired_encoding='passthrough')
            self.latest_depth_header = msg.header
            if self.camera_frame is None:
                self.camera_frame = msg.header.frame_id
        except Exception as e:
            self.get_logger().error(f"Depth error: {e}")

    def _camera_info_cb(self, msg: CameraInfo):
        if self.camera_K is None:
            K = np.array(msg.k).reshape(3, 3)
            self.camera_K = K
            self.get_logger().info(
                f"Camera K: fx={K[0,0]:.1f} fy={K[1,1]:.1f} "
                f"cx={K[0,2]:.1f} cy={K[1,2]:.1f}")

    def _object_pcd_cb(self, msg: PointCloud2):
        try:
            pc = pc2_to_numpy(msg)
            with self._lock:
                for arm_id in ('left', 'right'):
                    self.arm_data[arm_id]['child_pcd'] = pc
                    self.arm_data[arm_id]['child_frame'] = msg.header.frame_id
        except Exception as e:
            self.get_logger().error(f"Object PCD error: {e}")

    def _grasped_object_offsets_cb(self, msg: TFMessage):
        with self._lock:
            for arm_id in ('left', 'right'):
                self.arm_data[arm_id]['grasp_offset'] = None
                self.arm_data[arm_id]['grasp_child_frame'] = ''

            for index, ts in enumerate(msg.transforms):
                fallback_arm = ('left', 'right')[index] if index < 2 else ''
                arm_id = self._arm_from_grasp_transform(ts, fallback_arm)
                if arm_id not in ('left', 'right'):
                    continue
                self.arm_data[arm_id]['grasp_child_frame'] = ts.child_frame_id or ''
                if not ts.child_frame_id:
                    continue
                self.arm_data[arm_id]['grasp_offset'] = transform_to_matrix(
                    ts.transform)

    # ================================================================
    # TF Utils
    # ================================================================
    def _get_ee_pose(self, ee_frame: str) -> np.ndarray:
        try:
            ts = self.tf_buffer.lookup_transform(
                self.robot_base_frame, ee_frame, rclpy.time.Time())
            t = ts.transform.translation
            q = ts.transform.rotation
            T = tra.quaternion_matrix([q.w, q.x, q.y, q.z])
            T[0, 3] = t.x; T[1, 3] = t.y; T[2, 3] = t.z
            return T
        except Exception as e:
            self.get_logger().warn(f"TF lookup {ee_frame}: {e}")
            return None

    def _get_world_z_offset_in_base(self, offset_m: float) -> np.ndarray:
        try:
            ts = self.tf_buffer.lookup_transform(
                self.robot_base_frame, self.world_frame, rclpy.time.Time())
            q = ts.transform.rotation
            R = tra.quaternion_matrix([q.w, q.x, q.y, q.z])[:3, :3]
            return (R @ np.array([0.0, 0.0, 1.0])) * offset_m
        except Exception:
            return np.array([0.0, 0.0, offset_m])

    def _lookup_transform_matrix(self, target_frame, source_frame):
        if not target_frame or not source_frame:
            return None
        if target_frame == source_frame:
            return np.eye(4)
        try:
            ts = self.tf_buffer.lookup_transform(
                target_frame, source_frame, rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=1.0))
            return transform_to_matrix(ts.transform)
        except Exception as e:
            self.get_logger().warn(f"TF {source_frame}->{target_frame}: {e}")
            return None

    def _transform_points_to_frame(self, points, source_frame, target_frame):
        T = self._lookup_transform_matrix(target_frame, source_frame)
        if T is None:
            return None
        return (T[:3, :3] @ points.T).T + T[:3, 3]

    def _arm_from_grasp_transform(self, ts, fallback_arm=''):
        text = f"{ts.header.frame_id} {ts.child_frame_id}".lower()
        if any(k in text for k in ('left', self.left_ee_frame.lower())):
            return 'left'
        if any(k in text for k in ('right', self.right_ee_frame.lower())):
            return 'right'
        return fallback_arm

    def _detect_grasping_arm(self):
        """grasp_child_frame 또는 T_ee_captured가 있는 팔 반환"""
        with self._lock:
            for arm_id in ('left', 'right'):
                if self.arm_data[arm_id].get('grasp_child_frame', ''):
                    return arm_id
                if self.arm_data[arm_id].get('T_ee_captured') is not None:
                    return arm_id
        return None
    
    def _save_debug(self, tag: str, data: dict):
        try:
            ts = datetime.now().strftime(
                "%Y%m%d_%H%M%S_%f"
            )

            with open(
                self.debug_save_dir / f"{ts}_{tag}.json",
                "w",
                encoding="utf-8"
            ) as f:
                json.dump(
                    data,
                    f,
                    indent=2,
                    ensure_ascii=False
                )

        except Exception as e:
            self.get_logger().error(
                f"debug save failed: {e}"
            )

    # ================================================================
    # Depth Utils
    # ================================================================
    def _pixel_to_surface_z(self, u: int, v: int):
        """
        Molmo 픽셀 주변을 3D 크롭하여 surface z를 추출.
        주변 PCD의 상위 25% z 평균 = 표면 높이.
        Returns: [x, y, surface_z] in base frame, or None
        """
        depth = self.latest_depth
        if depth is None or self.camera_K is None:
            return None

        h, w = depth.shape[:2]
        fx, fy = self.camera_K[0, 0], self.camera_K[1, 1]
        cx, cy = self.camera_K[0, 2], self.camera_K[1, 2]

        # 1. Molmo 픽셀의 center depth (주변 median)
        r = self.depth_sample_radius
        y1, y2 = max(0, v - r), min(h, v + r + 1)
        x1, x2 = max(0, u - r), min(w, u + r + 1)
        region = depth[y1:y2, x1:x2].astype(np.float32) * self.depth_scale
        valid = region[(region > 0.05) & (region < 3.0)]
        if len(valid) == 0:
            return None
        z_center = float(np.median(valid))

        center_cam = np.array([
            (u - cx) * z_center / fx,
            (v - cy) * z_center / fy,
            z_center
        ])

        # 2. 전체 depth → PCD (camera frame)
        depth_f = depth.astype(np.float32) * self.depth_scale
        uu, vv = np.meshgrid(
            np.arange(w, dtype=np.float32),
            np.arange(h, dtype=np.float32))
        z = depth_f
        x = (uu - cx) * z / fx
        y = (vv - cy) * z / fy
        pts = np.stack([x, y, z], axis=-1).reshape(-1, 3)
        valid_mask = (pts[:, 2] > 0.1) & (pts[:, 2] < 3.0)
        pts = pts[valid_mask]

        if len(pts) == 0:
            return None

        # 3. center 주변 crop_radius로 3D 크롭
        dist = np.linalg.norm(pts - center_cam, axis=1)
        cropped = pts[dist < self.crop_radius]

        if len(cropped) < 10:
            self.get_logger().warn(
                f"Surface crop too sparse: {len(cropped)} pts")
            return None

        # 4. base frame으로 변환
        T_cam2base = self._lookup_transform_matrix(
            self.robot_base_frame, self.camera_frame)
        if T_cam2base is None:
            return None

        center_base = T_cam2base[:3, :3] @ center_cam + T_cam2base[:3, 3]
        cropped_base = (T_cam2base[:3, :3] @ cropped.T).T + T_cam2base[:3, 3]

        # 5. world z 방향으로 surface z 추출 (상위 25% 평균)
        z_up = self._get_world_z_offset_in_base(1.0)
        z_dir = z_up / (np.linalg.norm(z_up) + 1e-9)

        z_coords = cropped_base @ z_dir
        z_sorted = np.sort(z_coords)
        top_25 = z_sorted[-len(z_sorted) // 4:]
        surface_z_world = float(np.mean(top_25))

        # 6. center xy + surface z 조합
        center_z_world = np.dot(center_base, z_dir)
        result = center_base + z_dir * (surface_z_world - center_z_world)

        self.get_logger().info(
            f"  Surface crop: {len(cropped)} pts, "
            f"surface_z(world)={surface_z_world:.4f}")

        return result

    # ================================================================
    # Molmo
    # ================================================================
    def _query_molmo(self, prompt: str):
        req = MolmoQuery.Request()
        req.prompt = prompt
        future = self.molmo_cli.call_async(req)
        t0 = time.time()
        while not future.done():
            if time.time() - t0 > 30.0:
                return 0, 0, False, "Molmo timeout"
            time.sleep(0.05)
        res = future.result()
        if res is None:
            return 0, 0, False, "Molmo service call failed"
        return res.pixel_u, res.pixel_v, res.success, res.message

    # ================================================================
    # Scene Merge
    # ================================================================
    def _trigger_scene_merge(self):
        if not self.scene_merge_cli.wait_for_service(timeout_sec=3.0):
            self.get_logger().warn("Scene merge not available, skipping")
            return False
        future = self.scene_merge_cli.call_async(Trigger.Request())
        t0 = time.time()
        while not future.done():
            if time.time() - t0 > 15.0:
                return False
            time.sleep(0.05)
        res = future.result()
        if res and res.success:
            self.get_logger().info(f"Scene merge OK: {res.message}")
            return True
        return False

    # ================================================================
    # Service 1: capture_grasp
    # ================================================================
    def _capture_grasp_callback(self, request, response):
        """
        arm_id 비어있음/auto → 양팔 순회, grasp_child_frame 있는 팔만 (정상 grasp)
        arm_id 명시 (left/right) → 해당 팔 강제 캡처 (handover 포함)
          - grasp_child_frame 있음 → 정상 grasp → EE_z - child_bottom_z
          - grasp_child_frame 없음 + child PCD 있음 → handover → gripper_offset + height/2
          - grasp_child_frame 없음 + child PCD 없음 → handover → fixed_ee_to_bottom
        """
        req_arm = request.arm_id.strip().lower()
        captured = []

        if req_arm in ('left', 'right'):
            arms_to_process = [req_arm]
            force_mode = True
        else:
            arms_to_process = ['left', 'right']
            force_mode = False

        for arm_id in arms_to_process:
            ee_frame = (self.left_ee_frame if arm_id == 'left'
                        else self.right_ee_frame)

            with self._lock:
                child_frame = self.arm_data[arm_id].get(
                    'grasp_child_frame', '')
                grasp_offset = self.arm_data[arm_id]['grasp_offset']
                child_pcd = self.arm_data[arm_id]['child_pcd']
                child_pcd_frame = self.arm_data[arm_id]['child_frame']

            is_grasping = bool(child_frame)

            if not force_mode and not is_grasping:
                self.get_logger().info(f"[{arm_id}] not grasping, skip")
                with self._lock:
                    self.arm_data[arm_id]['T_ee_captured'] = None
                    self.arm_data[arm_id]['ee_to_bottom'] = None
                continue

            # EE pose 캡처
            T_ee = self._get_ee_pose(ee_frame)
            if T_ee is None:
                self.get_logger().warn(f"[{arm_id}] EE pose lookup failed")
                continue

            with self._lock:
                self.arm_data[arm_id]['T_ee_captured'] = T_ee.copy()

            # ee_to_bottom 계산
            ee_to_bottom = self.fixed_ee_to_bottom
            computed = False

            # world z 방향 벡터 (공통)
            world_z_in_base = self._get_world_z_offset_in_base(1.0)
            world_z_dir = world_z_in_base / (
                np.linalg.norm(world_z_in_base) + 1e-9)

            if is_grasping:
                # ── 정상 grasp: EE_z - child_bottom_z ──
                if (grasp_offset is not None and child_pcd is not None
                        and len(child_pcd) > 10 and child_pcd_frame):
                    child_base = self._transform_points_to_frame(
                        child_pcd, child_pcd_frame, self.robot_base_frame)
                    if child_base is not None:
                        z_coords = child_base @ world_z_dir
                        child_bottom_z = z_coords.min()
                        ee_z = np.dot(T_ee[:3, 3], world_z_dir)
                        ee_to_bottom = ee_z - child_bottom_z
                        computed = True
            else:
                # ── Handover: child PCD 있으면 물체 높이로 계산 ──
                if (child_pcd is not None and len(child_pcd) > 10
                        and child_pcd_frame):
                    child_base = self._transform_points_to_frame(
                        child_pcd, child_pcd_frame, self.robot_base_frame)
                    if child_base is not None:
                        z_coords = child_base @ world_z_dir
                        obj_height = z_coords.max() - z_coords.min()
                        ee_to_bottom = (self.gripper_center_offset
                                        + obj_height / 2.0)
                        computed = True
                        self.get_logger().info(
                            f"[{arm_id}] object height={obj_height*100:.1f}cm "
                            f"→ ee_to_bottom = {self.gripper_center_offset:.3f}"
                            f" + {obj_height/2:.3f} = {ee_to_bottom:.3f}m")
                # else: child PCD 없음 → fixed_ee_to_bottom 유지

            with self._lock:
                self.arm_data[arm_id]['ee_to_bottom'] = ee_to_bottom

            mode = "grasp" if is_grasping else "handover"
            source = "computed" if computed else "fixed"
            self.get_logger().info(
                f"[{arm_id}] captured ({mode}): "
                f"ee_to_bottom={ee_to_bottom:.4f}m ({source}), "
                f"EE=[{T_ee[0,3]:.3f}, {T_ee[1,3]:.3f}, {T_ee[2,3]:.3f}]")
            captured.append(arm_id)

        if captured:
            response.success = True
            response.message = f"Captured: {', '.join(captured)}"
        else:
            response.success = False
            response.message = "No arm is grasping"
        return response

    # ================================================================
    # Service 2: infer
    # ================================================================
    def _infer_callback(self, request, response):
        arm_id = request.arm_id.strip().lower()
        def fail(msg):
            self._save_debug(
                "infer_fail",
                {
                    "arm": arm_id,
                    "reason": msg
                }
            )

            response.success = False
            response.message = msg
            return response
        prompt = (request.prompt.strip()
                  if request.prompt.strip()
                  else self.default_molmo_prompt)

        if arm_id in ('', 'auto'):
            arm_id = self._detect_grasping_arm()

            if arm_id is None:
                return fail(
                    "No arm is grasping (auto-detect failed)"
                )

            self.get_logger().info(
                f"Auto-detected arm: {arm_id}"
            )
        if arm_id not in ('left', 'right'):
            return fail(
                f"Invalid arm_id: '{request.arm_id}'"
            )

        if self.latest_depth is None or self.camera_K is None:
            return fail(
                "Depth or camera info not ready"
            )

        with self._lock:
            T_ee_captured = self.arm_data[arm_id]['T_ee_captured']
            ee_to_bottom = self.arm_data[arm_id]['ee_to_bottom']

        if T_ee_captured is None:
            return fail(
                f"No captured EE pose for {arm_id}. "
                f"Call capture_grasp first."
            )

        if ee_to_bottom is None:
            ee_to_bottom = self.fixed_ee_to_bottom
            self.get_logger().warn(
                f"Using fixed ee_to_bottom: {ee_to_bottom:.3f}m")

        try:
            # 0. Scene merge
            self._trigger_scene_merge()

            # 1. Molmo → 놓을 위치
            pixel_u, pixel_v, ok, msg = self._query_molmo(prompt)
            if not ok:
                return fail(
                    f"Molmo failed: {msg}"
                )

            # 2. 표면 3D 좌표 (base frame)
            surface_pt = self._pixel_to_surface_z(pixel_u, pixel_v)
            if surface_pt is None:
                return fail(
                    f"Invalid depth at Molmo pixel "
                    f"({pixel_u}, {pixel_v})"
                )

            self.get_logger().info(
                f"  Surface point (base): [{surface_pt[0]:.3f}, "
                f"{surface_pt[1]:.3f}, {surface_pt[2]:.3f}]")

            # 3. World z 방향 offset
            z_up = self._get_world_z_offset_in_base(1.0)
            z_dir = z_up / (np.linalg.norm(z_up) + 1e-9)

            # 4. EE goal 계산
            T_ee_goal = T_ee_captured.copy()
            ee_goal_pos = surface_pt + z_dir * (
                ee_to_bottom + self.ee_goal_z_offset)
            T_ee_goal[:3, 3] = ee_goal_pos

            self.get_logger().info(
                f"  EE goal (base): [{ee_goal_pos[0]:.3f}, "
                f"{ee_goal_pos[1]:.3f}, {ee_goal_pos[2]:.3f}]")
            self.get_logger().info(
                f"  ee_to_bottom={ee_to_bottom:.3f}m, "
                f"z_offset={self.ee_goal_z_offset*100:.1f}cm")

            stamp = self.get_clock().now().to_msg()
            frame_id = self.robot_base_frame

            # Place pose (물체가 놓일 위치)
            T_place = np.eye(4)
            T_place[:3, 3] = surface_pt
            ps = PoseStamped()
            ps.header.stamp = stamp
            ps.header.frame_id = frame_id
            ps.pose = matrix_to_pose(T_place)
            self.place_pub.publish(ps)

            # 5. Yaw 샘플링
            ee_goal_array = PoseArray()
            ee_goal_array.header.stamp = stamp
            ee_goal_array.header.frame_id = frame_id

            roll, pitch, yaw_base = tra.euler_from_matrix(
                T_ee_goal, axes='sxyz')
            n_yaw = self.yaw_sample_count

            for i in range(n_yaw):
                yaw_i = yaw_base + np.radians(i * (360.0 / n_yaw))
                T_yaw_i = tra.euler_matrix(roll, pitch, yaw_i, axes='sxyz')
                T_yaw_i[:3, 3] = ee_goal_pos
                ee_goal_array.poses.append(matrix_to_pose(T_yaw_i))

            self.ee_goal_pub.publish(ee_goal_array)
            self.get_logger().info(
                f"  Published {n_yaw} yaw-sampled EE goals")

            # 서비스 응답
            ee_goal_ps = PoseStamped()
            ee_goal_ps.header.stamp = stamp
            ee_goal_ps.header.frame_id = frame_id
            ee_goal_ps.pose = matrix_to_pose(T_ee_goal)

            self._save_debug(
            "final_pose",
            {
                "arm": arm_id,
                "pixel_u": int(pixel_u),
                "pixel_v": int(pixel_v),

                "surface_point":
                    surface_pt.tolist(),

                "ee_goal_xyz":
                    ee_goal_pos.tolist(),

                "ee_to_bottom":
                    float(ee_to_bottom),

                "yaw_candidates":
                    int(n_yaw)
            }
        )

            response.place_pose = ps
            response.ee_goal_pose = ee_goal_ps
            response.success = True
            response.message = "ok"

            # 캐싱 + republish
            self.cached_place_pose = ps
            self.cached_ee_goal_poses = ee_goal_array
            self._start_republish_timer()

        except Exception as e:
            response.success = False
            response.message = str(e)
            self._save_debug(
                "exception",
                {
                    "arm": arm_id,
                    "error": str(e)
                }
            )
            self.get_logger().error(f"RuleBased infer failed: {e}")
            import traceback
            traceback.print_exc()

        return response

    # ================================================================
    # Republish Timer
    # ================================================================
    def _start_republish_timer(self):
        if self.infer_republish_timer is not None:
            self.infer_republish_timer.cancel()
        self.infer_republish_timer = self.create_timer(
            0.1, self._republish_callback)

    def _republish_callback(self):
        stamp = self.get_clock().now().to_msg()
        if self.cached_place_pose is not None:
            self.cached_place_pose.header.stamp = stamp
            self.place_pub.publish(self.cached_place_pose)
        if self.cached_ee_goal_poses is not None:
            self.cached_ee_goal_poses.header.stamp = stamp
            self.ee_goal_pub.publish(self.cached_ee_goal_poses)


# ============================================================================
def main(args=None):
    rclpy.init(args=args)
    from rclpy.executors import MultiThreadedExecutor
    node = RuleBasedPlaceNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()