#!/usr/bin/env python3
"""
AnyPlace Inference ROS2 Node v3

inference_official.py 기반 — 원본 multistep_regression_scene 로직을 그대로 따름.
meshcat/pybullet/airobot 시각화만 제거.

양손 pick & place 파이프라인:
  1. /anyplace/snapshot       — child PCD 스냅샷 (잡기 전, arm별)
  2. GraspGen + MoveIt pick   — (외부)
  3. /anyplace/capture_grasp  — T_ee2obj 캡처 및 파지 Yaw 캡처 (잡은 직후, arm별)
  4. /anyplace/infer           — Molmo + AnyPlace 추론 → T_ee_goal 발행 (Yaw 보정 적용)

입력 토픽:
  /detection/object_pcd   (PointCloud2)  — child (물체) PCD
  depth / camera_info     — parent PCD 생성용

출력 토픽:
  /anyplace/place_pose    (PoseStamped)  — placement 결과 pose (객체 centroid)
  /anyplace/ee_goal_pose  (PoseStamped)  — MoveIt EE 목표 pose

서비스:
  /anyplace/snapshot        (AnyplaceObj)   — child PCD 스냅샷 (잡기 전)
  /anyplace/capture_grasp   (AnyplaceGrasp) — T_ee2obj 캡처 (잡은 직후)
  /anyplace/infer           (AnyplaceInfer) — 추론 + T_ee_goal 계산

사용법:
  python3 anyplace_inference_node_v3.py --ros-args \
    -p ckpt_path:='/home/ubuntu/anyplace/anyplace_ckpts/anyplace_multitask/model.pth'
"""

import threading
import time
import numpy as np
import torch
import trimesh
import trimesh.transformations as tra

import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup

from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy

from sensor_msgs.msg import PointCloud2, Image, CameraInfo
from geometry_msgs.msg import Pose, PoseStamped, PoseArray
from cv_bridge import CvBridge
from tf2_ros import Buffer, TransformListener

from inha_interfaces.srv import MolmoQuery, AnyplaceObj, AnyplaceGrasp, AnyplaceInfer

# 원본 anyplace 패키지
from anyplace.utils import config_util, util
from anyplace.utils.torch_util import angle_axis_to_rotation_matrix, transform_pcd_torch
from anyplace.utils.torch3d_util import matrix_to_axis_angle, axis_angle_to_matrix
from anyplace.utils.torch_scatter_utils import fps_downsample
from anyplace.model.transformer.policy import NSMTransformerSingleTransformationRegression


# ============================================================================
# 모델 로드
# ============================================================================
def load_model(checkpoint_path: str, device: str):
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

    train_args = config_util.recursive_attr_dict(ckpt['args'])
    pr_type = train_args.model.refine_pose.type
    pr_args = config_util.copy_attr_dict(train_args.model[pr_type])
    if train_args.model.refine_pose.get('model_kwargs') is not None:
        custom_pr_args = train_args.model.refine_pose.model_kwargs[pr_type]
        config_util.update_recursive(pr_args, custom_pr_args)

    model = NSMTransformerSingleTransformationRegression(
        mc_vis=None,
        feat_dim=train_args.model.refine_pose.feat_dim,
        **pr_args,
    )
    model.load_state_dict(ckpt['refine_pose_model_state_dict'])
    model = model.to(device).eval()
    return model, train_args


# ============================================================================
# 원본 multistep_regression_scene 
# ============================================================================
def multistep_regression_scene_ros(
    parent_pcd: np.ndarray, child_pcd: np.ndarray,
    pose_refine_model: torch.nn.Module,
    n_iters: int = 50,
    init_k_val: int = 5,
    timestep_emb_decay_factor: int = 20,
    add_per_iter_noise: bool = True,
    per_iter_noise_kwargs: dict = None,
    init_parent_mean: bool = False,
    init_orig_ori: bool = False,
    refine_anneal: bool = False,
    logger=None,
) -> list:
    def _log(msg):
        if logger:
            logger.info(msg)

    pose_refine_model.eval()
    if hasattr(pose_refine_model, 'eval_sample'):
        pose_refine_model.set_eval_sample(True)

    ###############################################################
    # Setup
    k_val = init_k_val
    M = k_val
    N_crop = 1024
    sm_bs = 8

    rot_grid = util.generate_healpix_grid(size=1e4)
    parent_pcd_obb = trimesh.PointCloud(parent_pcd).bounding_box_oriented

    if init_parent_mean:
        world_pts = np.mean(parent_pcd, axis=0).reshape(1, 3)
        world_pts = np.tile(world_pts, (k_val, 1))
    else:
        world_pts = parent_pcd_obb.sample_volume(k_val).reshape(-1, 3)

    ###############################################################
    # torch 텐서 준비
    pscene_pcd_t = torch.from_numpy(parent_pcd).float().cuda()
    world_pts_t = torch.from_numpy(world_pts).float().cuda()

    parent_cropped_pcds = fps_downsample(pscene_pcd_t.reshape(1, -1, 3), N_crop).repeat((M, 1, 1))

    child_pcd_t = torch.from_numpy(child_pcd).float().cuda()
    child_pcd_ds = fps_downsample(child_pcd_t.reshape(1, -1, 3), N_crop)

    child_pcd_batch = child_pcd_ds.repeat((M, 1, 1))
    child_mean_batch = child_pcd_t.mean(0).reshape(1, 1, 3).repeat((M, child_pcd_ds.shape[1], 1))
    world_trans_batch = world_pts_t.reshape(-1, 1, 3).repeat((1, child_pcd_ds.shape[1], 1))[:M]

    delta_trans_batch = world_trans_batch - child_mean_batch
    child_pcd_cent_batch = child_pcd_batch - child_mean_batch

    ###############################################################
    # 초기 회전 적용
    if init_orig_ori:
        rand_mat_init = torch.eye(4).reshape(-1, 4, 4).repeat((M, 1, 1)).float().cuda()
    else:
        rand_rot_idx = np.random.randint(rot_grid.shape[0], size=M)
        rand_rot_init = matrix_to_axis_angle(torch.from_numpy(rot_grid[rand_rot_idx])).float()
        rand_mat_init = angle_axis_to_rotation_matrix(rand_rot_init)
        rand_mat_init = rand_mat_init.squeeze().float().cuda()

    child_pcd_rot_batch = child_pcd_init_batch = transform_pcd_torch(child_pcd_cent_batch, rand_mat_init)
    child_pcd_trans_batch = child_pcd_rot_batch + delta_trans_batch + child_mean_batch

    ###############################################################
    # Policy input 준비
    parent_crop_mean_batch = torch.mean(parent_cropped_pcds, axis=1).reshape(-1, 1, 3).repeat((1, N_crop, 1))
    parent_crop_cent_batch = parent_cropped_pcds - parent_crop_mean_batch

    policy_mi = {}
    policy_mi['parent_start_pcd'] = parent_crop_cent_batch
    policy_mi['child_start_pcd'] = child_pcd_init_batch
    policy_mi['parent_start_pcd_mean'] = torch.mean(parent_cropped_pcds, axis=1).reshape(-1, 3)
    policy_mi['child_start_pcd_mean'] = torch.mean(child_pcd_trans_batch, axis=1).reshape(-1, 3)

    ###############################################################
    # 초기 rotation 예측
    timestep = torch.ones((policy_mi['parent_start_pcd'].shape[0], 1)).float().cuda() * n_iters

    has_pos_emb = util.hasattr_and_true(pose_refine_model, 'pos_emb')
    if has_pos_emb:
        timestep_emb = pose_refine_model.pos_emb(torch.clip(timestep, 0, 4))
        policy_mi['timestep_emb'] = timestep_emb

    with torch.no_grad():
        rot_model_output_raw = pose_refine_model(policy_mi)

    max_rot_idx = torch.zeros(rot_model_output_raw['rot_mat'].shape[0]).long().cuda()
    rot_mat_queries = torch.gather(
        rot_model_output_raw['rot_mat'], dim=1,
        index=max_rot_idx[:, None, None, None].repeat(1, 1, 3, 3)
    ).reshape(M, 1, 3, 3)

    N_queries = rot_mat_queries.shape[1]
    post_rot_batch = N_queries * M

    child_pcd_rot_qb = child_pcd_rot_batch[:, None, :, :].repeat((1, N_queries, 1, 1))
    child_pcd_post_rot_qb = torch.matmul(
        rot_mat_queries, child_pcd_rot_qb.permute(0, 1, 3, 2)
    ).permute(0, 1, 3, 2)

    ###############################################################
    # Index tracking
    voxel_idx = torch.arange(M).reshape(-1, 1).repeat((1, N_queries)).reshape(post_rot_batch, -1).cuda()

    ###############################################################
    # Translation 예측
    child_pcd_post_rot_qb = child_pcd_post_rot_qb.reshape(post_rot_batch, -1, 3)
    policy_mi['child_start_pcd'] = child_pcd_post_rot_qb

    trans_p_feat_pcd = parent_crop_cent_batch[:, None, :, :].repeat((1, N_queries, 1, 1)).reshape(post_rot_batch, -1, 3)
    policy_mi['parent_start_pcd'] = trans_p_feat_pcd

    trans_p_pcd_mean = policy_mi['parent_start_pcd_mean'][:, None, :].repeat((1, N_queries, 1)).reshape(post_rot_batch, -1)
    policy_mi['parent_start_pcd_mean'] = trans_p_pcd_mean

    trans_c_pcd_mean = policy_mi['child_start_pcd_mean'][:, None, :].repeat((1, N_queries, 1)).reshape(post_rot_batch, -1)
    policy_mi['child_start_pcd_mean'] = trans_c_pcd_mean

    with torch.no_grad():
        trans_model_output_raw = pose_refine_model(policy_mi)

    max_trans_idx = torch.zeros(trans_model_output_raw['trans'].shape[0]).long().cuda()
    trans_queries = torch.gather(
        trans_model_output_raw['trans'], dim=1,
        index=max_trans_idx[:, None, None].repeat(1, 1, 3)
    ).reshape(post_rot_batch, N_queries, 1, 3).repeat((1, 1, N_crop, 1))

    post_trans_child_pcd_mean = policy_mi['child_start_pcd_mean'][:, None, None, :].repeat((1, N_queries, N_crop, 1))
    child_pcd_trans_qb = child_pcd_post_rot_qb[:, None, :, :].repeat((1, N_queries, 1, 1))
    child_pcd_post_trans_qb = child_pcd_trans_qb + post_trans_child_pcd_mean + trans_queries

    ###############################################################
    # Index tracking
    voxel_idx_final = voxel_idx.repeat((1, N_queries)).reshape(post_rot_batch * N_queries, -1)
    rot_q_final = rot_mat_queries.reshape(post_rot_batch, 3, 3)[:, None, :, :].repeat((1, N_queries, 1, 1)).reshape(post_rot_batch * N_queries, 3, 3)
    rot_mat_queries_final = rot_q_final
    trans_queries_final = trans_queries[:, :, 0].reshape(post_rot_batch * N_queries, -1)

    ###############################################################
    # Refinement loop 준비
    child_pcd_to_sc = child_pcd_post_trans_qb.reshape(post_rot_batch * N_queries, -1, 3)
    child_pcd_to_sc_mean = torch.mean(child_pcd_to_sc, axis=1)

    policy_mi['child_start_pcd'] = child_pcd_to_sc - child_pcd_to_sc_mean[:, None, :].repeat((1, N_crop, 1))
    policy_mi['child_start_pcd_mean'] = child_pcd_to_sc_mean

    p_start_pcd = policy_mi['parent_start_pcd'][:, None, :, :].repeat((1, N_queries, 1, 1)).reshape(post_rot_batch * N_queries, -1, 3)
    policy_mi['parent_start_pcd'] = p_start_pcd

    p_start_pcd_mean = policy_mi['parent_start_pcd_mean'][:, None, :].repeat((1, N_queries, 1)).reshape(post_rot_batch * N_queries, -1)
    policy_mi['parent_start_pcd_mean'] = p_start_pcd_mean

    refine_policy_mi = {k: v.clone() for k, v in policy_mi.items()}

    ###############################################################
    # Timestep schedule
    n_diff_steps = n_iters
    if util.hasattr_and_not_none(pose_refine_model, 'pos_emb_max_timestep'):
        n_diff_steps = pose_refine_model.pos_emb_max_timestep
    else:
        pose_refine_model.pos_emb_max_timestep = 5
        n_diff_steps = 5

    _log(f"n_diff_steps={n_diff_steps}, n_iters={n_iters}, M={M}")

    if add_per_iter_noise and per_iter_noise_kwargs is not None:
        aa_noise_angle = per_iter_noise_kwargs['rot']['angle_deg']
        aa_noise_rate = per_iter_noise_kwargs['rot']['rate']
        trans_noise_dist = per_iter_noise_kwargs['trans']['trans_dist']
        trans_noise_rate = per_iter_noise_kwargs['trans']['rate']

    timestep_emb_decay_factor = np.clip(timestep_emb_decay_factor, a_min=1, a_max=None)
    factor = timestep_emb_decay_factor ** np.arange(1, 1 + n_diff_steps)

    nom_per_temb_steps = np.ceil((factor / factor.sum()) * n_iters).astype(int)
    scale_down_factor = n_iters / nom_per_temb_steps.sum()
    nom_per_temb_steps = np.ceil(scale_down_factor * nom_per_temb_steps).astype(int)[::-1]
    delta_zero_steps = nom_per_temb_steps.sum() - n_iters
    nom_per_temb_steps[0] -= delta_zero_steps
    per_temb_steps = nom_per_temb_steps[::-1]

    iter_to_temb = []
    for ii in range(n_diff_steps):
        for jj in range(per_temb_steps[ii]):
            iter_to_temb.append(np.clip(n_diff_steps - ii - 1, a_min=0, a_max=None))

    step_size = 1.0

    ###############################################################
    # Denoising loop
    with torch.no_grad():
        for ii in range(n_iters):
            idx = 0
            if refine_anneal:
                step_size = step_size * np.exp(-1.0 * ii / n_iters)
            else:
                step_size = 1.0

            while True:
                if idx >= policy_mi['child_start_pcd'].shape[0]:
                    break

                small_policy_mi = {k: v[idx:idx + sm_bs] for k, v in refine_policy_mi.items()}
                small_child_pcd_mean = refine_policy_mi['child_start_pcd_mean'][idx:idx + sm_bs]
                sm_bs_iter = small_policy_mi['child_start_pcd'].shape[0]

                if has_pos_emb:
                    temb_this_step = iter_to_temb[ii]
                    timestep = torch.ones((sm_bs_iter, 1)).float().cuda() * temb_this_step
                    timestep_emb = pose_refine_model.pos_emb(torch.clip(timestep, 0, n_diff_steps))
                    small_policy_mi['timestep_emb'] = timestep_emb

                rot_model_output_raw = pose_refine_model(small_policy_mi)
                rot_idx = torch.zeros(rot_model_output_raw['rot_mat'].shape[0]).long().cuda()

                rot_model_output = {}
                rot_model_output['rot_mat'] = torch.gather(
                    rot_model_output_raw['rot_mat'], dim=1,
                    index=rot_idx[:, None, None, None].repeat(1, 1, 3, 3)
                ).reshape(sm_bs_iter, 3, 3)

                axis_angle = matrix_to_axis_angle(rot_model_output['rot_mat'])
                angle = axis_angle.norm(2, -1)
                axis = torch.nn.functional.normalize(axis_angle, dim=-1)
                angle_scaled = angle * step_size
                axis_angle_scaled = angle_scaled.reshape(-1, 1).repeat((1, 3)) * axis
                rot_model_output['rot_mat'] = axis_angle_to_matrix(axis_angle_scaled)

                if add_per_iter_noise and per_iter_noise_kwargs is not None:
                    if ii > (n_iters * 0.8):
                        aa_std = 0.0
                    else:
                        aa_std = np.deg2rad(aa_noise_angle) * np.exp(-1.0 * aa_noise_rate * (ii / n_iters))
                    aa_noise = torch.randn((sm_bs_iter, 3)).float().cuda() * aa_std
                    rot_mat_noise = axis_angle_to_matrix(aa_noise)
                    rot_model_output['rot_mat'] = torch.bmm(rot_mat_noise, rot_model_output['rot_mat'])

                child_pcd_final_pred = torch.bmm(
                    rot_model_output['rot_mat'],
                    small_policy_mi['child_start_pcd'].transpose(1, 2)
                ).transpose(2, 1)
                child_pcd_rot = child_pcd_final_pred.detach()
                small_policy_mi['child_start_pcd'] = child_pcd_rot

                trans_model_output_raw = pose_refine_model(small_policy_mi)
                trans_idx = torch.zeros(trans_model_output_raw['trans'].shape[0]).long().cuda()

                model_output = {}
                model_output['trans'] = torch.gather(
                    trans_model_output_raw['trans'], dim=1,
                    index=trans_idx[:, None, None].repeat(1, 1, 3)
                ).reshape(-1, 3)

                if add_per_iter_noise and per_iter_noise_kwargs is not None:
                    if ii > (n_iters * 0.8):
                        trans_std = 0.0
                    else:
                        trans_std = trans_noise_dist * np.exp(-1.0 * trans_noise_rate * (ii / n_iters))
                    trans_noise = torch.randn((sm_bs_iter, 3)).float().cuda() * trans_std
                    model_output['trans'] = model_output['trans'] + trans_noise

                trans_queries_iter = model_output['trans'] * step_size
                trans_mean = small_child_pcd_mean

                refine_policy_mi['child_start_pcd'][idx:idx + sm_bs] = child_pcd_rot
                refine_policy_mi['child_start_pcd_mean'][idx:idx + sm_bs] = trans_mean + trans_queries_iter

                trans_queries_final[idx:idx + sm_bs] = trans_queries_final[idx:idx + sm_bs] + trans_queries_iter
                rot_mat_queries_final[idx:idx + sm_bs] = torch.bmm(
                    rot_model_output['rot_mat'], rot_mat_queries_final[idx:idx + sm_bs])

                idx += sm_bs

            if (ii + 1) % 10 == 0 or ii == n_iters - 1:
                _log(f"  Denoising step {ii + 1}/{n_iters}")

    ###############################################################
    # Success scoring (no_sc_score=True)
    success_out_all = torch.ones((refine_policy_mi['child_start_pcd'].shape[0])).float().cuda()
    success_top_val, _ = torch.topk(success_out_all, k=1)
    success_topk_idx = torch.where(success_out_all > 0.9 * success_top_val)[0]
    success_kval = success_topk_idx.shape[0]

    child_pcd_cent_topk = refine_policy_mi['child_start_pcd'][success_topk_idx]
    mean_topk = refine_policy_mi['child_start_pcd_mean'][success_topk_idx]
    child_pcd_final_topk = child_pcd_cent_topk + mean_topk[:, None, :].repeat((1, N_crop, 1))

    voxel_topk = voxel_idx_final[success_topk_idx].squeeze()
    out_voxel_trans = world_pts_t[voxel_topk].reshape(-1, 3)
    out_rot_init = rand_mat_init.reshape(-1, 4, 4)[voxel_topk].reshape(-1, 4, 4)
    out_rot = rot_mat_queries_final[success_topk_idx].reshape(-1, 3, 3)
    out_trans = trans_queries_final[success_topk_idx].reshape(-1, 3)
    out_trans_full = out_voxel_trans + out_trans

    ###############################################################
    # 최종 transform 계산
    child_pcd_ds_np = child_pcd_ds.reshape(-1, 3).detach().cpu().numpy()
    child_pcd_cent = child_pcd_ds_np - np.mean(child_pcd_ds_np, axis=0)

    tmat_full_list = []
    for ii in range(success_kval):
        tmat = np.eye(4)
        tmat[:-1, -1] = out_trans_full[ii].detach().cpu().numpy().squeeze()
        tmat[:-1, :-1] = out_rot[ii].detach().cpu().numpy().squeeze()
        tmat_init = out_rot_init[ii].detach().cpu().numpy().squeeze()
        tmat_full = np.matmul(tmat, tmat_init)

        final_pcd_ii = child_pcd_final_topk[ii].detach().cpu().numpy().squeeze()
        trans_child_pcd_ii = util.transform_pcd(child_pcd_cent, tmat_full)
        delta_mean = np.mean(final_pcd_ii, axis=0) - np.mean(trans_child_pcd_ii, axis=0)
        tmat_full[:-1, -1] += delta_mean

        tmat_full_list.append(tmat_full)

    tf_cent = np.eye(4)
    tf_cent[:-1, -1] = -1.0 * np.mean(child_pcd_ds_np, axis=0)

    all_tfs = [np.matmul(t, tf_cent) for t in tmat_full_list]
    _log(f"Generated {len(all_tfs)} candidate placements (before filtering)")
    for i, tf in enumerate(all_tfs):
        _log(f"  Candidate {i}: [{tf[0,3]:.3f}, {tf[1,3]:.3f}, {tf[2,3]:.3f}]")

    return all_tfs


def filter_unstable_poses(
    all_tfs: list,
    child_pcd: np.ndarray,
    parent_pcd: np.ndarray,
    upright_thresh_deg: float = 60.0,
    logger=None,
) -> list:
    def _log(msg):
        if logger:
            logger.info(msg)

    if not all_tfs:
        return all_tfs

    child_cent = child_pcd - child_pcd.mean(0)
    parent_z_mean = parent_pcd[:, 2].mean()
    parent_z_min = parent_pcd[:, 2].min()

    filtered = []
    for i, tf in enumerate(all_tfs):
        z_axis_local = np.array([0, 0, 1.0])
        z_axis_world = tf[:3, :3] @ z_axis_local
        cos_angle = abs(z_axis_world[2])
        angle_deg = np.degrees(np.arccos(np.clip(cos_angle, 0, 1)))

        if angle_deg > upright_thresh_deg:
            _log(f"  Filter candidate {i}: z-tilt={angle_deg:.1f} > {upright_thresh_deg}")
            continue

        transformed = (tf[:3, :3] @ child_cent.T).T + tf[:3, 3]
        child_z_min = transformed[:, 2].min()
        penetration = parent_z_min - child_z_min

        child_height = transformed[:, 2].max() - child_z_min
        if penetration > child_height * 0.5:
            _log(f"  Filter candidate {i}: penetration={penetration:.3f} > {child_height*0.5:.3f}")
            continue

        filtered.append(tf)

    if not filtered:
        _log(f"  All candidates filtered! Returning original {len(all_tfs)} candidates.")
        return all_tfs

    _log(f"  Filtered: {len(all_tfs)} -> {len(filtered)} candidates")
    return filtered


def align_poses_to_surface(
    all_tfs: list,
    child_pcd: np.ndarray,
    parent_pcd: np.ndarray,
    logger=None,
) -> list:
    def _log(msg):
        if logger:
            logger.info(msg)

    if not all_tfs or len(parent_pcd) < 3:
        return all_tfs

    child_cent = child_pcd - child_pcd.mean(0)

    centroid = parent_pcd.mean(axis=0)
    cov = np.cov((parent_pcd - centroid).T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    surface_normal = eigenvectors[:, 0]

    if surface_normal[2] < 0:
        surface_normal = -surface_normal

    parent_z_sorted = np.sort(parent_pcd[:, 2])
    surface_z = np.mean(parent_z_sorted[-len(parent_z_sorted)//4:])

    _log(f"  Surface normal: [{surface_normal[0]:.3f}, {surface_normal[1]:.3f}, {surface_normal[2]:.3f}], surface_z: {surface_z:.3f}")

    aligned = []
    for i, tf in enumerate(all_tfs):
        R_orig = tf[:3, :3]
        obj_z = R_orig[:, 2]

        v = np.cross(obj_z, surface_normal)
        c = np.dot(obj_z, surface_normal)

        if np.linalg.norm(v) < 1e-6:
            if c < 0:
                R_correction = np.diag([1.0, -1.0, -1.0])
            else:
                R_correction = np.eye(3)
        else:
            vx = np.array([
                [0, -v[2], v[1]],
                [v[2], 0, -v[0]],
                [-v[1], v[0], 0]
            ])
            R_correction = np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))

        R_new = R_correction @ R_orig
        tf_new = tf.copy()
        tf_new[:3, :3] = R_new

        transformed = (R_new @ child_cent.T).T + tf_new[:3, 3]
        child_z_min = transformed[:, 2].min()
        z_offset = surface_z - child_z_min
        tf_new[2, 3] += z_offset

        aligned.append(tf_new)

    _log(f"  Aligned {len(aligned)} poses to surface normal + z-height corrected")
    return aligned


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


def pose_to_matrix(pose: Pose) -> np.ndarray:
    T = tra.quaternion_matrix([
        pose.orientation.w, pose.orientation.x,
        pose.orientation.y, pose.orientation.z])
    T[0, 3] = pose.position.x
    T[1, 3] = pose.position.y
    T[2, 3] = pose.position.z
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


def numpy_to_pc2(points: np.ndarray, frame_id: str, stamp) -> PointCloud2:
    from sensor_msgs.msg import PointField
    msg = PointCloud2()
    msg.header.frame_id = frame_id
    msg.header.stamp = stamp
    msg.height = 1
    msg.width = len(points)
    msg.fields = [
        PointField(name='x', offset=0,  datatype=PointField.FLOAT32, count=1),
        PointField(name='y', offset=4,  datatype=PointField.FLOAT32, count=1),
        PointField(name='z', offset=8,  datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 12 * len(points)
    msg.data = points.astype(np.float32).tobytes()
    msg.is_dense = True
    return msg


def fps_downsample_np(points: np.ndarray, n: int) -> np.ndarray:
    if len(points) <= n:
        return points
    selected = np.zeros(n, dtype=np.int64)
    dist = np.full(len(points), np.inf)
    selected[0] = np.random.randint(len(points))
    for i in range(1, n):
        d = np.linalg.norm(points - points[selected[i - 1]], axis=1)
        dist = np.minimum(dist, d)
        selected[i] = np.argmax(dist)
    return points[selected]


# ============================================================================
# ROS2 Node
# ============================================================================
class AnyPlaceInferenceNode(Node):
    def __init__(self):
        super().__init__('anyplace_inference_node')

        # ── Parameters ──
        self.declare_parameter('ckpt_path',
            '/home/ubuntu/anyplace/anyplace_ckpts/anyplace_multitask/model.pth')
        self.declare_parameter('device', 'cuda')

        self.declare_parameter('child_pcd_topic', '/detection/object_pcd')
        self.declare_parameter('depth_topic',
            '/camera/camera_head/aligned_depth_to_color/image_raw')
        self.declare_parameter('camera_info_topic',
            '/camera/camera_head/color/camera_info')
        self.declare_parameter('default_molmo_prompt',
            'Point to an empty and nearest spot to place on the table.')
        self.declare_parameter('robot_base_frame', 'link_torso_5')
        self.declare_parameter('left_ee_frame', 'ee_left')
        self.declare_parameter('right_ee_frame', 'ee_right')

        self.declare_parameter('crop_radius', 0.20)
        self.declare_parameter('n_parent_pts', 2048)
        self.declare_parameter('n_child_pts', 1024)

        self.declare_parameter('n_refine_iters', 50)
        self.declare_parameter('init_k_val', 20)
        self.declare_parameter('timestep_emb_decay_factor', 20)
        self.declare_parameter('add_noise', True)
        self.declare_parameter('noise_rot_deg', 20.0)
        self.declare_parameter('noise_rot_rate', 6.5)
        self.declare_parameter('noise_trans_dist', 0.03)
        self.declare_parameter('noise_trans_rate', 5.5)
        self.declare_parameter('seed', 0)
        self.declare_parameter('init_orig_ori', True)
        self.declare_parameter('upright_thresh_deg', 60.0)
        self.declare_parameter('apply_surface_alignment', True)

        # read params
        ckpt_path = self.get_parameter('ckpt_path').value
        self.device = self.get_parameter('device').value
        child_topic = self.get_parameter('child_pcd_topic').value
        depth_topic = self.get_parameter('depth_topic').value
        info_topic = self.get_parameter('camera_info_topic').value
        self.default_molmo_prompt = self.get_parameter('default_molmo_prompt').value
        self.robot_base_frame = self.get_parameter('robot_base_frame').value
        self.left_ee_frame = self.get_parameter('left_ee_frame').value
        self.right_ee_frame = self.get_parameter('right_ee_frame').value

        self.crop_radius = self.get_parameter('crop_radius').value
        self.n_parent_pts = self.get_parameter('n_parent_pts').value
        self.n_child_pts = self.get_parameter('n_child_pts').value

        self.n_refine_iters = self.get_parameter('n_refine_iters').value
        self.init_k_val = self.get_parameter('init_k_val').value
        self.timestep_emb_decay_factor = self.get_parameter('timestep_emb_decay_factor').value
        self.add_noise = self.get_parameter('add_noise').value
        self.noise_rot_deg = self.get_parameter('noise_rot_deg').value
        self.noise_rot_rate = self.get_parameter('noise_rot_rate').value
        self.noise_trans_dist = self.get_parameter('noise_trans_dist').value
        self.noise_trans_rate = self.get_parameter('noise_trans_rate').value
        self.seed = self.get_parameter('seed').value
        self.init_orig_ori = self.get_parameter('init_orig_ori').value
        self.upright_thresh_deg = self.get_parameter('upright_thresh_deg').value
        self.apply_surface_alignment = self.get_parameter('apply_surface_alignment').value

        # ── State ──
        self.child_pcd = None
        self.child_frame = None
        self.latest_depth = None
        self.camera_K = None
        self.camera_frame = None
        self.model = None
        self._lock = threading.Lock()
        self.bridge = CvBridge()

        # grasp pose 캐시
        self.grasp_pose_left = None
        self.grasp_pose_right = None

        # ── Arm별 데이터 (양손 독립 관리) ──
        self.arm_data = {
            'left': {
                'child_pcd': None,      
                'child_frame': None,
                'T_ee2obj': None,       
                'grasp_yaw': None,      # [수정] 파지 당시의 손목 Yaw 저장용
            },
            'right': {
                'child_pcd': None,
                'child_frame': None,
                'T_ee2obj': None,
                'grasp_yaw': None,      # [수정] 파지 당시의 손목 Yaw 저장용
            },
        }

        # ── TF ──
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # ── Seed ──
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        import random
        random.seed(self.seed)

        # ── Load model ──
        self.get_logger().info(f"Loading AnyPlace model: {ckpt_path}")
        self.model, self.train_args = load_model(ckpt_path, self.device)
        self.get_logger().info("AnyPlace model loaded.")

        # ── Callback group ──
        self.cb_group = ReentrantCallbackGroup()

        # ── Subscriptions ──
        self.create_subscription(
            PointCloud2, child_topic, self._child_pcd_cb, 10,
            callback_group=self.cb_group)
        self.create_subscription(
            Image, depth_topic, self._depth_cb, 10,
            callback_group=self.cb_group)
        self.create_subscription(
            CameraInfo, info_topic, self._camera_info_cb, 10,
            callback_group=self.cb_group)

        grasp_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1)
        self.create_subscription(
            PoseArray, '/grasp_poses', self._grasp_poses_cb, grasp_qos,
            callback_group=self.cb_group)

        # ── Molmo service client ──
        self.molmo_cli = self.create_client(
            MolmoQuery, '/manipulation/molmo/query',
            callback_group=self.cb_group)

        # ── Reachability set_arm service client ──
        self.reachability_set_arm_cli = self.create_client(
            AnyplaceObj, '/reachability/set_arm',
            callback_group=self.cb_group)

        # ── Publishers ──
        self.place_pub = self.create_publisher(PoseStamped, '/anyplace/place_pose', 10)
        self.ee_goal_pub = self.create_publisher(PoseStamped, '/anyplace/ee_goal_pose', 10)

        self.viz_parent_pub = self.create_publisher(
            PointCloud2, '/anyplace/viz/parent_pcd', 10)
        self.viz_child_pub = self.create_publisher(
            PointCloud2, '/anyplace/viz/child_pcd', 10)
        self.viz_result_pub = self.create_publisher(
            PointCloud2, '/anyplace/viz/result_pcd', 10)
        self.viz_candidates_pub = self.create_publisher(
            PointCloud2, '/anyplace/viz/candidates_pcd', 10)
        self.candidates_pose_pub = self.create_publisher(
            PoseArray, '/anyplace/candidate_poses', 10)

        # ── Services ──
        self.create_service(
            AnyplaceObj, '/anyplace/snapshot', self._snapshot_callback,
            callback_group=self.cb_group)
        self.create_service(
            AnyplaceGrasp, '/anyplace/capture_grasp', self._capture_grasp_callback,
            callback_group=self.cb_group)
        self.create_service(
            AnyplaceInfer, '/anyplace/infer', self._infer_callback,
            callback_group=self.cb_group)

        self.get_logger().info("AnyPlaceInferenceNode v3 ready.")

    # ── Topic Callbacks ──
    def _depth_cb(self, msg: Image):
        try:
            self.latest_depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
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

    def _child_pcd_cb(self, msg: PointCloud2):
        try:
            pc = pc2_to_numpy(msg)
            with self._lock:
                self.child_pcd = pc
                self.child_frame = msg.header.frame_id
        except Exception as e:
            self.get_logger().error(f"Child PCD error: {e}")

    def _grasp_poses_cb(self, msg: PoseArray):
        if len(msg.poses) >= 1:
            self.grasp_pose_left = msg.poses[0]
        if len(msg.poses) >= 2:
            self.grasp_pose_right = msg.poses[1]

    # ── Reachability ──
    def _set_reachability_arm(self, arm_id: str) -> bool:
        """reachability map 노드에 단일 arm 모드 설정"""
        if not self.reachability_set_arm_cli.wait_for_service(timeout_sec=2.0):
            self.get_logger().warn("Reachability set_arm service not available; skipping")
            return False
        req = AnyplaceObj.Request()
        req.arm_id = arm_id
        future = self.reachability_set_arm_cli.call_async(req)
        t0 = time.time()
        while not future.done():
            if time.time() - t0 > 3.0:
                self.get_logger().warn("Reachability set_arm timeout")
                return False
            time.sleep(0.05)
        res = future.result()
        if res is None or not res.success:
            self.get_logger().warn(f"Reachability set_arm failed: {res.message if res else 'no response'}")
            return False
        # Molmo가 새 overlay 이미지를 받을 시간 확보 (한두 프레임)
        time.sleep(0.3)
        return True

    # ── Molmo ──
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

    # ── Depth utils ──
    def _pixel_to_cam(self, u: int, v: int) -> np.ndarray:
        depth = self.latest_depth
        if depth is None or self.camera_K is None:
            return None
        h, w = depth.shape[:2]
        if u < 0 or u >= w or v < 0 or v >= h:
            return None
        z = float(depth[v, u]) / 1000.0
        if z < 0.05 or z > 3.0:
            return None
        fx, fy = self.camera_K[0, 0], self.camera_K[1, 1]
        cx, cy = self.camera_K[0, 2], self.camera_K[1, 2]
        return np.array([(u - cx) * z / fx,
                         (v - cy) * z / fy,
                         z], dtype=np.float64)

    def _extract_parent_pcd(self, center_cam: np.ndarray) -> np.ndarray:
        depth = self.latest_depth.astype(np.float32)
        h, w = depth.shape[:2]
        fx, fy = self.camera_K[0, 0], self.camera_K[1, 1]
        cx, cy = self.camera_K[0, 2], self.camera_K[1, 2]

        us = np.arange(w, dtype=np.float32)
        vs = np.arange(h, dtype=np.float32)
        uu, vv = np.meshgrid(us, vs)

        z = depth / 1000.0
        x = (uu - cx) * z / fx
        y = (vv - cy) * z / fy

        pts = np.stack([x, y, z], axis=-1).reshape(-1, 3)
        valid = (pts[:, 2] > 0.1) & (pts[:, 2] < 3.0)
        pts = pts[valid]

        if len(pts) == 0:
            return None

        dist = np.linalg.norm(pts - center_cam, axis=1)
        pts = pts[dist < self.crop_radius]
        return pts.astype(np.float32) if len(pts) > 0 else None

    # ── TF utils ──
    def _get_T_cam2base(self):
        if self.camera_frame is None:
            return None
        try:
            ts = self.tf_buffer.lookup_transform(
                self.robot_base_frame, self.camera_frame, rclpy.time.Time())
            t = ts.transform.translation
            q = ts.transform.rotation
            T = tra.quaternion_matrix([q.w, q.x, q.y, q.z])
            T[0, 3] = t.x
            T[1, 3] = t.y
            T[2, 3] = t.z
            return T
        except Exception as e:
            self.get_logger().warn(f"TF lookup failed: {e}")
            return None

    def _get_ee_pose(self, ee_frame: str) -> np.ndarray:
        try:
            ts = self.tf_buffer.lookup_transform(
                self.robot_base_frame, ee_frame, rclpy.time.Time())
            t = ts.transform.translation
            q = ts.transform.rotation
            T = tra.quaternion_matrix([q.w, q.x, q.y, q.z])
            T[0, 3] = t.x
            T[1, 3] = t.y
            T[2, 3] = t.z
            return T
        except Exception as e:
            self.get_logger().warn(f"TF lookup for {ee_frame} failed: {e}")
            return None

    # ====================================================================
    # Service 1: /anyplace/snapshot
    # ====================================================================
    def _snapshot_callback(self, request, response):
        arm_id = request.arm_id.lower()
        if arm_id not in ('left', 'right'):
            response.success = False
            response.message = f"Invalid arm_id: '{request.arm_id}'."
            return response

        with self._lock:
            child_pcd = self.child_pcd
            child_frame = self.child_frame

        if child_pcd is None or len(child_pcd) < 10:
            response.success = False
            response.message = "No child PCD available."
            return response

        self.arm_data[arm_id]['child_pcd'] = child_pcd.copy()
        self.arm_data[arm_id]['child_frame'] = child_frame
        self.arm_data[arm_id]['T_ee2obj'] = None
        self.arm_data[arm_id]['grasp_yaw'] = None

        response.success = True
        response.message = f"Snapshot saved for [{arm_id}]"
        return response

    # ====================================================================
    # Service 2: /anyplace/capture_grasp
    # ====================================================================
    def _capture_grasp_callback(self, request, response):
        arm_id = request.arm_id.lower()
        ee_frame = request.ee_frame

        if arm_id not in ('left', 'right'):
            response.success = False
            return response

        if self.arm_data[arm_id]['child_pcd'] is None:
            response.success = False
            return response

        grasp_pose = self.grasp_pose_left if arm_id == 'left' else self.grasp_pose_right
        if grasp_pose is not None:
            T_ee = pose_to_matrix(grasp_pose)
        else:
            if not ee_frame:
                ee_frame = self.left_ee_frame if arm_id == 'left' else self.right_ee_frame
            T_ee = self._get_ee_pose(ee_frame)
            if T_ee is None:
                response.success = False
                return response

        child_pcd = self.arm_data[arm_id]['child_pcd']
        child_frame = self.arm_data[arm_id]['child_frame']
        centroid_local = child_pcd.mean(axis=0)

        try:
            ts = self.tf_buffer.lookup_transform(
                self.robot_base_frame, child_frame, rclpy.time.Time())
            t = ts.transform.translation
            q = ts.transform.rotation
            T_child2base = tra.quaternion_matrix([q.w, q.x, q.y, q.z])
            T_child2base[0, 3] = t.x
            T_child2base[1, 3] = t.y
            T_child2base[2, 3] = t.z
        except Exception as e:
            response.success = False
            return response

        centroid_base = (T_child2base[:3, :3] @ centroid_local) + T_child2base[:3, 3]

        T_obj = np.eye(4)
        T_obj[:3, 3] = centroid_base

        T_ee2obj = np.linalg.inv(T_ee) @ T_obj
        self.arm_data[arm_id]['T_ee2obj'] = T_ee2obj

        # ================= [수정] 파지 당시의 Yaw 저장 =================
        _, _, grasp_yaw = tra.euler_from_matrix(T_ee, axes='sxyz')
        self.arm_data[arm_id]['grasp_yaw'] = grasp_yaw
        # ===============================================================

        response.success = True
        return response

    # ====================================================================
    # Service 3: /anyplace/infer
    # ====================================================================
    def _infer_callback(self, request, response):
        arm_id = request.arm_id.lower()
        prompt = request.prompt.strip() if request.prompt.strip() else self.default_molmo_prompt

        if arm_id not in ('left', 'right'):
            response.success = False
            return response

        if self.model is None or self.latest_depth is None or self.camera_K is None:
            response.success = False
            return response

        child_pcd = self.arm_data[arm_id]['child_pcd']
        child_frame = self.arm_data[arm_id]['child_frame']
        T_ee2obj = self.arm_data[arm_id]['T_ee2obj']

        if child_pcd is None:
            response.success = False
            return response

        # 0. Reachability map을 해당 arm 단일 모드로 설정 (Molmo 입력 이미지 갱신)
        self._set_reachability_arm(arm_id)

        # 1. Molmo query
        pixel_u, pixel_v, ok, msg = self._query_molmo(prompt)
        if not ok:
            response.success = False
            return response

        # 2. Extract parent PCD
        center_cam = self._pixel_to_cam(pixel_u, pixel_v)
        if center_cam is None:
            response.success = False
            return response

        parent_pcd = self._extract_parent_pcd(center_cam)
        if parent_pcd is None or len(parent_pcd) < 50:
            response.success = False
            return response

        parent_pcd = fps_downsample_np(parent_pcd, self.n_parent_pts)
        child_pcd_centered = (child_pcd - child_pcd.mean(0)).astype(np.float32)

        # 3. Inference
        per_iter_noise_kwargs = None
        if self.add_noise:
            per_iter_noise_kwargs = {
                'rot': {'angle_deg': self.noise_rot_deg, 'rate': self.noise_rot_rate},
                'trans': {'trans_dist': self.noise_trans_dist, 'rate': self.noise_trans_rate},
            }

        try:
            all_tfs_cam = multistep_regression_scene_ros(
                parent_pcd, child_pcd_centered,
                self.model,
                n_iters=self.n_refine_iters,
                init_k_val=self.init_k_val,
                timestep_emb_decay_factor=self.timestep_emb_decay_factor,
                add_per_iter_noise=self.add_noise,
                per_iter_noise_kwargs=per_iter_noise_kwargs,
                init_orig_ori=self.init_orig_ori,
                logger=self.get_logger(),
            )

            T_cam2base = self._get_T_cam2base()
            if T_cam2base is not None:
                all_tfs = [T_cam2base @ t for t in all_tfs_cam]
                parent_pcd_base = (T_cam2base[:3, :3] @ parent_pcd.T).T + T_cam2base[:3, 3]
                frame_id = self.robot_base_frame
            else:
                all_tfs = all_tfs_cam
                parent_pcd_base = parent_pcd
                frame_id = self.camera_frame or 'camera_frame'

            if self.apply_surface_alignment:
                all_tfs = filter_unstable_poses(
                    all_tfs, child_pcd_centered, parent_pcd_base,
                    upright_thresh_deg=self.upright_thresh_deg, logger=self.get_logger()
                )
                all_tfs = align_poses_to_surface(
                    all_tfs, child_pcd_centered, parent_pcd_base, logger=self.get_logger()
                )

            if T_cam2base is not None:
                T_base2cam = np.linalg.inv(T_cam2base)
                all_tfs_cam = [T_base2cam @ t for t in all_tfs]

            stamp = self.get_clock().now().to_msg()

            # Place pose
            T_place = all_tfs[0]
            ps = PoseStamped()
            ps.header.stamp = stamp
            ps.header.frame_id = frame_id
            ps.pose = matrix_to_pose(T_place)
            self.place_pub.publish(ps)

            # EE Goal pose
            ee_goal_ps = PoseStamped()
            ee_goal_ps.header.stamp = stamp
            ee_goal_ps.header.frame_id = frame_id

            if T_ee2obj is not None:
                T_ee_goal = T_place @ np.linalg.inv(T_ee2obj)

                # ================= [수정] Yaw 1차 조정 로직 =================
                grasp_yaw = self.arm_data[arm_id]['grasp_yaw']
                if grasp_yaw is not None:
                    roll, pitch, _ = tra.euler_from_matrix(T_ee_goal, axes='sxyz')
                    T_ee_goal_adjusted = tra.euler_matrix(roll, pitch, grasp_yaw, axes='sxyz')
                    T_ee_goal_adjusted[:3, 3] = T_ee_goal[:3, 3]
                    T_ee_goal = T_ee_goal_adjusted
                    self.get_logger().info(f"  Adjusted EE Goal Yaw to original grasp yaw: {np.degrees(grasp_yaw):.1f} deg")
                # ============================================================

                ee_goal_ps.pose = matrix_to_pose(T_ee_goal)
            else:
                ee_goal_ps.pose = matrix_to_pose(T_place)

            self.ee_goal_pub.publish(ee_goal_ps)

            response.place_pose = ps
            response.ee_goal_pose = ee_goal_ps
            response.success = True

            # Visualization
            pa = PoseArray()
            pa.header.stamp = stamp
            pa.header.frame_id = frame_id
            for tf in all_tfs:
                pa.poses.append(matrix_to_pose(tf))
            self.candidates_pose_pub.publish(pa)

            cam_frame = self.camera_frame or 'camera_frame'
            child_cent = child_pcd - child_pcd.mean(0)

            self.viz_parent_pub.publish(numpy_to_pc2(parent_pcd, cam_frame, stamp))
            self.viz_child_pub.publish(numpy_to_pc2(child_pcd, child_frame or cam_frame, stamp))

            result_pcd = (all_tfs_cam[0][:3, :3] @ child_cent.T).T + all_tfs_cam[0][:3, 3]
            self.viz_result_pub.publish(numpy_to_pc2(result_pcd.astype(np.float32), cam_frame, stamp))

            all_candidate_pts = []
            for tf_cam in all_tfs_cam:
                cand_pcd = (tf_cam[:3, :3] @ child_cent.T).T + tf_cam[:3, 3]
                all_candidate_pts.append(cand_pcd)
            all_candidate_pts = np.concatenate(all_candidate_pts, axis=0).astype(np.float32)
            self.viz_candidates_pub.publish(numpy_to_pc2(all_candidate_pts, cam_frame, stamp))

        except Exception as e:
            response.success = False

        return response


# ============================================================================
def main(args=None):
    rclpy.init(args=args)
    from rclpy.executors import MultiThreadedExecutor
    node = AnyPlaceInferenceNode()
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