"""
AnyPlace Pose Prediction Model
Standalone implementation for inference
"""
import torch
import torch.nn as nn
import numpy as np

from .nsm_transformer import Transformer


class AttrDict(dict):
    """Dictionary that allows attribute-style access."""
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(f"AttrDict has no key '{key}'")
    
    def __setattr__(self, key, value):
        self[key] = value


def maxpool(x, dim=-1, keepdim=False):
    out, _ = x.max(dim=dim, keepdim=keepdim)
    return out


def meanpool(x, dim=-1, keepdim=False):
    out = x.mean(dim=dim, keepdim=keepdim)
    return out


class SinusoidalPosEmb:
    """Sinusoidal positional embedding for timestep conditioning."""
    def __init__(self, dim, max_pos=None):
        super().__init__()
        self.dim = dim
        self.max_pos = max_pos

    def __call__(self, x):
        device = x.device
        if self.max_pos is not None:
            x = torch.clip(x, 0, self.max_pos)
        
        half_dim = self.dim // 2
        emb = np.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


def matrix_to_quaternion(matrix):
    """Convert rotation matrix to quaternion."""
    if matrix.dim() == 3:
        batch_dim = matrix.shape[0]
        quaternion = torch.zeros((batch_dim, 4), device=matrix.device, dtype=matrix.dtype)
        
        trace = matrix[:, 0, 0] + matrix[:, 1, 1] + matrix[:, 2, 2]
        
        # Using diagonal method
        s = torch.sqrt(torch.clamp(trace + 1.0, min=1e-10)) * 2
        quaternion[:, 0] = 0.25 * s
        quaternion[:, 1] = (matrix[:, 2, 1] - matrix[:, 1, 2]) / s
        quaternion[:, 2] = (matrix[:, 0, 2] - matrix[:, 2, 0]) / s
        quaternion[:, 3] = (matrix[:, 1, 0] - matrix[:, 0, 1]) / s
        
        return quaternion
    elif matrix.dim() == 4:
        # Batched with multiple queries
        B, N = matrix.shape[0], matrix.shape[1]
        quaternion = torch.zeros((B, N, 4), device=matrix.device, dtype=matrix.dtype)
        
        trace = matrix[:, :, 0, 0] + matrix[:, :, 1, 1] + matrix[:, :, 2, 2]
        s = torch.sqrt(torch.clamp(trace + 1.0, min=1e-10)) * 2
        quaternion[:, :, 0] = 0.25 * s
        quaternion[:, :, 1] = (matrix[:, :, 2, 1] - matrix[:, :, 1, 2]) / s
        quaternion[:, :, 2] = (matrix[:, :, 0, 2] - matrix[:, :, 2, 0]) / s
        quaternion[:, :, 3] = (matrix[:, :, 1, 0] - matrix[:, :, 0, 1]) / s
        
        return quaternion
    else:
        raise ValueError(f"Unsupported matrix dimensions: {matrix.dim()}")


def simple_fps_downsample(xyz, num_points):
    """
    Simple Farthest Point Sampling without torch_cluster dependency.
    Args:
        xyz: B x N x 3 point cloud
        num_points: number of points to sample
    Returns:
        sampled points: B x num_points x 3
        indices: B x num_points
    """
    B, N, _ = xyz.shape
    device = xyz.device
    
    if num_points >= N:
        # Return all points if we need more than available
        indices = torch.arange(N, device=device).unsqueeze(0).expand(B, -1)
        return xyz, indices
    
    # Random permutation based sampling (faster alternative to FPS)
    indices = torch.stack([torch.randperm(N, device=device)[:num_points] for _ in range(B)])
    
    # Gather points
    sampled = torch.gather(xyz, 1, indices.unsqueeze(-1).expand(-1, -1, 3))
    
    return sampled, indices


class NSMTransformerSingleTransformationRegression(nn.Module):
    """
    AnyPlace pose prediction model.
    Predicts 6DoF pose (translation + rotation) from point cloud pairs.
    """
    def __init__(self, 
                 feat_dim: int = 3,
                 in_dim: int = 3,
                 hidden_dim: int = 256,
                 n_heads: int = 1,
                 drop_p: float = 0.0,
                 n_blocks: int = 4,
                 n_pts: int = 1024,
                 pn_pts: int = None,
                 cn_pts: int = None,
                 n_queries: int = 1,
                 pooling: str = 'max',
                 predict_offset: bool = False,
                 bidir: bool = False,
                 use_timestep_emb: bool = True,
                 max_timestep: int = 5,
                 timestep_pool_method: str = 'meanpool'):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.in_dim = hidden_dim
        self.n_pts = n_pts
        self.pn_pts = pn_pts if pn_pts is not None else n_pts
        self.cn_pts = cn_pts if cn_pts is not None else n_pts
        
        # Input projections
        self.pcd_emb = nn.Linear(3, int(self.in_dim / 2))
        self.des_emb = nn.Linear(feat_dim, int(self.in_dim / 2))
        
        # One-hot for object A/B identity
        self.register_buffer('onehot_a', torch.Tensor([[[1, 0]]]).float())
        self.register_buffer('onehot_b', torch.Tensor([[[0, 1]]]).float())
        
        # Transformer config
        cfg = AttrDict()
        cfg.model = AttrDict()
        cfg.model.num_heads = n_heads
        cfg.model.num_blocks = n_blocks
        cfg.model.pc_feat_dim = self.in_dim + 2  # +2 for one-hot
        cfg.model.transformer_feat_dim = hidden_dim
        
        self.transformer = Transformer(cfg)
        
        # Output heads
        self.predict_offset = predict_offset
        pooled_dim = hidden_dim + 2
        self._build_output_heads(pooled_dim, hidden_dim)
        
        # Pooling
        self.pool = meanpool if pooling == 'mean' else maxpool
        
        # Timestep embedding
        self.use_timestep_emb = use_timestep_emb
        self.pos_emb_max_timestep = max_timestep
        self.pos_emb = SinusoidalPosEmb(dim=self.hidden_dim + 2, max_pos=max_timestep)
        self.timestep_emb_proj = nn.Linear(hidden_dim + 2, hidden_dim + 2)
        
        # Pool with var method
        if timestep_pool_method == 'meanpool':
            self.pool_with_var = self._pool_with_var_meanpool
        else:
            self.pool_with_var = self._pool_with_var_concat
            if use_timestep_emb:
                self._build_output_heads(2 * (hidden_dim + 2), hidden_dim)

    def _build_output_heads(self, pooled_dim: int, hidden_dim: int):
        """Build output MLP heads for translation and rotation."""
        self.out_trans = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3)
        )
        self.out_vec1 = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3)
        )
        self.out_vec2 = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3)
        )
        
        if self.predict_offset:
            self.out_trans_offset = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 3)
            )

    def _pool_with_var_meanpool(self, pooled_h, new_var):
        return torch.mean(torch.stack([pooled_h, new_var], 1), 1)

    def _pool_with_var_concat(self, pooled_h, new_var):
        return torch.cat((pooled_h, new_var), dim=-1)

    def process_model_input(self, model_input: dict):
        """Process input point clouds and features."""
        ppcd_cent = model_input['parent_start_pcd']
        cpcd_cent = model_input['child_start_pcd']
        
        p2c_offset = model_input['parent_start_pcd_mean'] - model_input['child_start_pcd_mean']
        
        B = ppcd_cent.shape[0]
        Np = ppcd_cent.shape[1]
        Nc = cpcd_cent.shape[1]
        
        # Scale to approximate unit bounding box
        vn_parent_scaling = 1 / ((ppcd_cent.max(1)[0].max(-1)[0] - ppcd_cent.min(1)[0].min(-1)[0]) / 2.0)
        ppcd_cent = ppcd_cent * vn_parent_scaling[:, None, None].expand(-1, Np, 3)
        cpcd_cent_scaled = cpcd_cent * vn_parent_scaling[:, None, None].expand(-1, Nc, 3)
        
        # Add offset for relative positions
        cpcd = cpcd_cent_scaled - (p2c_offset[:, None, :].expand(-1, Nc, -1) * vn_parent_scaling[:, None, None].expand(-1, Nc, 3))
        ppcd = ppcd_cent
        
        # Feature-wise concatenation
        parent_pcd_emb = self.pcd_emb(ppcd)
        child_pcd_emb = self.pcd_emb(cpcd)
        parent_latent_emb = self.des_emb(ppcd_cent)
        child_latent_emb = self.des_emb(cpcd_cent_scaled)
        
        # Append one-hot
        des_full_parent = torch.cat([
            parent_pcd_emb, 
            parent_latent_emb, 
            self.onehot_a.expand(B, Np, -1)
        ], dim=-1)
        des_full_child = torch.cat([
            child_pcd_emb, 
            child_latent_emb, 
            self.onehot_b.expand(B, Nc, -1)
        ], dim=-1)
        
        return {'parent': des_full_parent, 'child': des_full_child}, {'parent': ppcd, 'child': cpcd}

    def process_model_output(self, pooled_h):
        """Process pooled features to output pose."""
        B = pooled_h.shape[0]
        
        out_trans = self.out_trans(pooled_h)
        out_vec1 = self.out_vec1(pooled_h)
        out_vec2 = self.out_vec2(pooled_h)
        
        # Gram-Schmidt orthogonalization
        if out_vec1.ndim == 3:
            vec1 = torch.nn.functional.normalize(out_vec1, dim=-1)
            vec2 = out_vec2 - (vec1 * out_vec2).sum(-1, keepdim=True) * vec1
            vec2 = torch.nn.functional.normalize(vec2, dim=-1)
            vec3 = torch.cross(vec1, vec2, dim=-1)
        else:
            vec1 = torch.nn.functional.normalize(out_vec1, dim=-1)
            vec2 = out_vec2 - (vec1 * out_vec2).sum(-1).view(B, -1) * vec1
            vec2 = torch.nn.functional.normalize(vec2, dim=-1)
            vec3 = torch.cross(vec1, vec2, dim=-1)
        
        out_rot_mat = torch.stack([vec1, vec2, vec3], dim=-1)
        out_quat = matrix_to_quaternion(out_rot_mat)
        
        return {
            'trans': out_trans,
            'quat': out_quat,
            'rot_mat': out_rot_mat,
            'unnorm_quat': out_quat
        }

    def forward(self, model_input: dict):
        """Forward pass for pose prediction."""
        # Process inputs
        des_dict, pcd_dict = self.process_model_input(model_input)
        ppcd, cpcd = pcd_dict['parent'], pcd_dict['child']
        des_parent, des_child = des_dict['parent'], des_dict['child']
        
        B = ppcd.shape[0]
        
        # Downsample
        ppcd_ds, perm1 = simple_fps_downsample(ppcd, self.pn_pts)
        cpcd_ds, perm2 = simple_fps_downsample(cpcd, self.cn_pts)
        
        # Gather descriptors
        des_parent_ds = torch.gather(
            des_parent, 1, 
            perm1.unsqueeze(-1).expand(-1, -1, des_parent.shape[-1])
        )
        des_child_ds = torch.gather(
            des_child, 1,
            perm2.unsqueeze(-1).expand(-1, -1, des_child.shape[-1])
        )
        
        # Add timestep embedding if needed
        if 'timestep_emb' in model_input and self.use_timestep_emb:
            timestep_emb = model_input['timestep_emb']
            des_child_ds = torch.cat([
                des_child_ds, 
                timestep_emb.reshape(B, 1, -1).expand(-1, des_child_ds.shape[1], -1)
            ], dim=1)
            # Fix dimensions to match
            des_child_ds = des_child_ds[:, :self.cn_pts, :]
        
        # Transformer forward
        per_point_h = self.transformer(
            des_child_ds.transpose(2, 1), 
            des_parent_ds.transpose(2, 1)
        ).transpose(2, 1)
        
        # Pool
        pooled_h = self.pool(per_point_h, dim=1, keepdim=True)
        
        # Add timestep embedding
        if 'timestep_emb' in model_input and self.use_timestep_emb:
            pooled_h = self.pool_with_var(
                pooled_h,
                self.timestep_emb_proj(model_input['timestep_emb']).reshape(B, 1, -1)
            )
        
        # Process output
        return self.process_model_output(pooled_h)


def build_model_from_checkpoint(checkpoint_path, device='cuda'):
    """
    Build model from checkpoint and load weights.
    
    Args:
        checkpoint_path: Path to the .pth checkpoint file
        device: Device to load model on
        
    Returns:
        Loaded model ready for inference
    """
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Extract model config from checkpoint args
    args = checkpoint.get('args', {})
    model_cfg = args.get('model', {})
    
    # Get model parameters
    refine_cfg = model_cfg.get('refine_pose', {})
    nsm_cfg = model_cfg.get('nsm_transformer', {})
    
    # Build model
    model = NSMTransformerSingleTransformationRegression(
        feat_dim=refine_cfg.get('feat_dim', 3),
        hidden_dim=nsm_cfg.get('hidden_dim', 256),
        n_heads=nsm_cfg.get('n_heads', 1),
        n_blocks=nsm_cfg.get('n_blocks', 4),
        n_pts=nsm_cfg.get('n_pts', 1024),
        pooling=nsm_cfg.get('pooling', 'max'),
        use_timestep_emb=refine_cfg.get('model_kwargs', {}).get('nsm_transformer', {}).get('use_timestep_emb', True),
        max_timestep=refine_cfg.get('model_kwargs', {}).get('nsm_transformer', {}).get('max_timestep', 5),
    )
    
    # Load state dict
    state_dict = checkpoint.get('refine_pose_model_state_dict', {})
    
    # Handle key mismatches
    model_state = model.state_dict()
    filtered_state = {}
    
    for key, value in state_dict.items():
        if key in model_state:
            if model_state[key].shape == value.shape:
                filtered_state[key] = value
            else:
                print(f"Shape mismatch for {key}: {value.shape} vs {model_state[key].shape}")
        else:
            print(f"Key not in model: {key}")
    
    # Load matching weights
    model.load_state_dict(filtered_state, strict=False)
    model.to(device)
    model.eval()
    
    print(f"✓ Model loaded with {len(filtered_state)}/{len(state_dict)} weights")
    
    return model
