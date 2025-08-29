import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply


def alive_bonus(env):
    """One reward per env for being alive."""
    # Use any per-env tensor to get batch size; root_quat_w is safe
    n = env.scene["robot"].data.root_quat_w.shape[0]
    # Match dtype/device to sim tensors
    dtype = env.scene["robot"].data.root_quat_w.dtype
    return torch.ones(n, device=env.device, dtype=dtype)


def upright_bonus(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), up_vector=(0.0, 0.0, 1.0)):
    """Reward staying upright: dot(base_up, world_up) clipped at 0."""
    base_quat = env.scene[asset_cfg.name].data.root_quat_w            # [N, 4]
    n = base_quat.shape[0]
    up_vec = torch.tensor(up_vector, device=env.device, dtype=base_quat.dtype).repeat(n, 1)  # [N, 3]
    base_up = quat_apply(base_quat, up_vec)                           # [N, 3]
    return base_up[:, 2].clamp(min=0.0)                               # [N]


def energy_penalty(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Penalize torque usage (sum of squares per env)."""
    
    effort = env.scene[asset_cfg.name].data.applied_torque  # [N, dof]
    return -(effort ** 2).sum(dim=1)


