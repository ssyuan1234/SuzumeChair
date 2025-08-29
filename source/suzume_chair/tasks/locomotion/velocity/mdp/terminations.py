import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply


def fallen_over(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), angle_threshold: float = 1.0):
    """Terminate if robot tilts more than `angle_threshold` radians away from upright."""
    base_quat = env.scene[asset_cfg.name].data.root_quat_w  # [num_envs, 4]
    num_envs = base_quat.shape[0]

    # Broadcast world-up vector [0,0,1] to all envs
    up_vec = torch.tensor([0.0, 0.0, 1.0], device=env.device, dtype=base_quat.dtype).repeat(num_envs, 1)

    base_up = quat_apply(base_quat, up_vec)  # [num_envs, 3]
    cos_angle = base_up[:, 2]  # dot with world up

    return cos_angle < torch.cos(
        torch.tensor(angle_threshold, device=env.device, dtype=cos_angle.dtype)
    )

