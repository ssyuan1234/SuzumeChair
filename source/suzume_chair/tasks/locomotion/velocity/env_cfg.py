from isaaclab.envs import ManagerBasedRLEnvCfg
from suzume_chair.tasks.locomotion.velocity.velocity_env_cfg import VelocityCfg

class ChairEnvCfg(ManagerBasedRLEnvCfg):
    def __init__(self):
        super().__init__()
        self.env = VelocityCfg()
