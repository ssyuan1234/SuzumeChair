from isaaclab.envs import ManagerBasedRLEnvCfg

class VelocityCfg(ManagerBasedRLEnvCfg):
    def __init__(self):
        super().__init__()
        # TODO: customize: number of joints = 6, observation/action space, rewards
        self.num_actions = 6
