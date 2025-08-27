import gymnasium as gym
from . import env_cfg
from . import velocity_env_cfg
from .agents import rsl_rl_ppo_cfg



# Register your task here
gym.register(
    id="Velocity-SuzumeChair-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.ChairEnvCfg,
        "rsl_rl_cfg_entry_point": rsl_rl_ppo_cfg.ChairPPORunnerCfg,


        # add "rsl_rl_cfg_entry_point": agents.rsl_rl_ppo_cfg.YourRunnerCfg if you create agents/
    },
)

