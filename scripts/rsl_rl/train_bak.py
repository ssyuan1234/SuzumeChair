from isaaclab.app import AppLauncher

# Launch SimulationApp first (before importing envs)
app_launcher = AppLauncher(headless=True)   # set headless=False if you want GUI
simulation_app = app_launcher.app

# Now imports that depend on SimulationApp work
from isaaclab.envs import ManagerBasedRLEnv
from suzume_chair.tasks.locomotion.velocity.env_cfg import ChairEnvCfg


def main():
    # Create your environment
    env_cfg = ChairEnvCfg()
    env = ManagerBasedRLEnv(cfg=env_cfg)
    print("[INFO] SuzumeChair environment initialized successfully.")

    # (Optional) run a few steps with a zero action
    import torch
    obs, _ = env.reset()
    for _ in range(10):
        actions = torch.zeros(env.num_envs, env.action_space.shape[0], device=env.device)
        obs, rewards, dones, infos = env.step(actions)
        print("Step reward:", rewards)

    # Close the app cleanly
    simulation_app.close()


if __name__ == "__main__":
    main()

