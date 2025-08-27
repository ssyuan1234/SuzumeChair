from isaaclab.app import AppLauncher
from isaaclab.envs import ManagerBasedRLEnv

def main():
    app = AppLauncher(headless=True).app
    from suzume_chair.tasks.locomotion.velocity.env_cfg import ChairEnvCfg
    env_cfg = ChairEnvCfg()
    env = ManagerBasedRLEnv(cfg=env_cfg)
    print("[INFO] SuzumeChair environment initialized successfully.")
    app.close()

if __name__ == "__main__":
    main()
