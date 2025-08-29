"""Script to train RL agent with RSL-RL."""

"""Launch Isaac Sim Simulator first."""


#import argparse
#import sys

#extra code from GPT to make GUI train.py available.

# --- EARLY env toggles: must be BEFORE any isaac imports ---
import os, sys, argparse
# These prevent crashes but don't stop the extension from loading; we still
# disable telemetry/audio in the GUI kit file (see below).
os.environ["OMNI_KIT_DISABLE_AUDIO"] = "1"
os.environ["OMNI_KIT_DISABLE_TELEMETRY"] = "1"

# Detect --headless early to set EGL before importing Isaac
HEADLESS = "--headless" in sys.argv
if HEADLESS:
    os.environ.pop("DISPLAY", None)       # ensure true headless
    os.environ["KIT_ENABLE_EGL"] = "1"    # use EGL
else:
    os.environ.pop("KIT_ENABLE_EGL", None)  # ensure X11 path for GUI





from isaaclab.app import AppLauncher

# local imports
from . import cli_args  # isort: skip

#add notes by steve 
#import sys, os
#sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rsl_rl"))




# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args


#notes add from ChatGPT to make both headless and GUI available
# Decide which kit file to use

# ----------------- choose kit file -----------------
if args_cli.headless:
    kit_file = "/home/steve/isaacsim/IsaacLab/apps/isaaclab.python.headless.kit"
else:
    # our telemetry/audio-disabled GUI kit
    kit_file = "/home/steve/isaacsim/IsaacLab/apps/isaaclab.python.gui_notel.kit"

# ----------------- avoid 'experience' conflict cleanly -----------------
from argparse import Namespace
# Build a new Namespace WITHOUT the 'experience' attribute
launcher_args = Namespace(**{k: v for k, v in vars(args_cli).items() if k != "experience"})


import os
os.environ["OMNI_KIT_DISABLE_TELEMETRY"] = "1"
os.environ["CARB_DISABLE_TELEMETRY"] = "1"   # also catches lower-level carb telemetry




# launch omniverse app with explicit kit
app_launcher = AppLauncher(launcher_args, experience=kit_file)
simulation_app = app_launcher.app




# launch omniverse app
#app_launcher = AppLauncher(args_cli)
#simulation_app = app_launcher.app

"""Rest everything follows."""


import gymnasium as gym
import os
import torch
from datetime import datetime

from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_pickle, dump_yaml
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# Import extensions to set up environment tasks
import suzume_chair.tasks  # noqa: F401

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Train with RSL-RL agent."""
    
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")

    print("agent_cfg type:", type(agent_cfg))
    print("agent_cfg module:", agent_cfg.__module__)




    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)



    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)




    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    print("OBSERVATION KEYS:", list(env.unwrapped.observation_space.spaces.keys()))

    # Wrap here BEFORE RslRlVecEnvWrapper gets applied
    from scripts.rsl_rl.debug_wrapper import DebugWrapper
    env = DebugWrapper(env, print_every=5)



    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env)




    # create runner from rsl-rl
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # save resume path before creating a new log_dir
    if agent_cfg.resume:
        # get path to previous checkpoint
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        runner.load(resume_path)

    # dump the configuration into log-directory
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    dump_pickle(os.path.join(log_dir, "params", "env.pkl"), env_cfg)
    dump_pickle(os.path.join(log_dir, "params", "agent.pkl"), agent_cfg)

    # run training
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()






