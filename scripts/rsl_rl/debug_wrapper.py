import gymnasium as gym

class DebugWrapper(gym.Wrapper):
    def __init__(self, env, print_every=100):
        super().__init__(env)
        self.print_every = print_every
        self.step_count = 0

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.step_count += 1

        if self.step_count % self.print_every == 0:
            try:
                # Access base orientation quaternion
                base_quat = self.env.unwrapped.scene["robot"].data.root_quat_w
                base_pos = self.env.unwrapped.scene["robot"].data.root_pos_w
                print(f"[DEBUG] Step {self.step_count}")
                print(f"  Base pos: {base_pos[0].cpu().numpy()}")
                print(f"  Base quat: {base_quat[0].cpu().numpy()}")
                print(f"  Action: {action[0].cpu().numpy()}")
            except Exception as e:
                print("[DEBUG] Could not fetch debug info:", e)

        return obs, reward, terminated, truncated, info

