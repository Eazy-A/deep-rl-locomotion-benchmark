import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
import os

class PostureWrapper(gym.RewardWrapper):
    def reward(self, reward):
        hull = self.env.unwrapped.hull
        angle = hull.angle
        height = hull.position[1]

        # 1. Smooth Tilt Penalty (Squared penalties often work better)
        # This punishes small tilts lightly and large tilts heavily.
        tilt_penalty = (angle ** 2) * 10.0

        # 2. Smooth Height Bonus
        # Instead of an 'if', give more reward the higher it stays.
        # Assuming 1.1 is the 'target' height:
        height_bonus = max(0, height - 0.5) * 5.0

        # 3. Survival Bonus
        # A small constant reward for every step the episode hasn't ended.
        survival_bonus = 0.1

        return reward + survival_bonus + height_bonus - tilt_penalty

def make_env():
   env = gym.make("BipedalWalker-v3")
   env = PostureWrapper(env)
   return env


if __name__ == "__main__":
    if not os.path.exists("brains"):
        os.makedirs("brains")

    num_cpu = 10
    env = SubprocVecEnv([make_env for _ in range(num_cpu)])

    load_existing = True

    if load_existing:
        model_path = "brains/walker_v13.zip"
        model = PPO.load(model_path, env=env, verbose=1)
        print(f"Resuming training from {model_path}...")
    else:
        model = PPO("MlpPolicy", env, verbose=1)
        print("Starting fresh training with 10 parallel cores...")

    total_steps = 100000
    model.learn(total_timesteps=total_steps)

    model.save("brains/walker_v13")

    print(f"Training Complete! Saved to: brains/walker_v14")

    env.close()