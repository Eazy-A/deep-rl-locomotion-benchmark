import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
import os

class PostureWrapper(gym.RewardWrapper):
    def reward(self, reward):
        # hull angle: 0 is perfect, anything else is a tilt
        angle = self.env.unwrapped.hull.angle
        # hull position: vertical height (y) of the body
        height = self.env.unwrapped.hull.position[1]

        # aggressive tilt penalty
        tilt_penalty = abs(angle) * 5.0

        # height bonus
        height_bonus = 0.0
        if height > 1.1:
            height_bonus = 0.2

        return reward - tilt_penalty + height_bonus

def make_env():
   env = gym.make("BipedalWalker-v3")
   env = PostureWrapper(env)
   return env


if __name__ == "__main__":
    if not os.path.exists("brains"):
        os.makedirs("brains")

    # 8 parallel environments
    num_cpu = 8
    env = SubprocVecEnv([make_env for _ in range(num_cpu)])

    load_existing = True

    if load_existing:
        model_path = "brains/walker_v8.zip"
        model = PPO.load(model_path, env=env, verbose=1)
        print(f"Resuming training from {model_path}...")
    else:
        model = PPO("MlpPolicy", env, verbose=1)
        print("Starting fresh training with 8 parallel cores...")

    total_steps = 200000
    model.learn(total_timesteps=total_steps)

    model.save("brains/walker_v9")

    print(f"Training Complete! Saved to: brains/walker_v9")

    env.close()