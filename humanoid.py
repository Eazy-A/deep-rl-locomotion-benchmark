import gymnasium as gym
import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv


def make_env():
    return gym.make("Humanoid-v5")


if __name__ == "__main__":
    num_cpu = 12
    env = SubprocVecEnv([make_env for _ in range(num_cpu)])

    load_from = "brains/humanoid_pro"
    save_to = f"brains/humanoid_v2"

    if os.path.exists(load_from + ".zip"):
        model = PPO.load(load_from, env=env)
        print(f"Resuming from {load_from}")
    else:
        policy_kwargs = dict(net_arch=dict(pi=[256, 256], vf=[256, 256]))
        model = PPO("MlpPolicy", env, verbose=1, policy_kwargs=policy_kwargs)
        print("Starting fresh")

    model.learn(total_timesteps=1000000, reset_num_timesteps=False)

    if not os.path.exists("brains"):
        os.makedirs("brains")

    model.save(save_to)
    print(f"Saved new version: {save_to}")