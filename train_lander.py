import gymnasium as gym
from stable_baselines3 import PPO
import os

env = gym.make("LunarLander-v3", render_mode=None)
old_model_path = "brains/lunar_lander_v3.zip"
new_model_path = "brains/lunar_lander_v4"

if os.path.exists(old_model_path):
    print(f"Loading existing brain: {old_model_path}")
    model = PPO.load(old_model_path, env=env)
else:
    print("Old model not found.Creating a new one instead.")
    model = PPO("MlpPolicy", env, verbose=1)

print("Continuing training...")
model.learn(total_timesteps=2000000, reset_num_timesteps=False)

model.save(new_model_path)
print(f"Successfully saved updated brain to {new_model_path}.zip")

env.close()