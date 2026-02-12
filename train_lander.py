import gymnasium as gym
from stable_baselines3 import PPO
import os
import datetime

if not os.path.exists("brains"):
    os.makedirs("brains")

# no visuals for max speed
env = gym.make("LunarLander-v3", render_mode=None)

model = PPO("MlpPolicy", env, verbose=1)

print("Training the lander...")
model.learn(total_timesteps=300000)

timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
filename = f"brains/lander_{timestamp}"
model.save("brains/lunar_lander_brain")
print("Successfully saved to brains/lunar_lander_brain.zip")

env.close()