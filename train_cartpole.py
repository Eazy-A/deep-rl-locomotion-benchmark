import gymnasium as gym
from stable_baselines3 import PPO
import os

if not os.path.exists("brains"):
    os.makedirs("brains")

env = gym.make("CartPole-v1", render_mode=None)
model = PPO("MlpPolicy", env, verbose=1)

print("Training the cartpole...")
model.learn(total_timesteps=10000)

model.save("brains/cartpole_brain")
print("Successfully saved to brains/cartpole_brain.zip")

env.close()