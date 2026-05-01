import gymnasium as gym
from stable_baselines3 import PPO

# choose which agent you want
choice = "cartpole"

agents = {
    "lander": {"env": "LunarLander-v3", "path": "brains/lunar_lander_v3.zip"},
    "walker": {"env": "BipedalWalker-v3", "path": "brains/walker_v13.zip"},
    "humanoid": {"env": "Humanoid-v5", "path": "brains/humanoid_v2.zip"},
    "cartpole": {"env": "CartPole-v1", "path": "brains/cartpole_brain.zip"}
}

cfg = agents[choice]

env = gym.make(cfg["env"], render_mode="human")
model = PPO.load(cfg["path"])

if model.observation_space.shape != env.observation_space.shape:
    print(f"Mismatch! {cfg['path']} does not fit in {cfg['env']}")
    env.close()
    exit()

obs, _ = env.reset()
while True:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, _ = env.step(action)

    if terminated or truncated:
        obs, _ = env.reset()