import gymnasium as gym
from stable_baselines3 import PPO


choice = "humanoid"

if choice == "walker":
    env_id = "BipedalWalker-v3"
    brain_path = "brains/walker_v9.zip"
elif choice == "lander":
    env_id = "LunarLander-v3"
    brain_path = "brains/lunar_lander_brain"
elif choice == "cartpole":
    env_id = "CartPole-v1"
    brain_path = "brains/cartpole_brain"
else:
    env_id = 'Humanoid-v5'
    brain_path = "brains/humanoid_v2.zip"

env = gym.make(env_id,render_mode="human")

try:
    model = PPO.load(brain_path)
    print(f"Successfully loaded {choice} brain")
except:
    print(f"Error: {brain_path}.zip not found")
    exit()

obs, info = env.reset()
score = 0

while True:
    # deterministic=True is best for the Walker to see its 'stable' gait
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)

    score += reward
    print(f"Current Reward: {score:.2f}", end="\r")

    if terminated or truncated:
        print(f"\nEpisode Over. Final Score: {score:.2f}")
        score = 0
        obs, info = env.reset()

env.close()