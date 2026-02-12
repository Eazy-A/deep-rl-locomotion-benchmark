# Deep RL Locomotion Benchmark

A high-performance Reinforcement Learning project focused on evolving robotic gaits from 2D stick figures to 3D humanoids.

## Key Features
* **Parallel Training:** Optimized for Intel i7-13700H (14 cores) using `SubprocVecEnv` for high-speed physics simulation.
* **Reward Engineering:** Implementation of custom `PostureWrappers` to eliminate degenerate "funny" walks and stabilize agents.
* **Multi-Agent Benchmarking:** Comparative training between Gymnasium Box2D (2D) and MuJoCo (3D) environments.

## Tech Stack
* **Language:** Python 3.10+
* **Framework:** Stable Baselines3 (PPO & SAC)
* **Engines:** Gymnasium (Box2D & MuJoCo)
* **Hardware:** Intel Core i7-13700H | 16GB RAM


## Agents Analysis

### BipedalWalker-v3 (Box2D)
Initial training led to a "shuffling" gait. By applying the custom `PostureWrapper`, the agent transitioned to a little more upright walk(but it still walks funny and needs extended training). The aggressive 10.0 tilt penalty was found to be counter-productive, making the agent "too conservative" (freezing to avoid penalty). A balanced 5.0 penalty proved optimal.

### Humanoid-v5 (MuJoCo)
Current model of the humanoid(humanoid_v2) is trained with around 1.2 m steps and only achieves basic torso stabilization.And it needs further training(10-20m steps) to achieve fluid walk.