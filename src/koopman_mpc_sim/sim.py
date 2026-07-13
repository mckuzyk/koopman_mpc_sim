from typing import Callable
import gymnasium as gym
import numpy as np


DT = 0.05


def set_state(env: gym.Env, theta: float, theta_dot: float):
    env.unwrapped.state = np.array([theta, theta_dot])
    obs = env.unwrapped._get_obs()
    return env, obs


def run(
    strategy: Callable[[int, tuple[float, float, float]], float],
    env: gym.Env,
    num_steps: int = 200,
    initial_state: tuple = None,
):
    obs, info = env.reset(seed=seed)
    if initial_state:
        theta, theta_dot = initial_state
        env, obs = set_state(env, theta, theta_dot)
    frames = []
    observations = []
    for step in range(num_steps):
        tau = strategy(step, obs)
        obs, r, term, trun, info = env.step([tau])
        observations.append(obs)
        frames.append(env.render())
    return env, observations, frames
