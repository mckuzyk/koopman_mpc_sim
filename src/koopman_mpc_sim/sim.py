from typing import Callable
import gymnasium as gym
import numpy as np
from tqdm import tqdm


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
    seed: int | None = None,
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


def build_dmd_trajectories(
    env: gym.Env,
    num_steps: int = 50,
    num_trajectories: int = 50,
    seed: int | None = None,
) -> np.ndarray:
    trajectories = []
    for _ in tqdm(range(num_trajectories), total=num_trajectories):
        env, observations, _ = run(
            lambda step, obs: 0, env, num_steps=num_steps, seed=seed
        )
        trajectories.append(np.array(observations))
    return np.array(trajectories)


def build_dmd_xxp(trajectories: np.ndarray):
    X_list = []
    Xp_list = []
    for t in trajectories:
        X_list.append(t[:-1].T)
        Xp_list.append(t[1:].T)
    X = np.hstack(X_list)
    Xp = np.hstack(Xp_list)

    return X, Xp


if __name__ == "__main__":
    g = 9.81
    env = gym.make("Pendulum-v1", render_mode="rgb_array", g=g)
    trajectories = build_dmd_trajectories(env, num_steps=150, num_trajectories=150)
    X, Xp = build_dmd_xxp(trajectories)
    A = Xp @ np.linalg.pinv(X)
    print(A)
