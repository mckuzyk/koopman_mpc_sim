import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym

from koopman_mpc_sim import sim


def evolve_dmd(x0: np.ndarray, A: np.ndarray, num_steps: int = 150):
    """
    x0: [x0, y0, omega_0]
    """
    trajectory = [x0]
    x = x0
    for _ in range(num_steps):
        x = A @ x
        trajectory.append(x)
    return np.array(trajectory).squeeze().T


def evolve_dmd_closed_form(x0: np.ndarray, A: np.ndarray, num_steps: int = 150):
    res = np.linalg.eig(A)
    V_inv = np.linalg.inv(res.eigenvectors)
    coeffs = (V_inv @ x0).squeeze()

    traj = []
    residual = []
    for k in range(num_steps):
        xk = res.eigenvectors @ (res.eigenvalues**k * coeffs)
        traj.append(xk.real)
        residual.append(xk.imag)
    return np.array(traj), np.array(residual), coeffs


g = 9.81
seed = 42
num_steps = 150
num_trajectories = 50
env = gym.make("Pendulum-v1", render_mode="rgb_array", g=g)
obs, info = env.reset(seed=seed)
trajectories = sim.build_dmd_trajectories(
    env, num_steps=num_steps, num_trajectories=num_trajectories
)
X, Xp = sim.build_dmd_xxp(trajectories)
A = Xp @ np.linalg.pinv(X)
print(A)

res = np.linalg.eig(A)
print(f"Eigenvalues: {res.eigenvalues}")
print(f"Eigenvectors: {res.eigenvectors}")
print(np.sqrt(3 * g / 2))

theta = np.pi * (1 + 0.1)
x0 = np.array([np.cos(theta), np.sin(theta), 0]).reshape(3, 1)
t = evolve_dmd(x0, A)
t_closed, residual_closed, coeffs = evolve_dmd_closed_form(x0, A)
env, t_exact, _ = sim.run(
    lambda step, obs: 0.0,
    env,
    num_steps=num_steps,
    initial_state=(theta, 0),
)
t_exact = np.array(t_exact)
print(coeffs)
x1 = np.arctan(t[1], t[0])
x1_exact = np.arctan(t_exact[:, 1], t_exact[:, 0])
x1_closed = np.arctan(t_closed[:, 1], t_closed[:, 0])
steps = np.arange(151) * sim.DT

plt.figure()
plt.plot(x1)
plt.plot(t[2])
plt.plot(x1_exact)
plt.plot(t_exact[:, 2])
plt.figure()
plt.plot(x1_closed, t_closed[:, 2])
plt.plot(x1_exact, t_exact[:, 2])
plt.show()
