"""
Pendulum swing-up performed by a two phase process:
1. Energy pumping: apply a fixed torque in the direction of omega. This drives
the pendulum to larger amplitudes.
2. Once the pendulum is close to vertical, switch to LQR to drive precisely to
vertical.

For details on LQR, see chapter 8 from Brunton & Kutz
(https://databookuw.com/databook.pdf). Specifically, the controller implemented
here is solving equation 8.46 and using it in 8.45 to compute the applied
torque.
"""

import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
from matplotlib import animation

from koopman_mpc_sim.sim import run
from koopman_mpc_sim.controllers import make_pump_and_coast, make_lqr, make_pump_and_lqr

g = 9.81
env = gym.make("Pendulum-v1", render_mode="rgb_array", g=g)

env, observations, frames = run(
    make_pump_and_lqr(pump_amp=0.3), env, num_steps=350, initial_state=(np.pi, 0)
)

x = np.array([val[0] for val in observations])
y = np.array([val[1] for val in observations])

omega = np.array([val[2] for val in observations])
theta = np.arctan2(y, x)
eps = np.arctan2(-y, -x)

fig, ax = plt.subplots()
ax.axis("off")
im = ax.imshow(frames[0])


def update(i):
    im.set_data(frames[i])
    return [im]


anim = animation.FuncAnimation(fig, update, frames=len(frames), interval=50, blit=True)

plt.figure()
plt.plot(theta, omega)

plt.figure()
plt.plot(eps, omega)

plt.figure()
plt.plot(eps)
plt.plot(np.sign(omega))

plt.show()
