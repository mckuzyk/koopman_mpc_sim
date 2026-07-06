import numpy as np
from scipy.linalg import solve_continuous_are

from koopman_mpc_sim.sim import DT


def make_small_angle_resonant(amplitude=0.2, g=9.81):
    def inner(step, obs):
        omega = np.sqrt(3 * g / 2)
        t = step * DT
        return amplitude * np.sin(omega * t)

    return inner


def make_pump(amplitude=0.2):
    def inner(step, obs):
        x, y, omega = obs
        direction = np.sign(omega)
        return direction * amplitude

    return inner


def make_pump_and_coast(pump_amp=0.2, theta_threshold=0.45):
    settings = {"coast": False}
    pump = make_pump(pump_amp)

    def inner(step, obs):
        x, y, omega = obs
        if settings["coast"] or x > np.cos(theta_threshold):
            settings["coast"] = True
            return 0.0
        else:
            return pump(step, obs)

    return inner


def make_lqr(g=9.81):
    A = np.array([[0, 1], [3 * g / 2, 0]])
    B = np.array([[0], [1]])
    Q = np.eye(2)
    R = 0.1
    X = solve_continuous_are(A, B, Q, R)
    K = (np.conjugate(B).T @ X) / R

    def inner(step, obs):
        x, y, x2 = obs
        x1 = np.arctan2(y, x)
        u = -K @ np.array([x1, x2])
        return u.item()

    return inner


def make_pump_and_lqr(pump_amp=0.2, theta_threshold=0.45, g=9.81):
    settings = {"lqr": False}
    pump = make_pump(pump_amp)
    lqr = make_lqr(g)

    def inner(step, obs):
        x, y, omega = obs
        if settings["lqr"] or x > np.cos(theta_threshold):
            settings["lqr"] = True
            return lqr(step, obs)
        else:
            return pump(step, obs)

    return inner
