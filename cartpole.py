"""CartPole environment implemented from scratch (standard dynamics)."""
import math

import numpy as np

GRAVITY = 9.8
CART_MASS = 1.0
POLE_MASS = 0.1
TOTAL_MASS = CART_MASS + POLE_MASS
POLE_HALF_LEN = 0.5
FORCE_MAG = 10.0
DT = 0.02
THETA_LIMIT = 12 * math.pi / 180
X_LIMIT = 2.4


class CartPole:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.state = None

    def reset(self):
        self.state = self.rng.uniform(-0.05, 0.05, size=4)
        return self.state.copy()

    def step(self, action):
        x, x_dot, theta, theta_dot = self.state
        force = FORCE_MAG if action == 1 else -FORCE_MAG
        cos_t, sin_t = math.cos(theta), math.sin(theta)

        temp = (force + POLE_MASS * POLE_HALF_LEN * theta_dot ** 2 * sin_t) / TOTAL_MASS
        theta_acc = (GRAVITY * sin_t - cos_t * temp) / (
            POLE_HALF_LEN * (4.0 / 3.0 - POLE_MASS * cos_t ** 2 / TOTAL_MASS))
        x_acc = temp - POLE_MASS * POLE_HALF_LEN * theta_acc * cos_t / TOTAL_MASS

        x += DT * x_dot
        x_dot += DT * x_acc
        theta += DT * theta_dot
        theta_dot += DT * theta_acc
        self.state = np.array([x, x_dot, theta, theta_dot])

        done = abs(x) > X_LIMIT or abs(theta) > THETA_LIMIT
        return self.state.copy(), 1.0, done
