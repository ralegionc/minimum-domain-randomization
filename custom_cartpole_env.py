"""
Lightweight custom cart-pole physics simulator.

This is an independent, from-scratch ODE simulation of the same physical
system that Gymnasium's MuJoCo `InvertedPendulum-v5` models: a cart sliding
on a rail with a pole hinged on top, actuated by a horizontal force on the
cart. It is built to match InvertedPendulum-v5's interface exactly
(observation layout, action range, reward rule, termination rule, episode
length) so that a policy trained here can be dropped into the MuJoCo env
with zero adaptation and the only source of transfer gap is physics-model
mismatch (different integrator, different friction model, discretization,
etc.) plus whatever parameter mismatch we introduce via domain
randomization.

Dynamics: standard Lagrangian cart-pole equations (pole modeled as a
uniform rod of mass m, half-length l, moment of inertia about the pivot
(4/3)*m*l^2), with viscous damping applied as generalized forces on each
degree of freedom -- this exactly mirrors how MuJoCo's `dof_damping` model
works, which is what lets the "no randomization" (budget=0, nominal
parameters) condition serve as a fair, matched baseline.

Nominal parameters are read directly off the MuJoCo XML
(gymnasium/envs/mujoco/assets/inverted_pendulum.xml) so that "0% domain
randomization" means "our best point-estimate of the target system", not an
arbitrary made-up system.
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

# ---- Nominal physical parameters, matched to InvertedPendulum-v5's XML ----
NOMINAL = dict(
    cart_mass=10.471975511965976,   # kg  (body_mass[1] in the MuJoCo model)
    pole_mass=5.018591635976089,    # kg  (body_mass[2] in the MuJoCo model)
    pole_half_length=0.3,           # m   (half of the 0.6m pole geom)
    cart_friction=1.0,              # generalized viscous damping on slide DOF
    pole_friction=1.0,              # generalized viscous damping on hinge DOF
    gravity=9.81,
    gear=100.0,                     # actuator gear: force = ctrl * gear
)

# Base (budget=1.0 -> "100% of the way to this ceiling") sensor-noise std devs,
# added independently to each of the 4 observation dims every step.
BASE_SENSOR_NOISE_STD = np.array([0.01, 0.01, 0.10, 0.10])  # x, theta, xdot, thetadot

ANGLE_TERMINATE = 0.2          # rad, matches InvertedPendulum-v5
CART_LIMIT = 1.0               # m, matches the slide joint's range
MAX_EPISODE_STEPS = 1000
CONTROL_DT = 0.04              # seconds per env.step (= MuJoCo timestep*frame_skip)
N_SUBSTEPS = 8                 # RK4 substeps per env.step (for numerical stability)
RESET_NOISE_SCALE = 0.01       # matches InvertedPendulum-v5 default


def _dynamics(state, F, params):
    """Return state derivative [x_dot, theta_dot, x_ddot, theta_ddot]."""
    x, theta, x_dot, theta_dot = state
    M = params["cart_mass"]
    m = params["pole_mass"]
    l = params["pole_half_length"]
    b_c = params["cart_friction"]
    b_p = params["pole_friction"]
    g = params["gravity"]

    c, s = np.cos(theta), np.sin(theta)

    a11 = M + m
    a12 = m * l * c
    a21 = m * l * c
    a22 = (4.0 / 3.0) * m * l * l

    b1 = F + m * l * s * theta_dot ** 2 - b_c * x_dot
    b2 = m * g * l * s - b_p * theta_dot

    det = a11 * a22 - a12 * a21
    x_ddot = (b1 * a22 - a12 * b2) / det
    theta_ddot = (a11 * b2 - a21 * b1) / det

    return np.array([x_dot, theta_dot, x_ddot, theta_ddot])


def _rk4_step(state, F, params, dt):
    k1 = _dynamics(state, F, params)
    k2 = _dynamics(state + 0.5 * dt * k1, F, params)
    k3 = _dynamics(state + 0.5 * dt * k2, F, params)
    k4 = _dynamics(state + dt * k3, F, params)
    return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


class CustomCartPoleEnv(gym.Env):
    """From-scratch cart-pole ODE sim, interface-matched to InvertedPendulum-v5.

    Parameters
    ----------
    dr_budget : float in [0, 1+]
        Domain-randomization budget. At the start of every episode, cart
        mass, pole mass, cart friction and pole friction are each resampled
        i.i.d. from U[(1-budget)*nominal, (1+budget)*nominal] (friction
        clipped at 0). Per-step Gaussian sensor noise with std
        `budget * BASE_SENSOR_NOISE_STD` is added to every observation.
        budget=0 reproduces the nominal system with no sensor noise exactly.
    """

    metadata = {"render_modes": []}

    def __init__(self, dr_budget: float = 0.0, seed: int | None = None):
        super().__init__()
        self.dr_budget = float(dr_budget)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(4,), dtype=np.float64)
        self.action_space = spaces.Box(-3.0, 3.0, shape=(1,), dtype=np.float32)
        self._np_random = np.random.default_rng(seed)
        self.state = np.zeros(4)
        self.params = dict(NOMINAL)
        self._elapsed_steps = 0

    def _sample_params(self):
        b = self.dr_budget
        rng = self._np_random
        p = dict(NOMINAL)
        if b > 0:
            p["cart_mass"] = NOMINAL["cart_mass"] * rng.uniform(1 - b, 1 + b)
            p["pole_mass"] = NOMINAL["pole_mass"] * rng.uniform(1 - b, 1 + b)
            p["cart_friction"] = max(0.0, NOMINAL["cart_friction"] * rng.uniform(1 - b, 1 + b))
            p["pole_friction"] = max(0.0, NOMINAL["pole_friction"] * rng.uniform(1 - b, 1 + b))
        return p

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._np_random = np.random.default_rng(seed)
        self.params = self._sample_params()
        noise = self._np_random.uniform(-RESET_NOISE_SCALE, RESET_NOISE_SCALE, size=4)
        self.state = noise.copy()
        self._elapsed_steps = 0
        return self._obs(), {}

    def _obs(self):
        obs = self.state.copy()
        if self.dr_budget > 0:
            obs = obs + self._np_random.normal(0.0, self.dr_budget * BASE_SENSOR_NOISE_STD)
        return obs.astype(np.float64)

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[0], -3.0, 3.0)
        F = a * self.params["gear"]
        dt_sub = CONTROL_DT / N_SUBSTEPS
        s = self.state
        for _ in range(N_SUBSTEPS):
            s = _rk4_step(s, F, self.params, dt_sub)
        # hard stop at rail limits
        if s[0] > CART_LIMIT:
            s[0], s[2] = CART_LIMIT, 0.0
        elif s[0] < -CART_LIMIT:
            s[0], s[2] = -CART_LIMIT, 0.0
        self.state = s
        self._elapsed_steps += 1

        theta = s[1]
        finite = np.all(np.isfinite(s))
        terminated = bool((not finite) or (abs(theta) > ANGLE_TERMINATE))
        truncated = self._elapsed_steps >= MAX_EPISODE_STEPS
        reward = 1.0 if not terminated else 0.0
        obs = self._obs() if finite else np.zeros(4)
        return obs, reward, terminated, truncated, {}


def make_env(dr_budget: float = 0.0, seed: int | None = None):
    def _init():
        return CustomCartPoleEnv(dr_budget=dr_budget, seed=seed)
    return _init


if __name__ == "__main__":
    # quick smoke test
    env = CustomCartPoleEnv(dr_budget=0.2, seed=0)
    obs, info = env.reset()
    print("obs:", obs)
    total_r = 0.0
    for _ in range(50):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        total_r += r
        if term or trunc:
            break
    print("survived", int(total_r), "steps with random actions; final obs:", obs)
