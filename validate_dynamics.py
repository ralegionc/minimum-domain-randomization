"""Sanity check: with dr_budget=0 (nominal params, no sensor noise) and the
same zero-noise start state, does our custom sim track real MuJoCo closely
under an identical open-loop action sequence? They won't match bit-for-bit
(different integrator/discretization) but should stay close over a short
horizon -- that's what justifies calling budget=0 a "matched nominal"
baseline rather than an arbitrarily different system.
"""
import numpy as np
import gymnasium as gym
from custom_cartpole_env import CustomCartPoleEnv

mj = gym.make("InvertedPendulum-v5", reset_noise_scale=0.0)
custom = CustomCartPoleEnv(dr_budget=0.0, seed=0)

obs_mj, _ = mj.reset(seed=0)
obs_c, _ = custom.reset(seed=0)
# force both to the exact same zero state (reset_noise_scale=0 should already do this)
print("mj reset obs :", obs_mj)
print("custom reset obs:", obs_c)

rng = np.random.default_rng(1)
actions = rng.uniform(-1.0, 1.0, size=(30, 1)).astype(np.float32)  # gentle pushes

print(f"{'step':>4} {'mj_x':>8} {'c_x':>8} {'mj_th':>8} {'c_th':>8}")
for t, a in enumerate(actions):
    obs_mj, r_mj, term_mj, trunc_mj, _ = mj.step(a)
    obs_c, r_c, term_c, trunc_c, _ = custom.step(a)
    print(f"{t:>4} {obs_mj[0]:>8.4f} {obs_c[0]:>8.4f} {obs_mj[1]:>8.4f} {obs_c[1]:>8.4f}")
    if term_mj or term_c:
        print("terminated:", "mj" if term_mj else "", "custom" if term_c else "")
        break

x_err = abs(obs_mj[0] - obs_c[0])
th_err = abs(obs_mj[1] - obs_c[1])
print(f"\nfinal abs error: x={x_err:.4f} m, theta={th_err:.4f} rad")
