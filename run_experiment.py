"""
Core experiment: train PPO in the custom (source) sim at varying domain-
randomization budgets, then evaluate the resulting policy zero-shot
(no fine-tuning, no further training) on real MuJoCo InvertedPendulum-v5
(the target). Results are appended to results.csv after every run so
partial progress survives interruption.
"""
import csv
import os
import time

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from custom_cartpole_env import CustomCartPoleEnv

BUDGETS = [0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8]
SEEDS = [0, 1, 2, 3, 4]
TOTAL_TIMESTEPS = 60_000
N_ENVS = 4
N_EVAL_EPISODES = 20
RESULTS_CSV = "results.csv"
MODELS_DIR = "models"

os.makedirs(MODELS_DIR, exist_ok=True)

FIELDS = [
    "budget", "seed", "train_time_s",
    "source_mean_return", "source_std_return",
    "target_mean_return", "target_std_return",
    "target_success_rate",  # fraction of eval episodes reaching full 1000-step survival
]


def make_source(budget, seed):
    def _f():
        return CustomCartPoleEnv(dr_budget=budget, seed=seed)
    return _f


def evaluate_on_env(model, env, n_episodes, seed_base=1000):
    returns = []
    successes = 0
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed_base + i)
        total = 0.0
        for _ in range(1000):
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, _ = env.step(action)
            total += r
            if term or trunc:
                break
        returns.append(total)
        if total >= 999:  # survived (near) the full episode
            successes += 1
    return float(np.mean(returns)), float(np.std(returns)), successes / n_episodes


def already_done(budget, seed):
    if not os.path.exists(RESULTS_CSV):
        return False
    with open(RESULTS_CSV) as f:
        reader = csv.DictReader(f)
        for row in reader:
            if float(row["budget"]) == budget and int(row["seed"]) == seed:
                return True
    return False


def append_result(row):
    write_header = not os.path.exists(RESULTS_CSV)
    with open(RESULTS_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run_one(budget, seed):
    if already_done(budget, seed):
        print(f"[skip] budget={budget} seed={seed} already in {RESULTS_CSV}")
        return

    print(f"[train] budget={budget} seed={seed} ...")
    train_env = make_vec_env(make_source(budget, seed), n_envs=N_ENVS, seed=seed)
    model = PPO("MlpPolicy", train_env, verbose=0, n_steps=256, batch_size=256, seed=seed)
    t0 = time.time()
    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    train_time = time.time() - t0

    model_path = os.path.join(MODELS_DIR, f"ppo_budget{budget}_seed{seed}.zip")
    model.save(model_path)

    # In-domain (source) eval at nominal params -- the "how good is the policy
    # at all" sanity check, independent of transfer.
    source_eval_env = CustomCartPoleEnv(dr_budget=0.0, seed=seed + 500)
    src_mean, src_std, _ = evaluate_on_env(model, source_eval_env, N_EVAL_EPISODES)

    # Zero-shot transfer eval on real MuJoCo -- the actual quantity of interest.
    target_env = gym.make("InvertedPendulum-v5")
    tgt_mean, tgt_std, tgt_success = evaluate_on_env(model, target_env, N_EVAL_EPISODES)
    target_env.close()

    row = dict(
        budget=budget, seed=seed, train_time_s=round(train_time, 1),
        source_mean_return=round(src_mean, 2), source_std_return=round(src_std, 2),
        target_mean_return=round(tgt_mean, 2), target_std_return=round(tgt_std, 2),
        target_success_rate=round(tgt_success, 3),
    )
    append_result(row)
    print(f"[done]  budget={budget} seed={seed} "
          f"source={src_mean:.0f}±{src_std:.0f}  target={tgt_mean:.0f}±{tgt_std:.0f} "
          f"success_rate={tgt_success:.2f}  ({train_time:.0f}s)")


if __name__ == "__main__":
    for budget in BUDGETS:
        for seed in SEEDS:
            run_one(budget, seed)
    print("ALL RUNS COMPLETE")
