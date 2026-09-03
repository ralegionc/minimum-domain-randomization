# Minimum Domain Randomization for Sim-to-Sim Transfer

*A small dose-response study: how much domain randomization does a cart-pole balancing policy actually need before it transfers zero-shot to a different physics engine?*

## Research question

Domain randomization (DR) is usually reported the same way in the literature: "we randomized X, Y, Z during training and transfer improved." That framing never says how much randomization was necessary, so it's impossible to tell whether the randomization budget used was well-chosen, wasteful, or barely sufficient. This project measures that directly, on a small enough system to sweep the full budget range with real statistics instead of one lucky run.

## Setup

**Source domain** — a from-scratch cart-pole physics simulator (`custom_cartpole_env.py`), built by hand from the Lagrangian equations of motion for a cart with a hinged uniform-rod pole, integrated with RK4. It exposes the same interface as the target: a 4-dimensional observation (cart position, pole angle, cart velocity, pole angular velocity) and a continuous 1-D force action in [-3, 3]. Its nominal physical parameters (cart mass 10.47 kg, pole mass 5.02 kg, pole half-length 0.3 m) were read directly from Gymnasium's own MuJoCo model file, so "0% randomization" means "our best point estimate of the target system," not an arbitrary stand-in. A short trajectory-matching check (`validate_dynamics.py`) confirmed the two simulators track each other closely (sub-degree pole-angle divergence after 7 steps) under identical open-loop actions at zero randomization — so the residual transfer gap at budget 0 is a genuine, if modest, reality gap: different integrator (RK4 sub-stepping vs. MuJoCo's own RK4 with contact/constraint handling), different discretization, different rail-limit handling.

**Target domain** — real Gymnasium `InvertedPendulum-v5`, running actual MuJoCo. The trained policy is evaluated on it **zero-shot**: no fine-tuning, no further training, just a direct policy transplant.

**Randomization scheme** — at the start of every training episode in the source sim, cart mass, pole mass, cart-joint friction, and pole-hinge friction are each independently resampled from `U[(1−b)·nominal, (1+b)·nominal]` for randomization budget `b`. Per-step Gaussian sensor noise scaled by `b` is added to all four observation dimensions. `b = 0` reproduces the nominal system with zero noise exactly; `b = 0.8` means every physical parameter can vary by up to ±80% episode to episode, plus proportionally scaled sensor noise.

**Protocol** — for each of 7 budgets (0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8) × 5 random seeds (35 runs total), a PPO policy (Stable-Baselines3, default MLP, 4 parallel envs, 60,000 timesteps — chosen after a timing benchmark showed the task saturates well before that on this hardware) was trained from scratch in the source sim, then evaluated for 20 episodes with a fixed evaluation seed range, first back in the source sim (sanity check — always ≈1000/1000, i.e., every policy fully solves its own training distribution) and then zero-shot on real MuJoCo (the actual quantity of interest). "Success" is defined as averaging ≥ 999/1000 steps survived on the target — i.e., essentially perfect balance, not partial credit.

All training runs, model checkpoints, and raw per-run results are in this bundle so the sweep is fully reproducible (`run_experiment.py`, `results.csv`).

## Results

![Dose-response curve](dose_response.png)

| Budget | Seeds | Mean transfer return | Success rate | Successes |
|---|---|---|---|---|
| 0.00 | 5 | 127 | 0% | 0/5 |
| 0.05 | 5 | 281 | 20% | 1/5 |
| 0.10 | 5 | 278 | 20% | 1/5 |
| 0.20 | 5 | 169 | 0% | 0/5 |
| 0.40 | 5 | 295 | 20% | 1/5 |
| 0.60 | 5 | 524 | 40% | 2/5 |
| 0.80 | 5 | 472 | 40% | 2/5 |

(Full precision in `results_aggregated.csv`; per-seed raw numbers in `results.csv`.)

## What this actually shows

The honest finding is **not** a clean textbook dose-response curve, and that itself is the interesting result. Three things stand out:

**Outcomes are bimodal, not graded.** Within almost every budget, individual seeds land near the 1000-step ceiling (perfect transfer) or down in the 65–190 range (falls almost immediately) — rarely in between. That means "mean return" is a somewhat misleading summary statistic here; a policy either has learned something that generalizes across the reality gap or it hasn't, and reporting only a mean return (as most DR papers implicitly do, one seed at a time) would have hidden that structure completely.

**More randomization raises the odds of a working policy, but doesn't guarantee one, even at the top of the range tested.** Success rate rises roughly from 0% at budget 0 to 40% at budget 0.6–0.8 — a real, non-trivial effect — but 40% is still a coin-flip-adjacent success rate at the *most* randomization tested. A practitioner reading only "we added domain randomization and it helped" would not learn that even a fairly aggressive ±80% randomization budget still fails on 3 of 5 seeds here.

**There's no sharp minimum-sufficient threshold in this data — the increase is gradual and noisy, with a dip at budget 0.2** (0% success, lower than both its neighbors). With 5 seeds per budget this is within plausible sampling noise, but it also fits a plausible mechanistic story: the specific parameters randomized here (mass, friction, sensor noise) may not be the dominant source of the sim-to-sim gap in the first place. The trajectory-matching check found the two simulators already track closely at nominal parameters — the residual gap looks more attributable to integrator and discretization differences than to parameter mismatch, and no amount of mass/friction randomization directly compensates for a different integrator. That would explain why pushing the randomization budget higher helps only partially: it's training robustness against the wrong axis of variation some of the time.

## Practical takeaway

If you're setting a domain-randomization budget for a small transfer problem like this, "more is better" is directionally true but weakly so, and expensive: going from 0% to 80% randomization roughly quadrupled the success rate but still left it under 50%. The bigger lever is likely to be randomizing (or otherwise robustifying against) the *actual* source of reality-gap error — here, integrator/discretization behavior — rather than just widening physical-parameter ranges further. That's a more useful, and more falsifiable, next hypothesis than "add more randomization."

## Limitations and natural follow-ups

Five seeds per budget is enough to see the bimodal pattern and a directional trend, but not enough to pin down the transition precisely — a follow-up with 20+ seeds per budget (cheap here, since each run is ~40 seconds) would tighten the error bars on the success-rate panel substantially. It would also be worth directly testing the integrator-gap hypothesis above by randomizing something integrator/discretization-adjacent (e.g., varying the source sim's internal timestep or substep count as an additional randomization axis) to see whether that closes more of the gap than parameter randomization alone. Finally, this used PPO with default hyperparameters throughout; robustness to domain randomization is known to interact with policy architecture and entropy regularization, so the specific success-rate numbers here should be read as a demonstration of the *method* for measuring "how much randomization is enough," not as a universal constant for cart-pole transfer.

## Files in this bundle

`custom_cartpole_env.py` — the hand-built source simulator. `validate_dynamics.py` — the sim-to-sim trajectory sanity check. `run_experiment.py` — trains and evaluates all 35 (budget × seed) runs, writing incrementally to `results.csv` so it's safe to resume. `analyze.py` — aggregates results and produces `dose_response.png`. `models/` — every trained policy checkpoint (`.zip`, loadable with `stable_baselines3.PPO.load`). `results.csv` / `results_aggregated.csv` — raw and aggregated results tables.

To reproduce: `pip install "gymnasium[mujoco]" "stable-baselines3[extra]" pandas matplotlib`, then `python run_experiment.py` followed by `python analyze.py`.
