# Minimum Domain Randomization for Sim-to-Sim Transfer: technical write-up

For a plain-language introduction, start with the [README](../README.md).

**How much domain randomization does a cart-pole policy actually need, and does
the dose-response curve people assume exists actually exist?**

Domain randomization is reported the same way in almost every paper that uses it:
*we randomized mass, friction and damping during training, and the policy
transferred.* What is almost never reported is how much randomization was needed,
whether less would have worked, or whether the transfer was reliable or lucky.

This is a small, complete dose-response study of that question. Seven
randomization budgets, five seeds each, 35 PPO runs, one physics simulator written
from scratch and one real MuJoCo target.

The answer is not the curve you would draw from memory.

```
$ python run_experiment.py          # 35 runs, ~24 min total

  source domain   hand-built cart-pole simulator
  target domain   Gymnasium InvertedPendulum-v5 (real MuJoCo)
  budgets         0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8   x  5 seeds

  budget   mean return   success   successes
  0.00          127        0%        0/5
  0.05          281       20%        1/5
  0.10          278       20%        1/5
  0.20          169        0%        0/5
  0.40          295       20%        1/5
  0.60          524       40%        2/5
  0.80          472       40%        2/5

  source return, all 35 runs:  1000.0   (every policy solves the source)
  transfer successes:          7 / 35
```

---

## The finding: transfer is bimodal, not graded

Look at the individual seeds rather than the means.

| Budget | Per-seed transfer return |
|---|---|
| 0.00 | 90, 92, 95, 171, 189 |
| 0.05 | 87, 91, 105, 123, **1000** |
| 0.10 | 66, 94, 114, 117, **1000** |
| 0.20 | 86, 101, 131, 136, 392 |
| 0.40 | 78, 112, 132, 152, **1000** |
| 0.60 | 90, 92, 437, **1000**, **1000** |
| 0.80 | 103, 119, 140, **1000**, **1000** |

Across 35 runs there are essentially two outcomes. A policy either fails at
somewhere between 66 and 190, or it hits the 1000-step ceiling exactly. Only two
runs out of 35 land anywhere in between, at 392 and 437.

**So the mean return is a misleading statistic here.** A budget with mean 281 does
not describe a policy that half-balances the pole. It describes four failures and
one perfect run. Reporting the mean, which is what a dose-response plot does,
hides the thing that actually matters: randomization does not make transfer
*better*, it makes transfer *more likely*.

**More randomization raises the odds and never guarantees them.** At the top of
the range tested, 0.8, two seeds in five still succeed and three still fail. There
is no budget at which the coin stops being flipped.

**There is no sharp minimum-sufficient threshold in this data.** The increase is
gradual and noisy, with a real dip at 0.20 where the success rate returns to zero
after two budgets that had produced a success each. With five seeds per point that
dip is well inside noise, which is itself the finding: you cannot locate a
threshold at this sample size, and most papers report fewer runs than this.

## Source performance predicts nothing

Every one of the 35 policies scores exactly 1000.0 on the source domain. All of
them solve the simulator they were trained in, perfectly, regardless of budget.

That is worth stating plainly because it is the trap. If you evaluate on the
source and stop, every configuration looks identical and every configuration looks
finished. The entire signal in this experiment lives in the gap between a source
score that is constant and a target score that is bimodal.

---

## Why this is interesting

**The source simulator is hand-built, so the sim-to-sim gap is known.**
`custom_cartpole_env.py` implements cart-pole dynamics from the equations rather
than wrapping an existing environment. That means the discrepancy against MuJoCo
is a real modelling gap of the kind you get in practice, not an artificial
perturbation injected for the experiment.

**The dynamics gap is validated, not assumed.** `validate_dynamics.py` compares
trajectories between the two simulators directly, so the transfer difficulty is
characterised before any policy is trained against it.

**Every run is in the repository.** 35 model checkpoints, per-seed raw results and
the aggregated table. The sweep is reproducible end to end in about 24 minutes of
training on CPU.

**It reports a negative shape.** The expected result was a curve with a knee. What
came out was a bimodal outcome distribution with a noisy upward drift in success
probability. Publishing the second is more useful than fitting the first.

---

## Setup

**Source domain.** A from-scratch cart-pole physics simulator, built by hand from
the equations of motion.

**Target domain.** Gymnasium `InvertedPendulum-v5`, running actual MuJoCo. The
policy is evaluated there having never seen it during training.

**Randomization scheme.** At the start of every training episode in the source
sim, cart mass, pole mass, cart-joint damping and pole length are each scaled by a
factor drawn uniformly from a band whose width is the budget. Budget 0.4 means
each parameter varies by up to 40 percent, episode to episode.

**Protocol.** Seven budgets crossed with five seeds, 35 PPO runs. Each policy is
evaluated on the source and then transferred cold to the target. Success is
defined as reaching the 1000-step episode ceiling.

## Architecture

```
   custom_cartpole_env.py     hand-built cart-pole from the equations of motion
        |                     randomizes cart mass, pole mass, damping, length
        |                     per episode, band width = budget
        v
   validate_dynamics.py       trajectory comparison against MuJoCo
        |                     characterises the sim-to-sim gap before training
        v
   run_experiment.py          7 budgets x 5 seeds = 35 PPO runs
        |                     each -> models/ppo_budget<B>_seed<S>.zip
        |                     evaluate on source, then transfer cold to
        |                     Gymnasium InvertedPendulum-v5 (real MuJoCo)
        v
   results.csv                35 rows: budget, seed, train time,
        |                     source mean/std, target mean/std, success rate
        v
   analyze.py                 aggregate -> results_aggregated.csv
                              plot     -> dose_response.png
```

## Running it

```bash
pip install "gymnasium[mujoco]" "stable-baselines3[extra]" pandas matplotlib

python validate_dynamics.py    # check the sim-to-sim gap
python run_experiment.py       # the full 35-run sweep, ~24 min on CPU
python analyze.py              # aggregate and plot
```

## Outputs

| File | Contents |
|---|---|
| `results.csv` | 35 rows, per-seed: train time, source and target return with std, success rate |
| `results_aggregated.csv` | Per-budget mean, std, SEM, success rate and success standard error |
| `dose_response.png` | The curve, with the caveat above about what a mean hides |
| `models/` | All 35 PPO checkpoints, named by budget and seed |

## Limitations

**Five seeds per budget** is enough to see the bimodal pattern and a directional
trend. It is not enough to locate a threshold or to say whether the dip at 0.20 is
real. Twenty seeds per point would settle it, at four times the compute.

**Cart-pole is the easiest possible transfer problem.** Four state dimensions, one
action, a well-conditioned reward. Whether the bimodality persists on a task with
contact dynamics or higher-dimensional control is open, and it is the question
that would make this generalise.

**Success is binary by construction.** Defining success as reaching the 1000-step
ceiling turns a continuous outcome into a rate, which is part of why the outcome
looks bimodal. The per-seed table above shows it is not only an artefact of that
choice, since the raw returns cluster at the extremes too.

**One randomization scheme.** Uniform scaling of four parameters. Gaussian
perturbation, or randomizing a different parameter set, could behave differently.

## Practical takeaway

If you are setting a randomization budget for a small transfer problem, "more is
better" is directionally right and weakly so. What the data actually supports is
this: budget your seeds, not your randomization. A single run at any budget tells
you almost nothing, because the outcome distribution is bimodal and a single draw
from it is a coin flip. Five runs at budget 0.6 is more informative than one run
at any budget you like.

## Roadmap

- Twenty seeds per budget, which is what it would take to test whether the 0.20
  dip is real and to locate a threshold if one exists
- Extend past 0.8, since success rate is still rising at the top of the range
- A task with contact dynamics, where the sim-to-real gap is qualitatively harder
- Report success probability with confidence intervals as the primary outcome
  rather than mean return, since the mean is the misleading statistic here

## License

MIT. See [LICENSE](../LICENSE).
