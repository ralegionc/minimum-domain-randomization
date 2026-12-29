# How much should you shake a robot's practice world?

Robots often learn in a computer simulation, because falling over there costs nothing. But no simulation is exactly like the real world. A robot that's perfect in practice may fail as soon as it steps outside.

One remedy is to change the practice world a little every time: a heavier pole, more friction, a longer stick. This is called **domain randomization**. Everyone does it, but how *much* do you need? I tested it. **More shaking helps, but it never gives you a guarantee. It's more like buying extra lottery tickets.**

## The experiment

The task is a classic: a pole stands on a cart, and you have to move the cart so the pole doesn't fall.

**1. The practice world.** I wrote my own simulator from the equations of physics.

**2. The real world.** Here that's another, more precise simulator called MuJoCo. The robot never sees it while learning.

**3. Learning.** I used **PPO**, a method from **reinforcement learning**. The program tries something, gets a point for every moment the pole stands, and slowly does more of what worked.

**4. Shaking.** Before each practice round, the weights, the friction and the length change at random. I tried seven strengths, from nothing to plus or minus 80%, and trained five robots for each. That's 35 in total.

## What I found

In practice, **all 35 were perfect**. In the other world, only **7** were.

| Strength | Robots that succeeded |
|---|---|
| None | 0 of 5 |
| 5% | 1 of 5 |
| 10% | 1 of 5 |
| 20% | 0 of 5 |
| 40% | 1 of 5 |
| 60% | 2 of 5 |
| 80% | 2 of 5 |

Now look at the single results for 5%. The most points you can get is 1,000:

> 87, 91, 105, 123, **1000**

There's almost nothing in between! A robot either fails quickly or does it perfectly. The average here is 281, and not one robot was anywhere near 281.

So the average is misleading. If you only train one robot and it works, you may simply have been lucky.

## Try it yourself

```bash
git clone https://github.com/ralegionc/minimum-domain-randomization
cd minimum-domain-randomization
pip install -r requirements.txt
python validate_dynamics.py
python run_experiment.py
python analyze.py
```

The first script shows how different the two worlds are. The second trains all 35 robots, which takes about 24 minutes. You don't need a graphics card.

## What it can't tell you

- **Five robots per strength isn't many.** The zero at 20% is probably bad luck. For a clear picture you'd need about twenty.
- **It's one simple task.** A robot that walks or grasps things is much harder.
- **Both worlds are simulations.** I never used a real robot.

## Finding your way around the code

| File | What it does |
|---|---|
| `custom_cartpole_env.py` | My practice world |
| `validate_dynamics.py` | Compares the two worlds |
| `run_experiment.py` | Trains and tests the robots |
| `analyze.py` | Makes the tables and the chart |

Start with `custom_cartpole_env.py`. It shows how a few equations become a world you can move in.

## Want the details?

The [technical write-up](docs/TECHNICAL.md) lists all 35 results.
