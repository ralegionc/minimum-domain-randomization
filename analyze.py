"""Aggregate results.csv and produce the dose-response figure + summary table."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

df = pd.read_csv("results.csv")
df = df.sort_values(["budget", "seed"]).reset_index(drop=True)

# A "successful transfer" = the zero-shot policy survived the (near-)full
# 1000-step MuJoCo episode on average (matches the target_success_rate==1.0
# column already computed per-run).
df["success"] = (df["target_success_rate"] >= 0.99).astype(int)

agg = df.groupby("budget").agg(
    n=("seed", "count"),
    mean_return=("target_mean_return", "mean"),
    std_return=("target_mean_return", "std"),
    success_rate=("success", "mean"),
).reset_index()
agg["sem_return"] = agg["std_return"] / np.sqrt(agg["n"])
# Wilson-ish simple SE for a proportion from n binary trials
p = agg["success_rate"]
n = agg["n"]
agg["success_se"] = np.sqrt(p * (1 - p) / n)

print(agg.to_string(index=False))
agg.to_csv("results_aggregated.csv", index=False)

# ---------------------------------------------------------------- plotting
BLUE = "#2a78d6"
BLUE_FILL = "#cde2fb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
})

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)
fig.patch.set_facecolor(SURFACE)

# --- Panel 1: mean zero-shot transfer return vs. randomization budget -----
ax = axes[0]
ax.set_facecolor(SURFACE)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
for spine in ["left", "bottom"]:
    ax.spines[spine].set_color(AXIS)

# individual-seed points (jittered slightly on x for readability)
rng = np.random.default_rng(0)
jitter = rng.uniform(-0.008, 0.008, size=len(df))
ax.scatter(df["budget"] + jitter, df["target_mean_return"], s=22,
           color=BLUE, alpha=0.35, linewidths=0, zorder=2, label="individual seeds")

ax.plot(agg["budget"], agg["mean_return"], color=BLUE, linewidth=2, zorder=3,
        marker="o", markersize=6, markerfacecolor=BLUE, markeredgecolor=SURFACE,
        markeredgewidth=1.2, label="mean across seeds")
ax.fill_between(agg["budget"], agg["mean_return"] - agg["sem_return"],
                 agg["mean_return"] + agg["sem_return"], color=BLUE, alpha=0.15,
                 linewidth=0, zorder=1)

ax.axhline(1000, color=MUTED, linewidth=1, linestyle=(0, (2, 2)), zorder=0)
ax.text(0.795, 1015, "full-episode ceiling (1000)", fontsize=8.5, color=MUTED, ha="right")

ax.set_xlabel("Domain-randomization budget (± fraction of nominal mass/friction; sensor-noise scaled together)")
ax.set_ylabel("Zero-shot episode return on real MuJoCo\n(mean over 20 eval episodes)")
ax.set_title("Transfer performance vs. randomization budget", fontsize=11, color=INK, loc="left", pad=10)
ax.set_ylim(-40, 1080)
ax.set_xlim(-0.05, 0.85)
ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
ax.legend(frameon=False, fontsize=8.5, loc="upper left")

# --- Panel 2: success rate (fraction of seeds reaching full survival) -----
ax = axes[1]
ax.set_facecolor(SURFACE)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
for spine in ["left", "bottom"]:
    ax.spines[spine].set_color(AXIS)

ax.bar(agg["budget"], agg["success_rate"], width=0.035, color=BLUE, zorder=2)
ax.errorbar(agg["budget"], agg["success_rate"], yerr=agg["success_se"],
            fmt="none", ecolor=INK2, elinewidth=1.2, capsize=3, zorder=3)

for _, row in agg.iterrows():
    ax.text(row["budget"], row["success_rate"] + row["success_se"] + 0.03,
            f"{int(row['n']*row['success_rate'])}/{int(row['n'])}",
            ha="center", fontsize=8.5, color=INK2)

ax.set_xlabel("Domain-randomization budget")
ax.set_ylabel("Fraction of seeds achieving\nnear-perfect zero-shot transfer")
ax.set_title("Reliability of transfer vs. randomization budget", fontsize=11, color=INK, loc="left", pad=10)
ax.set_ylim(0, 0.75)
ax.set_xlim(-0.05, 0.85)
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)

fig.suptitle("How much domain randomization is enough for sim-to-sim transfer?",
             fontsize=13, color=INK, x=0.02, ha="left", y=1.03)
fig.text(0.02, 0.965,
         "Source: custom ODE cart-pole  →  Target: real MuJoCo InvertedPendulum-v5 (zero-shot, no fine-tuning). "
         "5 PPO seeds per budget.",
         fontsize=9, color=MUTED, ha="left")

fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig("dose_response.png", facecolor=SURFACE, bbox_inches="tight")
print("\nSaved dose_response.png")
