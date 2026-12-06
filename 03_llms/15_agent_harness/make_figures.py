#!/usr/bin/env python3
"""
Figures for this lab, from the measured run -- no hand-typed numbers.

    uv run make_figures.py                  # all
    uv run make_figures.py --only arms      # one

    arms.png          the four arms, and where the control lands
    independence.png  THE FINDING: how many of 8 samples passed, per task
    tradeoff.png      accuracy against memory and tokens

No PEP 723 metadata: this lives inside a lab that is already a uv project
and matplotlib comes from its pyproject. Runs on CPU; it draws, it does
not measure.

MEASURED is the 240-task RTX 4090 run, kept beside the log it came from
(results/run4_RTX4090_seeded_n240.txt). A number and the configuration it
was measured in are one fact -- so nothing is plotted without its n.
"""

from __future__ import annotations

import argparse
import math
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).parent
FIGS = HERE / "figures"

# ---------------------------------------------------------------- house style
# Matches the Docusaurus site: background #000000, dark mode only.
BG, PANEL, GRID = "#000000", "#08182a", "#2d5a86"
FG, MUTED = "#e8f1f8", "#8fb3cc"
C_FLOOR, C_HARNESS, C_CONTROL, C_BIG = "#63a3d0", "#FF7043", "#8fb3cc", "#1e5f8f"
WARN = "#ffb300"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
    "text.color": FG, "axes.labelcolor": FG, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "grid.color": GRID, "grid.alpha": 0.35,
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
    "figure.dpi": 130, "legend.facecolor": PANEL,
    "legend.edgecolor": GRID, "legend.labelcolor": FG,
})

# ------------------------------------------------------------ measured inputs
N_TASKS = 240
MEASURED = {
    "A": dict(label="1.7B greedy", solve=0.467, tokens=20_059, gb=3.93,
              colour=C_FLOOR, note="the floor"),
    "B": dict(label="best-of-8\noracle picks", solve=0.550, tokens=107_336,
              gb=3.93, colour=C_HARNESS, note="the harness"),
    "C": dict(label="best-of-8\nRANDOM picks", solve=0.450, tokens=186_688,
              gb=3.93, colour=C_CONTROL, note="THE CONTROL"),
    "D": dict(label="8B greedy", solve=0.583, tokens=18_408, gb=16.43,
              colour=C_BIG, note="parameters"),
}
# How many of the 8 drawn samples passed, per task.
PASS_HIST = {0: 110, 1: 10, 2: 4, 3: 6, 4: 5, 5: 4, 6: 4, 7: 13, 8: 84}


def _style(ax, title=None, xlabel=None, ylabel=None):
    if title:
        ax.set_title(title, pad=12)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(True, linestyle=":", linewidth=0.7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return ax


def _save(fig, name):
    FIGS.mkdir(exist_ok=True)
    out = FIGS / name
    fig.savefig(out, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    print(f"  wrote {out.relative_to(HERE)}")


def fig_arms():
    """
    The four arms. The point is where the CONTROL lands.

    Arm C sits below the floor -- sampling at temperature is slightly
    worse per draw than greedy -- so the harness's entire gain, and more,
    is attributable to verification rather than to drawing more samples.
    """
    order = ["A", "C", "B", "D"]           # floor, control, harness, big
    vals = [MEASURED[k]["solve"] for k in order]
    cols = [MEASURED[k]["colour"] for k in order]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    bars = ax.bar(range(len(order)), vals, 0.62, color=cols)
    for i, (k, v) in enumerate(zip(order, vals)):
        ax.annotate(f"{v:.1%}", (i, v), ha="center", va="bottom",
                    fontsize=12, fontweight="bold", color=FG)
        ax.annotate(MEASURED[k]["note"], (i, 0.02), ha="center",
                    fontsize=9, color=FG, style="italic")

    floor = MEASURED["A"]["solve"]
    ax.axhline(floor, color=C_FLOOR, ls="--", lw=1.4, alpha=0.8)
    ax.annotate("the floor", (3.45, floor + 0.006), ha="right",
                fontsize=9.5, color=C_FLOOR)

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{k}\n{MEASURED[k]['label']}" for k in order],
                       fontsize=10)
    ax.set_ylim(0, 0.70)
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:.0%}")
    _style(ax, "The control lands BELOW the floor — so the gain is "
               "verification,\nnot sampling", None,
           f"tasks solved (n = {N_TASKS})")

    fig.text(0.5, -0.03,
             "B − A = +8.3 pts (the tempting headline)      "
             "C − A = −1.7 pts (sampling alone)      "
             "B − C = +10.0 pts (verification)",
             ha="center", fontsize=9.5, color=MUTED, style="italic")
    _save(fig, "arms.png")


def fig_independence():
    """
    THE FINDING. How many of the 8 samples passed, against independence.

    If the draws were independent at the measured per-sample rate, this
    would be a Binomial(8, p) hump in the middle. It is a U: the model
    either knows the task or does not, and temperature changes the
    wording rather than the idea.
    """
    p = MEASURED["C"]["solve"]
    ks = np.arange(9)
    observed = np.array([PASS_HIST.get(int(k), 0) for k in ks])
    binom = np.array([math.comb(8, int(k)) * p ** k * (1 - p) ** (8 - k)
                      for k in ks]) * N_TASKS

    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    w = 0.42
    ax.bar(ks - w / 2, observed, w, color=C_HARNESS, label="measured")
    ax.bar(ks + w / 2, binom, w, color=C_CONTROL, alpha=0.85,
           label=f"if the 8 draws were INDEPENDENT at {p:.0%}")

    for k, v in zip(ks, observed):
        if v:
            ax.annotate(f"{v}", (k - w / 2, v), ha="center", va="bottom",
                        fontsize=9, color=FG)

    ends = observed[0] + observed[-1]
    ax.annotate(f"{ends}/{N_TASKS} tasks ({ends / N_TASKS:.0%})\n"
                "are all-or-nothing",
                xy=(0.25, observed[0] * 0.72), fontsize=10.5, color=WARN,
                fontweight="bold")

    ax.set_xticks(ks)
    _style(ax, "The model does not make 8 attempts — it makes 1 attempt "
               "8 times",
           "how many of the 8 samples passed", "tasks")
    ax.legend(loc="upper center", fontsize=10)
    fig.text(0.5, -0.03,
             "independent draws predict ~1% all-or-nothing; measured 81%. "
             "No selector can pick a right answer out of 8 wrong ones.",
             ha="center", fontsize=9.5, color=MUTED, style="italic")
    _save(fig, "independence.png")


def fig_tradeoff():
    """
    What each arm costs for what it scores.

    The harness and the bigger model land in the same accuracy band and
    pay in different currencies: tokens versus memory. That is the whole
    reason this lab sits in a course about memory.
    """
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.8))

    for k in ("A", "B", "C", "D"):
        m = MEASURED[k]
        ax.scatter(m["gb"], m["solve"], s=190, color=m["colour"], zorder=5)
        ax.annotate(f" {k}", (m["gb"], m["solve"]), fontsize=12,
                    fontweight="bold", color=FG, va="center")
    ax.set_xlim(0, 19)
    ax.set_ylim(0.40, 0.63)
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:.0%}")
    _style(ax, "Accuracy against MEMORY", "peak VRAM (GB)",
           f"tasks solved (n = {N_TASKS})")
    ax.annotate("", xy=(16.4, 0.583), xytext=(3.93, 0.550),
                arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1.2))
    ax.text(9.5, 0.558, "+3.3 pts for 4.2x the memory\n(p = 0.40, not "
                        "distinguishable)",
            fontsize=9, color=MUTED, ha="center", style="italic")

    for k in ("A", "B", "C", "D"):
        m = MEASURED[k]
        ax2.scatter(m["tokens"] / 1000, m["solve"], s=190,
                    color=m["colour"], zorder=5)
        ax2.annotate(f" {k}", (m["tokens"] / 1000, m["solve"]), fontsize=12,
                     fontweight="bold", color=FG, va="center")
    ax2.set_ylim(0.40, 0.63)
    ax2.yaxis.set_major_formatter(lambda y, _: f"{y:.0%}")
    _style(ax2, "Accuracy against TOKENS", "output tokens (thousands)", None)
    ax2.text(0.97, 0.06,
             "C spends the most and scores the least:\nall the samples, none "
             "of the verification",
             transform=ax2.transAxes, ha="right", fontsize=9,
             color=MUTED, style="italic")
    _save(fig, "tradeoff.png")


FIGURES = {"arms": fig_arms, "independence": fig_independence,
           "tradeoff": fig_tradeoff}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=sorted(FIGURES), action="append")
    args = ap.parse_args()
    print(f"\n  figures -> {FIGS}\n")
    for name in (args.only or list(FIGURES)):
        FIGURES[name]()
    print()


if __name__ == "__main__":
    main()
