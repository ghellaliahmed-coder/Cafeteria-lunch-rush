"""Staffing sweep with and without staggered breaks, plus sensitivity.

Writes results/sweep.csv and two plots.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import (ARRIVALS, MAX_LOST, MAX_QUEUE, TARGET, meets_target,
                   replicate, staggered)

OUT = Path(__file__).parent / "results"
STATIONS = range(4, 11)
TILLS = range(2, 7)
PLOT_TILLS = range(3, 7)    # 2 cashiers never passes and would flatten the plot
SCENARIOS = {"One break": ARRIVALS, "Staggered breaks": staggered()}
PLOTS = {"wait_vs_staff": ("worst_wait", "Worst half-hour wait (min)", TARGET),
         "lost_vs_staff": ("lost_pct", "Students who leave (%)", MAX_LOST)}


def sweep(schedule):
    return {(s, c): replicate(s, c, schedule) for s in STATIONS for c in TILLS}


def best_staffing(results):
    """Fewest staff passing both conditions; ties: fewer lost, then less wait."""
    ok = [k for k, v in results.items() if meets_target(v)]
    return min(ok, key=lambda k: (sum(k), results[k]["lost_pct"][0],
                                  results[k]["worst_wait"][0]))


def queue_sensitivity(staff, schedule):
    """How the balking limit L changes the answer."""
    return {L: replicate(*staff, schedule, L) for L in (10, MAX_QUEUE, 20)}


def demand_sensitivity(staff, schedule):
    return {f: replicate(*staff, [(a, b, r * f) for a, b, r in schedule])
            for f in (0.9, 1.0, 1.1)}


def offset_sensitivity(staff):
    """Is a shorter gap between the two breaks enough?"""
    return {d: replicate(*staff, staggered(d)) for d in (15, 30)}


def figure(results, name, size=(12, 5), font=13):
    """One metric against staffing, a panel per scenario."""
    metric, label, limit = PLOTS[name]
    plt.rcParams.update({"font.size": font})
    fig, axes = plt.subplots(1, 2, figsize=size, sharey=True)
    for ax, (title, data) in zip(axes, results.items()):
        for c, marker in zip(PLOT_TILLS, "osD^"):
            means, halves = zip(*(data[s, c][metric] for s in STATIONS))
            ax.errorbar(STATIONS, means, yerr=halves, marker=marker, capsize=4,
                        label=f"{c} cashiers")
        ax.axhline(limit, ls="--", color="black", label="limit")
        ax.set_title(title)
        ax.set_xlabel("Food stations")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(label)
    axes[1].legend()
    fig.tight_layout()
    return fig


def describe(v):
    return (f"wait {v['worst_wait'][0]:.2f} +/- {v['worst_wait'][1]:.2f}, "
            f"lost {v['lost_pct'][0]:.1f} +/- {v['lost_pct'][1]:.1f}%, "
            f"{'PASS' if meets_target(v) else 'FAIL'}")


def main():
    OUT.mkdir(exist_ok=True)
    results = {name: sweep(sch) for name, sch in SCENARIOS.items()}

    keys = list(results["One break"][STATIONS[0], TILLS[0]])
    with open(OUT / "sweep.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "stations", "cashiers", "meets_target"]
                   + [f"{k}{suffix}" for k in keys for suffix in ("", "_ci95")])
        for name, data in results.items():
            for (s, c), v in data.items():
                w.writerow([name, s, c, meets_target(v)]
                           + [round(x, 4) for k in keys for x in v[k]])

    for name in PLOTS:
        fig = figure(results, name)
        fig.savefig(OUT / f"{name}.png", dpi=150)
        plt.close(fig)

    for name, data in results.items():
        best = best_staffing(data)
        print(f"\n{name}: best = {best[0]} stations + {best[1]} cashiers")
        print("  ", describe(data[best]))
        for L, v in queue_sensitivity(best, SCENARIOS[name]).items():
            print(f"   balking limit {L}: {describe(v)}")
        for f, v in demand_sensitivity(best, SCENARIOS[name]).items():
            print(f"   demand x{f}: {describe(v)}")
        if name == "Staggered breaks":
            for d, v in offset_sensitivity(best).items():
                print(f"   gap {d} min: {describe(v)}")


if __name__ == "__main__":
    main()
