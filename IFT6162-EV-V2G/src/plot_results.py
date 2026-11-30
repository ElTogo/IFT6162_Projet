"""Summarize and plot saved controller trajectories."""

import json
from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metrics import read_csv, summarize_episode, write_csv


def save(figure, path):
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_power(rows, path):
    fig, ax = plt.subplots()
    steps = [int(row["step"]) for row in rows]
    for key, label in [("p_grid_kw", "Grid power"), ("p_limit_kw", "Import limit"),
                       ("target_kw", "Grid target")]:
        if all(row.get(key) not in (None, "") for row in rows):
            ax.step(steps, [float(row[key]) for row in rows], where="post", label=label)
    ax.set(xlabel="Step", ylabel="Power (kW)")
    ax.legend()
    save(fig, path)


def plot_soc(rows, path):
    fig, ax = plt.subplots()
    steps = [int(row["step"]) for row in rows]
    soc = np.array([json.loads(row["ev_soc"]) for row in rows], dtype=float)
    for slot, samples in enumerate(soc.T):
        if np.isfinite(samples).any():
            ax.plot(steps, samples * 100, ".", label=f"Slot {slot}")
    ax.set(xlabel="Step", ylabel="Battery SoC (%)", ylim=(0, 105))
    if ax.lines:
        ax.legend(ncol=2)
    save(fig, path)


def plot_summary(metrics, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    labels = [f'{row["controller"]}\n{row["scenario"]} / {row["seed"]}' for row in metrics]
    for ax, (key, unit) in zip(axes, [("net_energy_cost_eur", "Net EV energy cost (EUR)"),
                                     ("departure_target_met_pct", "Departure targets met (%)")]):
        ax.set(ylabel=unit, xticks=range(len(labels)), xticklabels=labels)
        for i, row in enumerate(metrics):
            if row[key] is None:
                ax.annotate("N/A", (i, 0), ha="center")
            else:
                ax.bar(i, row[key])
    save(fig, path)


def plot_latency(rows, path):
    fig, ax = plt.subplots()
    measured = [(int(row["step"]), 1000 * float(row["runtime_s"]))
                for row in rows if row.get("runtime_s") not in (None, "")]
    if measured:
        ax.plot(*zip(*measured), linewidth=1)
    else:
        ax.text(0.5, 0.5, "Decision latency unavailable", ha="center", transform=ax.transAxes)
    ax.set(xlabel="Step", ylabel="Decision latency (ms)")
    save(fig, path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("trajectories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenario", help="Scenario label for legacy trajectories.")
    parser.add_argument("--minutes", type=float, help="Sample period for legacy trajectories.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = []
    for trajectory in args.trajectories:
        rows = read_csv(trajectory)
        episode = summarize_episode(rows, scenario=args.scenario, sample_period_minutes=args.minutes)
        metrics.append(episode)
        name = f'{episode["scenario"]}_{trajectory.stem}'
        plot_power(rows, args.output / f"{name}_power.png")
        plot_soc(rows, args.output / f"{name}_soc.png")
        plot_latency(rows, args.output / f"{name}_latency.png")
    write_csv(args.output / "metrics.csv", metrics)
    plot_summary(metrics, args.output / "summary.png")


if __name__ == "__main__":
    main()
