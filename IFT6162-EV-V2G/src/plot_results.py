"""Summarize and plot saved controller trajectories."""

import json
from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metrics import measured_number, read_csv, summarize_episode, write_csv


def save(figure, path):
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_power(rows, path):
    fig, ax = plt.subplots()
    steps = [int(row["step"]) for row in rows]
    for key, label in [("p_grid_kw", "Grid power"), ("p_limit_kw", "Import limit"),
                       ("target_kw", "Grid target")]:
        values = [measured_number(row.get(key)) for row in rows]
        if any(value is not None for value in values):
            ax.step(steps, np.asarray(values, dtype=float), where="post", label=label)
    ax.set(xlabel="Step", ylabel="Power (kW)")
    if ax.lines:
        ax.legend()
    else:
        ax.text(0.5, 0.5, "Power measurements unavailable", ha="center", transform=ax.transAxes)
    save(fig, path)


def plot_soc(rows, path):
    fig, ax = plt.subplots()
    steps = [int(row["step"]) for row in rows]
    samples = [json.loads(row.get("ev_soc") or "null") for row in rows]
    width = next((len(values) for values in samples if values is not None), 0)
    if width:
        soc = np.asarray([values if values is not None else [None] * width
                          for values in samples], dtype=float)
        for slot, values in enumerate(soc.T):
            if np.isfinite(values).any():
                ax.plot(steps, np.where(np.isfinite(values), values * 100, np.nan), ".", label=f"Slot {slot}")
    ax.set(xlabel="Step", ylabel="Battery SoC (%)", ylim=(0, 105))
    if ax.lines:
        ax.legend(ncol=2)
    else:
        ax.text(0.5, 0.5, "No occupied SoC samples available", ha="center", transform=ax.transAxes)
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
    measured = [measured_number(row.get("runtime_s")) for row in rows]
    if any(value is not None for value in measured):
        ax.plot([int(row["step"]) for row in rows], 1000 * np.asarray(measured, dtype=float),
                linewidth=1, marker=".")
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
