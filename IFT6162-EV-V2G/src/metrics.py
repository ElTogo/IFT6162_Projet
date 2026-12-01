"""Summarize one controller episode from its trajectory."""

import csv
import json
from statistics import mean, pstdev
from pathlib import Path


def transformer_measurements(transformers, step, dt):
    """Record site-wide power and the measured limits of each transformer."""
    powers = [float(tr.current_power) for tr in transformers]
    limits = [float(tr.max_power[step]) for tr in transformers]
    export_limits = [float(tr.min_power[step]) for tr in transformers]
    return dict(
        p_grid_kw=sum(powers), p_limit_kw=sum(limits),
        transformer_power_kw=json.dumps(powers),
        transformer_import_limit_kw=json.dumps(limits),
        transformer_export_limit_kw=json.dumps(export_limits),
        overload_kwh=dt * sum(max(0, power - limit) for power, limit in zip(powers, limits, strict=True)),
    )


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize_episode(rows, *, scenario=None, sample_period_minutes=None):
    """Accept in-memory rows or CSV rows. Missing measurements stay blank."""
    if not rows:
        raise ValueError("The trajectory is empty.")
    first = rows[0]
    scenario = first.get("scenario") or scenario
    period = first.get("sample_period_minutes") or sample_period_minutes
    if not scenario or period is None or float(period) <= 0:
        raise ValueError("Provide the scenario and positive sample period for legacy logs.")
    minutes = float(period)
    for step, row in enumerate(rows):
        if int(row["step"]) != step or any(row[k] != first[k] for k in ("controller", "seed")):
            raise ValueError("Expected a single episode with consecutive steps from zero.")
        if row.get("scenario") and row["scenario"] != scenario:
            raise ValueError("Scenario changed within the episode.")

    def values(key):
        return [float(row[key]) for row in rows] if all(row.get(key) not in (None, "") for row in rows) else None

    power, limit = values("p_grid_kw"), values("p_limit_kw")
    overload = values("overload_kwh")
    if overload is None and power and limit:
        overload = [max(0, p - cap) * minutes / 60 for p, cap in zip(power, limit)]
    target = values("target_kw")
    latency = values("runtime_s")
    costs = values("net_energy_cost_eur")
    imported, exported = values("ev_import_kwh"), values("ev_export_kwh")
    rewards = values("reward")
    outcomes = [ev for row in rows for ev in json.loads(row["departures"])] if all(row.get("departures") for row in rows) else None
    scores = [ev["satisfaction"] for ev in outcomes] if outcomes and all(
        ev.get("satisfaction") is not None for ev in outcomes) else []
    shortfall = sum(ev["shortfall_kwh"] for ev in outcomes) if outcomes is not None and all(
        ev.get("shortfall_kwh") is not None for ev in outcomes) else None
    degradation = rows[-1].get("battery_degradation")
    complete = str(rows[-1].get("terminated")).lower() == "true" and str(rows[-1].get("truncated")).lower() == "false"
    overload_steps = sum(value > 0 for value in overload) if overload is not None else None

    metrics = dict(
        controller=first["controller"], seed=int(first["seed"]), scenario=scenario,
        complete=complete, steps=len(rows), sample_period_minutes=minutes,
        target_kw=target[0] if target else None,
        mean_deviation_kw=mean(abs(p - t) for p, t in zip(power, target)) if power and target else None,
        peak_grid_kw=max(power) if power else None,
        grid_std_kw=pstdev(power) if power else None,
        transformer_overload_kwh=sum(overload) if overload is not None else None,
        overload_steps=overload_steps,
        overload_minutes=overload_steps * minutes if overload_steps is not None else None,
        net_energy_cost_eur=sum(costs) if costs is not None else None,
        departures=len(outcomes) if outcomes is not None else None,
        mean_departure_satisfaction=mean(scores) if scores else None,
        departure_target_met_pct=100 * mean(score == 1 for score in scores) if scores else None,
        total_departure_shortfall_kwh=shortfall,
        battery_degradation=float(degradation) if degradation not in (None, "") else None,
        energy_charged_kwh=sum(imported) if imported is not None else None,
        energy_discharged_kwh=sum(exported) if exported is not None else None,
        total_reward=sum(rewards) if rewards is not None else None,
        mean_decision_ms=1000 * mean(latency) if latency is not None else None,
        max_decision_ms=1000 * max(latency) if latency is not None else None,
    )
    metrics["missing_metrics"] = ";".join(key for key, value in metrics.items() if value is None)
    return metrics
