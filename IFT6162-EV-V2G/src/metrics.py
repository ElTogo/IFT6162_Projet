"""Summarize one controller episode from its trajectory."""

import csv
import json
from datetime import datetime, time, timedelta
from math import isfinite
from statistics import mean, pstdev
from pathlib import Path

from currency import CAD_PER_EUR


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


def record_step(env, action, runtime_s, *, target_kw=None, hydro=None, station_trace=False):
    """Apply one requested action and record the shared trajectory fields."""
    step = env.current_step
    dt = env.timescale / 60
    stations = env.charging_stations
    soc = [None if ev is None else float(ev.get_soc())
           for station in stations for ev in station.evs_connected]
    _, reward, terminated, truncated, stats = env.step(action.copy())
    departures = [
        dict(station=int(ev.location), arrival_step=int(ev.time_of_arrival),
             satisfaction=float(ev.get_user_satisfaction()),
             shortfall_kwh=float(max(0, ev.desired_capacity - ev.current_capacity)))
        for ev in env.departing_evs
    ]
    grid = transformer_measurements(env.transformers, step, dt)
    if hydro is not None:
        from hydro_demand import QUEBEC, utc_time

        at = utc_time(env.sim_starting_date) + timedelta(minutes=step * env.timescale)
        demand = hydro.realized(at)
        ev_power = float(env.current_power_usage[step])
        grid.update(quebec_date=at.astimezone(QUEBEC).date().isoformat(), quebec_interval=at.isoformat(),
                    quebec_demand_mw=demand,
                    quebec_with_fleet_mw=None if demand is None else demand + ev_power / 1000)
    station_powers = [station.current_power_output for station in stations]
    if station_trace:
        grid["station_power_kw"] = json.dumps([float(power) for power in station_powers])
    imported = sum(max(0, power) for power in station_powers) * dt
    exported = sum(max(0, -power) for power in station_powers) * dt
    buy = -env.charge_prices[0, step] * CAD_PER_EUR
    sell = env.discharge_prices[0, step] * CAD_PER_EUR
    return dict(
        sample_period_minutes=env.timescale, step=step,
        actions=json.dumps(action.tolist()), ev_soc=json.dumps(soc), **grid,
        target_kw=target_kw, deviation_kw=None if target_kw is None else abs(grid["p_grid_kw"] - target_kw),
        buy_price_cad_per_kwh=buy, sell_price_cad_per_kwh=sell,
        ev_power_kw=env.current_power_usage[step], ev_import_kwh=imported, ev_export_kwh=exported,
        net_energy_cost_cad=buy * imported - sell * exported, reward=reward,
        departures=json.dumps(departures), evs_parked=env.current_evs_parked,
        terminated=terminated, truncated=truncated, runtime_s=runtime_s,
        battery_degradation=stats.get("battery_degradation") if terminated else None,
    )


def measured_number(value):
    """Return a finite CSV measurement or None for an unavailable value."""
    if value in (None, ""):
        return None
    number = float(value)
    return number if isfinite(number) else None


def quebec_peaks(rows, hydro):
    from hydro_demand import QUEBEC, utc_time

    dates = {}
    for row in rows:
        if row["quebec_demand_mw"] is not None:
            dates.setdefault(row["quebec_date"], []).append(row)
    peaks = []
    for date, samples in dates.items():
        day = datetime.fromisoformat(date).date()
        at = utc_time(datetime.combine(day, time(), QUEBEC))
        end = utc_time(datetime.combine(day + timedelta(days=1), time(), QUEBEC))
        interval = timedelta(minutes=samples[0]["sample_period_minutes"])
        intervals = (end - at) / interval
        managed = {row["quebec_interval"]: row["quebec_with_fleet_mw"] for row in samples}
        readings, adjusted = [], []
        while at < end:
            demand = hydro.realized(at)
            if demand is not None:
                readings.append(demand)
                adjusted.append(managed.get(at.isoformat(), demand))
            at += interval
        if len(readings) != intervals:
            continue
        baseline = max(readings)
        with_fleet = max(adjusted)
        peaks.append(dict(quebec_date=date, controlled_intervals=len(samples),
                          baseline_peak_mw=baseline, with_fleet_peak_mw=with_fleet,
                          peak_reduction_kw=(baseline - with_fleet) * 1000))
    return peaks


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
    minutes = measured_number(period)
    if not scenario or minutes is None or minutes <= 0:
        raise ValueError("Provide the scenario and positive sample period for legacy logs.")
    for step, row in enumerate(rows):
        if int(row["step"]) != step or any(row[k] != first[k] for k in ("controller", "seed")):
            raise ValueError("Expected a single episode with consecutive steps from zero.")
        if row.get("scenario") and row["scenario"] != scenario:
            raise ValueError("Scenario changed within the episode.")
        if row.get("sample_period_minutes") not in (None, "") and measured_number(row["sample_period_minutes"]) != minutes:
            raise ValueError("Sample period changed within the episode.")

    def values(key):
        measurements = [measured_number(row.get(key)) for row in rows]
        return measurements if all(value is not None for value in measurements) else None

    power, limit = values("p_grid_kw"), values("p_limit_kw")
    overload = values("overload_kwh")
    if overload is None:
        if any("transformer_power_kw" in row or "transformer_import_limit_kw" in row for row in rows):
            overload = []
            for row in rows:
                powers = json.loads(row.get("transformer_power_kw") or "[]")
                caps = json.loads(row.get("transformer_import_limit_kw") or "[]")
                if not powers or len(powers) != len(caps) or any(
                    measured_number(value) is None for value in [*powers, *caps]
                ):
                    overload = None
                    break
                overload.append(sum(max(0, float(p) - float(cap)) for p, cap in zip(powers, caps)) * minutes / 60)
        elif power and limit:
            overload = [max(0, p - cap) * minutes / 60 for p, cap in zip(power, limit)]
    target = values("target_kw")
    latency = values("runtime_s")
    costs = values("net_energy_cost_cad")
    if costs is None and all(row.get("net_energy_cost_cad") in (None, "") for row in rows):
        legacy_costs = values("net_energy_cost_eur")
        if legacy_costs is not None:
            costs = [value * CAD_PER_EUR for value in legacy_costs]
    imported, exported = values("ev_import_kwh"), values("ev_export_kwh")
    rewards = values("reward")
    outcomes = [ev for row in rows for ev in json.loads(row["departures"])] if all(row.get("departures") for row in rows) else None
    scores = [measured_number(ev.get("satisfaction")) for ev in outcomes or ()]
    if any(score is None for score in scores):
        scores = []
    deficits = [measured_number(ev.get("shortfall_kwh")) for ev in outcomes or ()]
    shortfall = sum(deficits) if outcomes is not None and all(value is not None for value in deficits) else None
    degradation = measured_number(rows[-1].get("battery_degradation"))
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
        net_energy_cost_cad=sum(costs) if costs is not None else None,
        departures=len(outcomes) if outcomes is not None else None,
        mean_departure_satisfaction=mean(scores) if scores else None,
        departure_target_met_pct=100 * mean(score == 1 for score in scores) if scores else None,
        total_departure_shortfall_kwh=shortfall,
        battery_degradation=degradation,
        energy_charged_kwh=sum(imported) if imported is not None else None,
        energy_discharged_kwh=sum(exported) if exported is not None else None,
        total_reward=sum(rewards) if rewards is not None else None,
        mean_decision_ms=1000 * mean(latency) if latency is not None else None,
        max_decision_ms=1000 * max(latency) if latency is not None else None,
    )
    metrics["missing_metrics"] = ";".join(key for key, value in metrics.items() if value is None)
    return metrics
