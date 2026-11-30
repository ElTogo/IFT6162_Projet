"""Run EV2Gym's AFAP baseline for two fixed seeds."""

import csv
import json
from statistics import mean
from time import perf_counter

from ev2gym.baselines.heuristics import ChargeAsFastAsPossible

from environment import RESULTS, make_environment


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run_afap(seed, output):
    env = make_environment(seed)
    env.reset(seed=seed)
    afap = ChargeAsFastAsPossible()
    transformer, = env.transformers
    dt = env.timescale / 60
    episode = {"controller": "afap", "seed": seed}
    rows, scores, shortfalls = [], [], []

    for step in range(env.simulation_length):
        # SoC is captured before applying the action, in the same port order.
        soc = [
            None if ev is None else float(ev.get_soc())
            for station in env.charging_stations
            for ev in station.evs_connected
        ]
        started = perf_counter()
        action = afap.get_action(env)
        runtime = perf_counter() - started
        # EV2Gym can modify the action array in place on empty ports.
        requested_action = action.tolist()
        _, reward, terminated, truncated, stats = env.step(action)

        departures = []
        for ev in env.departing_evs:
            score = float(ev.get_user_satisfaction())
            shortfall = float(max(0, ev.desired_capacity - ev.current_capacity))
            scores.append(score)
            shortfalls.append(shortfall)
            departures.append(dict(
                station=int(ev.location), arrival_step=int(ev.time_of_arrival),
                satisfaction=score, shortfall_kwh=shortfall,
            ))

        power = transformer.current_power
        limit = transformer.max_power[step]
        # One port per station and a shared tariff in the parking-lot config.
        station_powers = [station.current_power_output for station in env.charging_stations]
        imported = sum(max(0, power) for power in station_powers) * dt
        exported = sum(max(0, -power) for power in station_powers) * dt
        buy = -env.charge_prices[0, step]
        sell = env.discharge_prices[0, step]
        ev_power = env.current_power_usage[step]
        rows.append(dict(
            episode, step=step, actions=json.dumps(requested_action),
            ev_soc=json.dumps(soc), p_grid_kw=power, p_limit_kw=limit,
            buy_price_eur_per_kwh=buy, sell_price_eur_per_kwh=sell, ev_power_kw=ev_power,
            ev_import_kwh=imported, ev_export_kwh=exported,
            net_energy_cost_eur=buy * imported - sell * exported, reward=reward,
            overload_kwh=max(0, power - limit) * dt,
            departures=json.dumps(departures), evs_parked=env.current_evs_parked,
            terminated=terminated, truncated=truncated, runtime_s=runtime,
        ))
        if terminated or truncated:
            break

    env.close()
    if len(rows) != env.simulation_length or not terminated or truncated:
        raise RuntimeError(f"Seed {seed} did not complete the episode.")
    write_csv(output / f"afap_seed_{seed}.csv", rows)
    return dict(
        episode, steps=len(rows), sample_period_minutes=env.timescale,
        transformer_overload_kwh=sum(row["overload_kwh"] for row in rows),
        overload_steps=sum(row["overload_kwh"] > 0 for row in rows),
        departures=len(scores), mean_departure_satisfaction=mean(scores) if scores else None,
        departure_target_met_pct=100 * mean(score == 1 for score in scores) if scores else None,
        total_departure_shortfall_kwh=sum(shortfalls),
        net_energy_cost_eur=-stats["total_profits"],
        energy_charged_kwh=stats["total_energy_charged"],
        energy_discharged_kwh=stats["total_energy_discharged"],
        total_reward=stats["total_reward"], battery_degradation=stats["battery_degradation"],
    )


if __name__ == "__main__":
    output = RESULTS / "trajectories"
    output.mkdir(exist_ok=True)
    write_csv(RESULTS / "metrics_afap.csv", [run_afap(seed, output) for seed in (42, 43)])
