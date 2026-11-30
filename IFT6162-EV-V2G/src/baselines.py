"""Run AFAP or compare it with load-leveling MPC on the Hydro-Québec replay."""

import json
from argparse import ArgumentParser
from time import perf_counter

from ev2gym.baselines.heuristics import ChargeAsFastAsPossible

from environment import RESULTS, apply_hydro_demand, make_environment
from metrics import summarize_episode, write_csv
from mpc import LoadLevelingMPC


def run_episode(seed, output, controller, target_kw=None):
    env = make_environment(seed)
    env.reset(seed=seed)
    if target_kw is not None:
        apply_hydro_demand(env)
    agent = (ChargeAsFastAsPossible() if controller == "afap"
             else LoadLevelingMPC(target_kw))
    transformer, = env.transformers
    dt = env.timescale / 60
    scenario = "parking_lot" if target_kw is None else "hydro_quebec"
    episode = dict(controller=controller, seed=seed, scenario=scenario,
                   sample_period_minutes=env.timescale)
    rows = []

    for step in range(env.simulation_length):
        # SoC is captured before applying the action, in the same port order.
        soc = [
            None if ev is None else float(ev.get_soc())
            for station in env.charging_stations
            for ev in station.evs_connected
        ]
        started = perf_counter()
        action = agent.get_action(env)
        runtime = perf_counter() - started
        # EV2Gym can modify the action array in place on empty ports.
        requested_action = action.tolist()
        _, reward, terminated, truncated, stats = env.step(action)

        departures = []
        for ev in env.departing_evs:
            score = float(ev.get_user_satisfaction())
            shortfall = float(max(0, ev.desired_capacity - ev.current_capacity))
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
            battery_degradation=stats.get("battery_degradation") if terminated else None,
        ))
        if target_kw is not None:
            rows[-1].update(target_kw=target_kw, deviation_kw=abs(power - target_kw))
        if terminated or truncated:
            break

    env.close()
    if len(rows) != env.simulation_length or not terminated or truncated:
        raise RuntimeError(f"Seed {seed} did not complete the episode.")
    write_csv(output / f"{controller}_seed_{seed}.csv", rows)
    return summarize_episode(rows)


def run_afap(seed, output):
    return run_episode(seed, output, "afap")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--load-leveling", type=float, metavar="TARGET_KW")
    target_kw = parser.parse_args().load_leveling
    results = RESULTS if target_kw is None else RESULTS / "load_leveling"
    output = results / "trajectories"
    output.mkdir(parents=True, exist_ok=True)
    if target_kw is None:
        write_csv(results / "metrics_afap.csv", [run_afap(seed, output) for seed in (42, 43)])
    else:
        rows = [run_episode(seed, output, controller, target_kw)
                for seed in (42, 43) for controller in ("afap", "mpc")]
        write_csv(results / "metrics.csv", rows)
