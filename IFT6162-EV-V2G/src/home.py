"""Seeded residential plug-in sessions with a continuous emergency reserve."""

from copy import deepcopy
from datetime import timedelta

import numpy as np


HOME_MIN_SOC = 0.60
# Leave a margin above the minimum for numerical tolerance.
HOME_RESERVE_MARGIN = 0.0001


def home_directory(stations, days):
    return f"grid_peak_home_{stations}_{days}d"


def apply_home(env, seed, *, min_soc=HOME_MIN_SOC):
    if not 0 < min_soc < 1 - HOME_RESERVE_MARGIN:
        raise ValueError("Invalid home minimum SoC.")
    rng = np.random.default_rng(seed)
    templates = env.EVs_profiles
    start = env.sim_starting_date
    step = timedelta(minutes=env.timescale)
    end = start + env.simulation_length * step
    profiles = []
    for location, station in enumerate(env.charging_stations):
        if station.n_ports != 1:
            raise ValueError("The home scenario requires one port per home.")
        template = templates[rng.integers(len(templates))]
        capacity = template.battery_capacity
        reserve = (min_soc + HOME_RESERVE_MARGIN) * capacity
        max_trip_kwh = min(20.0, capacity - reserve)
        if max_trip_kwh < 1:
            raise ValueError("A home EV must have at least 1 kWh above its emergency reserve.")
        arrival, energy = 0, capacity
        day = start.replace(hour=0, minute=0, second=0, microsecond=0)
        sessions = []
        while day < end:
            morning, evening = day.replace(hour=9), day.replace(hour=17)
            if day.weekday() < 5 and start < morning < evening < end and rng.random() < 0.70:
                next_day = day + timedelta(days=1)
                while True:
                    leave, back = (int(round(value)) for value in rng.normal(
                        [(morning - start) / step, (evening - start) / step],
                        timedelta(hours=1) / step))
                    if (arrival < leave < back < env.simulation_length
                            and day <= start + leave * step
                            and start + back * step < next_day):
                        break
                sessions.append((arrival, leave, energy))
                arrival, energy = back, capacity - rng.uniform(1, max_trip_kwh)
            day += timedelta(days=1)
        sessions.append((arrival, env.simulation_length, energy))
        for arrival, departure, energy in sessions:
            ev = deepcopy(template)
            ev.location = location
            ev.time_of_arrival = arrival
            ev.time_of_departure = departure - 1
            ev.battery_capacity_at_arrival = energy
            ev.min_battery_capacity = reserve
            ev.desired_capacity = reserve
            ev.reset()
            profiles.append(ev)

    env.EVs_profiles = sorted(profiles, key=lambda ev: ev.time_of_arrival)
    # EV2Gym spawns scheduled arrivals after a step. Connect the initial fleet now.
    for profile in env.EVs_profiles[:len(env.charging_stations)]:
        ev = deepcopy(profile)
        ev.simulation_length = env.simulation_length
        port = env.charging_stations[ev.location].spawn_ev(ev)
        if not env.lightweight_plots:
            env.port_arrival[f"{ev.location}.{port}"].append((0, ev.time_of_departure + 1))
        env.EVs.append(ev)
    env.total_evs_spawned = len(env.charging_stations)
    env.current_evs_parked = env.total_evs_spawned
