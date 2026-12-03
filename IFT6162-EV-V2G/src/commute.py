"""Seeded weekday workplace charging sessions."""

from copy import deepcopy
from datetime import timedelta

import numpy as np
from observations import SLOTS


def commute_directory(stations):
    return "grid_peak_commute" if stations == SLOTS else f"grid_peak_commute_{stations}"


def apply_commute(env, seed):
    """Replace arrivals after reset while retaining EV2Gym's vehicle specs."""
    rng = np.random.default_rng(seed)
    templates = env.EVs_profiles
    start = env.sim_starting_date
    interval = timedelta(minutes=env.timescale)
    end = start + env.simulation_length * interval
    day = start.replace(hour=0, minute=0, second=0, microsecond=0)
    profiles = []
    while day < end:
        morning = day.replace(hour=8)
        evening = day.replace(hour=17)
        next_day = day + timedelta(days=1)
        if day.weekday() < 5 and start < morning < evening <= end:
            for location, station in enumerate(env.charging_stations):
                for _ in range(station.n_ports):
                    ev = deepcopy(templates[rng.integers(len(templates))])
                    capacity = ev.battery_capacity
                    ev.battery_capacity_at_arrival = max(0, capacity - rng.uniform(1, 20))
                    ev.desired_capacity = 0.70 * capacity
                    ev.location = location
                    ev.id = len(profiles)
                    while True:
                        arrival, departure = np.rint(
                            rng.normal([(morning - start) / interval, (evening - start) / interval],
                                       timedelta(hours=1) / interval)
                        ).astype(int)
                        if (0 < arrival < departure <= env.simulation_length
                                and day <= start + arrival * interval
                                and start + departure * interval < next_day):
                            break
                    ev.time_of_arrival = int(arrival)
                    ev.time_of_departure = int(departure) - 1
                    ev.reset()
                    profiles.append(ev)
        day += timedelta(days=1)
    env.EVs_profiles = sorted(profiles, key=lambda ev: ev.time_of_arrival)
