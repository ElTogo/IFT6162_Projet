"""Seeded weekday workplace charging sessions."""

from copy import deepcopy
from datetime import timedelta
from math import ceil

import numpy as np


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
        arrival = ceil((day.replace(hour=9) - start) / interval)
        departure = ceil((day.replace(hour=17) - start) / interval)
        if day.weekday() < 5 and 0 < arrival < departure <= env.simulation_length:
            for location, station in enumerate(env.charging_stations):
                for _ in range(station.n_ports):
                    ev = deepcopy(templates[rng.integers(len(templates))])
                    capacity = ev.battery_capacity
                    commute_kwh = rng.uniform(10, 35) * rng.uniform(0.16, 0.24)
                    home_kwh = rng.uniform(0.55, 0.90) * capacity
                    ev.battery_capacity_at_arrival = max(0, home_kwh - commute_kwh)
                    reserve = max(ev.min_battery_capacity, 0.20 * capacity)
                    ev.desired_capacity = min(capacity, max(ev.battery_capacity_at_arrival,
                                                           commute_kwh + reserve))
                    ev.location = location
                    ev.id = len(profiles)
                    ev.time_of_arrival = arrival
                    ev.time_of_departure = departure - 1
                    ev.reset()
                    profiles.append(ev)
        day += timedelta(days=1)
    env.EVs_profiles = profiles
