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
        first_arrival = ceil((day.replace(hour=7) - start) / interval)
        last_arrival = (day.replace(hour=9) - start) // interval
        first_departure = ceil((day.replace(hour=15) - start) / interval)
        last_departure = (day.replace(hour=18) - start) // interval
        if day.weekday() < 5 and 0 < first_arrival and last_departure <= env.simulation_length:
            for location, station in enumerate(env.charging_stations):
                for _ in range(station.n_ports):
                    ev = deepcopy(templates[rng.integers(len(templates))])
                    capacity = ev.battery_capacity
                    ev.battery_capacity_at_arrival = max(0, capacity - rng.uniform(1, 20))
                    ev.desired_capacity = 0.70 * capacity
                    ev.location = location
                    ev.id = len(profiles)
                    ev.time_of_arrival = int(rng.integers(first_arrival, last_arrival + 1))
                    ev.time_of_departure = int(rng.integers(first_departure, last_departure + 1)) - 1
                    ev.reset()
                    profiles.append(ev)
        day += timedelta(days=1)
    env.EVs_profiles = sorted(profiles, key=lambda ev: ev.time_of_arrival)
