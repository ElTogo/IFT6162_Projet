"""Decision-time features shared by the load-leveling MPC and learned policy."""

import numpy as np


SLOTS = 10
HORIZON = 10
SLOT_WIDTH = 10
OBSERVATION_SIZE = SLOTS * SLOT_WIDTH + 6 + HORIZON


def encode_observation(env, target_kw):
    """Return the fixed-width float64 vector documented in feature_schema.md."""
    stations = env.charging_stations
    if len(stations) != SLOTS or any(cs.n_ports != 1 for cs in stations):
        raise ValueError("The schema requires 10 charging stations with one port each.")

    step = env.current_step
    steps_left = env.simulation_length - step
    if steps_left <= 0:
        raise ValueError("Encode observations before an episode ends.")
    transformer, = env.transformers
    slots = np.zeros((SLOTS, SLOT_WIDTH))
    for i, station in enumerate(stations):
        ev = station.evs_connected[0]
        if ev is None:
            continue
        charge_rating = station.get_max_power()
        discharge_rating = -station.get_min_power()
        discharge = np.minimum(discharge_rating, -ev.max_discharge_power)
        slots[i] = (
            1, ev.current_capacity, ev.battery_capacity, ev.min_battery_capacity,
            ev.desired_capacity, ev.time_of_departure - step + 1,
            np.minimum(charge_rating, ev.max_ac_charge_power),
            discharge if env.config["v2g_enabled"] else 0,
            charge_rating, discharge_rating,
        )

    horizon = min(steps_left, HORIZON)
    limits = np.zeros(HORIZON)
    limits[:horizon] = transformer.get_power_limits(step, horizon)
    limits[0] = transformer.max_power[step]
    background_kw = transformer.inflexible_load[step] + transformer.solar_power[step]
    ev_power_target_kw = target_kw - background_kw
    context = (step, steps_left, env.timescale / 60, background_kw,
               transformer.min_power[step], ev_power_target_kw)
    observation = np.concatenate((slots.ravel(), context, limits))
    if not np.isfinite(observation).all():
        raise ValueError("Observation contains a missing or non-finite value.")
    return observation
