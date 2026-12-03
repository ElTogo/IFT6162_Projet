"""Decision-time features shared by the load-leveling MPC and learned policy."""

import numpy as np


SLOTS = 10  # Fixed input schema for the existing imitation policy.
HORIZON = 96  # 24 hours at 15 minutes per step.
SLOT_WIDTH = 10


def base_observation_size(station_count):
    return station_count * SLOT_WIDTH + 6 + HORIZON


OBSERVATION_SIZE = base_observation_size(SLOTS)
def grid_peak_observation_size(station_count):
    return base_observation_size(station_count) + HORIZON + 1


GRID_PEAK_SIZE = grid_peak_observation_size(SLOTS)


def charger_power_limits(station, ev, v2g_enabled):
    """Return EV-limited powers and directional charger ratings as kW magnitudes."""
    charge_rating = station.get_max_power()
    discharge_rating = -station.get_min_power()
    return (
        np.minimum(charge_rating, ev.max_ac_charge_power),
        np.minimum(discharge_rating, -ev.max_discharge_power) if v2g_enabled else 0,
        charge_rating, discharge_rating,
    )


def encode_observation(env, target_kw, *, hydro=None, perfect_forecast=False):
    """Return a flat float64 vector for the configured parking-lot layout."""
    stations = env.charging_stations
    if not stations or any(cs.n_ports != 1 for cs in stations):
        raise ValueError("The MPC requires at least one charging station and one port per station.")

    step = env.current_step
    steps_left = env.simulation_length - step
    if steps_left <= 0:
        raise ValueError("Encode observations before an episode ends.")
    slots = np.zeros((len(stations), SLOT_WIDTH))
    for i, station in enumerate(stations):
        ev = station.evs_connected[0]
        if ev is None:
            continue
        departure = getattr(ev, "time_of_departure", None)
        desired = getattr(ev, "desired_capacity", None)
        if departure is None or desired is None:
            raise ValueError(f"Connected charger {i} is missing a departure step or energy target.")
        slots[i] = (
            1, ev.current_capacity, ev.battery_capacity, ev.min_battery_capacity,
            desired, departure - step + 1,
            *charger_power_limits(station, ev, env.config["v2g_enabled"]),
        )

    horizon = min(steps_left, HORIZON)
    transformers = np.zeros((len(env.transformers), HORIZON + 2))
    for data, transformer in zip(transformers, env.transformers, strict=True):
        data[0] = transformer.inflexible_load[step] + transformer.solar_power[step]
        data[1] = transformer.min_power[step]
        announced_limits = np.asarray(transformer.get_power_limits(step, horizon), dtype=float)
        if announced_limits.shape != (horizon,):
            raise ValueError(f"Expected {horizon} transformer import limits from the announced-limit API.")
        data[2:2 + horizon] = announced_limits
        data[2] = transformer.max_power[step]
    background, export_limit = transformers[0, :2]
    ev_power_target_kw = target_kw - transformers[:, 0].sum()
    context = (step, steps_left, env.timescale / 60, background,
               export_limit, ev_power_target_kw)
    parts = [slots.ravel(), context, transformers[0, 2:]]
    if len(transformers) > 1:
        parts.extend(([station.connected_transformer for station in stations],
                      transformers[1:].ravel()))
    if hydro is not None:
        from datetime import timedelta

        from hydro_demand import QUEBEC, utc_time

        start = utc_time(env.sim_starting_date) + timedelta(minutes=step * env.timescale)
        local = start.astimezone(QUEBEC)
        midnight = (local + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        until_midnight = np.ceil((utc_time(midnight) - start) / timedelta(minutes=env.timescale))
        count = min(horizon, int(until_midnight))
        forecast = hydro.perfect_forecast if perfect_forecast else hydro.forecast
        grid = forecast(start, count, env.timescale)
        offsets = np.zeros(HORIZON)
        offsets[:count] = grid - grid.max()
        parts.extend(([count], offsets))
    observation = np.concatenate(parts)
    if not np.isfinite(observation).all():
        raise ValueError("Observation contains a missing or non-finite value.")
    return observation
