"""Instantaneous, sign-preserving feasibility checks for neural policy actions."""

import json

import numpy as np

from observations import charger_power_limits


# EV2Gym rounds normalized commands to five decimal places before dispatch.
ACTION_SCALE = 100_000


def filter_action(env, raw_action, *, protect_departure=False):
    """Return a filtered action and CSV-ready intervention diagnostics.

    Clip to connected EV capabilities, then scale the binding direction
    proportionally on each transformer. Import violations reduce charging
    and export violations reduce discharging. No command reverses direction.

    Transformer checks use commanded kW and current background demand. EV2Gym
    may deliver different power because of battery limits, taper or efficiency,
    including when the estimate relies on V2G to offset charging. Any residual
    command-level violation is logged when sign-preserving reductions cannot
    bring the transformer into bounds.
    """
    stations = env.charging_stations
    raw = np.asarray(raw_action, dtype=float)
    if raw.shape != (len(stations),) or not np.isfinite(raw).all():
        raise ValueError("Expected one finite action per charging station.")
    if any(station.n_ports != 1 for station in stations):
        raise ValueError("The action filter requires one port per station.")

    assignments = np.array([station.connected_transformer for station in stations], dtype=int)
    if np.any((assignments < 0) | (assignments >= len(env.transformers))):
        raise ValueError("Invalid charger-to-transformer assignment.")
    filtered = np.zeros_like(raw)
    ratings = np.zeros_like(raw)
    for i, (request, station) in enumerate(zip(raw, stations, strict=True)):
        ev = station.evs_connected[0]
        if ev is None or request == 0:
            continue
        charge, discharge, charge_rating, discharge_rating = charger_power_limits(
            station, ev, env.config["v2g_enabled"]
        )
        power, rating = (charge, charge_rating) if request > 0 else (discharge, discharge_rating)
        if protect_departure and request < 0:
            headroom = max(0, ev.current_capacity - ev.desired_capacity)
            power = min(power, headroom / (env.timescale / 60))
        if not np.isfinite([power, rating]).all() or not 0 <= power <= rating:
            raise ValueError(f"Invalid power capability for charger {i}.")
        if rating == 0:
            continue
        ratings[i] = rating
        limit = power / rating
        magnitude = min(abs(request), limit)
        if round(magnitude, 5) > limit:
            magnitude = np.floor(limit * ACTION_SCALE) / ACTION_SCALE
        filtered[i] = np.copysign(magnitude, request)

    rounded = np.round(filtered, 5)
    dispatch = rounded * ratings
    residual = []
    step = env.current_step
    for i, transformer in enumerate(env.transformers):
        background = transformer.inflexible_load[step] + transformer.solar_power[step]
        lower, upper = transformer.min_power[step], transformer.max_power[step]
        if not np.isfinite([background, lower, upper]).all() or lower > upper:
            raise ValueError(f"Invalid power bounds or background load for transformer {i}.")
        local = assignments == i
        net = background + dispatch[local].sum()
        if net > upper:
            binding, excess = local & (dispatch > 0), net - upper
        elif net < lower:
            binding, excess = local & (dispatch < 0), lower - net
        else:
            continue
        if binding.any():
            available = np.abs(dispatch[binding]).sum()
            scale = max(0.0, 1.0 - excess / available)
            # Round scaled commands toward zero so EV2Gym rounding does not undo the reduction.
            ticks = np.rint(np.abs(rounded[binding]) * ACTION_SCALE)
            filtered[binding] = np.sign(rounded[binding]) * np.floor(ticks * scale) / ACTION_SCALE
            dispatch[binding] = filtered[binding] * ratings[binding]
        net = background + dispatch[local].sum()
        if net > upper + 1e-9 or net < lower - 1e-9:
            residual.append(i)

    return filtered, dict(
        raw_action=json.dumps(raw.tolist()),
        filtered_action=json.dumps(filtered.tolist()),
        filter_intervened=bool(np.any(filtered != raw)),
        filter_unresolved_transformers=json.dumps(residual),
    )
