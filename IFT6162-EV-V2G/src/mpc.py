"""Parking-lot MPC with site-wide tracking and local transformer limits."""

from time import perf_counter

import numpy as np
from scipy.optimize import linprog

from observations import HORIZON, SLOT_WIDTH, SLOTS, base_observation_size, encode_observation


class LoadLevelingMPC:
    def __init__(self, target_kw, horizon=HORIZON, shortfall_weight=100):
        if not 1 <= horizon <= HORIZON:
            raise ValueError(f"Use a horizon between 1 and {HORIZON}.")
        self.target_kw = target_kw
        self.horizon = horizon
        self.shortfall_weight = shortfall_weight

    def get_action(self, env):
        return self.action_from_observation(
            encode_observation(env, self.target_kw), station_count=len(env.charging_stations)
        )

    def action_from_observation(self, observation, tariffs=None, *, station_count=SLOTS,
                                grid_peak=False, hard_departure=False):
        """Plan in kW, then return the first normalized action per charger."""
        observation = np.asarray(observation, dtype=float)
        base_size = base_observation_size(station_count)
        grid_offsets_kw = None
        if grid_peak:
            if observation.ndim != 1 or observation.size < base_size + HORIZON + 1:
                raise ValueError("Grid peak mode requires the Hydro-Québec forecast.")
            grid = observation[-(HORIZON + 1):]
            if not np.isfinite(grid).all() or grid[0] != int(grid[0]) or not 1 <= grid[0] <= HORIZON:
                raise ValueError("Invalid Hydro-Québec forecast horizon.")
            grid_offsets_kw = 1000 * grid[1:]
            observation = observation[:-(HORIZON + 1)]
            if tariffs is not None:
                raise ValueError("Choose either the grid peak or cost objective.")
        if (observation.ndim != 1 or observation.size < base_size
                or not np.isfinite(observation).all()):
            raise ValueError("Expected one finite shared observation vector.")
        slot_end = station_count * SLOT_WIDTH
        slots = observation[:slot_end].reshape(station_count, SLOT_WIDTH)
        limit_start = base_size - HORIZON
        _, steps_left, dt, background, export_limit, ev_target = observation[slot_end:limit_start]
        horizon = min(self.horizon, int(steps_left))
        if grid_peak:
            horizon = min(horizon, int(grid[0]))
        first_transformer = np.r_[background, export_limit, observation[limit_start:base_size]]
        transformers = first_transformer[None, :]
        assignments = np.zeros(station_count, dtype=int)
        extension = observation[base_size:]
        if extension.size:
            extra_limits = extension[station_count:]
            if not extra_limits.size or extra_limits.size % (HORIZON + 2):
                raise ValueError("Invalid multi-transformer observation length.")
            transformers = np.vstack((transformers, extra_limits.reshape(-1, HORIZON + 2)))
            mapping = extension[:station_count]
            if np.any((mapping < 0) | (mapping >= len(transformers)) | (mapping != np.floor(mapping))):
                raise ValueError("Invalid charger-to-transformer assignment.")
            assignments = mapping.astype(int)
        action = np.zeros(station_count)
        connected = np.flatnonzero(slots[:, 0])
        if not connected.size:
            feasible = bool(np.all((transformers[:, 1] <= transformers[:, 0])
                                   & (transformers[:, 0] <= transformers[:, 2])))
            self.last_solve = dict(status="idle" if feasible else "infeasible",
                                   solver_runtime_s=0.0, objective=None, infeasible=not feasible)
            return action

        # Variables are EV power, tracking error, departure shortfall, and |EV power|.
        n = len(connected)
        tracking_start = n * horizon
        shortfall_start = tracking_start + horizon
        throughput_start = shortfall_start + n
        recovery_start = throughput_start + tracking_start
        size = recovery_start + (n if hard_departure else 0)
        objective = np.zeros(size)
        if grid_peak:
            objective[tracking_start] = 1
        else:
            objective[tracking_start:shortfall_start] = dt
        objective[shortfall_start:throughput_start] = self.shortfall_weight
        objective[throughput_start:recovery_start] = 0.01 * dt
        objective[recovery_start:] = self.shortfall_weight
        if tariffs is not None:
            buy, sell = tariffs
            if not np.isfinite(tariffs).all() or buy < sell:
                raise ValueError("The cost LP requires finite tariffs with buy >= sell.")
            objective[:tracking_start] = (buy + sell) * dt / 2
            objective[tracking_start:shortfall_start] = 0
            objective[throughput_start:recovery_start] = ((buy - sell) / 2 + 1e-6) * dt
        bounds = []
        lhs, rhs = [], []

        for j, i in enumerate(connected):
            _, current, capacity, reserve, desired, remaining, charge, discharge, _, _ = slots[i]
            remaining = int(remaining)
            active = min(remaining, horizon)
            bounds.extend([(-discharge, charge)] * active + [(0, 0)] * (horizon - active))
            energy = np.zeros(size)
            # If the EV arrives below its reserve, allow idle and prevent further depletion.
            reserve = min(max(reserve, desired) if hard_departure else reserve, current)
            for k in range(active):
                index = j * horizon + k
                energy[index] = dt
                lhs.extend([energy.copy(), -energy])
                rhs.extend([capacity - current, current - reserve])
                positive, negative = np.zeros(size), np.zeros(size)
                positive[index], negative[index] = 1, -1
                positive[throughput_start + index] = negative[throughput_start + index] = -1
                lhs.extend([positive, negative])
                rhs.extend([0, 0])

            # Leave enough energy to reach the target after the horizon at max charge.
            # Allow for charging losses and charger command rounding when recovering the floor.
            departure = -energy
            target = desired - max(0, remaining - horizon) * charge * dt
            departure[shortfall_start + j] = -1
            lhs.append(departure)
            rhs.append(current - target)
            if hard_departure and current < desired:
                # Prefer an earlier recovery with spare energy, while keeping the actual
                # departure floor hard even when the buffer is unavailable.
                recovery_steps = max(1, remaining - 2)
                recovery = -energy
                recovery[j * horizon + min(active, recovery_steps):(j + 1) * horizon] = 0
                recovery[recovery_start + j] = -1
                recovery_target = min(capacity, desired + 0.25)
                recovery_target -= max(0, recovery_steps - horizon) * charge * dt
                lhs.append(recovery)
                rhs.append(current - recovery_target)

        transformer_ports = [np.flatnonzero(assignments[connected] == i)
                             for i in range(len(transformers))]
        for k in range(horizon):
            total = np.zeros(size)
            total[k:tracking_start:horizon] = 1
            for data, ports in zip(transformers, transformer_ports, strict=True):
                local = np.zeros(size)
                local[ports * horizon + k] = 1
                lhs.extend([local, -local])
                rhs.extend([data[2 + k] - data[0], data[0] - data[1]])
            if grid_peak:
                # One epigraph variable for the maximum provincial demand plus fleet power.
                total[tracking_start] = -1
                lhs.append(total)
                rhs.append(-grid_offsets_kw[k])
            else:
                above, below = total.copy(), -total
                above[tracking_start + k] = below[tracking_start + k] = -1
                lhs.extend([above, below])
                rhs.extend([ev_target, -ev_target])

        bounds.extend([(0, None)] * (size - tracking_start))
        if hard_departure:
            bounds[shortfall_start:throughput_start] = [(0, 0)] * n
        if grid_peak:
            bounds[tracking_start] = (None, None)
            bounds[tracking_start + 1:shortfall_start] = [(0, 0)] * (horizon - 1)
        started = perf_counter()
        result = linprog(objective, A_ub=lhs, b_ub=rhs, bounds=bounds, method="highs")
        self.last_solve = dict(
            status="optimal" if result.success else f"highs_{result.status}",
            solver_runtime_s=perf_counter() - started, objective=result.fun,
            infeasible=result.status == 2,
        )
        if not result.success:
            return action

        for j, i in enumerate(connected):
            power = result.x[j * horizon]
            if power:
                rating = slots[i, -2] if power > 0 else slots[i, -1]
                action[i] = power / rating
        return np.clip(action, -1, 1)
