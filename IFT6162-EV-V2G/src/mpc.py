"""Load-leveling MPC for the parking lot's single transformer."""

from time import perf_counter

import numpy as np
from scipy.optimize import linprog

from observations import HORIZON, OBSERVATION_SIZE, SLOT_WIDTH, SLOTS, encode_observation


class LoadLevelingMPC:
    def __init__(self, target_kw, horizon=10, shortfall_weight=100):
        if not 1 <= horizon <= HORIZON:
            raise ValueError(f"Use a horizon between 1 and {HORIZON}.")
        self.target_kw = target_kw
        self.horizon = horizon
        self.shortfall_weight = shortfall_weight

    def get_action(self, env):
        return self.action_from_observation(encode_observation(env, self.target_kw))

    def action_from_observation(self, observation, tariffs=None):
        """Plan in kW, then return the first normalized action per charger."""
        observation = np.asarray(observation, dtype=float)
        if observation.shape != (OBSERVATION_SIZE,) or not np.isfinite(observation).all():
            raise ValueError("Expected one finite shared observation vector.")
        slots = observation[:SLOTS * SLOT_WIDTH].reshape(SLOTS, SLOT_WIDTH)
        step, steps_left, dt, background, export_limit, ev_target = observation[-HORIZON-6:-HORIZON]
        horizon = min(self.horizon, int(steps_left))
        limits = observation[-HORIZON:]
        action = np.zeros(SLOTS)
        connected = np.flatnonzero(slots[:, 0])
        if not connected.size:
            feasible = export_limit <= background <= limits[0]
            self.last_solve = dict(status="idle" if feasible else "infeasible",
                                   solver_runtime_s=0.0, objective=None, infeasible=not feasible)
            return action

        # Variables are EV power, tracking error, departure shortfall, and |EV power|.
        n = len(connected)
        tracking_start = n * horizon
        shortfall_start = tracking_start + horizon
        throughput_start = shortfall_start + n
        size = throughput_start + tracking_start
        objective = np.zeros(size)
        objective[tracking_start:shortfall_start] = dt
        objective[shortfall_start:throughput_start] = self.shortfall_weight
        objective[throughput_start:] = 0.01 * dt
        if tariffs is not None:
            buy, sell = tariffs
            if not np.isfinite(tariffs).all() or buy < sell:
                raise ValueError("The cost LP requires finite tariffs with buy >= sell.")
            objective[:tracking_start] = (buy + sell) * dt / 2
            objective[tracking_start:shortfall_start] = 0
            objective[throughput_start:] = ((buy - sell) / 2 + 1e-6) * dt
        bounds = []
        lhs, rhs = [], []

        for j, i in enumerate(connected):
            _, current, capacity, reserve, desired, remaining, charge, discharge, _, _ = slots[i]
            remaining = int(remaining)
            active = min(remaining, horizon)
            bounds.extend([(-discharge, charge)] * active + [(0, 0)] * (horizon - active))
            energy = np.zeros(size)
            # If the EV arrives below its reserve, allow idle and prevent further depletion.
            reserve = min(reserve, current)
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
            target = desired - max(0, remaining - horizon) * charge * dt
            departure = -energy
            departure[shortfall_start + j] = -1
            lhs.append(departure)
            rhs.append(current - target)

        for k in range(horizon):
            total = np.zeros(size)
            total[k:tracking_start:horizon] = 1
            lhs.extend([total, -total])
            rhs.extend([limits[k] - background, background - export_limit])
            above, below = total.copy(), -total
            above[tracking_start + k] = below[tracking_start + k] = -1
            lhs.extend([above, below])
            rhs.extend([ev_target, -ev_target])

        bounds.extend([(0, None)] * (size - tracking_start))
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
