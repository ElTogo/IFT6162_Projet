"""Sparse residential dispatch for daily peak targets and hindsight bounds."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix, vstack


@dataclass(frozen=True)
class Session:
    station: int
    start: int
    stop: int
    energy: float
    reserve: float
    capacity: float
    charge_kw: float
    discharge_kw: float


def schedule(sessions, offsets_kw, day_index, import_kw, export_kw, hours, target_kw,
             *, hindsight=False, carry_kw=None, hedge_kw=0, maximize_day=None):
    """Positive power charges EVs. Offsets are relative to the baseline daily peaks."""
    horizon = len(offsets_kw)
    day_count = int(day_index[-1]) + 1
    active = sum(session.stop - session.start for session in sessions)
    # Power, battery energy, absolute power, daily target slack and peak increase.
    miss = 3 * active
    increase = miss + day_count
    hedge = increase + day_count
    size = hedge + (horizon if hedge_kw else 0)
    lower, upper = np.zeros(size), np.full(size, np.inf)
    if carry_kw is not None:
        lower[miss:increase] = np.maximum(0, carry_kw + target_kw)
        lower[increase:hedge] = np.maximum(0, carry_kw)
    if maximize_day is not None:
        lower[miss + maximize_day] = -np.inf
    rows, cols, coeffs, lb, ub = [], [], [], [], []

    def constraint(terms, lo=-np.inf, hi=np.inf):
        for col, value in terms:
            rows.append(len(lb))
            cols.append(col)
            coeffs.append(value)
        lb.append(lo)
        ub.append(hi)

    ports = [[] for _ in range(horizon)]
    indices = []
    p = 0
    for session in sessions:
        indices.append((session, p))
        for k in range(session.start, session.stop):
            e, a = active + p, 2 * active + p
            lower[p], upper[p] = -session.discharge_kw, session.charge_kw
            lower[e], upper[e] = session.reserve, session.capacity
            terms = [(e, 1), (p, -hours)]
            if k == session.start:
                constraint(terms, session.energy, session.energy)
            else:
                constraint(terms + [(e - 1, -1)], 0, 0)
            constraint([(p, 1), (a, -1)], hi=0)
            constraint([(p, -1), (a, -1)], hi=0)
            ports[k].append((p, 1))
            p += 1
    big_m = max(1.0, float(np.max(import_kw)) + target_kw, float(np.max(lower[miss:increase])))
    if hindsight:
        lower = np.r_[lower, np.zeros(day_count)]
        upper = np.r_[upper, np.ones(day_count)]
    for k, day in enumerate(day_index):
        constraint(ports[k], export_kw[k], import_kw[k])
        constraint(ports[k] + [(miss + day, -1)], hi=-target_kw - offsets_kw[k])
        constraint(ports[k] + [(increase + day, -1)], hi=-offsets_kw[k])
        if hedge_kw:
            constraint(ports[k] + [(hedge + k, -1)], hi=-hedge_kw)
    if hindsight:
        for day in range(day_count):
            constraint([(miss + day, 1), (size + day, -big_m)], hi=0)
        size += day_count
    matrix = coo_matrix((coeffs, (rows, cols)), shape=(len(lb), size)).tocsr()
    lb, ub = np.array(lb), np.array(ub)
    throughput = np.zeros(size)
    throughput[2 * active:miss] = hours
    loss = np.zeros(size)
    loss[increase:increase + day_count] = 1

    if hindsight:
        failed = np.zeros(size)
        failed[-day_count:] = 1
        options = {"time_limit": 60}
        result = milp(failed, integrality=failed, bounds=Bounds(lower, upper),
                      constraints=LinearConstraint(matrix, lb, ub), options=options)
        if not result.success:
            raise RuntimeError(f"Could not certify the hindsight day count: {result.message}")
        matrix = vstack([matrix, failed[None, :]], format="csr")
        lb, ub = np.r_[lb, -np.inf], np.r_[ub, round(result.fun)]
        result = milp(loss, integrality=failed, bounds=Bounds(lower, upper),
                      constraints=LinearConstraint(matrix, lb, ub), options=options)
        if not result.success:
            raise RuntimeError(f"Could not certify the minimum hindsight peak increase: {result.message}")
        matrix = vstack([matrix, loss[None, :]], format="csr")
        result = milp(throughput, integrality=failed, bounds=Bounds(lower, upper),
                      constraints=LinearConstraint(matrix, np.r_[lb, -np.inf],
                                                   np.r_[ub, result.fun + 1e-7]), options=options)
    else:
        objective = loss + 0.001 * throughput
        objective[miss:increase] = 100
        if hedge_kw:
            objective[hedge:] = 5 * hours
        if maximize_day is not None:
            objective.fill(0)
            objective[miss + maximize_day] = 1
        equality = lb == ub
        finite_lower = np.isfinite(lb) & ~equality
        finite_upper = np.isfinite(ub) & ~equality
        result = linprog(objective,
                         A_ub=vstack([matrix[finite_upper], -matrix[finite_lower]], format="csr"),
                         b_ub=np.r_[ub[finite_upper], -lb[finite_lower]],
                         A_eq=matrix[equality], b_eq=lb[equality],
                         bounds=np.column_stack((lower, upper)), method="highs")
    if not result.success:
        raise RuntimeError(f"Daily peak optimization failed: {result.message}")
    return [(session, result.x[p:p + session.stop - session.start]) for session, p in indices]
