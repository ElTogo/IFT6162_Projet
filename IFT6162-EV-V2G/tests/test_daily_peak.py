"""Analytically checkable daily target and hindsight cases."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from daily_peak import Session, schedule


class DailyPeakTests(unittest.TestCase):
    def test_hindsight_can_only_shave_days_with_availability(self):
        sessions = [Session(0, 0, 2, 5, 3, 5, 4, 4)]
        plan = schedule(sessions, np.zeros(4), np.array([0, 0, 1, 1]),
                        np.full(4, 10), np.full(4, -10), 0.25, 1, hindsight=True)
        np.testing.assert_allclose(plan[0][1], [-1, -1])

    def test_online_does_not_trade_the_reserve_for_a_peak_target(self):
        sessions = [Session(0, 0, 2, 3, 3, 5, 4, 4)]
        plan = schedule(sessions, np.zeros(2), np.array([0, 1]),
                        np.full(2, 10), np.full(2, -10), 0.25, 1)
        np.testing.assert_allclose(plan[0][1], [0, 0])

    def test_export_hedge_covers_intervals_below_the_forecast_peak(self):
        sessions = [Session(0, 0, 2, 5, 3, 5, 4, 4)]
        plan = schedule(sessions, np.array([0, -100]), np.array([0, 0]),
                        np.full(2, 10), np.full(2, -10), 0.25, 1, hedge_kw=1.25)
        np.testing.assert_allclose(plan[0][1], [-1.25, -1.25])

    def test_individual_bound_preserves_battery_energy_across_midnight(self):
        sessions = [Session(0, 0, 2, 4, 3, 4, 0, 4)]
        plan = schedule(sessions, np.zeros(2), np.array([0, 1]),
                        np.full(2, 10), np.full(2, -10), 0.25, 1, maximize_day=1)
        np.testing.assert_allclose(plan[0][1], [0, -4])


if __name__ == "__main__":
    unittest.main()
