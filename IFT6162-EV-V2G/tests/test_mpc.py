"""Small, analytically checkable HiGHS problems using the shared vector."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mpc_teacher import MPCTeacher
from observations import HORIZON, OBSERVATION_SIZE, SLOT_WIDTH, SLOTS


class MPCTests(unittest.TestCase):
    def setUp(self):
        self.teacher = MPCTeacher()
        self.obs = np.zeros(OBSERVATION_SIZE)
        self.slot = self.obs[2 * SLOT_WIDTH:3 * SLOT_WIDTH]
        # Occupancy, energy, capacity, reserve, target, steps, EV limits, ratings.
        self.slot[:] = [1, 25, 40, 5, 25, 2, 10, 8, 20, 16]
        self.obs[SLOTS * SLOT_WIDTH:-HORIZON] = [0, 2, 0.25, 50, -100, 0]
        self.obs[-HORIZON:-HORIZON + 2] = [100, 100]

    def test_first_action_anticipates_announced_derating(self):
        self.slot[4] = 27.5  # 2.5 kWh requires 10 kW over one interval.
        self.obs[-HORIZON + 1] = 50  # The next interval has no headroom.

        action = self.teacher.get_action(self.obs)

        expected = np.zeros(SLOTS)
        expected[2] = 10 / 20
        np.testing.assert_allclose(action, expected)
        self.assertEqual(self.teacher.last_solve["status"], "optimal")
        self.assertGreaterEqual(self.teacher.last_solve["solver_runtime_s"], 0)
        self.assertTrue(np.isfinite(self.teacher.last_solve["objective"]))

    def test_charge_respects_battery_capacity(self):
        self.slot[1] = 39.5
        self.obs[105] = 30
        action = self.teacher.get_action(self.obs)
        self.assertAlmostEqual(action[2], 2 / 20)  # Room for 0.5 kWh.

    def test_spare_capacity_on_another_transformer_cannot_serve_departure(self):
        self.slot[4:6] = [27.5, 1]
        self.obs[-HORIZON] = 50
        mapping = np.zeros(SLOTS)
        mapping[5:] = 1
        second = np.r_[0, -100, np.full(HORIZON, 100)]
        observation = np.r_[self.obs, mapping, second]
        np.testing.assert_array_equal(self.teacher.get_action(observation), np.zeros(SLOTS))
        self.assertEqual(self.teacher.last_solve["status"], "optimal")
        self.assertAlmostEqual(self.teacher.last_solve["objective"], 250)
        observation[OBSERVATION_SIZE + 2] = 1
        self.assertAlmostEqual(self.teacher.get_action(observation)[2], 10 / 20)

    def test_announced_derating_applies_to_the_assigned_transformer(self):
        self.slot[4] = 27.5
        mapping = np.ones(SLOTS)
        second = np.r_[50, -100, 100, 50, np.zeros(HORIZON - 2)]
        observation = np.r_[self.obs, mapping, second]
        self.assertAlmostEqual(self.teacher.get_action(observation)[2], 10 / 20)

    def test_discharge_respects_reserve_and_direction_rating(self):
        self.slot[1:5] = [25, 40, 24, 24]
        self.obs[105] = -30
        action = self.teacher.get_action(self.obs)
        self.assertAlmostEqual(action[2], -4 / 16)  # Only 1 kWh above reserve.

    def test_dispatch_respects_transformer_export_limit(self):
        self.slot[1:5] = [25, 40, 5, 5]
        self.obs[103:106] = [2, -1, -20]
        action = self.teacher.get_action(self.obs)
        self.assertAlmostEqual(action[2], -3 / 16)

    def test_idle_status_replaces_previous_solve_diagnostics(self):
        self.teacher.get_action(self.obs)
        self.slot[:] = 0
        np.testing.assert_array_equal(self.teacher.get_action(self.obs), np.zeros(SLOTS))
        self.assertEqual(self.teacher.last_solve, dict(
            status="idle", solver_runtime_s=0.0, objective=None, infeasible=False,
        ))
        self.obs[-HORIZON] = 40
        np.testing.assert_array_equal(self.teacher.get_action(self.obs), np.zeros(SLOTS))
        self.assertTrue(self.teacher.last_solve["infeasible"])

    def test_rejects_wrong_observation_and_nonconvex_tariff(self):
        with self.assertRaisesRegex(ValueError, "finite shared observation"):
            self.teacher.get_action(self.obs[:-1])
        self.obs[103] = np.nan
        with self.assertRaisesRegex(ValueError, "finite shared observation"):
            self.teacher.get_action(self.obs)
        self.obs[103] = 50
        with self.assertRaisesRegex(ValueError, "buy >= sell"):
            MPCTeacher("cost").get_action(np.append(self.obs, [0.10, 0.30]))
