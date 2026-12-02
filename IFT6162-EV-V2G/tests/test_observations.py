import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mpc import LoadLevelingMPC
from mpc_teacher import MPCTeacher
from observations import HORIZON, OBSERVATION_SIZE, base_observation_size, encode_observation


class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.ev = SimpleNamespace(
            current_capacity=30, battery_capacity=50, min_battery_capacity=5,
            desired_capacity=40, time_of_departure=3, max_ac_charge_power=11,
            max_discharge_power=-8,
        )
        stations = [
            SimpleNamespace(n_ports=1, evs_connected=[None], get_max_power=lambda: 22,
                            get_min_power=lambda: -20)
            for _ in range(10)
        ]
        stations[3].evs_connected[0] = self.ev
        stations[8].evs_connected[0] = SimpleNamespace(**{**vars(self.ev), "current_capacity": 35})
        transformer = SimpleNamespace(
            inflexible_load=[55, np.nan], solar_power=[-5, np.nan],
            min_power=[-100, np.nan], max_power=[90, np.nan],
            get_power_limits=lambda step, horizon: np.arange(100, 100 - horizon, -1),
        )
        self.env = SimpleNamespace(
            current_step=0, simulation_length=12, timescale=15,
            charging_stations=stations, transformers=[transformer],
            config={"v2g_enabled": True},
        )

    def test_shape_order_and_mask(self):
        observation = encode_observation(self.env, 70)
        self.assertEqual(observation.shape, (OBSERVATION_SIZE,))
        self.assertEqual(OBSERVATION_SIZE, 106 + HORIZON)
        self.assertTrue(np.isfinite(observation).all())
        slots = observation[:100].reshape(10, 10)
        np.testing.assert_array_equal(slots[3], [1, 30, 50, 5, 40, 4, 11, 8, 22, 20])
        self.assertEqual(slots[8, 1], 35)
        np.testing.assert_array_equal(np.flatnonzero(slots[:, 0]), [3, 8])
        self.assertFalse(slots[slots[:, 0] == 0].any())
        np.testing.assert_array_equal(observation[100:107], [0, 12, .25, 50, -100, 20, 90])
        active = min(self.env.simulation_length, HORIZON)
        np.testing.assert_array_equal(observation[107:106 + active], np.arange(99, 100 - active, -1))
        self.assertFalse(observation[106 + active:].any())

    def test_empty_lot_and_end_padding(self):
        for station in self.env.charging_stations:
            station.evs_connected[0] = None
        self.env.simulation_length = 1
        observation = encode_observation(self.env, 70)
        self.assertFalse(observation[:100].any())
        self.assertFalse(observation[107:].any())
        np.testing.assert_array_equal(LoadLevelingMPC(70).get_action(self.env), np.zeros(10))

    def test_rejects_nonfinite_values(self):
        self.ev.max_ac_charge_power = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            encode_observation(self.env, 70)

    def test_missing_departure_information_is_rejected(self):
        self.ev.time_of_departure = None
        with self.assertRaisesRegex(ValueError, "Connected charger 3 is missing"):
            encode_observation(self.env, 70)

    def test_missing_limit_steps_are_rejected(self):
        self.env.transformers[0].get_power_limits = lambda step, horizon: [100]
        with self.assertRaisesRegex(ValueError, "import limits"):
            encode_observation(self.env, 70)

    def test_mpc_and_teacher_use_the_configured_station_count(self):
        self.env.charging_stations = self.env.charging_stations[:4]
        self.env.transformers.append(self.env.transformers[0])
        for i, station in enumerate(self.env.charging_stations):
            station.connected_transformer = i % 2
        observation = encode_observation(self.env, 120)
        self.assertEqual(observation.size, base_observation_size(4) + 4 + HORIZON + 2)
        action = LoadLevelingMPC(120).get_action(self.env)
        self.assertEqual(action.shape, (4,))
        self.assertGreater(action[3], 0)
        np.testing.assert_array_equal(action, MPCTeacher(station_count=4).get_action(observation))

    def test_target_gap_drives_charging_and_discharging(self):
        self.env.charging_stations[8].evs_connected[0] = None
        self.ev.desired_capacity = 25
        mpc = LoadLevelingMPC(70, horizon=1)
        transformer = self.env.transformers[0]
        for load, gap, expected in [(70, 5, 5 / 22), (80, -5, -5 / 20)]:
            transformer.inflexible_load[0] = load
            observation = encode_observation(self.env, 70)
            self.assertEqual(observation[105], gap)
            self.assertAlmostEqual(mpc.action_from_observation(observation)[3], expected)

    def test_deterministic_and_shared_with_teacher(self):
        first = encode_observation(self.env, 70)
        np.testing.assert_array_equal(first, encode_observation(self.env, 70))
        mpc = LoadLevelingMPC(70)
        action = mpc.action_from_observation(first)
        np.testing.assert_array_equal(action, mpc.get_action(self.env))
        self.assertEqual(action.shape, (10,))
        self.assertTrue(np.all(np.abs(action) <= 1))
        self.assertFalse(action[[0, 1, 2, 4, 5, 6, 7, 9]].any())

    def test_teacher_caps_and_infeasibility(self):
        teacher = MPCTeacher()
        transformer = self.env.transformers[0]
        transformer.max_power[0] = 55
        observation = encode_observation(self.env, 70)
        action = teacher.get_action(observation)
        self.assertEqual(teacher.last_solve["status"], "optimal")
        self.assertAlmostEqual(sum(np.where(action >= 0, 22, 20) * action), 5)
        transformer.max_power[0] = 10
        action = teacher.get_action(encode_observation(self.env, 70))
        self.assertTrue(teacher.last_solve["infeasible"])
        np.testing.assert_array_equal(action, np.zeros(10))

    def test_cost_teacher_charges_to_departure_requirement(self):
        self.env.charging_stations[8].evs_connected[0] = None
        self.ev.desired_capacity = 31
        self.ev.time_of_departure = 0
        observation = np.append(encode_observation(self.env, 70), [0.3, 0.1])
        teacher = MPCTeacher("cost")
        action = teacher.get_action(observation)
        self.assertAlmostEqual(action[3], 4 / 22)
        self.assertAlmostEqual(teacher.last_solve["objective"], 0.300001)
