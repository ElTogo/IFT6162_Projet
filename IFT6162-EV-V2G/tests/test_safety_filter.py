import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from safety_filter import filter_action


def charger(transformer=0, ev_limits=(10, 4)):
    ev = None if ev_limits is None else SimpleNamespace(
        max_ac_charge_power=ev_limits[0], max_discharge_power=-ev_limits[1]
    )
    return SimpleNamespace(
        n_ports=1, connected_transformer=transformer, evs_connected=[ev],
        get_max_power=lambda: 20, get_min_power=lambda: -8,
    )


def transformer(load=20, solar=0, lower=-30, upper=30):
    return SimpleNamespace(
        inflexible_load=[load], solar_power=[solar],
        min_power=[lower], max_power=[upper],
    )


def environment(stations, transformers, v2g=True):
    return SimpleNamespace(
        charging_stations=stations, transformers=transformers, current_step=0,
        config={"v2g_enabled": v2g},
    )


class SafetyFilterTests(unittest.TestCase):
    def test_masks_empty_ports_and_clips_directional_capabilities(self):
        env = environment(
            [charger(ev_limits=None), charger(), charger(), charger(ev_limits=(40, 40))],
            [transformer(upper=100)],
        )
        raw = np.array([0.8, 1.5, -1.5, 2.0])
        result, log = filter_action(env, raw)
        np.testing.assert_array_equal(result, [0, 0.5, -0.5, 1])
        np.testing.assert_array_equal(raw, [0.8, 1.5, -1.5, 2.0])
        self.assertEqual(json.loads(log["raw_action"]), raw.tolist())
        self.assertEqual(json.loads(log["filtered_action"]), result.tolist())
        self.assertTrue(log["filter_intervened"])

    def test_import_scaling_is_local_and_preserves_discharge(self):
        env = environment(
            [charger(), charger(), charger(), charger(1)],
            [transformer(load=30, solar=-5, upper=30), transformer(upper=100)],
        )
        action, log = filter_action(env, [0.5, 0.25, -0.5, 0.5])
        np.testing.assert_array_equal(action, [0.3, 0.15, -0.5, 0.5])
        self.assertLessEqual(25 + action[0] * 20 + action[1] * 20 + action[2] * 8, 30)
        self.assertEqual(json.loads(log["filter_unresolved_transformers"]), [])

    def test_export_scaling_and_v2g_disable(self):
        env = environment([charger()], [transformer(load=0, lower=-1)])
        action, _ = filter_action(env, [-0.5])
        self.assertEqual(action[0], -0.125)
        env.config["v2g_enabled"] = False
        np.testing.assert_array_equal(filter_action(env, [-0.5])[0], [0])

    def test_rounding_does_not_exceed_charger_or_import_cap(self):
        env = environment([charger(ev_limits=(5.00012, 4))], [transformer(load=0, upper=5.00008)])
        action, _ = filter_action(env, [1])
        power = round(action[0], 5) * 20
        self.assertLessEqual(power, 5.00008)
        self.assertLessEqual(power, 5.00012)

    def test_flags_exogenous_overload_without_reversing_a_command(self):
        env = environment([charger()], [transformer(load=40, upper=30)])
        result, log = filter_action(env, [0.5])
        np.testing.assert_array_equal(result, [0])
        self.assertTrue(log["filter_intervened"])
        self.assertEqual(json.loads(log["filter_unresolved_transformers"]), [0])

    def test_valid_action_passes_through_and_nonfinite_input_is_rejected(self):
        env = environment([charger()], [transformer()])
        result, log = filter_action(env, [0.123456])
        np.testing.assert_array_equal(result, [0.123456])
        self.assertFalse(log["filter_intervened"])
        with self.assertRaisesRegex(ValueError, "finite action"):
            filter_action(env, [np.nan])
        with self.assertRaisesRegex(ValueError, "one finite action"):
            filter_action(env, [])


if __name__ == "__main__":
    unittest.main()
