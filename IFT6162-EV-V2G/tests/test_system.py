"""Closed-loop integration checks using the real EV2Gym parking lot."""

import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baselines import run_episode
from dataset import load_datasets
from environment import make_environment
from generate_dataset import save_split
from metrics import read_csv, summarize_episode
from observations import OBSERVATION_SIZE, SLOT_WIDTH, SLOTS
from plot_results import plot_power, plot_summary
from policy import Policy, load_policy
from run_mpc import rollout
from train import epoch_loss


class MPCSystemTests(unittest.TestCase):
    def setUp(self):
        self.output = Path(self.enterContext(TemporaryDirectory()))
        self.addCleanup(os.chdir, Path.cwd())

    def check_rollout(self, episode, observation_size):
        self.assertEqual(len(episode), 112)
        for step, (obs, action, row) in enumerate(episode):
            self.assertEqual(row["step"], step)
            self.assertEqual(obs.shape, (observation_size,))
            self.assertEqual(action.shape, (SLOTS,))
            self.assertTrue(np.isfinite(obs).all())
            self.assertTrue(np.all(np.abs(action) <= 1))
            empty = obs[:SLOTS * SLOT_WIDTH:SLOT_WIDTH] == 0
            self.assertFalse(action[empty].any())
            self.assertIn(row["status"], ("optimal", "idle"))
            self.assertFalse(row["infeasible"])
            self.assertGreaterEqual(row["teacher_runtime_s"], row["solver_runtime_s"])
            if row["status"] == "optimal":
                self.assertTrue(np.isfinite(row["objective"]))
        self.assertTrue(episode[-1][2]["terminated"])
        self.assertFalse(episode[-1][2]["truncated"])
        self.assertGreater(episode[-1][2]["battery_degradation"], 0)

    def test_hydro_replay_mpc_and_afap_share_the_same_scenario(self):
        afap = run_episode(43, self.output, "afap", 70)
        mpc = run_episode(43, self.output, "mpc", 70)
        afap_rows = read_csv(self.output / "afap_seed_43.csv")
        mpc_rows = read_csv(self.output / "mpc_seed_43.csv")
        for metrics, rows in ((afap, afap_rows), (mpc, mpc_rows)):
            self.assertEqual(metrics, summarize_episode(rows))
            self.assertTrue(metrics["complete"])
            self.assertEqual(metrics["steps"], 112)
        for key in ("scenario", "seed", "departures"):
            self.assertEqual(afap[key], mpc[key])
        for baseline, controlled in zip(afap_rows, mpc_rows, strict=True):
            self.assertEqual(baseline["p_limit_kw"], controlled["p_limit_kw"])
            self.assertAlmostEqual(
                float(baseline["p_grid_kw"]) - float(baseline["ev_power_kw"]),
                float(controlled["p_grid_kw"]) - float(controlled["ev_power_kw"]),
            )
        self.assertGreater(afap["transformer_overload_kwh"], 0)
        self.assertAlmostEqual(mpc["transformer_overload_kwh"], 0)
        self.assertLess(mpc["mean_deviation_kw"], afap["mean_deviation_kw"])

        plot_power(mpc_rows, self.output / "power.png")
        plot_summary([afap, mpc], self.output / "summary.png")
        for name in ("power.png", "summary.png"):
            self.assertEqual((self.output / name).read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_cost_teacher_completes_an_episode_with_solver_diagnostics(self):
        env = make_environment(43)
        self.addCleanup(env.close)
        episode = list(rollout(env, 43, objective="cost"))
        self.check_rollout(episode, OBSERVATION_SIZE + 2)
        self.assertEqual({row["status"] for _, _, row in episode}, {"idle", "optimal"})

    def test_real_mpc_labels_train_and_reload_a_policy(self):
        env = make_environment(100)
        self.addCleanup(env.close)
        train_episode = list(rollout(env, 100, target_kw=55))
        val_episode = list(rollout(env, 117, target_kw=70))
        for episode in (train_episode, val_episode):
            self.check_rollout(episode, OBSERVATION_SIZE)
        train_actions = np.stack([action for _, action, _ in train_episode])
        self.assertTrue((train_actions > 0).any())
        self.assertTrue((train_actions < 0).any())

        save_split("train", train_episode, self.output)
        save_split("val", val_episode, self.output)
        train, val = load_datasets(self.output / "train" / "mpc.npz",
                                   self.output / "val" / "mpc.npz")
        self.assertEqual((len(train), len(val)), (112, 112))
        self.assertEqual(train.tensors[0].dtype, torch.float32)
        torch.manual_seed(42)
        policy = Policy()
        policy.fit_normalization(train.tensors[0])
        optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
        loss = epoch_loss(policy, DataLoader(train, batch_size=64), nn.MSELoss(), optimizer)
        self.assertTrue(np.isfinite(loss))

        checkpoint = self.output / "policy.pt"
        torch.save(policy.state_dict(), checkpoint)
        reloaded = load_policy(checkpoint)
        with torch.inference_mode():
            observations = val.tensors[0]
            actions = reloaded(observations)
            torch.testing.assert_close(actions, policy(observations))
        self.assertEqual(actions.shape, (112, SLOTS))
        self.assertTrue(torch.all(torch.abs(actions) <= 1))
