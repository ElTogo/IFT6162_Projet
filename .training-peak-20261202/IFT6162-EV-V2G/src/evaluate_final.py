"""Evaluate the frozen commuter controllers and export the project website data."""

import json
from argparse import ArgumentParser
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from ev2gym.baselines.heuristics import ChargeAsFastAsPossible

from commute import apply_commute
from environment import CONFIG, PROJECT, RESULTS, make_environment
from hydro_demand import HydroDemand, QUEBEC
from metrics import quebec_peaks, record_step, summarize_episode, write_csv
from mpc_teacher import MPCTeacher
from observations import encode_observation
from policy import load_policy
from safety_filter import filter_action


def evaluate(env, seed, scenario, hydro, controller, policy, config):
    env.reset(seed=seed)
    apply_commute(env, seed)
    teacher = MPCTeacher("grid_peak", station_count=20, hard_departure=True)
    afap = ChargeAsFastAsPossible()
    rows = []
    for _ in range(env.simulation_length):
        started = perf_counter()
        diagnostics = {}
        status = None
        if controller == "afap":
            action, diagnostics = filter_action(env, afap.get_action(env), protect_departure=True)
        else:
            obs = encode_observation(env, 70, hydro=hydro)
            if controller == "mpc":
                action = teacher.get_action(obs)
                status = teacher.last_solve["status"]
                action, diagnostics = filter_action(env, action, protect_departure=True)
            else:
                action, diagnostics = policy.action_for_observation(env, obs, commute=True)
        decision_s = perf_counter() - started
        if not env.action_space.contains(action):
            raise RuntimeError(f"Invalid action from {controller} for seed {seed}.")
        started = perf_counter()
        row = record_step(env, action, decision_s, hydro=hydro)
        step_s = perf_counter() - started
        soc = [value for value in json.loads(row["ev_soc"]) if value is not None]
        if any(not 0 <= value <= 1 + 1e-9 for value in soc):
            raise RuntimeError(f"Invalid SoC for {controller}, seed {seed}.")
        hours = env.timescale / 60
        assert np.isclose((row["ev_import_kwh"] - row["ev_export_kwh"]) / hours, row["ev_power_kw"])
        rows.append(dict(controller=controller, seed=seed, scenario=scenario, config=config,
                         simulator_and_metrics_s=step_s, mpc_status=status, **row, **diagnostics))
    if not rows[-1]["terminated"] or rows[-1]["truncated"]:
        raise RuntimeError(f"Incomplete episode for {controller}, seed {seed}.")
    metrics = summarize_episode(rows)
    peak = next(day for day in quebec_peaks(rows, hydro) if day["quebec_date"] == scenario)
    metrics.update(config=config, **peak,
                   failed_solves=sum(row["mpc_status"] not in (None, "optimal", "idle") for row in rows),
                   export_violation_kwh=sum(
                       max(0, low - power) * hours for row in rows
                       for low, power in zip(json.loads(row["transformer_export_limit_kw"]),
                                             json.loads(row["transformer_power_kw"]), strict=True)),
                   recovery_intervals=sum(row.get("departure_recovery_mpc", False) for row in rows))
    if controller == "policy":
        for field in ("inference_runtime_s", "filter_runtime_s"):
            metrics["mean_" + field.removesuffix("_s") + "_ms"] = 1000 * np.mean([row[field] for row in rows])
    return rows, metrics


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    args = parser.parse_args()
    hydro = HydroDemand.from_archive(args.archive.resolve())
    root = PROJECT / "data/grid_peak_commute_20"
    models = PROJECT / "models/grid_peak_commute_20"
    checkpoint = models / "policy_best.pt"
    metadata = json.loads((models / "training_config.json").read_text(encoding="utf-8"))
    manifest_path = RESULTS / "frozen_test_config.json"
    if manifest_path.exists():
        frozen = json.loads(manifest_path.read_text(encoding="utf-8"))
        starts = [(case["seed"], case["date"]) for case in frozen["seeds"]]
    else:
        with np.load(root / "test/mpc.npz") as split:
            cases = sorted(set(zip(split["seed"].tolist(), split["scenario_id"].tolist())))
        starts = [(seed, case.rsplit("_", 1)[-1]) for seed, case in cases]
    blocked = set(metadata["train"]["seeds"] + metadata["validation"]["seeds"])
    if blocked & {seed for seed, _ in starts}:
        raise ValueError("Test seeds overlap training or validation.")
    config = "commute20_tr100"
    torch.set_num_threads(1)
    policy = load_policy(checkpoint)
    with np.load(models / "normalizer.npz") as normalization:
        for key in ("mean", "scale"):
            np.testing.assert_array_equal(normalization[key], getattr(policy, key).numpy())
    manifest = dict(config=config, stations=20, transformer_kw=100, transformer_count=1,
                    checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
                    base_config_sha256=sha256(CONFIG.read_bytes()).hexdigest(),
                    seeds=[dict(seed=seed, date=date) for seed, date in starts])
    env = make_environment(starts[0][0], start=datetime.fromisoformat(starts[0][1]).replace(hour=5),
                           stations=20)
    trajectory_dir = RESULTS / "trajectories"
    trajectory_dir.mkdir(exist_ok=True)
    summary = {controller: [] for controller in ("afap", "mpc", "policy")}
    traces = {}
    try:
        for seed, date in starts:
            env.sim_starting_date = datetime.fromisoformat(date).replace(hour=5)
            traces[date] = {}
            for controller in summary:
                rows, result = evaluate(env, seed, date, hydro, controller, policy, config)
                summary[controller].append(result)
                write_csv(trajectory_dir / f"{controller}_commute20_seed_{seed}.csv", rows)
                traces[date][controller] = [
                    [datetime.fromisoformat(row["quebec_interval"]).astimezone(QUEBEC).strftime("%H:%M"),
                     round(float(row["p_grid_kw"]), 3), round(float(row["p_limit_kw"]), 3),
                     round(float(row["ev_power_kw"]), 3), float(row["quebec_demand_mw"])]
                    for row in rows if row["quebec_date"] == date
                ]
            print(f"Evaluated three controllers for seed {seed}, {date}.", flush=True)
    finally:
        env.close()
    for controller, rows in summary.items():
        write_csv(RESULTS / f"metrics_{controller}.csv", rows)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    assets = PROJECT.parent / "website/assets"
    assets.mkdir(parents=True, exist_ok=True)
    (assets / "results.js").write_text("window.projectResults = " +
        json.dumps(dict(config=manifest, metrics=summary, traces=traces), separators=(",", ":")) + ";\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
