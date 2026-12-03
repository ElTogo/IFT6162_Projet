"""Run and report one held-out, closed-loop learned-policy episode."""

import json
from argparse import ArgumentParser
from pathlib import Path
from datetime import date, timedelta
from time import perf_counter

import numpy as np
import torch

from commute import apply_commute, commute_directory

from environment import PROJECT, RESULTS, apply_hydro_demand, make_environment
from hydro_demand import HydroDemand, QUEBEC
from home import HOME_MIN_SOC, apply_home, home_directory
from metrics import quebec_peaks, record_step, summarize_episode, write_csv
from observations import SLOTS, encode_observation
from policy import load_policy


def rollout(env, policy, seed, target_kw, *, hydro=None, commute=False, home=False,
            controller="policy", min_soc=HOME_MIN_SOC):
    env.reset(seed=seed)
    if home and (commute or hydro is None):
        raise ValueError("Home sessions require Hydro-Québec demand and exclude workplace sessions.")
    if hydro is None:
        apply_hydro_demand(env)
    if home:
        apply_home(env, seed, min_soc=min_soc)
    elif commute:
        apply_commute(env, seed)
    rows = []
    for step in range(env.simulation_length):
        started = perf_counter()
        observation = encode_observation(env, target_kw, hydro=hydro)
        if commute or home:
            action, diagnostics = policy.action_for_observation(env, observation, commute=True)
        else:
            action, diagnostics = policy.action_for_observation(env, observation)
        if not env.action_space.contains(action):
            raise RuntimeError(f"Invalid filtered policy action at step {step}.")
        runtime = perf_counter() - started
        row = record_step(env, action, runtime, target_kw=target_kw if hydro is None else None,
                          hydro=hydro)
        rows.append(dict(
            controller=controller, seed=seed, scenario="hydro_quebec_home" if home else "hydro_quebec",
            **row, observation=json.dumps(observation.tolist()), **diagnostics,
        ))
        if row["terminated"] or row["truncated"]:
            break
    if len(rows) != env.simulation_length or not row["terminated"] or row["truncated"]:
        raise RuntimeError(f"Policy episode {seed} did not terminate normally.")
    return rows


def write_summary(metrics, rows, trajectory):
    interventions = sum(row["filter_intervened"] for row in rows)
    unresolved = sum(bool(json.loads(row["filter_unresolved_transformers"])) for row in rows)

    def value(key, precision=3):
        measurement = metrics[key]
        return "Unavailable" if measurement is None else f"{measurement:.{precision}f}"

    summary = f"""# B-T3 closed-loop policy smoke run

Seed **{metrics['seed']}** was excluded from training and validation.
The policy completed **{metrics['steps']}** intervals of
{metrics['sample_period_minutes']:g} minutes on the Hydro-Québec demand replay
with a **{metrics['target_kw']:g} kW** site target.
The CPU checkpoint and its matching training normalizer were loaded in
a fresh process.

| Metric | Result |
|---|---:|
| Net EV energy cost (CAD) | {value('net_energy_cost_cad')} |
| EV departures | {value('departures', 0)} |
| Mean departure satisfaction (0–1) | {value('mean_departure_satisfaction', 4)} |
| Departure targets met (%) | {value('departure_target_met_pct', 1)} |
| Total departure shortfall (kWh) | {value('total_departure_shortfall_kwh')} |
| Measured transformer import overload (kWh) | {value('transformer_overload_kwh')} |
| Filter interventions (steps) | {interventions} |
| Unresolved transformer estimates (steps) | {unresolved} |
| Mean / max decision time (ms) | {value('mean_decision_ms')} / {value('max_decision_ms')} |

The [trajectory](trajectories/{trajectory.name}) records the pre-action
observation and SoC, raw and filtered commands, filter diagnostics,
realized grid power, and decision latency. One episode verifies the
closed-loop interface and gives performance measurements for this seed.
"""
    (RESULTS / "policy_smoke_summary.md").write_text(summary, encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--target-kw", type=float, default=70)
    scenario = parser.add_mutually_exclusive_group()
    scenario.add_argument("--commute", action="store_true", help="Use the commuter checkpoint and sessions.")
    scenario.add_argument("--home", action="store_true", help="Use the home checkpoint and consecutive episodes.")
    parser.add_argument("--stations", type=int)
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--min-soc", type=int, choices=(50, 60, 70, 80),
                        help="Load the home checkpoints trained at this reserve. Omit to use legacy checkpoints.")
    parser.add_argument("--controller", choices=("neural", "forest", "both"), default="neural")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path, help="Evaluate the grid peak policy on the final held-out date.")
    source.add_argument("--live", action="store_true", help="Simulate the grid peak policy from a live snapshot.")
    args = parser.parse_args()
    if args.seed is None:
        args.seed = 123 if args.home else 121
    if args.stations is None:
        args.stations = 20 if args.home else SLOTS
    if args.home and (args.archive is None or args.days < 1 or args.seed < 0):
        parser.error("--home requires --archive, positive days, and a nonnegative seed.")
    if args.controller != "neural" and not args.home:
        parser.error("The forest comparison requires --home.")
    if args.min_soc is not None and not args.home:
        parser.error("--min-soc requires --home.")
    if args.commute and not (args.archive or args.live):
        parser.error("--commute requires --archive or --live.")
    if args.stations < 1 or (args.stations != SLOTS and not (args.commute or args.home)):
        parser.error("A non-default station count requires --commute or --home and must be positive.")
    if not np.isfinite(args.target_kw):
        parser.error("The site target must be finite.")
    models = PROJECT / "models"
    results = RESULTS
    hydro, start = None, None
    if args.archive or args.live:
        mode = (home_directory(args.stations, args.days) if args.home
                else commute_directory(args.stations) if args.commute else "grid_peak")
        if args.home and args.min_soc is not None:
            mode = f"{mode}_{args.min_soc}soc"
        models /= mode
        results /= mode
        if args.live:
            hydro = HydroDemand.from_live()
            start = hydro.latest.astimezone(QUEBEC)
            if args.commute:
                start = start.replace(hour=5, minute=0)
        else:
            hydro = HydroDemand.from_archive(args.archive.resolve())
            start = hydro.consecutive_start(args.days, args.seed) if args.home else hydro.replay_starts()[-1]
    config = json.loads((models / "training_config.json").read_text(encoding="utf-8"))
    checkpoint_reserve = config.get("min_soc", 0.70) if args.home else HOME_MIN_SOC
    min_soc = checkpoint_reserve
    if args.min_soc is not None and min_soc != args.min_soc / 100:
        parser.error("The requested reserve does not match the checkpoint configuration.")
    if any(args.seed in config[split]["seeds"] for split in ("train", "validation")):
        parser.error("Select a seed absent from training and validation.")
    if args.home:
        dates = [date.fromisoformat(name.rsplit("_", 1)[-1])
                 for split in ("train", "validation") for name in config[split]["scenarios"]]
        if any(abs(start.date() - previous) <= timedelta(days=args.days) for previous in dates):
            parser.error("The replay and its forecast history overlap the train or validation weeks.")

    torch.set_num_threads(1)
    policies = {}
    if args.controller in ("neural", "both"):
        policy = load_policy(models / "policy_best.pt")
        with np.load(models / "normalizer.npz") as normalizer:
            for name in ("mean", "scale"):
                values = normalizer[name]
                if not np.isfinite(values).all() or not np.array_equal(values, getattr(policy, name).numpy()):
                    raise ValueError(f"Saved normalizer {name} does not match the checkpoint.")
        if not (policy.scale > 0).all():
            raise ValueError("The checkpoint normalizer must have positive scales.")
        policies["policy"] = (policy, config)
    if args.controller in ("forest", "both"):
        from forest_policy import load_forest

        forest_config = json.loads((models / "forest_training_config.json").read_text(encoding="utf-8"))
        if any(forest_config[split]["sha256"] != config[split]["sha256"] for split in ("train", "validation")):
            raise ValueError("Forest and neural policy were trained on different demonstration splits.")
        policies["random_forest"] = (load_forest(models / "forest_best.joblib"), forest_config)

    env = make_environment(args.seed, start=start, stations=args.stations,
                           days=args.days if args.home else None)
    comparison, daily_comparison = [], []
    try:
        for name, (policy, metadata) in policies.items():
            rows = rollout(env, policy, args.seed, args.target_kw, hydro=hydro, commute=args.commute,
                           home=args.home, controller=name, min_soc=min_soc)
            metrics = summarize_episode(rows)
            mode = "live" if args.live else "smoke"
            trajectory = results / "trajectories" / f"{name}_{mode}_seed_{args.seed}.csv"
            trajectory.parent.mkdir(parents=True, exist_ok=True)
            write_csv(trajectory, rows)
            peaks = quebec_peaks(rows, hydro) if args.archive else []
            if args.home and len(peaks) != args.days:
                raise RuntimeError("The home replay did not record all daily peaks.")
            if peaks:
                write_csv(results / f"{name}_quebec_peaks.csv", peaks)
                daily_comparison.extend(dict(controller=name, seed=args.seed, **peak) for peak in peaks)
            if args.home:
                connected_soc = [soc for row in rows for soc in json.loads(row["ev_soc"]) if soc is not None]
                export_violation_kwh = sum(
                    max(0, low - power) * row["sample_period_minutes"] / 60
                    for row in rows for low, power in zip(json.loads(row["transformer_export_limit_kw"]),
                                                          json.loads(row["transformer_power_kw"]), strict=True)
                )
                comparison.append(dict(
                    **metrics, start_date=start.date().isoformat(), validation_mse=metadata["best_validation_mse"],
                    mean_peak_reduction_kw=float(np.mean([peak["peak_reduction_kw"] for peak in peaks])),
                    min_connected_soc=min(connected_soc), export_violation_kwh=export_violation_kwh,
                    recovery_intervals=sum(row["departure_recovery_mpc"] for row in rows),
                    mean_inference_ms=1000 * float(np.mean([row["inference_runtime_s"] for row in rows])),
                ))
            elif hydro is None:
                write_summary(metrics, rows, trajectory)
            print(f"{name}: completed {metrics['steps']} steps on held-out seed {args.seed}.")
            print(f"Trajectory: {trajectory}")
    finally:
        env.close()
    if args.controller == "both":
        write_csv(results / f"controller_comparison_seed_{args.seed}.csv", comparison)
        write_csv(results / f"daily_peak_comparison_seed_{args.seed}.csv", daily_comparison)


if __name__ == "__main__":
    main()
