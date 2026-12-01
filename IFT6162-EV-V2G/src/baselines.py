"""Run AFAP or compare it with load-leveling MPC on the Hydro-Québec replay."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

from ev2gym.baselines.heuristics import ChargeAsFastAsPossible

from environment import RESULTS, apply_hydro_demand, make_environment
from metrics import record_step, summarize_episode, write_csv
from mpc import LoadLevelingMPC


def run_episode(seed, output, controller, target_kw=None, *, topology=None):
    env = make_environment(seed, topology=topology)
    env.reset(seed=seed)
    if target_kw is not None:
        apply_hydro_demand(env)
    agent = (ChargeAsFastAsPossible() if controller == "afap"
             else LoadLevelingMPC(target_kw))
    scenario = "parking_lot" if target_kw is None else "hydro_quebec"
    episode = dict(controller=controller, seed=seed, scenario=scenario)
    rows = []

    for _ in range(env.simulation_length):
        started = perf_counter()
        action = agent.get_action(env)
        runtime = perf_counter() - started
        row = record_step(env, action, runtime, target_kw=target_kw)
        rows.append(dict(episode, **row))
        if row["terminated"] or row["truncated"]:
            break

    env.close()
    if len(rows) != env.simulation_length or not row["terminated"] or row["truncated"]:
        raise RuntimeError(f"Seed {seed} did not complete the episode.")
    write_csv(output / f"{controller}_seed_{seed}.csv", rows)
    return summarize_episode(rows)


def run_afap(seed, output, *, topology=None):
    return run_episode(seed, output, "afap", topology=topology)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--load-leveling", type=float, metavar="TARGET_KW")
    parser.add_argument("--topology", type=lambda value: Path(value).resolve(),
                        help="EV2Gym charging-network topology JSON.")
    args = parser.parse_args()
    target_kw = args.load_leveling
    results = RESULTS if target_kw is None else RESULTS / "load_leveling"
    if args.topology is not None:
        results = results / args.topology.stem
    output = results / "trajectories"
    output.mkdir(parents=True, exist_ok=True)
    if target_kw is None:
        rows = [run_afap(seed, output, topology=args.topology) for seed in (42, 43)]
        write_csv(results / "metrics_afap.csv", rows)
    else:
        rows = [run_episode(seed, output, controller, target_kw, topology=args.topology)
                for seed in (42, 43) for controller in ("afap", "mpc")]
        write_csv(results / "metrics.csv", rows)
