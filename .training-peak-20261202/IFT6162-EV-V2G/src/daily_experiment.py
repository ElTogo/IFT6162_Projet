"""Compare hindsight, daily-target MPC and peak-weighted imitation on whole weeks."""

import json
from argparse import ArgumentParser
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor

from daily_peak import Session, schedule
from currency import CAD_PER_EUR
from environment import PROJECT, RESULTS, make_environment
from home import HOME_MIN_SOC, apply_home
from hydro_demand import HydroDemand, utc_time
from metrics import quebec_peaks, record_step, write_csv
from observations import HORIZON, SLOT_WIDTH, charger_power_limits, encode_observation
from policy import HIDDEN_LAYERS, Policy, load_policy
from safety_filter import filter_action


SPLITS = {"train": (110, 111), "validation": (118, 119), "test": (124, 125, 126)}
DISPLAYED_WEEK = 123


def starts_for(hydro, days):
    starts = {}
    for seed in (DISPLAYED_WEEK, *(seed for split in SPLITS.values() for seed in split)):
        for retry in range(100):
            start = hydro.consecutive_start(days, seed + retry)
            # Keep forecast histories separate as well as the replay weeks.
            if all(abs(start.date() - other.date()).days >= days + 7 for other in starts.values()):
                starts[seed] = start
                break
        else:
            raise ValueError("Could not select disjoint weeks.")
    return starts


def transformer_bounds(env, start, horizon, hindsight=False):
    if len(env.transformers) != 1:
        raise ValueError("The daily peak experiment uses one aggregate transformer.")
    tr = env.transformers[0]
    if hindsight:
        background = tr.inflexible_load[:horizon] + tr.solar_power[:horizon]
        return tr.max_power[:horizon] - background, tr.min_power[:horizon] - background
    background = tr.inflexible_load[start] + tr.solar_power[start]
    imports = np.array(tr.get_power_limits(start, horizon), dtype=float)
    imports[0] = tr.max_power[start]
    return imports - background, np.full(horizon, tr.min_power[start] - background)


def make_session(env, ev, station, start, stop, initial):
    charge, discharge, *_ = charger_power_limits(env.charging_stations[station], ev,
                                                  env.config["v2g_enabled"])
    return Session(station, start, stop, initial, ev.min_battery_capacity, ev.battery_capacity,
                   float(charge), float(discharge))


def oracle(env, hydro, target, *, individual_bounds=False):
    step = env.timescale
    per_day = 1440 // step
    n = env.simulation_length
    days = np.arange(n) // per_day
    demand = 1000 * hydro.perfect_forecast(utc_time(env.sim_starting_date), n, step)
    baseline = demand.reshape(-1, per_day).max(axis=1)
    sessions = [make_session(env, ev, ev.location, ev.time_of_arrival, ev.time_of_departure + 1,
                             ev.battery_capacity_at_arrival) for ev in env.EVs_profiles]
    imports, exports = transformer_bounds(env, 0, n, hindsight=True)
    power = np.zeros((n, len(env.charging_stations)))
    for session, values in schedule(sessions, demand - baseline[days], days, imports, exports,
                                    step / 60, target, hindsight=True):
        power[session.start:session.stop, session.station] = values
    net = power.sum(axis=1)
    adjusted = demand + net
    for day, peak in enumerate(baseline):
        cut = slice(day * per_day, (day + 1) * per_day)
        interval = int(np.argmax(demand[cut])) + cut.start
        highest = demand[cut] == peak
        connected = [sum(s.start <= k < s.stop for s in sessions)
                     for k in np.flatnonzero(highest) + cut.start]
        row = dict(quebec_date=(env.sim_starting_date + timedelta(days=day)).date().isoformat(),
                   peak_hour=(env.sim_starting_date + timedelta(minutes=step * interval)).strftime("%H:%M"),
                   baseline_peak_mw=peak / 1000, peak_reduction_kw=peak - max(adjusted[cut]),
                   minimum_connected_at_peak=min(connected),
                   minimum_export_at_peak_kw=float(min(-net[cut][highest])))
        if individual_bounds:
            isolated = np.zeros(n)
            plan = schedule(sessions, demand - baseline[days], days, imports, exports,
                            step / 60, target, maximize_day=day)
            for session, values in plan:
                isolated[session.start:session.stop] += values
            managed = demand + isolated
            witness = cut.start + int(np.argmax(managed[cut]))
            on_site = [(session, values) for session, values in plan if session.start <= witness < session.stop]
            binding = []
            if not on_site:
                binding.append("no_connected_vehicles")
            if np.isclose(isolated[witness], exports[witness], atol=1e-5, rtol=0):
                binding.append("transformer_export")
            if on_site and np.isclose(isolated[witness], -sum(s.discharge_kw for s, _ in on_site),
                                      atol=1e-5, rtol=0):
                binding.append("charger_discharge")
            if any(np.isclose(session.energy + step / 60 * sum(values[:witness - session.start + 1]),
                              session.reserve, atol=1e-5, rtol=0) for session, values in on_site):
                binding.append("battery_reserve")
            row.update(individual_day_maximum_reduction_kw=peak - managed[witness],
                       binding_at_adjusted_peak=",".join(binding) or "see_other_binding_intervals")
        yield row


def forecast_feature(env, hydro):
    """Use published hourly data only, with short-term persistence and trailing profiles."""
    step = env.current_step
    span = timedelta(minutes=env.timescale)
    per_day = 1440 // env.timescale
    start = utc_time(env.sim_starting_date)
    now = start + step * span
    last = hydro.floor(now)
    current = hydro.readings[last]
    horizon = min(HORIZON, env.simulation_length - step)
    first_day = step // per_day
    last_day = (step + horizon - 1) // per_day
    history_peak_kw = []
    baseline = []
    future = []
    hour = timedelta(hours=1)
    for day in range(first_day, last_day + 1):
        levels, managed = [], []
        for i in range(day * per_day, (day + 1) * per_day):
            stamp = hydro.floor(start + i * span) + hour
            if stamp <= last:
                observed = hydro.readings[stamp]
                levels.append(observed)
                managed.append(1000 * observed + env.current_power_usage[i])
                continue
            past_days = [lag for lag in (1, 2, 7) if stamp - lag * timedelta(days=1) <= last]
            prior = [hydro.readings[stamp - lag * timedelta(days=1)] for lag in past_days
                     if stamp - lag * timedelta(days=1) in hydro.readings]
            references = [hydro.readings[last - lag * timedelta(days=1)] for lag in past_days
                          if last - lag * timedelta(days=1) in hydro.readings]
            ahead = (stamp - last) / hour
            profile = np.mean(prior) if prior else current
            anomaly = current - np.mean(references) if references else 0
            weight = np.exp(-ahead / 3)
            levels.append(weight * current + (1 - weight) * (profile + anomaly * np.exp(-ahead / 8)))
        anchor = 1000 * max(levels)
        baseline.append(anchor)
        history_peak_kw.append(max(managed, default=-np.inf) - anchor)
        future.extend(levels)
    index = np.arange(step, step + horizon) // per_day - first_day
    begin = step % per_day
    offsets = 1000 * np.asarray(future[begin:begin + horizon]) - np.asarray(baseline)[index]
    obs = encode_observation(env, 70)
    padded = np.zeros(HORIZON)
    padded[:horizon] = offsets / 1000
    return np.r_[obs, horizon, padded], offsets, index, np.asarray(history_peak_kw)


def online_action(env, offsets, day_index, carry, target, hedge):
    step = env.current_step
    horizon = len(offsets)
    sessions = [make_session(env, ev, i, 0, min(horizon, ev.time_of_departure - step + 1),
                             ev.current_capacity)
                for i, station in enumerate(env.charging_stations)
                if (ev := station.evs_connected[0]) is not None]
    imports, exports = transformer_bounds(env, step, horizon)
    result = np.zeros(len(env.charging_stations))
    for session, power in schedule(sessions, offsets, day_index, imports, exports,
                                   env.timescale / 60, target, carry_kw=carry, hedge_kw=hedge):
        station = env.charging_stations[session.station]
        rating = station.get_max_power() if power[0] >= 0 else -station.get_min_power()
        if rating:
            result[session.station] = power[0] / rating
    return result


def replay(env, hydro, seed, target, controller, predict=None, hedge=0, min_soc=HOME_MIN_SOC):
    env.reset(seed=seed)
    apply_home(env, seed, min_soc=min_soc)
    rows, features, actions = [], [], []
    while env.current_step < env.simulation_length:
        started = perf_counter()
        obs, offsets, day_index, carry = forecast_feature(env, hydro)
        raw = (online_action(env, offsets, day_index, carry, target, hedge) if predict is None
               else np.asarray(predict(obs[None, :])).reshape(-1))
        action, _ = filter_action(env, raw, protect_departure=True)
        decision = perf_counter() - started
        row = record_step(env, action, decision, hydro=hydro)
        rows.append(dict(controller=controller, seed=seed, **row))
        features.append(obs)
        actions.append(action)
    if not rows[-1]["terminated"] or rows[-1]["truncated"]:
        raise RuntimeError(f"Incomplete {controller} replay, seed {seed}.")
    return rows, np.asarray(features, dtype=np.float32), np.asarray(actions, dtype=np.float32)


def report(rows, hydro, target):
    peaks = quebec_peaks(rows, hydro)
    changes = np.array([row["peak_reduction_kw"] for row in peaks])
    minimum = min(soc for row in rows for soc in json.loads(row["ev_soc"]) if soc is not None)
    shortfall = sum(ev["shortfall_kwh"] for row in rows for ev in json.loads(row["departures"]))
    overload = sum(row["overload_kwh"] for row in rows)
    export = sum(max(0, low - p) * row["sample_period_minutes"] / 60
                 for row in rows for low, p in zip(json.loads(row["transformer_export_limit_kw"]),
                                                   json.loads(row["transformer_power_kw"]), strict=True))
    summary = dict(controller=rows[0]["controller"], seed=rows[0]["seed"],
                   start_date=rows[0]["quebec_date"], days=len(peaks),
                   days_target_met=int(np.sum(changes >= target - 1e-5)),
                   days_shaved=int(np.sum(changes > 1e-5)), days_raised=int(np.sum(changes < -1e-5)),
                   worst_increase_kw=float(max(0, -changes.min())), mean_reduction_kw=float(changes.mean()),
                   min_soc=minimum, departure_shortfall_kwh=shortfall, import_overload_kwh=overload,
                   export_overload_kwh=export, net_energy_cost_cad=sum(row["net_energy_cost_cad"] for row in rows),
                   mean_decision_ms=1000 * np.mean([row["runtime_s"] for row in rows]))
    return summary, [dict(controller=summary["controller"], seed=summary["seed"], **peak) for peak in peaks]


def training_weights(rows):
    peak = {}
    for row in rows:
        date = row["quebec_date"]
        peak[date] = max(peak.get(date, 0), row["quebec_demand_mw"])
    # Upweight critical hours only in training; deployment still uses a causal forecast.
    return np.array([6 if peak[row["quebec_date"]] - row["quebec_demand_mw"] <= 0.1 else 1
                     for row in rows], dtype=np.float32)


def neural_predictor(model):
    @torch.inference_mode()
    def predict(values):
        return model(torch.as_tensor(values, dtype=torch.float32)).numpy()

    return predict


def candidate_models(x, y, weights):
    for depth in (6, 12):
        forest = RandomForestRegressor(n_estimators=100, max_depth=depth, min_samples_leaf=3,
                                       max_features=0.5, random_state=42, n_jobs=-1)
        forest.fit(x, y, sample_weight=weights)
        forest.set_params(n_jobs=1)
        yield f"forest_depth{depth}", forest, forest.predict
    torch.manual_seed(42)
    net = Policy(x.shape[1], y.shape[1])
    x, y, weights = map(torch.from_numpy, (x, y, weights))
    net.fit_normalization(x)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    for epoch in range(1, 41):
        for batch in torch.randperm(len(x)).split(128):
            error = (net(x[batch]) - y[batch]).square().mean(dim=1)
            loss = (error * weights[batch]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch in (15, 40):
            snapshot = Policy(x.shape[1], y.shape[1])
            snapshot.load_state_dict(net.state_dict())
            snapshot.eval()

            yield f"neural_epoch{epoch}", snapshot, neural_predictor(snapshot)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=PROJECT / "data/hydro_quebec_archive.csv")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--stations", type=int, default=20)
    parser.add_argument("--min-soc", type=int, choices=(50, 60, 70, 80),
                        default=round(100 * HOME_MIN_SOC), help="Home emergency reserve in percent.")
    parser.add_argument("--target-kw", type=float, default=1.0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--oracle-only", action="store_true")
    mode.add_argument("--evaluate-only", action="store_true", help="Replay the saved selected checkpoints.")
    parser.add_argument("--hedge-kw", type=float, default=0,
                        help="Prefer this amount of net fleet export across the online horizon.")
    args = parser.parse_args()
    if min(args.days, args.stations) < 1 or not np.isfinite(args.target_kw) or args.target_kw <= 0:
        parser.error("Use positive days, station count and a finite positive target.")
    if not np.isfinite(args.hedge_kw) or args.hedge_kw < 0:
        parser.error("Use a finite nonnegative export hedge.")
    torch.set_num_threads(1)
    hydro = HydroDemand.from_archive(args.archive.resolve())
    starts = starts_for(hydro, args.days)
    min_soc = args.min_soc / 100
    variant = "daily_peak_home_hedged" if args.hedge_kw else "daily_peak_home"
    folder = f"{variant}_{args.min_soc}soc_mlp256"
    output = RESULTS / folder
    output.mkdir(parents=True, exist_ok=True)
    oracle_env = make_environment(DISPLAYED_WEEK, start=starts[DISPLAYED_WEEK],
                                  stations=args.stations, days=args.days)
    try:
        oracle_env.reset(seed=DISPLAYED_WEEK)
        apply_home(oracle_env, DISPLAYED_WEEK, min_soc=min_soc)
        bound = list(oracle(oracle_env, hydro, args.target_kw, individual_bounds=args.oracle_only))
    finally:
        oracle_env.close()
    write_csv(output / "hindsight_seed_123.csv", bound)
    feasible = sum(row["peak_reduction_kw"] >= args.target_kw - 1e-5 for row in bound)
    print(f"Hindsight seed {DISPLAYED_WEEK}: {feasible}/{args.days} days at target.", flush=True)
    if args.oracle_only:
        return

    env = make_environment(SPLITS["train"][0], start=starts[SPLITS["train"][0]],
                           stations=args.stations, days=args.days)
    validation, results, daily, examples = [], [], [], []

    def run(seed, name, pred=None):
        env.sim_starting_date = starts[seed].replace(tzinfo=None)
        rows, x, y = replay(env, hydro, seed, args.target_kw, name, pred,
                            hedge=args.hedge_kw, min_soc=min_soc)
        summary, peaks = report(rows, hydro, args.target_kw)
        print(f"{name} seed {seed}: {summary['days_target_met']}/{args.days} days at target.", flush=True)
        return rows, x, y, summary, peaks

    models = PROJECT / "models" / folder
    models.mkdir(parents=True, exist_ok=True)
    model_config = models / "training_config.json"
    experiment = dict(target_kw=args.target_kw, hedge_kw=args.hedge_kw, min_soc=min_soc,
                      hidden_layers=list(HIDDEN_LAYERS), currency="CAD", cad_per_eur=CAD_PER_EUR, days=args.days,
                      stations=args.stations, splits={key: list(values) for key, values in SPLITS.items()},
                      start_dates={str(seed): start.date().isoformat() for seed, start in starts.items()})

    def train_models():
        for seed in SPLITS["train"]:
            rows, x, y, _, _ = run(seed, "online_mpc")
            examples.append((x, y, training_weights(rows)))
        x, y, weights = [np.concatenate(items) for items in zip(*examples, strict=True)]
        np.savez_compressed(output / "weighted_demonstrations.npz", obs=x, action_mpc=y, weights=weights)
        winners = {}
        for name, model, predictor in candidate_models(x, y, weights):
            scores = [run(seed, name, predictor)[3] for seed in SPLITS["validation"]]
            validation.extend(scores)
            safe = all(row["min_soc"] >= min_soc and row["departure_shortfall_kwh"] < 1e-6
                       and row["import_overload_kwh"] < 1e-6 and row["export_overload_kwh"] < 1e-6
                       for row in scores)
            rank = (safe, sum(row["days_target_met"] for row in scores),
                    -sum(row["days_raised"] for row in scores),
                    -max(row["worst_increase_kw"] for row in scores),
                    sum(row["mean_reduction_kw"] for row in scores))
            family = name.split("_")[0]
            if family not in winners or rank > winners[family][0]:
                winners[family] = rank, name, model, predictor
        write_csv(output / "validation_metrics.csv", validation)
        joblib.dump(winners["forest"][2], models / "forest.joblib", compress=3)
        torch.save(winners["neural"][2].state_dict(), models / "neural.pt")
        selected = {family: value[1] for family, value in winners.items()}
        model_config.write_text(json.dumps(dict(**experiment, selected=selected), indent=2) + "\n",
                               encoding="utf-8")
        return [(item[1], item[3]) for item in winners.values()]

    try:
        if args.evaluate_only:
            saved = json.loads(model_config.read_text(encoding="utf-8"))
            if any(saved.get(key) != value for key, value in experiment.items()):
                raise ValueError("Saved checkpoints use different experiment settings or archive dates.")
            selected = [(saved["selected"]["forest"], joblib.load(models / "forest.joblib").predict),
                        (saved["selected"]["neural"], neural_predictor(load_policy(models / "neural.pt")))]
        else:
            selected = train_models()
        for seed in SPLITS["test"]:
            for name, predictor in (("online_mpc", None), *selected):
                rows, _, _, summary, peaks = run(seed, name, predictor)
                results.append(summary)
                daily.extend(peaks)
                write_csv(output / f"{name}_seed_{seed}.csv", rows)
        write_csv(output / "heldout_metrics.csv", results)
        write_csv(output / "heldout_daily_peaks.csv", daily)
    finally:
        env.close()


if __name__ == "__main__":
    main()
