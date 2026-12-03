# B-T3 closed-loop policy smoke run

Seed **121** was excluded from training and validation.
The policy completed **112** intervals of
15 minutes on the Hydro-Québec demand replay
with a **70 kW** site target.
The CPU checkpoint and its matching training normalizer were loaded in
a fresh process.

| Metric | Result |
|---|---:|
| Net EV energy cost (CAD) | 23.976 |
| EV departures | 8 |
| Mean departure satisfaction (0–1) | 0.9017 |
| Departure targets met (%) | 50.0 |
| Total departure shortfall (kWh) | 49.820 |
| Measured transformer import overload (kWh) | 0.000 |
| Filter interventions (steps) | 112 |
| Unresolved transformer estimates (steps) | 0 |
| Mean / max decision time (ms) | 0.688 / 2.573 |

The [trajectory](trajectories/policy_smoke_seed_121.csv) records the pre-action
observation and SoC, raw and filtered commands, filter diagnostics,
realized grid power, and decision latency. One episode verifies the
closed-loop interface and gives performance measurements for this seed.
