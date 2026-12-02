# Oral defense

1. **Problem.** We ask whether a small workplace EV fleet can change a provincial daily peak. Timing matters because the fleet can export only while connected and must preserve departure energy.
2. **System.** Twenty one-port chargers, one nominal 100 kW aggregate transformer, 15-minute actions, uncertain arrivals and departures, and a 70% departure floor. EV2Gym supplies the action-response model.
3. **Controllers.** Demonstrate AFAP, then the receding-horizon MPC. The neural network imitates the first MPC action, applies instantaneous limits, and invokes MPC when a battery needs departure recovery.
4. **Fair test.** Four held-out seed/date pairs were frozen. Controllers share the same simulator settings, paired EV realizations, and causal information. The perfect-demand MPC is a separate hindsight comparison.
5. **Main result.** Online MPC lowered the mean modeled peak by about 26.7 kW relative to AFAP. Learned control was faster than online MPC, but raised provincial demand relative to the no-fleet peak on average. All controllers met the 80 departure targets without measured transformer violations.
6. **Limitations.** Four episodes, hourly historical demand repeated across four intervals, a small simulated fleet, aggregate transformer constraints, and bundled tariffs rather than a Québec bill. A forecast miss and absent cars are different failure modes.

## Teammate verification

Both teammates should independently reproduce the means from `results/metrics_*.csv`, spot-check a plotted run against its trajectory, explain the sign of peak reduction and of net energy cost, and scan the final printed QR code. Each teammate should be able to explain why the learned policy’s full decision time can exceed inference time.
