# Verification checklist

- Matched frozen seeds and local dates across AFAP, online MPC and the learned policy. Test seeds 120–123 are disjoint from training and validation. A single checkpoint/scaler pair is recorded in the frozen configuration.
- AFAP requests full charging through the instantaneous safety filter. Online MPC and the learned policy use the current state and causal demand forecast. Separate hindsight runs observe archived future provincial demand.
- All twelve episodes completed 112 quarter-hour steps. Action and SoC bounds were checked at every step. Per-episode results retain departure outcomes and measured import and export violations. Each controller met 80 of 80 departure targets with zero measured violations.
- Per-step net EV power agrees with import less export energy divided by 0.25 h. Net energy cost is buy tariff times imported kWh less sell tariff times exported kWh. Bundled prices may use a 2022 fallback and are converted to CAD/kWh using the fixed Bank of Canada 2025 annual average.
- Decision timing excludes simulation and metric recording. The latter has a separate trajectory field. Policy inference and safety-filter timings are logged separately, and end-to-end decision timing includes calls to the recovery MPC.
- EV2Gym enforces an aggregate site transformer limit and uses battery and charging models. Feeder voltages and phase-level power flow are outside this configuration. Battery degradation is logged as a diagnostic, without an explicit degradation term in the objective.
- The 20-port nominal case was frozen for the final comparison. The earlier 10-port and perfect-forecast comparisons remain separate. No additional stress condition was included in the final comparison.
