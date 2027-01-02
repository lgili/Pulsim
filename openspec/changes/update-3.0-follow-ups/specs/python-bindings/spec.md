## ADDED Requirements

### Requirement: Shooting Closure On trbdf2 Is Not Decided By Round-Off
The shooting of `periodic_steady_state(engine='trbdf2')` SHALL reach its default closure, through the
deprecated `run_harmonic_balance(engine='trbdf2')` and `run_periodic_shooting` too, on a
circuit whose period map has jumps at located events, or SHALL report the closure it reached;
it SHALL NOT refuse with "stopped decreasing" on some round-off draws of a circuit and not on others. The
cure SHALL sit in the shared shooting loop, so that every caller gets it.

#### Scenario: DCM buck over round-off draws
- **GIVEN** the DCM buck of `docs/known-limitations.md` (24 V, 20 µH, 47 µF, 50 Ω, D = 0.5,
  100 kHz) with its parameters moved by 1e-12 relative, 200 draws
- **WHEN** `periodic_steady_state(engine='trbdf2')` runs with the default closure at each engine
  `rtol` from 1e-5 to 1e-10
- **THEN** no draw raises the "stopped decreasing" `ConvergenceError`, and a draw that closed at
  1e-9 before keeps its orbit within that closure

#### Scenario: Harmonic balance goes through the same loop
- **WHEN** `run_harmonic_balance(engine='trbdf2')` runs on the same draws
- **THEN** no draw raises the "stopped decreasing" refusal

### Requirement: Run Statistics Report The First-Step Newton Retry
`SimulationResult.stats` (`RunStats`) SHALL carry `n_newton_start_retries`: on `engine='trbdf2'`
the Newton solves of the first step that failed from the start state and were retaken from the
step's linear solve; 0 on the other engines. It SHALL equal the variable-step driver's own count.

#### Scenario: A run whose first solve needs no retry
- **WHEN** `simulate(engine='trbdf2')` runs a circuit whose first Newton solve converges
- **THEN** `res.stats.n_newton_start_retries` is 0, as the driver's count
