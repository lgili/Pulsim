## ADDED Requirements

### Requirement: Period-Run Count Includes Refused Shooting Attempts
The design evaluator's `counters['pss_period_runs']` and `counters['simulations']` SHALL count
every period run the engine performed for a design, including the runs of a shooting attempt
that was refused and retried.

#### Scenario: A retried shooting attempt is counted
- **GIVEN** an `Evaluator(engine='trbdf2', steady=SteadySpec(method='pss'))` design whose first
  shooting attempt is refused and whose retry closes
- **WHEN** the design is evaluated
- **THEN** `counters['pss_period_runs']` equals the period runs of the refused attempt plus those
  of the attempt that closed
