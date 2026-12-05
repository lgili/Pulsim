## ADDED Requirements

### Requirement: A Retried Shooting Attempt Is Counted
The design evaluator SHALL, whenever it retries a refused shooting attempt, make its
`counters['pss_period_runs']`, `counters['simulations']` and `counters['engine_steps']`
count every period run and engine step the engine performed for the design, including those of
the refused attempt.

#### Scenario: A retried shooting attempt is counted
- **GIVEN** an `Evaluator(engine='trbdf2', steady=SteadySpec(method='pss'))` design whose first
  shooting attempt is refused and whose retry closes
- **WHEN** the design is evaluated
- **THEN** `counters['pss_period_runs']` equals the period runs of the refused attempt plus those
  of the attempt that closed, and `counters['engine_steps']` the engine steps of both
