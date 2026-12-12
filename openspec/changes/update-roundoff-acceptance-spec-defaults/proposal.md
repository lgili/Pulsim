## Why
The archived `add-newton-roundoff-acceptance` (`archive/2026-12-11-add-newton-roundoff-acceptance`)
put two scenarios in `transient-timestep` "Transient Newton Roundoff Acceptance" that hold only on
the 2.x fixed-step settings: the hysteretic full bridge aborts at 2 ns and needs the tie walk at
10 ns there, but on the 3.0 release defaults (the restart rule's start, `device_path='interface'`)
it completes at both steps without a tie. The tests already say so
(`python/tests/test_newton_stall_and_mask_chatter.py`: the abort and tie cells run under
`next_defaults.legacy()`; `test_a_newton_device_survives_2ns_on_the_release_defaults` and
`test_a_completed_run_takes_no_tie` cover the defaults). Re-checked on `feat/3.2-finish`,
2026-12-11.

## What Changes
- The two scenarios name the 2.x settings they run on.
- The requirement text states the acceptance the code runs (review 2026-12-11a): the two-window
  stagnation test, the row scale at the call's start state with the nonlinear terms and the
  floating-point fixed-point exception, and the run budget `NewtonRoundoffBudgetExceeded`, with a
  scenario for the budget. The archived text described the 2.1.0 first version.
- A scenario records what the release defaults do on the same circuit.
- No code change.

## Impact
- Affected specs: `transient-timestep`.
- Affected code: none.
