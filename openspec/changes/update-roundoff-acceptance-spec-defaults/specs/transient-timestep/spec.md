## MODIFIED Requirements

### Requirement: Transient Newton Roundoff Acceptance

A Newton solve taken by a transient engine SHALL, when its iteration
budget is exhausted without the absolute convergence test passing,
return `x_k` (the last iterate, whose residual `f(x_k)` was evaluated;
not `x_k + dx_k`) instead of failing, if all three hold:

- **stagnation**: for SOME split `k` from `min(8, kw)` to
  `kw = min(16, iterations / 2)`, the smallest `‖dx‖∞` of the last `k`
  iterations is not below a quarter of the smallest of the `k` before
  them, and the largest of the last `k` is at most twice the largest of
  the `k` before them;
- **step cap**: `‖dx_k‖∞` is at most 1e-6 of `max(1, ‖x_0‖∞)`, with
  `x_0` the call's START state; on the variable-step engine an entry
  above that cap also passes when it is at most eight machine epsilons
  times `max |J⁻¹ (±r)|` at that entry, `r` the per-row magnitudes
  below taken as the smaller of the start state's and `x_k`'s;
- **backward error**: `max_i |f_i(x_k)| / s_i` is at most eight machine
  epsilons, where the row scale `s_i` is taken at the call's START state
  and the step's sources: `(|J_lin|·|x_0| + |b| + |b_extra| + |f_nl| +
  |J_nl|·|x_0|)_i` (a row with `s_i = 0` passes only with `f_i = 0`). On
  the variable-step engine (and the fixed engine's right-limit solve of
  its restart rule), when `x_k` is a floating-point fixed point (every
  entry of `dx_k` is within `tol_newton_dx`, within four epsilons of
  that entry of `x_k`, or, on a factored Jacobian, within the change an
  eight-epsilon perturbation of each row's terms makes in it), the
  scale is instead the larger, per row, of the start state's and
  `x_k`'s own magnitudes.

Every such acceptance SHALL be recorded in the result (count, the
largest backward error, the row it came from) and reported to the user
once per run, and an abort whose acceptance check declined SHALL say
which condition failed. A run SHALL count consecutive accepted solves
(a solve that passes the absolute test resets the count) and SHALL
abort with the typed `NewtonRoundoffBudgetExceeded` (a
`SimulationAborted` carrying the partial result) naming the row and
the count when the count would exceed the run budget
`newton_roundoff_budget` (default 130); the budget SHALL refuse a value
below 1. The absolute tolerances `tol_newton_dx` and `tol_newton_res`
SHALL keep their meaning and their defaults, and a solve that passes
the absolute test SHALL return exactly what it returned before.

On the variable-step engine a solve SHALL also keep a CANDIDATE: an
iterate `x_k`, after at least 16 iterations, whose step `‖dx_k‖∞` is
within the step cap, at which the stagnation test above already holds,
and whose start-scale backward error is at most eight epsilons. When the
budget ends and `x_k` of the last iteration is declined, the last such
candidate SHALL be returned instead (its residual was evaluated at that
very iterate), recorded and counted in the run like any accept. On that
engine an accept whose last step is, in every entry, within the
rounding propagated to that entry from the iterate's OWN row magnitudes
(`|dx_i| <= max(tol_newton_dx, 4·eps·|x_i|, 8·eps·max|J⁻¹(±s)|_i)`,
`s` the per-row magnitudes at `x_k`) SHALL NOT be counted in the run
(it neither increments nor resets it), including a run whose state
stays large from step to step: there the budget guards only accepts
that a start state larger than the iterate let through. A candidate is
always counted. The fixed engine counts every accept.

#### Scenario: A turn-off at the step floor is not an untracked run
- **GIVEN** a Shockley-diode flyback with an RCD clamp at rtol 1e-8,
  atol 1e-12, whose output diode's turn-off takes more than 130 round-off
  accepts at h_min on 19 of 100 value draws
- **WHEN** it runs on the variable-step engine
- **THEN** all 100 draws complete
- **AND** a run of accepts that only a large start state's row scale let
  through still raises `NewtonRoundoffBudgetExceeded`

#### Scenario: A run that stays at a large state is exempt and right
- **GIVEN** a 1e12 V source charging 1 nF through a Shockley diode and
  1 kΩ, with 1 kΩ across the capacitor
- **WHEN** it runs on the variable-step engine at the default budget
- **THEN** it completes with more than 130 round-off accepts, none counted
- **AND** the capacitor voltage is within 1e-4 of 5e11 V of the closed
  form 5e11·(1 − exp(−t / 0.5 µs)) on every row

#### Scenario: Series inductors below the roundoff floor
- **GIVEN** 10 V, 10 Ω, two series 100 µH inductors carrying 0.9 A and
  a Shockley diode
- **WHEN** it runs on the fixed engine at dt = 1e-11, 1e-12 and 1e-13 s
- **THEN** each run completes (each aborts with `‖dx‖` = 2^-29, 2^-26,
  2^-23 without this change) and reports its roundoff acceptances
- **AND** the inductor current's change over the run, divided by
  `dt/L`, equals that of the dt = 1e-8 s, 10 mH run (no acceptance) to
  1e-3 relative

#### Scenario: A converging run is unchanged
- **GIVEN** a circuit whose every Newton solve passed the absolute
  test before
- **WHEN** it runs with the acceptance enabled
- **THEN** its states are bit-identical and no roundoff acceptance is
  recorded

#### Scenario: A bouncing iterate is still refused
- **GIVEN** the phase-shifted full bridge with PWL rectifier diodes and
  a hysteretic primary at dt = 2 ns on the 2.x fixed-step settings
  (`discontinuity_restart=False`, `device_path='legacy'`; the test
  harness's `next_defaults.legacy()`), whose Newton iterate bounces at a
  residual near its rounding, untied and with the secondary's tie
  stiffened (at 10 ns the tie retry now converges)
- **WHEN** it runs
- **THEN** the roundoff acceptance does not accept it and the run
  aborts with the floating-subnet diagnostic, which says the tie retry
  was tried

#### Scenario: An isolated island's tie is stiffened only on the fixed engine's last walk
- **GIVEN** the same bridge with a hysteretic primary at dt = 10 ns on
  the same 2.x settings, whose failed solves the direct form cannot
  finish either
- **WHEN** it runs on the fixed engine
- **THEN** a third walk of the dt halvings retries those solves with the
  preflight tie of the isolated secondary (its only path to ground)
  stiffened to 1 kOhm, accepts a solve only when the tied step passes
  the absolute `dx` test and the ORIGINAL equations' residual passes
  the existing residual test, counts the accepts and the largest
  residual left in `counters`, and warns once
- **AND** a circuit with no isolated island aborts as before

#### Scenario: The release defaults do not reach the tie walk
- **GIVEN** the same bridge with a hysteretic primary at dt = 2 ns and
  at dt = 10 ns on the release defaults (the restart rule's start,
  `device_path='interface'`)
- **WHEN** it runs on the fixed engine
- **THEN** it completes, takes no tie (`newton_tie_accepts` = 0, the
  largest tie residual 0) and the output at 2 ns is within 2 % of the
  same circuit at 50 ns

#### Scenario: A run of accepted solves exhausts the budget
- **GIVEN** the series-inductor circuit at dt = 1e-13 s for 50 steps,
  which accepts every step at round-off
- **WHEN** it runs on the fixed engine with `newton_roundoff_budget=2`
- **THEN** the third consecutive acceptance raises
  `NewtonRoundoffBudgetExceeded` ("3 consecutive"), carrying the partial
  result
- **AND** with the default budget the same run completes, and a budget
  of 0 is refused naming `newton_roundoff_budget`
