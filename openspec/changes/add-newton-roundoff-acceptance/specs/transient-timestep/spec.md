## ADDED Requirements

### Requirement: Transient Newton Roundoff Acceptance

A Newton solve taken by a transient engine SHALL return its last
iterate instead of failing, when its iteration budget is exhausted
without the absolute convergence test passing, if the step `dx` did
not contract over its last two iterations, `‖dx‖∞` is at most 1e-6 of
`max(1, ‖x‖∞)`, and the row-wise backward error
`max_i |f_i| / (|J|·|x| + |b|)_i` is at most eight times the machine
epsilon, with `|J|·|x| + |b|` the sum of the magnitudes of the terms
the row is made of. Every such acceptance SHALL be recorded in the
result (count, the largest backward error, the row it came from) and
reported to the user once per run, and an abort whose acceptance
check declined SHALL say which condition failed. The absolute tolerances `tol_newton_dx` and
`tol_newton_res` SHALL keep their meaning and their defaults, and a
solve that passes the absolute test SHALL return exactly what it
returned before. More than a run budget (default 130) of consecutive
accepted solves with no converged solve between them SHALL abort the run
with `NewtonRoundoffBudgetExceeded`; on the variable-step engine an accept
whose last step is, in every component, within the rounding propagated to
that component from the iterate's own row magnitudes SHALL NOT be counted
in that run (nor end it), including a run whose state stays large from step
to step; on that engine the budget SHALL then guard only the accepts that a
start state larger than the iterate let through.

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
  a hysteretic primary at dt = 2 ns, whose Newton iterate bounces at a
  residual near its rounding, untied and with the secondary's tie
  stiffened (at 10 ns the tie retry now converges)
- **WHEN** it runs
- **THEN** the roundoff acceptance does not accept it and the run
  aborts with the floating-subnet diagnostic, which says the tie retry
  was tried

#### Scenario: An isolated island's tie is stiffened only on the fixed engine's last walk
- **GIVEN** the same bridge with a hysteretic primary at dt = 10 ns,
  whose failed solves the direct form cannot finish either
- **WHEN** it runs on the fixed engine
- **THEN** a third walk of the dt halvings retries those solves with the
  preflight tie of the isolated secondary (its only path to ground)
  stiffened to 1 kOhm, accepts a solve only when the tied step passes
  the absolute `dx` test and the ORIGINAL equations' residual passes
  the existing residual test, counts the accepts and the largest
  residual left in `counters`, and warns once
- **AND** a circuit with no isolated island aborts as before

### Requirement: DC Cascade Keeps The Absolute Step Test

The roundoff acceptance SHALL NOT be available to the DC operating
point solves (direct, gmin stepping, source stepping, continuation,
pseudo-transient). Those solves SHALL keep the absolute `dx` and
residual tests as their only convergence criterion, so that a direct
solve that cannot reach the absolute tolerance still falls through to
the next stage of the cascade.

#### Scenario: Stiff diode chain falls through to gmin stepping
- **GIVEN** the diode chain of
  `test_gmin_stepping_solves_what_the_direct_solve_cannot`
- **WHEN** the DC operating point is computed with `auto`
- **THEN** the direct solve fails, gmin stepping supplies the answer,
  and the operating point equals the previous one bit for bit (it does
  not stop at the root 10.67 V away)
