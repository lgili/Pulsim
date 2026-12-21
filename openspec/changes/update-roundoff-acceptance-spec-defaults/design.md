# Design notes: update-roundoff-acceptance-spec-defaults

These notes come with the C++ line (`fix/loop-charges-all-engines`) and
belong to the requirement as restated here; they extend the archived
`add-newton-roundoff-acceptance` design (D1 to D5 there).

### D6. The run budget counts only accepts the arithmetic does not explain (variable-step engine, 2026-12-10)

The run budget (DECISIONS 10d: more than 130 accepts with no converged
solve between them throws `NewtonRoundoffBudgetExceeded`) exists because a
run of accepts means the solver is not tracking the state: the case behind
it is a wrong start state whose large magnitudes make every residual look
like rounding (ll16's DC operating point at 2.4e13 A).

An accept whose last Newton step is, in every component i, within

    |dx_i| <= max(tol_dx, 4·eps·|x_i|, omega_max·|J^-1|·s_i)

with `s = |J|·|x_k| + |b| + |f_nl(x_k)| + |J_nl|·|x_k|` the iterate's OWN
row magnitudes, is a floating-point fixed point (DECISIONS 12): perturbing
each row's own terms by omega_max moves component i by up to
omega_max·(|J^-1|·s)_i, so no step smaller than that is resolvable, and the
absolute test it missed asks for |dx_i| <= tol_dx below that bound. Such a
solve is as converged as the arithmetic allows; counting it as part of an
untracked run reads the arithmetic, not the solver. Since dx = -J^-1·f, an
accept near its start state (s ≈ the start's row scale, f within omega_max
of it) is nearly always such a fixed point; the accepts that are not are
those whose start state's scale is much larger than the iterate's own, the
wrong-start-state signature the budget is for. The variable-step engine
therefore does not count the first kind (it neither increments nor resets
the run); the second is counted as before, and the fixed engine keeps the
2.1.0 count bit for bit.

Measured: a Shockley-diode flyback with an RCD clamp at rtol 1e-8 /
atol 1e-12, whose output-diode turn-off drives h to h_min (vin's KCL then
unresolvable through the clamp capacitor's 2C/h), took 131 accepts in a
row on 19 of 100 value draws; all 100 run with this count. No benchmark
circuit's stored result moves. The C++ test "the variable-step run budget
does not count an accept at its own rounding and still counts one the start
state's scale let through" pins both sides (a 1e13 A start state still
trips a budget of 2).

What the budget still guards on the variable-step engine (review
2026-12-11): when the state itself stays large from step to step, the
iterate's own row magnitudes equal the start state's, so every accept is at
its own rounding and none is counted. An inductor started at 1e13 A into a
Shockley diode and 1 Ω runs to the end under `newton_roundoff_budget=2`
(451 accepts, all exempt; 3.1.0 raised at the third), and a 1e12 V source
charging an RC through a diode completes at the default budget with 2008
accepts (3.1.0 raised). Both are right: the RC is within 1.0e-5 of 5e11 V of
its closed form on every row (pinned in `test_newton_roundoff_floor.py`),
and a 1e9 V reverse-biased PWM diode agrees with `engine='pwl'` to 2e-5 V.
On this engine the budget therefore guards only accepts that a start state
larger than the iterate let through (the ll16 signature: an iterate leaving
a wrong 1e13 start for a 1e9 solution); a run of accepts at a persisting
large state is reported (count, worst row) but not stopped.

## Risks / Trade-offs

- Accepting a wrong iterate. Mitigation: three conditions, of which
  the backward error is at roundoff level; the record; the control
  tests of task 3.3 (mask chatter must still abort; a slowly
  converging solve must not be accepted).
- Disturbing the DC cascade. Mitigation: off by default; the five
  fall-through tests are in the verification set; a test asserts the
  DC callers do not pass the argument.
- Cost. A solve accepted this way has spent its whole iteration
  budget. The row scale needs `|J|·|x|`, one sparse product, computed
  once at the end.
- The floor forces accepts. A forced accept is counted and warned;
  `h_noise` is far below any step a tolerance asks for (D3).
- The documented stall may have another cause. Then this change still
  fixes `p7b_roundoff.py` and the stall's row stays in the known
  limitations.

## Migration Plan

Land the acceptance and the floor as two commits. Both are on by
default for transient solves: a solve that converged before does not
reach the new branch. `SimulationOptions::newton_roundoff_acceptance`
(default true) turns the acceptance off for a bisect. No golden moves
unless a previously aborting circuit is in the harness.

## Open Questions

1. Thresholds: `8ε`, the `1e-6` ceiling and two iterations of
   stagnation are set from the measured `ω ≤ 0.47 ε` and
   `‖dx‖/‖x‖∞ ≤ 1.2e-8`. Does the owner want them configurable or
   fixed?
2. If the stall's reproducer passes, should
   `test_engines_agree_below_saturation` assert agreement between the
   engines (15.31 V on the fixed engine) or only completion?
3. A user `dt` below `h_noise` is refused here ("refusals instead of
   silent fallbacks"). The 10 mH case at 1e-13 s completes today, with
   6e-5 V of jitter; is a refusal there acceptable, or should it be a
   warning?
4. The review asked for the floor at `2·L·ε·|i|/tol`. This design puts
   it at `h_noise`, 1000× lower on a 1 V circuit, for the reason in
   D3. Is that the intended reading?
