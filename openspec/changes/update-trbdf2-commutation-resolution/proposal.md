## Why
At its defaults, `engine='trbdf2'` does not resolve a gate-ramp commutation when no state sees it.
On an IGBT half-bridge leg (Level-1 IGBTs, PWL diodes, 5 A into 1 mH, 100 ns gate ramps), the
upper switch reads 57.13 µJ at turn-on instead of 15.0 µJ (+281 %), 20.63 µJ at turn-off
instead of 15.6 µJ (+32 %), and +17 % over the whole run. `device_loss_summary` and the sample
trapezoid agree to the last digit there, so the error comes from the step alone
(`update-3.0-follow-ups` 13.16). A stateless gate ramp reads +20.8 % at turn-on (13.15).

Other reactive state does not help. A 48 V buck with a Level-1 high side, a gate RC, L and C,
but no capacitance at the switch node, reads −14.0 % on a turn-off and +4.4 % on a turn-on.
The defect is a commutation at an algebraic (capacitance-free) switch node. Two things cause
it:

- The error norm holds only the capacitor voltages, the inductor currents and the stateful
  devices' charge rows.
- The only step bounds are the step ceiling (span/1000 here, 0.2 µs) and the two corners of each
  ramp. A Level-1 switch has no capacitance, so a 100 ns ramp is crossed in one step.

A user who reads switching losses off a `trbdf2` run gets numbers that are wrong by up to a
factor of four, with no warning.

## What Changes
- The variable-step engine adds a second acceptance test: the **stage-point interpolation
  test**. It accepts a step only if the TR-stage solution at t + γh lies within a tolerance of
  the straight line between the step's two end solutions. The test covers every unknown: node
  voltages and branch currents, including the voltage sources' branch currents. The γ-stage
  solution already exists when the step is accepted (`x_g` in `tb_error`), so the test adds
  one vector pass per step and no solve.
- An event's restart step (the L-stable SDIRK step with no trapezoidal stage) is exempt.
- The test's scale is a new option, `interp_tol`, default 1e-3. It is relative to the largest
  |value| seen so far among the unknowns of the same kind (node voltages, or branch currents).
  0 switches the test off, for comparisons with the old step.
- The existing truncation-error test, the ceiling and the breakpoint landings are unchanged.
- A new `trbdf2_stats` counter, `n_interp_rejects`, counts the steps this test rejected.
- Design and measured alternatives: `design.md`. The emulation probes are in `probes/`.

## Impact
- Affected specs: `transient-timestep` (one ADDED requirement).
- Affected code (C++ line): `core/include/pulsim/solver/trbdf2_transient.hpp` (`tb_error`, the
  options, the stats), `sim/options.hpp`, and the bindings for the new option and counter.
  Python: the `simulate` docstring and `docs/`.
- Results move: every `trbdf2` run whose unknowns bend inside a step takes more steps. The
  emulation predicts the following step factors:

  | Circuits | Step factor |
  |---|---|
  | Nine `trbdf2` goldens, `ll08`, `ll12`, `ll14` | 1.00–1.11× |
  | IGBT leg | 1.27× |
  | Stateless ramp | 1.19× |
  | 48 V buck | 1.08× |
  | `mos_l1` chopper | 1.06× |

  These are emulated, not measured on an engine (`design.md`, "Cost").
- Records that change and need an owner's re-baseline decision (none may be raised; if one
  would have to be raised, the trigger is narrowed instead):
  - `benchmarks/goldens/trbdf2/trbdf2_identity.json`: bit-identity digests. Every case whose
    step changes moves.
  - `python/tests/test_simulate_overhead.py`: the `trbdf2` bytecode ceiling (3760). It counts
    Python bytecodes of one 40 µs buck run; it moves only if Python work scales with the rows.
  - `benchmarks/manifests/*`: any `trbdf2` entry that pins a step count or a rejection count
    (`perf_counters.yaml` `n_steps`, `electrothermal_stress_catalog.yaml`
    `max_timestep_rejections: 400`). These must be re-read, not raised.
  - `benchmarks/TRBDF2_STEP_CAP_EVIDENCE.md` and `RELEASE_GOLDEN_DIFF.md`: the figures there
    are re-measured.
- Closes `update-3.0-follow-ups` 13.15 and 13.16 when its acceptance tests pass.
