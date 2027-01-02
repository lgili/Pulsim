## Why

3.1.0 ships with a documented defect class: at an instant where charge moves in zero time
(a gate closing a capacitor loop, a source that starts across a capacitor at another voltage,
an ideal diode closing a loop at t = 0), `res.integral` / `res.avg` of a switch, diode or source
current depend on the engine. Measured on 3.1.0: a switch closing a capacitor loop reads
6.0004e-6 C on `trbdf2` and 4.0e-10 C on `pwl` and `dsed`; a buck with a 10 µF input capacitor
at 0 V across 24 V reads an input energy of −6.96e-2 J on `trbdf2` against −6.23e-3 J on the
other two; an ideal diode between two capacitors at t = 0 reads −2.05e-5 C on `trbdf2` against
+5.01e-6 C. A user comparing engines, or reading input power on the variable-step engine, gets
a wrong number without a warning.

This change is block 1 of the 3.2 plan told to the owner on 2026-12-10. The other blocks use
changes that already exist and are not repeated here:

- block 2, `trbdf2` at tight tolerance: `update-3.0-follow-ups` (items 1, 2, 13) and
  `add-newton-roundoff-acceptance`;
- block 3, speed: `update-trbdf2-factor-reuse`, `update-linear-time-assembly`,
  `update-newton-persistent-solver`;
- block 4, finish: `add-c-block-switch-outputs` leftovers, archiving the complete changes.

## What Changes

- One shared rule decides which devices of a capacitor loop carry its charge, used by `pwl`,
  `trbdf2` and `dsed` (`core/include/pulsim/pwl/reinit.hpp`).
- `trbdf2` records a start whose row 0 moved a capacitor as a re-initialisation at `t_start`
  and continues from that row; it records an ideal diode's capacitor loop at `t_start` with its
  charge.
- A voltage source keeps its 3.1.0 reading on every engine: the charge a source delivers in
  zero time is not counted in its current integral (documented; counting it is task 3.1).
- New requirement in `engine-conformance`: impulse charge readings agree across engines.

Not in this change: a source edge across a capacitor after the start, sensitivity runs from an
inconsistent start, and the source's own impulse charge. They are tasks here, open.

## Impact

- Affected specs: `engine-conformance`.
- Affected code: `core/include/pulsim/pwl/reinit.hpp`, `solver/run_transient.hpp`,
  `solver/trbdf2_transient.hpp`, `dsed/builder_adapter.hpp`, `python/pulsim/_recorders.py`,
  `python/pulsim/losses.py`.
- Numbers change for circuits with such an instant. The 109 `benchmarks/circuits` YAMLs on
  `trbdf2` store bit-identical times and states before and after (none has such a start).
