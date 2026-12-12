# Report both limits of every event on the variable-step engine

## Why
A scope built on a result needs, at every switching event, the instant and the values
just before and just after. `pwl` and `dsed` record them (`right_limit_index`,
`right_limit_states`, `inner_events`, `with_event_limits()`). On `trbdf2` (and its
`esdirk43` integrator) a gate edge of a circuit without a stateful device stored no right
limit: the only after-value was the post-edge probe row, a probe length later (a 16 MHz
ring at a 510 ps probe read 12.52 V for 10.009 V), and an edge at a step boundary or a
controller tick had no after-value at all. The stored rows were not marked either, so a
reader told the probe rows from the step ends by their size (review 2026-12-11v, gaps 1-5).

## What Changes
- `trbdf2` / `esdirk43` store the right limit of every gate edge and source corner the
  engine restarts at, on every path (probe committed, probe slots, step boundary, tick):
  the states of the edge instant held, every other unknown solved in the new mode there.
  Without a stateful device it is the edge probe's back-substitution with its own factor
  (no factorization); with a Newton law, or where the states are fixed by the equations,
  the probe itself when its states moved less than the step tolerance over it, else (not
  with a Newton law, not on a sensitivity run) a probe 1e-3 of the edge probe long.
- They also store the right limit of a start settle that changed the mode row 0 records
  (as `pwl` does) and of a chatter break's decision, so every change of the stored mask
  between two rows of the shipped benchmark runs is a reported event (before: 42 042 of
  47 798 changes had none).
- New keyword `simulate(edge_limits=...)`, `trbdf2` only, default False (opt-in since
  2026-12-12: on by default it moved 28 derived readings of the references away from `dsed`,
  a Shockley-diode clamp by kilovolts). False keeps the records before 3.2. Measured on five shipped circuits (best of 7, 2026-12-12): +0 % to
  +4.4 % wall with the records (boost PFC 46.9 -> 48.2 ms, two-phase interleaved boost
  4.30 -> 4.49 ms, PWM RC 1.39 -> 1.45 ms; the two bucks within 1.5 %), peak RSS +0 to
  +2 MB; with `edge_limits=False` within 1.5 % of the run before. The diode audit inside
  simulate() reads the step starts and the edge layer only on demand.
- New per-row mark `SimulationResult.probe_rows` (bool per stored row; C++
  `SimulationResult::probe_rows`, the increasing row indices): True on the post-edge and
  post-event probe rows, which are no step's end. False everywhere on `pwl` and `dsed`.
  `with_event_limits()` / `with_right_limits()` / `with_inner_events()` carry it.
- The stored `times` and `states` are unchanged bit for bit; `res.avg` / `res.integral` on
  `trbdf2` now start the step after such an edge at its right limit (as they did for
  stateful circuits).

## Impact
- Affected specs: transient-timestep
- Affected code: `core/include/pulsim/solver/trbdf2_transient.hpp`,
  `core/include/pulsim/solver/result.hpp`, `python/bindings.cpp`,
  `python/pulsim/_result_views.py`, `python/pulsim/_diode_state.py`, `python/pulsim/__init__.py`,
  `core/include/pulsim/sim/options.hpp`, `python/sim_bindings.cpp`, `python/pulsim/_pulsim.pyi`,
  `docs/solvers.md`, `docs/api-reference.md`, `docs/known-limitations.md`
