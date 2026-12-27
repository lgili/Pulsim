# Change: per-variable nominal values and units on results

## Why

Every absolute tolerance, band and floor in the three engines assumes that node voltages and
branch currents are of order one volt and one ampere. The `design.md` inventory lists 103 rows
of them (93 to convert). The same circuit at another impedance or voltage level is not always the same
simulation. Measured on 2026-12-27 (`design.md` §3):

- A 1e4 Ω diode bridge with its impedance scaled by 1e6 (g_off 1e-15 S, µA currents) is refused
  by all three engines (`pwl` `SingularError`, `trbdf2` "numerically singular", `dsed` a diode-law
  violation). The same circuit with g_off at 1e-13 S runs and takes all 10 recharges on every
  engine. The LU pivot test is an absolute 1e-14 in siemens.
- `trbdf2` at 100 µV source level reads the freewheel diode's loss 2.1e-3 off the same circuit
  at 100 V. Its rejected steps range from 111 to 191 across levels. Scaling `atol` with the
  voltage level restores the 100 V run step for step (2045 steps, 112 rejects).
- `pwl` at 10 MV raises a "held in a state its commutation rule forbids" warning that does
  not appear at any other level.

`SimulationResult` also carries no unit. `Circuit.unit_of(node)` knows units, but traces,
`res.avg` / `rms`, the loss summaries and the event views do not. This is listed under "Node
domains" in `docs/known-limitations.md` and in `LIMITACOES_3.2.md` §3.5.

## What Changes

- **Units on results (B).** `SimulationResult.unit(probe)` returns the unit of any probe
  (`v(node)` uses the node's domain unit, `i(dev)` the domain's through unit, and `p(dev)` W).
  `device_loss_summary` entries carry a `units` map. The event views (`commutation_events`,
  `reinit_records`) name their units. No number changes.
- **Per-variable nominals (A).** `CircuitBuilder.set_nominal(name, value)` sets nominals on
  nodes (across unit) and on state branches (inductor current, flux, winding current,
  temperature node, speed node). YAML takes a `nominal:` key. `Circuit.nominal_of(name)` reads
  a nominal back. A nominal is explicit only. `pulsim.suggest_nominals(builder)` (a new module)
  derives a proposal from sources, declared ICs and device ratings for the user to apply. It
  never applies it on its own.
- **Engines consume nominals, one call site at a time, each opt-in by declaration.** These are
  the LTE / output tolerance per state, the LU pivot and weak-conductance tests on the
  nominal-scaled matrix, the Newton update and residual tests per unknown and per row (fixed and
  variable step; the DC cascade is excluded), and the commutation, hold and restart bands
  (`held_tolerance`, `CircuitScale`, the `1e-8·(1 + |s|)` family, the `dsed` zero bands).
- **Scale-invariance battery.** The acceptance test: the same circuit at three impedance levels
  and three voltage levels, with nominals declared, reads the same per-unit numbers on every
  engine. Today's failures enter as `strict=False` xfails, and each phase flips its own cells.
- **Bit-identity.** With nothing declared, every stored row and every reading is bit-identical.
  The nominal vector is empty, and every consumer keeps its literal. No tolerance, pin or
  ratchet is loosened, and no default changes.

## Impact

- Affected specs: new capabilities `variable-nominals` and `result-units`.
- Affected code: `core/include/pulsim/ir/circuit.hpp`, `builder/circuit_builder.hpp`,
  `yaml/loader.hpp` / `emitter.hpp`, `solver/result.hpp`, `sparse/pulsim_lu_solver.hpp`,
  `solver/trbdf2_transient.hpp`, `solver/run_transient.hpp`, `pwl/nonlinear_solve.hpp`,
  `events/mode_set.hpp`, `events/mode_selector.hpp`, `dsed/builder_adapter.hpp`,
  `dsed/scheduler.hpp`, the bindings, and the new Python modules `pulsim/_units.py` and
  `pulsim/nominals.py`. `simulate()` and the trbdf2 post-run diode check gain no bytecode.
- Not cured by this change (measured): the light-load diode bridge on `trbdf2` (the 3.2 ALTA
  row) misses the same 5 of 10 recharges at every impedance level and with `atol` scaled. The
  round-off of a diode current read between two ~100 V nodes is a property of absolute node
  voltages in double precision, which a nominal does not change.
