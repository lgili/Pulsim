# Scaling and units

Every absolute tolerance in a simulator is a number in volts or amperes. `1e-8` is tight for a
100 V converter and meaningless for a 3 uA sensor bias; `1e-9 V` is unreachable on a 400 kV
node, where one unit in the last place is `6e-11 V`. Pulsim lets a circuit say how large its
unknowns are, and reads its absolute tolerances **per unit of that size**.

## What a nominal is

A nominal is the expected **magnitude** of one unknown: a node voltage or the current of a
device that has one (an inductor, a voltage source, a branch-form switch).

```python
b.set_nominal("bus", 400.0)        # a node: volts (or the node's own unit)
b.set_nominal("i(L1)", 20.0)       # a device current: amperes
b.set_nominal("out", 3.3, through=5e-6)   # also the current scale of the node's KCL row
```

- It is an order of magnitude, not a precision and not a limit. `400` and `300` behave alike;
  `4e5` on a 400 V node does not. A nominal declared too small makes the variable-step
  engines take more steps; one declared far too large is capped at 10 times the largest value
  of its kind in the solution, and the run says so in a warning.
- Nothing declared: every result is bit for bit what it was. Declaring is opt-in per unknown;
  an unknown without a nominal counts as 1.
- `pulsim.suggest_nominals(builder)` proposes values from the sources and initial conditions
  (it applies nothing). `builder.nominal_of(name)` reads one back. In YAML: a `nominals:` list.
- Units are separate and need no declaration: `res.unit("v(out)")`, `res.state_units` and the
  `units` maps of the loss summary and of the event records come from the circuit's domains
  ([Node domains](domains.md)).

## What reads it today

| Engine | What becomes per unit of nominal |
|---|---|
| `pwl` | Newton's step test of the transient solves: `|dx_k| < tol_newton_dx * max(1, nu_k)`. A group of nodes held to the rest of the circuit only through conductances at or below `1e-6 * rho / nu` (off devices, megohm ties) is judged on what its equations can resolve: its common step passes when it changes the group's summed current balance by no more than round-off. The DC operating point keeps the absolute test. |
| `trbdf2`, `integrator='esdirk43'` | The local-error scale of each capacitor voltage and inductor current: `atol * nu_k + rtol * max|y_k|`. |
| `dsed` | Nothing yet. |

Still absolute everywhere (planned, see `known-limitations.md`): pivot tests, the event and
hold bands (`1 V` / `1e-12 A` floors), the remaining `atol` tests of `trbdf2`, the output rule
of `dsed`, the readers' floors.

## When to declare one

- The circuit lives far from 1 V / 1 A: kilovolts, microamperes, or both in one netlist.
- A variable-step run takes many more steps, or rejects many more, than the same circuit at
  ordinary levels.
- `engine='pwl'` warns that Newton solves were accepted at round-off, or aborts with
  `||dx||` a few 1e-9 V on a node at hundreds of volts.
- A part of the circuit floats behind off devices (a rectifier in discontinuous conduction, a
  floating source): declare the level of every node of it. A step that fails on an undeclared
  node is not relieved (a six-step drive ran to its end with all eleven voltage nodes
  declared, and stood at 1.2 % of its solves at the iteration budget with the three motor
  phases left out).

Declare the nodes that carry the level (a bus, a rail, a rectifier output) and the currents of
the inductors; the rest can stay undeclared.

## Three worked examples

The same half-wave rectifier with a freewheel diode (sine source, two diodes, L, C, R) at
three levels, on `engine='trbdf2'` at default tolerances. "Per unit" divides by the level, so
a scale-free run reads the 100 V / 10 Ohm circuit's numbers (output 36.6715 V, freewheel-diode
loss 65.590 mW, 2045 steps, 112 rejected). Measured on macOS arm64, 2026-12-29.

The deviations below are from that 100 V run, per unit: they measure how much the level
alone moves a reading, not the engine's accuracy.

### A 400 kV line

The rectifier at 400 kV peak (source 4000 times larger, same impedances).

```python
for n in ("a", "k", "o"):
    b.set_nominal(n, 4e5)
b.set_nominal("i(L)", 4e4)
```

| Reading (per unit) | Undeclared | Declared |
|---|---|---|
| Freewheel-diode loss | +1.2e-5 | +3.2e-6 |
| Output voltage | +3.4e-7 | +1.1e-7 |
| Steps (rejected) | 2467 (190) | 2052 (148) |

Undeclared, `atol = 1e-8 V` is 2.5e-14 of the level: the error control works on `rtol` alone
and takes 20 % more steps than at 100 V.

### A 3.3 V rail with a microampere load

The same rectifier at 3.3 V peak with every impedance 1e5 times larger: 33 uA peak.

```python
for n in ("a", "k", "o"):
    b.set_nominal(n, 3.3)
b.set_nominal("i(L)", 3.3e-6)
```

| Reading (per unit) | Undeclared | Declared |
|---|---|---|
| Freewheel-diode loss | +3.3e-4 | -3.6e-5 |
| Output voltage | -1.0e-5 | +4.5e-7 |
| Steps (rejected) | 1816 (83) | 1930 (110) |

Undeclared, `atol = 1e-8 A` is 3e-4 of the inductor current: the run stops controlling the
error of the current that carries the whole circuit.

### An 800 V stage beside a 5 V one

Two copies in one netlist: one at 800 V / 10 Ohm, one at 5 V / 1 MOhm (5 uA).

```python
for pre, v, i in (("hv_", 800.0, 80.0), ("lv_", 5.0, 5e-6)):
    for n in ("a", "k", "o"):
        b.set_nominal(pre + n, v)
    b.set_nominal(f"i({pre}L)", i)
```

| Reading (per unit, either copy) | Undeclared | Declared |
|---|---|---|
| Freewheel-diode loss | +2.0e-4 | +3.2e-6 |
| Output voltage | -4.5e-6 | +1.1e-7 |

One scalar `atol` cannot fit both stages; a nominal per unknown does.

What remains after declaring (a few 1e-6 to a few 1e-5 on the loss, a different count of
rejected steps) is the `trbdf2` tests that are still absolute.

The script is `python/tests/test_scale_invariance.py`'s half-wave circuit; the battery there
runs four circuits over impedance and voltage levels on every engine.

## See also

- [API reference: nominal values](api-reference.md)
- [Node domains and units](domains.md)
- [Known limitations](known-limitations.md)
