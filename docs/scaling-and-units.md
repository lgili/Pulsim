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
  engines take more steps; one declared far too large is capped, on `pwl`, `trbdf2` and
  `esdirk43` alike, at 10 times the largest value its kind (voltages, currents, ...) has
  reached in the run, and the run says so once in a `pulsim.NominalWarning` that names the
  unknown and the value to declare (only a nominal you declared is named; the default 1 of
  an undeclared unknown is capped silently). The cap follows the run: it starts low and
  only rises, so no accepted step was judged by a looser tolerance than a later one. Over
  the run's first 1e-6 of its span the declared value is used as declared: a cap that
  follows a zero start down judges relative only and pushes the first steps to the step
  floor (with a nominal of 1 on every unknown a 100 V rectifier takes 2031 steps for 2045
  and reads 2.7e-7 from the undeclared run).
  The cap bounds the tolerance at 10 times the honest one, not at it: esdirk43, whose
  result follows `atol` in proportion on a rectifier, read 2.5e-5 from the honestly
  declared run with nominals 1000 times too large (6.8e-4 uncapped; `trbdf2` 5e-8).
- A node without a declaration follows the largest nominal declared on a node of the same
  unit that it reaches through devices (not through ground): declare a converter's DC bus
  and its switch nodes, motor phases and rectifier nodes take the bus's nominal. A gate
  driver, a control node, a thermal node, or a part behind a transformer does not follow:
  declare it if it needs one. A KCL row follows the declared currents of its network the
  same way. `nominal_of(name)` still reads only what was declared;
  `circuit.nominal_tables()` reads what the engines use.
- A small-signal node wired to a declared bus follows the bus, which is too loose for it:
  declare it. Measured on `trbdf2`, a 95 uV filtered shunt node (0.1 mOhm shunt in the
  return of a 325 V rectifier): average 3.4e-5 from the reference with nothing declared,
  4.2e-4 with the bus alone declared (peak 1e-6 -> 5.9e-4), 2.9e-5 with the sense nodes
  declared too. No warning is raised: the cap is per kind and the bus keeps it high.
  With a 10 mOhm shunt (10 mV) the bus alone reads 4.5e-5 against 2.9e-5.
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
| `trbdf2`, `integrator='esdirk43'` | Every test that used the scalar `atol`: the local-error scale of each capacitor voltage and inductor current (`atol * nu_k + rtol * max|y_k|`), the jump and commutation-instant tests, the held-inductor and no-state tests, the dense-output floor, and the noise floors of the probe rows (a current: `atol * rho_r`). |
| every engine, `dsed` included | The singular-pivot test of the step matrix: a pivot under the absolute `1e-14` is accepted when it is at least `1e-14 * rho_r / nu_c`, so a microampere circuit factors like its ampere copy. Pivot choice does not change. |
| the loss summary's diode check | The 1 mV bands of the "held in a state its commutation rule forbids" check are `1e-3` of the diode's nominal. |

Still absolute everywhere (planned, see `known-limitations.md`): the event and hold bands
(`1 V` / `1e-12 A` floors), the weak-conductance thresholds of the island finder, the output
rule and the significance bands of `dsed`, the other readers' floors.

Every warning about nominals is a `pulsim.NominalWarning` (a `UserWarning`), so one filter
silences or raises them. The raw kernel entries (`run_transient`, ...) take no circuit and
cannot read nominals: they say so, naming the unknowns. `sweep_path_aware` and
`monte_carlo_path_aware` run each point through `simulate()` when the builder declares
nominals, so the nominals are read (the kernel replay is not used then).

## When to declare one

- The circuit lives far from 1 V / 1 A: kilovolts, microamperes, or both in one netlist.
- A variable-step run takes many more steps, or rejects many more, than the same circuit at
  ordinary levels.
- `engine='pwl'` warns that Newton solves were accepted at round-off, or aborts with
  `||dx||` a few 1e-9 V on a node at hundreds of volts.
- A part of the circuit floats behind off devices (a rectifier in discontinuous conduction, a
  floating source): declare the level of one node of it, or of the bus it feeds. The nodes it
  reaches through devices follow: a PFC stage feeding a six-step motor drive, with 400 V
  declared on its DC bus alone, ran its 0.5 s with 16 of 2 882 098 Newton solves at the
  iteration budget, sample for sample the run with all eleven voltage nodes declared (with
  nothing derived, the bus alone left 0.34 % of the solves at the budget).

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
| Steps (rejected) | 2467 (190) | 2110 (156) |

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
| Freewheel-diode loss | +3.3e-4 | +3.2e-6 |
| Output voltage | -1.0e-5 | +1.1e-7 |
| Steps (rejected) | 1816 (83) | 2110 (156) |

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
| Freewheel-diode loss | +2.0e-4 | +6.3e-6 |
| Output voltage | -4.5e-6 | +1.1e-7 |

One scalar `atol` cannot fit both stages; a nominal per unknown does.

The declared runs agree with each other, level to level, within 1e-9 (the 400 kV line and
the 3.3 V rail read the same per-unit numbers to ten digits, in the same 2110 steps). What
remains against the reference (3e-6 on the loss) is the reference itself: it is the 100 V
circuit undeclared, judged at `atol`, where a declared run is judged at `atol * nominal`.

The script is `python/tests/test_scale_invariance.py`'s half-wave circuit; the battery there
runs four circuits over impedance and voltage levels on every engine.

## See also

- [API reference: nominal values](api-reference.md)
- [Node domains and units](domains.md)
- [Known limitations](known-limitations.md)
