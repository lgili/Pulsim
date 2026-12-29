# Upgrading from 3.1

Most 3.1 programs run unchanged on 3.2 and read the same numbers. Two kinds
of program stop with a typed error, and a few read a different number with no
warning. Each case below gives what 3.1 did, what 3.2 does, which figure the
exact engine (`engine='dsed'`) supports, and the edit. Every snippet was run
on 3.1.0 and on the 3.2 candidate; the numbers in the comments are the ones
they printed. The full list of changes is in the CHANGELOG (`[Unreleased]`).

| Case | 3.1.0 | 3.2 | Action |
|---|---|---|---|
| [`store_every` with `res.avg`](#store_every-with-the-readers) | 12.0026588 V | `UnsupportedError` | record in the loop, or `store_every=1` |
| [Edge function returns `t` itself](#edge-functions) | ran, `UserWarning` | `UnsupportedError` | return the first edge strictly after `t` |
| [Source charge at a capacitor loop](#source-current-integrals-include-the-zero-time-charge) | −5.0e-8 C | −1.005e-5 C | none (3.2 is right); regular part via a `Recorder` |
| [Split DC link start](#source-current-integrals-include-the-zero-time-charge) | −4.0002e-4 C | −0.0204 C | same |
| [Node average across an inductor cut](#node-averages-across-an-inductor-cut) | 14.40178 V | 24.00000 V | none (3.2 is right) |
| [`control.Integrator` limits](#controlintegrator-reaches-its-limit) | stops at 0.9 | reaches 1.0 | none (3.2 is right) |
| [`control.SampleHold` sample count](#controlsamplehold-on-a-coarse-grid) | 18 918 | 20 001 | none (3.2 is right) |

## `store_every` with the readers

On `engine='pwl'`, `res.avg`, `res.integral`, `steady_state_stats` and
`with_event_limits` of a run with `store_every > 1` now raise
`UnsupportedError`. 3.1 integrated the decimated rows, which alias with the
switching. Measure in the loop instead: a `Recorder` window sees every step
whatever `store_every` is.

```python
import pulsim
b = pulsim.CircuitBuilder(); b.add_voltage_source("Vin", "in", "0", 24.0)
b.add_switch("S", "in", "sw", 1e3, 1e-9); b.add_diode("D", "0", "sw", 1e3, 1e-9)
b.add_inductor("L", "sw", "out", 100e-6); b.add_capacitor("Co", "out", "0", 10e-6)
b.add_resistor("RL", "out", "0", 5.0)
fn = pulsim.make_pwm_switch_fn(100e3, 0.5, b.switch_index_of("S"), b.graph.num_switches)
# 3.1: res.avg('v(out)', 5e-4, 1e-3) on a store_every=10 run read 12.0026588; 3.2 refuses it
rec = pulsim.Recorder("out", ["v(out)"], keep="none", windows=[(5e-4, 1e-3)])
res = pulsim.simulate(b, 1e-3, 1e-7, switch_fn=fn, store_every=10, recorders=[rec])
print(res.recorded["out"].windows["v(out)"]["avg"][0])   # 12.0026590 (store_every=1: 12.0026590)
```

## Edge functions

A `switch_fn` with a `next_edge_after(t)` method must return the first edge
**strictly after** `t`, or `math.inf` when there is none. Returning `t`
itself (a `bisect_left` lookup) or `NaN` is refused with `UnsupportedError`;
3.1 ran it with a `UserWarning`. Use `bisect_right` and `math.inf`:

```python
import bisect, math, pulsim
b = pulsim.CircuitBuilder(); b.add_voltage_source("Vin", "in", "0", 24.0)
b.add_switch("S", "in", "sw", 1e3, 1e-9); b.add_diode("D", "0", "sw", 1e3, 1e-9)
b.add_inductor("L", "sw", "out", 100e-6); b.add_capacitor("Co", "out", "0", 10e-6)
b.add_resistor("RL", "out", "0", 5.0)
pwm = pulsim.make_pwm_switch_fn(100e3, 0.5, b.switch_index_of("S"), b.graph.num_switches)
edges = [k * 5e-6 for k in range(41)]
class Gate:
    def __call__(self, t): return pwm(t)
    def next_edge_after(self, t):                # 3.1 code used bisect_left and NaN
        i = bisect.bisect_right(edges, t); return edges[i] if i < len(edges) else math.inf
print(pulsim.simulate(b, 2e-4, 1e-7, switch_fn=Gate()).avg("v(out)"))   # 11.146292, as 3.1
```

## Source-current integrals include the zero-time charge

A voltage source that starts across a capacitor at another voltage charges
it inside one instant. 3.1 left that charge out of the source's integral on
`pwl` and `dsed` (with a `UserWarning`) and smeared it over a row on
`trbdf2`. 3.2 books it on every engine, silently: these readings change.

- `res.integral("i(V)")`, `res.avg("i(V)")`, and the input charge built from them;
- `res.integral("v(a)*i(V)")` (input energy, where the DC source holds node `a`).

`res.integral("p(V)")` does **not** change: it still reads the regular part
(open defect: it disagrees with `v(a)*i(V)` on the same source). Rows,
states and `device_loss_summary` are unchanged. There is no reader option for
the 3.1 "regular part only" figure; a `Recorder` window gives it, as does
`numpy.trapezoid` over the stored rows.

```python
import numpy as np, pulsim
b = pulsim.CircuitBuilder(); b.add_voltage_source("V", "a", "0", 10.0)
b.add_capacitor("C", "a", "0", 1e-6); b.add_resistor("R", "a", "0", 1e3)   # C starts at 0 V
rec = pulsim.Recorder("src", ["i(V)"], keep="none", windows=[(0.0, 5e-6)])
res = pulsim.simulate(b, t_end=5e-6, dt=1e-8, recorders=[rec])
print(res.integral("i(V)"))                            # 3.2: -1.005e-05 (3.1: -5e-08)
print(res.integral("v(a)*i(V)"))                       # 3.2: -1.005e-04 (3.1: -5e-07)
print(res.recorded["src"].windows["i(V)"]["integral"][0])   # -5e-08: the regular part
print(np.trapezoid(res.i("V"), res.times))             # -5e-08: the same
```

3.2 is right: the source delivers C·Δv = 1e-5 C at t = 0 plus 5e-8 C through
the resistor, and `dsed` reads −1.005e-5 C. A split DC link (400 V onto
2 × 100 µF at 0 V with 1 MΩ balancing resistors and a 100 Ω load, 100 µs)
reads `i(Vdc)` −0.0204 C where 3.1 read −4.0002e-4 C on `pwl`/`dsed` and
−0.2204 C on `trbdf2`: the series capacitance takes 50 µF × 400 V = 0.02 C.
To keep the start-up charge out, declare the capacitors' charged voltages
as initial conditions (`add_capacitor(..., 100e-6, 200.0)` on each half:
−4.0002e-4 C again).

## Node averages across an inductor cut

`res.avg` / `res.integral` of a node voltage on `pwl` and `dsed` now include
the volt-seconds of an inductor cut's spike, which no row stores. A flyback
(24 V, 200 µH : 200 µH, k = 0.99, 100 kHz, D = 0.4) read avg `v(dr)`
14.40178 V on 3.1 (both engines); 3.2 reads 24.00000 V, the transformer's
flux balance. A `Recorder` window still reads the regular part (14.40178 V).
This flyback has no clamp, so the run warns that the cuts destroy energy:
that cut is the spike the average now includes.

```python
import warnings, pulsim
b = pulsim.CircuitBuilder(); b.add_voltage_source("Vin", "in", "0", 24.0)
b.add_transformer("T", "in", "dr", "s1", "0", 200e-6, 200e-6, 0.99)
b.add_switch("S", "dr", "0", 1e3, 1e-9); b.add_diode("D", "s1", "out", 1e3, 1e-9)
b.add_capacitor("Co", "out", "0", 20e-6); b.add_resistor("RL", "out", "0", 10.0)
fn = pulsim.make_pwm_switch_fn(100e3, 0.4, b.switch_index_of("S"), b.graph.num_switches)
with warnings.catch_warnings():               # the cut warning is expected here: no clamp
    warnings.simplefilter("ignore", UserWarning)
    res = pulsim.simulate(b, 2e-3, 1e-7, switch_fn=fn)
print(res.avg("v(dr)"))   # 3.2: 24.00000 (3.1: 14.40178); dsed: 24.00000
```

## `control.Integrator` reaches its limit

An `Integrator` clamped at ±1 integrating 0.3 per step stopped at 0.9 on 3.1
; 3.2 clamps it at the limit, as the integrator law says.

```python
import pulsim
it = pulsim.control.Integrator(gain=1.0, output_min=-1.0, output_max=1.0)
print([round(it.update(x=0.3, dt=1.0), 3) for _ in range(5)])
# 3.2: [0.3, 0.6, 0.9, 1.0, 1.0]   3.1: [0.3, 0.6, 0.9, 0.9, 0.9]
```

## `control.SampleHold` on a coarse grid

A `SampleHold` with a 10 µs period driven on a 1 µs grid for 0.2 s missed
samples on 3.1 (18 918 distinct outputs); 3.2 takes one per
period plus t = 0 (20 001).

```python
import pulsim
sh = pulsim.control.SampleHold(sample_period=1e-5); n, last = 0, None
for k in range(200001):
    y = sh.update(input_value=float(k), t=k * 1e-6)
    if y != last: n, last = n + 1, y
print(n)   # 3.2: 20001   3.1: 18918
```

## Defaults

Diffing `inspect.signature` of every public callable between 3.1.0 and 3.2
finds one changed default and two new keywords:

| Callable | Parameter | 3.1.0 | 3.2 | Effect |
|---|---|---|---|---|
| `compute_dc_op` | `device_path` | `'legacy'` | `None` | `None` still means `'legacy'`; with `strategy='settle'` an explicit `device_path` is now refused (it cannot be honoured) |
| `simulate` | `edge_limits` | — | `None` | new; `None` means `False` |
| `simulate` | `interp_tol` | — | `None` | new; `None` means 1e-3 |

Names that warn from 3.2 (`DeprecationWarning`, removed in 4.0) still run:
see [Removed in 4.0](migration-3.0.md#removed-in-40).
