# Parameter sweeps and Monte Carlo

`pulsim.sweep` runs a circuit over a grid of parameter values;
`pulsim.monte_carlo` runs it over random draws. Each run reduces to a few
scalar KPIs that you compute from the result.

```python
import pulsim as p

b = p.CircuitBuilder()
L = b.param("Lbase", 100e-6, "H", lo=1e-9)
b.add_voltage_source("Vin", "vin", "gnd", 24.0)
b.add_switch("S", "vin", "sw", 1e3, 1e-9)
b.add_diode("D1", "gnd", "sw", 1e3, 1e-9)
b.add_inductor("L", "sw", "vout", L)
b.add_capacitor("C", "vout", "gnd", 47e-6)
b.add_resistor("RL", "vout", "gnd", 10.0)
pwm = p.make_pwm_switch_fn(100e3, 0.3, b.switch_index_of("S"),
                           b.graph.num_switches)
c = b.build()

def kpis(res, params):
    return {"vout": res.avg("v(vout)", 1.5e-3, 2e-3)}   # time-weighted

sw = p.sweep(c, params={"Lbase": [47e-6, 100e-6, 220e-6], "RL.R": [5.0, 10.0]},
             kpi_fn=kpis, t_end=2e-3, dt=1e-7, switch_fn=pwm,
             parallel=True, verbose=False)
sw.kpis["vout"].reshape(sw.shape)      # 3 x 2, one row per Lbase
sw.backend                             # 'kernel'

mc = p.monte_carlo(c, distributions={"RL.R": lambda rng: rng.uniform(9.0, 11.0)},
                   kpi_fn=kpis, n_samples=8, seed=1,
                   t_end=2e-3, dt=1e-7, switch_fn=pwm, verbose=False)
mc.kpis["vout"].mean(), mc.kpis["vout"].std()
```

Point 4 (`Lbase = 220e-6`, `RL.R = 5`) equals a direct call bit for bit:

```python
direct = p.simulate(c.with_params({"Lbase": 220e-6}).with_value("RL.R", 5.0),
                    2e-3, dt=1e-7, switch_fn=pwm)
assert kpis(direct, {})["vout"] == sw.kpis["vout"][4]
print(sw.backend, sw.counters)
```

```text
kernel {'kernel_points': 5, 'symbolic_analyses': 0, 'preflights': 1}
```

## What a point is

- `params` keys are a declared parameter's name (`"Lbase"`, re-valued
  with `with_params`) or a `"device.field"` (`"RL.R"`, re-valued with
  `with_value`). `sweep` runs the Cartesian product; `shape` is the grid
  shape and `params[name][i]`, `kpis[name][i]` belong to run `i`.
- A point is the same run as `p.simulate(c.with_params(...).with_value(...),
  ...)` with the same keywords, bit for bit (point 4 above).
- The first argument may also be a function `(**params) -> CircuitBuilder`;
  every point then builds its own circuit and runs through `simulate()`.
- `kpi_fn(res, params)` returns a dict of floats. On a variable-step
  engine use the time-weighted measures (`res.avg`, `res.rms`), never
  `.mean()` over samples ([Probes](probes.md)).
- A point that raises is recorded in `failed` as `(index, message)` and
  its KPIs are NaN in the arrays; a configuration refusal (`UnsupportedError`) stops
  the sweep.

## Where the points run

With a `Circuit` on the `pwl` engine and no Python hook in the step loop
(a native schedule such as `make_pwm_switch_fn`, no `step_observer`, no
`b_extra_fn`, no closed loop), point 0 runs through `simulate()` and the
others run in the kernel without the GIL (on native threads with
`parallel=True`, `n_workers`; the `monte_carlo` call above runs there too):
`backend == "kernel"`, and `counters` reports `kernel_points`,
`symbolic_analyses` (the kernel points share the circuit's analysis,
so 0 here) and `preflights` (one per structure). The example reports
`{'kernel_points': 5, 'symbolic_analyses': 0, 'preflights': 1}`.

Otherwise each point is a `simulate()` call: serial by default; with
`parallel=True`, `backend="auto"` runs the first point, then threads if
its step loop was native and a process pool if it called Python.
`backend="process"` forces the pool (arguments must pickle).
Results are in point order and equal the serial ones on every backend.

## A sweep is not a gradient

A finite difference of two sweep points on the fixed-step engine is not
the derivative of the circuit: the switching edges snap to the grid, so
the difference jumps with the step and with the parameter step (wrong
by factors up to 13 at `T/100`). For a derivative use
`simulate(..., sensitivities=[...])` and `res.kpi(...)`, which returns the value and its gradient:
[Parameter sensitivities](sensitivities.md).

See also [Parameters and value updates](parameters.md) for `param`,
`with_params` and `with_value`.
