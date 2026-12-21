# The mental model

Pulsim has **four** big pieces. Once you understand what they do, the rest of the code reads like a translation of standard MNA + Newton textbook material.

```
   ┌──────────────┐
   │ CircuitBuilder │  ──┐
   └──────────────┘     │   "name → node id" + ergonomic add_* helpers
                        │
                        ▼
   ┌──────────────┐  ┌─────────────┐
   │    Graph     │  │ DevicePool  │   topology (kind of each branch) +
   │ branches:    │  │ params:     │   per-device parameter storage
   │   from, to,  │  │   R, L, C,  │   (Resistor, Capacitor, Inductor,
   │   kind       │  │   diode, …) │   VoltageSource, MOSFET, IGBT, …)
   └──────┬───────┘  └─────┬───────┘
          │                │
          ▼                ▼
       ┌───────────────────────────┐
       │  PwlStateSpaceCache       │   For each REACHABLE switch
       │  (one factorized matrix   │   combination + dt, build the MNA
       │   per switch mask + dt)   │   matrix once, KLU-factorize once.
       └────────────┬──────────────┘
                    │
                    ▼
       ┌───────────────────────────┐
       │       run_transient       │   Fixed-dt loop: lookup the cache
       │  + optional Newton refresh │   entry for the current switch
       │  + optional event detect   │   state, solve, record sample,
       └───────────────────────────┘   call nl_refresh if any nonlinear
                                        device is present.
```

## 0. Builder → Circuit → lowered form

`CircuitBuilder` is the authoring API and stays mutable. `builder.build()`
returns a `pulsim.Circuit`: an immutable snapshot, cheap to copy (one
shared pointer) and safe to share between threads. Its *lowered form* is
exactly the builder's `Graph` + `DevicePool` at the time of `build()`, in
insertion order, so unknown indices, switch order and results are the
builder's own.

```python
c = b.build()                      # snapshot; b can keep being edited
c.devices()                        # [{name, kind, pins, fields}, ...] per branch
c.components()                     # same as b.components()
res = pulsim.simulate(c, 1e-3, dt=1e-7)   # same result as simulate(b, ...)
```

`simulate()` never runs on the circuit's shared data: it runs on a
private clone (`c.to_builder()`). Nor does it change your builder: the
topology preflight's ties (1 GΩ per floating subnet) go on the run's
own circuit, `res.circuit`, and are listed in `res.plan.ties`;
`c.with_preflight(opts)` returns `(circuit, report, ties)` without a
run. Values change by derivation too: `c.with_value("RL.R", 8.0)` and
`c.with_params(Lbase=2e-3)` return new circuits
([Parameters and value updates](parameters.md)).

A circuit carries everything the builder recorded: initial conditions
per device (`c.initial_conditions()`: a capacitor's voltage across it,
an inductor's current through it; a loop of capacitor ICs that breaks
KVL is refused when the state is synthesised, naming the capacitor),
aliases (`c.aliases()`), and control declarations (`c.controls()`: C
blocks and control-graph-driven sources, which `simulate(c)` runs).

## 1. Graph + DevicePool — the circuit description

The `Graph` stores topology: each branch has a `from` node id, a `to` node id, and a `kind` enum:

```cpp
enum class BranchKind {
    PassiveLinear,   // R, L, C
    Source,          // V-source, I-source, PWM, Sine, Pulse, VCVS
    Switch,          // controlled switch + ideal-blend diode
    Nonlinear,       // smooth IdealDiode, SH1 MOSFET, IGBT, SaturableInductor
};
```

The `DevicePool` stores **parameters** for each branch in a `std::variant`. The `StoredKind` enum mirrors the variant index so that `pool.kind_of(branch_id)` returns the actual device type at O(1) cost.

You almost never touch `Graph` or `DevicePool` directly — you go through `CircuitBuilder` (or its Python alias) and use `b.add_resistor`, `b.add_mosfet_level1`, etc.

## 2. PwlStateSpaceCache — the trick that makes Pulsim fast

A switching converter spends 99 % of its time in just a few **discrete switch configurations** (e.g. "high-side ON, low-side OFF, freewheel diode reverse-blocking" for a buck during the ON portion). For each combination, the MNA matrix is fixed.

The cache enumerates every reachable combination (`SwitchStateMask`), stamps the MNA matrix once, and KLU-factorizes it. Then `run_transient` just does:

```
for k in 0 .. N:
    t = t_start + k*dt
    mask = switch_fn(t)               # what's the switch state?
    cache_entry = cache.lookup(mask)  # O(1) hash
    cache_entry.solver.solve(b)       # already factored → just back-sub
    record sample
```

Trapezoidal-rule companion models for L and C are pre-baked into each cached entry, so the entire dynamic step is just a single triangular solve.

**Consequence:** the first build can be slow (and grows exponentially with the number of switches), but every subsequent solve is cheap. Circuits with a handful of switches (typical for SMPS) build in milliseconds and run hundreds of thousands of steps per second.

## 3. Newton refresh — for nonlinear devices

Smooth-blend `IdealDiode`, SH1 `MosfetLevel1`, Level-1 `IgbtLevel1`, and `SaturableInductor` are **not** pre-baked — their stamping depends on the operating point, which Newton has to find iteratively.

For these devices, each time step runs a Newton loop:

```
x_k+1 = x_k - (J_linear + J_nonlinear(x_k))⁻¹ · (f_linear(x_k) + f_nonlinear(x_k))
```

The "linear" Jacobian is the cached PWL one; the nonlinear refresh function (`refresh_smooth_diodes`, `refresh_mosfets_level1`, etc.) only rebuilds the contributions from the nonlinear branches each iteration. The transient kernels build the combined nonlinear refresh themselves when `pool.requires_static_refresh()` is true and the caller passed none; the stateful devices (junction capacitor, Lauritzen diode, IGBT tail, PMSM, saturable inductor) bring their own wrappers.

The Newton loop is hardened with:
- **Line search globalization** (V4)
- **Levenberg-Marquardt trust region** (V5)
- **Pseudo-transient continuation** (V10)
- **Smart warm-start with V_F0 continuation** (V9)

These kick in only when needed — most tame circuits converge in 2-5 plain Newton iterations.

## 4. Event detection — bisecting commutations

Diodes and ideal switches change state when a current/voltage crosses zero. The kernel detects the crossing within a sample step and **bisects** to find the exact `t_event`, then restarts the integration from that instant with the new switch state. This keeps the simulation accurate even when commutations happen between samples.

## 5. The run object — `Simulation`

`simulate()` is a thin layer: on `pwl` and `trbdf2` it plans the run and
hands it to a kernel object, `pulsim.Simulation(circuit, RunOptions)`.
You can drive that object yourself; with the same circuit and keywords
the run equals `simulate()`'s, row for row:

```python
c = b.build()
sim = pulsim.Simulation(c, pulsim.RunOptions(t_end=2e-4, dt=2e-7, engine="pwl"))
sim.set_switch_fn(pwm)             # a native schedule, e.g. make_pwm_switch_fn
res = sim.run()                    # same times and states as simulate(c, ..., switch_fn=pwm)
sim.plan["engine"]                 # 'pwl'
```

The constructor does the planning (preflight ties on its own copy,
routing, refusals); the run is then the steps of sections 2–4. The
attachments (`set_switch_fn`, `add_tick`, `set_step_observer`, ...),
`run_until` and `snapshot()` / `restore()` are listed in the
[API reference](api-reference.md#simulationcircuit-options-the-kernel-run-object).
The exact engine (`'dsed'`) is not run through it.

## YAML pathway

For circuits that don't need programmatic generation, you can author a YAML file and load it:

```python
loaded = p.load_yaml_file("examples/buck.yaml")   # path relative to the repo root
pwm = p.make_pwm_switch_fn(100e3, 0.5, loaded.builder.switch_index_of("Q1"),
                           loaded.builder.graph.num_switches)
res = p.simulate(loaded, switch_fn=pwm)     # t_end / dt from the file
```

A built circuit also writes itself out: `circuit.to_yaml()` emits the
lowered form (`pulsim_circuit: 1`, `nodes`, then one `devices` entry per
registry kind instance with its pins and every stored field that differs
from the kind's default, then `couplings`, `branch_form`, `parameters`,
`bindings`, `initial_conditions`, `aliases`, `probes`, `power_mosfets` and
`controls`), and `pulsim.Circuit.from_yaml(text)` reads it back with the
same `structure_hash` / `value_hash`; the result simulates bit for bit
like the original. Fields are the stored members (a resistor's `G`, not
`R`), so nothing is divided on the way back. Pickle goes through this
text, which is how `sweep(circuit, backend="process")` ships a circuit
to its workers. A C block (a Python callable) is refused by name. This
is not the authoring format below: `load_yaml_*` reads that one.

The YAML loader builds a `LoadedCircuit` with two attributes: `.builder` (the populated `CircuitBuilder`) and `.options` (the top-level `simulation:` block — `t_end`, `dt`, ...), plus read-only shortcuts (`t_end`, `dt`, `switch_names`, `node_names`, `source`). `simulate(loaded)` reads `t_end` / `dt` from it. The YAML does not carry the gate drive: build the `switch_fn` from the loaded builder, asking it for the switch's bit by name.

## How a tutorial walks through this

Every tutorial in this guide hits the same three checkpoints:

1. **Circuit description** — node list, components, switch driver.
2. **Run the transient** — call `simulate()` or the explicit pipeline.
3. **Look at the result** — print samples, plot, sanity-check against analytical expectations.

Start with [01 — RC charging](tutorials/01-rc-charging.md).
