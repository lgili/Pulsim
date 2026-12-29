# Custom Code Blocks (C / C++ / Python)

A **C block** is a PSIM-/Simulink-style **sampled subsystem** you wire
into the circuit. It does three things, every block step:

1. **reads** a set of circuit signals (its *inputs*),
2. runs **your code** at a sample rate **you choose**,
3. **drives** signals back into the circuit (its *outputs*).

Reach for it when your logic doesn't map to a fixed component — digital
control laws, lookup tables, protection/interlocks, state machines,
soft-start sequencers, or a custom behavioural model. The step code can
be **Python**, **C**, or **C++** behind one interface.

Everything lives in `pulsim.c_block` and is re-exported on the top-level
package (`pulsim.add_c_block`, `pulsim.wire_c_blocks_from_yaml`,
`pulsim.CBlockHandle`, `pulsim.CBLOCK_ABI`).

!!! info "No kernel rebuild"
    A C block is pure-Python orchestration on top of Pulsim's existing
    per-step hooks (a throttled `step_observer` + `b_extra` residual
    injection). `add_c_block` registers the block on the builder and
    `simulate()` picks it up automatically — you just call `simulate`.

---

## Quick start

A proportional gain that reads `V(vout)` and drives a control node. The
inline C is compiled when `add_c_block` runs, so this needs a C compiler on
the `PATH` (`$CC`, `cc`, `gcc` or `clang`); without one `add_c_block` raises
`RuntimeError: c_block: no C/C++ compiler found for inline source`. Pass a
precompiled library with `lib=`, or a Python step with `fn=` (slower, see
[Python](#python)), instead:

```python
import pulsim as p

b = p.CircuitBuilder()
b.add_voltage_source("Vin", "vout", "gnd", 2.0)   # stand-in source
b.add_resistor("Rin", "vout", "gnd", 1e3)
b.add_resistor("Rout", "ctrl", "gnd", 1e3)

p.add_c_block(
    b,
    inputs =[("v", "vout")],          # read the vout node voltage
    outputs=[("v", "ctrl", "gnd")],   # drive a controlled voltage source
    dt=1e-4,                          # block sample time (100 µs)
    lang="c", code="out[0] = 3.0 * in[0];",   # control law (inline C)
)

res = p.simulate(b, t_end=2e-3, dt=2e-6)
print(res.v("ctrl")[-1])              # ≈ 6.0  (= 3 · 2.0)
```

---

## At a glance

| Topic | API |
|---|---|
| Add a block | `add_c_block(builder, inputs, outputs, *, dt, fn= \| lib= \| code=)` |
| Input wires (read) | `("v", node)` node voltage · `("i", branch)` branch current |
| Output wires (drive) | `("v", n+, n-)` controlled V source · `("i", n+, n-)` controlled I source |
| Output wires (switches) | `("gate", switch)` ON while > 0.5 · `("duty", switch, freq_hz[, phase_s])` PWM by duty |
| Sample time | `dt` — fires at `t=0`, then every `dt`; zero-order hold between |
| Python | `fn=callable` |
| Compiled C/C++ | `lib="block.so"` (+ `symbol=`) |
| Inline C/C++ | `code="…", lang="c"\|"cpp"` |
| From YAML | `wire_c_blocks_from_yaml(loaded, spec)` |
| Inspect at runtime | the returned `CBlockHandle` (`.outputs`, `.state`, `.n_fires`) |

---

## The step interface

Whatever the language, the block implements the **same logical step**,
invoked once per `dt`:

```
step(t, dt, in[N], out[M], state)
```

| Argument | Meaning |
|---|---|
| `t` | current time (s) |
| `dt` | the block sample time (s) — *not* the simulation `dt` |
| `in` | the `N` input wires, sampled at this step (read-only) |
| `out` | write the `M` outputs here; held until the next block step |
| `state` | persists across steps — a dict (Python) or an opaque pointer (C/C++) |

`N` and `M` are simply `len(inputs)` and `len(outputs)` — you choose them.

---

## Writing the block

### Python

The step is a plain callable. Write `out` in place, or `return` a
length-`M` sequence.

`fn=` runs one Python call per block step and warns with a
`DeprecationWarning` saying so (the block still runs): prefer `code=` (inline C, as in the quick
start) or `lib=` for a step the kernel runs without Python.

```python
def step(t, dt, inp, out, state):
    # stateful example: a leaky integrator + gain
    state["z"] = 0.99 * state.get("z", 0.0) + inp[0] * dt
    out[0] = 2.0 * inp[0] + state["z"]

p.add_c_block(b, inputs=[("v", "vout")], outputs=[("v", "ctrl", "gnd")],
              dt=1e-4, fn=step, state={"z": 0.0})
```

For hot loops, a Numba-jitted function works too (see
`pulsim.fast_block`).

### Inline C / C++

`code` is the **body** of the step function. In scope: `in`, `out`,
`n_in`, `n_out`, `t`, `dt`, `state`. Pulsim wraps it in the ABI,
compiles it once with the system compiler, and caches the result (keyed
by source + flags), so repeat runs don't recompile. The cache is per user
(`pulsim._native_cache`): `~/Library/Caches/pulsim/cblock` (macOS),
`$XDG_CACHE_HOME` or `~/.cache/pulsim/cblock` (Linux),
`%LOCALAPPDATA%\pulsim\cblock` (Windows), mode 0700. A cached library
another user owns, that others can write, or that is a symlink is deleted
and rebuilt, never loaded; a cache directory that is not yours and private
is refused. A C block is sampled, explicit code (ZOH outputs); an implicit
device the Newton solver iterates on is an external device
(`docs/external-devices.md`).

```python
# C
p.add_c_block(b, inputs=[("v", "vout")], outputs=[("v", "ctrl", "gnd")],
              dt=1e-4, lang="c", code="out[0] = 0.5 * in[0];")

# C++ (math from <cmath> available)
p.add_c_block(b, inputs=[("v", "vout")], outputs=[("v", "ctrl", "gnd")],
              dt=1e-4, lang="cpp", code="out[0] = std::tanh(in[0]);")
```

`<math.h>`/`<cmath>`, `<string.h>`/`<cstring>`, `<stdlib.h>`/`<cstdlib>`
are pre-included. Extra headers/libraries:

```python
p.add_c_block(b, ..., lang="c", code="...",
              include_dirs=["/opt/mylib/include"],
              extra_compile_args=["-ffast-math"],
              extra_link_args=["-lm"])
```

### Precompiled C / C++ shared library

Ship a `.so`/`.dll`/`.dylib` that exports the [ABI](#the-c-abi). Useful
for larger blocks, shared IP, or code you don't want recompiled.

```c
/* my_block.c */
#include "pulsim_cblock.h"   /* or copy the prototypes from p.CBLOCK_ABI */
#include <stdlib.h>

void *pulsim_cblock_init(int n_in, int n_out) {
    return calloc(1, sizeof(double));          /* one state word */
}
void pulsim_cblock_term(void *s) { free(s); }

void pulsim_cblock_step(const double *in, int n_in,
                        double *out, int n_out,
                        double t, double dt, void **state) {
    double *acc = (double *)(*state);
    *acc += in[0] * dt;                        /* integrate */
    out[0] = 0.5 * in[0] + *acc;
}
```

Compile (note `-shared -fPIC`):

```bash
cc  -shared -fPIC -O2 my_block.c   -o my_block.so      # Linux/macOS (C)
c++ -shared -fPIC -O2 my_block.cpp -o my_block.so      # C++ (keep extern "C")
cl /LD my_block.c                                       # Windows (MSVC)
```

```python
p.add_c_block(b, inputs=[("v", "vout")], outputs=[("v", "ctrl", "gnd")],
              dt=1e-4, lib="my_block.so")
# multiple blocks in one library → pass symbol="my_other_step"
```

!!! tip "Same code, both compilers"
    The ABI is `extern "C"`, so the **same** `.c` file compiles as C or
    C++. In C++ keep the `extern "C"` linkage (the shipped header and the
    inline `lang="cpp"` template do this for you) so the symbols aren't
    name-mangled.

---

## The C ABI

The contract a compiled block must satisfy — available as the string
`pulsim.CBLOCK_ABI` and as the shipped header `pulsim/cblock_abi.h`:

```c
/* required */
void  pulsim_cblock_step(const double *in, int n_in,
                         double *out, int n_out,
                         double t, double dt, void **state);
/* optional */
void *pulsim_cblock_init(int n_in, int n_out);   /* allocate state */
void  pulsim_cblock_term(void *state);           /* free state */
```

- `in` / `out` — contiguous `double` buffers of length `n_in` / `n_out`.
  Read `in`, write `out`.
- `state` — an opaque pointer **you own**. Either allocate it in
  `pulsim_cblock_init` (its return value is passed back as `*state` to
  every `step`, and to `term`), or lazily inside `step` via
  `if (!*state) { *state = malloc(...); }`. `pulsim_cblock_term` runs
  when the block handle is garbage-collected.
- Symbol names are configurable via `symbol=` (default
  `pulsim_cblock_step`; `init`/`term` use the `…_init`/`…_term` suffixes).

---

## Wires — reading and driving the circuit

### Inputs (read)

| Wire | Reads |
|---|---|
| `("v", "node")` | the node voltage `V(node)` |
| `("i", "branch")` | the current through an inductor or source `branch` |

Input wires are resolved to state-vector locations when you call
`add_c_block`, so add the block **after** the circuit topology is built.

### Outputs (drive)

Each of these output wires creates **one controlled source** (the
wires that drive a switch instead are in the next section):

| Wire | Imposes |
|---|---|
| `("v", "n+", "n-")` | a voltage `V(n+) − V(n−) = out[k]` |
| `("i", "n+", "n-")` | a current `out[k]` flowing from `n+` to `n−` |

Outputs are injected through Pulsim's `b_extra` path, which is part of
the `pwl` and `trbdf2` engines — see [Engines](#engines-and-limits).

### Outputs that drive switches

An output can also drive a controlled switch of the circuit, with no
source and no `switch_fn` of your own:

| Wire | Drives |
|---|---|
| `("gate", "S1")` | `S1` is ON while `out[k] > 0.5`; it changes at the block's steps |
| `("duty", "S1", freq_hz)` | `S1` by PWM: `out[k]` is the duty (0..1) of a `freq_hz` carrier |
| `("duty", "S1", freq_hz, phase_s)` | the same, with the carrier delayed by `phase_s` seconds |

```python
# One block, three independent outputs: a PWM leg, a logic gate, a reference.
p.add_c_block(
    b,
    inputs =[("v", "vout")],
    outputs=[("duty", "S1", 20e3),      # 20 kHz PWM, duty = out[0]
             ("gate", "S2"),            # ON while out[1] > 0.5
             ("v", "ref", "gnd")],      # controlled voltage = out[2]
    dt=50e-6, lang="c",
    code="""
        out[0] = 0.5 - 0.02 * (in[0] - 5.0);   /* duty */
        out[1] = in[0] < 6.0;                  /* enable */
        out[2] = 5.0;
    """)
res = p.simulate(b, t_end=20e-3, dt=1e-6)      # no switch_fn needed
```

- **`gate`** has the block's time resolution: a PWM you compute yourself
  and write to a `gate` output can only change at a block step.
- **`duty`** has the engine's: the carrier edges follow
  `pulsim.control.pwm_on(t, 1/freq_hz, duty, phase_s)`. `trbdf2` lands a
  step on each edge and `pwl` splits the step at it (its default since
  3.0; with `discontinuity_restart=False` or
  `enable_substep_state_correction=False` the edge moves to a grid
  step). The duty is re-read at every
  block step, so a block slower than the carrier updates it once per
  several periods and a faster one can move it inside a period.
- The duty is clamped: above 1 the switch stays ON, below 0 (or NaN) it
  stays OFF. The phase acts modulo the carrier period (`125e-6` and
  `-75e-6` give the same 10 kHz carrier as `25e-6`).
- The switch is named (`"S1"`): a switch, MOSFET, IGBT or thyristor
  added before the block. A diode has no gate and is refused, and so is
  an index (`("gate", 0)`, also `True` or `0.0`): indices move while the
  circuit grows. A carrier frequency that is not a positive finite number
  (or a phase that is not a finite number) is refused; a numeric string
  such as `"20e3"` is read as that number (PyYAML reads `20e3` without a
  dot as a string). Each refusal names `outputs[k]` and leaves the circuit
  as it was. Blocks are named `C block 'name' (#k)`, `k` their position
  in the builder, so two blocks left at the default name can be told apart.
- Give each switch one driver. Two gate / duty wires on one switch, in
  one block or two, are refused when the block is added. `simulate()`
  refuses a closed loop on a switch a block drives, and two closed loops
  on one switch (block or not), naming the switch and both drivers. That
  covers the gates whose switches pulsim knows: `bind_pi_to_switch`, a
  control graph's `gate` / `make_pwm_switch_fn` /
  `make_multi_pwm_switch_fn`, passed as `closed_loops=` or `switch_fn=`,
  also inside `functools.partial` or `make_combined_switch_fn` (nested
  too). `make_combined_switch_fn` itself refuses, when called, two such
  gates on one switch (a plain schedule beside one still combines). One
  loop reached twice (in `closed_loops=` and, in a partial or a
  combination, in `switch_fn=`) is one driver and runs. A function you write yourself is opaque, including one that calls
  a loop's `switch_fn` (`lambda t: loop.switch_fn(t)`): its switches are
  not known before the run, and a switch that both it and a block set is
  ON when either says ON.
- A switch no wire and no `switch_fn` drives stays open, whatever
  `undriven=` says (that policy applies only when nothing at all drives
  the circuit's switches).
- `simulate(sensitivities=...)`, `periodic_steady_state` and the exact
  engine refuse a circuit whose block drives switches, by name.
- With `start_from_dc_op=True` the operating point sees every block
  output at 0 (a source wire at 0 V / 0 A, a gate or duty wire OFF): the
  block's first step runs at `t_start`, after the operating point. The run
  says so with a `RuntimeWarning` naming the blocks. A buck whose gates
  come from a block starts at v(out) = 0.059 V where the same PWM from a
  `switch_fn` starts at 12 V; pass `initial_state=` for a start of your
  own. (Running each block once before the operating point would advance
  a stateful block and read its inputs from a guess, so it is not done.)

### Frequency-domain analyses

| Analysis | With a C block |
|---|---|
| `pulsim.fra.run_fra` | runs the block; on a buck whose gates come from a `code=` block, `H` matched the same PWM given as `switch_fn` to rel 1e-6 |
| `run_ac_sweep` | continues each point with `resume_from`: a Python `fn=` block (its state in the `state` dict) runs and matched the `switch_fn` response to rel 1e-6 (it also warns about the operating point, above); a `code=` block is refused before the first run, by name, as is a `lib=` library that exports no `pulsim_cblock_save` / `_restore` pair, and a `fn=` that closes over a list, dict or array |
| `steady_state(dt=...)` | the same copy rule as `run_ac_sweep` |
| `periodic_steady_state` | refuses any C block by name (its period runs tick no block) |
| `run_mna_sweep` | the kernel path (`freqs` and `v_in_branch_id` given) runs no block: a gate-only block is held at `mask=` like a `switch_fn` (same `H`); a block with a `v` / `i` source wire is refused by name, since the loop it closes would be left out (an RC low-pass loaded by such a block read \|H\| 0.847 at 10 Hz against 0.477) — use `run_ac_sweep`, `run_fra` or `use_kernel=False` |

---

## Sample time, ZOH, and the one-sample delay

`dt` is the block's **own** rate, independent of the simulation step.
The step fires at `t = 0` and at each subsequent multiple of `dt`;
between firings the outputs are **held constant** (zero-order hold) —
exactly how a discrete controller sees a continuous plant.

```python
# Block runs at 20 kHz while the sim integrates at 500 kHz:
p.add_c_block(b, ..., dt=50e-6, fn=step)   # sim with dt=2e-6
```

- `dt` must be ≥ the simulation `dt`; if smaller it is **clamped** to the
  sim step with a warning. Pass `sim_dt=` to `add_c_block` if you want
  that check to run at build time rather than at `simulate`.
- There is a **one-sample delay** in the feedback path: the output
  applied during a step was computed from the *previous* block step's
  inputs. This is inherent to any sampled block (same as PSIM/PLECS
  discrete C blocks). Algebraic (zero-delay feedthrough) blocks are not
  supported.

---

## State management

| Language | State |
|---|---|
| Python | the `state` dict argument; persists across steps. Seed it with `state={...}` on `add_c_block`. |
| Compiled C/C++ | the opaque `*state` pointer — allocate in `init` (or lazily), free in `term`. One instance per `add_c_block` call. |
| Inline C/C++ | works the same via `*state`. **Caveat:** a `static` variable in inline code is shared by every block compiled from *identical* source (they share one cached library) — use `*state` for per-instance state. |

Every `simulate()` without `resume_from=` starts each block over: the
Python `state` dict goes back to the one passed to `add_c_block`, and a
compiled block's `term` (if any) then `init` (if any) run again, with
`*state` set to `NULL` in between. A library with no `init` that
allocates lazily needs a `term`, or each run leaks that allocation;
a `static` variable outside `*state` is never reset.

---

## From YAML

Declare blocks declaratively and wire them after loading the circuit:

```python
loaded = p.load_yaml_file("drive.yaml")
p.wire_c_blocks_from_yaml(loaded, [
    {
        "name": "duty_ctrl",
        "inputs":  [["v", "vout"]],
        "outputs": [["v", "ctrl", "gnd"]],
        "dt": 1e-4,
        "lang": "c",
        "code": "out[0] = 0.5 * in[0];",
    },
])
res = p.simulate(loaded.builder, t_end=..., dt=2e-6)
```

`spec` may be a Python list of dicts (shown) or a YAML string. Per-block
fields:

| Field | Required | Notes |
|---|---|---|
| `inputs` | yes | list of `[kind, name]` wires |
| `outputs` | yes | list of `[kind, n+, n-]` wires |
| `dt` | yes | block sample time (s) |
| `code` + `lang` | one of | inline source |
| `file` + `lang` | one of | path to a source file (read as `code`) |
| `lib` | one of | path to a precompiled library |
| `symbol` | no | step symbol name |
| `name` | no | block / output-source name |
| `include_dirs`, `extra_compile_args`, `extra_link_args` | no | compiler passthrough |

(Python `fn` callables can't be serialised, so YAML blocks use
`code` / `file` / `lib`.) Output wires take the same forms as in
Python, switch wires included (`[duty, S1, 20e3]`, `[gate, S2]`). A
refused block raises the error it would raise anyway, prefixed with its
position and, where the key is not already named, the key:
`c_blocks[1]: add_c_block('mod'): outputs[0] = ...`,
`c_blocks[0] dt: could not convert string to float: 'abc'`,
`c_blocks[0] outputs[0]: 5 is not a wire list ...`,
`c_blocks[0] code: c_block: inline c: compile failed: ...`.

---

## Worked example: a discrete PI controlling a converter

A PI compensator living entirely in a C block, regulating an LC output
to a voltage setpoint:

```python
b = p.CircuitBuilder()
b.add_inductor("L", "sw", "out", 10e-3)
b.add_capacitor("C", "out", "gnd", 10e-6)
b.add_resistor("R", "out", "gnd", 10.0)

setpoint, Kp, Ki, umin, umax = 5.0, 0.3, 200.0, 0.0, 20.0

def pi(t, dt, inp, out, st):
    e = setpoint - inp[0]                 # read V(out)
    integ = st.get("i", 0.0) + e * dt
    u = Kp * e + Ki * integ
    if   u > umax: u, integ = umax, (umax - Kp * e) / Ki   # anti-windup
    elif u < umin: u, integ = umin, (umin - Kp * e) / Ki
    st["i"] = integ
    out[0] = u                            # drive the control voltage

p.add_c_block(b, inputs=[("v", "out")], outputs=[("v", "sw", "gnd")],
              dt=50e-6, fn=pi, name="PI")

res = p.simulate(b, t_end=40e-3, dt=2e-6)   # V(out) → 5 V
```

The block reads `V(out)`, runs the discrete PI at 20 kHz, and drives the
control voltage back; Pulsim solves the plant and the controller
together.

---

## Engines and limits

- **Engines.** `pwl` (the default) runs a block in state time since 3.0
  (`control_tick="state"`): the tick at `kT` samples `v(kT)` and holds
  from `kT`; `control_tick="label"` gives 2.x's label time, where it
  samples the state of the step before (docs/control-graph.md).
  `engine="trbdf2"` lands its steps on the
  block's ticks: it samples `v(kT)` and holds from `kT` (the state-time
  law), and agrees with `pwl` as `dt -> 0`. `engine="auto"` keeps routing
  a circuit with C blocks to `pwl`. The exact strategy
  (`engine="exact"` / `"dsed"`) refuses C blocks by name
  (`UnsupportedError`, feature `c_blocks`): it has no `b_extra` input.
- One-sample (ZOH) feedback delay; no algebraic feedthrough.
- Inline compilation needs a system C/C++ compiler; without one, use a
  precompiled `lib=`.

---

## Performance

- Python blocks pay one Python call per **block step** (not per sim
  step) — coarse `dt` keeps that cheap; ZOH skips the call between
  firings.
- Compiled `lib=` / `code=` blocks are one C call per block step; numpy
  buffers are passed by pointer (no copy).
- The inline cache means a given source compiles once per user and machine.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `provide exactly one of fn= / lib= / code=` | give a single step source |
| `no C/C++ compiler found` | install a compiler, or ship a precompiled `lib=` |
| `shared library … does not export 'pulsim_cblock_step'` | wrong `symbol=`, or missing `extern "C"` in C++ |
| output has the wrong sign | check the output wire orientation `("v", n+, n-)` |
| `... is not a controlled switch of this circuit` | a `gate` / `duty` wire names a switch added with `add_switch` (or another gated device) before the block |
| `give the switch by name (e.g. 'S1'), not by index` | write `("gate", "S1")`, not `("gate", 0)` |
| `switch 'S1' is driven by C block ... and by closed_loops[0]` | a closed loop and a block drive one switch; drop one of them |
| `switch 'S1' (bit 0) is driven by closed_loops[0] ... and by closed_loops[1]` | two closed loops on one switch; give each its own |
| `run_mna_sweep: C block ... drives controlled sources` | use `run_ac_sweep`, `run_fra` or `use_kernel=False` |
| `run_ac_sweep continues its runs with simulate(resume_from=...)` | the block's state cannot be copied: use `run_fra`, a Python `fn=` block, or a library with `pulsim_cblock_save` / `_restore` |
| block never updates | `dt` larger than `t_end`; lower `dt` |
| `dt … < simulation dt … clamping` warning | block `dt` below the sim step — raise it |
| `UnsupportedError ... c_blocks` under `engine="exact"` / `"dsed"` | use `engine="pwl"` or `"trbdf2"` |

---

## Reference

- `pulsim.add_c_block(builder, inputs, outputs, *, dt, fn=None, lib=None,
  code=None, lang="c", symbol="pulsim_cblock_step", include_dirs=None,
  extra_compile_args=None, extra_link_args=None, name="CBLK",
  state=None, sim_dt=None) -> CBlockHandle`
- `pulsim.wire_c_blocks_from_yaml(loaded, spec, *, sim_dt=None) -> list[CBlockHandle]`
- `pulsim.CBlockHandle` — `.outputs`, `.state`, `.n_fires`, `.dt_block`
- `pulsim.CBLOCK_ABI` — the C ABI as a string; header: `pulsim/cblock_abi.h`
