# c-block Specification

## Purpose
A C block is a user block (a Python function, inline C/C++ or a compiled library) that samples circuit signals at its own rate and drives controlled sources or switches through output wires.
## Requirements
### Requirement: Block Definition and Circuit Wiring
The system SHALL provide a custom-code block ("C block") with a
user-chosen number of inputs and outputs. Each input SHALL be a wire that
reads a circuit signal (a node voltage or a branch current); each output
SHALL be a wire that drives a controlled source (voltage or current)
inserted into the circuit between two user-specified nodes. Input wires
SHALL be resolved to state-vector locations when the block is added.

#### Scenario: Add a block with two inputs and one output
- **WHEN** a user adds a c-block with inputs `[("v","vout"), ("i","L1")]` and output `[("v","ctrl","gnd")]`
- **THEN** the block reads `V(vout)` and `I(L1)` each block step and drives a controlled voltage source between `ctrl` and `gnd` with the block's output value

#### Scenario: Input reads a branch current
- **WHEN** an input wire is `("i", "L1")`
- **THEN** the value presented to the block for that input equals the simulated current through `L1` at the block step

#### Scenario: Output drives the circuit
- **WHEN** the block sets output 0 to a value `u`
- **THEN** the controlled source bound to output 0 imposes `u` on the circuit until the next block step

### Requirement: Multi-Language Step Function
The block's step logic SHALL be expressible in Python, C, or C++ behind a
single logical interface `step(t, dt, inputs, outputs, state)`. Python
blocks SHALL accept a Python callable. C and C++ blocks SHALL use a fixed
`extern "C"` ABI so the same source/library works for both.

#### Scenario: Python callable block
- **WHEN** the user passes a Python function `fn(t, dt, inp, out, state)` that sets `out[0] = 0.5 * inp[0]`
- **THEN** each block step computes `out[0]` from the current `inp[0]` and drives the bound output

#### Scenario: Identical result across languages
- **WHEN** the same gain law is implemented as a Python callable, a compiled C library, and inline C++ source
- **THEN** the simulated circuit response is numerically identical (to solver tolerance) for all three

### Requirement: Configurable Sample Time with Zero-Order Hold
The block SHALL run at a user-chosen timestep `dt_block`. The step
function SHALL be invoked at `t = 0` and at each subsequent multiple of
`dt_block`; outputs SHALL be held constant (zero-order hold) between
invocations. `dt_block` SHALL default to the simulation `dt`, and the
system SHALL warn and clamp if `dt_block < dt`.

#### Scenario: Output is piecewise-constant at the block rate
- **WHEN** `dt_block = 10 · dt` and the block output changes each block step
- **THEN** the injected signal is piecewise-constant, updating only every 10 simulation steps

#### Scenario: Sub-dt sample time is clamped
- **WHEN** the user sets `dt_block` smaller than the simulation `dt`
- **THEN** the system emits a warning and runs the block once per simulation step

### Requirement: Compiled Shared-Library Blocks
The system SHALL load a user-compiled shared library (`.so`/`.dll`)
exporting the C-block ABI and call it each block step via `ctypes`,
without rebuilding the Pulsim kernel. The library MAY export optional
`init`/`term` entry points for per-block state allocation and teardown.

#### Scenario: Load and run a shared library
- **WHEN** the user passes `lib="block.so"` exporting `pulsim_cblock_step`
- **THEN** the block calls that symbol each block step, marshalling inputs/outputs as `double` buffers

#### Scenario: State lifecycle
- **WHEN** the library exports `pulsim_cblock_init`/`pulsim_cblock_term`
- **THEN** `init` is called once when the block is added and `term` once when the simulation result is released

### Requirement: Inline-Source Compilation
The system SHALL accept inline C or C++ source for the block, wrap it in
the ABI, compile it to a temporary shared library with the system
compiler, cache the artifact by source/flags hash, and load it via the
shared-library path. When no compiler is available the system SHALL raise
a clear error directing the user to the precompiled-library option.

#### Scenario: Inline C source compiles and runs
- **WHEN** the user passes `code="out[0] = 0.5*in[0];", lang="c"`
- **THEN** the source is compiled once, cached, and executed each block step

#### Scenario: Cached rebuild is skipped
- **WHEN** the same inline source and flags are used again
- **THEN** the cached shared library is reused without recompilation

#### Scenario: Missing compiler
- **WHEN** inline source is requested but no C/C++ compiler is found
- **THEN** the system raises an error explaining how to supply a precompiled `lib=` instead

### Requirement: Engine Support and Output Injection
Block outputs SHALL be injected into the circuit on the fixed-step (PWL)
engine via residual injection into the bound controlled sources. A block
with inputs only (no outputs) SHALL additionally be usable under the
variable-step (DSED) engine.

#### Scenario: Outputs require the PWL engine
- **WHEN** a block with at least one output is simulated with the PWL engine
- **THEN** the outputs are injected each step and affect the solution

#### Scenario: Inputs-only block under DSED
- **WHEN** a block has no outputs (e.g. logging or an observer) and the simulation uses the DSED engine
- **THEN** the block still reads its inputs each step without error

### Requirement: Persistent Block State
The block SHALL retain state across steps so stateful logic (integrators,
filters, counters, state machines) works. Python blocks SHALL receive a
mutable `state` object; C/C++ blocks SHALL receive their opaque `state`
pointer.

#### Scenario: Integrator accumulates
- **WHEN** a block integrates its input (`state += inp[0]*dt; out[0] = state`)
- **THEN** the output reflects the accumulated value across block steps

### Requirement: Output Wires That Drive Switches
A C block output SHALL be able to drive a controlled switch of the
circuit instead of a controlled source. A `("gate", switch)` wire SHALL
hold the switch ON while the output is above 0.5, changing at the block's
steps. A `("duty", switch, freq_hz[, phase_s])` wire SHALL drive the
switch by PWM, the output being the duty of a carrier of `freq_hz` Hz
delayed by `phase_s` seconds, re-read at each block step, with the
carrier edges handed to the engine as known gate edges; a duty above 1
SHALL hold the switch ON, a duty below 0 or not a number SHALL hold it
OFF, and the phase SHALL act modulo the carrier period. Such wires SHALL
be accepted beside source wires in one block, on the `pwl` and `trbdf2`
engines, with no `switch_fn` from the caller, and SHALL leave a caller's
`switch_fn` driving its own switches (a switch both set is ON when
either says ON). A wire that names no controlled switch (a diode
included), a switch given by index (an int, bool or float) instead of by
name, a second gate or duty wire on a switch a C block already drives, or
a carrier frequency that is not a positive finite number (a numeric
string is read as its number), SHALL be refused when the block is added,
naming `outputs[k]` and the block as `C block 'name' (#k)`, and leaving
the circuit as it was. A gate whose switches are known (a closed-loop
helper or control-graph gate, directly or inside `functools.partial` or
`make_combined_switch_fn`) that drives a switch a C block drives, or that
drives the same switch as another such gate, SHALL be refused by
`simulate()`, naming the switch and both drivers. A function the caller
writes is opaque: it SHALL keep the OR with a block's gate. One gate
reached twice SHALL count as one driver, and `make_combined_switch_fn`
SHALL refuse two known gates on one switch when it is called.
Parameter sensitivities of a run whose C block drives switches SHALL be
refused by name.

#### Scenario: A block drives a PWM leg, a gated switch and a source
- **WHEN** a block with outputs `[("duty","S1",10e3), ("gate","S2"), ("v","r","gnd")]` writes `0.3`, a 50 % pattern over four block steps and `5.0`, on a 10 V source with a resistive load behind each switch
- **THEN** the load means are 3 V and 5 V and the source reads 5 V, on `pwl` and on `trbdf2`, with no `switch_fn` passed

#### Scenario: The variable-step engine lands the carrier edges
- **WHEN** that circuit runs for 2 ms on `trbdf2`
- **THEN** the run counts 60 gate events (20 carrier periods of two edges and 20 gate edges)

#### Scenario: A wire that names no switch
- **WHEN** an output wire is `("gate", "R1")` and `R1` is a resistor
- **THEN** `add_c_block` raises `ValueError` naming the wire and the device

#### Scenario: A switch given by index
- **WHEN** an output wire is `("gate", 0)` or `("duty", 0, 10e3)`
- **THEN** `add_c_block` raises `ValueError` saying to give the switch by name

#### Scenario: A refused block adds nothing
- **WHEN** a block's outputs are `[("v","r","gnd"), ("gate","nope")]`
- **THEN** `add_c_block` raises `ValueError` and the circuit holds no source for the first wire

#### Scenario: A closed loop on a switch the block drives
- **WHEN** a block drives `S1` by a duty wire and `simulate()` gets `closed_loops=[bind_pi_to_switch(..., switch="S1")]`, or that loop's `switch_fn`, a `functools.partial` of it, or a `make_combined_switch_fn` holding it
- **THEN** the run raises `ValueError` naming `S1`, the block and `bind_pi_to_switch`, on `pwl` and `trbdf2`

#### Scenario: Two closed loops on one switch
- **WHEN** `simulate()` gets two `bind_pi_to_switch` loops on `S1`, with no C block
- **THEN** the run raises `ValueError` naming `S1` and both loops

#### Scenario: A combination of two loops on one switch
- **WHEN** `make_combined_switch_fn` gets the gates of two `bind_pi_to_switch` loops on `S1`
- **THEN** it raises `ValueError` when called, naming both members

#### Scenario: One loop reached twice
- **WHEN** a loop is passed in `closed_loops=` and a `functools.partial` of its gate as `switch_fn=`
- **THEN** the run is not refused and `S1` follows that loop

#### Scenario: A hand-written wrapper stays OR-ed
- **WHEN** a block drives `S1` at duty 0.3 and `switch_fn` is `def mine(t): return loop.switch_fn(t)` for a loop held at 0.6 on `S1`
- **THEN** the run is not refused and `S1` is ON 60 % of the time

#### Scenario: A duty outside [0, 1]
- **WHEN** a duty wire's output is 1.5, then -0.5
- **THEN** the switch is ON for the whole run, then OFF for the whole run

#### Scenario: Sensitivities with a switch-driving block
- **WHEN** `simulate(sensitivities=["S1.duty"])` runs a circuit whose C block drives `S1` by a duty wire, on `pwl` or `trbdf2`
- **THEN** the run is refused with `UnsupportedError`

### Requirement: C Block Wiring From YAML Names the Block
`wire_c_blocks_from_yaml` SHALL refuse a block the way `add_c_block`
does and SHALL prefix every refusal with the block's position
(`c_blocks[i]`) and, where the original message does not name it, the
key (`outputs[k]`, `dt`, `file`, `code` or `lib`), keeping the original
text after it.

#### Scenario: A bad switch wire in YAML
- **WHEN** the second block of a spec has outputs `[["gate", 0]]`
- **THEN** the refusal starts with `c_blocks[1]` and names `outputs[0]`

#### Scenario: A bad dt, wire or source in YAML
- **WHEN** a block has `dt: abc`, or `outputs: [5]`, or C code that does not compile
- **THEN** the refusal starts with `c_blocks[0] dt:`, `c_blocks[0] outputs[0]:` or `c_blocks[0] code:`

### Requirement: Operating Point With C Blocks
`simulate(start_from_dc_op=True)` on a circuit with C blocks SHALL warn
(`RuntimeWarning`, attributed to the caller's line) naming the blocks and
saying that the operating point takes every block output at 0.

#### Scenario: A block-driven reference
- **WHEN** a block drives a 5 V source wire into a 1k/1k divider and the run starts from the operating point
- **THEN** a `RuntimeWarning` names the block, v(y) starts at 0 V and ends at 2.5 V

### Requirement: Kernel AC Sweep With C Blocks
The kernel path of `run_mna_sweep` SHALL refuse, by name, a circuit with
a C block that drives a controlled source, and SHALL hold a block that
only drives switches at `mask=`, as it holds a `switch_fn`.

#### Scenario: A block that loads an RC node
- **WHEN** the kernel sweep runs an RC low-pass whose load is a block drawing v/1 kΩ
- **THEN** it raises `UnsupportedError` (feature `c_blocks`) naming the block

#### Scenario: A gate-only block
- **WHEN** the kernel sweep runs a buck whose gates come from a block, with a mask
- **THEN** `H` equals the one of the same circuit driven by a `switch_fn`

### Requirement: Analyses That Continue a Run
`run_ac_sweep` and `steady_state` with `dt` SHALL refuse, before their
first run, a circuit with a C block whose state cannot be copied (they
continue their runs with `resume_from`), naming the analysis and the
block. Analyses that start each run from scratch
(`run_fra`) SHALL run the block as `simulate()` does.

#### Scenario: run_ac_sweep with an inline-C block
- **WHEN** `run_ac_sweep` runs a circuit whose duty comes from a `code=` block
- **THEN** it raises `UnsupportedError` naming `run_ac_sweep` and the block before any simulation

#### Scenario: run_fra with a block or a switch_fn
- **WHEN** `run_fra` measures a buck whose gates come from a `code=` block, then from the same PWM passed as `switch_fn`
- **THEN** the two responses agree to rel 1e-6

