## MODIFIED Requirements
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
included), a switch given by index instead of by name, a second gate or
duty wire on a switch a C block already drives, or a carrier frequency
that is not a positive finite number, SHALL be refused when the block is
added, naming `outputs[k]` and leaving the circuit as it was. A closed
loop or control-graph gate that drives a switch a C block drives SHALL
be refused by `simulate()`, naming the switch, the block and the loop.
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
- **WHEN** a block drives `S1` by a duty wire and `simulate()` gets `closed_loops=[bind_pi_to_switch(..., switch="S1")]`, or that loop's `switch_fn`
- **THEN** the run raises `ValueError` naming `S1`, the block and `bind_pi_to_switch`, on `pwl` and `trbdf2`

#### Scenario: A duty outside [0, 1]
- **WHEN** a duty wire's output is 1.5, then -0.5
- **THEN** the switch is ON for the whole run, then OFF for the whole run

#### Scenario: Sensitivities with a switch-driving block
- **WHEN** `simulate(sensitivities=["S1.duty"])` runs a circuit whose C block drives `S1` by a duty wire, on `pwl` or `trbdf2`
- **THEN** the run is refused with `UnsupportedError`

## ADDED Requirements
### Requirement: C Block Wiring From YAML Names the Block
`wire_c_blocks_from_yaml` SHALL refuse a block the way `add_c_block`
does and SHALL prefix the refusal with the block's position
(`c_blocks[i]`), so the YAML key that holds the bad wire can be found.

#### Scenario: A bad switch wire in YAML
- **WHEN** the second block of a spec has outputs `[["gate", 0]]`
- **THEN** the refusal starts with `c_blocks[1]` and names `outputs[0]`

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
