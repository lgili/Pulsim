## ADDED Requirements
### Requirement: Output Wires That Drive Switches
A C block output SHALL be able to drive a controlled switch of the
circuit instead of a controlled source. A `("gate", switch)` wire SHALL
hold the switch ON while the output is above 0.5, changing at the block's
steps. A `("duty", switch, freq_hz[, phase_s])` wire SHALL drive the
switch by PWM, the output being the duty of a carrier of `freq_hz` Hz
delayed by `phase_s` seconds, re-read at each block step, with the
carrier edges handed to the engine as known gate edges. Such wires SHALL
be accepted beside source wires in one block, on the `pwl` and `trbdf2`
engines, with no `switch_fn` from the caller, and SHALL leave a caller's
`switch_fn` or closed loop driving its own switches. A wire that names
no controlled switch (a diode included), a second gate or duty wire on a
switch a C block already drives, or a carrier frequency that is not
positive and finite, SHALL be refused when the block is added, leaving
the circuit as it was. Parameter sensitivities of a run whose C block
drives switches SHALL be refused by name.

#### Scenario: A block drives a PWM leg, a gated switch and a source
- **WHEN** a block with outputs `[("duty","S1",10e3), ("gate","S2"), ("v","r","gnd")]` writes `0.3`, a 50 % pattern over four block steps and `5.0`, on a 10 V source with a resistive load behind each switch
- **THEN** the load means are 3 V and 5 V and the source reads 5 V, on `pwl` and on `trbdf2`, with no `switch_fn` passed

#### Scenario: The variable-step engine lands the carrier edges
- **WHEN** that circuit runs for 2 ms on `trbdf2`
- **THEN** the run counts 60 gate events (20 carrier periods of two edges and 20 gate edges)

#### Scenario: A wire that names no switch
- **WHEN** an output wire is `("gate", "R1")` and `R1` is a resistor
- **THEN** `add_c_block` raises `ValueError` naming the wire and the device

#### Scenario: A refused block adds nothing
- **WHEN** a block's outputs are `[("v","r","gnd"), ("gate","nope")]`
- **THEN** `add_c_block` raises `ValueError` and the circuit holds no source for the first wire

#### Scenario: Sensitivities with a switch-driving block
- **WHEN** `simulate(sensitivities=["S1.duty"])` runs a circuit whose C block drives `S1` by a duty wire, on `pwl` or `trbdf2`
- **THEN** the run is refused with `UnsupportedError`
