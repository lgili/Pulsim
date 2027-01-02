## Why

A C block could only drive controlled sources. Driving a switch from a
block (a PWM leg, an enable, an interlock) needed a hand-built control
graph (`MixedDomainBlockChain` + `CBlock` + `chain.gate`), which
`add_c_block` hides for every other use. PSIM's C block drives gates
directly; so should ours.

## What Changes

- `add_c_block` (and `wire_c_blocks_from_yaml`) accept two more output
  wire kinds: `("gate", switch)` and `("duty", switch, freq_hz[, phase_s])`.
- `simulate()` merges the gates of the circuit's C blocks into the run's
  switch schedule, for `pwl` and `trbdf2`; a circuit whose only driver is
  a C block is no longer routed away from, or refused by, `trbdf2` as
  undriven.
- No kernel change: the native gates of the control graph
  (`make_signal_gate`, `make_pwm_gate`) already exist.

## Impact

- Affected specs: `c-block`
- Affected code: `python/pulsim/c_block.py`, `python/pulsim/_control_plan.py`,
  `python/pulsim/__init__.py` (the undriven-switch route reason),
  `docs/c-block.md`, `python/tests/test_c_block_switch_outputs.py`
- Not breaking: existing wires and runs are unchanged.
