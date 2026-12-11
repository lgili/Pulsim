## Why

Measured on 3.1.0 (`feat/3.2-finish` at 3c7b86c0):

- A C block `("duty", "S1", 10e3)` writing 0.3 and a `bind_pi_to_switch`
  loop on `S1` held at duty 0.6 ran without a word; the two gates were
  OR-ed and `S1` conducted 60 % of the time on `pwl` and `trbdf2`: the
  block's duty was lost.
- `("gate", 0)` was refused as "0 is not a controlled switch", which does
  not say that a switch index is never accepted.
- `wire_c_blocks_from_yaml` re-raised `add_c_block`'s message without the
  block's position in the list, and a carrier frequency that is not a
  number (`["duty", "S1", "fast"]`) raised a bare `could not convert
  string to float`.
- `run_ac_sweep` on a circuit with an inline-C block ran the first
  frequency, then failed in its first `resume_from` window with a
  message about `resume`, not about the sweep.
- A duty above 1 or below 0 is clamped and a phase of any size works
  modulo the period, but neither was written down.

## What Changes

(after review: the shared-switch refusal also sees through
`functools.partial` and `make_combined_switch_fn`, and refuses two closed
loops on one switch; `run_mna_sweep`'s kernel path refuses a block that
drives a source; `start_from_dc_op=True` with blocks warns; every YAML
refusal names its key.)

- `simulate()` refuses a closed loop or control-graph gate
  (`bind_pi_to_switch`, `MixedDomainBlockChain.gate` /
  `make_pwm_switch_fn` / `make_multi_pwm_switch_fn`) that drives a
  switch a C block also drives, naming the switch, the block output and
  the loop. A plain `switch_fn` keeps the documented OR (its switches
  are not known before the run).
- An integer (or bool) switch in a gate / duty wire is refused with a
  message that says to name the switch; every wire refusal names
  `outputs[k]`.
- A frequency or phase that is not a number is refused like a
  non-positive one.
- `wire_c_blocks_from_yaml` prefixes every refusal with `c_blocks[i]`.
- `run_ac_sweep` and `steady_state(dt=...)` refuse, before the first
  run, a circuit whose C block state cannot be copied (they continue
  runs with `resume_from`), naming the block and pointing at `run_fra`
  / a Python `fn=` block.
- Docs: duty clamping, phase modulo the period, the DC operating point
  seeing the block's outputs at 0, and which frequency-domain analyses
  run a C block.

## Impact

- Affected specs: `c-block`
- Affected code: `python/pulsim/c_block.py`, `python/pulsim/control.py`,
  `python/pulsim/blockchain.py`, `python/pulsim/_control_plan.py`,
  `python/pulsim/ac_analysis.py`, `python/pulsim/steady_state.py`,
  `python/pulsim/mna_sweep.py`, `python/pulsim/__init__.py`,
  `docs/c-block.md`, `python/tests/test_c_block_switch_outputs.py`
- Breaking only for a run that relied on the OR of a closed loop and a
  C block on one switch; that run now raises at `simulate()`.
