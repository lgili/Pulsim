## 1. Implementation
- [x] 1.1 Tag the known switches of closed-loop gates (`_drives`) and refuse a C block on the same switch in `simulate()`
- [x] 1.2 Refuse an integer / bool switch in a gate or duty wire with a "name the switch" message; name `outputs[k]` in every wire refusal; refuse a non-numeric frequency or phase
- [x] 1.3 `wire_c_blocks_from_yaml`: prefix refusals with `c_blocks[i]`
- [x] 1.4 `run_ac_sweep` and `steady_state(dt=...)`: refuse a C block whose state cannot be copied before the first run
- [x] 1.5 Tests in `python/tests/test_c_block_switch_outputs.py`
- [x] 1.6 `docs/c-block.md` and CHANGELOG `[Unreleased]`

## 2. Review follow-ups
- [x] 2.1 Known drivers through `functools.partial` and `make_combined_switch_fn` (now a Python wrapper recording its members' switches); a hand-written wrapper stays OR-ed, documented
- [x] 2.2 Two closed loops on one switch refused in `compose_control`
- [x] 2.3 `run_mna_sweep` kernel path refuses a source-driving C block; gate-only blocks held at `mask`
- [x] 2.4 `start_from_dc_op=True` with C blocks warns what the operating point assumed (blocks are not run before it: a stateful block would advance)
- [x] 2.5 Every YAML refusal carries `c_blocks[i]` and the key; `inputs[k]` named by `add_c_block`
- [x] 2.6 Float switch hint, block position in names, one naming in the copy refusal, numeric-string frequency documented
- [x] 2.7 The `run_ac_sweep` refusal test passes a full-size source list
- [x] 2.8 `make_combined_switch_fn` refuses two known gates on one switch; one loop reached twice is one driver
