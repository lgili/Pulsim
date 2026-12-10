## 1. Implementation
- [ ] 1.1 Tag the known switches of closed-loop gates (`_drives`) and refuse a C block on the same switch in `simulate()`
- [ ] 1.2 Refuse an integer / bool switch in a gate or duty wire with a "name the switch" message; name `outputs[k]` in every wire refusal; refuse a non-numeric frequency or phase
- [ ] 1.3 `wire_c_blocks_from_yaml`: prefix refusals with `c_blocks[i]`
- [ ] 1.4 `run_ac_sweep` and `steady_state(dt=...)`: refuse a C block whose state cannot be copied before the first run
- [ ] 1.5 Tests in `python/tests/test_c_block_switch_outputs.py`
- [ ] 1.6 `docs/c-block.md` and CHANGELOG `[Unreleased]`
