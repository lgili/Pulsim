## 1. Implementation
- [x] 1.1 Parse and check `("gate", switch)` / `("duty", switch, freq_hz[, phase_s])` in `add_c_block`; keep the switch by name
- [x] 1.2 Build the native gates per run and merge them into the plan's `switch_fn` (`compose_control`)
- [x] 1.3 `trbdf2`: a block that drives switches counts as a driver in the undriven-switch route reason
- [x] 1.4 Tests: both engines against the resistive-leg mean, second run, `Circuit` from `build()`, Python step, caller's `switch_fn` beside it, carrier phase, YAML, resume, refusals, `dsed` still refuses
- [x] 1.5 `docs/c-block.md` and CHANGELOG
- [x] 1.6 Review follow-up: check every wire before adding a source; refuse a diode, a second driver of one switch, and sensitivities with a switch-driving block (the duty probe never ended); landed-edge and two-block tests
