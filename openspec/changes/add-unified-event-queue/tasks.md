Every numbered section is one or more PRs and ends with the
verification set: `ruff check`, `pytest python/tests`, `ctest`,
`openspec validate --all --strict`, the stub check, and
`core/tests/perf/test_zero_alloc.cpp`. "Goldens" = the fixed-engine
checkpoint hashes and the differential runner of
`restore-reference-benchmark-harness` (when it has landed; otherwise the
full suite plus the per-step hash test added in 0.2); "matrix" = the
conformance test of `add-engine-conformance-matrix`.

## 0. Preconditions and baseline
- [ ] 0.1 (not doing: the conformance test `test_engine_conformance.py` asserts every cell and is the record of the matrix cells, DECISIONS 20) `add-engine-conformance-matrix` merged (it is); record its schedule × engine and feature × engine cells
- [x] 0.2 Record for the buck, the synchronous buck with dead time, the three-phase VSI and one closed-loop buck: fixed-engine state hash, TR-BDF2 `n_accept` / `n_reject` / `n_gate_events` / `n_ctrl_ticks` / `n_diode_events`, DSED event count, ns/step (audit rows 1, 2, 16–18) — STRUCK 2026-11-29 (DECISIONS 19): the golden recording is replaced by the identity tools `benchmarks/tools/pwl_identity.py` / `trbdf2_identity.py` and the exact bit-identity probe
- [x] 0.3 Analytic edge counts for those circuits (edges per period × periods) written into the test as constants — `test_gate_event_counts.py` (PWM buck, pwl and trbdf2; DECISIONS 17)

## 1. One detection in the binding
- [ ] 1.1 `python/gate_source.hpp`: `to_gate_source(obj, num_switches, default_resolution)` covering `SwitchSchedule`, `NativePwm2Switch`, `NativeMultiMaskPwm`, any callable; built on the shared adapter of `add-engine-conformance-matrix`
- [ ] 1.2 The fixed, TR-BDF2 and DSED bindings call it and convert the result to today's `switch_fn` + `next_edge_fn`; delete any of the three detections Phase 0 left (`bindings.cpp:2598-2636`, `:4016-4047`, `dsed_bindings.cpp:749-815` on this branch)
  - partial (sweep 3, 1.1 + 1.2): the shared adapter is `python/switch_fn_adapter.hpp::adapt_switch_fn(obj[, num_switches])` (SwitchSchedule, NativePwm2Switch, NativeMultiMaskPwm, ChainPwmGate, ChainSignalGate, any callable → `fn` + `next_edge`), called by the fixed, TR-BDF2 and DSED bindings (`bindings.cpp:5362, 7448, 7567`, `dsed_bindings.cpp:1103`). Missing: it returns today's pair, not a `GateSource`, and takes no `default_resolution` (opaque callables are still sampled inside each engine); two detections remain — `dsed_bindings.cpp:1100-1110` (its own Python-callable polling, task 3.3) and `make_combined_switch_fn` (`bindings.cpp:4675-4703`). On dsed only the three native schedule types reach the adapter (`dsed_bindings.cpp:1100-1102`); `ChainPwmGate` / `ChainSignalGate` take the Python polling path there
- [ ] 1.3 Oracle: goldens bit-identical; TR-BDF2 counters identical; `test_pwm_grid_edges.py`; matrix unchanged or improved (`NativeMultiMaskPwm` exact on every engine)
  - partial (sweep 3): NativeMultiMaskPwm edges are tested on trbdf2 (`test_engine_conformance.py::test_multimask_narrow_window_lands_every_edge_on_trbdf2`), not on pwl / dsed
  - partial (2026-11-30, closures line; a reviewer refuted the tick): `NativeMultiMaskPwm` with a 1 µs window in a 1 ms period on the other two engines — `test_engine_conformance.py::test_multimask_narrow_window_lands_every_edge_on_dsed` (every edge a sample time, worst distance 0.0 s, bound 1e-12 s) and `::test_multimask_window_is_grid_exact_on_pwl` (the fixed engine samples the gate on its grid, so "exact" there is grid-exact: a window with edges on grid points takes exactly its own steps every period, at five f / D / dt cells; a window narrower than `dt` between grid points is not seen by the fixed engine, measured: identical run with and without it at dt = T/7). Missing: the fixed engine's edge-landing mode (`enable_substep_state_correction=True` splits steps at `next_edge`) is not tested with this schedule, and 1.3 is the oracle of 1.1 / 1.2, still open

## 2. The queue, used by TR-BDF2
- [x] 2.1 `events/time_event.hpp`, `events/event_queue.hpp`: `Kind`, `TimeEvent`, `TimeSource`, `EventQueue` (fixed-size heap, `next_landing`, `take_at`, `invalidate`, counters) — done as one header with three source shapes, a linear scan and `take_due` (DECISIONS 1; e06d5d2d)
- [x] 2.2 `events/gate_source.hpp`: `GateSource`, `ScheduleGate`, index composition with the overlap check (DECISIONS 7; engines consume it through `to_schedule()`; 95dca3a9, fda9cfb9)
- [x] 2.3 Unit tests: k-way merge order, simultaneity order, integer-counter times (no drift over 10⁷ periods), no allocation after `start` — e06d5d2d
- [x] 2.4 TR-BDF2 uses the queue for gate, tick and end-of-run landing; `next_edge_fn` / `observer_period` become adapters that register sources — e06d5d2d
- [x] 2.5 Oracle: for every harness circuit with an analytic schedule, the accepted-step sequence and the states are identical to 0.2; zero-alloc tests green — oracle used: the 34-case byte compare against a50a2c77 (DECISIONS 2), not a committed baseline (e06d5d2d)

## 3. The opaque-callable adapter
- [x] 3.1 `events/sampled_gate.hpp`: move the sampling, pulse-width learning and bisection of TR-BDF2's opaque-gate block into `SampledGate` without changing the algorithm; `resolution()`, `n_gate_undersampled`, `gate_pulse_min`
- [x] 3.2 TR-BDF2 calls `SampledGate`; oracle: results and counters identical for the opaque-callable tests — goldens, stateful, engines, step sequences, pwl 390/390, trbdf2 371/371 byte-identical; buck/bridge trbdf2 instructions per step 11012 -> 11006, 12755 -> 12744 (DECISIONS 16)
- [ ] 3.3 DSED calls `SampledGate`; delete `dsed_bindings.cpp:174-258` (**BREAKING** for opaque callables on dsed) — open: DSED out of slice 3 (what it needs: DECISIONS 16); oracle: synchronous buck with a plain Python `switch_fn` reads 11.49 V within the existing tolerance; an edge is within the declared resolution of the analytic one
- [ ] 3.4 Diagnostic when a seen pulse is narrower than the resolution, on every engine — partial: trbdf2 (`n_gate_undersampled`) and pwl (`n_gate_events_unresolved`, split path) warn; DSED open (DECISIONS 16, 17)
- [ ] 3.5 Docs: `docs/dsed.md`, `AI_GUIDE.md` (switch_fn section), CHANGELOG migration note

## 4. Per-rate control ticks
- [ ] 4.1 `Rate`, `add_tick`, `TickInfo{scheduled_t, k}`; exact count `ceil((t_end − t0 − offset)/T)` (ticks earlier than `t_end`) — partial: `TickInfo{scheduled_t, k}` and `TickPlan` (the kernel tick registration) exist and the fixed engine passes them; offsets on trbdf2 (DECISIONS 3); no `add_tick` name, handlers of Python callbacks still get (t, x)
- [ ] 4.2 The one composition function of `fix-control-tick-semantics` registers one rate per closed loop and per observer on the queue; the per-source period list of the TR-BDF2 driver and the fixed engine's tick counters become queue sources; `result.control_tick_counts` is filled from the queue — partial: the fixed engine's Python tick sources are queue sources (`FixedStepTicks` deleted) and its counts come from the kernel (DECISIONS 5); the label-time graphs still tick themselves on pwl; dsed ticks controllers, observers with a period and rated graphs from its queue (DECISIONS 9); `Kind::Monitor` for read-only ticks (DECISIONS 10)
- [ ] 4.3 Oracle: the tests of `fix-control-tick-semantics` (2 kHz PI + 20 kHz monitor: 40 and 400 ticks; two loops without `dt`); `test_engine_auto_closed_loop.py`, `test_closed_loop_helper.py`

## 5. The fixed engine on the queue
- [ ] 5.1 The fixed engine builds the mask of step `k` from the gate sources and reuses it until `next_landing`; ticks come from the queue — partial: ticks from the queue (done, byte-identical); mask reuse between oracle edges NOT done (not provably bit-identical at grid-coincident edges, DECISIONS 5)
- [ ] 5.2 Delete the second composition (`__init__.py:2420-2455`) and the default-mask lambdas in favour of index composition (the undriven-switch policy itself is `add-kernel-simulation-object`; until then the current per-engine behaviour is kept)
- [ ] 5.3 `n_gate_events` and `n_gate_events_unresolved` on the fixed engine and on DSED — partial: fixed engine, event-split path with an edge oracle (`res.counters`); DSED open (DECISIONS 17)
- [ ] 5.4 Oracle: fixed goldens bit-identical (no ticks); with ticks identical to the Phase 0 behaviour; `n_gate_events` equals the analytic count of 0.3 on pwl, trbdf2 and dsed; ns/step on audit rows 1–2 not above 0.2 — partial: goldens bit-identical; analytic count equal on pwl and trbdf2 (`test_gate_event_counts.py`); dsed open
- [x] 5.5 Test: two edges of one bit inside one fixed step are counted and reported, not dropped silently — `test_gate_event_counts.py` (both landed; narrower than split_snap*dt: counted, unresolved, warned)

## 6. Modulators and duty registers
- [x] 6.1 `events/modulator.hpp`: `DutyRegister`, `LatchPolicy`, `CarrierPwm` (single switch and complementary leg with dead time), `EdgeList`; Python bindings — `pulsim.DutyRegister`, `make_carrier_pwm_fn`, `make_edge_list_fn` (DECISIONS 12; 57079368)
- [x] 6.2 `bind_pi_to_switch` builds a `CarrierPwm` with `Immediate` latching; the tick handler writes the register; delete the throttle in `control.py:1350-1355` — through the control graph's `ChainPwmGate`, now `CarrierPwm` legs on chain-owned registers; the throttle was already gone (the loop is a rated graph) (DECISIONS 12; 57079368)
- [ ] 6.3 C blocks and `BlockChain` register rates; delete the throttle in `c_block.py:387-390` and `BlockChain::make_step_observer`
- [x] 6.4 Oracle: closed-loop tests identical on pwl, within tolerance on trbdf2; analytic edges of `CarrierPwm` equal those of `make_pwm_switch_fn` for constant duty to 1 ulp — 57079368: `test_modulators.py` (mask and edges exactly equal at and beside every edge; a constant-duty run bit-identical to the helper on pwl/trbdf2), full Python set and goldens unchanged (DECISIONS 12)
- [ ] 6.5 Measure the closed-loop buck ns/step before and after (estimate to verify: 1.3–2.5 µs → about 0.4 µs)
- [ ] 6.6 Docs: closed-loop guide, `AI_GUIDE.md`, stubs
  - partial (sweep 3): stubs (`_pulsim.pyi`: `DutyRegister`, `make_carrier_pwm_fn`, `make_edge_list_fn`) and CHANGELOG; no page under `docs/` and nothing in `AI_GUIDE.md` mentions them
  - partial (2026-11-30, closures line): closed-loop guide section `docs/helpers.md` "Writing the duty yourself: `DutyRegister` + `make_carrier_pwm_fn`" (example run: tick-written register equals the edge list, 3.0432525 V both). Missing: the AI guide line (the guide is 10 bytes under its 32 KiB ceiling; a ~100-byte signature line needs an equal cut the owner picks)

## 7. Source breakpoints
- [ ] 7.1 `next_breakpoint(t)` for the pulse and PWM voltage sources; registered as time sources (moving the table of `update-trbdf2-error-control` if present) — trbdf2 part done (corner table is a queue source, byte-identical); dsed's corners and gate edges are queue sources (re-asked every step, DECISIONS 9); the fixed engine's source jumps still read `next_source_jump_after` directly
- [ ] 7.2 Oracle: pulse-driven RC on TR-BDF2: error below 1.8e-4 V and decreasing with `rtol`; fixed goldens bit-identical
  - partial (sweep 3): `test_trbdf2_error_control.py::test_pulse_rc_error_at_rtol_1e_6` bounds the error at 1.9e-4 V at one rtol; "decreasing with rtol" is not tested; the fixed half waits on 7.1's fixed-engine part
  - partial (2026-11-30, closures line): the TR-BDF2 half is true — `test_trbdf2_error_control.py::test_pulse_rc_error_decreases_with_rtol`: 1.156e-4 V at rtol 1e-6 (< 1.8e-4), 5.15e-4 / 1.16e-4 / 2.53e-5 / 5.50e-6 V at rtol 1e-5 … 1e-8, ratio > 3 per decade (derived 10^(2/3) = 4.64 for a second-order step under a per-step controller; measured 4.45 / 4.58 / 4.59); above 1e-5 the step ceiling decides (1.50e-3 V at 1e-3 and 1e-4). The audit's 1.9e-4 is the older test's bound, not today's error. Missing: the fixed half waits on 7.1's fixed-engine source jumps

## 8. State events
- [x] 8.1 `events/locate.hpp`: Illinois over a trial evaluator; unit tests on analytic crossings — `core/tests/modes/test_locate.cpp` `[event_locate]` (DECISIONS 15)
- [x] 8.2 `events/mode_set.hpp`: `redecide`, `crossing_signal`, `settle` with cycle report — plus `forbidden`, `held_tolerance`, `MaskCycle<N>` (per-call cycle memory) (DECISIONS 15)
- [ ] 8.3 TR-BDF2 localisation, the DSED predictor, the fixed-step event iteration and the DC operating point call 8.1 / 8.2 — partial: TR-BDF2 localisation (`events::illinois`) and its five zero-time cascades (`events::settle`), the DC operating point (`events::settle`), the fixed engine's event iteration on both paths (`MaskCycle`, `redecide`; its do-while stays: `settle` there cost 1.0–1.8 % per step). NOT the DSED predictor (another track owns `dsed/`; what it needs is in DECISIONS 15)
- [x] 8.4 Oracle: `commutation_events`, `event_iteration_count`, `event_iteration_breaches`, `n_diode_events` identical on the harness; the resistive half-wave conduction instants (223 µs, 9.777 ms) unchanged on every engine — pwl/trbdf2 byte-identical (goldens with counters, stateful, engines, step sequences, `pwl_identity` 390/390, `trbdf2_identity` 371/371, every result attribute hashed); dsed untouched by this change

## 9. Remove the legacy inputs (one release later)
- [ ] 9.1 Delete `next_edge_fn`, `observer_period`, the callable-only driver parameters and their adapters
- [ ] 9.2 Oracle: matrix; full suite; stub check
- [ ] 9.3 Docs: CHANGELOG, `docs/mental-model.md`, `openspec/CORE_ROADMAP.md` status

<!-- Re-centred scope, 2026-11-13: groups 10–12 are appended; groups 1–9 are unchanged. -->

## 10. Samples as events (re-centred scope, D9)
- [x] 10.1 Sample source with lowest priority at an instant; no mode change, no restart — done: the queue half (`Kind::OutputSample` moved last, value 6; grid and user-list shapes; taking a sample moves no other source: `[event_queue]` "output samples" case); the fixed engine takes its `store_every > 1` rows from an `OutputSample` periodic source (stepper 14.1 slice S7, its DECISIONS 32), and `test_samples_as_events.py` shows the same counters and commutation events with 1 and 7 (CCM and DCM, with and without the restart rule). TR-BDF2 records every step (no output grid, stepper DECISIONS 29 (b)); the exact strategy's `dt_out` is exact 17.1 (10.2)
- [x] 10.2 Tests: on the fixed engine, a run with `dt_out = dt` and one with `dt_out = 7·dt` give bit-identical states at the common times; on the exact strategy the event count does not depend on `dt_out` — fixed half: `test_samples_as_events.py`, `store_every` 1 vs 7, bit-equal rows; exact half (2026-11-30, exact 17.1): `simulate(engine='exact', dt_out=...)`, `test_exact_output_samples.py`: the event count, event times and steps with `dt_out = T/7` equal the run without it, and rows at common times are bit-equal

## 11. Mode selection at an instant (D10; needs `add-complementarity-mode-selection` group 6)
- [ ] 11.1 One selection per instant after ticks, gate edges and breakpoints; re-initialisation after it; `settle` behind `mode_selection='legacy'`
  - partial (2026-11-30, stepper DECISIONS 35 / 36): TR-BDF2 has the instant's call site (the end slot `tb_instant`, gate-edge landings); diode sites, pwl and dsed not on it; one selection per instant changes rows
  - 2026-11-30 (stepper DECISIONS 38): 'lcp' on trbdf2 can pose two disagreeing LCPs at one t (a tie the next step resolves); de-duplicating them trips the chatter guard; needs a derivative-level pose first
  - partial (2026-11-30, stepper DECISIONS 39): TR-BDF2 'lcp' selects once per instant (ties decided on the next step, landings at the instant's resolution); missing: ticks / breakpoints as named sites, re-initialisation after the selection, `'legacy'`, the default path, pwl and dsed
- [ ] 11.2 Tests: a gate edge and a diode crossing at the same instant in the boost give one selection; the three-phase bridge's simultaneous crossings give one selection per instant on every strategy
  - partial (2026-11-30, stepper DECISIONS 38): the boost at the conduction boundary (turn-off on the turn-on edge, bisected on the exact engine) matches the exact engine on trbdf2, default and 'lcp' (`test_mode_trbdf2.py`); the default settles that instant twice (agreeing), 'lcp' poses one LCP there. Missing: the one-selection assertion on every strategy, pwl, dsed, the three-phase bridge
  - partial (2026-11-30, stepper DECISIONS 39): on trbdf2 'lcp' the BCM boost's coincident instant poses one LCP (the boundary site reuses it: measured `cached_sites` 1, not asserted) and the single-phase bridges' turn-ons are decided at the landing within 2e-8 s of the exact engine's instants with no reused site (`test_lcp_bridge_turn_ons_are_decided_once_at_the_exact_engines_instants`); missing: the same on pwl and dsed and on the default path, the three-phase assertion per instant

## 12. Default flip (in the single number-changing release)
- [ ] 12.1 Selection service default at every instant; `settle` deleted one release later with the settle loops of `add-complementarity-mode-selection` task 9.3
