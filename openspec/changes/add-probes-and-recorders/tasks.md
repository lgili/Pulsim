Every numbered section is one or more PRs and ends with the
verification set: `ruff check`, `pytest python/tests`, `ctest`,
`openspec validate --all --strict`, the stub check, and
`core/tests/perf/test_zero_alloc.cpp`. "Goldens" = the fixed-engine
checkpoint hashes and the differential runner of
`restore-reference-benchmark-harness` (the full suite stands in until it
lands). Any cross-engine comparison uses `res.avg` / `res.integral` or
states at equal times.

## 0. Preconditions and baseline
- [ ] 0.1 `add-unified-device-interface` section 9 merged (generic pin currents, power, `outputs()`) — partial (2026-11-30, DECISIONS 26): pin currents and power of every category are kernel readings (device-interface 9.1 ticked); its 9.2 is partial (`res.power` of a resistor / PWL switch / diode is still the loss summary's Python law); `outputs()` (design D7: the kind's own channels — charge, flux, torque) does not exist as an interface method: the only channels are the columns of the recorded trace (`res.device_output`: external devices, the per-row table kinds); section 9 is not yet in the integration branch
- [ ] 0.2 Record: stored bytes per sample and ns/step for audit rows 1 and 20; `res.i('D1')` first-call time at 100k samples (43 ms); the count of result-attribute assignments in `__init__.py` (19)

## 0b. Kernel probes and recorders, stored-array feeding (track feat/core-p3-probes-recorders; see DECISIONS.md)
- [x] 0b.1 `record/probe.hpp`: `Probe::compile` cuts the readings `v(n)`, `v(a,b)`, `i(dev)`, `p(dev)` out lexically and compiles the rest with `ir::Expr` (one parser); normalised, de-duplicated atoms
- [x] 0b.2 `record/recorder.hpp`: `Recorder` (keep every / every n-th / none; event rows with both limits; declared and per-period windows with integral, avg, exact-line RMS, min / max with times; exact clipping, right limit at a window start on an event, left limit at its end); `feed_table` (kernel-side pass over stored arrays); `attach(StepHooks&)` (in-loop, state columns)
- [x] 0b.3 Python: `simulate(recorders=[pulsim.Recorder(...)])` on every engine, `res.recorded[name]` (`pulsim.Recording`, named arrays); `store_every > 1`, `resume_from`, `p()` readings, bad windows refused by name before the run
- [x] 0b.4 Tests: C++ closed forms (triangle on a clustered grid, windows mid-step, periods; square wave with both limits; decimation; capacity unchanged over 2e5 samples; in-loop on the fixed engine: no per-step allocation, windows equal the stored-array pass); Python: RC charge closed form on pwl / trbdf2 / exact, rectified sine with commutations inside the window, both limits against `right_limit_states`, the bridge truth 311.343881428885841697 V on the three engines, `time_average` / `time_rms` agreement to 1e-12
- [x] 0b.5 (DECISIONS 10) `recorders` row in `sim::kRunOptionTable` (every engine, `Unset::Always`: composed above the dispatch, where `store_every > 1` / `resume_from` are refused by name) — done at integration batch 14c
- [x] 0b.6 (DECISIONS 19) In-loop feeding for Python on the stepper's per-step hook (`record/loop_feed.hpp`, `Simulation::set_hooks`): pwl and trbdf2 through the Simulation object; the exact engine keeps the stored-array pass (its scheduler hook has no right limits); the `store_every` refusal lifted when the feed is in-loop (refused by name otherwise)
- [x] 0b.9 (DECISIONS 20) Device readings in the loop under the committed mode: PWL switch / diode, capacitor (KCL-consistent), Shockley / smooth / Lauritzen diode, MOSFET, IGBT, saturable inductor, nonlinear capacitor, current sources, VCVS; `p()` of those; the rest refused by name
- [x] 0b.7 (DECISIONS 21: pickle field 18) Recorder state in the snapshot (new pickle index) so `resume_from` works with recorders
- [ ] 0b.10 (DECISIONS 21) Cost of an attached recorder ≤ +5 % (pwl) / +3 % (trbdf2) per accepted step for one plain statistics-only probe — NOT met (+28 % / +17 %); first steps done. Slice 5 (DECISIONS 22): one probe keep='every' +49 % → +16 % (pwl), +22 % → +6.5 % (trbdf2); statistics-only +28 % → +16 % / +17 % → +6.9 %; extra probe 26–67 instr; recorded values bit-identical on 12 cases; still NOT met. Slice 6 (DECISIONS 24): step sink + batches + the TR-BDF2 event steps straight-line; keep='every' +8.5 % (pwl), +5.2 % (trbdf2), 4x length +7.3 % / +4.4 %; period 1e-4 +10.7 % / +5.8 %; no recorder within 0.33 %; still NOT met
- [x] 0b.11 (request R5) The exact engine fed in the loop — `dsed/loop_feed_adapter.hpp` on the scheduler's existing StepHooks (add-exact-propagator-strategy session 26); the event-driven integrator only ('auto' / 'bdf2' keep the stored pass); window statistics stay the line between accepted states (an exact modal window integral needs a Recorder entry taking a step's ∫r, ∫r²: request)
- [x] 0b.8 `Times` / `t_eval` sampling (`keep='times'`, linear, `land=false`; landing waits for the event queue in the loop), `RingSink` (`Recorder::stream_to(LiveRing*)`, C++), `at(t)` (`res.at`) (DECISIONS 16)

## 1. One constructible result type
- [x] 1.1 `SimulationResult` default-constructible with fill methods used by kernel adapters only; binding exposes construction for adapters and tests
- [x] 1.2 The DSED adapter fills a `SimulationResult`; delete `_PEDSimulationResult` (`_dsed_dispatch.py:330-476`); `n_accept`, `n_reject`, `n_events`, `n_rk45_steps`, `n_bdf2_steps`, `cpu_time_seconds` become read-only properties
- [x] 1.3 Oracle: every dsed test passes unmodified; `isinstance(res, pulsim.SimulationResult)` on the three engines; `device_loss_summary` on a switch + diode buck unchanged on dsed
- [x] 1.4 Docs: result reference; CHANGELOG (**BREAKING**: class identity) — CHANGELOG done; `docs/result-reference.md` (DECISIONS 23)

## 2. Grid kind and typed statistics
- [x] 2.1 `record/grid.hpp`: `GridKind`; `RunStats`; `res.grid`, `res.stats`
- [x] 2.2 (the alias kept; `_trbdf2_warn_stats` keeps reading its stats argument, the same numbers as `res.stats`, because tests drive it with edited dicts) `_trbdf2_stats` alias dict for one release; `_trbdf2_warn_stats` reads `res.stats`
- [x] 2.3 Oracle: suite green; identical warnings

## 3. Event rows on every engine
- [ ] 3.1 (partial: `res.events` = `EventRows` with the full state and mask on both sides of every reported event, requested by `Recorder(event_rows=True)`, fed in the loop on pwl / trbdf2 and mapped from the exact engine's right limits; no cost unless requested; tests `test_event_rows.py` (KCL and mode consistency of every right state, continuity of v_C / i_L at instant rows, three-engine agreement on the buck edges, stored arrays unchanged). NOT done: the fixed engine without the restart rule stores brackets (end of the first step under the new mask), not the right limit at t — that needs a consistent solve per event in the fixed driver; a source jump that changes no mask has no row; rows are not pre-reserved (3.4)) `EventRows` in the result; the fixed and variable-step drivers store the right-limit state and the next-step mask at every instant where the mask or a source changed
- [ ] 3.2 `_result_views.step_start_states` reads `res.events` for every engine
- [ ] 3.3 Tests: DCM boost diode average current 0.0535 A on pwl, trbdf2 and dsed; `times`, `states` and the mode record bit-identical to before
- [ ] 3.4 Oracle: goldens bit-identical; zero-alloc tests green (event rows pre-reserved from the gate-event estimate, chunked otherwise)

## 4. Measures on the result
- [x] 4.1 (as Python methods over the C++ recorder pass, DECISIONS 16) `avg`, `rms`, `integral`, `at`, `minmax` (piecewise-linear, right-limit aware, exact `h·(a² + ab + b²)/3` for the square)
- [ ] 4.2 (methods done; `stats.time_average` / `time_rms` delegate to the recorder (DECISIONS 23); `pl_integral*` NOT delegated: per-step right limits and |y|) Python methods; `stats.time_average`, `stats.time_rms`, `_result_views.pl_integral*` delegate
- [ ] 4.3 (done: rectified sine on three engines equals time_average / time_rms to 1e-12; not done: the PR #140 six-run check) Tests: analytic triangle and PWM waveforms on a uniform and on a clustered grid give the same `avg` / `rms` to 1e-12; the PR #140 circuit: six runs agree within 0.3 % through `res.avg`
- [ ] 4.4 Docs: `AI_GUIDE.md` trap on `.mean()`; measurement page; examples use `res.avg`

## 5. Probe set and post-hoc evaluation
- [x] 5.1 (precondition 0.1, DECISIONS 18) `record/probe.hpp`: `ProbeKind`, `ProbeDecl`, `ProbeSet::compile`, `ProbeSet::evaluate`, name grammar (`v(n)`, `v(a,b)`, `i(dev)`, `i(dev.pin)`, `p(dev)`, `dev.channel`, `sw.on`) — 2026-11-30 (DECISIONS 26): `ProbeSet::parse` (grammar), `compile` (name → kind, branch, pin / channel, the reading: branch unknown / `LinearBranchLaw` / `static_reading` / recorded; `ProbeNameError`), `evaluate` (one row; mode from the recorded mask) and `finish` (the kernel's left-limit and unsolved-hold rules); bound as `probe_compile` / `ProbeSet`; `dev.channel` resolves to a channel of the recorded trace (no generic `outputs()`, see 0.1); `python/tests/test_probe_set.py` (every form on pwl, trbdf2, exact)
- [x] 5.2 `res.i` / `res.p` / `res[...]` call `ProbeSet` for resistor, switch, PWL diode (with `V_f`), source branches, inductor and transformer windings; delete the corresponding rungs of `_result_i` — 2026-11-30: `res.i` of the inductor, transformer windings, voltage-source family, branch-form switch (columns), resistor, PWL switch / diode (with `V_f`), current sources, VCCS, CCCS, gyrator port 2 go through `ProbeSet` (the state fast path and `_kernel_i` deleted; gyrator port 1 keeps `linear_branch_currents`); `res[...]` and `res.p(name)` (= `res["p(name)"]`, instantaneous; `res.power` stays the average) call it
- [x] 5.3 Unknown probe name → `NetlistError` naming it and the nearest valid names; unrecordable-after-the-fact probe → `UnsupportedError` naming the probe to add — 2026-11-30: `NetlistError` "probe \"i(RL1)\": no device \"RL1\"; nearest: RL" (nodes, devices, pins with the valid list, channels, names outside the grammar); `UnsupportedError` naming `record_currents=['C']` for a capacitor's current / power not recorded; tested
- [x] 5.4 Oracle: `res.i` unchanged to 1e-12 for each ported kind on the harness; `test_device_loss_summary.py`, `test_loss_window.py` green — 2026-11-30: `res.i` of every device of a buck carrying every ported kind (switch, PWL diode with V_f, inductor, voltage source, transformer windings, resistor, pulse current source, VCCS, CCCS, gyrator ports 1 and 2) on pwl / trbdf2 / exact, plus a seeded-state RL with unsolved rows on pwl and auto: 59 arrays, 56 bit-identical to the base 9e642d01 and 3 refusals of the same type (the undeclared capacitor) (`.scratch/probe5/ri_dump.py`); identity sets unchanged (pwl 399/399, trbdf2 380/380, exact 36/36 on both profiles); both files green in the full suite

## 6. Capacitor current (own PR, **BREAKING**, pending the owner's answer)
- [x] 6.1 `i(C)` from the companion law; `res.derived.i_smooth(name)` keeps the previous derivative form — in the loop: DECISIONS 20; on a stored result (dev9c, add-unified-device-interface DECISIONS #67): `res.i('C')` reads the committed `HistoryState` current from the kernel's per-row table when the run names the capacitor (`simulate(record_currents=)`, pwl / trbdf2; refused by name otherwise and on the exact engine); `res.derived.i_smooth` is the old `C·dv/dt` bit for bit; KCL at every row on a buck (pwl, restart rule, trbdf2: `test_result_i_resistor.py`). Open: row 0 of a trbdf2 resume from an on-edge snapshot (xfail)
- [ ] 6.2 (recorders: KCL at every sample on three circuits, ∫i dt vs C·Δv over mid-step windows and an energy balance from recorder outputs on pwl / trbdf2 / exact — `test_recorder_device_readings.py`; the per-step 1e-12 check on `res.i` not done; per step on a stored result (dev9c): pwl trapezoid 1.9e-19 of a 1.2e-6 C·Δv; trbdf2 6.5e-10 of 1.2e-5, not per-step exact (the BDF2 stage is not the trapezoid), so not met there) Tests: `∫i dt = C·Δv` to 1e-12 per step on both engines
- [x] 6.3 Docs: CHANGELOG migration note; known-limitations entry on trapezoidal ripple — dev9c: CHANGELOG `[Unreleased]` (BREAKING, migration line, buck before / after), known-limitations Passives row (2 nF switching-node capacitor rings on pwl's trapezoid; restart rule / trbdf2)

## 7. In-kernel recording
- [ ] 7.1 (loop freeze / stepper hook, DECISIONS 18) `record/recorder.hpp`: `RecordOptions`, `Selection`, `Recorder`, `Sink`, `MemorySink`; `StepView`
- [ ] 7.2 Call `Recorder::on_step` / `on_event` at the push sites of the drivers (four in `run_transient.hpp`, three in `trbdf2_transient.hpp`, two in `bdf1.hpp`), or at the stepper's single hook if it has landed
- [ ] 7.3 With `All`: pin currents of devices with a `q` row recorded beside the state; replaces the interim table of `add-unified-device-interface`
- [ ] 7.4 `builder.add_probe(...)`; YAML `probes:` key in the loader; declared probes listed by the builder (`probes()`), ready for `to_yaml()` of `add-immutable-circuit-ir`
- [ ] 7.5 `RecordOptions.what = Probes{...}`: table has only the selected columns; `res.states` raises `UnsupportedError` naming `what`
- [ ] 7.6 Tests: recorded and recomputed values bit-equal for every recomputable probe; Newton-device `i()` against a 1 mΩ sense resistor within 1e-6 at every sample; stored bytes with three probes on the 12-node inverter equal `3 · 8` per row
- [ ] 7.7 Oracle: default runs bit-identical (`times`, `states`, modes); zero-alloc tests green on the uniform grid; ns/step rows 1 and 20 not above 0.2
- [ ] 7.8 Docs: probes page, YAML reference, stubs

## 8. Sampling policies and sinks
- [ ] 8.1 (store_every lifted for in-loop recorders, DECISIONS 19; trbdf2 refuses store_every itself, so the accepted-grid `Decimate` is the Recorder's keep='decimate') `Decimate{n}`: fixed grid identical to `store_every`; accepted grid keeps every n-th step and all event rows; lift the `store_every` refusal on the variable-step engine
- [ ] 8.2 (`land=false` done as 0b.8; landing waits for the event queue in the loop) `Times{t}` / `Period{T}`: landing through `OutputSample` events when `add-unified-event-queue` is present; linear interpolation with the `interpolated` flag otherwise or when `land = false`
- [x] 8.3 (`Recorder(stream=NativeLiveStream)` on pwl, trbdf2 in the loop and exact on the stored pass; DECISIONS 23) `RingSink` over `LiveRing`; `live_stream` on every engine
- [ ] 8.4 Tests: `store_every` goldens on the fixed engine; a decimated accepted-grid record gives the same `avg` as the full record to 1e-12; `t_eval` samples equal the states of a run with gate edges at those times; a `live_stream` consumer sees the same rows on pwl and trbdf2
- [ ] 8.5 Oracle: conformance matrix cells for `store_every` / `live_stream` updated in this PR only

## 9. Guard the unweighted mean
- [ ] 9.1 (partial: `pulsim.Signal` / `pulsim.GridWarning` (`_signal.py`), returned by `res.v()` when the stored times are not uniform; rules for when `t` is kept in `_signal.py` and `docs/result-reference.md`; `test_signal.py`. NOT done: `res.i()` / `res.p()` / `res[...]` / recorder values still return plain arrays — `res.i` / `res.p` are being rewritten on another line; they should wrap with `_signal.signal_of(res, arr)`)
- [ ] 9.2 (partial: `np.asarray(signal)` plain and sharing memory, tested in `test_signal.py`; the full suite run under `-o filterwarnings=error::pulsim._signal.GridWarning` is in the gate (`.scratch/probes/fin_summary.txt` of this line); NOT done: the filter is not in the committed pytest configuration, and `res.i` / `res.p` do not return `Signal` yet, so the run does not cover them) Oracle: suite with `GridWarning` as error except in the tests that assert it; `np.asarray(signal)` is a plain array sharing memory

## 10. Remove the Python reconstruction
- [ ] 10.1 (after section 5) Delete the remaining `_result_i` ladder (`__init__.py:861-1188`), `_shockley_params` consumers, and the per-branch attribute assignments (fields set once in the finalisation step)
- [ ] 10.2 `losses.py` and `thermal.py` read currents from probes; `_diode_state.DiodeStateTrace` keeps its law for the per-step energy integrals
- [ ] 10.3 Oracle: loss and thermal summaries unchanged to their test tolerances; `res.i('D1')` first call measured (target: below 1 ms at 100k samples; an estimate, to verify)
- [ ] 10.4 Docs: `AI_GUIDE.md`, `docs/known-limitations.md`, `openspec/CORE_ROADMAP.md` status
