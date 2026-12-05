Sources: `docs/known-limitations.md`, `docs/release-3.0-notes.md` "Known limitations that ship",
`CHANGELOG.md` [3.0.0], the tests named below, `update-number-changing-release/tasks.md` and
`FINDINGS.md`, and the maintainer's state log (`/Users/lgili/pulsim_wt/STATE.md`, blocks of
2026-12-05; outside the repository). Read on the release tip plus one docs commit (47c20ca4).
"Round-off draw": the circuit's parameters moved by about 1e-12 relative, the population
graded, never one run. Every fix follows `/Users/lgili/pulsim_wt/AGENT_RULES.md` (cross-platform
bounds, moved numbers listed with their oracle, CHANGELOG, `docs/known-limitations.md`).

## 1. Shooting on `trbdf2` refuses at its default closure on some round-off draws
- Symptom: `periodic_steady_state(engine='trbdf2')` at the default closure (`rtol` 1e-9) raises
  `ConvergenceError` "the orbit error estimate ... stopped decreasing ... Loosen rtol" on a
  circuit with a located event. Measured (DCM buck 24 V, 20 µH, 47 µF, 50 Ω, D = 0.5, 100 kHz,
  200 draws): 4 to 14.5 % refuse at an estimate 2.6 to 4.7 times the closure, at every engine
  `rtol` from 1e-5 to 1e-10; Linux and Windows CI refused one cell every run (estimate
  9.957e-8). Mechanism measured: the period map has jumps of about 2.5e-9 V (a located event's
  instant); Newton 2-cycles across one (G = +2.489e-9 / -2.489e-9).
- Today: 3.0.0 only retries inside `pulsim.design` (`python/pulsim/design.py`, the pss route:
  tenfold looser, at most twice, `counters['pss_rtol']`; 0 of 1200 draws fail).
  `periodic_steady_state()` called directly, `run_harmonic_balance` (`python/pulsim/harmonic.py`)
  and the deprecated `python/pulsim/periodic.py` shim still refuse. Documented:
  `docs/known-limitations.md` (the `periodic_steady_state(engine='trbdf2')` row), CHANGELOG
  [3.0.0] "Fixed: the design evaluator's `pss` route on `trbdf2` failed or not by round-off";
  test `python/tests/test_design_kpi_accuracy.py` (the evaluator retry).
- [ ] 1.1 Decide where the cure sits so that every caller gets it (the shooting loop in
  `python/pulsim/_transient_shooting.py` / `periodic_steady_state.py`, not one caller), and how
  the reached closure is reported to a direct caller
- [ ] 1.2 Cure, then remove the evaluator-only retry in `design.py` if the shared cure covers it
- [ ] 1.3 The design evaluator's `counters['pss_period_runs']` and `counters['simulations']`
  count the period runs of the refused attempts too (today `design.py` notes "shortcut: the
  refused attempts' period runs are not counted")
- [ ] 1.4 Done when: on the DCM buck above, 200 draws at each engine `rtol` from 1e-5 to 1e-10,
  `periodic_steady_state(engine='trbdf2')`, `run_harmonic_balance(engine='trbdf2')` and the
  `periodic.py` shim with default closure raise no "stopped decreasing" refusal, and a draw that
  closed at 1e-9 before keeps its orbit within the closure; the evaluator's period-run count
  equals the number of period runs the engine performed (test with a forced refusal); the
  known-limitations row is removed or narrowed to what still holds

## 2. `trbdf2` at `rtol` <= 1e-7: a saturable inductor forced into series with a linear one
- Symptom: a switch forces L1 (atan saturation law) into series with linear L2 at 200 µs; on
  `trbdf2` the run raises `NewtonRoundoffBudgetExceeded` on 2 / 9 / 23 / 17 of 200 draws at
  `rtol` 1e-7 / 1e-8 / 1e-9 / 1e-10 (none at 1e-6, the default, or on `esdirk43`; the tree of
  2026-12-01 gave 10 / 27 / 18 at 1e-8 / 1e-9 / 1e-10, so not a 3.0 regression). Windows CI drew
  the refusal at 1e-9 on 3.0.0. A draw that completes is right (within 4.61e-4 A of the exact
  0.908907 A).
- Today: non-strict expected failures (`raises=NewtonRoundoffBudgetExceeded`) on the
  `trbdf2-rtol1e-8` and `trbdf2-rtol1e-9` cells of
  `python/tests/test_release_findings_fs5.py::test_saturable_cut_set_opened_by_a_switch`;
  `docs/release-3.0-notes.md` and `docs/known-limitations.md`.
- [ ] 2.1 Diagnosis first (cause unknown): on 20 refusing draws, record which budget check
  fires, at which step and step size, and the row and norm values it compares. Stop rule: stop
  when one mechanism explains at least 18 of the 20, or after 20 refusing draws without one; in
  the second case record the measurements here and ask the owner before any code change
- [ ] 2.2 Cure designed from 2.1's mechanism (not from a tolerance change without a derivation)
- [ ] 2.3 Done when: 200 draws at each `rtol` from 1e-7 to 1e-10 complete with no refusal, each
  within 1e-3 A of 0.908907 A at 200.1 µs, and the two expected-failure marks are removed

## 3. The hysteretic-primary full bridge on the fixed engine across round-off draws
- Symptom (a): under the 2.x option set (`next_defaults.legacy()`, restart rule off) the run
  aborts with `SimulationAborted` on some draws at `dt` = 10 ns (5 of 24 draws with `V_BUS`,
  `A_CORE`, `L_GAP` moved by 1e-12; the floating-subnet tie walk is reached on 11 / 24 draws at
  20 ns and 15 / 24 at 10 ns). Pinned: non-strict expected failure on the 10 ns cell of
  `python/tests/test_newton_stall_and_mask_chatter.py::test_a_hysteretic_primary_runs_with_the_floating_subnet_tied`
  (and the non-strict `test_a_newton_device_survives_a_stiffer_step` cells at 2 / 5 ns).
- Symptom (b): under the release defaults, 0 aborts and 0 ties in 24 draws, but the last sample
  moves by 1.6 % peak to peak across the draws at `dt` = 2 ns (state log, 2026-12-05 09:58; not
  in the repository). The brief that opened this change also names 0.8 % with the saturable
  core: that number was not found in the tree or the state log and is re-measured in 3.1.
  `test_a_newton_device_survives_2ns_on_the_release_defaults` bounds only one draw (2 % against
  the 50 ns run).
- [ ] 3.1 Diagnosis first (cause unknown): measure the spread of the last sample over 24 draws at
  2 / 5 / 10 ns, on the hysteretic and the saturable primary, under the release defaults; locate
  the first step where two draws differ beyond 1e-9 relative and what decided there (event
  count, Newton iterations, mask). Stop rule: one diagnosis run set per primary; if the first
  divergence is not located in it, record the table here and stop
- [ ] 3.2 For (a): decide with the owner whether a 2.x-option-set abort is fixed or accepted (the
  2.x set is reachable for one release only, see `remove-2x-legacy-paths`)
- [ ] 3.3 Done when: (b) the last-sample spread over 24 draws at 2 ns is below the run's own
  discretisation error (its difference to the 1 ns run), with the table in the test's docstring;
  (a) the 10 ns cell passes on 24 of 24 draws, or the owner's acceptance is recorded in
  `docs/known-limitations.md` and the mark's reason

## 4. A per-step `b_extra_fn` read half a step early inside the restart steps
- Symptom: a `b_extra_fn` whose value a `step_observer` changes every step is applied as the mean
  of the last two outputs by a plain trapezoidal step, but the three restart steps after any
  discontinuity read the new output for the whole step: 80.968 / 81.967 / 82.966 V against
  80.468 / 81.467 / 82.466 V in the pinned case. `examples/scripts/run_pmsm_foc_sensorless_smo.py`
  reads a speed-estimate spike of 1.12 % of ω after each load step against 0.32 % and passes
  `discontinuity_restart=False` for that reason; declaring a jump every step
  (`b_extra_next_jump`) gives 1.20 %.
- Today: strict expected failure
  `python/tests/test_b_extra_and_branch_index_contract.py::test_a_per_step_b_extra_keeps_its_timing_inside_a_restart_window`;
  `docs/known-limitations.md` row "Under the restart rule a `b_extra_fn` ..."; release notes.
- [ ] 4.1 Design decision (mechanism measured, cure open): how a restart stage reads a per-step
  input (hold the step-start value, interpolate between the two end values at the stage time,
  or another rule), with the order of accuracy of each on the pinned case
- [ ] 4.2 Done when: the strict expected failure passes and its mark is removed; the SMO example
  reads at most 0.35 % with the restart rule on and drops its `discontinuity_restart=False`; the
  examples guard (`PULSIM_RUN_EXAMPLES=1`) passes; the known-limitations row is removed

## 5. Gate-ramp sub-stepping cost
- Symptom: with level-1 MOSFET / IGBT gates driven by a ramped pulse, the restart rule cuts each
  piece inside a ramp into `2^max_dt_halvings` sub-steps (64 at the default 6), because the gate
  creates the fast mode and no probe reads its rate.
  `examples/scripts/run_boost_realistic_igbt.py` (2 µs ramps, 20 kHz, 200 000 steps): 79 990 such
  pieces, 5.04 million sub-steps, 44 s instead of 0.2 s for the simulation (the script 45 s
  instead of 3.5 s, peak memory 907 MB instead of 179 MB), for V_out 19.7511 V (the `trbdf2`
  `rtol` 1e-7 value and the 2.x defaults at dt/16: 19.751 V; 19.618 V with the rule off).
  `max_dt_halvings=3`: 0.5 s and 19.672 V.
- Today: `docs/release-3.0-notes.md` "Cost" (the gate-ramp paragraph), `docs/known-limitations.md`
  (the gate-ramp bullet), counters `restart_gate_ramp_caps` / `restart_substeps`; claim row in
  `python/tests/test_examples_claims.py` (`near(19.75, 0.1)`).
- [ ] 5.1 Diagnosis first: per ramp piece, the sub-step count actually needed for the piece's
  error (refine one piece at 8 / 16 / 32 / 64 / 128 sub-steps against a 1024 sub-step run).
  Stop rule: 20 pieces of the IGBT boost and 20 of a MOSFET gate-ramp circuit; then decide
- [ ] 5.2 Done when: `run_boost_realistic_igbt.py` reads V_out within 0.02 V of 19.751 V with
  `restart_substeps` at most a tenth of 5.04 million, measured by instruction counts per the
  cost gate (proposed target, the owner may set another); the release notes' paragraph and the
  known-limitations bullet are updated with the new numbers

## 6. `trbdf2` without `dt`: a forward converter's rectifier diode held in the wrong state
- Symptom: `projects/converters/forward` (`forward_pulsim_validation.py`, `simulate_forward`)
  on `engine='trbdf2'` without `dt`, coupled windings, an opaque `switch_fn` at 100 kHz: the run
  holds `D_rec` in a state its commutation rule forbids and warns (`RuntimeWarning`, 1677
  samples, by up to 5.7e7 V); V_o reads 7.47 / 8.49 / 11.06 V at `rtol` 1e-3 / 1e-5 / 1e-7
  against 4.477 V. Unchanged from 2.x (the same on a build with the 2.x defaults). With the
  example's `dt` passed the same engine reads 4.47693 V, the exact engine's value.
- Today: `docs/release-3.0-notes.md` limitation bullet; no test pins it.
- [ ] 6.1 Pin it first: a strict expected failure on the forward converter (trbdf2, no `dt`,
  `rtol` 1e-5) asserting V_o within 1e-3 relative of the exact engine and no held-diode warning
- [ ] 6.2 Diagnosis (cause unknown): find the first step where `D_rec`'s stored state and its
  commutation rule disagree and what the step did there (step size, gate edge seen or stepped
  over, event located or not). Stop rule: that first step explained, or one day of work; then
  record and decide
- [ ] 6.3 Done when: the pinned test passes at `rtol` 1e-3 / 1e-5 / 1e-7 with no held-diode
  warning; the limitation bullet is removed

## 7. A floating subnet's common-mode voltage after instantaneous current cuts
- Symptom: tutorial 03's unclamped flyback (k = 0.95, `docs/tutorials/03-flyback-isolated.md`)
  prints "node sec_gnd reached 5.413e+12 V" while the differential output is right (10.4116 V,
  equal to the limit of an explicit clamp: 10.2424 / 10.3709 / 10.4003 / 10.4077 / 10.4103 V at
  a 100 V ... 10 kV clamp on `trbdf2`). The warning is alarming and the stored common-mode rows
  of the secondary are garbage.
- Today: the tutorial says the run prints warnings and the leakage-cut records; the 5.4e12 V
  figure is in the state log (2026-12-05 10:47), not in the repository; no test pins it.
- [ ] 7.1 Pin it: a strict expected failure on the tutorial's circuit asserting that `sec_gnd`
  stays within the circuit's source and clamp range (or within the `R_auto_iso` tie's own
  bound) and that no voltage-sanity warning names it
- [ ] 7.2 Diagnosis (cause unknown): which solve writes the common-mode value (the cut's
  right-limit row, the restart stages, the tie), with the tie's conductance and the row's
  backward error. Stop rule: the writing solve identified on one run; then decide
- [ ] 7.3 Done when: the pinned test passes, the differential output stays 10.4116 V within 1e-4
  relative, and the tutorial says nothing about an alarming warning

## 8. The parked `trbdf2` probe-solve pivot work
- State: branch `fix/trbdf2-probe-solve-pivot-loss` (local and origin, 80284711; two commits,
  stopped WIP; files `pwl/cache.hpp`, `solver/trbdf2_transient.hpp`, `sparse/pulsim_lu_solver.hpp`,
  `sparse/solver.hpp`). Its commit messages say:
  abc7900f: plain partial pivoting takes an inductor branch row as the pivot of a node column
  whose own KCL row holds 0.1 S; at h = 2e-14 s that buries the node row, so node KCL came back
  1e-8 relative (median, up to 2.1e-6) on 2999 of 3202 probe-sized trapezoidal solves of the
  three-phase VSI, each repaired by a refinement step (+10 % instructions per step); a diagonal
  pivot preference (1e-3 threshold) for those solves reads at most 4.4e-16 before refinement
  and refines none. 80284711: the per-call threshold added 402 refactors (1664 -> 2066) on the
  test buck; as a cache policy for `dt <= span*1e-6` the factor counters equal the base, but 26
  of 344 `trbdf2` cells move, several beyond round-off (event instants up to 2.4e-6 of the span;
  end states within 1.3e-8); "not for landing". State log 2026-12-05: VSI `trbdf2` -5 %.
- Related limitation: `docs/release-3.0-notes.md` "`trbdf2` stage solves of a probe-sized step"
  (up to 1.2e-7 A of 24 A on the three-phase VSI golden; `refine_probe_solves` costs +16 to
  +21 %).
- [ ] 8.1 Re-measure on today's main: the refinement count and its cost on the VSI with and
  without the branch's pivot rule (the default now refines probe and landing solves)
- [ ] 8.2 Judge the 26 moved cells against the exact engine (closer / farther / equal)
- [ ] 8.3 Done when: the branch is landed with every moved cell listed with before / after and
  its oracle and the cost gate passed, or it is retired with the measurement recorded here and
  the branch deleted

## 9. Release findings still parked as expected failures
Moved from `update-number-changing-release` R2.5.B and R2.5.F. Checked in `python/tests` on
47c20ca4: of R2.5.B, F-4-4, F-5-6, F-5-7, F-6-4 and F-6-5 carry no expected-failure mark (F-5-6
and F-6-2 pass on the exact / `auto` engines); of R2.5.F, F-2-4, F-3-6, F-5-2, F-5-8, F-6-6,
F-6-7, F-X-1 and F-X-4 carry none. Listed below: every release finding of that change that still
carries a mark. Done for each: the test passes with its mark removed, or the owner accepts it and
the acceptance is a `docs/known-limitations.md` row with its numbers (the mark's reason names it).
- [ ] 9.1 F-2-2 (fixed engine): the restart rule's first steps are integrated by a stored-sample
  trapezoid, so a diode's charge closes only to first order in `dt` (snubbed boost at T/400:
  1.26e-3 off, 3.4e-5 at T/40000; was 6e-12). Strict marks in
  `python/tests/test_switch_state_record.py` (snubber across the diode, rectifier charge through
  any device, the line-inductance bridge, the reference bridge at V_th = 0.7, all on `pwl`)
- [ ] 9.2 F-5-4 (fixed engine): a diode current that jumps at a V_th = 0.7 turn-on is stored
  without its right limit, so the trapezoid of the trace ramps it: bridge charge +4.9e-3 at
  `dt` = 1 µs. Strict mark: `test_diode_state_reconstruction.py::test_bridge_diode_charge_closes_against_the_dc_side[0.7-pwl]`
- [ ] 9.3 F-5-5 (fixed engine, estimator limit): V_th = 0 commutations fall between samples; the
  sample trapezoid closes the bridge charge to 2.6e-5 (3.9e-7 at dt/10; the waveform is right).
  Strict marks: `test_diode_state_reconstruction.py::...[0.0-pwl]`,
  `test_diode_forward_drop.py::test_bridge_charge_and_power_balance_pwl`
- [ ] 9.4 F-6-2 on the fixed engine: a bridge diode's windowed average from the stored samples
  (0.161315 A over 80–100 ms) disagrees with the loss summary (0.161026 A; `pwl` at dt 1e-7:
  0.161005 A). Strict mark: `test_loss_window.py::test_window_leaves_the_start_up_out[pwl]`
- [ ] 9.5 F-X-3 (exact engine): the output rule's chord bound does not finish the 500-state RC
  ladder `ladder500_rc` (more than 29 min, stopped; 2e-5 s of simulated time); the 100-section
  test in `test_release_findings_f.py` passes. Kept out of the counter freeze by
  `benchmarks/tools/counters.py` `SKIP`; strict mark `test_benchmark_harness.py::test_counter_gate[ladder500_rc]`.
  Done also needs `ladder500_rc` / dsed counted and frozen in `benchmarks/manifests/perf_counters.yaml`
- [ ] 9.6 F-Y-5 (restart rule, branch-form switches): the charge of a capacitor island over a
  jump step moves by 1.7205e-17 C of 1.0e-7 C (bound 1e-19 plus the 1e-18 C leak); the
  conductance form holds. Strict marks in `test_restart_jump_conservation.py`
- [ ] 9.7 F-Y-6 (`mode_selection='auto'`, opt-in): the restart's stage 1 after a jump that also
  turns a diode on is refused (`UnsupportedError` at t = 2.002928932e-6 s, "no conduction state
  of the diodes (Dl) is consistent"); the settle records it. Strict marks in
  `test_restart_jump_conservation.py`
- [ ] 9.8 F-Y-7: the start record of one capacitor loop differs between `pwl` and the exact
  engine (pwl names no device and signs λ = -6e-6 C; exact names `V0` and +6e-6 C). Strict marks
  in `test_engine_conformance.py`
- [ ] 9.9 F-Y-8: an external Lauritzen diode and the built-in one differ by 8.86e-9 of scale from
  the first step under the restart rule (1.5e-11 without it): the consistent start is solved
  once for a stateful kind and once for an internal unknown. Strict marks in
  `test_external_device.py`
- [ ] 9.10 F-4-5, restart rule off only (the 2.x opt-out): at `dt` = 1e-7 the C_oss discharge
  energy is dissipated by the step and booked nowhere (2.92e-5 J against 4.17e-5 J). Strict mark
  `test_release_findings_de.py::test_coss_turn_on_energy_on_the_fixed_engine`. Accepting it ends
  with `remove-2x-legacy-paths` only if the rule-off option goes too (it is not on that list)
- [ ] 9.11 F-R-6 (harness, not the engine): the output-rule referee's memory peak is 200.9 MB
  against 155.5 MB on the integration build for the same 18 windows. Strict mark
  `test_release_findings_f4.py::test_f_r_1_the_referee_keeps_one_window_not_the_chain`
- [ ] 9.12 Release-labelled marks not indexed in `FINDINGS.md` (found while checking; same
  done rule): "release finding F5 (c)" (`test_exact_settle_decisions.py`: the exact engine turns
  D6 off at D2's turn-on, 1.35 µs before its own turn-off); "open (group F, item 6)"
  (`test_release_findings_f3.py`: whether a 0.1 ns parasitic RC is projected or resolved depends
  on the run length); "RELEASE_OPEN_DEFECTS (a)" (`test_branch_form_switch.py`, non-strict: the
  conductance and branch forms of one bridge differ by 1.86e-4 V at 23.7 ms); and
  `test_switch_state_record.py::test_reference_bridge_charge_and_source_kcl[0.0-pwl]`, still
  strict-marked with the reason F-2-3 although `FINDINGS.md` lists F-2-3 as closed (re-label or fix)

## 10. Docs not re-read under 3.0, and two re-read results nobody explained
- [ ] 10.1 Enumerate, then re-run, the figures `update-number-changing-release` task 4.5 left
  out: "about 15 figures that need a compiler, a project script or wall time" (4.5 does not list
  them by name) and the pages scanned by grep only (troubleshooting, loss-thermal, mmc, probes,
  helpers, fast-block, domains, errors, result-reference, yaml-chain; yaml-chain's simulation
  block was corrected in 47c20ca4, its numbers not re-run). Done when: each figure is listed here
  with its 3.0.0 value, same or corrected, and its oracle where it moved
- [ ] 10.2 Tutorial 08's finite-difference table (`docs/tutorials/08-design-optimisation.md` §4):
  the `trbdf2` row now reads -5.9e-2, -2.9e-3, +9.8e-4, -1.2e-4, +3.0e-3 (relative steps 1e-6 ...
  1e-2); the page used to give "-1.1e-4 ... +2.9e-3" for the whole row. Reported to read the same
  under the 2.x keywords (not recorded in the tree: re-measure). Done when: the -5.9e-2 at the
  smallest step is explained by a measurement (step sequence change, closure, or a defect) and the
  page says which
- [ ] 10.3 `python/pulsim/AI_GUIDE.md` §6.2: the `trbdf2` ripple reads 16.7 mV pp (was 15.4 mV;
  16.8 mV with `dt`; analytic 16.0 mV). Done when: the move from 15.4 to 16.7 mV is traced to the
  default that moved it, and the closer-to-analytic `dt` reading and the 0.7 mV above analytic are
  explained in the guide (within its 32 KiB ceiling)

## 11. The release change's `FINDINGS.md` is stale
- State: `openspec/changes/update-number-changing-release/FINDINGS.md` is generated by
  `probes/findings_index.py` from a full pytest JUnit file (`pytest19.xml`, run 19, 2026-11-29:
  23 open / 58 closed). Since then: F-X-7 and F-5-6 lost their marks, and several marks above
  (9.12) are not indexed.
- [ ] 11.1 Regenerate it from a full pytest run on the 3.0.x tree, or retire it: replace it with
  a pointer to group 9 here and drop the generator. Done when: every finding id in
  `python/tests` expected-failure reasons appears in exactly one current list, and the
  release change can be archived without a stale index

## 12. Verification
- [ ] 12.1 Per landed item: the gates of `AGENT_RULES.md` (identity, ctest, full pytest,
  reference status, cost where C++ moved, docs, ruff, stubs); `DO_NOT_TRACK=1 openspec validate --all --strict`
