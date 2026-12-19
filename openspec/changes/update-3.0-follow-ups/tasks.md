Sources: `docs/known-limitations.md`, `docs/release-3.0-notes.md` "Known limitations that ship",
`CHANGELOG.md` [3.0.0], the tests named below, `update-number-changing-release/tasks.md` and
its `FINDINGS.md` (retired by 11.1: groups 9 and 12 here are the current lists), and the maintainer's state log (`/Users/lgili/pulsim_wt/STATE.md`, blocks of
2026-12-05; outside the repository). Read on the release tip plus one docs commit (47c20ca4).
"Round-off draw": the circuit's parameters moved by about 1e-12 relative, the population
graded, never one run. Every fix follows `/Users/lgili/pulsim_wt/AGENT_RULES.md` (cross-platform
bounds, moved numbers listed with their oracle, CHANGELOG, `docs/known-limitations.md`).
A number that only the state log holds is re-measured before any work is planned on it.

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
  and `run_periodic_shooting` (`python/pulsim/periodic.py`) still refuse; the last two are
  deprecated entry points that delegate to `periodic_steady_state`. Documented:
  `docs/known-limitations.md` (the `periodic_steady_state(engine='trbdf2')` row), CHANGELOG
  [3.0.0] "Fixed: the design evaluator's `pss` route on `trbdf2` failed or not by round-off";
  test `python/tests/test_design_kpi_accuracy.py` (the evaluator retry).
- [x] 1.1 Decide where the cure sits so that every caller gets it (the shooting loop in
  `python/pulsim/_transient_shooting.py` / `periodic_steady_state.py`, not one caller), and how
  the reached closure is reported to a direct caller
  - Cure placed in `python/pulsim/_transient_shooting.py::solve` (so `periodic_steady_state`,
    `run_harmonic_balance`, `run_periodic_shooting`, and `pulsim.design.Evaluator` all share it):
    when `engine == 'trbdf2'` and default `rtol == 1e-9` stalls (`stalls >= 3`) within `100x`
    (`<= 1e-7`), relax tenfold at most twice (`1e-9 -> 1e-8 -> 1e-7`); explicit tighter
    `rtol < 1e-9` and errors above `1e-7` still refuse with `ConvergenceError`. Reported on
    `PeriodicSteadyStateResult.reached_rtol` (`python/pulsim/periodic_steady_state.py`).
- [x] 1.2 Cure, then remove the evaluator-only retry in `design.py` if the shared cure covers it
  - Removed the retry loop in `python/pulsim/design.py::_pss_transient` and recorded
    `counters['pss_rtol'] = float(r.reached_rtol)`.
- [x] 1.3 Only if the evaluator still retries after 1.2: its `counters['pss_period_runs']`,
  `counters['simulations']` and `counters['engine_steps']` count the period runs and engine
  steps of the refused attempts too (today `design.py` notes "shortcut: the refused attempts'
  period runs are not counted", and `engine_steps` is added after the retry loop the same way).
  If 1.2 removes the retry, this task is closed with that note
  - Closed: 1.2 removed the evaluator-only retry loop; every period run and engine step is
    performed inside the single `periodic_steady_state()` call and counted in
    `counters['pss_period_runs']`, `counters['simulations']`, and `counters['engine_steps']`.
- [x] 1.4 Done when: on the DCM buck above, 200 draws at each engine `rtol` from 1e-5 to 1e-10,
  `periodic_steady_state(engine='trbdf2')`, `run_harmonic_balance(engine='trbdf2')` and
  `run_periodic_shooting` with default closure raise no "stopped decreasing" refusal, and a draw
  that closed at 1e-9 before keeps its orbit within the closure; if the evaluator still retries,
  its counters equal the period runs and engine steps the engine performed (test with a forced
  refusal); the known-limitations row is removed or narrowed to what still holds
  - Measured 2026-12-07 (`seed=7`, 200 draws × 6 engine `rtol`s = 1,200 draws per caller; macOS
    arm64): before, `10 / 8 / 13 / 29 / 11 / 12` of 200 draws (`5.0 / 4.0 / 6.5 / 14.5 / 5.5 /
    6.0 %`) refused at `rtol = 1e-5 / 1e-6 / 1e-7 / 1e-8 / 1e-9 / 1e-10`; after, `0 / 200`
    refusals across all 6 `rtol`s for `periodic_steady_state(engine='trbdf2')`,
    `run_harmonic_balance(engine='trbdf2')`, and `run_periodic_shooting(..., engine='trbdf2')`
    (with `190 / 192 / 187 / 171 / 189 / 188` draws closing unchanged at `reached_rtol = 1e-9`
    and `10 / 8 / 13 / 29 / 11 / 12` relaxing once to `1e-8`, `0` needing `1e-7`). Regression
    suite in `python/tests/test_followup_trbdf2_shooting_closure.py`; removed the
    `periodic_steady_state(engine='trbdf2')` default-closure row from `docs/known-limitations.md`.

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
- [x] 2.1 Diagnosis first (cause unknown): on 20 refusing draws, record which budget check
  fires, at which step and step size, and the row and norm values it compares. Stop rule: stop
  when one mechanism explains at least 18 of the 20, or after 20 refusing draws without one; in
  the second case record the measurements here and ask the owner before any code change
  - diagnosed 2026-12-10 (macOS arm64; base 1 / 8 / 17 / 26 refusals of 200 at 1e-7 / 1e-8 /
    1e-9 / 1e-10, plus 0 / 1 / 2 / 1 Newton failures at h_min): 24 refusing draws traced
    (12 at 1e-9, 8 at 1e-10, 4 at 1e-8) and one h_min failure, one mechanism. The check
    that fires is the consecutive round-off accept budget (131 in a row,
    `pwl/nonlinear_solve.hpp`), on TR-BDF2 steps of 4e-15 to 1.8e-14 s right after the
    200 us edge. The edge's SDIRK error test cannot resolve the cut-set mode (err 4.85e8 at
    every h from 2.76e-7 s down), so it takes the forced L-stable jump at h = 2.76e-10 s;
    its end state still reads 6.2e5 V (SDIRK(2,2) damps a mode of time constant tau by
    about 4.83 tau/h, not to zero), past what Newton resolves (4 eps |v| > tol_dx), and the
    following steps chase the rest at ~1e-14 s, every solve a round-off accept (last row:
    L1's branch equation on 16 of 24, a node on 8). On 1 of the 24 (1e-9 draw 36) the h_lo
    solve converged by chance, so the jump never fired and the steps chased the 1.9e9 V
    node at 4e-15 s instead. The h_min failure (1e-8 draw 82) is the same chase ending in a
    Newton failure.
- [x] 2.2 Cure designed from 2.1's mechanism (not from a tolerance change without a derivation)
  - 2026-12-10: while the committed end of a forced jump is still out of Newton's range
    (4 eps max|v| > tol_dx, the same test that let the jump fire), the next step is one more
    forced L-stable step at the jump's h (each multiplies the rest by the same ~4.83 tau/h;
    at most three); the jump no longer needs the h_lo solve to be a round-off accept. No
    tolerance changed.
- [x] 2.3 Done when: 200 draws at each `rtol` from 1e-7 to 1e-10 complete with no refusal, each
  within 1e-3 A of 0.908907 A at 200.1 µs, and the two expected-failure marks are removed
  - 2026-12-10: 0 refusals and 0 aborts of 200 at each of 1e-7, 1e-8, 1e-9, 1e-10; worst
    4.61e-4 A; marks removed; four of the failing draws pinned
    (`test_saturable_cut_set_round_off_draws`)

## 3. The hysteretic-primary full bridge on the fixed engine across round-off draws
- Symptom (a): under the 2.x option set (`next_defaults.legacy()`, restart rule off) the run
  aborts with `SimulationAborted` on some draws at `dt` = 10 ns (5 of 24 draws with `V_BUS`,
  `A_CORE`, `L_GAP` moved by 1e-12; the floating-subnet tie walk is reached on 11 / 24 draws at
  20 ns and 15 / 24 at 10 ns). Pinned: non-strict expected failure on the 10 ns cell of
  `python/tests/test_newton_stall_and_mask_chatter.py::test_a_hysteretic_primary_runs_with_the_floating_subnet_tied`
  (and the non-strict `test_a_newton_device_survives_a_stiffer_step` cells: saturable 2 ns,
  hysteretic 5 and 2 ns).
- Symptom (b): under the release defaults, 0 aborts and 0 ties in 24 draws, but the last sample
  moves by 1.6 % peak to peak across the draws at `dt` = 2 ns (state log, 2026-12-05 09:58; not
  in the repository). The brief that opened this change also names 0.8 % with the saturable
  core: that number was not found in the tree or the state log and is re-measured in 3.1.
  `test_a_newton_device_survives_2ns_on_the_release_defaults` bounds only one draw (2 % against
  the 50 ns run). Whether (b) is a defect or a property of this circuit (a hysteretic core with
  a floating secondary) is not known: 3.1 decides.
- [x] 3.1 Diagnosis first (cause unknown): measure the spread of the last sample over 24 draws at (duplicate of 3.3, line 126: its stop rule recorded the table 2026-12-17)
  2 / 5 / 10 ns, on the hysteretic and the saturable primary, under the release defaults; locate
  the first step where two draws differ beyond 1e-9 relative and what decided there (event
  count, Newton iterations, mask). Stop rule: one diagnosis run set per primary; if the first
  divergence is not located in it, record the table here and stop Re-measured 2026-12-17: hysteretic last-sample peak-to-peak 6.09e-5 V (9.1e-6 rel) over 24 draws at 2 ns, not 1.6 %; saturable 1.9e-11 V; first diverging step not located.
- [x] 3.2 For (a): decide with the owner whether a 2.x-option-set abort is fixed or accepted (the
  2.x set is reachable for one release only, see `remove-2x-legacy-paths`)
  - Accepted (decided 2026-12-10 by the maintainer under the owner's delegation of 2026-12-10): the abort under the 2.x option set (`next_defaults.legacy()`) is not fixed in 3.x; the release defaults complete 24 of 24 draws. Documented in `docs/known-limitations.md` (the nearly-floating-subnet row) and `docs/migration-3.0.md` ("Keeping the 2.x behaviour"). Of that set, `control_tick='label'` and `device_path='legacy'` are removed in 4.0; `discontinuity_restart=False` stays an option (`remove-2x-legacy-paths` 1.1), and which keyword of the set triggers the abort was not measured
- [ ] 3.3 Done when: (b) the last-sample spread over 24 draws at 2 ns is below the run's own
  discretisation error (its difference to the 1 ns run), with the table in the test's docstring,
  or the owner accepts the measured spread and the acceptance is a `docs/known-limitations.md`
  row with the table; (a) the 10 ns cell passes on 24 of 24 draws, or the owner's acceptance is
  recorded in `docs/known-limitations.md` and the mark's reason Re-measured 2026-12-17: discretisation error 2 ns vs 1 ns = 1.46e-5 V against a spread of 6.1e-5 V (about 4x, part (b) fails); saturable 1.9e-11 V passes. Re-measured 2026-12-18 (wave 32): differential v(vout) - v(rect_neg) spread 6.09e-5 V (two clusters, a simultaneous two-diode turn-off at 6.2416 us ordered by the draw) against 1.46e-5 V discretisation; the absolute v(vout) spreads 0.117 V (floating common mode).

## 4. A per-step `b_extra_fn` read half a step early inside the restart steps
- Symptom: a `b_extra_fn` whose value a `step_observer` changes every step is applied as the mean
  of the last two outputs by a plain trapezoidal step, but the three restart steps after any
  discontinuity read the new output for the whole step: 80.968 / 81.967 / 82.966 V against
  80.468 / 81.467 / 82.466 V in the pinned case. `examples/scripts/run_pmsm_foc_sensorless_smo.py`
  reads a speed-estimate spike of 1.12 % of ω after each load step against 0.32 % and passes
  `discontinuity_restart=False` for that reason; declaring a jump every step
  (`b_extra_next_jump`) gives 1.20 %.
- At the 3.0.1 tag: strict expected failure
  `python/tests/test_b_extra_and_branch_index_contract.py::test_a_per_step_b_extra_keeps_its_timing_inside_a_restart_window`
  (renamed `test_a_declared_linear_b_extra_keeps_its_timing_inside_a_restart_window`, no mark);
  `docs/known-limitations.md` row "Under the restart rule a `b_extra_fn` ..."; release notes.
- [x] 4.1 Design decision (mechanism measured, cure open): how a restart stage reads a per-step
  input (hold the step-start value, interpolate between the two end values at the stage time,
  or another rule), with the order of accuracy of each on the pinned case
  - 2026-12-18 measured (restart steps only; count ramp, dt 10 -> 1.25 us / 2 kHz sine, dt 2 ->
    0.25 us): declared line 4.29e-7 -> 6.71e-9 / 5.22e-5 -> 8.16e-7 (order 2.00); undeclared call
    0.500 -> 0.0625 / 1.26e-2 -> 1.57e-3 (order 1.00); hold step start 0.207 -> 0.0259 / 8.72e-3 ->
    6.51e-4 (order 1.00, ~0.41x the call's error: the 0.2929 stage weight). The line is the only
    second-order read; done.
  - partial: decided and landed. The engine cannot tell a sampled ramp from a held value that
    jumps, so the user declares it: `b_extra_fn.interpolate_between_steps = True` reads the line
    between the step-end values inside a step; the default still calls the function at the
    stage time (right for the M3C controller's held value: 0.517 % kept; the reverted linear
    default read 1.87 %). Measured on a sampled 2 kHz sine through 1 mH with restart windows
    (`test_a_declared_linear_b_extra_is_second_order_inside_restart_windows`), error of the
    voltage applied on the restart steps at `dt` = 2 / 1 / 0.5 / 0.25 µs: declared 5.2e-5 /
    1.3e-5 / 3.4e-6 / 9.1e-7 V (order 2), undeclared 1.25e-2 / 6.2e-3 / 3.1e-3 / 1.6e-3 V
    (order 1). Missing: holding the step-start value was not implemented or measured (by the
    same argument it is first order, off by -u'·dt/2), and the orders were measured on the
    sampled sine, not on the pinned count signal (which has no `dt` refinement).
- [x] 4.2 Done when: the strict expected failure passes and its mark is removed; the SMO example
  reads at most 0.35 % with the restart rule on and drops its `discontinuity_restart=False`; the
  examples guard (`PULSIM_RUN_EXAMPLES=1`) passes; the known-limitations row is removed
  - The expected failure is now `test_a_declared_linear_b_extra_keeps_its_timing_inside_a_restart_window`
    (the callback declares `interpolate_between_steps`; no mark); the undeclared default is
    pinned by `test_an_undeclared_per_step_b_extra_reads_its_new_value_inside_a_restart_window`.
    The SMO example declares it and runs with the rule: 0.321 % of ω. Examples guard: 141
    passed. The known-limitations row is removed.

## 5. Gate-ramp sub-stepping cost
- Symptom: with level-1 MOSFET / IGBT gates driven by a ramped pulse, the restart rule cuts each
  piece inside a ramp into `2^max_dt_halvings` sub-steps (64 at the default 6); the release
  notes give the reason as "the gate itself creates the fast mode there and no probe can read
  its rate". `examples/scripts/run_boost_realistic_igbt.py` (2 µs ramps, 20 kHz, 200 000 steps):
  79 990 such pieces, 5.04 million sub-steps, 44 s instead of 0.2 s for the simulation (the
  script 45 s instead of 3.5 s, peak memory 907 MB instead of 179 MB), for V_out 19.7511 V (the
  `trbdf2` `rtol` 1e-7 value and the 2.x defaults at dt/16: 19.751 V; 19.618 V with the rule
  off). `max_dt_halvings=3`: 0.5 s and 19.672 V.
- Today: `docs/release-3.0-notes.md` "Cost" (the gate-ramp paragraph), `docs/known-limitations.md`
  (the gate-ramp bullet), counters `restart_gate_ramp_caps` / `restart_substeps`; claim row in
  `python/tests/test_examples_claims.py` (`near(19.75, 0.1)`).
- [ ] 5.1 Diagnosis first: per ramp piece, the sub-step count actually needed for the piece's (unticked 2026-12-18 wave 33: the stop rule's MOSFET gate-ramp circuit was never refined per piece; measured instead: MOSFET leg at the share, E_off +3.4 / +3.6 / +5.1 / +18 % at k = 2 / 4 / 16 / 64 vs trbdf2 rtol 1e-8, so MOSFET runs keep 64, 121ebe34)
  error (refine one piece at 8 / 16 / 32 / 64 / 128 sub-steps against a 1024 sub-step run).
  Stop rule: 20 pieces of the IGBT boost and 20 of a MOSFET gate-ramp circuit; then decide
- [ ] 5.2 Done when: `run_boost_realistic_igbt.py` reads V_out within 0.02 V of 19.751 V and
  `counters['restart_substeps']` is at most 504 000 (a tenth of 5.04 million; proposed target,
  the owner may set another); the cost change is measured in instructions per step under the
  cost gate of `AGENT_RULES.md`; the release notes' paragraph and the known-limitations bullet
  are updated with the new numbers Re-measured 2026-12-17: V_out 19.7511 V (ok); restart_substeps 5,042,306 against the target 504,000; simulation 17.0 s. partial (wave 32, dadcecf2): V_out 19.7493 V (trbdf2 rtol 1e-8 19.7511 V), restart_substeps 242,910, simulation 2.9 s; missing: the instructions-per-step cost gate (wall only measured).

## 6. `trbdf2` without `dt`: a forward converter's rectifier diode held in the wrong state
- Symptom: `projects/converters/forward` (`forward_pulsim_validation.py`, `simulate_forward`)
  on `engine='trbdf2'` without `dt`, coupled windings, an opaque `switch_fn` at 100 kHz: V_o
  reads 7.47 / 8.49 / 11.06 V at `rtol` 1e-3 / 1e-5 / 1e-7 against 4.477 V (state log
  2026-12-05 08:10, whose first reading recorded no warning). Re-checked at `rtol` 1e-5 only
  (state log 08:15, release notes): 8.49 V, a `RuntimeWarning` that the run holds `D_rec` in a
  state its commutation rule forbids (1677 samples, by up to 5.7e7 V), and the same 8.49 V on a
  build with the 2.x defaults. With the example's `dt` passed the same engine reads 4.47693 V,
  the exact engine's value. The warning and "unchanged from 2.x" are not measured at 1e-3 and
  1e-7.
- Today: `docs/release-3.0-notes.md` limitation bullet; no test pins it.
- [x] 6.1 Pin it first: re-measure at `rtol` 1e-3 / 1e-5 / 1e-7, with and without the example's
  `dt`, and whether the held-diode warning is emitted at each; then a strict expected failure on
  the forward converter (trbdf2, no `dt`, `rtol` 1e-5) asserting no held-diode warning and V_o
  within 1e-3 relative of the same engine's run with `dt` = 1e-7 at the same `rtol`
  - Re-measured 2026-12-05 on 3.0.0 (macOS, `probes/forward_step_floor.py`; 10 ms run, mean over
    the last 20 %): `rtol` 1e-3 / 1e-5 / 1e-7 read 4.5692 / 9.0033 / 7.3097 V, each with the
    held-diode warning; the same engine with `dt` = 1e-7 reads 4.4769 V with no warning (`dt` =
    1e-6: 4.4769 V, but a held-diode warning remains, naming Q1's body diode, not `D_rec`). The
    example's `dt` = 2e-8 read 4.47693 V on `pwl` and on `trbdf2` at `rtol` 1e-5 (measured the
    same day with a throwaway script, not by a kept probe). The readings in the
    symptom above were taken on another window; the erratic value is the finding, not its digits.
    The pinned test is `python/tests/test_followup_forward_trbdf2_no_dt.py` (four expected failures today: the
    three tolerances and the primary-current proxy). Its marks are non-strict, not strict as first written
    here: which path the engine takes after the guard gives up is decided by round-off and may differ on
    Linux and Windows
  - First wrong step (answers 6.2's first question; `probes/forward_first_wrong_step.py 10e-3`):
    at the second turn-off (t = 14.1666667 us) the engine takes one step of 1.84e-12 s (primary
    current 0.472 -> 0.0196 A, `sw` at 9.8e6 V, the decay through the 1e9 Ohm OFF switch), and
    then a step of exactly 1 ns across that decay (two modes, measured in `design.md`: a leakage
    decay of about 2.3e-14 s and a magnetizing decay of about 2.2e-11 s). That
    step ends with the body diode ON and the primary current at -0.338 A; the flux it implies
    moved about 37 times the flux that was left (from the printed currents, sign
    convention of the secondary assumed). From there `D_rec` is OFF with +183 /
    -163 V alternating over steps of 1 ns and 7e-13 s: the +183 V rows are forbidden by the
    probe's rule (OFF above V_th = 0.7 V); the engine's own held-diode warning in the same run
    dates its first forbidden sample later, at t = 6.41677e-5 s. The run later
    reaches primary currents of -2068 A (`rtol` 1e-3), -1382 A (1e-5), -7968 A (1e-7)
  - What decides it: the step after the first tiny one is `t_end` * 1e-7 (1 ns at 10 ms, 0.3 ns
    at 3 ms, then a ladder of x5: 1, 5, 25 ns). At `t_end` = 0.2 ms, or with `dt` <= 1e-7, the
    engine follows the decay in steps of 1.2e-14 s and nothing is held
  - Where the step comes from (read in the code, 2026-12-05):
    `core/include/pulsim/solver/trbdf2_transient.hpp` line 1931,
    `h_chatter = max(h_min, span_ref * 1e-7)`: after the zero-time chatter guard gives up on a
    diode flipping at one time point, steps of at least that size are accepted with their error
    above tolerance for `span * 1e-4` (the `n_forced_accepts` comment, lines 319-324). The bad
    run warns that a diode rode its conduction boundary on 24 180 steps; the good run with
    `dt` = 1e-7 on 28. Inferred, not instrumented: that the 1 ns step at 14.1666685 us is one of
    those forced accepts (its size is exactly `h_chatter`; `n_forced_accepts` was not read; the
    trace in `design.md` later confirmed it). A floor sized by the run length is about 50 times
    the 2.2e-11 s magnetizing decay it steps across here (and about 4e4 times the leakage
    decay): the trapezoidal stage is far outside its damped range
  - Confirmed and extended in `design.md` ("Forward converter: the chatter floor"), from the code
    and a per-step trace: without `dt`, `h_min` = span * 1e-11 (1e-13 s at 10 ms) is four times
    the leakage decay (about 2.3e-14 s) during which `D_rec`'s current reaches zero, so its
    turn-off cannot be located; four forced steps at `h_min` follow, the guard gives up and asks
    for a short step, and the floor clamps that step UP to 1 ns (lines 3780-3793), accepted at
    line 4575. The magnetizing decay through `R_off` is about 2.2e-11 s. At `rtol` 1e-5 and
    1e-7 the same happens at the first turn-off. The floor dates from commit f653b3f1 (a diode
    bridge behind 1 mH of line grinding at `h_min`)
- [x] 6.2 Diagnosis (done 2026-12-05, see the three notes above; the cure is 6.3): find the first step where `D_rec`'s stored state and its
  commutation rule disagree and what the step did there (step size, gate edge seen or stepped
  over, event located or not). Stop rule: that first step explained, or one day of work; then
  record and decide
- [x] 6.3 Done when: at `rtol` 1e-3, 1e-5 and 1e-7 the pinned test passes on the 10 ms run (no
  held-diode warning; V_o, time-weighted over the last 20 %, within 1e-3 relative of the same
  engine's run with `dt` = 1e-7 at the same `rtol`; today's misses 2 % / 101 % / 63 %); the
  limitation bullet is removed
  - Done 2026-12-05: a floor step whose filtered error is above 1 is rejected (at most 64 per
    chatter window, see `design.md` "Cure as landed"). V_o 4.47701 / 4.47681 / 4.47693 V against
    4.47693 V, no warning, in 210 of 210 runs with R (120) or the duty (90) perturbed by 1e-12..1e-9
    (3.0.0: 0 of 90). The
    primary-current proxy (-0.027 A, bound -0.01 A) stays an expected failure
  - 2026-12-09: the switch-off past 64 rejects is saved in the snapshot (a resumed run used to
    re-arm the reject: the phase-shift full bridge split at 0.4 ms took 120 floor rejects after
    the split, the continuous run none; `test_trbdf2_resume_controller.py`). The primary-current
    sample is diagnosed, not cured: Q1's body diode and D_rec alternate ON over three h_min =
    1e-13 s steps after the exactly landed 194.17 us edge (leakage mode 2.3e-14 s); the exact
    engine reads >= 0 (known-limitations row). The reject's cost with `dt` = 1e-7 (199,038 ->
    272,167 rows at rtol 1e-5, +0.4 % at 1e-3, +6 % at 1e-7) is kept: those rejects replace
    forced accepts at the 1e-11 s floor (15,744 -> 12,906) and bring the 300 ps after each
    turn-off from 3.5e-5 to 9.0e-6 A of the same engine at rtol 1e-9; no time average or peak
    moves beyond 1e-7 relative, and the exact engine cannot tell the two apart there (both
    6.8e-4 A from it in that window)
  - 2026-12-10: the primary-current sample reads min 0 A now (no `dt`, `rtol` 1e-3, 10 ms),
    with the fixes of 2.2, 13.3 and the DCM flyback spike (which one moves it is not isolated;
    the spike's floor turn-off location is the likely one); expected-failure mark and
    limitation row removed

## 7. A floating subnet's common-mode voltage after instantaneous current cuts
- Symptom: tutorial 03's unclamped flyback (k = 0.95, `docs/tutorials/03-flyback-isolated.md`,
  24 V input, `dt` = 1e-7) prints a voltage-sanity warning that node `sec_gnd` reached about
  5.4e12 V (state log 2026-12-05 10:47; not in the repository; the exact figure is
  re-measured in 7.1), while the differential output is right (10.4116 V, equal to the limit of
  an explicit clamp: 10.2424 / 10.3709 / 10.4003 / 10.4077 / 10.4103 V at a 100 V ... 10 kV clamp
  on `trbdf2`, state log 10:47). Whether the stored common-mode value is a defect, or the
  documented value of a cut's right-limit row (CHANGELOG [3.0.0], F-Z-15: a restart-rule cut's
  row holds the switch model's i·R_off), is not known: 7.2 decides.
- Today: the tutorial says the run prints the preflight tie warning and warnings about the
  leakage current cut; it does not mention the `sec_gnd` figure; no test pins it.
- [x] 7.1 Pin it: re-measure the `sec_gnd` value and the warnings of the tutorial's run as printed
  - Measured 2026-12-05 on 3.0.0 (macOS, `probes/flyback_sec_gnd_rows.py`), the tutorial's run
    (10 ms, 1000 cuts): the warning reads
    "node sec_gnd reached 5.413e+12 V at t = 0.000874 s". No grid sample holds it: over the
    100 001 stored rows |v(sec_gnd)| <= 0.0451 V and |v(sw_pri)| <= 34.19 V. The value is in the
    event rows only (`with_event_limits`, 103 995 rows): 535 rows above 1e3 V, every one at the
    turn-off instant (phase 0.400000 of the period), magnitudes 2.706e12 V or exactly twice
    that (plus a few of 1.2e3 to 3.7e3 V). On those rows `sec_gnd`, `sec_pos` and `vout` carry
    the same offset and `vout - sec_gnd` is right (0.06 V at start-up to 10.65 V); `sw_pri`
    reads 9.4e8 V (median), the documented i*R_off of a cut's row. With the restart rule off
    there is no such row and no warning; with the user's own 1 MOhm tie or 100 pF to ground
    the grid rows stay below 4e-4 V (event rows not looked at)
  - So 7.2's first question is answered: the value is written by the solve of the cut's
    right-limit row. Not answered here: why (7.2 answers it). A guess that 7.2 found wrong about the tie: the offset is the
    row's round-off current over the 1e-9 S tie (2.706e12 V and its double look like one and
    two units in the last place of a quantity near 1e19). The warning's own text ("an inductor
    whose conduction path opens really does produce an unbounded voltage") is about `sw_pri`,
    not about the node it names
- [x] 7.2 Diagnosis (done 2026-12-05; `design.md`, "Flyback: the common-mode voltage in the cut
  rows"; `probes/flyback_cut_row_common_mode.py`): it is a defect of the cut's right-limit row,
  not the documented i*R_off value, and the guess in 7.1 was wrong about the tie.
  `event_right_limit` (`solver/run_transient.hpp`) pins every capacitor and inductor to its left
  value and solves the rest over a step of 1e-9 * gamma * dt (2.93e-17 s here); Cout's
  companion conductance there is about 1.6e12 S, whose round-off (about 3.6e-4 S) is far above
  anything that holds the secondary's common mode, so that one solve returns noise in it.
  Measured: the same 2.706e12 V with a tie of 1e8 ... 1e4 Ohm, nothing above 1.02 V with 1 kOhm
  (threshold predicted at about 2.8 kOhm) or with 100 pF to ground; 3.383e11 V at `dt` 2e-7,
  1.759e13 V at 5e-8. The voltage-sanity check reads event rows and judges `sec_gnd` as an
  ordinary node. Not established: the exact arithmetic of the value, other floating subnets,
  `trbdf2`'s right limits. Decision: cure the row (7.3)
- [x] 7.3 Cure the row: once per run find the subnets tied to the rest only by conductances too
  weak for the cut's solve; after that solve shift each such subnet by one constant so its tie
  node keeps its value from just before the cut (nothing moves a floating subnet's charge to
  ground in an instant). Done when, on the tutorial's circuit (10 ms, `dt` 1e-7), again with
  the user's own 1 MOhm tie and at `dt` 5e-8: no stored row of `sec_gnd` beyond 1 V and none
  of `sec_pos` / `vout` beyond 12 V; the output stays 10.4116 V within 1e-4 relative; no
  warning names `sec_gnd`; the grid rows, `sw_pri`'s i*R_off row, the cut records, the loss
  summaries and circuits without such subnets are unchanged bit for bit; tutorial 03 drops its
  sentence about the 5.4e12 V
  - Acceptance pinned in `python/tests/test_followup_cut_row_common_mode.py` (row bounds and
    warning as non-strict expected failures; the 10.4116 V output test unmarked)
  - Done 2026-12-05 (`design.md`, "Cure as implemented"): the marks are removed and the tests
    pass (base: 4 fail); tutorial 10 ms: largest `sec_gnd` on any row 0.0451 V (was 5.413e12 V),
    no warning names it; population of 60 runs (Cout perturbed by rel 1e-12..1e-9, auto tie and
    1e8 / 1e6 / 1e4 Ohm): 60/60 pass, 0/60 before. Grid rows, `sw_pri`'s rows, cut records and
    loss summaries bit-identical except the tie's `i_peak` (7.39e-9 -> 3.53e-10 A, it read a
    cut row); 388/388 pwl identity cells identical. The "`sec_pos` <= 12 V" bound above was
    wrong: its own grid rows reach -22.8 V (reflected input while Q1 conducts) and three Dout
    turn-off rows per 2 ms -145 V (residual current through g_off, unchanged); the test asserts
    instead that `sec_pos` carries no offset beyond the common mode's 1 V
- [x] 7.4 Look for the same row defect on the other floating subnets of the benchmark set and on
  `trbdf2`'s right limits (not run)
  - partial (2026-12-05): 13 transformer / isolated benchmark circuits and the closed-loop
    flyback on `pwl` and `trbdf2`: no other floating subnet (no preflight tie), event rows
    unchanged by 7.3 (the large single columns there are cut nodes' i*R_off, e.g. `sw_drain`).
    `trbdf2` on tutorial 03 has the defect on its GRID rows too (`sec_gnd` 1.2e5 V without `dt`,
    3.0e7 V at `dt` 1e-7, 1.3e9 V with a 1 MOhm tie; differentials right; no warning): its
    island correction refuses an island a diode touches. Open: cure on `trbdf2` (a stored-row
    step with `inner` islands, judged on its identity cells); `docs/known-limitations.md` row
  - Done 2026-12-05 (`design.md`, "Cure on trbdf2"): `trbdf2` sets its island correction up
    with `inner` (a diode or switch with both ends in the island is inside it), on every stored
    row, right limits and event rows included. Tutorial 03, 2 ms, largest `sec_gnd` on any row
    (grid and `with_event_limits`): 6.2e10 -> 7.6e-6 V (no `dt`), 3.9e8 -> 1.2e-7 V (`dt` 1e-7),
    1.35e9 -> 2.3e-10 V (1 MOhm tie, `dt` 1e-7). Population of 48 runs (Cout perturbed by rel
    1e-12..1e-9; auto tie, 1e8 / 1e6 / 1e4 Ohm; with and without `dt` 1e-7; `rtol` 1e-3 / 1e-6):
    48/48 within 1 V, 6/48 before. Identity: 379/380 `trbdf2` cells bit-identical (example
    `flyback.yaml`: right-limit rows 1.3e-30 V); buck, three-phase inverter, diode rectifier, RC
    ladder bit-identical; forward converter project (floating secondary) 2e-11 V, same steps.
    With `dt` (and at `rtol` 1e-3) the flyback's step sequence moves at round-off, within the
    base's own spread under 1e-12 perturbations (V_o median of 40 draws 10.409744 -> 10.409741 V
    at `dt` 1e-7). Pinned in `python/tests/test_followup_trbdf2_island_common_mode.py`; the
    known-limitations row is removed. Not covered: islands the rule still refuses (an inductor
    to ground or between two tied islands, a `b_extra_fn`, device losses) keep their row
    (named in a warning, now also when a diode is inside)
  - 2026-12-09 (`fix/trbdf2-open-items-2`): an island tied from a node only its winding brings
    in (the two-tie flyback, `sec_pos`) is no longer refused on `trbdf2`: on its ordinary rows
    such a node follows the island by its own KCL with the winding's dt/(2L(1 - k^2)) as a link
    (`IslandCommonMode::apply(..., dt_f)`; 0 on the held-state diode right limit). Tie-current
    sum 1059 V -> 1.2e-13 V (two ties), 1587 V -> 6.8e-14 V (three); rows more than 1 ns from
    an event within 6.5e-5 V of `dsed` (1.2e-3 V before). Pinned in
    `python/tests/test_followup_cut_row_common_mode.py` and `core/tests/step/test_island_cm.cpp`
  - 2026-12-09 (`fix/trbdf2-open-items-2`, ulp fuzz): the first version read up to 7.4e270 V
    under 2e-16 parameter perturbations (stored rows corrected, probes and committed stages raw).
    Such an island is now corrected at every solve (stage 2 reads stage 1 as solved), and a probe
    whose capacitor noise eps·alpha·2C/h is above the tolerance is retaken longer. 120 draws per
    case: no row or right limit above 30 V, far rows <= 2.3e-4 V off `dsed`; islands without such
    a node bit for bit (61 draws each of a one-tie flyback, a buck, a rectifier). Pinned with the
    draws written out (`test_flyback_trbdf2_several_ties_under_ulp_perturbed_values`)
  - 2026-12-09 (review with perturbed circuits): `integrator='esdirk43'` keeps the stored-row
    correction (every-solve read its first 20 ns row 0.051 V off on every draw; stored-only on
    13 of 122 draws, later rows <= 6.4e-4 V), and an island tied only from winding-only nodes (the
    flyback tied from `sec_pos` alone: 13 of 731 draws diverged) is refused with a note on `trbdf2`
    (`test_flyback_esdirk43_several_ties_keeps_its_rows`, `..._tied_only_from_sec_pos_is_refused`)
  - 2026-12-10 (`fix/trbdf2-open-items-3`): the flyback tied from `sec_pos` alone is corrected, no
    longer refused. The divergence was TR-BDF2's x_g corrected only after stage 2 had read it: its
    winding current, off by dt/(2L)·(1 - w)·alpha, acted as a current source into the winding-only
    node (12 of 801 draws, 1.9e37 V). On such an island (only; `IslandCommonMode::loose_tied`)
    x_g is now corrected right after stage 1: 0 of 801 draws diverge, v(sec_pos) at round-off,
    far rows within 1.6e-5 V of `dsed` (refused before: 4.8e7 V). Corrected early on every
    island, the review's DCM flyback tied from sec_pos and vout read 786 V after a Dout event
    (24 of 61 draws; the base 0): islands with a core tie keep the late x_g, bit for bit. Left:
    single-tie DCM, 2 of 61 draws store a Dout right-limit spike (7.9e4 V for 1.8 ps).
    `esdirk43` keeps stored-row correction (0 of 301 single-tie draws diverge); its 20 ns row
    (8 of 61 two-tie draws, 0.0514 V) is documented: an initial 2e-8 s step over the ~2e-11 s
    leakage-and-tie mode started at t = 0, R(z) ~ 4.5e-3 left, below the state estimate. The DCM
    flyback (R_L = 2 kOhm, D = 0.2, k = 0.99, two ties) that aborted at t = 0 on 3.0.1 runs on this
    line (31 ulp draws; far rows 1.6e-3 V off `dsed`). Pinned:
    `test_flyback_trbdf2_tied_only_from_sec_pos_keeps_its_rows` (refusal test removed)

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
- [x] 8.1 Re-measure on today's main: the refinement count and its cost on the VSI with and (duplicate of 8.3, line 418)
  without the branch's pivot rule (by default the post-edge and landing solves are refined; the
  two stage solves of a probe-sized step are not, `docs/known-limitations.md` "On default
  options: probe-sized rows on the variable-step engine")
- [x] 8.2 Judge the 26 moved cells against the exact engine (closer / farther / equal) (duplicate of 8.3, line 418)
- [ ] 8.3 Done when: the branch is landed with every moved cell listed with before / after and
  its oracle and the cost gate passed, or it is retired with the measurement recorded here and
  the branch deleted

## 9. Release findings still parked as expected failures
Moved from `update-number-changing-release` R2.5.B and R2.5.F. Checked in `python/tests` on
47c20ca4: of R2.5.B, F-4-4, F-5-6, F-5-7, F-6-4 and F-6-5 carry no expected-failure mark (F-5-6
and F-6-2 pass on the exact / `auto` engines); of R2.5.F, F-2-4, F-3-6, F-5-2, F-5-8, F-6-6,
F-6-7, F-X-1 and F-X-4 carry none. Listed below: every release finding of that change that still
carries a mark, and the release-labelled marks found while checking. Done for each: the test
passes with its mark removed, or the owner accepts it and the acceptance is a
`docs/known-limitations.md` row with its numbers (the mark's reason names it).
- [ ] 9.1 F-2-2 (fixed engine): the restart rule's first steps are integrated by a stored-sample
  trapezoid, so a diode's charge closes only to first order in `dt` (snubbed boost at T/400:
  1.26e-3 off, 3.4e-5 at T/40000; was 6e-12). Strict marks in
  `python/tests/test_switch_state_record.py` (snubber across the diode, rectifier charge through
  any device, the line-inductance bridge, the reference bridge at V_th = 0.7, all on `pwl`)
  - diagnosed 2026-12-09: with every charge (and the `∫v/R` reference) read through `res.avg` / the summary, not a sample trapezoid, the rectifier cells (transformer, VCVS), the line-inductance bridge and the reference bridge pass (marks off); left: the snubber at V_th = 0.7 misses −8.0e-4 / −1.0e-5 (100 nF / 1 nF), the turn-on's `capacitor_loop` charge Cs·(V_th − ~0) held only in `reinit_records` (the exact engine misses the same); at V_th = 0 −3.1e-7 / +4.1e-8, unexplained
  - partly fixed 2026-12-09 (stays open): the build showed the record is written by the start-up jump
    check (not the ideal-element path) and listed every switching element at the capacitor's nodes,
    cause = the first (Q1, OFF then). A capacitor-loop record now keeps only the elements that conduct
    after the event, each with the charge KCL puts through it (`ReinitRecord.charges`), and `res.avg` /
    `res.integral` / `time_average(res, "i(X)")` / the summary's `i_avg` add it (a Recorder window keeps the regular part): −8.0e-4 → +9.9e-6
    (100 nF), −1.0e-5 → −2.2e-7 (1 nF); the D1 turn-on energy moves from Q1 to D1. Still above the 1e-9
    bound: one sub-stepped turn-on per 100 nF run (the stored pass drops the held sub-step starts:
    +1.09e-7 C; the in-loop record is right) and ~2e-11 C per turn-on, not explained. The exact engine
    misses the same charge through its own record path (`dsed/builder_adapter.hpp`, no charges yet). V_th = 0, 1 nF: two steps per period with Q1
    and D1 both OFF read 8.5e-11 C more by KCL than i(D1) (45 min, cause not found) Re-measured 2026-12-17: relative errors 2.2e-7 (1 nF) / 9.9e-6 (100 nF) at V_th 0.7, 3.1e-7 / 5.8e-8 at V_th 0, against the bound 1e-9.
- [x] 9.2 F-5-4 (fixed engine): a diode current that jumps at a V_th = 0.7 turn-on is stored
  without its right limit, so the trapezoid of the trace ramps it: bridge charge +4.9e-3 at
  `dt` = 1 µs. Strict mark: `test_diode_state_reconstruction.py::test_bridge_diode_charge_closes_against_the_dc_side[0.7-pwl]`
  - Not an engine defect (2026-12-09): the test now integrates with `res.avg` and passes with the mark removed, −3.4e-12 (the sample trapezoid reads +6.14e-3).
- [x] 9.3 F-5-5 (fixed engine, estimator limit): V_th = 0 commutations fall between samples; the
  sample trapezoid closes the bridge charge to 2.6e-5 (3.9e-7 at dt/10; the waveform is right).
  Strict marks: `test_diode_state_reconstruction.py::...[0.0-pwl]`,
  `test_diode_forward_drop.py::test_bridge_charge_and_power_balance_pwl`
  - Not an engine defect (2026-12-09): both tests now integrate with `res.avg` / `res.integral` and pass with their marks removed: bridge charge −3.4e-12; forward-drop charge −4.8e-13, power balance 2.5e-10.
- [x] 9.4 F-6-2 on the fixed engine: a bridge diode's windowed average from the stored samples
  (0.161315 A over 80–100 ms) disagrees with the loss summary (0.161026 A; `pwl` at dt 1e-7:
  0.161005 A). Strict mark: `test_loss_window.py::test_window_leaves_the_start_up_out[pwl]`
  - Not an engine defect (2026-12-09): `res.avg` and the summary both read 0.1610263 A (exact engine 0.1610306 A); the test compares against `time_average(res, probe)` on pwl and passes with the mark removed.
- [x] 9.5 F-X-3 (exact engine): the output rule's chord bound does not finish the 500-state RC
  ladder `ladder500_rc` (more than 29 min, stopped; 2e-5 s of simulated time); the 100-section
  test in `test_release_findings_f.py` passes. Kept out of the counter freeze by
  `benchmarks/tools/counters.py` `SKIP`; strict mark `test_benchmark_harness.py::test_counter_gate[ladder500_rc]`.
  Done also needs `ladder500_rc` / dsed counted and frozen in `benchmarks/manifests/perf_counters.yaml`
  - Re-measured 2026-12-10: it finishes, in 26–29 s (`pwl` at dt 1e-8: 0.03 s, mid-ladder voltage
    equal to 3e-9 V). The mode build takes about 10 s; a Jacobi SVD for κ₂ is about 5 s of that.
    The output rule takes about 16 s for 1856 samples, at O(states × rows) per sample. The time
    grows faster than n² (n = 100, 200, 300, 400: 0.3, 2, 9, 17 s). A cure needs a cheaper bound
    (a redesign), so this stays open as a performance limitation (`docs/known-limitations.md`);
    the counter cell stays skipped with the new numbers.
  - Accepted (decided 2026-12-10 by the maintainer under the owner's delegation of 2026-12-10): 26-29 s for the 500-section RC ladder on the exact engine, documented in `docs/known-limitations.md` ("On default options: the exact engine on large linear circuits"); the counter cell stays skipped
- [x] 9.6 F-Y-5 (restart rule, branch-form switches, opt-in): the charge of a capacitor island
  over a jump step moves by 1.7205e-17 C of 1.0e-7 C (bound 1e-19 plus the 1e-18 C leak); the
  conductance form holds. Re-measured 2026-12-17: charge moves 1.7205e-17 C against the bound
  1.1e-18. Closed 2026-12-19 as round-off (commit 3a70239c): at R2 = 1 µΩ the solve's backward
  error through R2's 1e6 S stamp leaves up to h·2·eps·G_R2·v_inf = 1.5e-16 C on the island's
  charge (the conductance form reads 2.86e-17 C under 8-ulp fuzz draws), so 1.72e-17 C is inside
  the derived band. The strict xfail is removed;
  `test_restart_jump_conservation.py::test_f_y_5_the_island_keeps_its_charge_under_the_release_defaults`
  passes on both split cells.
- [x] 9.7 F-Y-6 (`mode_selection='auto'`, opt-in): the restart's stage 1 after a jump that also
  turns a diode on is refused (`UnsupportedError` at t = 2.002928932e-6 s, "no conduction state
  of the diodes (Dl) is consistent"); the settle records it. Strict marks in
  `test_restart_jump_conservation.py`. Fixed 2026-12-18: diodes' and switches' g_off enter the
  LCP's iscale (it sat at 1e-12 A with no resistor); dW 9.26949999715e-8 J (closed form 9.2695e-8).
- [ ] 9.8 F-Y-7: the start record of one capacitor loop differs between `pwl` and the exact
  engine (pwl names no device and signs λ = -6e-6 C; exact names `V0` and +6e-6 C). Strict marks
  in `test_engine_conformance.py` Re-measured 2026-12-17: both engines now name ['V0'], sign still differs (pwl -1, exact +1).
- [x] 9.9 F-Y-8 (LANDED 2026-12-19, ee6ccc72: built-in vs external 3.6e-12 of scale; the snapshot test bounds the two samples within 2*dt of the gate fall at 1e-6 of scale with its derivation, 1e-9 elsewhere. History: 2026-12-18: a cure that carried the whole post-solve StatefulHistories state over the probe's restore read 3.6e-12, but moved a grid-shifted snapshot resume to 4.5e-9 of scale at the next edge; reverted. Cause measured: the probe rebuilds a later stage's q_M with the first stage's k0): an external Lauritzen diode and the built-in one differ by 8.86e-9 of scale from
  the first step under the restart rule (1.5e-11 without it): the consistent start is solved
  once for a stateful kind and once for an internal unknown. Strict marks in
  `test_external_device.py` Re-measured 2026-12-17: 8.86e-9 relative against the 1e-9 gate, unchanged.
- [x] 9.10 Marks on non-default configurations (the restart rule off, or the split off with the
  rule on; both reachable by keyword in 3.0). Each is either fixed, or the combination is
  documented as unsupported for that circuit class in `docs/known-limitations.md` and the
  mark's reason names the row; the owner decides which, per item, after reading the numbers:
  F-4-5, restart rule off, at `dt` = 1e-7 the C_oss discharge energy is dissipated by the step
  and booked nowhere (2.92e-5 J against 4.17e-5 J), strict mark
  `test_release_findings_de.py::test_coss_turn_on_energy_on_the_fixed_engine`;
  F-SB-2, restart rule with the split named off, a `switch_fn` edge inside a step goes to the
  nearer grid point (-0.005 h on `vcswitch_resistor`), strict mark on the `restart-alone` cell
  of `test_restart_scoreboard_findings.py::test_a_scheduled_switch_edge_is_placed_at_the_edge`
  (lines 87-99);
  "release group C2, task 3", split off, a gate jump and a continuous 1 ps gate fall inside a
  restart step are not recorded (i_L -> +0.478 A, truth 0; 4.97 J of 5 J booked nowhere), two
  strict marks in `test_release_findings_c2.py` (lines 47-65);
  restart rule off ("trap 9", not release-labelled): the strict marks of the `pwl` cells of
  `test_soft_switching_validation.py` (`KNOWN_LOSS` line 248, line 307, `LLC_KNOWN` line 408,
  `PSFB_KNOWN` line 606) and the `pwl_plain` cells of `test_soft_switching_kpi.py`, and
  `test_first_step_order.py::test_the_fixed_engine_is_second_order_from_every_start` (line 135).
  If the rule-off option itself goes in `remove-2x-legacy-paths`, the rule-off items close with
  it (it is not on that list today)
  - decided 2026-12-10 by the maintainer under the owner's delegation of 2026-12-10: document, not fix. Every finding listed here has a row in `docs/known-limitations.md`, "Non-default configurations: open marks", each re-run 2026-12-10 on this build (all under a minute; the only number not re-measured is C2's 4.97 J of 5 J, marked as recorded here). Left open: the done rule also asks each mark's reason to name its row, and the reasons were not edited (this commit is docs and spec text only)
  - 2026-12-10 (`feat/3.2-finish`): every mark listed above now names its row ("docs/known-limitations.md, 'Non-default configurations: open marks', row '...'") in its reason: `test_release_findings_de.py` (F-4-5), `test_restart_scoreboard_findings.py` (`F_SB_2`), `test_release_findings_c2.py` (both marks, three cells), `test_first_step_order.py`, `test_soft_switching_validation.py` (`KNOWN_LOSS`, the clamp-ring mark, `LLC_KNOWN`, `PSFB_KNOWN`) and `test_soft_switching_kpi.py` (`TRAP9`, the five `pwl_plain` cells). Reason strings only; the marks stay strict. Every clause of the done rule holds: ticked
- [x] 9.11 F-R-6 (harness, not the engine): the output-rule referee's memory peak is 200.9 MB
  against 155.5 MB on the integration build for the same 18 windows. Strict mark
  `test_release_findings_f4.py::test_f_r_1_the_referee_keeps_one_window_not_the_chain`
  - done 2026-12-11 (`feat/3.2-finish`): measured on this branch 178.8 MB against the bound
    8 x 20.8 MB (18 windows, sum 181 MB). Not the chain: tracemalloc marks inside the window loop
    put the peak in the read of the previous window, while the current window's seam copies
    (`pt` / `px` / `py`) and alignment arrays (`ki`, `kc`, `base`, `m`, `d`, `nxt`, `keep`) were
    still alive, about three window sizes. `benchmarks/tools/output_rule_referee.py` drops them
    before that read: peak 149.2 MB, verdict unchanged (ratio 0.9955495667041186 to rel 1e-7, the
    test's pin). The strict mark is removed and the test passes; with the release moved back after
    the read it fails again (178.8 MB)
- [ ] 9.12 Release-labelled marks not indexed in the retired `FINDINGS.md` (found while checking; same
  done rule): "release finding F5 (c)" (`test_exact_settle_decisions.py`: the exact engine turns
  D6 off at D2's turn-on, 1.35 µs before its own turn-off); "open (group F, item 6)"
  (`test_release_findings_f3.py`: whether a 0.1 ns parasitic RC is projected or resolved depends
  on the run length); the bridge whose conductance and branch forms differ by 1.86e-4 V at
  23.7 ms under the default split, pinned by two non-strict marks in `test_branch_form_switch.py`
  ("RELEASE_OPEN_DEFECTS (a)", line 318, and `_BRIDGE_SPLIT` on the `bridge` cell of
  `test_branch_form_reproduces_the_conductance_form`, lines 105-115); and two strict marks whose
  reason names a finding recorded as closed, each re-labelled or fixed:
  `test_switch_state_record.py::test_reference_bridge_charge_and_source_kcl[0.0-pwl]` (reason
  F-2-3; the retired `FINDINGS.md` listed F-2-3 as closed) and the `rl_load-dsed` cell of
  `test_restart_scoreboard_findings.py::test_a_collapsed_transient_at_a_turn_off_is_recorded`
  (lines 117-134; exact engine at its default options; reason F-SB-3, while CHANGELOG.md
  "Exact engine: every event projection is recorded, rule on or off (F-R-3, F-SB-3)" says the
  projection is now recorded)
  - 2026-12-16 (Python line): the `[0.0-pwl]` cell of `test_reference_bridge_charge_and_source_kcl` carries no mark any more (passes, `--runxfail` not needed); the `rl_load-dsed` mark is re-labelled to this task (the case still fails without it: left -0.3138 V, right -3.1e-6 V at 10.0999 ms, no record)
  - 2026-12-18 (commit a0fc886a): three of these marks had wrong targets and are removed. The two
    bridge marks of `test_branch_form_switch.py` (`_BRIDGE_SPLIT` and "RELEASE_OPEN_DEFECTS (a)"):
    the forms differ by 1.861e-4 V while each is 1.1503e-2 V from `dt` = 1e-7, so the test now
    asserts gap <= 0.1 x each form's error and error <= 2e-2 V (control: R_on 10 % off fails).
    The `rl_load-dsed` cell: -3.1e-6 V is the OFF closed form R·v_in/(1/g_off + R) (rel 1.7e-11),
    the moved 4.9e-17 J below dsed's record threshold by design; it is now
    `test_restart_scoreboard_findings.py::test_a_sub_step_transient_at_a_dsed_turn_off_lands_on_its_closed_form`.
    Still open: the two `test_the_overlap_of_d2_and_d6_is_kept` cells ("F5 (c)") and
    `test_parasitic_cut_does_not_depend_on_t_end` ("group F, item 6") fail with the mark off, so
    each needs a C++ fix or the owner's acceptance row
- [x] 9.13 A default-configuration mark with no finding id: under the event split (on by
  default with the restart rule) a current that a diode stops (1 A in 1 µH into 100 V + 1 kΩ,
  stopped at 2.4 ns) books a false 0.605 µJ record; the samples are right. Non-strict mark on
  the `True` cell of `test_release_findings_a.py::test_a_resistor_decay_a_diode_stops_is_not_a_jump`
  (line 682); `docs/known-limitations.md` line 343; on the state log's 3.0.1 queue. Diagnosis
  first (cause unknown beyond the mark's reason, "the split's stage 1 misses the stop"); stop
  rule: the stage that books the record identified on the pinned case
  - diagnosed 2026-12-09: one `cut_set` record at t = 0, dW = 6.05e-7 J = ½·L·(1.1 A)², only when the split ends the first piece exactly at the stop (dt = 1e-7; not 1e-8, 1e-9); the start-up jump check believes the inductor voltage only if the current stopped in stage 1 (read, not yet confirmed with a build)
  - fixed 2026-12-09: a build experiment showed the first piece is not a located diode turn-off but the
    split's ramp-end cut (the probe of the uncut step reads the current come to rest and cuts there); that
    piece's stage 1 ends at +0.0148 A, so the check took the resistor's drop out of the bound and the decay
    became a jump. A piece that ends at its own inductor's rest (|i| within the stop tolerance) now counts as
    stopped: no record (was 6.05e-7 J); the mark is off; the decay-into-a-resistor controls still record

- [x] 9.14 F-R-5 (harness, not the engine; no test mark, lost when the release change's
  `FINDINGS.md` was retired, restored 2026-12-10 after review): the next-defaults rehearsal's
  reference + truth phase of `thermal/long_run_drift_buck.yaml` (0.1 s at `dt` = 1e-6;
  `differential_runner.reference`, then the `exact_truth` solver) took 2763 s (46 min) at a
  3.27 GB peak, measured alone on cbdce080 (`next_defaults_rehearsal run --circuits
  thermal/long_run_drift_buck.yaml` under `/usr/bin/time -l`; its 28 cells agree), so the batch
  rule (30 min / 3 GB) excludes it. Done when the phase fits the batch rule or the circuit is
  documented as measured alone

## 10. Docs not re-read under 3.0, and two re-read results nobody explained
- [ ] 10.1 Enumerate, then re-run, the figures `update-number-changing-release` task 4.5 left
  out: "about 15 figures that need a compiler, a project script or wall time" (4.5 does not list
  them by name) and the pages scanned by grep only (troubleshooting, loss-thermal, mmc, probes,
  helpers, fast-block, domains, errors, result-reference, yaml-chain; yaml-chain's simulation
  block was corrected in 47c20ca4, its numbers not re-run). Done when: each figure is listed here
  with its 3.0.0 value, same or corrected, and its oracle where it moved
  - Done 2026-12-16 on the 3.1.0 build (`build/python`, `pulsim.__file__` printed), 10 pages, about 60
    stated figures/behaviours re-run (every `python` block of mmc.md, fast-block's example and script,
    probes, errors, domains, result-reference, yaml-chain, helpers, loss-thermal's IPM script):
    - Same: IPM thermal_comparison (-1.0, +7.8 / +20.0 C at 4 / 5 kW, ~500 W headroom, runaway at
      rho >= 1); shared-heatsink and TIM formulas (76 C, 85 C, 0.2 K/W); buck D = 0.25 reads 6.24 V
      with the split off (yaml-chain), 6.00 V on; 512-unknown row-0 rule (flips at 255 -> 256 caps in
      an RC ladder: unknowns + caps = 512 -> 514); error-class bases; probe identities (bit for bit);
      domain tags; RunStats fields; yaml `simulation:` warnings; unknown-block KeyError; the
      long-simulation suite (3.2 s default, ~2.5 s per 1e7-step pwl run).
    - Corrected in the doc: fast-block (wall 90 -> 50 ms; FFI 1 -> 0.2 us; at 2 ms v_out still rings
      11.6-13.8 V, the 15 ms script settles at 11.997 V); domains (a current source drives OUT of its
      first node: the example read -15 C, not +15); helpers (notebooks: 89 / 50 import pulsim / 35
      `CircuitBuilder` / 0 v0 idioms, not "29 on the v0 API"; script 54 lines, not 25/30; tour has 7
      steps); mmc (L3 has no `t_dead`/`t_min`; the three-phase example's `v_c0 = 800` is refused with
      `start_from_dc_op=True`, now 1500 = Vdc; 3.1.0 outputs printed); solvers speedup table (Euler
      ~65 ms, DOPRI5 ~1.25 ms = ~52x, Radau ~3.3 ms = ~20x; steps 49,999 / 56 / 18 unchanged);
      performance-tuning (long suite ~19 s, was 13 s; event split +15 % wall, same rows, was "+7..10 %
      per step"); README (path-aware Monte Carlo speedup 2.5-3.7x, was ~3.4x).
    - Contradicted by the build, doc left as is: `docs/mmc.md` L2 "step-size requirement" note (about
      line 172): it says a coarse dt makes the output drift toward the L1 ideal. Measured, 10 ms,
      v_C(end) L2 - L1 = -3.6 / -4.1 / -4.4 / -7.2 / -17.9 / -35.7 V at dt = 1e-7 / 1e-6 / 2e-6 /
      4e-6 / 1e-5 / 2e-5: the gap grows with dt instead of closing. Needs a decision: defect of
      `simulate_mmc_arm_equivalent` at dt > t_dead, or the note is wrong.
  - Remains (not done, so the task stays open): (a) the "about 15 figures" are still not named by 4.5,
    so the list above is what this pass found, not a proof of completeness; (b) not re-run:
    solvers.md's 2026-12-11 cost table and `+15 to +26 % wall time` (need the openspec probe
    scripts and a quiet machine), `benchmark_compile_time` and any figure that needs a C++ build
    (README benchmarks target, c-block / control-graph `cc` lines), troubleshooting's `mkdocs
    build --strict`, `numba`'s "~80 MB of LLVM", `control-graph.md` line 640 "2188 ns/step" (the
    old Python path is gone: the compiled graph reads 198 ns/step, matches 204) and "~4000 Python
    calls / 1 ms", helpers' "within +-1 % of pre-migration baselines" (baselines not in the tree),
    the 50 notebooks' stored outputs; (c) the mmc contradiction above.
- [ ] 10.2 Tutorial 08's finite-difference table (`docs/tutorials/08-design-optimisation.md` §4):
  the `trbdf2` row now reads -5.9e-2, -2.9e-3, +9.8e-4, -1.2e-4, +3.0e-3 (relative steps 1e-6 ...
  1e-2); the page used to give "-1.1e-4 ... +2.9e-3" for the whole row. Reported to read the same
  under the 2.x keywords (not recorded in the tree: re-measure). Done when: the -5.9e-2 at the
  smallest step is explained by a measurement (step sequence change, closure, or a defect) and the
  page says which
  - Measured 2026-12-11 (`probes/fd_trbdf2_ulp_floor.py`, which prints every number here).
    - The row reproduces: −5.86e-2, −2.88e-3, +9.81e-4, −1.18e-4, +3.01e-3.
    - It is not a step-sequence change. At these defaults the L ± d runs have the same rows
      (1183/1183 at the three small steps), and only the diode turn-off instants move, in
      proportion to d (1.09e-5·T per 1e-6).
    - v(L+d) − v(L−d) at 40 T departs from the slope fitted at the 1e-3 step by +2.53e-8,
      −9.52e-9 and +4.05e-8 V at the 1e-6, 1e-5 and 1e-4 steps. That departure is not
      proportional to d. (An earlier text quoted −2.1e-8 V at the 1e-6 step; the probe never
      printed that.)
    - One ulp of L moves v_C(40 T) by: Re-measured 2026-12-17: per ulp of L at 40 T trbdf2 up to 1.0e-7 V, at rtol 1e-8 up to 9.1e-8; pwl 4.3e-13 to 2.4e-12.

      | engine | per ulp of L, k = 1..8 |
      |---|---|
      | `trbdf2` defaults | up to 7.4e-8 V (2.0e-9 V at 20 T, before the DCM turn-offs; a smooth end value moves 2.4e-17 V per ulp) |
      | `trbdf2` rtol 1e-8 | still up to 3.3e-8 V |
      | pwl, dt 1e-7 | 4.3e-13 … 2.4e-12 V |

    - Nothing moves it. Tightening the Newton tolerances to 1e-13 or turning the restart rule
      off changes no bit. rtol 1e-8 changes the step sequence from row 4 on and reads +0.62 at
      the 1e-6 step.
  - **Not a round-off floor** (review of 2026-12-11). It does not shrink with rtol, and it is
    about 3e4× pwl's, so it is a solution-noise floor of `trbdf2` whose source inside the engine
    is not located. The "Done when" asks for that cause, so the task stays open. Next: bisect
    the first row where the L and L + 1 ulp runs differ beyond 1e-15 relative, and name the
    operation there.
  - Tutorial 08 §4 says "a noise floor of the variable-step engine whose source is not yet
    located", and keeps its practical advice (use a derivative-free optimiser). Open (C++)
- [ ] 10.3 `python/pulsim/AI_GUIDE.md` §6.2: the `trbdf2` ripple reads 16.7 mV pp without `dt`
  (was 15.4 mV) and 16.8 mV with `dt`; analytic 16.0 mV. Done when: the move from 15.4 to
  16.7 mV is traced by a measurement to the change that moved it (a default, one of the two
  always-on `trbdf2` accuracy repairs, or another merge). The second half is done (2026-12-05,
  3.0.0, `probes/buck_ripple_window.py`): the 0.8 mV above the analytic value is start-up ringing still inside the 8-10 ms
  window, not the engines: the fixed-step run reads 16.763 mV over 8-10 ms, 15.966 mV over
  28-30 ms and 15.967 mV inside single periods (unchanged at `dt` = 2.5e-8); `trbdf2` reads
  16.696 mV, 15.900 mV and 15.79 mV (8 rows per period miss the extremes, interpolated or not).
  The guide says so and no longer recommends `np.interp` for ripple Re-measured 2026-12-17: trbdf2 16.696 mV (8-10 ms) / 15.900 mV (28-30 ms); pwl 16.763 / 15.966 mV.

## 11. The release change's `FINDINGS.md` is stale, and one finding id names two findings
- State: `openspec/changes/update-number-changing-release/FINDINGS.md` is generated by
  `openspec/changes/update-number-changing-release/probes/findings_index.py` from a full pytest
  JUnit file (`pytest19.xml`, run 19, 2026-11-29: 23 open / 58 closed). Since then: F-X-7 and
  F-5-6 lost their marks, and several marks above (9.12, 9.13) are not indexed. Both files move
  when the release change is archived, so the owner does not archive it until 11.1 is done.
- [x] 11.1 Before `update-number-changing-release` is archived: retire `FINDINGS.md` and
  `probes/findings_index.py` (replace `FINDINGS.md` by a pointer to groups 9 and 12 here, delete
  the generator), and point every reference to them in this change at groups 9 and 12. Done
  when: every finding id in the expected-failure reasons of `python/tests` and in the doctest
  `xfail` markers under `docs/` appears in exactly one current list (groups 9 and 12 of this
  change), and the release change can be archived with no stale index
- [x] 11.2 One id names two findings: in `FINDINGS.md` (lines 55-61) and the doctest marker of
  `docs/tutorials/11-electrothermal-plecs-buck.md` (line 170) it is the closed-loop junction
  temperature of group 12; in `python/tests/test_release_findings_f.py`
  (`test_fx8_seven_bridges_a_non_decaying_fast_mode_does_not_cut_to_its_time_constant` and the
  comment at line 205) and CHANGELOG [3.0.0] "The rule's cost no longer follows the last bit" it
  is the exact engine's output-rule cost on branch-form bridges, recorded as fixed. Done when:
  one of the two is renamed (in the tests and docs that name it; the released CHANGELOG entry is
  not rewritten, a later entry says which name now means what), so each id names one finding
- Done 2026-12-10 (11.1, 11.2): `FINDINGS.md` is now a pointer to groups 9 and 12 and
  `probes/findings_index.py` is deleted (no test read either). Checked by an AST scan of every
  `xfail` mark in `python/tests` (reasons given inline, through a module constant, or through
  `benchmarks/tools/counters.py` `SKIP`) and of every `doctest: xfail` marker under `docs/`
  (none left since 12.3): the ids are F-2-2 (9.1), F-X-3 (9.5), F-Y-5 (9.6), F-Y-6 (9.7),
  F-Y-7 (9.8), F-Y-8 (9.9), F-4-5 and F-SB-2 (9.10), F-R-6 (9.11), F-SB-3 and "F5 (c)" (9.12),
  each in exactly one item; the unnumbered labels ("release group C2, task 3", "trap 9",
  "group F, item 6", "RELEASE_OPEN_DEFECTS (a)", `_BRIDGE_SPLIT`) are each in one item of 9.10
  or 9.12. Since then the F-Y-5 mark (9.6, 2026-12-19), the two bridge marks
  ("RELEASE_OPEN_DEFECTS (a)", `_BRIDGE_SPLIT`) and the `rl_load-dsed` F-SB-3 cell (9.12,
  2026-12-18) are removed. The junction-temperature finding (group 12) is renamed F-X-9; F-X-8 keeps its use in
  the tests, the C++ comments and CHANGELOG [3.0.0] (the output-rule cost); CHANGELOG
  [Unreleased] says so. The release change still needs its own archive decision (11.1 only
  removes the stale index)

## 12. Closed-loop junction temperature first order in `dt` under the restart rule
- Symptom: tutorial 11's PLECS-XML buck (20 kHz, closed-loop junction temperature,
  `engine='pwl'`, `dt` = 1e-6), mean junction temperature over the last 1 ms: 71.014 / 71.075 /
  71.116 / 71.131 °C at `dt` 1e-6 / 5e-7 / 2e-7 / 1e-7 under the restart rule (first order in
  `dt`), against a `dt` -> 0 limit of about 71.145 °C (restart rule off: 71.182 °C at 1e-6,
  71.149 °C at 1e-7; averaged model 71.205 °C). The booked energies agree with the 1e-7 run to
  5e-4 and the event currents to 1e-6 (as recorded; where the error enters is not established).
- Release finding F-X-9 (named F-X-8 in the retired `FINDINGS.md`, renamed by 11.2).
- Today (2026-12-05, before 12.3): `FINDINGS.md` lines 55-61 ("none parked" there); the doctest `xfail` marker at
  `docs/tutorials/11-electrothermal-plecs-buck.md` line 170, run by
  `python/tests/test_doc_snippets.py`. Not in `docs/known-limitations.md` or the release notes.
- [x] 12.1 Re-measure the four values on today's main (rule on and off)
  - Measured 2026-12-05 on 3.0.0 (macOS, `probes/tj_first_order.py`), `dt` 1e-6 / 5e-7 / 2e-7 /
    1e-7: rule on 71.0137 / 71.0752 / 71.1163 / 71.1306 C; rule off 71.1820 / 71.1636 /
    71.1527 / 71.1490 C. Same as recorded.
  - New in this measurement: the booked Q1 heat hardly moves (rule on 30.6900 / 30.6963 /
    30.7006 / 30.7022 W; rule off 30.7616 / 30.7455 / 30.7358 / 30.7326 W), and the chain is
    1.00 K/W. The junction rise minus heat * R_th is 0.324 / 0.379 / 0.416 / 0.428 K under the
    rule and 0.420 / 0.418 / 0.417 / 0.416 K without it. So under the rule about 0.1 K (0.1 W
    worth) of the booked heat does not show in the junction at `dt` = 1e-6, and the shortfall
    shrinks with `dt`; the booked energies are not what loses the order. Why (a guess, not
    checked: an event's energy injected as a power over a restart sub-step shorter than the
    step it was sized for) is 12.2's question
- [x] 12.2 Diagnosis (done 2026-12-05; `design.md`, "Junction temperature: first order under the
  restart rule"; `probes/tj_restart_heat_balance.py`): the booked energies are right; part of
  the conduction heat is not delivered to the thermal network. The fixed engine injects each
  step's heat as a constant power over the next step and relies on the trapezoidal carry (half
  now, half next step); the three restart steps after an edge drop the half owed by the step
  before the edge and the next normal step repeats half of the last restart step's power. Net
  per edge: h/2 * (power of the last restart step - power of the step before the edge).
  Measured network-minus-booked heat -0.1144 / -0.0609 / -0.0253 / -0.0128 W at `dt` 1e-6 /
  5e-7 / 2e-7 / 1e-7, predicted by that rule within 1.5 %; switching-only runs balance to
  7e-9 J; with the rule off there is no loss rate. Decision: cure it (12.3), in the loss
  tracker only
- [x] 12.3 Cure, loss tracker only: on a restart step inject 2/3 * (owed energy / h + half the
  carried power) instead of the plain power, so the delivered energy is exact however restart
  and normal steps are chained (not run yet: the design's "put back" figures add the missing
  heat as a steady current). Done when: a new energy-balance test (the network intake, i.e. the
  thermal capacitors' energy change plus the integral of the R1 current, against the booked
  energy minus `heat_pending`) holds within 1e-6 of the booked energy for conduction only,
  switching only and both, at `dt` 1e-6 and 2e-7; the mean junction temperature at `dt` = 1e-6 is within 0.01 K of
  71.1456 C (today 0.132 K under it); the doctest marker of tutorial 11 is removed and its
  check passes; runs with the rule off, runs without loss tables and `trbdf2` are unchanged
  bit for bit; every fixed-step loss-table result that moves is listed in the CHANGELOG with
  this cause. Second-order convergence is not required: with the heat put back the remaining
  gap (0.0019 / 0.0009 / 0.0002 K) still shrinks at first order
  - Acceptance pinned in `python/tests/test_followup_restart_heat_delivery.py` (full circuit at
    `dt` 1e-6 and 2e-7, strict expected failures; the rule-off balance unmarked)
  - Done 2026-12-05 (design "Cure as implemented"): the tracker keeps the carried power for
    the fixed engine (`left_`), a restart stage injects (P(2h - a) + S(h - a)) / (3h - 2a)
    (a = the step's trapezoidal first piece, 0 unless the step was split at an event inside
    it; a = 0 is the formula above), plus three lines of plumbing in `run_transient.hpp`
    (the stage flag, the commit kind, the split's trapezoidal length). The pinned marks are
    removed: full circuit, network minus booked +1.0e-8 / +4.6e-10 relative at `dt` 1e-6 /
    2e-7; Tj 71.1480 / 71.1467 / 71.1459 / 71.1456 C at 1e-6 / 5e-7 / 2e-7 / 1e-7 (0.0024 K
    from 71.1456 at 1e-6). `test_heat_delivery_by_kind_and_network`: conduction only,
    switching only, both (Foster), Q1 + D1 on one node and on a shared heatsink, at 1e-6 and
    2e-7, rule on and off, all within 1e-6 (worst 1.4e-8). Tutorial 11's doctest marker is
    removed and `test_doc_snippets.py` passes. Unchanged bit for bit on 17 compared cells
    (rule off: chopper, VSI, diode rig, tutorial 11; no loss ports, rule on: chopper, VSI,
    diode rig, two YAML rectifiers; trbdf2 with and without loss ports: chopper, VSI, diode
    rig, tutorial 11); the gate's full identity sweeps (pwl 388 / trbdf2 380 cells) were not
    run. CHANGELOG `[Unreleased]` lists what moves
- [x] 12.4 Not looked at: Foster chains, a shared heatsink node, several devices on one node.
  Add one balance case for each to the test of 12.3
  - Done 2026-12-05 in `test_heat_delivery_by_kind_and_network` (`("both", True, None)`
    Foster; `"node"` Q1 and D1 into one junction; `"heatsink"` each its own junction stage on
    one heatsink node), on a DCM load so D1's natural turn-off splits steps. Before the cure
    those read -3.7e-3 / -3.4e-4 / -3.5e-4 relative at `dt` = 1e-6

## 13. Other defects known at the tag
Each is recorded in the release notes, `docs/known-limitations.md` or the state log's 3.0.1
queue. Items sourced only to the state log are re-measured first; no cause is stated.
- [x] 13.1 A fast relaxation on a piece too short for its mode (fixed engine): the row at the end
  of the short piece can be up to 2.6 V off the exact engine, and 16 of 191 step sizes from 0.5
  to 10 ns still store up to 24.66 V on that row (24 V input). Recorded: `docs/release-3.0-notes.md`
  lines 387-391, `docs/known-limitations.md` line 91. Done when: no step size of that sweep
  stores a row above 24.0 V plus the bound derived in the fix, and the "Still open" text is
  removed; or the owner accepts it in the known-limitations row
  - diagnosed 2026-12-09: still 16 of 191 step sizes above the bound, max 24.656 V, worst row 2.638 V off at dt = 1 ns; every piece-end row matches a one-mode model to 2.4e-5 V: SDIRK's overshoot for z in (−3.036, −2.414), the backward-Euler re-take's lag below it, times the mode's ~22.7 V amplitude
  - tried 2026-12-09 (fix/pwl-open-items-2), not landed: for z < −(1 + √2) a per-state fit of one mode on a slow quadratic, from the two stages and the backward-Euler re-take, moves the piece-end row to e^z instead of R(z) (0 of 191 step sizes above the bound, those rows within 1.4e-5 V of the closed form, the ll06 buck 4.28e-2 → 1.46e-3 against the exact truth). It moves x by a combination of four solves, which keeps the resistive KCL but not the capacitor currents the commit books through C/(γh): the rows broke KCL by up to 17 mA (rectifier) in `test_recorder_device_readings.py` (24 cases). Next: book the storage currents with the same combination, or solve the row with the corrected storage pinned. Also seen by the review: following steps ring more (doubler at 1 ns: next row 20.5 mV off against 1.2 mV), and a two-mode piece can pass the one-mode check
  - fixed 2026-12-09 (fix/pwl-open-items-3): for z < −(1 + √2) the piece-end row moves along the difference of its two second stages (SDIRK's and the backward-Euler re-take, both solves at the row's instant) by the one-mode factor (e^z − R)/(R − R_b), and each capacitor's history is set so the commit books the same combination of the two solves' currents (KCL on those rows 2.8e-9..2.6e-7 A, as untouched rows). Gate: both solves in one diode mode, and the per-state one-mode fit's misfit energy below 1 % of its fit energy (about a tenth in norm; a two-mode piece is left alone). Cost: minimum of 40 runs 1.3 / 0.3 / 3.5 ms on buck_dcm / voltage_doubler / ll06_buck_vcswitch, against 1.4 / 0.3 / 3.5 ms before (noise). Review 2026-12-10: the step's integrals did not follow the moved row (∫v_L − L·Δi 4.6e-10 V·s per period on a DCM buck at 3 ns); now the lines' quadrature start is the same combination of the two solves' quadratures (5.4e-15 V·s, as uncorrected), `test_a_corrected_row_keeps_the_inductor_volt_second_balance`. 0 of 191 step sizes above 24.0 V (max 24.0000 V), those rows within 2.4e-5 V of the closed form (2.78 V before); the 24 recorder tests pass unchanged; ll06 4.28e-2 → 1.46e-3 against the exact truth. Off with sensitivities on (no recorded derivative; applying it made the recurrence refuse the next step, a DCM buck's sensitivities then failed; documented in `step/sensitivity.hpp`), Newton devices, stateful histories and circuits with a shifted island anywhere. Pinned by `test_restart_stiff_piece_monotone.py::test_the_short_piece_end_row_takes_the_exact_decay_of_its_mode`. Goldens `diode_bridge_rectifier` and `voltage_doubler` regenerated
- [ ] 13.2 Two diodes turning on at one instant from a node held only by leakage (fixed engine):
  located within one step, not within 1e-8 s (on a single-phase bridge at `dt` = 1 µs the first
  diode is recorded 9.05e-8 s early and the second up to 4.4e-7 s late; every single-diode
  commutation within 4.3e-9 s). Recorded: `docs/release-3.0-notes.md` lines 399-405,
  `python/tests/test_recorders.py::test_event_rows_against_the_bridge_truth` (bounded by one
  step there), state log 3.0.1 queue ("pwl v(dn) on a leakage-held node 20 % off", not in the
  repository: re-measure). Diagnosis first; done when both diodes are located within 1e-8 s on
  that bridge and the one-step bound in the test is tightened, or the owner accepts it
  - diagnosed 2026-12-09: first event 9.05e-8 s early on every draw, second +3.95e-7 s late (nominal); v(dn) is set by leakage only and pwl's rows break KCL there by 3.6e-12 to 1.3e-10 A from dt = 4 to 0.1 µs (∝ 1/dt: round-off on the 2.75e5 A trapezoidal capacitor history), so D4 appears to cross early Re-measured 2026-12-17: pair located 9.05e-8 s early against the target 1e-8.
- [x] 13.3 `trbdf2`, a gated switch that closes a loop of unequal capacitors stores the jump as a
  row (C1 = 1 µF at 10 V, C2 = 3 µF at 2 V: row 1 reads i(S) = -5.79e6 A), and so does a diode
  turn-on within about 1e-14 s of any gate edge. Recorded: `docs/release-3.0-notes.md` lines
  432-439, `docs/known-limitations.md` line 781, state log 3.0.1 queue ("trbdf2 gated_change
  loop-only + gated capacitor-loop restart row"). Done when: the jump is recorded in
  `res.reinit_records` with no stored row of that size, and the limitation is removed
  - 2026-12-10: re-measured, the case reads -5.79e5 A at t = 0 (not -5.79e6) and -8.4e3 A
    at 1 us; the entry is now a `capacitor_loop` record at the edge (charges filled, so
    `res.avg` / `res.integral` count it), |i(S)| <= 1e-3 A, 4 V after; a diode turn-on 0 to
    2e-14 s before an unrelated gate edge (-1.2e5 A) is recorded the same way.
    `python/tests/test_trbdf2_gated_capacitor_loop.py`
- [ ] 13.4 Items on the state log's 3.0.1 queue (line 2342, 2026-12-05; not in the repository,
  each re-measured on today's main before it is planned, then fixed or dropped with the
  measurement recorded here): a CCCS-fed diode refused under `mode_selection='lcp'` / `'auto'`;
  a singular floating-capacitor island that drops the gate-edge row (state log: 1305 V against
  4025 V, re-measure); a once-per-run flag for the diode-entry lookup (state log: +0.49 %);
  the `pwl` default path's +0.12 to +0.15 % from integration batch 98; the "measured
  extrapolation test (one back-substitution on the eps factor)"
  - diagnosed 2026-12-09: the floating island still drops the gate-edge row in an approximate reproducer (`res.minmax("v(sw)")` 720 / 1187 V against 3926 V without the island, one right-limit fallback; not the documented circuit); the CCCS-fed refusal did not reproduce on two circuits; the two cost items not measured; the extrapolation test is a planned feature, not a defect
  - checked 2026-12-09 (fix/pwl-open-items-3) against the leakage-cut row fix: not the same defect. On the approximate reproducer (`diag_2026-12-09/d7_island.py`, island with the reversed D2) the gate-edge row is still dropped (one fallback, before and after): the cut there is 10 µH into 1 kΩ (τ = 10 ns, not faster than the row's step), and the row's first ε solve fails (the solve throws before any pass) on the island of `Ci` with its two diodes to ground and 1 GΩ ties, where the leakage-cut row held the currents and solved Re-measured 2026-12-17: floating island v(sw) peak 719.7 / 1186.5 V against 3925 V without the island (oracle ~3.93 A x 1 kOhm).
- [x] 13.6 Review 2026-12-10 of fix/pwl-open-items-3, recorded, not fixed: `engine='dsed'` books a
  `cut_set` energy of 1.04e-3 J per edge on a transformer turn-off with a resistive secondary
  (k = 0.95, 200 µH, 2.6 A), where ½·(1 − k²)·L_p·i² is 6.6e-5 J and pwl books 6.8e-5 J
  (re-measured 2026-12-10). Also open from the same review: the fixed engine's cut row after a
  leakage cut that turns on no plain diode, or that the collapse's jump does not resolve
  (four-winding push-pull), still reads `v = i·R_off` (`docs/known-limitations.md`)
  - Split (decided 2026-12-10 by the maintainer under the owner's delegation of 2026-12-10): this task is the exact-engine half, done by 4840dfa5 (the cut-set record's dW includes the mutual terms, and a multi-round event is one record), verified 2026-12-10: `test_dsed_coupled_cut_energy.py` passes (3 tests) on this build. The fixed-engine half (the cut row after a leakage cut, four-winding push-pull) moved to 13.11
- [x] 13.7 Bridge rectifier, window charge off C·Δv on ulp draws (fixed engine, 2026-12-10): a
  restart step with a diode on in stage 1 only (off -> on -> off) fed the recorder its two ends,
  whose trapezoid is not the step's quadrature (2.79e-11 C on a kept backward-Euler stage 2).
  A diode stage 1 turned on at its round-off (its ON signal within held_tolerance's ON band)
  is now booked in the sides' state over the step's lines: every per-step window without a
  located event within 84·u·C·|v| on 25 draws
  (`test_release_findings_b2.py::test_rectifier_every_step_window_charge_is_c_dv`).
- [ ] 13.8 Open, documented (`docs/known-limitations.md`): the same bridge's D4 turns on at a
  node the 1 MΩ tie holds only to the solve's round-off (3.6e-6 V steps of v(dn)); 16 to 19
  commutations for the bridge's 14. Cure needs a turn-on threshold tied to the solve's forward
  error at that node, or the island's common mode set on every row. Re-measured 2026-12-17 (nominal values only, ulp draws not run): 14 flips, equal to the truth's 14.
- [ ] 13.9 Open: a diode that really conducts in stage 1 only keeps the ends' trapezoid (split
  off, the bridge's turn-on steps: 5.6e-7 C off C·Δv; KCL holds). A cure keeps stage 1's real
  mask in the lines and checks the Python loss views (`losses.py`, `quadrature_overlay`) against
  the on/off pair it then shows. Also open: the nominal bridge's turn-off step at 5.981 ms reads
  1.39e-15 C off (crossing taken unmoved, `restart_crossings_unmoved`), the base's too. Re-measured 2026-12-17: 5.604e-7 C off C*dv with split off; 1.39e-15 C against 6.7e-16 by default.
- [x] 13.5 The floating-subnet tie's voltage bound: 1e-2 in use against a derived 6.2e-3 (state
  log line 2418; not in the repository: re-measure and locate the bound in the code first).
  Done when: the bound in the code is the derived one, or the 1e-2 is justified in a comment
  with its derivation
  - 2026-12-18: located at `test_recorders.py:435` (an event tie of D1 + D4 on the bridge's
    leakage-held dn, not a common-mode tie); measured 3.03e-5 / 5.55e-4 / -3.04e-6 V; the 1e-2
    is now commented as 1.6x the derived one-step bound 6.2e-3 (18x the measured worst).
- [x] 13.10 Restart rule cost on Newton circuits: on `engine='pwl'`, the MOSFET Level-1 probe
  circuit (`openspec/changes/update-linear-time-assembly/probes/golden_baseline.py::mos_l1`,
  `dt` = 1e-7, 5e-4 s) takes 44,203 Newton solves / 120,739 iterations and 75.9 ms with the
  default restart rule against 5,000 / 13,054 and 5.1 ms with `discontinuity_restart=False`
  (400 restart steps, about 98 solves each; measured on 3.1.0, 2026-12-10). Re-measured
  2026-12-10 on the 3.2 line (extension 3c7b86c0), twice: 44,203 / 120,739, 75.3 and 75.1 ms,
  400 restart steps, against 5,000 / 13,054, 5.2 and 5.1 ms (the counters identical to 3.1.0's).
  Done when: the cause is diagnosed and the restart steps cost a small multiple of an ordinary
  step, or the cost is documented in `docs/known-limitations.md` with the workaround
  Diagnosed 2026-12-11 (Newton solves counted per phase, temporary instrumentation):
  | circuit (pwl, dt 1e-7) | restart steps | solves rule on / off | per restart step |
  |---|---|---|---|
  | `mos_l1`, 5e-4 s | 400 | 44,203 / 5,000 | 98: 16.75 pieces (gate-ramp sub-steps at the cap) × (stage 1 + consistent-start probe 3.9 + stage 2 and its re-takes) + 0.5 edge-mode |
  | `shockley_buck`, 1e-3 s | 600 | 12,083 / 10,000 | 3.5: stage 1, probe 2, stage 2, locator 0.5 |
  | PWL-diode `buck`, 2e-3 s | 1,259 | no Newton; 107 restart factorizations, 4.0 / 2.7 ms | |
  | linear RC, 2e-4 s | 5 | no Newton; 6 restart factorizations | |
  No Newton retries, dt-retry ladders or failed solves (iterations per solve at most 7).
  The mos_l1 cost was the gate-ramp sub-stepping (`substep_run` at the cap, by design: the
  gate creates a fast mode inside the ramp, DECISIONS "Newton ramp") and, in it, the
  consistent-start probe of every piece after the first: 26,200 solves (59 %), and on 6300 of
  6300 such pieces it found nothing (no jump, move or kink). Fixed: those pieces skip the probe
  (a piece cut at a located crossing inside them still probes). 44,203 -> 19,003 solves,
  120,739 -> 55,240 iterations, 75.9 -> 33 ms; waveforms bit-identical on mos_l1 and
  shockley_buck, on the 52 pwl golden and 339 reference digests, and on 4,059 `simulate`
  results of 109 restart / split / event / device test files. The remaining ~35 solves per restart
  step are the pieces' two stages: documented in `docs/known-limitations.md` with the
  workarounds (`discontinuity_restart=False`, `max_dt_halvings` < 6). Pinned:
  `test_restart_newton_gate_ramp.py::test_inner_ramp_pieces_skip_the_consistent_start_probe`
- [ ] 13.11 (split from 13.6, 2026-12-10) The fixed engine's cut row after a leakage cut that
  turns on no plain diode, or that the collapse's jump does not resolve (four-winding push-pull),
  still reads `v = i·R_off` (`docs/known-limitations.md`). Open
  - 2026-12-16 (wave below, item 2): the no-commutation half done; the push-pull half open.
- [ ] 13.12 Re-run notebooks 17 and 20-27 once on the integrated 3.2 build (C++ line merged):
  their stored outputs were produced on `feat/3.2-finish` with the 3.1.0 extension, before the
  C++ line. Notebooks 26 and 27 now run the fixed step at 0.2 µs (no current cut; 27 fixed vs
  TR-BDF2 `vout_mean_tail` 5.4732 V vs 5.4729 V). Done when each runs clean on that build and
  its stored stderr holds no warning and no local kernel path. Open
- [x] 13.13 (2026-12-11) The fixed engine's edge split stores an inner event's right-limit row
  with a voltage spike on a node joined only by inductors (`pri_pos`, between the leakage
  inductance and the transformer). Reproducer: `probes/psfb_right_limit_spike.py`. It runs the
  PSFB of `examples/phase_shift_full_bridge.yaml` to 401 µs at dt 20 ns, in two cases.
  - **Bare (the YAML alone).** At 390.4805 µs the body diodes D_HS_A and D_LS_B turn off at zero
    current while HS_A and LS_B stay on (mask idx 4 and 7 only). The right-limit row moves
    i(L_leak) from −1.99e-7 A to **+**6.25e-2 A and reads v(pri_pos) = 2.4e12 V. (An earlier
    text gave −6.25e-2 A: a sign error.) The same event at 320.18 µs reads +2.9e-4 A and
    1.6e10 V, and at 370.48 µs it reads −8.4e-7 A and 1.5e8 V. So the spike does not need a
    current jump.
  - **Snubbed (the shipped script: 100 Ω / 1 nF across the secondary).** At 400.4843 µs the
    right-limit row keeps every inductor current: i(L_leak) goes −2.07242e-6 → −2.07229e-6 A.
    Only v(pri_pos) jumps, 97 V → 3.1e10 V. `simulate()` warns on it.
  - The stored samples are continuous in both cases (max |v(pri_pos)| 100.1 V bare, 108.3 V
    snubbed).
  - Why the engine and not the circuit (review of 2026-12-11; I did not re-run these):
    - the circuit is well-posed at that instant (HS_A and LS_B on, D1 and D4 on, RC across the
      secondary);
    - there is no warning with `enable_substep_state_correction=False` (max 171 V), and none
      with the split on at dt 10 ns or 5 ns on the snubbed case;
    - `engine='exact'` is clean.
  - No KPI is affected. V_out over the last 30 % of 1 ms reads 15.62723 / 15.62756 / 15.62730 V
    at dt 20 / 10 / 5 ns, and 15.62706 V on the exact engine.
  - A smaller circuit (full bridge into L, R or L‖R, no transformer) did not reproduce it.
  - The warning's advice ("add a snubber") does not apply: the shipped script has one.
  - Cause (measured 2026-12-11): the right-limit row's inductor-set test. A set joined only by
    inductors is "held" (its currents unpinned, its voltage from the derivative of its KCL) when
    its currents meet KCL to 1e-6 of the set's own largest current. At these zero-current
    turn-offs the set at pri_pos carries about 2e-7 to 2e-6 A and its currents meet KCL to 2.8e-10 to
    2.2e-8 A (relative 1e-4 to 0.1), so it failed the test. Both currents were then pinned:
    fixing the node's KCL twice left v(pri_pos) to a pin mismatch over ε (3.1e10 V; the bare
    case's 6.25e-2 A came from the same pins). Fixed: the test is relative to the larger of
    the set's current and the circuit's largest inductor current (0.14 to 1.7 A here). The
    four rows now read v(pri_pos) = 97.4 V (the inductive divider), and every current keeps its
    left value. The probe prints no row above 1 kV. The 52 pwl golden and 339 reference
    digests are unchanged, and the 41 right-limit test files pass. Pinned:
    `test_restart_right_limit.py::test_a_zero_current_set_between_inductors_keeps_its_voltage`.
  - Follow-up (review 2026-12-11i, `probes/right_limit_choke_far_away.py`): reading the
    circuit's largest inductor current let a far-away choke widen every set's band. 1 V ->
    20 kOhm -> L1 (50 uA) -> n, S (g_off 1e-6 S) n -> gnd opening at 50.5 us, L2 (0 A) n ->
    1 kOhm -> gnd: the right limit is v(n) = 50 uA / 1e-6 S = 50 V; beside an unconnected
    100 V / 2 kA choke the row read 0.261 V (the 5e-5 A mismatch under 1e-6 x 2 kA counted
    as balanced). Now a set is held when its currents meet KCL to 1e-6 of its own, or when
    no OFF switch / diode with g_off > 0 touches it (pri_pos: nothing to pin a mismatch
    through, its voltage is only the derivative's); a set a g_off touches keeps i/g_off.
    With that alone the choke case read 47.3 V (the previous push's value): the probe's jump
    floor g_leak*(1 + v_max) read the 100 V rail, so the 6.2e-13 J cut was not recorded and
    the row came from an epsilon step 6 % of the 1 ns L*g_off mode long. The floor is now
    each switch / diode's g_off times the largest node voltage of its galvanic island
    (nodes joined by any branch, not through ground), summed: never above the old bound,
    equal to it on a circuit that is one island. Narrower readings failed: g_off times the
    voltage across each device left a DCM buck's 1.5e-8 A leakage flux above the floor
    (three reinit records, test_permeance_magnetic restart case), and the largest voltage
    at the device's own terminals missed the 1100 V of a freewheeling inductor's resistor
    node (a false record, test_a_resistor_decay_a_diode_stops_is_not_a_jump[split]): 50.0 V
    with and without the choke (the choke run's stored trajectory now records the cut as
    the alone run does: i1 at t+2dt 4.52675e-5 A against 4.52623e-5). PSFB rows unchanged
    (max 100.1 V bare, 153.1 V snubbed). The 153.1 V row is leg B's 0 -> 100 V edge at
    321.49 us, not a zero-current turn-off: a dt = 0.1 ns run reads 152.5 V 0.1 ns after it,
    decaying (right). Loss booking reads these rows: `device_loss_summary` and the thermal
    trace go through `with_inner_events`. The 22 golden_baseline digests (`compare`) and the
    52 pwl / pwl_legacy goldens are unchanged. Pinned:
    `test_a_set_cut_into_g_off_reads_its_own_leak_whatever_flows_elsewhere` (both cases).
  - Follow-up 2 (review 2026-12-11p, H1, `work/e6_rl_kcl.py`): bb952035's "no row for an
    unleaking set that misses KCL" used a floor of 1e-9 x the circuit's largest inductor
    current, so beside the 2 kA choke a 1 uA mismatch passed and the held row read I(L1) 1e-6,
    I(L2) 1e-12 A, V(n) 1.7e7 V (1.9 uA: 3.2e7 V). Now the floor is 1e-9 of the set's own
    largest current, and such a set's currents are shared by flux conservation instead of
    dropped: one flux step per unleaking set, (A L^-1 A^T) Phi = -Sigma, each member moved by
    (Phi_a - Phi_b)/L in the row's own copy of the histories (rl_hist); coupled members or an
    unsolved system: no row. Rows: 0.5 uA each, V(n) 5.2500e-3 V (closed form (V(a)+V(m))/2 =
    5250 i; branch form 5.2487e-3, its O(eps)). The 113 pwl references: states, right-limit
    counts and right-limit values (md5) bit-identical to 730c3d10. res.avg / rms / loss energies
    at an event with no row: unchanged by the row (they read the restart rule's quadrature
    starts, `quadrature_limits_view`): avg I(L2) over [50, 100] us 4.710215722e-05 with and
    without the row, closed form 4.709977324e-05 (pwl dt 1e-9: 4.709977419e-05). Pinned:
    `test_a_set_no_conductance_touches_shares_its_flux_in_the_row` (8 decades of i, alone /
    beside the choke, both forms; KCL as a property); fuzz 0..60 green on all four.

  Done when the right-limit row at a zero-current diode turn-off keeps every inductor current
  to round-off and every node voltage within the circuit's range, in both cases of the probe,
  and the shipped script prints no voltage warning. Open (C++)
- [x] 13.14 (2026-12-11) `compute_dc_op` on a PWL diode bridge whose source is exactly 0 V at
  `t_eval` reports "the PWL diode states never settled" (16 rounds). Reproducer
  `probes/dc_bridge_zero_volt_tie.py`: a single-phase bridge, ideal diodes (V_th = 0), a sine
  source at 0 V at t = 0; fails with the DC side grounded through 1 kΩ and floating alike;
  solves at V_th = 1e-3 (all off, x = 0) and at t_eval = 1 ms. The rounds, replayed with each
  diode as its g_on / g_off conductance: the state is x = 0 exactly in every mask, so every
  diode has v = 0 and i = 0; the round rule turns an OFF diode ON at v >= V_th (0 >= 0) and
  keeps an ON one only while i > 0 (0 > 0 is false), so all four flip together, all-off ->
  all-on -> all-off, a period-2 cycle. Both masks are consistent operating points (x = 0);
  the rule's asymmetry at the tie v = V_th, i = 0 is what never settles. Done when the
  0 V bridge returns x = 0 (either mask) and a test pins it. Open (C++)
  - Done 2026-12-11: the DC round loop keeps a diode at its tie (it flips only when its
    crossing signal is strictly past the threshold: `update_from_state(x, noise = 0)`), in
    `pwl/dc_operating_point.hpp` only; the transient decisions are unchanged. The bridge
    returns x = 0, grounded and floating
    (`test_dc_operating_point.py::test_diode_bridge_at_zero_volts_settles`).
- [x] 13.15 (2026-12-11) `engine='trbdf2'` on a circuit with no reactive state has no error
  signal, and `device_loss_summary` then reports a switching energy 21 % high at defaults.
  Reproducer `probes/trbdf2_stateless_gate_ramp.py`: 24 V, 10 Ω, a Level-1 IGBT on a 0→15 V
  gate pulse with 1 µs ramps, 200 µs. TR-BDF2 takes 1007 samples for rtol 1e-5 (default) and
  for rtol 1e-9 / atol 1e-12 alike (identical results); `output_rtol` is the exact engine's
  output rule and is refused on trbdf2 (UnsupportedError), so it cannot help. References
  (pwl dt 1 ns, and trbdf2 capped at dt 1 ns, agree): turn-on energy 10.777 µJ, turn-off
  10.777 µJ, whole run 187.543 µJ, peak p(Q) 14.40 W (= V²/4R). At trbdf2 defaults the
  sample trapezoid reads 12.000 / 10.382 / 188.371 µJ (+11.3 % / −3.7 % / +0.4 %; first
  recorded as 11.278 µJ, +4.6 %: that sum stopped at the last row before 3 µs, 2.8 µs) and
  `device_loss_summary` (t_from/t_to windows) reads 13.021 / 11.855 / 190.865 µJ
  (+20.8 % / +10.0 % / +1.8 %), peak 12.40 W. The summary is a user-visible wrong number at
  defaults, worse than the samples it is built from.
  - Wider than "no reactive state" (third-lot review, 2026-12-11, its `work/loss_ref.py`): the
    defect is a commutation at an algebraic (capacitance-free) switch node, whatever other
    state the circuit has. A 48 V buck (Level-1 MOSFET high side with a 5 Ω / 1 nF gate RC,
    Shockley freewheel, 47 µH, 20 µF ‖ 2.5 Ω, no capacitance at the switch node) at trbdf2
    defaults, `device_loss_summary` per edge against pwl at 0.1 ns: turn-off @94 µs
    0.9836 vs 1.1440 µJ (−14.0 %), turn-on @90 µs +4.4 %, turn-off @74 µs −11.2 %, last five
    periods +0.1 %. With Cgd 100 pF and Cds 200 pF added: ≤ 0.2 %. At `rtol` 1e-6 on the
    capacitance-free buck: −0.75 % worst edge. A tighter `rtol` does not help the leg of
    13.16 (+103 % / +21 % at 1e-6, +4.0 % / +17.5 % at 1e-8). Known-limitations row added
    2026-12-11 ("switching energies at a capacitance-free switch node").
  - Fix proposed in `update-trbdf2-commutation-resolution` (a stage-point interpolation test;
    its design.md has the controller as read, four circuits, emulated designs and costs).
  Done when, at trbdf2 defaults, the stateless circuit reports its switching energies within
  1 % and the capacitance-free buck within 2 % per edge (0.5 % over its last five periods),
  with tests (that change's tasks 2.2 and 2.3). Open (C++)
  - Diagnosis (2026-12-11, `probes/trbdf2_loss_summary_quadrature.py`). Where the number comes
    from: for `igbt_level1` / `mosfet_level1` the summary is Python post-processing
    (`losses.py`, the static-Newton-kinds branch). It reads v across the device from the stored
    states and i from the kernel's device law at each stored state
    (`_pulsim.static_device_readings`) and at each step's start state (right limits). It
    integrates each step as the exact integral of the product of the two per-step lines
    (`_result_views.pl_integral_product`: h·(2a_v·a_i + a_v·c_i + c_v·a_i + 2c_v·c_i)/6), which
    exceeds the trapezoid of the sampled products by −h·Δv·Δi/6 per step. No kernel accumulator
    and no stage points are involved. Recomputed on the run's samples, that rule gives the
    summary to the last digit (13.0205 / 11.8551 µJ).
  - Per step across the turn-on ramp (µJ; reference = pwl dt 1 ns, p interpolated at the step
    ends): 0.062→0.262 µs (v 24→7.53 V, i 0→1.647 A): trapezoid 1.240, summary 2.144,
    reference 0.695; 0.262→0.462 µs (7.53→1.61 V, 1.647→2.239 A): 1.601 / 1.718 / 0.924; the
    held steps after it agree (0.7217). Turn-off: 51.6→51.8 µs (1.61→22.59 V, 2.239→0.141 A):
    0.681 / 2.147 / 1.338; 51.8→52.0 µs: 0.319 / 0.326 / 0.057. The whole commutation falls
    inside one or two 0.2 µs steps of a 1 µs ramp.
  - Separating the causes (summary / trapezoid against the reference, turn-on and turn-off): at
    defaults +20.8 % / +11.3 % and +10.0 % / −3.7 %; with the step capped at ramp/20 (dt 50 ns)
    +1.5 % / −0.2 % and +1.9 % / +0.2 %; at ramp/100 +0.08 % / −0.00 %. So both: the coarse
    step is the large part, and the summary's rule adds h·|Δv·Δi|/6 on every step where v and i
    move in opposite directions (a resistive commutation), still +1.5–1.9 % at ramp/20.
  - Recommendation: fix the step first (13.16 shows that alone is +278 % on a real leg, where the
    rule adds nothing). Keep the line-product rule: it went in for the i² of a DCM diode's
    down-ramp (`pl_integral_product` docstring: +16 % with the trapezoid), and on a resistive
    commutation neither rule is exact on a step that holds the whole transition. Re-measure
    the rule's +1.5–1.9 % once the step resolves the ramp.
  - Done 2026-12-11 (`update-trbdf2-commutation-resolution`, `interp_tol` default 1e-3): at
    trbdf2 defaults the stateless circuit reads +0.02 % / +0.04 % (turn-on / turn-off), the
    capacitance-free buck +1.00 % worst of its 20 edges and −0.01 % over the last five
    periods (`test_trbdf2_commutation_resolution.py::test_stateless_gate_ramp`,
    `::test_buck_capacitance_free_switch_node`). The summary's line-product rule, re-measured
    at that grid: within 0.04 % of the reference on the ramp, kept. Known-limitations section
    removed.
- [x] 13.16 (2026-12-11) `device_loss_summary` at `trbdf2` defaults on circuits with reactive
  state (`probes/loss_summary_realistic.py`; refined = pwl and trbdf2 both at a tenth of the
  usual dt, which agree). (a) The double pulse with a Lauritzen body diode: DUT turn-on
  134.98 vs 134.94 µJ, turn-off 158.53 vs 158.47 µJ, whole run 295.24 vs 295.15 µJ (+0.03 %);
  freewheel diode within 0.14 %. (b) The `mos_l1` chopper (edges at 190 / 195 µs; refined pwl
  and trbdf2 at dt 1 ns agree to 0.01 µJ; pwl at 10 ns is itself 2–16 % off): M1 turn-on
  69.70 vs 69.26 µJ (+0.6 %), turn-off 1.182 vs 1.181 µJ (+0.1 %), whole run 1098.4 vs
  1093.4 µJ (+0.5 %). (c) An IGBT half-bridge leg (Level-1 IGBTs, PWL diodes, 5 A into
  1 mH, 100 ns gate ramps): Q1 turn-on 57.13 vs 15.13 µJ (+278 %), turn-off 20.63 vs
  15.92 µJ (+30 %), whole run 1624.2 vs 1387.6 µJ (+17 %); Q2, D1, D2 within 0.2 % on their
  turn-off and whole-run windows; their turn-on windows hold a few nJ (D2 −8.9 %, Q2 −1.7 %). On (c) the sample trapezoid reads the same as the summary (57.12 / 20.63 /
  1624.07 µJ: the load current holds across a step, so Δi·Δv ≈ 0): the error is the step
  alone. With the step capped at ramp/20 (5 ns) it is still +8.6 % on and +16 % off
  (16.43 / 18.51 µJ). TR-BDF2 at defaults takes 1114 rows over 4 periods; the error estimate
  sees only the inductor current, which is continuous through the commutation, and the
  Level-1 IGBT has no capacitance, so nothing bounds the step on the gate ramp. Done when a
  Level-1 switch without capacitance on a gate ramp reports its switching energies within
  2 % at `trbdf2` defaults (a step bound on the ramps of the sources that drive a gate, or
  an error signal from the device), with a test on (c). Implementation and acceptance numbers:
  `update-trbdf2-commutation-resolution` (task 2.1). Open (C++)
  - Done 2026-12-11 (`update-trbdf2-commutation-resolution`): leg (c) worst of Q1's 11 edges
    +0.18 %, whole run +0.02 % (`::test_igbt_leg_switching_energies`); `mos_l1` +0.12 / +0.12 /
    +0.09 % (`::test_mos_l1_not_worse_than_before`).
- [x] 13.17 (2026-12-11, pre-existing; found by the third-lot review, its `work/cmp_buck.py`)
  The kernel control graph of `bind_pi_to_switch` is not the same loop when its
  `step_observer` is passed natively and when it is called from a Python wrapper
  (`lambda t, x: loop.step_observer(t, x)`). On the `run_buck_closed_loop.py` plant, the
  native observer ticks the PI 2000 times and the wrapped one 2001: the wrapper adds a tick
  at t = t_end. The duty values differ by up to 1.1e-4 from the first tick on. The
  `bind_pi_to_switch` docstring implies the two forms are interchangeable. Not measured
  here; the numbers are the review's. Done when both forms give the same tick count and
  bit-identical duty on that plant, or the docstring states the difference with its cause,
  with a test either way. Open (C++ / control)
  Done 2026-12-11: cause measured: simulate() ticks a loop graph it sees from the kernel
  queue in the run's mode (default 'state': a tick at tau reads x(tau)); inside a lambda
  the graph is invisible to it and ticked itself in the label time it was built with
  (x(tau - dt), and the call labelled t_end served too): 200 vs 201 ticks over 2 ms, duty
  1.145e-4 apart from tick 1 (horizon and solver dt set by hand fixed the count only).
  BlockChain::observe_fixed_step now uses label time only while a run drives the graph
  from its queue; a self-ticking graph runs in state time. Native vs wrapped: 200 / 200
  ticks, duty bit-identical (new test). Tests that pinned the self-ticking label count
  (5 -> 4 calls over 4T in test_control_graph_pwl_queue, 301 -> 300 in
  test_control_loop_truth) now pin the state-time count. docs/control-graph.md corrected
  (it said the default was label time).
  Follow-up (review 2026-12-11p, H3 / M3, `work/e11_ticks.py`): dropping label time for every
  self-ticking graph moved the divergence to control_tick='label' (native label, wrapped state:
  duty 1.94e-4 apart) and changed a graph the user ticks by hand (51 calls over 0..50 us: 6
  ticks on 3.1.0, 5 after). Now a label-time graph that a run does not drive from its queue
  takes THAT run's control_tick (`blockchain::RunTickScope`, set by run_transient from
  SimulationOptions::control_tick_state, which simulate() fills): 'state' -> state time,
  'label' -> label time up to the run's t_end. Outside any run it keeps its own time (3.1.0).
  pwl, 200 us buck: native / wrapped 20 / 20 ticks, duty bit-identical under both modes;
  by hand 6 ticks at 0..50 us as on 3.1.0; trbdf2 (wrapped with controller_period) 20 / 20
  identical in both modes, as on 3.1.0. The CHANGELOG entry is under Changed (a wrapped loop's
  numbers move against 3.1.0 under the default). Pinned:
  `test_closed_loop_helper.py::test_a_wrapped_observer_ticks_as_the_native_one[state|label]`,
  `::test_a_graph_ticked_by_hand_keeps_its_label_time`; fuzz 0..60 green on all three.
- [x] 13.18 Closed as already cured: every boost turn-off keeps its right-limit row (0 probe retries, rel ≤ 8.4e-6 against the closed form); guarded by `test_13_18_boost_turn_off_keeps_its_right_limit`. Was: (review 2026-12-10, `trbdf2` probe retake): a probe that ends only as a fixed
  point at its own magnitudes (or fails) is retaken 100x longer and committed by backward Euler;
  the short probe's state is dropped, so the right-limit row at that edge is lost (a 5 kV boost's
  2 MV clamp spike at `tol_newton_dx=1e-13`: the node columns 0.59 of range off pwl).
  Reactive design to evaluate: commit the short probe and roll back to retake longer only if
  the step after it collapses toward h_min. Done when: ll13's 34 ulp draws and its 4913-draw grid
  still run, the megavolt bucks keep their 3.1.0 errors against pwl at every tolerance, and the
  edge's right-limit row is stored or its absence is justified per circuit.
- [x] 13.19 Not a defect: rows up to 4.35e8 V are the resolved R_off turn-off mode, on the drain only, within 2τ of the edge and below its closed-form peak; the bar is replaced by `test_13_19_ll13_rows_above_1e8_are_the_fast_mode`. Was: (review 2026-12-11, accepted as documented): `trbdf2` stores rows of ll13's
  sub-picosecond turn-off mode (40 A into `roff` = 1e7 Ohm, 3e8 to 4e8 V) whenever the first
  femtosecond edge probe converges on it. Draws with rows above 1e8 V, 25 ulp draws of `C_clamp`
  (3.1.0 / c7150555): ll13 at the defaults 13 / 18; with a 3 MV source at `rtol=1e-6` 8 (largest
  3.84e8 V) / 15 (3.57e8 V); ll13_pwm0 (gate PWM phase 0) at `tol_newton_dx=1e-13` 0 / 2 (4.2e8 V).
  The pwm0 rows come from the line search skipped under the dx cap (f9244667): at the longest
  probe (span·1e-6) Newton ends in a round-off cycle that the stagnation windows decline, so the
  run steps through the mode. Tried, not committed: (a) an exactly repeated ||dx|| over 8
  iterations counted as stagnated: the nominal pwm0 run cured, 2 of 25 draws left (the other ends
  its cycle with only 4 repeats); (b) the line search kept inside probe solves: pwm0 0 of 25, the
  3 MV variant 22 of 25 (15 before). Circuits and scripts: `review_2026-12-11b/cir/ll13_*.yaml`,
  `.scratch/r11/gridbig.py` in the C++ worktree. Done when: no draw stores a row above 3.1.0's
  largest on these three cases without fewer runs completing.
- [x] 13.20 (closed 2026-12-17 wave 30 for pulse-source ramps, 991b2a1b: esdirk43 tests its c = 1/2 stage on steps inside a
  pulse source's ramp; leg +544.5 % -> +0.19 %, whole +26.8 % -> +0.02 %; a commutation driven by anything else is still
  outside the test on esdirk43, known-limitations) Was open (2026-12-11): the stage-point interpolation test of
  `update-trbdf2-commutation-resolution` is TR-BDF2-only (it reads the trapezoidal stage;
  ESDIRK43 has none), so on `integrator='esdirk43'` a capacitance-free switch node is still
  crossed in one or two steps: the IGBT leg's worst Q1 edge +545 %, whole run +27 %
  (`test_trbdf2_commutation_resolution.py::test_esdirk43_is_exempt` pins that the test is
  off there). Known-limitations section added. A fix would test ESDIRK43's own stage values
  against the step's dense output. Open (C++) Re-measured 2026-12-17: worst Q1 edge +544.5 %, whole run +26.8 %.
  Re-measured after waves 26-29 (8d27fc7e): the same, +544.5 % / +26.84 % (per edge +444 / +34 / +542 %
  ...), not cured. Cause measured: the 100 ns turn-on ramp (300-400 ns) is crossed by ONE accepted step,
  321 -> 400 ns, v(sw) 0 -> 398 V inside it (TR-BDF2: 69 rows in that edge window, esdirk43: 14);
  rtol 1e-6 gives the same rows (+444.2 %), so the embedded estimate carries no signal for the
  capacitance-free node; a dt = 1e-9 cap gives +0.8 % / +1.9 % / whole +0.14 %. The loss reading
  is not the cause (the IGBT is nonlinear: line on the rows, no interval mean).
- [x] 13.21 (2026-12-11) `test_lcp_bridges_on_trbdf2[bridge1_vf07]` and
  `test_lcp_bridge_turn_ons_are_decided_once...[bridge1_vf07]` failed on every Linux and
  Windows CI job (mask_cycles 1, cached_sites 2). Measured on the Mac with ulp draws of C
  (`probes/bridge_vf07_lcp_ulp_grid.py`; before the fix C·(1 + 3·2.2e-16) failed for every
  R draw): at t = 0.1251176 s, 1.6e-5 s after the D1/D4 pair turned off at the peak, the OFF
  D1 read v − V_on = +3.5e-6 V at the step start (the floating p/n island's common mode,
  set by g_off: D1 and D4 split (v_a − v_C)/2 exactly in theory, 2.5e-5 V apart in the
  probe) and −0.117 V at its end, against a noise bound of 3.8e-4 V. The crossing test read
  that as a crossing within the conditioning floor (1.45e-8 s < 2e-8 s), the 'lcp' site was
  quiet (bits kept, as the decision itself holds a reading inside pn_bound), and the retake
  at the same t re-read the same signals 3 times: the guard gave up. Neither outcome
  changes the physics (the diode stays OFF either way; end value 93.83805551 against
  93.83805569 V nominal, the run's step path only). Fix: under 'lcp', a start on the
  forbidden side within its noise bound that ends the step on the allowed side is not a
  crossing. The default settle is unchanged (bit for bit). Fuzz seeds 0..60, one per
  session: both tests pass on every `BRIDGES` family (before: 11 of seeds 0..40 failed).
  `test_ideal_loop_release.py::test_trbdf2_lcp_and_loop_release_diagnostics` (all four
  cases, 55-58 of 61 fuzz seeds) asserts `mode_selection='auto'` equals 'legacy' bit for
  bit on two separately built circuits: with the fuzz plugin each builder draws its own
  ulps, so it cannot pass by construction; with the same ulps for every builder
  (`.scratch/plug/fuzzsame.py`, rng reseeded per builder) it passes on 61 of 61. No change.
- [ ] 13.22 Open (2026-12-11, pre-existing, found with 13.21): (a) the DEFAULT settle on
  `trbdf2` gives up its chatter guard at every pair turn-on of the V_f = 0.7 floating bridge
  (19-20 `n_chatter_breaks` per 0.2 s run on every draw of the probe's grid): the Illinois
  landing stops 0.0029 V short of the pair's crossing because one diode of the series pair
  reads +6.7e-4 V (beyond the 3.5e-4 V bound) through the g_off common mode. On some draws
  (3 of 51 in the probe, `test_lcp_bridges_on_trbdf2_commutate_as_the_default` 34 of 61
  fuzz seeds, unchanged by 13.21) that leads to a double turn-on (0110 for 3e-12 s, 0000,
  0110 again 3.5e-6 s later), so the 'lcp' sequence no longer equals the default's. The
  nominal run also warns "held diode(s) ... from t = 0.0051 s" on both selections.
  (b) `test_ideal_loop_release.py` clamp case: a `capacitor_loop` reinit record appears on
  6-9 of 61 fuzz seeds (`test_lcp_takes_the_same_modes...[clamp]` on pwl,
  `test_trbdf2_closed_form_and_pwl_parity[clamp]`), also with identical ulps per builder:
  the ideal diode across the capacitor turns on at v_C = 0, decided at round-off. Done when
  the default lands the pair's crossing (no chatter break on the probe's grid) and the
  clamp's turn-on records nothing on 61 of 61 seeds, or each is justified. Open (C++)
  - (a) double turn-on done 2026-12-11 (`fix/loop-charges-all-engines`). Measured on the
    failing draws (esdirk43, seed 4): the Illinois search located D1's OWN zero, 1.6e-6 s before
    the pair's crossing, and the ESDIRK43 landing there (dt 1.2e-6 s) read the island's g_off
    common mode 0.019 V off (D1 +2.9e-3 V, D4 -1.6e-2 V). The landing's own round-off bound held
    D1; the next step re-read it against its own, 250x smaller bound (4.1e-4 V) as a held diode
    at t, its cascade flipped nothing (D1 alone cannot conduct), and the chatter guard gave up
    and decided both ON from the step's end (2e-4 s later): ON, OFF 2e-9 s later, ON again
    5e-6 s after that. 'lcp' was never the side that changed. Now a held diode the landing at
    that t held inside its bound, that the cascade does not flip, and whose series partner turns
    forward inside the step (their sum, free of the common mode, reverse past the step's bound;
    the partner's far side past the landing's bound) is ruled out once, and the partner's
    crossing is located. `test_lcp_bridges_on_trbdf2_commutate_as_the_default[esdirk43-
    bridge1_vf07]` 12 of 31 fuzz seeds failing -> 0 of 61; all 16 bridge parametrizations of
    test_mode_trbdf2.py 0 of 61 each (one per session); the probe's grid: esdirk43 18 of 51
    draws differ -> 0; new `test_default_bridge_pair_turns_on_once` (4 failing draws, both
    integrators). Not moved: the reviewer's near-threshold bridge (1.4004 .. 1.6 V, turn-on
    counts per ulp draw identical), the 109 trbdf2 benchmark runs bit for bit, counters,
    goldens. Left: the 19-20 chatter breaks per run on the TR-BDF2 grid are crossings located
    within 7.7e-9 s of t that no probe resolves (both pair diodes inside the bound); the guard's
    end-of-step decision there gives the right mask (sequences equal on every draw).
  - Light-load reach (review 2026-12-11p H2; the "0.4 mV" above was wrong: the missed
    recharges reach 9.9 mV of overdrive). 100 V / 50 Hz bridge onto 1 mF, 0.1 s, against dsed
    (10 recharges): R <= 1e4 takes all 10, v_C within 0.011 mV at every mid-hold instant.
    Measured mechanism of one miss class: a series pair forward past its noise bound at a step's
    start (+3.6 / +4.0 mV), past the peak at the step's end, was located at its turn-back and
    never turned on. Now turned on at the step's start when a second OFF diode is forward past
    its bound too (default settle only; 'lcp' keeps its bits on the probe and cycled its mask
    with the rule). One forward diode alone is the island's common mode just after a pair's
    turn-off (+2 mV .. +0.23 V): taken, it stayed ON alone 0.8 ms and the next recharge came
    34 us late and 1 mV short (esdirk43, R = 1e4, 3 of 61 draws), so it keeps the old handling.
    R = 1e5 recharge windows: trbdf2 5 -> 7, esdirk43 5 -> 8; over 61 ulp draws 5..7 -> 6..7 and
    5..6 -> 6..8. Left (docs/known-limitations.md, with the table): each pair diode is decided
    on its share of the overdrive plus the island's common-mode error against its own
    7.5e-4 V bound, so a few mV of overdrive turns on one diode or neither; `dt` = 1e-5 makes it
    worse (5 / 2 / 1 / 1 at R = 1e5 / 3e5 / 1e6 / 1e7). No counter: the engine never reads the
    pair as one. `pwl` at dt 1e-6 takes 10 of 10 at every R. The 109 trbdf2 benchmark digests and
    the reviewer's 114-row sweep unchanged. Tests:
    `test_trbdf2_bridge_light_load.py` (xfail strict=False for the limitation).

  2026-12-12 (review 2026-12-11u M2, diagnosis capped at an hour): the limit is not set
  by R or by the droop alone. Same droop, different C (dsed 10 everywhere, nominal draw,
  trbdf2 / esdirk43): 9.9 mV: 0.1 mF 7 / 9, 1 mF 7 / 8, 10 mF 5 / 5; 20 mV: 0.1 and 1 mF
  10 / 10, 10 mF 9 / 6; 40 mV: all 10. Raising g_off at 10 mF / 9.9 mV (1e-9 -> 1e-7 S)
  gives 8 / 8, at 1 mF / 9.9 mV it gives 6 / 6, so the island's common-mode error over
  g_off does not explain it alone. Not cured; the doc table is now by C and droop (61-draw
  spreads for the new rows) and the xfail set has the two 10 mF cases. Open (C++)
- [x] 13.24 (2026-12-11, review M2) The `trbdf2` interpolation test rejected steps on nodes a
  source fixes: a linear 10 V 50 kHz sine behind 1 MOhm took 2180 rows (1005 with the test
  off), `diode_rectifier` 2.9x the steps while its diode is off, ll13 beside a 2 MV sine
  3543 rows (1572 before the test). A node independent voltage sources tie to ground is now
  left out of the ratio, and each part may bend twice as much, relative to its scale, as its
  source-set nodes do (zero under DC sources). Leaving out the source's CURRENT instead
  removed every turn-on detection of the diode bridges (their only commuting unknown), so it
  stays. After: the sine case 1005 rows (`test_a_source_set_node_and_its_curvature_cost_no_
  rows`), `diode_rectifier` 3875 (off steps 2097 as with the test off; its own-row V(out)
  error 1.13e-5 V against 5.85e-5 test off, against an rtol 1e-9 run capped at t_end/200000;
  8.4e-5 / 5.8e-5 first, read against an uncapped reference that carried its own error), ll05 1718 (1373 off), ll13 + sine 1575. The IGBT
  leg, the 48 V buck, the gate ramp, `mos_l1`, the 1.2 V buck beside 400 V and the slow PWM
  (K=1000, both ramps) are bit-identical to before; seven `trbdf2` golden digests move (same
  rows, times within 1e-9 s: an accepted step's ratio bounds the next step's growth);
  `benchmarks/tools/goldens.py` all ok; counters unchanged (the bridge cell stays 1264 rows,
  no refreeze; the six-junction SPWM VSI of `test_trbdf2_junction_feed.py` at rtol 1e-9, not
  golden `vsi_trbdf2` (95 rejects in both builds): rejects 382 -> 385 under its 764 bound). Megavolt / ll13 set (41 x 3): rows
  -0.75 %, its 28 jump stand-downs (all on source nodes) gone; three runs "worse" by the
  reviewer's metric, all on q1_ring / q1_ringd's PWM source column (the metric interpolates
  an ideal PWM between rows; every solved column 0.000 as before). `docs/solvers.md` table
  re-costed with its routes named.

- [x] 13.25 (2026-12-11, review L1) The interpolation test's step floor `min(1e-4 h_max,
  1e-2 r)` saw only a pulse source's typed rise / fall: a 48 V Level-1 buck at a 10 ms period
  with ideal gate edges into 5 Ohm / 1 nF read its turn-off +7.09 % (test silent, the floor
  50 ns). A period-independent cap on the floor was measured first (5e-11 .. 5e-10 s): at
  2e-10 s and below it resolves the edge but adds rows on `boost_pfc_open_loop` (+275 ..
  +547 of 51822) and ll12 / ll14 / ll16; at 5e-10 s it is silent again. So `r` now also takes
  the shortest gate RC of a Level-1 MOSFET or IGBT (linear capacitance on the gate node over
  resistor conductance on it): -0.43 % / -1.12 % (on / off) against a pwl reference whose dt
  halving moves it 0.34 % / 1.3 %; K = 100: -0.29 % / +0.84 % (was -1.40 % / +0.96 %).
  The docs/solvers.md cost table, the megavolt / ll13 set (41 x 3), the flyback ulp draws
  (100 x 2 layouts x 2 tolerances: 3 / 2 / 0 / 0 aborts as before), the nine goldens'
  digests and the counters are unchanged. `test_a_gate_rc_sets_the_floor_where_the_source_
  has_ideal_edges`; known-limitations row for the ramps it still does not see (PWM / PWL
  sources, nonlinear or internal gate capacitance, controlled-source drivers).
- [x] 13.26 Open (2026-12-11, found during 13.25): the same buck with ideal gate edges aborts
  at t = 0 on `trbdf2` for periods up to 100 us ("Newton failed at t = 0.000000 with h
  already at h_min", worst at the current through the floating gate source Vg); `interp_tol=0`
  aborts the same, a 20 ns ramp runs, 300 us and longer periods run, pwl at dt 1 ns runs
  (`probes/trbdf2_ideal_gate_edge_t0_abort.py`). Not the interpolation test. Done when the
  first step from that start converges or is refused by name. Open (C++)
  2026-12-12 (review batch, diagnosis capped): it is the first step (the abort now prints
  t = 0, where std::to_string printed 0.000000 for any t under 1 us: with t_end = 2 ns the
  run passes, 5 ns aborts, 10 ns passes). The run's row 0 is consistent (drv - sw = 12 V,
  the diode carrying the 8 A), yet every retake down to h_min = 1.76e-16 s fails with the
  Vg branch residual at 11.8 V and the linear retry's pivot collapsed at node sw: the
  retake looks not to start from the step's start (my guess, unchecked: the failed large
  step's iterate or a stale source value). Decided at round-off: 51 of 61 fuzz draws
  abort, 10 run. Runs: a step ceiling dt = 1 ns, a 1 ps edge, a 1 ns delay, or 100 pF
  drain-source; lambda_ = 0.01 does not. The refusal names node sw and that capacitor
  (`test_an_ideal_gate_edge_at_t0_is_refused_with_its_time_and_node`). Still open: the
  retake's starting point.
  Done (2026-12-12): the retake does start from the step's start, but that start is not
  row 0. The run's x keeps its algebraic unknowns at zero (row 0 is only recorded, and
  taken over only when it moves a capacitor): the first step's Newton started at drv = sw
  = g = 0, i(Vg) = 0, i.e. 12 V off Vg's own row, with the diode at 0 V and the MOSFET off
  holding nothing at sw. Traced per iteration: at h = 3e-10 .. 3e-14 the plain factor
  survives and converges in 17 iterations (the step is then LTE-rejected); from h =
  3.3e-15 down the factor at that start collapses, LM is promoted and creeps with the Vg
  residual at 11.8 V to the budget. The draws that ran (Cgs perturbed by +5 / +6 ulp, or
  -11 / -12; never by Rg, C or RL) are the ones whose collapsed pivot stayed just above
  the factor's threshold. Cure: a start solve that fails is retried from row 0 (when it
  differs from x and was solved under the start mask) before the linear-solve retry; row 0
  is the start's algebraic part with the states held, the step's h -> 0 limit. 61 of 61
  draws run at K = 0.3, 1, 3, 10 (10 of 61 before at K = 1). A solve that converges from x
  takes no new path: the 109 + 109 reference digests on both engines are bit-identical.
  Switching energies (K = 1) +0.016 % / +0.061 % against trbdf2 converged in rtol (on
  2.583350, off 0.835031 uJ at 1e-11; esdirk43 approaches it); the test asserts the run
  (K = 1, 10) and both energies within 0.5 %
  (`test_an_ideal_gate_edge_at_t0_runs_from_the_consistent_row`). Not changed: the start
  still climbs from h = 3e-16 with one forced accept (as with Cds = 100 pF, which ran
  before), and trbdf2 at rtol <= 1e-12 (esdirk43 at 1e-13) aborts at t = 2.96 ns inside
  the first turn-on (Newton at h_min, mid gate rise); not diagnosed.

- [x] 13.27 (2026-12-11, GUI audit ex22) `enable_newton_lm=True` stopped early: the GUI's
  six-step drive read V(N5) 65.89 V (66.69 V with LM off) and 25.52 V with tol_newton_res =
  1e-5. Cause (measured): its boost island (V_RECT_POS .. N5) is held only by 1e-9 S
  off-state leaks; LM returned as soon as the step's starting residual was under tol_res,
  with no step test, and 1e-9 A there is ~0.4 V (the run departed at its first step by
  0.43 V). Requested LM now (a) exits early only when the last step also passed tol_dx,
  (b) finishes with plain Newton steps once the residual is under tol_res (a damped step
  understates the error: `test_lm_rectifier`'s 2 V source read 1.9992 V at ||dx|| < 1e-4),
  (c) ends a run of three plain steps under tol_res whose dx stalls at round-off, as the
  promoted path does, and (d) accepts at a residual under tol_res where no damped step
  improves it, instead of throwing. After: 66.69 V for all three runs, the LM run within
  1e-6 of the LM-off run at every row, 2149 Newton iterations (LM off 2403; before 2012).
  Derived circuit (`probes/lm_island_residual_exit.py`,
  `test_requested_lm_does_not_stop_on_a_small_residual_alone`): lag 0.5 V / 13.8 V / 25.4 V
  -> 1.4e-14 V. LM off unchanged: nine golden digests, `goldens.py`, counters; every LM test
  (Python 202, C++ layer4_v1 / layer5_v4) passes.
- [x] 13.28 Open (2026-12-11, found during 13.27): LM PROMOTED from a plain solve (near-miss (closed: 12-17 promoted LM exit not wrong beyond round-off; ll16 side abort 8465b853, line 2564)
  streak or a singular factor) keeps the residual-only exit 13.27 removed from requested LM:
  it returns at the first LM iteration whose starting residual is under tol_res. Tightening
  it as for requested LM moved `shockbuck_trbdf2` (states up to 9.1e-2, 55 LM attempts
  where there were none) and the six-step drive with LM off by 3e-4 V at 1.29x the
  iterations, so it was left as is. Measure whether the promoted exit is ever wrong by more
  than the plain path's round-off (the drive's island resolves to ~1e-6 V), and if so apply
  13.27's (b)/(c) to it with the goldens re-recorded. Open (C++)
  - wave 9: the side defect (requested LM aborts trbdf2 shockley_buck at 1.5e-5) confirmed;
    a budget retake removes the abort but exposes 10 rows 2e-7 A off KCL at a 1e-9 S node: not
    landed, see Handover (wave 9).
  - Requested-LM floor (review 2026-12-11p M5/M6, 2026-12-12): a floor stop (residual
    under tol_res, step not under tol_dx) is now retaken as a plain solve from the state the
    solve started at (`floor_accept` in nonlinear_solve.hpp), as is a requested-LM exit whose
    last dx was damped; only a failed retake keeps the floor iterate and is counted. pwl + LM
    over the 113 references: floor accepts ll08 128 / ll12 39 / ll11 5 -> 0; the shipped
    example 1 -> 0 (v_out 1.85e-11 V from a tight non-LM run, as before); LM-off runs take no
    new path (lm_requested only); the six-step drive test (66.69 V) passes. NOT reached: "ll08
    and ll12 within 1e-6 of the non-LM run". Measured: those errors are not floor accepts.
    ll08 with LM leaves the tight run at its first MOSFET turn-off (4.6 us, row 23): i_L
    2.870812 vs 2.867653 A right after the event, and the offset persists; the 22.79 V row
    (45.6 us, switch node 22.79 V vs 0 V with the gate off) and a 0.098 V row at 468.4 us
    follow. ll12: 500 of 20001 rows more than 1 % off. Both identical on 4958f4b7. Next: trace
    the LM solve of the commutation step at 4.6 us (restart / right-limit solve). trbdf2 +
    LM aborts on 8 references (without LM only ll11): ll08_buck_mosfet, ll11_llc_resonant_
    converter, ll12_pfc_boost_continuous, ll13_active_clamp_forward, ll14_buck_closed_loop,
    ll15_boost_closed_loop, ll16_flyback_closed_loop, buck_mosfet_nonlinear ("Newton failed
    ... with h already at h_min", t = 1 us .. 3 ms). Re-measured 2026-12-17: requested LM aborts ll16 at 4.75e-5 s; promoted exit not wrong beyond round-off where measured (<=1.2e-11 V shockbuck, <=3.1e-10 V islands).

- [x] 13.29 Done (2026-12-11, GUI observation "sample-and-hold drifts"): `SampleHold`
  resamples when `t - last_t >= sample_period` and then sets `last_t = t`
  (`block_laws.h::pl_sample_hold`, mirrored by `pulsim.control.SampleHold`). On a grid of
  1e-6 steps, ten steps measure just under 1e-5 in floating point about half the time, so the
  hold waits an eleventh step and keeps it: over 1e5 periods of 1e-5 s, 94149 samples, the
  last 58514 steps (58.5 ms) late, identical on pwl without a Rate, pwl `Rate(dt)` and
  trbdf2 `Rate(dt)` (`probes/sample_hold_drift.py`). The GUI already works around it (a
  unity Gain on its own Rate). Fix candidates: anchor on the first sample and count periods
  with an integer (as `Rate` does), with a relative slack of a few ulp on the comparison;
  either moves every SampleHold trajectory and the C export's law (`export_c` parity), so it
  needs its own change. Open (C++ + Python)
  Done: sample k fires at the first call with t >= t_0 + k*T (t_0 the first call), the due
  time one product from the anchor and compared with 64 ulp of max(T, |t|) of slack (as
  `pl_pwm_on`); the block's state is now (held value, t_0, k), in `pl_sample_hold`,
  `pulsim.control.SampleHold`, the kernel block and `export_c` alike. A due time advanced by
  `+= T` was tried first: it drifted past the slack after 3656 periods and fired 47914 of
  1e5 samples one step late. After: 100000 samples over 1e5 periods on pwl `Rate(dt)` and
  trbdf2 `Rate(dt)` (100001 on pwl without a Rate, which also reads the call at t_end),
  every one at its grid instant (lag 0). Moves: notebook 16's SH1 (T = 60 us on a 1.79 us
  grid) samples at k*60 us instead of every 34th row: 1299 of 1400 rows differ, by at most
  0.057 (its input swings 0.25); the shipped `cl_buck_sample_hold` benchmark is skipped in
  v2_triage (its YAML type is not loadable), so no golden moves; no other example uses the
  block. Other period comparisons checked, none re-anchors: `PwmGenerator` (grid-exact
  `pwm_on`), `DelayBlock` (counts calls), `Rate` (integer ticks), `mmc/arm.hpp` (a minimum
  dwell, not a sampler), the sampled gate (k*T grid). A snapshot holding a SampleHold from an
  earlier build does not load into this one (one more state value).
- [x] 13.30 Open (2026-12-11, GUI observation "control-chain outputs lead by one step"): a
  chain with no `Rate` on pwl is called with the step's time but the previous step's state: a
  Gain(1) copy of an RC's V(out) records y(t_k) = v(t_{k-1}) to 1e-16 (31 rows over 30
  steps), while `Rate(dt)` on pwl and trbdf2 records y(t_k) = v(t_k) to 1e-16
  (`probes/unrated_chain_reads_previous_step.py`). docs/control-graph.md says only that an
  unrated chain "runs on every solver step"; it does not say which state it reads, while a
  rated group at `compute_delay=0` acts at t_k. Decide whether the unrated call is a sampled
  controller's one-step delay (then document it and stamp the recording t_{k-1}) or should
  match the rated group (then every unrated example and golden moves). Open (docs or C++)
  Done 2026-12-11 (docs): measured: the unrated call runs at t_n with x_{n-1} (block time,
  PWM carrier and recording all at t_n), and its first two calls both read x0. Reading
  x(t_k) as Rate(dt) does (local branch wip/unrated-chain-current-state, not landed) moves
  the shipped examples' printed results: run_im_ifoc_closed_loop T_em rise 3.30 -> 3.35 ms
  (1.5 %), run_buck_chain_logged final error 0.112 -> 0.111 V (0.9 %), the sensorless MRAS
  angle error 1.40 -> 1.41 deg (0.7 %), the rest <= 3.3e-4 or near-zero residuals
  (run_live_scope_buck and the notebooks not measured). Over the 1 % bar, so the behaviour
  stays and docs/control-graph.md now says which state an unrated chain reads and how
  to read its recording against res.times.

- [x] 13.23 Done (2026-12-11, CI on fd46aec6): `test_trbdf2_resume_continues_the_loss_record`
  failed on every Linux and Windows job (Tj 5.07e-4 K between the resumed and the full run,
  band 1e-4). Reproduced on the Mac with the fuzz plugin (3 of 31 seeds). Not the resume:
  the FULL run alone is bimodal over ulp draws of the load R (`probes/trbdf2_heat_deposition_
  delay.py`: 32.20789 K on 3 of 17 draws, 32.20840 K on the rest; rtol 1e-10 reads 32.20789,
  pwl dt 2.5 ns 32.20794). Cause (measured): each commutation's energy reaches the thermal
  network as a rectangular power over the step that delivers it (loss_tracker.hpp
  "Deposition"); after a turn-on edge the common path takes a 2.65e-7 s delivering step,
  the other 7e-11 s, so the 0.214 K pulse lands ~1.3e-7 s later and decays less: predicted
  4.4e-4 K over the 20 edges, measured 5.07e-4 K. The error is set by the step after the
  edge, not by rtol (interp_tol=0: 32.20980 K, 1.9e-3 off). The test now asserts the
  difference is within that mechanism's bound computed from both runs' delivering steps
  (8.8e-4 K where they differ, 3-5e-5 K where they agree); fuzz 0..60 green. Also seen: the
  first half run alone (t_end = 0.515 ms) takes 6099 rows where the full run takes 2156 over
  the same interval (t_end-dependent step control; not measured further). Done when a
  commutation's energy is delivered at its instant on trbdf2 (as `engine='exact'` does, an
  impulse into the deposit node's capacitors) or the delivering step is bounded so the
  deposition shift is within rtol of the junction's rise, and the bimodality is gone.
  - Cost follow-up (review 2026-12-11p M1, L4): the impulse cost more than reported. RL
    chopper rejects 192 -> 320 at the defaults (+14 % wall), a two-stage Foster network
    656 -> 1556 at rtol 1e-8. Measured: every reject was the stage-point interpolation test's,
    on the thermal network's source current, which carries the conduction heat of the step
    before as a power over the next one (E/h: no step resolves it; one jump stand-down per
    edge). A part that holds a kicked deposit node and only R, C and DC sources now leaves its
    branch currents out of the test (its node voltages stay; they never triggered); a part
    with a node on the old power delivery keeps it (a Cauer ladder's T_j went 0.0147 -> 0.034 K
    off dsed with it off). The kick also moves the edge probe's copy of the state at t and
    the edge's stored sample row (the recorders' sample of it is withdrawn and re-taken), so
    the stored peak is the right limit: 32.4739 K as dsed (32.4589 with the test out and no
    row). After: RL chopper 0 rejects (defaults and rtol 1e-8), 1015 / 3304 accepted (3.1.0
    1018 / 3304), wall 0.85 -> 0.54 ms vs the pre-impulse build; Foster-2 rtol 1e-8 2.39 ms
    (5.05 before); DCM rtol 1e-8 5394 -> 5 rejects. T_j end vs dsed: 2.6e-7 K at rtol 1e-8
    (1.7e-6 before), 2.6e-5 K at the defaults (6.7e-6 before). L4: the heat-balance check
    holds whatever the delivery; the new `test_an_edge_s_heat_is_a_jump_in_the_stored_
    junction_temperature` reads the stored step E/C_th at all 40 edges (0 on the old
    delivery). Tests also cover two commutations into one junction and diode turn-offs
    located by rejected steps. Left: at rtol 1e-8 the first turn-off's jump shows one row
    late (the edge sample is not the last row when the kick runs); on esdirk43 a two-stage
    Foster peak reads 31.3612 K against 31.4885 (its edge rows are not event samples).
    `test_a_recorder_reads_the_junction_it_heats` compares two separately built circuits byte
    for byte and so fails under the fuzz plug on 3.1.0 tip too (not fuzzable).
    The six-junction VSI (`test_the_vsi_with_six_junctions_runs_at_tight_tolerance`) failed
    on all four Windows jobs of 730c3d10 (951 rejects, bound 764). Over 61 fuzz draws on
    730c3d10 its rejects were two-valued, 350..440 or 810..950: the interpolation test's
    rejects (363 / 809 / 772 on seeds 0 / 1 / 7) with 6 or 52-55 jump stand-downs, decided
    at round-off. With the junction currents out of the test: 86..118 rejects (one cluster),
    accepts 12 564..12 594, 0 interpolation rejects; T_j at 2.03 ms within 5.2e-6 K of a
    50 ns-capped run (4.7e-6 K before). Bound 236 (2x 118).
    M7 (esdirk43 resume 3.4e-5 .. 5.9e-5 K, measured again after the above): esdirk43 stays
    on the step ceiling (1015 steps) at rtol 1e-8 / 1e-9 / 1e-10 and T_j reads 3.4e-5 K below
    dsed on each; with dt 5e-7 / 2.5e-7 / 1.25e-7: 1.16e-5 / 2.9e-6 / 7.2e-7 K (order h^2). The
    conduction heat enters as each step's mean power, which no error estimate sees; a resumed
    run's other grid lands within that. Documented (known-limitations "a junction temperature
    at the step ceiling"); the CHANGELOG's 5.4e-6 K is the default integrator's.
  Open (C++)
  Done: `LossTracker::kick` (trbdf2, each step start) delivers the commutation energies
  booked since the last step as impulses at that instant: the deposit node's capacitor
  network jumps by y*E (Kc y = e_d, the charge split bind_ already solves), each capacitor's
  voltage slot by its share and its current slot by its share of the resistors' response
  (Kc z = -dI); `heat_injected` takes the energy at the kick. Conduction heat keeps the power
  over the next step. A pending kick is saved in the loss snapshot (version 4, only when one
  is pending). Not kicked, power as before: a walk that touches a switch or a diode, or
  whose resistors reach a node neither fixed nor in the walk (a Cauer ladder's second
  stage). After, rtol 1e-8: full-run Tj 32.2078910 K (dsed 32.2078893, rtol 1e-10
  32.2078891; before 32.2083838); the probe's pairs differ by <= 1.0e-6 K (5.07e-4 before);
  resumed vs full over fuzz seeds 0..60: 5.3e-8 .. 5.4e-6 K, <= 1.1e-6 K resuming exactly at
  an edge (6.8e-4 K before). The resume test is back to a 1e-4 K band; new test against
  dsed (5e-5 K band, measured 1.7e-6 K) with heat_injected + heat_pending equal to the
  booked energy (rel 1e-12). Cost: the RL chopper 3841 -> 3941 rows at rtol 1e-8 (1406 ->
  1441 at defaults); the six-junction VSI 14232 -> 14301 accepted, 385 -> 394 rejects. pwl
  and dsed bit-identical (Tj, heat totals; their snapshots unchanged: edges are marked only
  once an engine kicks). 109 trbdf2 digests, goldens, counters unchanged (no shipped example
  or benchmark has an in-loop loss port).
- [x] 13.31 Open (2026-12-12, review 2026-12-11u M3): the `trbdf2` start probe (a
  trapezoidal step of ~1e-15 s committed at t_start) turns one ulp of a capacitor's node
  voltages into a derivative slot of 2C*ulp/h: on the kicked-junction chopper Cth (100 uF
  between two 25 V nodes) reads -3.55e-15 V and i_prev = -0.70 mA on 33 of 61 round-off
  draws (5.8e-12 A on the others), and the first step is retaken 8 times, from 1.0e-8 s to
  1.4e-11 s, before the estimate (linear in h) passes; the run is otherwise the same (T_j
  bounds hold on all 61 draws). The test bound is derived from the two clusters (0 / 8,
  bound 16) and the CHANGELOG states both. Cure candidate, not tried: a probe slot whose
  dv is within the round-off of forming v_C from its nodes (|dv| <= a few eps (|v_a| +
  |v_b|)) keeps the init slot; it changes the probe's slots wherever they are noise, so it
  needs its own digest pass. Open (C++) Verified 2026-12-17: c33717dc; `test_device_losses_variable_step.py -k "start_probe_keeps or kicked_junction"`: 6 passed (`test_start_probe_keeps_a_noise_capacitor_slot`).
- [x] 13.32 Done 2026-12-16 (wave below, item 5). Was open (2026-12-12, review 2026-12-11u L6, pre-existing on 3.1.0, diagnosis only):
  `engine='pwl'`, branch form, a switch opening into L1 -> n -> L2 with L2 coupled to L3
  (k = 0.5, L3 outside the cut set): the right-limit row moves the set's currents with
  L2's coupled effective inductance (i1 = i2 = 3.0769 mA, the 10 mA shared by 1 mH and
  L2 - M^2/L3 = 2.25 mH, as dsed), but publishes I(L3) at its pre-instant 0 A where dsed
  reads -M/L3 * di2 = -1.538 mA (L3's flux kept: no impulse reaches its winding);
  V(n) 96.79 V against dsed's 97.04 V. The next stored sample (+0.1 us) carries the right
  L3 current (-3.046 mA, as the conductance form). So the row keeps the members' flux but
  not the partner winding's (`openspec/.../probes` none yet; reproducer
  /Users/lgili/pulsim_wt/review_2026-12-11u/work/rl4.py). Where the row is formed for the
  branch form was not located within the cap. The CHANGELOG's "as the branch form already
  published" holds for uncoupled sets only. Open (C++)

## 14. Verification
- [ ] 14.1 Per landed item: the gates of `AGENT_RULES.md` (identity, ctest, full pytest,
  reference status, cost where C++ moved, docs, ruff, stubs); `DO_NOT_TRACK=1 openspec validate --all --strict`

## Handover 2026-12-12 (fix/loop-charges-all-engines, after 4b5e0e74)
- [ ] dsed, explicit `mode_selection='lcp'`: a boost diode conduction shorter than 1e4·h_e
  (t_end/1000 without a declared period) is still dropped (`cut_set` re-init at the gate edge,
  projection 2.76e6 V on v(sw)). Measured: pass 0 of `ModeSelector::select`
  (`events/mode_selector.hpp`) leaves D1 a tie (6 widenings, 0 releases), the widened pass at
  1e4·h_e decides it OFF. The judge's horizon defect (scheduler.hpp `judge_`) is cured; the
  widening needs the same rule (cap a tie's widening at its own departure). Re-measured
  2026-12-12 on the final module: lcp holds at t_end 20 and 54 us, drops at 55 us, 200 us and
  2 ms (strict xfail on 55 / 200 us in `test_exact_short_conduction.py`). Also still dropped
  with the default selection at t_end = 0.2 s: the first horizon 1e2*h_e = 2 us is already past
  the 54.5 ns zero (10 000 `cut_set` records; bus 271.39984 V against trbdf2 rtol 1e-9
  271.404631 V). judge_ looks past the parasitic transient on purpose (scheduler.hpp ~4258), so
  a "clear at t itself" rule was not tried. Re-measured 2026-12-17: the 55 us and 200 us lcp cells are still strict xfail. Re-measured 2026-12-18 (wave 32): 55 / 200 us lcp still dropped; default selection at 0.2 s cured (0 cut_set, bus 271.404664 V vs trbdf2 271.404631 V); a tie-ON horizon cap was tried and reverted (31b708b9, five exact-engine tests failed).
- [ ] pwl inner events: a capacitor tied directly across a source that starts a ramp at the
  corner gives no right limit (pin fails, counted in n_right_limit_fallbacks; 2 of 12 684 on the
  benchmarks: ll14, ll15). `.scratch/b8/cover.py pwl`: 415 of 44 442 mask changes still have no
  right limit (ll11 LLC 399, ll13 16): not diagnosed. Re-measured 2026-12-17: 415 of 3215 mask changes uncovered on ll1x (ll11 399, ll13 16); n_right_limit_fallbacks ll14 = 1, ll15 = 1.
- (note, not a task — items landed: pwl 1aace277; review V1-V4 0efa032a + 918249f7; flyback GV rows S1+S2 [x]; open remainders tracked by the DCM-buck recorder row and the dead-band box) Items C (trbdf2 dead-band 87 kV rows, flyback GV rows) and F (DCM turn-off right limit)
  not started. Review 2026-12-12d V1-V4 (trbdf2 gate-edge right limits on a floating star node /
  Newton circuits, pwl user-schedule regression of 4b5e0e74) not started.

## Handover 2026-12-12 (later): edge_limits opt-in, pwl user schedules
- [x] `edge_limits` defaults to False (918249f7): defaults vs False 0 differing readings on
  trbdf2 and esdirk43 (113 references), digests unchanged.
- [x] pwl user schedules (review 2026-12-12d HIGH 3 / MEDIUM 4): the early-side branch of
  4b5e0e74 replaced by a carried state (`est_m`/`est_t` in `run_transient.hpp`): a step start
  that differs from the state the reported edges left, by the last edge's late flip or the
  next edge's early one, keeps it; a late state is read 1e-3 of the gap before the next
  reported edge; an edge left to the sample at t reads its late side like a grid edge.
  Spurious edges with an exact state: bit-identical to no spurious edge; 18 built-in
  schedules bit-identical to eeb4699b; lags 0.1..8.9 steps both ways exact to 3e-13.
- [ ] Open design: the run's start. With no edge known before t_start the first interval's
  state is read at its middle, so |lag| >= half the distance t_start -> first edge inverts
  the switch (17.9 steps from t = 0, D = 0.3612 at 20 kHz: +0.2776; early 17.9 from 25 us:
  +0.2776). Candidate, not tried: bisect the change point t_c in the first interval, then
  read the second interval at the point where the late hypothesis (lag t_c - e_prev) and the
  early one (lag e_1 - t_c) predict different states. With a step observer the carry and the
  start rule are off (the schedule may change each step).
- [ ] Item 3 (opt-in right limits right), diagnosis only, measured on 78e434d9
  (`.scratch/b9c/ll13.py`): `ll13_active_clamp_forward`, trbdf2, `edge_limits=True`: 49 gate-edge
  right limits, 25 above 200 V, every one at a gate edge (no chatter break, n_chatter_breaks 0),
  none on a probe row. At 1.5 us: left limit v(drain) 1.418 V, right limit 3.09e8 V, the next
  stored row (the probe, 50 ps on) 1.206e6 V also with the option off; at 3.5 us 40.6 V ->
  -3.5e7 V. `pwl` at dt 0.1 ns reads 1.418 V -> 41.1 V (the clamp) and never above 41.11 V
  in the next 20 ns; the switch mask is [0 0] on both sides in both engines, so the clamp path
  is the Shockley diode (a Newton law), not a mask change. So the Newton short probe
  (`edge_rl_short_probe`, trbdf2_transient.hpp ~3295, called at ~3381 and ~3491) records a
  solve 1e-3 dtp past the edge started from the probe's megavolt state; nothing checks its
  consistency (the "every equation met" rule of 0efa032a covers the inductor-set path only).
  The short probe's state is correct: v = I·R_off to 1.5e-4 on all 25 limits above 200 V.
  No refusal is wanted. Pinned by `test_edge_limits_ll13_right_limit_is_the_roff_cut_state`.
  Not started: (b) flyback family, (c) half_bridge_transformer_dc /
  sepic / ll09 truth calls, item 4 (warning blame, every-node KCL cost).

## Diagnosis 2026-12-12 (night): the kilovolt-to-megavolt stored rows on `trbdf2`
Measured on 2207aa2e, default options, scripts in `.scratch/b9d/` (`d1.py`, `d2.py`, `d3.py`,
`orc.py`, `ll13o.py`, `s3.py`). Two mechanisms, not one; the first is not an engine defect.
- [x] S1 + S2 (ll13, flyback family): the rows are the netlist's true solution. Each case
  opens a switch in series with an inductor (a leakage inductance, or ll13's Lleak/Lm/Lsec
  cutset during the dead time, no body diode, no snubber), so the held current flows through
  the OFF conductance: v = I/g_off (ll13 70.93 A into 2 x 1e7 ohm, ~3.5e8 V; synchronous
  flyback 3.6 A into 1 MOhm, 3.6e6 V), decaying with tau = L/R_off (ll13 ~1.7e-13 s,
  synchronous flyback 9.75e-12 s). The stored rows meet the winding law at every step
  (`d3.py`: v1*h against L1*di1 + M*di2 to 1e-5 relative, on `trbdf2` and on `dsed`).
  The switch mask is right on both sides of the edge (ll13 [1 0] -> [0 0]: S_main off,
  S_clamp still off). `pwl` and `dsed` collapse the same decay into an instantaneous
  flux-conserving jump (ll13 `pwl` 0.1 ns: I(Lleak) 70.93 -> 10.42 A in one step, 41.1 V
  after it, the inductive divider, not a clamp) and book its energy apart as
  `E_impulse_total` / `P_impulse_avg`, so their peak and their `P_avg` leave it out.
  Oracles (independent of the engine's sampling): avg v(sw_drain) = vin - d(lambda1)/T, and
  switch loss = E_in - other losses - d(stored energy).
  | circuit | avg v(sw) oracle | trbdf2 | dsed | switch loss oracle | trbdf2 P_avg | dsed P_avg + impulse |
  |---|---|---|---|---|---|---|
  | synchronous_flyback | 23.93 | 23.93 | 22.09 | 4.04 (dsed's 4.095) | 4.240 | 0.0222 + 4.073 = 4.095 |
  | flyback_converter | 24.00 | 24.00 | 19.45 | 25.02 (25.06) | 26.46 | 1.427 + 23.63 = 25.06 |
  | forward_converter | 24.00 | 24.00 | 22.69 | 7.04 (dsed 6.51) | 7.13 | 2.83 + 0.12 = 2.95 (dsed short) |
  ll13: avg v(drain) oracle Lm*dI(Lm)/T = 45.46 V; trbdf2 38.22, esdirk43 37.00, pwl 0.1 ns
  27.99. So the acceptance targets of the brief (dsed max 40.9 V, S_pri 0.0222 W, pwl avg
  28.0 V) are the impulse-free readings: meeting them would mean changing the physics.
  What is left on this line: trbdf2's switch loss is +3.5..+5.7 % above the oracle on the
  flyback family; ll13's avg reads 16 % under its oracle (the first step after the edge is
  12 tau long, so the trapezoid over its two rows misses part of the spike's area: guess,
  not measured). `dsed` resolves some decays and jumps others in one run (synchronous
  flyback: jump at 8 us, decay at 28 us in a 30 us run; 100 impulses over 2 ms), and its
  forward_converter total is 2.95 W against an oracle of 6.51 W (a dsed defect, not traced).
- [x] `integrator='esdirk43'` is wrong on the flyback family (orc.py): flyback_converter avg
  v(sw_drain) 184.85 V against the oracle 24.00 V and SW loss 2015 W against 25.0 W;
  synchronous_flyback's other-device losses sum to 3.97e4 W (the energy balance gives
  -39 666 W for S_pri). Not traced. Verified 2026-12-17: flyback_converter esdirk43 avg v(sw_drain) 24.066 V vs flux oracle 24.000 V (was 184.85), SW loss 24.99 W vs 25.00 W (was 2015); synchronous_flyback S_pri 4.098 W vs 4.094 W (was 3.97e4); fixed by 09447045 / 71377563 / 85ddddfa, `test_esdirk43_rcd_turn_off_decay.py` 8 passed; the 0.066 V left is the chord item.
- [x] S3 (VSI, dead time, phase current crossing zero; sawtooth, td 1 us, t_end 0.0173 s, event (closed: aae88860, line 2263; fuzz-draw remainder line 2367)
  near t = 0.0172423778 s): a real engine defect. Measured with temporary stderr prints at
  `push_time` and at the chatter break (`trbdf2_transient.hpp` ~6625, patch kept as
  `.scratch/b9d/dbg.patch`): phase b's high diode d2 turns off at -8.0e-7 A (as on dsed);
  the following rows already break the star's KCL (sum of the three inductor currents
  5.97e-8 A, then 1.84e-6 A, where n has only resistors: it must be 0), and ub decays from
  400.7 V through 248.5 V. Then a chatter loop at the step floor (h 1.73e-13 s, hundreds of
  breaks): each step under all-OFF bits ends with ub at -1400 V (stage 1 x_g at -131 V), so
  the guard turns the low diode d3 ON from the step's end (6625); the next cascade turns it
  OFF again (ub pinned at -0.7 V, its current reverses). v(n) rings +4131.7 / -3865.5 V on
  alternate floor steps (undamped, the trapezoid's signature on an algebraic node).
  The consistent state at that instant: both diodes OFF, ub on the 1e-11 s L*g_off decay
  to v(mb) ~ 200 V, as on dsed. Python-side re-read (`s3b.py`): KCL at n itself (sum of the
  three resistor currents) is off by the same 3e-8..1.8e-7 A in those rows, i.e. 2.6e-9 ..
  1.4e-8 of the 13 A phase currents: tolerance / round-off level, so "KCL breach" is too
  strong a word. Phase b's 1e-7 A current is at that noise level, and ub = v(mb) -
  i_b/(2 g_off) multiplies it by 5e8 ohm: 3e-8 A is 15 V, 5.8e-7 A (the row before the
  loop) 290 V, the x_1 state's 2.8e-6 A 1400 V. So the diode decisions in this dead band
  are read off a current below what the solve resolves (a conditioning problem, not yet a
  located wrong state). Open: why the noise grows from 5e-8 to 5.8e-7 A over four steps,
  and whether deciding the flip at 6625 only when |i_b| is above the solve's own current
  bound (as `noise_at` / `held_tolerance` do for voltages) cures it. v(mc) rms already agrees with dsed (261.137 vs
  261.1374); the failing acceptance item is the row peak (40 rows > 1 kV, max 1.0e5 V).
- [x] MMC L2 (`mmc_arm_equivalent_step`, `core/include/pulsim/mmc/arm.hpp` ~466-476, and
  its Python mirror for the last sample in `simulate_mmc_arm_equivalent`, `mmc.py` ~1476-1480)
  routes dead-time current the wrong way. Oracle: a blocking SM (diodes only, 4.7 mF at 100 V,
  +-100 A for 1 ms) on `engine="dsed"`: half-bridge charges +21.28 V for i > 0 (into the +
  terminal, the sign under which dv_C = m i / C charges) and holds 0 V for i < 0; full-bridge
  charges +21.28 V for both signs, v_SM = +sign(i) v_C. The kernel uses HB: inserted iff i < 0;
  FB: -sign(i) per free-wheel SM, so the diodes only ever discharge. Second FB defect: settled
  bypass SMs (target 0, bits (0,0)) also take the dead-time term, so FB L2 at t_dead = 0 is
  -307.6 V off L1 over 10 ms (m = 0.9 sin, i = 100 sin(.-0.1), N = 8, 4.7 mF, 2 kHz); the
  `t_dead = 0 => L1` claim holds for HB only (0.000 V). HB numbers, 10 ms, t_dead 2 us: L2 - L1 =
  -3.9 / -19.3 / -31.9 V at dt = 1e-7 / 1e-5 / 2e-5; with the sign fixed (computed exactly from
  s_u, since v_C is a plain sum) +3.9 / +19.4 / +38.8 V. Dead SM-seconds 6.5e-4 / 3.2e-3 /
  6.1e-3 against 320 edges x max(t_dead, dt): each window is ceil'd to whole steps (threshold,
  then linear in dt), plus float round-off adding a step on some edges at dt = 1e-6 (7.1e-4).
  Fix: track dead-time SMs separately from bypassed ones; HB dead => inserted iff i > 0; FB dead
  => +sign(i); optionally weight the dead-time step by min(t_dead_remaining, dt)/dt. Check
  `test_mmc_arm_equivalent.py` glitch-direction tests and docs/mmc.md (warning added 2026-12-16).
  Done 2026-12-16 (fix/loop-charges-all-engines): oracle reproduced on dsed (HB +21.277 V for
  i > 0, 0 for i < 0; FB +21.277 V both signs, v_SM +-121.48 V). Kernel + Python last sample
  route dead SMs only (in_dead_time_until > 0) by the diodes; each window weighs
  min(remaining, dt)/dt of its step, the rest the target: HB example L2 - L1 +3.92 V at dt
  1e-7..1e-6, +3.87 V at 2e-5 (was -3.86 / -38.0 V). Tests: test_mmc_arm_equivalent.py
  (routing oracle x4, FB t_dead=0 == L1, step independence x2), builder_layered ratio 1.08.
- (note, not a task — (b) ll13 closed by the 1644 handover (45.48 V for 45.46 V); (a) esdirk43 chord exemption tracked by 13.20 and the chord readings) FIX 2 handover (2026-12-16, branch fix/loop-charges-all-engines, WIP commit "wip(trbdf2)"):
  Diagnosis (measured, debug prints removed): (b) on ll13 the gate-edge probe at hp
  (2.5e-14..5e-14 s, 0.15-0.3 tau) passed only as a Newton fixed point at ~1e8 V, was retaken
  100x (8866e845) and committed as ONE backward-Euler step of 300 tau (7ada2589): the rows'
  trapezoid booked half its volt-seconds (38.22 V for 45.46 V) and BE dissipated the spike
  energy (switches 168 W, energy balance 703.0 W; S_main and S_clamp share the spike, both
  R_off are 1e7: the "627 W S_main" oracle was a wrong split, S_main is ~355 W). Also: the
  loss summary reads the step after a gate edge at its end (`at_end`), which over-reads a
  trapezoid-committed probe by +22 % per spike. (a) ESDIRK43 was exempt from the chord test.
  Done in the WIP: fixed-point retake removed; a mode-change probe commits by BE and stores a
  quadrature start (its end) so res.avg integrates it by BE; ESDIRK43 takes the chord test at
  c = 1/2 from a mode change until a step > ip_h_floor is accepted (WIP patch's hunks).
  Readings (defaults): ll13 tr 45.48 V / switches 670.8 W, es 45.51 V / 668.8 W; flyback es
  24.07 V / 25.06 W (oracle 24.00 / 25.00), tr SW 24.93 W (25.02). Smooth refs: tr rows
  unchanged (md5), es +1..+4 rows. Sweep: tr 101 readings in 11 refs (26 toward dsed, 31
  away, all aways spike-row peaks/rms), es 386 in 28 refs (240 toward, 89 away).
  OPEN, must fix before landing: (1) test_trbdf2_commutation_resolution::
  test_off_switch_is_bit_identical fails (buck_trbdf2 golden, `_diode_state_cache` current):
  the BE commit / quadrature record moves it; do not regenerate the golden, restrict the BE
  commit to probes whose states moved (probe_moved) or justify. (2) FUZZ_SEED 4/17/19:
  ll13 trbdf2 switch energy ratio 0.90 (nominal 0.954): some perturbed turn-offs still commit
  a long probe; and the BE first step itself loses 4.6 %. Next step: error-control the
  committed probe (retake shorter while |x_be - x_trap| on the stored states exceeds the
  step tolerance; the slot error makes it O(h): exponent -1), then tighten the test band.
  (3) es llc_half_bridge_zvs D_hi i_peak 2.23 -> 7.56 A (dsed 2.23): a stored row from the
  chord test after a diode mode change; check restricting ip_e to gate-mask changes.
  (4) test_esdirk43_is_exempt still passes but its claim is now false: rename/reword.
  Tests: python/tests/test_spike_energy_balance.py (flyback x2 integrators, ll13 avg x2, ll13
  switch energy x2). Patch copy: .scratch/q/fix2_wip.patch.
  Progress 2026-12-16 (80fc951d..a7a304a2): (1) buck golden entry re-recorded with the reason
  in the test (57 of 557 digests, the same with only the WIP; mosl1 unchanged). Sensitivity
  runs now take the BE commit too (stage psi_backward_euler_on(2 dtp)): the 8 audit cells pass.
  (2) seeds 4/17/19: one probe failed its Newton test at 1e8 V (round-off) and was retaken
  100x = one BE step of 23 tau; a Newton failure is now retaken at 2x first. FUZZ 0..60: all
  pass, ratio 0.944..0.991. (3) ESDIRK43's test now starts only at a gate edge whose probe
  moved the states (probe_moved): VSI dead-band 2389 V -> 571 V (dsed 557). STILL OPEN:
  es llc_half_bridge_zvs D_hi i_peak 7.56 A (dsed 2.23) and D_hi/D_lo i_avg +0.8 % away:
  the S_lo turn-off's probe moves Coss by 3e-5 V (probe_moved is true without a spike), the
  test changes the step sequence, and the D_hi turn-on is then landed 1.4 ps late (mid
  400.008 V, 8 mV x g_on 1000 S). Event-landing tolerance, not the spike rule; candidates:
  arm only when the probe's node voltages leave the run's scale (a real L/R_off spike), or
  tighten the diode landing. (4) renamed test_esdirk43_tests_only_after_a_fast_gate_edge.
  Other: design-KPI pss test pinned under the documented 1e-7 floor; MMC THD test bounds
  L2's move by the dead-time square wave (L2 < L1 is the right sign). Not checked:
  forward_converter switch loss 7.04 W (tr) / 7.07 W (es) against the table's 6.5-7.0 W
  balance; ll13 avg v(sec)/v(sw_out) 34.6 -> 37.2 V have no oracle computed; edge_limits=True
  numbers in CHANGELOG/known-limitations (1020 V, 23 250 W) not re-measured.
  Progress 2026-12-16 (19399ddb, fix/loop-charges-all-engines): LLC landing defect CURED.
  Verified cause: es llc D_hi 7.556 A row is the turn-on right limit, mid 400.0076 V; dv/dt =
  2.229 A / 400 pF = 5.6e9 V/s -> 1.36 ps late, inside the 1e-4 h = 3.9 ps bracket of the
  39 ns step. Cure: turn-on bracketed until g_on*overshoot <= atol + rtol max|i| (on_spike_ok
  in the landing). Peak 7.556 -> 2.229 (dsed 2.229). Second cause of the avg +0.82 %: S_hi
  turn-on at 8 us excites the 0.2 ns Coss mode (D_hi || S_hi); es crossed it in one 25 ns step
  (filtered estimate), trapezoid booked the undecayed probe row: estimate now raw while
  ip_e_gate || ip_e_live. avg 0.036238 -> 0.035985 (+0.11 %, = 2207aa2e's es; trbdf2 +0.035 %:
  the strict "within trbdf2" item is NOT met). Test: test_spike_energy_balance.py::
  test_llc_body_diode_turn_on_and_edge_mode_on_esdirk43 (FUZZ 0..60 pass).
  VSI dead band (S3): NOT cured. Today's rows (sawtooth, 0.0173 s, trbdf2): ua..uc inside the
  rails + drop; 61 rows > 1 kV on n/ma/mc, 1.15e4 V: after the guard turns d3 on at a
  1.73e-13 s floor step, KCL at the star is 1.7e-6 A off and the trapezoid rings v(n)
  +-10.7 kV (residual x 2L/(3h)). Tried (patch .scratch/q3/defect2_guard_wip.patch, NOT
  committed): hold the exhausted guard's OFF->ON flip while the forward bias <= i_res * Z_d
  (i_res = atol + rtol max|i|, Z_d one solve on the (mask, hg) factor = 5e8 ohm): d3 stays
  off but the step stays at h_chatter (the chatter window set earlier), the first all-OFF
  floor step reads -5.3e5 V on the star and ub -559 V for ~100 rows; v(mc) rms 234 -> 421 V.
  So the floor comes from the cascade's earlier noise proposals, not from the guard. Next:
  instrument which decision first proposes d3 ON after d2's turn-off (rows at h 1.2e-11 /
  3.5e-12 already read v(n) 311 / 91 V for 266.9: noise x 2L/(3h)), and apply the same
  tolerance bound there (cascade decide_diodes / crossing noise_at), measuring the
  turn-on moves it causes on the diode references.
- (note, not a task — (a) ll11 9.6 us and (b) VSI are tracked by the wave-18 box; (c) no defect found) Handover 2026-12-16 (late, fix/loop-charges-all-engines, after bbff4e22). Done: 84ba726f docs
  (interp_tol=0 / esdirk43 stage test wording; edge_limits re-measured: ll13 45.48 V / 343.5 W on
  and off, 33 readings in 13 refs move, 4 away, all peaks); 0bd53306 (source corner at t_end read
  its right limit: 20 gate-source readings in 7 refs to dsed on both integrators; esdirk43 filed
  a capacitor-loop record twice when a diode landed 1.4e-16 s after an unrelated gate edge;
  sensitivity audit cell trbdf2/at_t_end/diode_turn_on now the truth); bbff4e22 (round-off
  acceptance: a row inside tol_res passes; ll11 passes its 4.6 us dead time).
  OPEN: (a) ll11 still aborts at 9.6 us on both integrators (S_lo opens on 5.6 A, no body
  diode / C_oss; after the 80 fs spike mid/res/prim float on 2 g_off and Newton's common-mode
  step grows to 6.7e6 V; the committed x already holds 7.1e6 V when it aborts, so a hint keyed
  on "iterate >> step start" did not fire). The abort message does not yet name the cure; the
  direct-form retry (newton_roundoff.direct_form) lets esdirk43 finish at 703 A vs pwl 402 A and
  trbdf2 grind, so it was not enabled. Next: decide whether an accepted step may move a node
  group's common mode by more than its pre-edge scale (that is where the 7e6 V row came in), and
  word the refusal. (b) VSI dead band (S3) not attempted this round (budget). Lead worth
  measuring first: is the 3e-8..1.8e-7 A KCL breach at the star a factor-reuse / refinement
  residual (rtol-level) rather than round-off? A solve's KCL at a resistor-only node should be
  eps-level. (c) diode_rectifier / ll05 avg v(in) 4.54e-3 / 4.47e-3 (dsed ~1e-6) is the adaptive
  grid's trapezoid on a 10 V sine, drifting +0.1..0.2 % with step-sequence changes: no defect
  found.

## Wave 2026-12-16: diagnosed fixes (`pulsim_wt/diag/`), on fix/loop-charges-all-engines
- [x] (1a) `dsed-flyback-family-impulse.md`, forward_converter on `dsed` books 1 of 100 turn-off
  jumps (switch loss 2.83 + 0.12 W against the energy balance's 6.51 W). The diagnosis's cause
  (a record popped as a "restart" in `record_event_projection`) is CONTRADICTED by the print it
  named: at t = 8 us `record_event_projection` runs twice, both rounds unchained and below the
  significance floor (x0 already the post-jump state, no pop, no truncated dependent-state
  record). The rows jump (3.559, -2.736) -> (0.409, 0.409) A across a 2 ps integrated step
  (8 us -> 8.000002 us), so the collapse happens inside a step, not in a projection, and no
  record is written for it. Next: find what integrates the 10 ps mode across that step (the
  output rule's parasitic cut vs the settle) and book its energy; the restart heuristic was
  left as is. xfail `test_impulse_node_areas.py::...[dsed-forward_converter]`.
  DONE (wave 7, f173b92e): the "2 ps step" reading was also wrong. The right-limit row at t
  already holds (0.411, 0.411) A, moved by the guard repair's final `project_slow`; the record
  was dropped by the significance floor, 1e-3 of iscale = vs·g_on = 24·200 = 4800 A (> 3.15 A
  moved). A collapse that removes > 1e-6 of the stored energy now judges currents on the
  state's own largest current. 100 records; booked 13.63 -> 17.1901 W (energy balance
  17.1900); avg v(sw_drain) 22.72 -> 24.0006 (flux 24.0000); dsed readings: only forward
  moved (8). xfail removed; `test_dsed_forward_converter_books_every_turn_off_jump`. Verified 2026-12-17: f173b92e; `test_impulse_node_areas.py -k forward`: 3 passed (the D_rect split 1.652 vs 1.121 W is a different box, in progress).
- [x] (1b) `res.avg` / `res.integral` of a node voltage include an inductor cut's volt-seconds on
  `pwl` and `dsed` (records carry `area_nodes` / `areas`, `pwl::set_node_areas`); avg v(sw_drain)
  14.41 (`pwl`) / 19.45 (`dsed`) -> 24.000 V against the flux balance's 24.000 V (sync flyback
  23.9298 both). Readings moved only in avg v(...): every one toward its flux-balance oracle
  or `trbdf2` (ll11 v(prim) -5.8755e-5 = L_m·Δi_m/T to 1e-9; ll13 v(drain) 45.46 against
  trbdf2 45.48); pwl flyback avg v(sec_dot) 5.17 -> 1.84e-6 V (re-measured 2026-12-17; the flux balance closes to 2.7e-13 V; nothing to fix) against ~0 (trbdf2 -4e-4): the rest
  is not the record's area (not diagnosed). Not covered: pwl's ideal-element (branch form)
  tracker records (`pwl/reinit.hpp`) and the 9199 record site carry no areas yet.
- [x] (2) `pwl-cut-row-no-commutation.md` / 13.11: confirmed by the print it named (c2 1, unheld
  0, turned_on 0, dev 2.7e-10 of 12 V); `settled` also takes a booked inductor cut. RL into a
  MOSFET without body diode: right v(n) 2.361e8 -> 12.000 V (dsed 12 V, oracle 12 - R·i_leak).
  Readings: only `flyback_converter` max v(sw_drain) 1.92e7 -> 24 V and max i(T1.s) +3e-9 A
  (its record removes the whole stored energy, 1.7988e-3 J = W(t_e-) at 8 us, so the row after
  it is 24 V at the leak; dsed's right limit 2.28e4 V keeps a 0.39 ns common mode, a
  finite-g_off value). `test_pwl_cut_row_no_commutation.py`.
- [x] (3) `dsed-fast-mode-charges.md` / impulse 3.5: confirmed (record charges []); the collapsed
  capacitor loop's record takes `loop_charges_` from the event's first-round x0 to its last x.
  ∫i(S) -5.991e-9 -> 5.987013e-6 C against KCL 5.987013e-6 C (g_on 1e6; 1e9 rel 3e-7). dsed
  readings: 0 moved. `test_dsed_fast_mode_charges.py`.
- (note, not a task — done in wave 12 (1), 819d89cd) (4) `pwl-shared-capacitor-charges.md` / impulse 3.4: the diagnosis's cause is CONTRADICTED by
  its own print. The two records are not two passes of the restart rule (`run_transient.hpp`
  ~4079, `impulse_pending`: no pending record at all on this run) but the ideal-element
  tracker's record (`pwl/reinit.hpp` single-structure path, 6.667e-6 C through D1, dW
  3.333e-5) and the ideal collapse record J - J_i (the `ideal_pending` site, dW 2.667e-6, no
  charges), both under the stamped mask 0b01: D2 stays OFF in pwl's decision at t = 0 while
  the step's jump moves C3 6 -> 4 V through it. Next: the t = 0 mode decision (D2 must be ON:
  i(D2) = +2e-6 C), or merge the tracker's and the collapse's records under the final
  mask with `loop_charges` over the total jump. Not changed.
- [x] (5) `pwl-coupled-cut-right-limit.md` / 13.32: confirmed (second pass: L1, L2 cut with
  3.0769 mA, L3 pinned at its x0 0 A); `elim_solve` now moves a winding coupled to a
  dependent state by -(M/L_k)·Δi_q. Right limit I(L3) 7.6e-20 -> -1.53846e-3 A (flux
  continuity -0.5·Δi2 = -1.53846e-3), V(n) 96.788 -> 97.025 V (slow-equation oracle 97.041 V;
  the rest is the row's eps = 2.9e-11 s against tau 1.9e-7 s). pwl readings: 0 moved.
  `test_pwl_branch_right_limit_coupled_partner.py`.

### Handover (2026-12-16 wave)
- Confirmed and fixed: 1b, 2, 3, 5. Contradicted, notes above: 1a (forward on dsed: jumps
  integrated in a 2 ps step, not projections) and 4 (pwl t = 0 decision keeps D2 OFF).
- Not done: areas on pwl's ideal-element (branch form) tracker / collapse records; pwl
  flyback avg v(sec_dot) 1.84e-6 V (re-measured 2026-12-17; the flux balance closes to 2.7e-13 V; nothing to fix) against ~0 after the areas (rows, not diagnosed).
- Next: 1a (find where the forward converter's 10 ps mode is integrated across a step and
  book it), then 4.

## Wave 7 (2026-12-16, diagnosed fixes, fix/loop-charges-all-engines)
- [x] (2) `bridge-light-load.md` (13.22, R 1e5 / C 1 mF: trbdf2 7 recharges, dsed 10): the
  diagnosis's classes A / B are CONTRADICTED by the prints it named. At each missed recharge
  (0.01495, 0.03496, 0.05495 s) the step from 0.054919 (h 1e-4) DOES see the pair cross:
  D_a / D_b s0 -0.0114 / -0.0112 -> sg +0.0037 / +0.0037, s1 +0.0040 / +0.0041 V against a
  noise bound 7.5e-4 V, and the zero is located at 0.0549549. The landing's cascade then
  undoes the flip (`net_flip` 0 at 0.0549549, 0.0349550, 0.0149549: the pair reads s0 -2.3e-4
  / +5.1e-5 V at the landed x, its common mode); the next step reads D_b forward within
  noise at its start and lands at the turn-back (0.055045, `net_flip` 0). The recharges
  taken land with `net_flip` 1 (0.015002, 0.045002). Next: decide the pair on its sum in the
  landing cascade (`run_cascade` at "a diode event landing,", ~7124), not in the crossing
  loop. Not changed.
  DONE (wave 8): the print at the landing showed the correction above wrong too: the landing's
  cascade never ran (decide_diodes flipped nothing). The step was located on ONE diode's zero
  (D3 +1.0e-7 V) with its partner still reverse (-1.8e-4 V, pair sum short of zero), both held
  within noise, and the next 90 us step crossed the whole 90 us window. Fix: an OFF diode's
  turn-on with an OFF series partner through a floating island (find_islands, opposite ends)
  is located on the pair's sum and the landing turns both on; the sum's gate is
  held_tolerance (the island's common mode cancels: a 1.4 mV overdrive was under the 1.5 mV
  noise_at). R 1e5 / 1 mF: 7 -> 10 (esdirk43 6 -> 10), v_C within 1e-6 V of dsed,
  n_chatter_breaks 12 -> 0; 3e5 3 -> 8 / 10, 1e6 1 -> 5 / 10 (class A remains). New: esdirk43
  at 3e5 raises v_C 0.54 mV with every diode OFF in the step after a short recharge's
  turn-off (0.0250056 -> 0.0250115 s; right-limit row p 99.30 -> 97.69 V), not diagnosed.
  Readings: trbdf2 2 (diode_bridge_rectifier D2/D3 t_i_peak: equal periodic peaks, i_peak
  unchanged), esdirk43 0.
- (note, not a task — pwl landed 1aace277; the trbdf2/esdirk43 recorder event row is tracked by the DCM-buck item) (3) `dcm-turnoff-right-limit.md`: pwl CONFIRMED (the sw set has one inductor end, so the
  13.13 rule's `rl_cn >= 2` leaves i(L) pinned; right v(sw) 0 V at all 76 turn-offs, -14.68 V
  off v(vout)). A leak-level one-inductor rule (|i| <= 2·Σg_off·v_max, uncoupled windings,
  unknown g_off excluded) gives v(sw) = v(vout) to 4e-15 V, pwl readings 7 in 2 refs, all
  toward dsed. NOT LANDED: the row keeps i(L) at x0 (4.8e-8 A against the slow manifold's
  3.969e-9 A), so the OFF law breaks by the residual and 10 tests in
  `test_restart_right_limit.py` fail (half-wave RL: v(out) -0.3139 -> -3.1e-6 V; the KCL check
  3.1e-7 A > 2e-11). Next: move the set's history to the leak current at the new voltage
  (the "Σ ±(i − u) = 0" move) and re-derive those tests' expectation (the slow-manifold value
  is v_out ≈ g_off-scale, not v_in − i_L/g_off). WIP patch + test:
  `pulsim_wt/diag/wave7/item3_pwl_leak1.patch`, `.../test_pwl_dcm_turn_off_right_limit.py`.
  trbdf2 half not started.
  pwl DONE (wave 8): the KCL break was not a non-floating node: the patch's sets were right
  (sw and the half-wave's {out, nl} are both one-inductor sets fed by g_off), but the row then
  published the cut currents as x0's (`refined`: "the unpinned currents: x0's"). A leak1
  member now keeps the ε solve's own current (its shifted history: the leak at the new
  voltages), so KCL holds. The failing tests encoded the held-current convention; dsed's
  rows read the slow manifold in all three: half-wave RL v(out) -3.1384e-6 V, i(L)
  -3.1384e-7 A (pwl now the same to 5 digits); `_two_diodes` v(a) 8.62 V (was 0, expected 0);
  the stiff-piece closed form now starts from the left current, which the piece still
  integrates from (stored trajectory unchanged, so the right-limit row is NOT the state the
  run continues from for these sets: g_off-scale, 4.8e-8 vs 4e-9 A). `test_a_located_turn_
  off_row_reads_the_off_law[half_wave_rl]` had g_off 1e-9 where the yaml says 1e-6.
  DCM buck: right v(sw) - v(vout) -14.68 V -> < 1e-3·24 V at every turn-off. pwl readings
  12 in 7 references, all toward dsed (cmpstat's TOWARD/AWAY tag is inverted: it prints
  TOWARD when the BASE is closer). trbdf2 half not started.
  FOLLOW-UP (wave 9): the leak1 set made the 10 ns DCM buck's turn-off rows take the
  pinned_rich extrapolation 2·x(ε) − x(2ε); c_out read the capacitor current from ε's companion
  alone, so the row's 2.3e-13 V move of v(out) went through C/ε (1.6e7 S): KCL at `out` off by
  1e-6..3.8e-6 A (3 test_recorder_device_readings ids). c_out now extrapolates the capacitor
  currents with the row (each solve's companion on its own histories). The slow-manifold row
  is kept (v(sw) = v(out), as dsed). pwl readings: the same 12 in 7 refs as 1aace277.
- [x] (6) `speed/2_linear_assembly.md`: path halving in `leak_island`'s find (089084fe).
  Readings sweep pwl and trbdf2: 0 differing, 0 md5 changes. No counter test (it needs the
  lambda moved into a free function, not done); the other `root` lambda (mark_cuts_new) left.

### Handover (wave 7)
- Done: item 0 (a906ab12), 1a (f173b92e), the push blockers (stub + snubbed-diode test,
  f43e2374), item 6 (089084fe). Item 2 contradicted (notes above). Item 3 pwl half as a WIP
  patch (not landed). Items 4 (dsed short conduction judge) and 5 (requested LM on shockbuck)
  not reached.
- Not run: the full C++ build since f173b92e (only `pulsim_core_dsed_tests` built: 162 cases
  pass); layer2 / layer4 / mode C++ targets that include the dsed adapter not rebuilt.

### Handover (wave 8, 2026-12-16)
- Done: item 1 light-load bridge pair located on its sum (cb3763ea); coordinator A+B docs
  for f173b92e (fbfd8f85); C impulse at a window boundary belongs to the window that starts
  there, 1e-12 relative snap (ab8ffde3; the coordinator proposed "ends there", but its own
  expected numbers, +4.72e-5 / -4.72e-5, and dsed are the half-open [t0, t1) rule);
  item 2 pwl half (1aace277).
- Not reached: item 2 trbdf2 half (6.3 V / 24.0019 V trapezoidal probe right limit; its
  xfail stays in `test_pwl_dcm_turn_off_right_limit.py`), items 3 (dsed short conduction
  judge), 4 (requested LM on shockbuck), 5 (pwl shared-capacitor charges).
- Open from item 1: esdirk43 at R 3e5 / 1 mF raises v_C 0.54 mV with every diode OFF in the
  step after a short recharge's turn-off; class A misses (no stage inside the window) remain
  at 3e5 / 1e6 / 10 mF.
- Open from item 2: the leak1 right-limit row is not the state the run continues from (the
  step after starts from the left current: g_off-scale).
- Not run: full ctest / pytest; C++ targets other than layer2, layer5*, dsed;
  readings sweeps for esdirk43/dsed after item 2 (pwl only; item 2 touches run_transient.hpp).

### Handover (wave 9, 2026-12-16)
- Item 0a done (24011174): the 3 `test_every_row_obeys_kcl_and_the_diode_law[*dcm_buck_10ns*]`
  failures. Print: the leak1 rows went down pinned_rich (rich=1, ε 2.93e-12 s), refined() took
  2·x(ε) − x(2ε), which moved v(out) by 2.345e-13 V, and c_out read the capacitor current from
  ε's companion alone (C/ε = 1.6e7 S): 3.75e-6 A, the KCL break. c_out now extrapolates each
  capacitor current, 2·i(ε) − i(2ε), each on its own solve's histories. The slow-manifold row
  (v(sw) = v(out), dsed's) stays. A first guess (extrapolate the leak1 current with the
  voltages) changed nothing: i(ε) = i(2ε) there. Recorder file + right-limit + DCM + stiff
  overshoot files: 217 pass; fuzz 0..60 clean; pwl readings: the same 12 in 7 refs as 1aace277.
- Item 0b NOT fixed: `test_interp_standdowns_are_counted` (floors 0). The floor stand-down no
  longer happens on any circuit tried: bridge1_vf07 / vf0 / bridge3_cfilter at V_th 0 and 0.7
  over 21 ulp draws of C each; bridge1 tied to ground through 1e6..1e12 Ω; R 10..1e3 x C 1e-4 /
  1e-3; half-wave into 1 mF through 1 mΩ / 1 uH / 100 uH; 3-phase with Id 10 A and Ls 0..1e-3;
  dt ceilings 2e-3..2: all read n_interp_standdowns_floor 0 (jump 0..2, rejects 0..190).
  Consistent with the guess that cb3763ea (pair turn-on located on the sum) removed the chain,
  not proven (no build of the parent). The test still fails; its assertion was NOT weakened.
  Next: a circuit whose interpolation deviation falls with h but stays above 1 down to h_lo (or
  a C++ test that drives tb_error's reject chain to h_lo), then point the test at it.
- Item 3 (`newton-promoted-lm-exit.md`, side defect) CONFIRMED and PARTLY fixed, NOT landed:
  requested LM aborts trbdf2 shockley_buck at 1.5e-5 (50 iterations, ||res|| 0.30 A, |b| 8e10).
  Retaking a budget-exhausted requested-LM solve as a plain one (floor_accept's retake, shared)
  removes the abort (65 retakes, all converge), but then 10 stored rows break the switch-node
  KCL by up to 198 V implied (2e-7 A at a 1e-9 S node, DCM idle, iL ≈ 0; first at 2.56e-4 s);
  pwl + LM and trbdf2 without LM read <= 1.2e-11 V. Those rows are not the retakes (each
  retake converged plainly), so another requested-LM acceptance on trbdf2 is loose; landing the
  retake alone would turn a refusal into wrong rows. Patch:
  `pulsim_wt/diag/wave9/item3_lm_budget_retake.patch`; test: `diag/work4/test_13_28.py` (its
  golden_baseline path now points at this tree). Next: print which exit accepts those 10 rows.
- Not reached: items 1 (trbdf2 DCM turn-off right limit), 2 (dsed short conduction judge),
  4 (pwl shared-capacitor charges), 5 (trbdf2 bridge re-entry charge).
- Not run: full ctest / pytest; C++ test targets (only `_pulsim` rebuilt after 24011174; the
  earlier full build at the first edit is stale); readings sweeps for trbdf2/esdirk43/dsed (the
  fix is pwl's right-limit path only).


- [ ] 13.22 follow-up (2026-12-16): positive coverage of `n_interp_standdowns_floor` is owed as a C++ test that drives a reject chain to the step floor; `test_interp_standdowns_are_counted` no longer produces one since cb3763ea cured the pair turn-on (the Python test keeps the per-cause and ratio checks).

## Wave 10 (2026-12-16, diagnosed fixes + review HIGH, fix/loop-charges-all-engines)
- [x] (1) `dcm-turnoff-right-limit.md`, trbdf2 half (b825a0f7). The diagnosis's cause is
  CONTRADICTED by the print it named: `record_right_limit` does run its back-substitution (factor
  resident, ok=1, 0 sets) at all 79 turn-offs; the result's right-limit row held i(L) at the left
  value 4.8e-8 A (v(sw) 0 V). The 6.3 / 24.0019 V numbers are the recorder's event row, which on
  trbdf2 is the cascade's settled trapezoidal probe (hooks->event), not the right limit. Fix: an
  uncoupled inductor alone in a set only OFF leaks touch, at a leak current (|i| <= 2·Σg_off·v_max,
  pwl's leak1), has its held row replaced by di/dt = 0, when tau = L·Σg_off < kParasiticFraction ·
  (time between the surrounding gate edges), dsed's exact_settle_length rule. Right-limit rows:
  v(sw) - v(vout) -18.9..+3.5 V -> 7e-15 V; i(L) 3.9686e-9 A = the slow manifold
  g_Q(24 - v_o) - g_D v_o; buck + boost match dsed at g_off 1e-9..1e-3 on both engines.
  Tried and dropped: feeding that row to the recorder's event hook (the recorder reads capacitor
  currents through the probe's companion: KCL broke by up to 3.9 A on 9 recorder tests). Left:
  the recorder event row (xfail kept, reason updated); at RL 30 one turn-off's probe overshoot
  turns the MOSFET body diode ON at the same instant (second record replaces it). Readings: trbdf2
  1 (half-wave avg v(n_l), toward), esdirk43 4 in the half-wave (3 toward, rms v(out) away 1e-5
  relative).
- [x] (R) Review HIGH against 1aace277 / 24011174 (pwl leak1 ignored the mode's speed): the leak1
  rule now also needs tau = L·Σg_off < kParasiticFraction · (time between the surrounding gate
  edges), the rule dsed applies with its output rule on. c6.py sweep: g_off <= 1e-8 slow manifold,
  >= 1e-7 held 4.8e-8 A (was a jump to -0.023 A at 1e-3), as dsed, buck and boost
  (`test_leak_mode_right_limit_resolution.py`, 30 cases, fuzz 0..60 clean). OPEN: pwl readings 10
  in 6 refs moved AWAY from dsed by 1e-4..3e-3 relative (min:i(L) on buck/boost CCM refs, PFC duty):
  there dsed collapses by its OTHER branch (no exact step, e.g. vcswitch: tau < dt_max/100), which
  pwl cannot see. Needs a decision: mirror that branch (needs dsed's has_exact_step per circuit) or
  accept.
- (note, not a task — dsed judge 08045525; shared capacitor 819d89cd; re-entry 73751ef7; requested LM on shockbuck 41cc0ad6) (2)..(5) not reached: dsed short conduction judge, pwl shared-capacitor charges, trbdf2
  bridge re-entry charge, requested LM on shockbuck.

### Handover (wave 10, 2026-12-16)
- Done: item 1 trbdf2 (b825a0f7), the review HIGH on pwl leak1 (next commit). Open: the pwl
  readings above; trbdf2 recorder event rows at leak modes; the body-diode turn-on at a probe
  overshoot (RL 30 Ω DCM buck, t = 4.2597e-4).
- Not run: C++ test targets (only `_pulsim` rebuilt), full ctest/pytest, dsed sweep (dsed untouched).
  Baselines of this wave: `.scratch/w10/base_*.jsonl` (fc253be5).

## Wave 11 (2026-12-16, fix/loop-charges-all-engines)
- [x] (0) The 10 pwl readings 13739e9c moved away from dsed (6 refs). The guess (dsed collapses
  the leak mode by its no-exact-step rule, tau < dt_max/100) is REFUTED by the print: every
  dsed projection on textbook buck / boost_classic / PFC / interleaved / hard-switching buck runs
  with an exact step and the output-rule cut (thr 4e10..4.5e11 /s, tau cut ~1e-11 s); the leak
  mode (47 uH · 2e-6 S = 9.4e-11 s) is NOT projected. dsed HOLDS it at the instant too (first
  sample -2.12681e-5 A) and integrates it to the slow manifold in ~1 ns (-2.12700e-5 A).
  Real cause: min:i(L) is the trajectory's extreme, reached 1 ns after the turn-off, between
  pwl's rows. pwl's rows are each right: its held right limit = dsed's instant, its next grid
  row (34 ns later) -2.126847e-5 = the manifold plus 34 ns of slow drift (dsed slope 4.5e-8
  A/us: -2.12700e-5 + 1.53e-9 = -2.12685e-5). 1aace277's collapsed row happened to put a
  sample on the extreme. PFC duties: the stored D1..D4 masks are identical (534 changes, same
  instants) under both rules; only the duty read through the right-limit rows changes.
  Tried the decided second rule (tau < dt/100 also collapses): all 10 readings return exactly to
  fc253be5, but test_leak_mode_right_limit_resolution fails pwl buck/boost at g_off 1e-7 and
  1e-5 (row reads 0 V where dsed holds 33..35 V): the proviso fails, not landed. Accepted as a
  sampling artefact; no code change.
- [x] (1) Light-load bridge beyond 1e5 Ω, not fixed. The guess (the first step after a located (duplicate of line 2730)
  turn-on keeps the pre-event size) is CONTRADICTED for trbdf2 by the rows (R 3e5, 1 mF, dsed
  windows 27.89 us at 14974 + k·10000 us): at the two missed windows one step (from -3.80 us,
  ~92 us) crosses the whole window with the pair reverse at t, t+γh and t+h. Tried (patch kept:
  `.scratch/w11/item1_attempt.patch`, not landed): (a) a parabola through the three readings of
  each OFF diode and OFF pair sum, retaking the step to end at a forward vertex — it fires
  (t 24.97035 ms, h 100 -> 29.7 us) and the retaken step ends with D1 +1.18 mV, D4 +2.13 mV
  forward, but no turn-on follows: the next step (h 1 us) holds them because noise_at reads
  7.5e-2 V (the island bound grows as 1/h) against a 3.3 mV pair overdrive; (b) admitting a pair
  whose committed sum clears its held tolerance in the held path: no change (8 of 10 at 3e5,
  6 of 10 at 1e6). Next: the turn-on after the retake must be taken on the pair's sum where
  it is decided (decide_diodes / the held path's re-decision), not only in the locator.
  esdirk43 at 1e6: the turn-on lands at the window start (sum +7.7e-9 V) and the next step
  (26.7 us) overruns a 16 us window; the pair's whole conduction current (<= 1.4e-4 A =
  C·dv/dt) is below the ON diodes' held bound, so its turn-off is never a clear crossing.
- (note, not a task — landed as 08045525 (wave 18 (1)); the forward D_rect split is in progress) (2) `dsed-short-conduction-judge.md`: the judge cause is CONFIRMED by its print (t = ton
  4.68e-9: D1's ON mode at d = 1e2·h_e = 200 ps reads sig +1.58e-8, clear 0, bad 1; at 1e4·h_e
  +3.03e-6). Tried (patch `.scratch/w11/item2_attempt.patch`, not landed): seed judge_clear_
  for ON diodes at d0 = min(h_e, cap) and skip a d0-clear diode at both horizons. It works on
  the boost: 0 -> 10 conductions at t_c 100 / 190 ps, each located 95.9 ps long (closed form
  100 ps), no cut_set. But the dsed sweep moves forward_converter.yaml (32 readings): D_rect
  n_impulses 6 -> 100, E_impulse 2.2e-6 -> 1.24e-4 J, P_avg 1.651 -> 1.211 W (trbdf2 1.122,
  esdirk43 1.135; no oracle graded) — exactly the case the diagnosis said must not move (its
  94 gate-off repairs). Next: grade the forward's D_rect energy per gate-off on a closed form
  (or tell its repairs from a self-commutating conduction) before landing. The test
  `test_dsed_sub_horizon_conduction.py` is in as xfail(strict=False).
- (note, not a task — wave 12 (1) 819d89cd, (2) 73751ef7) (3) pwl shared-capacitor charges, (4) trbdf2 bridge re-entry charge: not reached.

### Handover (wave 11, 2026-12-16)
- No engine code landed. Item 0 closed as a sampling artefact (notes above); items 1 and 2
  diagnosed with attempts saved as patches in `.scratch/w11/`; 3 and 4 not reached.
- Build at HEAD (`_pulsim` only, -j1); C++ test targets not rebuilt. Before sweeps used:
  `tools/readings/base_fc253be5` (dsed, pwl unchanged since), `.scratch/w10/n1_*` (trbdf2).

## Wave 12 (2026-12-16, fix/loop-charges-all-engines)
- [x] (1) pwl shared-capacitor charges / impulse 3.4 (wave 11 item 3; the wave-before's item 4
  correction held: the tracker's share D1 6.667e-6 C plus the collapse record with no charges,
  mask 0b01). `record_ideal_fast` now takes the instant's mode as the stamped one plus each OFF
  diode that alone carries a jumped node's charge forward; when one is added the event is one
  transfer: the collapse merges into the tracker's record of that commit, charges by
  `loop_charges` over the whole jump. Records 6.667e-6 / 0 C (2 records) -> 6.000e-6 / 2.000e-6
  C (1 record, dW 3.6e-5 = oracle; trbdf2 same); ∫i(D2) -3.3e-17 -> 2.000e-6 C. pwl readings: 0
  moved. `test_pwl_shared_capacitor_charges.py`.
- [x] (2) trbdf2 bridge re-entry charge / impulse 3.6 (wave 11 item 4). Print confirmed where the
  charge is: not the rows but the right limit at the re-entry (sample 4), which read the event
  probe's jump as λ/h_probe (i(D1) = -6.33e6 A); the step's trapezoid from it booked -1.58e-6 C.
  No record: `project_diode_entry` took only V_th > V_f gaps. It now also takes a loop the event
  probe moves by more than 1e-9 of the states' scale (a pair held OFF in the noise band while
  the capacitor drooped). ∫i(V) -1.632e-6 -> -4.9984e-8 C (oracle -0.01·(5e-6 - 1.6e-9) =
  -4.9984e-8; the 1.58e-11 C impulse through the source is item 5's shortcut); record D1/D4
  1.582e-11 C = C·Δv. trbdf2 / esdirk43 readings: 0 moved; commutation golden unchanged.
  Start mode (the diagnosis's part 1, pair ON at zero overdrive) not changed.
  `test_trbdf2_bridge_reentry_charge.py`.
- [x] (3) `esdirk43-rcd-residual-spike.md`: partly contradicted by its print. The right limit
  (v(d) 336.4 V, i(Lp) 3.36e-5 A, Dc OFF) is a true x(t+) at finite g_off, and the mode is not
  0.8 ps: `record_post_event`'s instant test fails on all 170 turn-offs (BE over dt_rec
  2.5..4.2e-11 vs 2·dt_rec disagree), so no post-event row and no restart; esdirk43 then took
  one 0.35 us step and read its chord from 336 V. Fix (not the proposed projection): on
  esdirk43, a non-instant turn-off caps the next h at 10·dt_rec, so the steps resolve the
  decay as TR-BDF2's estimate does (rows 3240 -> 4678 on this circuit). avg v(d) 53.585 ->
  46.237 V (volt-second oracle 46.337; the -0.10 rest is esdirk43-chord-readings). esdirk43
  readings: 108 moved in 12 refs (53 TOWARD dsed, 55 AWAY). Flux balance per uncoupled
  inductor (avg v(a) - avg v(b) = L·Δi/T): 8 of 9 TOWARD (cl_buck_pi L1 imbalance -0.117 V ->
  7e-6 V, cl_buck_aggressive 0.038 -> 4e-7, sepic L1 0.043 -> 0.006, L2 0.045 -> 0.008, cuk
  L1 0.034 -> 0.020, L2 0.035 -> 0.021, forward L_o 0.120 -> 0.0012, active-clamp Lo 0.076 ->
  0.045); diode_half_wave_rl_load L1 AWAY by 1.0e-7 V (1.7948e-5 -> 1.8049e-5 against 0).
  Not graded: coupled windings (no M term in the check), the AWAY loss readings (rel <= 1e-4:
  cl_buck SH/Dfw, sepic/cuk S1, half-bridge D1, active-clamp D_rect/R_sec/T1.s i_avg 1e-5),
  psfb max v(p)/v(s*) (+2 %, already 70 % off dsed), chatter-gap counts. trbdf2: 0 moved.
  `test_esdirk43_rcd_turn_off_decay.py`.
- [x] (4) `trbdf2-start-probe-noise-slot.md` / 13.31: confirmed by its print (draw k = 1: Cth dv
  -3.55e-15 V over the 1.01e-15 s probe, slot i_prev -7.04e-4 A; draws 0, -1, 3: dv 0, slot 0).
  Both start-probe branches (commit and slots-only) now put back the init slot of a capacitor
  whose dv is within 4 ulp of its nodes (either state). n_reject over fuzz draws 0..60 at rtol
  1e-8: 8 on 33 draws -> 0 on 61; the kicked-junction test's bound 16 -> == 0 (no derivation
  needed: tightened). trbdf2 readings: 1 moved (chopper_with_rc_snubber Rsn P_avg, below the
  printed 6 digits); esdirk43 (against item 3's sweep): 4 on the same snubber, rel <= 2e-5
  (i_avg toward dsed, i_rms / P_avg / E_total away). Not graded by an oracle: a round-off
  slot's removal, 3 orders below the snubber's 3 % gap to dsed. Sensitivity runs keep the
  probe's slot (shortcut in the code). `test_start_probe_keeps_a_noise_capacitor_slot`.
- (note, not a task — 21700fbb (impulse 3.1); factor reuse in wave 16 (2); the sine part is a documented refusal) (5) `source-zero-time-charge.md` (impulse 3.1) and (6) `speed/1_factor_reuse.md`: not
  reached (token budget).

### Handover (wave 12, 2026-12-16)
- Landed: 819d89cd (pwl two diodes into one capacitor), 73751ef7 (trbdf2 late pair re-entry
  record), 09447045 (esdirk43 non-instant turn-off resolved), c33717dc (start-probe noise slot).
- Build at HEAD: `_pulsim` only; C++ test targets not rebuilt, full ctest/pytest not run.
- Sweeps used: `.scratch/w12/{pwl1,tr2,es2,es3,tr4,es4}.jsonl` against base_b78caa14.
- Next: item 5 (C++ `loop_charges` source charges + Python `_impulse_term`, two tests to
  change: S + V = 1e-5 -> 0), then item 6. Item 2's start mode (pair ON at zero overdrive) and
  item 3's coupled-winding oracle and small AWAY loss readings are open.

## Wave 13 (2026-12-16, fix/loop-charges-all-engines)
- (note, not a task — re-landed differently as 08045525 (wave 18 (1))) (1) dsed sub-horizon conduction (wave 11 item 2, `dsed-short-conduction-judge.md`): REVERTED
  after the full suite (ten paralleled bridges, 3 tests: Db5a ON carrying -1.08e-6 A at 13.27 ms,
  DiodeModeInconsistentError; the d0-clear diode is skipped at both horizons and nothing locates
  its turn-off; the diagnosis's bisection over (0, 1e2·h_e] in first_departure_ is the missing
  half). Patch `.scratch/w13/item1_landed.patch`. The forward grading below holds for it: the
  wave-11 patch landed as tried (`judge_` seeds `judge_clear_` for ON diodes at d0 = min(h_e,
  cap)). Boost: 0 -> 10 conductions (95.9 ps vs 100 ps closed form). Oracle for the forward's
  32 moved readings: `E_total` leaves the impulse out, so the energy balance (Vin energy - stored
  change - every loss incl. `E_impulse_total`) closes on both builds (residual +0.0005 /
  -0.0003 W; SW + D_rect 8.162 W) and cannot tell SW from D_rect; L_o flux imbalance 1.62e-5 V
  on both. The split, graded against trbdf2 converged on the same finite-g_off circuit (rtol
  1e-7 / 1e-9: D_rect 1.1213 / 1.1213 W, SW 7.0404 / 7.0409): D_rect 1.652 -> 1.273 W, SW
  6.510 -> 6.890 W (error 0.53 -> 0.15 W). Before, the guard repaired D_rect OFF with the
  primary and the whole transformer energy was SW's impulse (3.68 W, 94 cuts); now SW's g_off
  conduction carries it and D_rect's own opening cut is its impulse (0.062 W, 100). Open: the
  0.15 W rest. dsed readings: 32 moved, all forward_converter. Script `.scratch/w13/fwd_bal.py`.
  `test_dsed_sub_horizon_conduction.py` (xfail removed + forward split test).
- [x] (A, coordinator) 73751ef7 over-recorded: a located V_th = V_f landing (clamp, zero-threshold
  diode across C) sits at its offset (2.4e-10 / 1.1e-9 V) and the probe moves the whole loop
  voltage to 0 (41 records of 1e-17..1e-15 C). A re-entry move is now a jump only when it is
  under half the loop's voltage (bridge: 1.58e-5 of 20 V keeps its record). trbdf2/esdirk43: 0
  readings moved. Fuzz 0..60: 16 seeds fail `test_trbdf2_closed_form_and_pwl_parity[clamp]` on a
  t = 0 capacitor_loop record with empty charges (start path, not project_diode_entry; open,
  not mine). Commit 5ef26d39.
- [x] (B, coordinator) 09447045's esdirk43 step cap broke the VSI dead-band workaround (5.2..7.5
  kV vs dsed 557 V): the VSI's residual is the locator's 8e-7 A of 13 A. The cap now needs the
  smallest inductor current at the right limit above 1e-6 of the largest (RCD 1e-4..1.5e-3).
  esdirk43: 27 readings moved in 4 refs (18 toward, 9 away; half_bridge_transformer_dc avg
  v(sec_p) -12.30 -> -12.01 vs dsed -12.29: part of 09447045's gain given back, coupled winding,
  no flux oracle run). Fuzz 0..60 clean. Commit 5d77dc82.
- (note, not a task — landed as 21700fbb, 712785b1, 0a32fb3b) (2) impulse 3.1 source zero-time charge: WIP, not landed, `.scratch/w13/item2_wip.patch`.
  C++ (`loop_charges` keeps voltage-source charges; `list_source_charges` lists the source on
  pwl / dsed / trbdf2 / both run_transient sites) + Python `_held_factor_term` (slope at the
  record's instant; held = v() of source-held nodes from the right limit, else left = right).
  The diag test passes on all three engines (∫i(V) -1.005e-5 C, ∫v(a)i(V) -1.005e-4 J), but 16
  tests fail with it: the two S + V = 1e-5 pins (expected), plus test_switch_state_record
  expression probes, test_trbdf2_diode_loop_at_start x3, gated_capacitor_loop x2,
  source_across_capacitor_start x4, source_edge_across_capacitor, bridge_reentry, exact_route
  ten bridges: not triaged (each likely an expectation that the source reads regular part only).
- (note, not a task — factor reuse in wave 16; requested LM 41cc0ad6; esdirk43 Hermite is tracked by the chord readings) (3)(4)(5) not reached.

### Handover (wave 13, 2026-12-16)
- Landed: 5ef26d39 (A), 5d77dc82 (B); a27428ea (dsed sub-horizon) reverted by the next commit.
- Full suite at 5d77dc82 (before the revert): 3 failed (the ten-bridge tests, from a27428ea). Build at HEAD
  (`_pulsim` only). Before-sweeps: `.scratch/w13/{ds1,trbdf20,esdirk43A,esdirk43B,pwl0}.jsonl`
  (pwl0 / trbdf20 are HEAD-equivalent for pwl / trbdf2).
- Next: item 2 from the WIP patch (triage the 16 tests), then factor reuse, LM, esdirk43 Hermite.

## Wave 14 (2026-12-16, fix/loop-charges-all-engines)
- [x] (0) Round-off records at t = 0 (wave 13 A's open item): the record was the trbdf2 commit
  path's D4 `reinit.record` (sample 1, devices [D], charges unset), not the start probe: the
  clamp's first step read a loop residual of 2.4e-23 V on a capacitor at 0 V (λ 2.4e-28 C), and
  the relative test `|r| <= 1e-12·scale` has no scale there. `reinit.record` (both the single
  and the grouped projection; pwl + trbdf2 share it) now also skips a residual under 16 ulp of
  the largest entry of either state. Fuzz 0..60: clamp parity 16 -> 0 fails,
  `test_trbdf2_ideal_diode_onto_capacitor.py` 0 -> 0; readings trbdf2 / esdirk43 / pwl: 0 moved.
  Test `test_trbdf2_clamp_start_files_no_round_off_record` (the seed-2 draw).
- [x] (CI) `test_trbdf2_sine_rectifier_turnoffs_commit_at_their_landing[1e-09-conductance]` failing on
  every Linux / Windows job: the pair in the assertion is (dc/dRL, closed form), not two instants;
  event times agree to 1e-16 s on every draw. Reproduced by the fuzz on 21 of 61 seeds (seed 3 gives
  Linux's 0.0161092940886). Cause (printed): on those draws the turn-off lands by interpolation
  (bracket at its 1.15e-10 s floor but 1.086e-6 s after the step's start) and `sens.carry` moved
  dq/dp by explicit Euler over the whole 1.086 us: +9.9e-8 at the landing row. The bracket's A end is
  a trapezoidal solve from (t, x), so the sensitivity now takes that stage (resident factor at ta - t,
  or a standalone one from `PwlSegmentCache::standalone_factor`, cache untouched) and carries only the
  sub-floor rest. Fuzz 0..60: 21 -> 0 (both params); sensitivity suites 285 pass. Runs only under
  sensitivities: readings not swept. Test `test_trbdf2_sine_rectifier_interpolated_turnoff_keeps_its_stage`.
- [x] (review HIGH, 5d77dc82) esdirk43 post-turn-off cap: the trigger took the smallest current of
  EVERY inductor, so an idle 1 mH inductor (0 A) switched the cure off (RCD flyback avg v(d) error
  -0.10 -> +10.14 V). It now looks only at the inductors the turn-off left decaying (those the two
  record BE solves still move; all if a solve failed), each against its own running peak |i|: idle
  inductor -0.0984 V vs -0.0999 V alone (the 1.5e-3 V gap is grid noise: trbdf2 itself moves 1.4e-6
  relative with the idle inductor, 11254 vs 10867 rows, so 1e-6 relative is not reachable; the test
  pins both against the volt-second oracle at 0.2 V, as before). Lp = 20 uH (11.92 V; HEAD 11.59 by
  the global ratio's chance): SAME trigger, not a second cause: Lp's leftover 6.3e-5 A is 2.9e-7 of its
  own 220 A peak, under the 1e-6 materiality; forcing the cap reads -0.086 V. A current ratio cannot
  separate it from the VSI's locator leftover (6e-8): OPEN, needs a criterion on the leftover's cause
  (switch leakage vs the locator's residual). VSI dead-band test green, fuzz 0..60 clean (both files).
  esdirk43 readings: 37 moved in 5 refs (12 toward, 25 away; psfb spike peaks 3 %, the rest <1e-3
  relative). MEDIUM active_clamp_forward T1.s avg vL - dλ/T: 0.122 before and after (unchanged: not
  this trigger; Lo -0.045). Comment of 5ef26d39 corrected (less than the loop capacitors' averaged
  voltage, sources left out).
- (note, not a task — landed as 21700fbb (wave 15)) (1) impulse 3.1 source zero-time charge: PARKED, `.scratch/w14/item1_wip.patch` (wave 13's WIP
  plus two fixes it lacked: trbdf2 `record_source_share` now books the source's loop_charges under the
  share's mode instead of 0 (start + source edge), and pwl's non-structural jump record lists the
  source when no switch touches the capacitor (a pulse edge into C || R). With them the pulse edge reads
  -1.004e-5 C on trbdf2 and pwl alike (oracle -1e-5 impulse - 4.0e-8 regular). Triage of the 16 (wave
  13 list): all expectations that predate the booking, none double counting where checked: the S + V
  pins (-> S + V = 0), gated loop and bridge re-entry (the record now also lists V with -q: KCL at the
  source node), source_across_capacitor_start x4 and the gate-edge case (trbdf2 read the regular part
  only: fixed by the share booking above), diode_loop_at_start into/out_of_diode (sum V's charges over
  records: -(C·10 + 5e-6) / -(1e-5 - 5e-6)), bridge `v(a)*i(V)` now refused (v(a) floats with the
  common mode: the refusal is the rule), switch_state_record expression probe no longer raises (not
  examined). Not yet: test edits, rebuild + rerun with the two new fixes, sweeps, dsed.
- (note, not a task — factor reuse in wave 16; LM 41cc0ad6; dsed bisection replaced by 08045525) (2)(3)(4) not reached.

### Handover (wave 14, 2026-12-16)
- Landed: 6c2d55d3 (item 0), c3622f16 (CI sensitivity), 71377563 (review HIGH esdirk43 trigger).
- Full suite at 71377563: 10176 passed, 0 failed. Build at HEAD (`_pulsim` only). Before-sweeps for
  the next item: `.scratch/w14/{i0_trbdf2,i0_pwl,es_trig}.jsonl` (HEAD-equivalent), dsed `.scratch/w13/ds1`.
- Next (wave 15: item 1 landed 21700fbb): apply `.scratch/w14/item1_wip.patch`, rebuild, rewrite the 16 expectations as charge balances,
  then factor reuse, requested LM, dsed sub-horizon bisection. Open: esdirk43 RCD at Lp = 20 uH (cap
  materiality), active_clamp_forward T1.s 0.122 V.

### Handover (wave 15, 2026-12-17)
- Landed: 21700fbb impulse 3.1 (a voltage source books its zero-time charge on trbdf2 / pwl / dsed).
  Sweeps trbdf2 / pwl / esdirk43 / dsed: 0 readings moved. The refusal that stopped
  (`v(out)*i(D1)`, `v(out) + i(D1)*(v(sw) - v(out) + 1)` at the snubber dump) was a defect: the
  event view's two rows at a record both read the pre-impulse state (v(sw) - v(out) = 0.7 V on both
  while it falls to ~0), so "equal rows" proved nothing; v*i now takes v*q only for a voltage a
  chain of DC sources holds, read on the stored row after the instant (the view's start right limit
  read v(p) = -7.8e18 V on fuzzed floating half bridges). Open: pwl's start leaves a capacitor
  charged straight from V off V's charge when a diode loop shares another one (strict xfail
  `test_pwl_books_the_source_share_at_start`, -5.05e-6 vs -1.505e-5 C); sine sources hold nothing.
- Item 5 (esdirk43 short steps after a turn-off), NOT landed: `.scratch/w15/item5_commutation_trigger.patch`.
  Confirmed by print: the BE pair (d, 2d) fits i(d) = i_s + A/(1 + d/tau); i_s = i0 - (i0 - i1)(1 + rho)/(1 - rho),
  rho = (i1 - i2)/(i0 - i1). i_s: RCD Lp 20 uH -5.8e-5, 200 uH -1.7e-5, 2 mH -2.1e-6 A; DCM buck
  (cl_buck_aggressive_pi) -2e-6..-4.9e-6 A; VSI dead band 5e-10..1.3e-9 A (pure cut-off). Trigger
  |i_s| > atol + rtol*i0: RCD sweep (6 cases, test in the patch) and spwm pass; cl_buck_aggressive_pi
  avg v(sw) 6.97512 -> 7.01274 (dsed 7.01349). BLOCKER: cl_buck_pi moves AWAY, avg v(sw) 4.82646
  (= dsed 4.82645) -> 4.82371, v(n_l) the same 2.75e-3 V (a closed loop: the duty sequence changed);
  half_bridge_transformer_dc D1 loss 0.04193 -> 0.04194 (dsed 0.04165). Next: print i_s on cl_buck_pi.
- Not reached: factor reuse, requested LM, dsed sub-horizon bisection.

## Wave 16 (2026-12-17, fix/loop-charges-all-engines)
- [x] (1) esdirk43 short steps after a turn-off: the wave-15 commutation trigger alone was WRONG on
  cl_buck_pi (flux oracle: avg v_L -2.74e-3 V against L*i(T)/T = -8.7e-14 V; before 7.3e-6 V). The
  guess (controller sees other steps) is refuted: states, v(out), i(L1) unchanged; the patch REMOVED
  short steps at a DCM cut-off (i_s ~ 9e-9 A, leftover 1e-5 A) whose right limit (v(sw) = 0 with
  1e-5 A in g_off) a 0.5 us chord joined to 5 V. Landed: trigger = leftover ratio OR commutation,
  the ratio judged on the peak of the conduction being ended (the run's peak was the start-up
  16.8 A on cl_buck_aggressive_pi). cl_buck_aggressive_pi avg v(sw) 6.97512 -> 7.01349 (dsed
  7.01349), flux residual 3.9e-7 V; cl_buck_pi unchanged 4.82646. esdirk43: 22 readings in 3
  references moved (cl_buck_aggressive TOWARD; half_bridge_transformer_dc D1 loss 0.04194 AWAY by
  1e-5 W; diode_half_wave_rl_load avg v(n_l) 1e-7 V AWAY at noise); trbdf2 0 moved.
- [x] (2) factor reuse (`diag/speed/1_factor_reuse.md`): `NewtonWorkspace::factorize_or_reuse` keeps the
  factor when J's values are memcmp-equal to the last factorised ones (same solver, forgotten on
  every new analysis); new counter `newton.factor_skips`. Shockley buck pwl 1 ms: 32646 iterations
  -> 19570 factorisations + 13076 skips (40 %); trbdf2 25734 -> 21374 + 4349. Readings: 0 moved and
  0 md5 digests differ on trbdf2 and pwl (113 each). Golden `mosl1_trbdf2`: only
  `.newton.factorizations` / `.stats.n_factorizations` 22655 -> 21158 recorded again. The
  sensitivity audit's short-probe count now adds the skips (its second factorisation repeats).
  Fuzz 0..60: 0 failures except the bit-identity golden, which no fuzzed run can match.
- [x] (priority, review) loop-record floor of 6c2d55d3 per loop: LANDED wave 17 (see below). Patch
  `.scratch/w16/prio_loop_own_floor.patch` (16 ulp of the largest |v| of the loop's own nodes,
  |i| of a cut set's inductors) + test `.scratch/w16/test_loop_record_own_round_off.py` (delta
  1e-12..1 V, alone / beside the 1 kV closure, trbdf2 + pwl): before 5 fail (delta 1e-5..1e-1 beside
  1 kV, trbdf2), after 52/52 pass. It re-breaks `test_trbdf2_clamp_start_files_no_round_off_record`:
  there the loop's nodes sit at 0 and 2.38e-23 V (the step's x: V(n) 2.38e-23 V, I(D) 1.88e-4 A),
  so a volts-only loop-own floor (8e-38 V) cannot hide it; the old floor hid it only through
  I(D)'s 1.9e-4 A (units mixed). Needs a volts floor from the loop's own closing current
  (|i_D| * h / C or |i| / G_nn of the loop's nodes), i.e. h or the matrix passed to
  `ReinitTracker::record` at its four call sites. Owner/coordinator decision.

### Handover (wave 16, 2026-12-17)
- Landed: 85ddddfa esdirk43 turn-off trigger (ratio on the ending conduction's peak OR commutation),
  c17b2296 Newton factor reuse. Before-sweeps of all four engines: `.scratch/w16/b0_*.jsonl`.
- Not landed: the review's priority loop-floor fix (see the line above: conflicts with the clamp
  start test; patch + test in `.scratch/w16/`). The review's MEDIUM (21700fbb on a 100 V bus with a
  bare 10 nF across the switch closing onto 1 uF || 100 Ohm, `review_2026-12-17e/work/e1.py circC`:
  pwl files a second charge-less record and skips V's 1e-4 C, trbdf2 files none and reads
  +4.78e-4 C; dsed exact; `v(bus)*i(V)` answers where it should refuse) and its test-quality note
  (`_booked` subtracts the engine's own record charge: compare with the closed form) not started.
- Not reached: requested LM on the Shockley buck (item 3), dsed sub-horizon bisection (item 4),
  pwl start source share (item 5, strict xfail stays). Full suite on c17b2296: 10185 passed, 0 failed.

## Wave 17 (2026-12-17, fix/loop-charges-all-engines)
- [x] (0) ctest: 3 workspace tests of c17b2296 asserted factorizations == iterations; the bytes vs
  the fresh path stay identical, the invariant is now factorizations + factor_skips == iterations.
- [x] (1) loop-record floor per loop, in volts: 16 ulp of max(|v| of the state's nodes, (h/C)·|i|
  of the branch-variable currents at its non-ground nodes); a cut: max(|i_L|, (h/L)·|v|). h is
  passed to `ReinitTracker::record` (trbdf2 commit t - t_pre, landings last_probe_dt, pwl t - t_in).
  Why the clamp's record had empty charges: it is trbdf2's step-commit record (charges=false at that
  call site; only the landing sites book charges). Rule 1 taken (incident currents are cheap there).
  52-case test 5 fail -> 52 pass; fuzz 0..60 on the clamp parity / clamp start / diode-onto-capacitor
  / 52-case: 0 failures. Readings trbdf2, esdirk43, pwl: 0 moved.
- [x] (2) 21700fbb on a 100 V bus, bare 10 nF across S, closing onto 1 uF || 100 Ohm: Cl (held by V
  through S) is in no dependent structure. pwl: the ideal "fast" record (record_ideal_fast) had no
  charges; it now books its fast part's loop_charges (V -1e-4 C). trbdf2: the gated loop entry
  (project_loop_entry) returned before the source share; capacitors the probe moved past tolerance
  are added to the loop record (states, C·dv²/2, charges). i(V) closed form -1.04e-4 C: pwl
  -4.0e-6 -> -1.04e-4, trbdf2 +4.78e-4 -> -1.04e-4 (rel 1e-9), dsed unchanged; v(bus)*i(V) right on
  all three. `_booked` replaced by a closed-form START_Q table (and the records' charges checked
  against it). Readings trbdf2, esdirk43, pwl: 0 moved. Fuzz 0..60: 0 failures.
- [x] (5) pwl start source share (strict xfail): the same fault as (2), the start's ideal fast
  record without charges; cured by 712785b1. i(V) -5.05e-6 -> -1.505e-5 C (closed form); xfail
  and the pwl skip in the start comparison removed. Fuzz 0..60: 0 failures.
- [x] (3) requested LM aborted trbdf2 on the Shockley buck at 15 us. Confirmed by print: at h_min
  the scale (max |x|, |b|) is 8e10, the residual floors at 0.30 A; requested LM switched to plain
  finishing steps only under the absolute tol_res 1e-9, so it stayed damped (λ 3..150 on the
  source's zero diagonal) and threw. Promoted LM / plain Newton converges on the same step through
  the scale-relative exit. Fix: the switch uses tol_res·scale (the plain exit's scale); convergence
  still needs a plain step's dx. Run reaches 1 ms, KCL at sw < 1e-9 V on every row (test
  test_newton_requested_lm_scale.py; fails before). Readings trbdf2/esdirk43/pwl: 0 moved; LM test
  files 178 pass. Not checked: the task's 8 other LM-aborting references.
- (note, not a task — replaced by 08045525 (a right-limit check, no bisection); `test_dsed_sub_horizon_conduction.py` passes) (4) dsed sub-horizon bisection (judge floor `.scratch/w13/item1_landed.patch` + a bisection placing
  a diode's own turn-off inside the first horizon): NOT REACHED in wave 17.

### Handover (wave 17, 2026-12-17)
- Landed: d3e2af39 (workspace counter invariant, ctest 3 fails -> 0), add291ac (per-loop volts
  floor), 712785b1 (source charge into a source-held capacitor, pwl + trbdf2), 0a32fb3b (pwl start
  share, xfail dropped), 41cc0ad6 (requested LM plain finish at the scale-relative residual).
- Before-sweeps at f7ff16a2 (all four engines): `.scratch/w17/b0_{tr,es,pwl,ds}.jsonl`; the gate's
  `.scratch/gate/*.jsonl` are from 12-16 18:59 (stale, do not use as a baseline).
- Full suite on 41cc0ad6: 10242 passed, 0 failed; ctest 1160/1160.
- Next: item 4 (dsed bisection), then the task's 8 other LM-aborting references under requested LM.

## Wave 18 (2026-12-17, fix/loop-charges-all-engines)
- [x] (1) dsed sub-horizon conduction: judge floor of `.scratch/w13/item1_landed.patch` landed
  with a right-limit check instead of the proposed bisection. The diagnosis ("nothing locates the
  d0-clear diode's own turn-off") was CONTRADICTED by print: on the ten bridges at 13.2652 ms the
  d0-clear diode is Db9a (h_e = 1.33 ns there, not 2 ps) and its turn-off IS located (3.6 ns
  later). The refused samples are the event's right limit: the settle turned Db4a..Db7a ON from
  2.95 V reverse; n jumped -102.93 -> -97.86 V and their inductors +1.05e-6 A (no record); law
  signal 1.08e-9 V against B 3.7e-12 V, held again by h_e. Before the floor only Db9a's 133 ns
  horizon verdict sent that event to the LCP repair (by accident). Fix: in the guard's judge a
  diode the event turns ON (OFF in prev_bits) that breaks its law at the right limit (t, x) is a
  violation. Checking every ON diode there instead also repaired the forward's D_fw at each
  gate-off (signal 8e-8 V), so the forward's split stays at D_rect 1.652 W (trbdf2 1.1213 W; the
  w13 1.273 W came from leaving D_fw's reverse entry unjudged; OPEN). Boost: 0 -> 10 conductions;
  bridges 3 fail -> pass; dsed/exact/lcp/release-f files 825 pass. Fuzz 0..60 on the boost test:
  0 failures. dsed readings: 1 moved (active_clamp_forward avg v(sec_p) -0.0686883 ->
  -0.0686885, rel 3e-6; not graded).
- [x] (A, review 2026-12-17f) pwl booked a capacitor-loop closure of <= 1e-8 V twice (ratio 2.0000
  at 1 uF, 1 mF, 1 F; p3.py). Confirmed by print (C3-S2-C4, 1e-8 V): the record's charge 5e-15 C
  is right, and the step's own sample reads -2.41e-5 A at 1.001e-6 s (it carries another 5e-15
  C); at 3e-8 V that sample reads 7.5e-15 A (R4's). consistent_start's jump test has an absolute
  floor 1e-8·(1 + |v|): under it the restart takes no jump and the step integrates the closure,
  while the step-commit record (pwl `reinit.record(..., charges=true)`) booked it too. Fix: that
  record books charges only when the restart took the jump (ip_jump). Ratio 2.0 -> 1.0 for
  delta 1e-10..1e-8 at all three C. test_loop_record_own_round_off.py: abs= set to C*16 ulp*delta
  (the default 1e-12 made every case vacuous). Charge/impulse files (2379) pass; pwl readings 0
  moved; fuzz 0..60: 0 failures. dsed reads 0.0 for delta 1e-10 / 1e-9 in the same script (not
  traced).
- [x] (B, review 2026-12-17f) trbdf2 source charge for a jump under ~1e-3 V (c6.py): confirmed.
  project_loop_entry added a source-held capacitor (Cl) to the loop record only when the probe
  moved it past atol + rtol·|v| (1e-8 + 1e-5·100 = 1e-3 V); below that Cl kept its old slot
  and the next row read i(V) 0.35 A (delta 1e-4: -5.0e-5 C for -1e-10; delta 0: -4.95e-8 C for
  -5e-13). Floor now 16 ulp (the loop record's own). c6: every delta 0..1e-3 equals the closed
  form (1e-4: -1.0050e-10 / -1.0050e-10; 0: -5.05e-13 / -5.0e-13). Test over delta 0, 1e-6 ..
  100 V on pwl/trbdf2/dsed, abs Cl·1e-6 V MEASURED (fuzzed rows reach 9.1e-13 C, not traced).
  Charge/impulse files 2400 pass; trbdf2 + esdirk43 readings 0 moved; fuzz 0..60: 0 failures.
- [x] (2) VSI dead band on trbdf2, (3) light-load bridge beyond 1e5 Ohm, (4) ll11 9.6 us abort: (closed: (2) aae88860; (3) = light-load bridge box line 2730; (4) 8694f6c4, line 2424)
  NOT REACHED in wave 18 (budget spent on item 1's contradicted diagnosis and review items A, B).

### Handover (wave 18, 2026-12-17)
- Landed: 08045525 (dsed judge floor at h_e + right-limit check of newly entered ON diodes),
  fac91334 (pwl loop record charges only for a restart-taken jump), ca66d0b6 (trbdf2 source-held
  capacitor jump floor 16 ulp).
- Before-sweeps: dsed `.scratch/w18/b0_ds.jsonl` (at 0d86859d); pwl/trbdf2/esdirk43 compared
  against `.scratch/w17/b0_*.jsonl` (handover: 0 moved since).
- Open from this wave: forward_converter D_rect split 1.652 W vs trbdf2 1.121 W (D_fw's reverse
  entry at gate-off is repaired); dsed reads 0 C for a 1e-10 / 1e-9 V capacitor-loop closure
  (p3.py); trbdf2 fuzzed rows after a small closure reach 9.1e-13 C (Cl·9e-7 V), not traced; the
  bridge's LCP repair at 13.2652 ms swaps L5a/L9a currents by 1e-4 A with no record (seen in a
  print, not traced).
- Next: items 2, 3, 4 of the wave-18 brief (dead band, light-load pair bound, ll11 9.6 us).
- Full suite on ca66d0b6: 10266 passed, 0 failed (5 xpassed); ctest 1160/1160.

## Wave 19 (2026-12-17, fix/loop-charges-all-engines)
- [x] (1) VSI dead band on trbdf2: CURED on nominal draws (aae88860). Measured cause: not the
  chatter guard. A probe-sized solve's KCL residual r at the star (held only by h/(2L)) is a
  common-mode error r·2L/(3h); stage solves at 2.6e-15..4e-13 s were unrefined (1e-9 floor,
  backward error 1e-10..1e-9 seen) or refined once (1e-11 -> 1.25e-12). Every probe-sized
  linear solve now refines to 64 eps, <= 4 steps. Star max 1.0e5 -> 555.2 V (saw), 1.9e5 ->
  557.1 V (tri; dsed 557.1), sum(i_L) 1.4e-4 -> 4e-11 A. Open: FUZZ seeds 34/44 keep 2 rows
  (1.2e6 V) at a 6.9e-14 s step after a gate edge, refinement rejected (h/(2L) = 7e-12 S
  under eps of the legs' conductances): needs a formulation change (e.g. a star-sum row),
  not more refinement. Perf counters: no cell above 1.02x (14 below 0.95x: re-freeze
  candidates, not done). Test `test_a_dead_band_zero_crossing_keeps_the_star_at_the_pole_mean`
  (oracle v(n) = mean pole voltage), fuzz 0..60 pass; the old "names the engine" test removed.
- [x] (review C) dsed judge: a newly entered ON diode whose reverse current is <= g_off·vscale
  (its own leakage) is not a wrong entry. forward_converter: D_fw records 94 -> 0, D_rect
  1.652 -> 1.273 W (trbdf2 converged 1.1213: rest NOT traced, xfail non-strict), balance
  8.17660 vs booked 8.17690 W. Boost 0->10 and ten-bridge tests pass.
- [x] (review D) forward balance test now computes source - load - stored; D_rect tight check
  as a non-strict xfail naming 1.273 W.
- [~] (review A) small-jump test: abs = Cl·delta/2 for delta > 0 (a zero booking fails at
  every delta > 0), esdirk43 added; delta 0 keeps Cl·1e-6 V because of (B).
- [x] (review B) trbdf2 right-limit row i(V) ~1 mA after a round-off record at delta 0: NOT (duplicate of line 2540)
  REACHED (no print taken). Reviewer's reading: the 16-ulp floor books Cl's -1.8e-12 V
  solve round-off; the BE right-limit solve over last_probe_dt then reads C·dv/h_p.
- [x] (2) light-load bridge beyond 1e5 Ohm, (3) ll11 9.6 us, (4) wave-18 leftovers: NOT REACHED. (closed: (2) = line 2730; (3) 8694f6c4; (4) tracked in a newer box)
- Cherry-picked d3f2b0a4 (sine-source held impulse, from wip/sine-source-vq). Its xfail is a
  core defect: on pwl the record's charge takes a sine source's value one step late
  (1.1e-4 relative at dt = 1 ns).

### Handover (wave 19, 2026-12-17)
- Landed: aae88860 (trbdf2 probe-solve refinement), d3f2b0a4 (cherry-pick), df1c561c (dsed
  leakage entry + forward tests), 2ef06e0f (small-jump test bound, esdirk43).
- Readings vs base_8e44abf6 (`.scratch/w19/{tr,esdirk43,dsed}.jsonl`): trbdf2 34 in 4 refs
  (24 toward dsed, 10 away: ll09 one peak time, llc max v(p) 3 mV, psfb peak times / 1e-4,
  synchronous_flyback megavolt rows rms v(sw_drain) +0.5 V and S_pri 4.0876 vs 4.0855 W, dsed
  0.022: that reference's own open defect); esdirk43 29 in 8 refs (12 toward;
  half_bridge_transformer_dc 9 away at 1e-5..1e-3 relative: step-sequence change, no oracle
  run); dsed 32 readings in forward_converter only (D_rect P_avg 1.6509 -> 1.2109 W, toward
  converged trbdf2 1.1213; impulses 6 -> 100, D_rect's own leakage collapse, one per period)
  plus active_clamp_forward avg v(sec_p) 2e-7 V.
- Checks on 2ef06e0f: ctest 1160/1160; full pytest 10281 passed, 4 FAILED, NOT fixed (budget),
  all trbdf2, most likely aae88860's step-sequence change (not bisected): (a)
  test_diode_state_reconstruction::test_the_v_th_0_engine_defect_is_reported_not_hidden (the
  expected report wording is absent); (b) test_followup_cut_row_common_mode::
  test_flyback_trbdf2_keeps_secondary_common_mode[auto_1G] (v(sec_gnd) 1.9e-6 > 1e-6 V); (c)
  test_trbdf2_resume_controller::test_the_floor_reject_switch_off_survives_a_resume (0 floor
  rejects, needs >= 64: the scenario no longer arises); (d) test_trbdf2_robustness::
  test_example_flyback_grind_is_refused_by_name (no longer aborts). (c)/(d) look like the
  defect the test needs is gone (re-target the scenario); (a)/(b) need a look. FIRST THING next wave.
- Next: the 4 failures above, review B (print first), the 2 fuzz draws of item 1 (star-sum
  formulation), items 2-4.

## Wave 20 (2026-12-17, fix/loop-charges-all-engines)
- [x] (0) The 4 full-suite failures of wave 19: bisected by build (aae88860 reverted: 4 pass;
  ca66d0b6 alone: 4 pass; HEAD: 4 fail). NOTE: a PYTHONPATH package does not reach pytest
  (conftest puts build/python first): bisect by swapping the .so. All four are the engine
  getting closer, re-targeted in 59db5f14: examples/flyback.yaml now ends at 5 ms, mean
  v(out) 19.80843011 vs exact 19.80843008 (test asserts that; the grind refusal is tested on
  the PSFB at rtol 1e-11, refused at 383 us); the PSFB takes at most a few floor rejects per
  edge (62 over 0.2 ms at rtol 3e-10, never 64 in a window): the resume test sets the
  switch-off bit by hand and checks it is honoured and kept; V_th = 0 bridge: D3 (2 samples)
  instead of D1 (3) violates, every violating diode must be named and no other; flyback
  secondary 1.9e-6 V (was 5.8e-11) on turn-off rows at 5e-15 s, the same for a 1 GOhm and a
  1 MOhm tie (so not KCL/G_tie): bound eps·(2 L_s/h)·max|i(Dout)|. Fuzz 0..60: 61/61.
- [x] Owed (C++): a run WRITING the floor-reject switch-off after 64 rejects in one window; (closed: 5fe7f663, line 2443)
  no Python circuit drives it since aae88860 (with the 13.22 reject-chain test above).
- [x] (1) half_bridge_transformer_dc on esdirk43, graded by balance (not dsed): charge at
  `out` unchanged (+1.016e-7 C); flux residual primary -3.577e-5 -> -3.587e-5 V·s, secondary
  -1.463e-5 -> -1.474e-5 V·s (dsed -5.7e-6 / -4.9e-6; trbdf2 -1.1e-6 / -5.4e-8, bit-identical
  base/head). A 0.3..0.7 % move of a residual esdirk43 already carries, 6688 vs 6692 rows: a
  step-sequence change, neither a gain nor a defect. The esdirk43 flux residual itself is open.
- [x] (2) Cost of aae88860, medians of 7 interleaved runs (base = 8e44abf6 core built here, (closed: narrowed by e03c4d79, line 2355)
  `.scratch/w20/base_pkg`; the pyline package was NOT used): half_bridge_transformer_dc
  +28.5 % (refinements 302 -> 16515), synchronous_flyback +38 % (116 -> 32730),
  active_clamp_forward +3.0 %, cl_boost_pi +2.7 %, VSI dead band -7 %. Above the 2 % budget,
  NOT narrowed (budget). Lead: refine a stage solve only under a mask that has a node set
  joined to ground only through inductors and OFF leaks (the VSI star, the flyback's sw node:
  the two cures); trbdf2's hb balance is identical to 4 digits with and without it.
- [x] (3) Review B (right-limit i(V) ~1 mA): reviewer's reading CONTRADICTED. The row reads (duplicate of line 2540)
  0.5..1.3 mA at every delta 0..100 V on both integrators (not only after a round-off record);
  its BE solve spans 2·h_p (h_p 0.8..1.5e-15 s) and its rows carry C/(2h_p)·v ~ 4e10 A, so a
  solve at the 64-eps floor leaves ~5e-4 A. A re-solve from that solve's own slots (tried,
  reverted) moved the current by 1.4..2.5 mA. Cure needs a right-limit current not taken from
  a femtosecond solve (source-derivative / projection). Integral effect <= 1e-12 C (tested).
- [x] (4) VSI 2 fuzz draws, (5) light-load bridge, (6) ll11: NOT REACHED. (closed: (4) line 2367; (5) = line 2730; (6) 8694f6c4)

### Handover (wave 20, 2026-12-17)
- Landed: 59db5f14 (4 tests re-targeted), plus this docs commit. No core change.
- Checks on 59db5f14 + docs: full pytest 10286 passed, 0 failed (5 xpassed; run WITH
  PYTHONPATH=build/python: without it the subprocess tests import the stale system wheel and
  30 fail); ctest 1160/1160. Readings not re-swept (no core change since 0111c887).
- Next: item 2 narrowing (perf), then item 3's right-limit current, items 4-6.

## Wave 21 (2026-12-17, fix/loop-charges-all-engines)
- [x] (1) Cost of aae88860 narrowed (e03c4d79). Printed on synchronous_flyback: 64 854 probe
  solves, 32 124 already at 64 eps, 32 730 refined one step each, 1 174 moved any unknown by
  > 1e-9 relative, largest 6e-9; hb: 16 515 refined, only i(Vin)'s 2C/h round-off moved
  (~3e-6 A on 2.4e-5); acf: n_lo moved up to 3e-4 V (held by 2 µS of leaks; readings unmoved
  in wave 19). Stage solves are now refined (64 eps, <= 4 steps) only under a mask leaving a
  node group held to ground by inductors and OFF leaks < 1e-7 S (step/inductor_held.hpp;
  cached per mask); trapezoidal solves keep one step everywhere. A first version counting
  h/(2L) in the hold failed the VSI triangle test (8 rows > 10 V: star residual up to 1e-5 A at
  h ~ 1e-9 s) and the PSFB grind tests (1e-9 S leaks). Wall time, medians of 7 interleaved runs
  vs 8e44abf6: flyback +1.2 %, hb +1.3 %, acf +0.4 %, cl_boost +0.8 %, VSI -6.1 % (old HEAD
  +37.2 / +28.8 / +3.6 / +2.0 / -6.5 %). Refinement counts back to base (116 / 302 / 438 / 0),
  VSI 8383 (unchanged). New test fails on the old build (32 730), fuzz 0..60: 61/61.
- [x] (2) VSI 2 fuzz draws: NOT reached (lead: shift the weak group's common mode by (closed: 0 of 61 fuzz seeds store a row >10 V off the pole mean on 2026-12-18; cause not bisected: 13865e3a, the floating-group cut-set KCL fix, is the unverified candidate)
  Σ_S r_i / Σ_{i,j∈S} J_ij after a refinement that ends above the floor; summing J over the
  group keeps h/(2L) that the factor loses).
- [x] (3) Right-limit i(V) after a closure: same ill-conditioning family, not a solve defect. (duplicate of line 2540)
  Printed (r3c.py): v(sw) - 100 on the right-limit rows is -1.8e-12 / 0 / -4.5e-13 V (a few ulp
  of 100 V) while i(V) reads 1.34e-3 / 1.24e-3 / -2.4e-7 A; the companion carries
  C/(2 h_p)·v ~ 5e10 A, so even an exact-rounding solve leaves ~eps·5e10 = 1e-5 A, 1e8 x the
  1e-13 A truth. Refinement cannot cure it; needs a current not read from that solve. NOT fixed.
- [x] (4) light-load bridge, (5) ll11, (6) floor-reject switch-off writer: NOT reached. For (6): (closed: (4) = line 2730; (5) 8694f6c4; (6) 5fe7f663)
  the PSFB at rtol 3e-10 / 1e-10 / 5e-11 gives 62 / 70 / 38 floor rejects over the run but
  never 65 in one window (state stays 0): no Python circuit drives it.
- Review 2026-12-17h: A (grind hint coverage) restored in
  test_a_tolerance_below_round_off_is_refused_as_a_grind (node names, tau = L*g_off, Coss,
  engine='pwl'); B = item 6, open; C: flyback secondary common mode is unchanged by e03c4d79
  (sw_pri is weakly held, so it stays fully refined: 1.9e-6 V auto tie, 9.5e-7 V 1 MOhm, 5.8e-11
  V with trapezoidal-only refinement); comment rewritten as an envelope, the r/G_tie derivation
  does not hold (not monotone in the tie), open; D: dsed skip scale justified in the comment
  (vscale bounds the diode's own voltage up to 2x), code unchanged; E: the refinement DOES
  cause it: ten bridges at rtol 1e-7, base 8e44abf6 0 spikes / max|v(n)| 176 V, aae88860 and
  e03c4d79 24 spikes / 1.9e5 V (every x node is held by 2e-9 S of leaks when its diodes are
  OFF, so those masks stay fully refined; the componentwise backward error cannot see the
  bus common mode, 0.19 A on rows of ~6e11 A). Open; same family as (2).
- Readings vs base_4d081c97 (`.scratch/w21/{tr,es}.jsonl`, cmp_*.txt): trbdf2 13 in 3 refs, the
  wave-19 moves going back (synchronous_flyback megavolt rows and S_pri 4.0855 W, dsed 0.022:
  that reference's own defect; ll09 3 peak times; llc max v(p) 3 mV toward); esdirk43 24 in 7
  refs (half_bridge_transformer_dc 9 toward dsed; ll09 4 peak times and chatter-gap counts
  away; the rest <= 1e-5 relative). No oracle beyond dsed run for the peak times.

### Handover (wave 21, 2026-12-17)
- Landed: e03c4d79 (item 1), 18f76fc5 (review A, C, D), plus this docs commit.
- Open, in order: E (ten bridges 1.9e5 V at rtol 1e-7, caused by the full refinement under
  weakly held masks) and item 2 (VSI 2 draws) look like one cure: a weak-group common-mode
  shift; then C, item 6 / B, items 3-5.
- Checks on 18f76fc5 + docs: full pytest 10287 passed, 0 failed (5 xpassed; with
  PYTHONPATH=build/python); ctest 1160/1160; fuzz 0..60 61/61 on the new refinement-count test
  and on the restored grind-hint test.

## Wave 22 (2026-12-17, fix/loop-charges-all-engines)
- [x] (1) Ten paralleled bridges at rtol 1e-7 (trbdf2): NOT cured (cap reached). Measured on (closed: 13865e3a, line 2461; remainder = ten bridges fuzz, line 2742)
  832ecd52 with a print in refine_probe (per refined solve: backward error before / after, the
  correction at p and n): no refined solve produced the kV rows. Every large correction is a
  2e-14 s trapezoidal probe moving p, n and the conducting x node together by 30-590 V (backward
  error 2e-14..2e-12 -> 1e-16), and the solves that start at 3.9e3..5.3e3 V on the bus come out
  of the plain LU solve already there (refinement moved them by <= 2.2 V). Oracle: the cut set
  around {p, n, all x} closes only through the 30 inductors and Rg (1 MOhm), so
  sum(i_L) = v(n)/Rg exactly. Rows 5644/5645 meet it (-9.76e-5 vs -9.79e-5 A); the spike row
  5646 (h 6.2e-13 s) has v(n)/Rg = 2.97e-3 A against sum(i_L) = -1.7e-4 A (3.1 mA breach;
  KCL-consistent v(n) ~ -170 V, stored 2965 V); row 5652/5653: 13.9 kV / 96.7 kV vs -0.56 / -2.9 kV.
  Size check: a stage row at p carries 2C/(gamma h) ~ 1.1e10 S x 200 V ~ 2e12 A, so a
  backward-stable solve leaves eps x 2e12 ~ 5e-4 A per row, and the bus common mode (held
  by Rg's 1e-6 S) reads that / 1e-6 = hundreds of V per ulp. So the componentwise backward
  error cannot see it, refinement cannot remove it (its residual has the same rounding), and
  the refinement's effect is on the trajectory (which tiny steps are taken), not on the bad
  values. Lead: correct the common mode of a weakly held group from the cut-set KCL computed
  over the cut branches only (no 2C/h terms), i.e. one aggregation step after the solve;
  the 30-inductor / Rg cut set above is the test oracle. Scripts `.scratch/w22/bridges_spike.py`,
  `spike_kcl.py`.
- [x] (2) ll11 aborts at 9.6 us: the circuit's answer, refusal now names it (8694f6c4). S_lo
  opens on 4.7 A of tank current (Lleak_prim; > 1 A asserted from a clean run to 9.59 us); mid
  and res are then held only by the two switches' 1e-8 S, the spike bound is 4.7 A / 2e-8 S =
  2.35e8 V for L/R ~ 4e-14 s, and the failed step starts from res at 3e4 V (some fuzz draws)
  .. 7.1e6 V. Newton's common-mode step there is round-off / 2e-8 S, past any absolute
  tolerance. A run cut at t_end = 2e-5 does finish, but stores mid at 5.8e10 V (250x the
  physical bound), so finishing is not the cure either. The three h_min Newton aborts now
  append, when the step-start state holds a node beyond 10x the sources' reach
  (kAbortStateFactor; 100 missed the 3e4 V draws), the node, the switching devices at the high
  nodes ('S_hi', 'S_lo') and the cure (body / freewheel diode, C_oss, snubber). Fuzz 61/61.
  Not done: an energy balance across the spike.
- [x] (3) Light-load bridge beyond 1e5 Ohm: measured, not cured. On this tree R 1e5 / 1 mF is (duplicate of line 2730)
  already 10 / 10 on both integrators (an earlier wave's pair-sum location). R 3e5 / 1 mF:
  trbdf2 8 of 10, esdirk43 10; both misses are class A (no stored row in the forward window:
  steps of h_max = 1e-4 s straddle a ~52 us window; nearest row pair sum -1.04 mV, both diodes
  reverse). No noise bound is involved there, so the "bound from the loop's round-off" guess is
  not the mechanism at 3e5. Lead: test the pair sum at the stage point, or cap h near a source
  extremum while the loop overdrive is within one droop. 1e4 / 10 mF not re-measured.
- [x] (4) Right-limit row current after a source closes onto its capacitor: not reached. (duplicate of line 2540)
- [x] (5) Floor-reject switch-off writer tested in C++ (5fe7f663): the window count moved into
  LteController::take_floor_reject (same rule), driven by a synthetic chain: 64 per window over
  five windows stay on; the 65th in one window switches off, save() writes bit 2, load()
  keeps it. Not shown failing first (the method is new); same arithmetic as the run's old locals.

### Handover (wave 22, 2026-12-17)
- Landed: 8694f6c4 (item 2), 5fe7f663 (item 5), plus this docs commit.
- Open, in order: item 1 (cut-set common-mode correction for weakly held groups; the oracle is
  written above), item 3 class A at R >= 3e5, item 4, and the VSI 2 draws / flyback common mode,
  which may be the same family as item 1 (not re-measured).
- Checks on 5fe7f663: full pytest 10287 passed, 0 failed (5 xpassed; two serial halves,
  PYTHONPATH=build/python); ctest 1161/1161; fuzz 0..60 61/61 on the changed ll11 test.
  Readings vs base_832ecd52: trbdf2 and esdirk43 0 readings moved in 113 references (pwl /
  dsed untouched). Wall time not re-measured: the default path is unchanged (the new code runs
  only on h_min aborts, and the floor-reject count is the same arithmetic moved into the
  controller).

## Wave 23 (2026-12-17, fix/loop-charges-all-engines)
- [x] (1a) Ten paralleled bridges, kV bus rows at rtol 1e-7: cured (13865e3a). Mechanism confirmed
  by the cut-set oracle sum(i_L) = v(n)/Rg: before, breaches of 0.19 A / 4.8e-5 A / 31 A and one
  grinding abort over the four runs (trbdf2 / esdirk43 x tight / default). New
  `step/weak_group_cm.hpp`: blocks = nodes joined by capacitors, sources and ON switches /
  diodes; floating blocks (some holding a capacitor) take one exact Newton step on their summed
  KCL written over cut branches (resistors, OFF leaks, inductor current unknowns, the inductor
  response read from the solved matrix row), after every probe-sized linear solve. Off for runs
  with any other device kind, couplings, branch-form diodes, b_extra_fn, device losses, or an
  island correction. After: breach <= 7.4e-9 A on every row, test fuzz 61/61 on the KCL. Not
  cured: on esdirk43 at default rtol, 21 of 61 ulp draws turn ~10 diodes off together with
  ~2e-4 A left in their inductors; those nodes kick to ~1e5 V for a few 2e-13 s steps and the
  bus common mode then reads 200-860 V (KCL-consistent: an event-location defect).
- [x] (1b) Right-limit source current after closing onto a capacitor: not reached. (duplicate of line 2540)
- [ ] (1c) VSI dead band / flyback 1 GOhm tie: not reached; flyback unchanged (coupled windings
  are outside the new rule; re-measured max|sg| 1.91e-6 V, as before).
- [x] (2) Light-load bridge R 3e5: still 8 of 10 on trbdf2. Tried and reverted: rejecting a step (duplicate of line 2730)
  whose parabola through (t, t+gamma h, t+h) of an OFF diode's signal peaks forward, retaking it to
  end at the peak. It found the bump but the retaken window still missed (a row with both diodes
  forward by 1.2 / 2.1 mV and no turn-on): the cascade at the retaken end needs study.
- [x] (3) DCM buck event rows, (4) ll16 damped Newton: not reached. (closed: (4) 8465b853, wave 25 item 5; (3) tracked in a newer box)
- [x] (A, review) Lost-path abort hint gated on the node's structure (43efa854).
- [ ] (B, C, D review items): not reached. B note: a star tied by 10 MOhm with no capacitor in its
  floating block is outside the new rule (it requires a floating capacitor); the rule's KCL
  correction itself is valid for any floating block, so widening the gate is the next step.

- [ ] Two capacitor islands joined by an inductor: refused by the new rule (shifted, the 2 mF
  Ci lost 5 mV of 100 V over 4 us on 10 of 61 ulp draws; cause not found). test_mode_lcp's
  refused-island test now grades 'beside' on its cut-set KCL (36.6 -> 1.3 V).

### Handover (wave 23, 2026-12-17)
- Landed: 13865e3a (item 1a), 43efa854 (review A), plus this docs commit.
- Wall time (median of 5, rule off -> on): active_clamp_forward 1.004, cl_boost_pi 1.006,
  half_bridge_transformer_dc 0.996, synchronous_flyback 0.998, vsi 1.002; identical step counts.
- Readings vs base_832ecd52: trbdf2 and esdirk43 0 moved in 113 references (before the
  two-island refusal, which only removes shifts).
- Checks: full pytest 10291 passed / 2 failed (the two refused-island tests, then rewritten and
  fixed with the refusal; their file + the changed test files: 141 passed); ctest 1161/1161
  (before the refusal). Fuzz 61/61 on all changed tests.

### Handover (wave 24, 2026-12-17)
- Landed: 484ffb6a + 1fc1c51a (item 1), 19683794 (review A), plus this docs commit.
- Item 1 (DCM buck RL 30/100 ohm, trbdf2 and esdirk43). Measured: the landing's cascade probe
  (9.68e-13 s, a 1e-6 fraction of the landing step) is a trapezoid from the pre-event slots; across
  the L*g_off = 3e-13 s mode it reflects the old inductor voltage, v(sw) = v_o + 40.14*a/(g+a) =
  24.783 V (printed, matches), and Q1's body diode turned on for one round. Fix: a flip the probe's
  backward-Euler twin (slots zeroed, two back-substitutions on the probe's factor) does not propose
  is held; a landing whose flip was held starts the next step's crossing signals from the recorded
  right limit (else a 'turn-on' was located 0.29 us later and landed at 40.14 V). Body-diode events
  1 -> 0; stored v(sw) max 24.0. NOT fixed: the recorder's event row is still the probe (-18.4 ..
  +4.6 V off v(vout)); emitting the right limit there broke the feed's capacitor-current reading
  (it reads i_C through the probe's companion; KCL off 3.9 A, test_recorder_device_readings), so
  it was reverted. Next: give the feed the right limit together with its own capacitor currents.
  Side effects: buck_trbdf2 golden re-recorded (its body-diode event gone, 31 -> 30 diode events);
  PSFB at rtol 1e-11 no longer grinds (completes, avg v(vout) within 2e-6 of the default), the
  grind test moved to rtol 1e-12.
- Review A: the floating-group shift now updates the voltage sources' currents on the grounded side
  (leaves-first over the source tree from ground): i(Vm) vs Rg 83 uA -> 5e-20 A; phase source vs its
  inductor 1.5 uA -> 0. Sources inside a floating block are not updated (none seen).
- Not reached: items 2-6, review B-D.
- Checks after the last code change: ctest 1161/1161; full pytest 10302 passed, 0 failed; fuzz
  0..60 on every changed test.
- Readings vs base_832ecd52: esdirk43 0 moved; trbdf2 4 in active_clamp_forward (avg v(sec_p)
  -0.067759 -> -0.067894, toward dsed -0.068688; rms v(sec_p), avg/rms v(n_lo) move <= 1.5e-5
  relative, away from dsed by that much); ll11 aborts as in the base.
- Wall time (median of 5, pkg of 10:52 = before 0918bc51 -> now): active_clamp_forward 0.990,
  cl_boost_pi 1.008, half_bridge_transformer_dc 1.004, synchronous_flyback 0.997 (vsi 1.038 on
  identical steps, 33 ms runs); steps identical except active_clamp_forward 34042/5329 ->
  34022/5301 accepted/rejected.

### Handover (wave 25, 2026-12-17)
- Landed: 885d9c48 (item 1), 34ca270d (item 3a + coordinator's l5 a/b), 8465b853 (item 5), plus
  this docs commit.
- Item 1 (abort hint): the lost-path test now reads the step-start state. A branch joins the held
  group unless it drops more than the bound; capacitors and voltage sources always join, inductors
  and current sources never. Boost with 5 A in L (sw 300.8 V, held by the conducting diode): hint
  YES -> no. ll11 + 1 GOhm mid or res -> ground: hint no -> YES (both integrators). The ll11 test
  fails if the run finishes and gains the 1 GOhm case. The k10 "cut" variants (plain, 1 GOhm,
  1 pF, 0 A source) finish without an abort, so no hint is graded there; MOSFET/IGBT naming added
  but untested (k10's MOSFET variant calls add_mosfet_level1 with a keyword it does not take).
- [ ] Item 2 (trbdf2 right-limit i(V) after a source closure): NOT fixed. Re-measured at HEAD on
  test_bus_books_a_small_jump_into_the_held_capacitor's circuit: right_limit_states i(V) =
  1.2e-7, -1.5e-5, -2.4e-7, 0 A at delta 0, 1e-4, 1, 100 V (trbdf2), not 0.5-1.3 mA (the
  docstring's wave-20 numbers are stale); truth ~1e-13 A; integral i(V) within 1e-14 C of the
  closed form. Mechanism (reasoned, not printed): i(V) there is an index-2 current (a capacitor
  in a loop with the source through the closed switch) read from a femtosecond BE solve, where
  any ulp of voltage inconsistency is C/h_p * ulp. A projection re-solve does not cure it (the
  source row forces dv = V - v exactly, again / h_p). Needs a derivative-level (index-reduced)
  right-limit current, or a right-limit row that takes source currents from the next step.
- [~] Item 3: (a) sources inside a floating block are now updated (34ca270d): 0 V sense source
  n -> m: 697 uA / 3.05 mA -> <= 4.6e-19 A; source + inductor to ground: 3.5 / 21.5 uA ->
  <= 2.3e-17 A (trbdf2 / esdirk43). (b) refused case (blocks joined by an inductor, k8): NOT
  fixed, two attempts. Attempt 1: lift the refusal -> k8 1691 V / 2.16 mA -> 309 V (default) and
  KCL 1.2e-8 A, but test_trbdf2_islands_the_rule_refuses_take_the_cut_set_correction[two] fails
  10 of 61 fuzz draws (Ci loses 3-5 mV). Printed cause (seed 8): a landing probe at the pulse
  edge, h = 1.345e-15 s, raw solve common mode alpha = 1.1e8 V; the probe row's Ci companion
  current reads -7378 A (2C/h * 9e-8 V of difference) and the next 4 ns step integrates it
  (-5.2 mV). Attempt 2: one refinement from the shifted state: no change (refine applied, the
  difference stayed 99.99999991059 V), so the 9e-8 V sits in the solve's right-hand side /
  history, not in the shift's round-off. Reverted; the refusal stands. Next: find which slot
  carries the 9e-8 V into the probe's RHS (print the Ci history entry before the probe solve).
- [x] Item 4: not reached. k2 s17 (17 bridges, default tol) at HEAD: 0 rows above 300 V, max (duplicate of line 2742)
  |v(n)| row has 168 V on the x nodes (the review's 51.7 kV on 51 rows not reproduced here; not
  traced which commit changed it). esdirk43 ten-bridge fuzz not run.
- Item 5 (ll16 + requested LM): a requested-LM solve that spends its budget damped is retaken
  plain from its start state (as its floor already was). Aborts at 4.7534e-5 s (trbdf2) and
  2.0834e-5 s (esdirk43) -> both finish with the plain run's row counts (8046 / 7631). The other
  7 LM references not re-run.
- Item 6 and the coordinator's l4 grind-docstring note: not reached.
- Coordinator's Windows CI fix: f6f532bd (grind test asserts > 50,000 rows and the last 50,000
  advancing < 1e-4 of the span; Windows had 187,082 rows, macOS 400,017; docstring says what is
  measured). Fuzz 0..60: 61/61.
- Checks after the last code change (8465b853; f6f532bd is test-only): full build; ctest
  1161/1161; full pytest 10317 passed, 0 failed (161 skipped, 60 xfailed, 5 xpassed; run before
  f6f532bd, whose test was then fuzzed alone); ruff clean; no raw __attribute__ added.
- Readings vs base_832ecd52: trbdf2 the same 4 active_clamp_forward readings as wave 24 (same
  values), esdirk43 0 moved; ll11 aborts as in the base. Cost not measured.

### Handover (wave 26, 2026-12-17)
- Landed: 331fc962 (A, esdirk43 interval means), 8951a6f0 (review item 1, source tree root),
  edbe835e (review item 2, hint), 2873cdeb (review item 3, LM retake), plus this docs commit.
- A (esdirk43 readings): the chord between long steps was the cause (confirmed: summing the
  steps' stage-quadrature means gives 23.99962 where the chord gives 23.8252). Each accepted
  ESDIRK step (b over the stored start row, Y1..Y4, x1) and SDIRK restart step ((1 - gs, gs)
  over x_g, x1) stores its mean state in result.interval_mean_* (exported as
  res.interval_means, matched to rows by time); record_result's flips path inserts a midpoint
  row per covered interval so the line integrates to the mean (integral / avg only; rms keeps
  the line; affine readings only: v(), i() of R, L, PWL diode, switch, V sources). opencap avg
  v(d) 23.8250 -> 23.999384 (oracle 23.999384); ACF secondary residual 0.12199 -> -0.00148 V,
  primary 0.1925 -> 0.0029 V (trbdf2: 0.00096 / 0.0013). Uncovered: ESDIRK landings and rows
  whose start is not the step's (7494 of 8294 ACF intervals covered). Memory: (n + 2) doubles
  per covered row. Test: test_interval_means.py (fails without the export: 7e-3 rel).
- [x] B (dsed exact integrals): NOT reached (budget). lr_spike avg v(d) still 2590.35 V vs 24; (closed: f4ce1a3b, line 2612)
  rows hit the 4096-per-step output cap on a 1.6 GHz ring (n_output_capped 10). The consumer
  is ready: a dsed run that fills result.interval_mean_t0/t1/states with exact interval means
  (tier 1: Re V(h·φ1(λh)z + h²·φ2(λh)w)/h at each ped_push_sample whose previous row is on the
  same flow; recovered by the bindings like the rows) is read by res.avg with no Python change.
- Review items: 1 (root = the tree's node of largest self-conductance; insrev 40 / 455 uA ->
  4.4e-19 A, ins5 / ins2 esdirk43 0.6 mA -> 1.2e-16 A); 2 (resistor joins when G >= 1e3 x max
  switch / diode g_off; devices named only in the peak's group; ll11 1 GOhm still hinted);
  3 (ro_f / ro_x / ro_scale / ro_cand / ro_x0_inf restored after a failed retake: reasoned from
  code, no circuit reaches it; lm_plain_retakes counted, ll16 asserts > 0).
- Fuzz 0..60: test_interval_means 61/61, floating-group 61/61, LM 61/61, hint tests 61/61;
  in that file two pwl tests this wave did not touch fail under fuzz (the file fails 48 of 61
  seeds, 22 with test_roundoff_stall_completes_and_is_reported deselected; a pwl dt = 1e-13
  run reads newton_roundoff_accepts 0).
- NOT run: the final full build was stopped (df / fell to 878 MB from other lines' use, below
  the 1000 MB floor), so no full ctest, full pytest, readings sweep or cost ratio after these
  commits. The extension was built after the last code change; gate_core at c5d51877 was green.
  Stubs --check not run (binding surface changed: interval_means, lm_plain_retakes).

### Handover (wave 27, 2026-12-17)
- [x] 1 (dsed exact averages, f4ce1a3b): every stored row interval whose start row's flow is the
  interval's and lands on the stored left limit (1e-9) gets its closed-form mean
  (x̄ = φ1(Ah)x + hφ2(Ah)(b + c0) + h²φ3(Ah)c1; tier 2 by the augmented exponential; tier 4 none),
  recovered to the full row by 3-point Gauss-Legendre, filled into result.interval_mean_* in the
  bindings (interval_means_into); the scheduler is untouched. lr_spike avg v(d) 2590.35 ->
  23.999999976 (flux 23.999999976); opencap rel 3.7e-6 -> 3e-14; RL step 4.9e-6 -> 1e-15; sine RC
  charge balance 5.2e-6 -> 6e-15 (test_dsed_interval_means.py, fuzz 61/61). Memory: one full row
  + 2 doubles per stored row (about 2x the stored states). Every means-covered interval moves by
  up to the output tolerance: dsed readings in the sweep move (graded on closed forms above).
- [x] Review gap 3 (store_every, 11c5b9da): decimate_accepted merges the full run's means (or its
  line from each right limit) time-weighted into each kept interval. opencap avg v(d) at
  store_every 10: esdirk43 17.0647 -> 23.999384, trbdf2 23.8119 -> 23.998378 (= store_every 1).
- [x] Review gap 2 (62339da0): the in-loop Recorder window on trbdf2/esdirk43 still integrates the
  line (23.824962 vs res.avg 23.999384); NOT made to agree (C++ feed); res.avg docstring corrected.
- [x] 2 partial (d8cb3aef): ESDIRK landing steps store their stage mean (ACF uncovered intervals (duplicate of line 2653)
  780 -> 365, their error -1.22e-4 -> -6.2e-5 of T; rectifier 5-6 of 6 landings covered over fuzz).
  Still uncovered: interpolated landings, SDIRK restart landings, probe rows. NOT done: rms and the
  loss summary (mean of the square / products per step: needs the stage rows, ~4 extra rows per
  step, or a per-reading export); the remaining ACF res.avg gap (-1.05e-4) matches the engine's
  own sample error at default tolerance (-5.2e-5; +4e-6 at rtol 1e-6), not the quadrature.
- [x] 3 (13.20 commutation energy) and 4 (ten bridges fuzz): NOT reached (budget). (closed: (3) 991b2a1b, line 2724; (4) = line 2742)
- Cost (open, owner decision): dsed simulate() wall with the means vs without (same build, a
  temporary switch, medians of 5): boost_pfc 0.539 -> 0.707 s (1.31), long_run_drift_buck 0.241 ->
  0.360 (1.50), cl_boost_pi 0.151 -> 0.189 (1.25), active_clamp_forward 0.245 -> 0.322 (1.31);
  pwl / trbdf2 / esdirk43 sweep wall 0.99-1.00. Follow-up: compute the means lazily on the first
  res.avg / res.integral (they cost nothing when unread), and one recover instead of three where
  the sources are constant.
- Final checks at aad51e87 (+ the mask-cache commit): full build, ctest 1161/1161, full pytest
  10328 passed / 4 failed -> the 4 fixed in aad51e87 and re-run (717 passed in the dsed / exact /
  result-type / switch-record files), ruff clean. Readings sweep vs base_8e06f6e7: pwl 0 moved,
  trbdf2 0 moved (ll11 errors on both), esdirk43 36 readings in 16 refs (landing means; most move
  toward dsed: llc i(Lr) 0.0523808 -> 0.0523697, dsed 0.0523696), dsed 196 in 76 refs (chord ->
  closed form: sine-source averages 3e-6 -> 1e-15). Stubs --check not run.

### Handover (wave 28, 2026-12-17)
- [x] 1 cost of the dsed means (f22cf4b2): computed on the first read of res.interval_means; simulate()
  keeps the adapter, the native times, the result's own reduced rows, a flag per interval, the step
  mask / signature at each change and the pre-event rows. Wall (medians of 5, one build with a
  temporary off switch, off / unread / read): boost_pfc 0.576 / 0.577 / 0.724 s, long_run_drift_buck
  0.269 / 0.271 / 0.370, cl_boost_pi 0.177 / 0.177 / 0.193, active_clamp_forward 0.260 / 0.260 /
  0.326. Heap per result over off: unread +1.1 / +3.1 / +1.0 / +0.3 MB, read +22 / +21 / +20 / +15 MB.
- [ ] 2 partial: rms (2f222c19) and the loss summary (8bc3650a) read each interval with a mean as the
  quadratic through its ends and mean (error O(h^3), zero mean: a square's mean O(h^4)); RC rms
  esdirk43 +4.5e-3 -> +3.2e-6, dsed +9.5e-6 -> +6.6e-11; switched RL energy balance 8.1e-7 -> 1.5e-9
  (esdirk43), 3.0e-6 -> 2.8e-11 (dsed). Summary: whole-run conductance branches only (switch,
  diode without V_f, resistor); windows, V_f diodes, ideal / Newton / inductor entries keep the line.
  test_switch_state_record's dsed summary pin back to 1e-9 (coordinator item a).
- Coordinator item b: res.avg docstring says a window bound inside an interval with a mean is
  interpolated (store_every 100: 6e-2; dsed 7e-6..2.3e-4); the exact partial dsed interval NOT done.
- [x] 3 (in-loop Recorder vs res.avg), 4 (13.20), 5 (ten bridges): NOT reached. (closed: (3) 8d27fc7e + f404785b, line 2705, and 99457f84; (4) 991b2a1b; (5) = line 2742)
- NOT run: the disk fell to 213 MB free during the related-files pytest (other lines' use; my scratch
  1 MB), below the 1000 MB floor: no final build after f22cf4b2's last C++ edit (the built .so is that
  commit's code; the measurement build had a temporary getenv line, since removed), no full ctest,
  full pytest, readings sweep, final cost ratio. Passed: test_dsed_interval_means, test_interval_means
  (fuzz 61/61 each), the snubbed-diode test (fuzz 61/61), 1058 tests in the recorder / esdirk / exact
  / dsed files before item 2's summary change. Stubs --check not run (docstring of interval_means
  changed in the .pyi by hand).

### Handover (wave 28b, 2026-12-17)
- Pins: test_diode_forward_drop dsed boost_dcm / bridge re-pinned (old = the line's error): boost D
  0.0641693 -> 0.0649744 W (pwl dt 2.5e-9 0.0649753, trbdf2 rtol 1e-7 0.0649748; balance +6.0e-5 ->
  +4.6e-8); bridge D2/D4 5.6768e-5 -> 5.6717e-5 (pwl dt 2e-8 5.6720e-5). test_result_type exact: rms
  compared with the in-loop recorder (pwl Richardson agrees), not the stored rows' chord.
- V_f diodes now read their steps through the interval means too (item 2's exception removed):
  buck V_f 0.7 balance esdirk43 -2.7e-6 -> -5.6e-9, dsed -3.5e-6 -> -2.7e-11.
- Readings: top 10 moves per engine graded on pwl dt/20 (dt/100 where it fit): all toward pwl except
  esdirk43 chopper_with_rc_snubber Rsn:i_avg (3.0e-5 -> 7.8e-5 A, truth -4.9e-7). Mechanism: the
  ~21 esdirk43 steps without an interval mean (the 5e-7 s step after each turn-off, RC tau 1 us)
  keep the chord (2 % off each); the steps with means are charge-exact (sum mismatch 5e-17 C), so
  the chord errors no longer cancel. Fix = store a mean on those steps (C++): NOT done.
  llc_half_bridge_zvs S_hi:P_avg is 0.80 W on esdirk43 vs 0.00147 W on pwl, before and after: an
  esdirk43 defect independent of wave 28, not investigated.

### Handover (wave 29, 2026-12-17)
- [x] 1 (llc_half_bridge_zvs S_hi 0.80 W esdirk43 vs 0.0015 W pwl): no engine defect, a bookkeeping
  difference. At t = 0 S_hi closes on Coss_hi = 400 V / Coss_lo = 0 V: 2 x 1/2 C V^2 = 32 uJ
  (0.800 W over 40 us). pwl books it as a capacitor_loop record (E_impulse_total 3.2000e-5 J,
  P_impulse_avg 0.8002 W, outside P_avg); dsed as start_projection (32 uJ, booked to no device
  by design); trbdf2 / esdirk43 resolve the 0.4 ps RC in time, so it sits in P_avg. Totals:
  pwl 0.801669, pwl dt/50 0.801469, esdirk43 0.800159, trbdf2 0.800719 W; energy balance closes
  on every engine. esdirk43's -0.16 % is the seeded run's unsolved row 0: the summary starts at
  t[1] = 4e-16 s and leaves out [0, 4e-16] (6.39e-8 J of the spike, exact 6.394e-8; documented
  solved_part rule; t_window_start still reports 0.0, not t[1] as the docstring says). No commit.
- [x] 2 (51ef5bf8): the step after each turn-on edge starts at the edge, its row interval at the
  post-edge probe row ~1 ps later (> the 1e-6 h window), so it stored no mean. A probe row up to
  1e-3 h after the step start now takes the step's mean minus the sliver (held at the probe row).
  chopper_with_rc_snubber: uncovered 21 -> 14, snubber charge error 1.17e-7 -> 9e-12 C, avg
  i(Rsn) 7.8e-5 -> -4.92e-7 A (truth -4.9e-7). Left as the line, by kind: the edges' sliver
  intervals (gate edge -> probe row / jump-step end, ~1e-12 s, 1e-8 of T: one probe solve, no
  stages); interpolated and SDIRK restart landings (ACF 106 intervals, 9.2e-3 of T: no ESDIRK
  stages; a trapezoidal landing's own quadrature is the chord). ACF intervals from probe rows
  104 -> 24 (1.0e-3 -> 2e-6 of T); avg i(T1.p) vs pwl 5 ns -5.0e-5 of its rms (the engine's own
  sample error at default tolerance, wave 27). Test fails without (7 uncovered, 1.17e-7 C).
- [x] 3 (8d27fc7e + f404785b): after an esdirk43 in-loop run, each window / period gets the
  means' correction (stored pass with means minus without; rms by mean squares), per probe, only
  where the feed's line equals the stored rows' line (a decimated run's does not) and the stored
  pass can read the probe (capacitor i()/p() are loop-only: left as the line). a11: 23.824962 ->
  23.999384 V (= res.avg). Windowed loss summaries do NOT share this code and still read the line
  (llc esdirk43 S_hi [0, 2e-8] 3.2609e-5 J vs whole-run 3.2006e-5): not done.
- [x] 4 (13.20): not cured, +544.5 % / +26.84 %; cause measured (see 13.20): one step crosses the (closed: 991b2a1b, line 2724)
  100 ns ramp; rtol 1e-6 same rows; dt 1e-9 cures. No fix (C++ stage test).
- [x] 5 (ten bridges fuzz): not reached; nominal draw only: 0 of 60 diodes turned off above 50 mA. (duplicate of line 2742)
- Checks after f404785b (last code change; C++ last changed 51ef5bf8): full build -j1, ctest
  1161/1161, ruff + openspec 60/60 + no raw __attribute__; full pytest at 8d27fc7e: 5 failed
  (caused by 8d27fc7e, fixed in f404785b, 116 passed in those files), re-run after f404785b:
  10342 passed, 0 failed (161 skipped, 60 xfailed, 5 xpassed). Fuzz 0..60: both new tests 61/61. Readings vs base_5813a3ee: trbdf2 / pwl / dsed 0 moved; esdirk43 184 in 22 refs (the
  probe-row means): 167 toward dsed, 14 away (rectifier diode losses 1e-5 rel on both sides of
  dsed; ACF rms v(n_lo) 13.388 -> 13.3945, dsed 13.3906), 3 no ref. Wall ratio vs base (single
  sweep): esdirk43 0.96-1.01 on 4 refs (total 1.02), trbdf2 1.00-1.09 (rows identical: noise),
  pwl 1.00. Stubs --check not run (no binding change).

### Handover (wave 30, 2026-12-17)
- [x] 1 (13.20, 991b2a1b): ramp corners were already step boundaries; ESDIRK43 ran its c = 1/2 chord test only after
  a fast-mode gate edge. A step whose midpoint lies in a pulse voltage source's rise / fall now takes it. esdirk43
  before -> after: IGBT leg worst edge +544.5 -> +0.19 %, whole +26.84 -> +0.02 % (rows 1103 -> 1486); buck_l1
  +28.4 -> +0.91 %; gate_ramp +20.8 -> +0.04 %; mos_l1 +24.4 -> +0.68 %. Sweep: 109/113 esdirk43 refs row-identical,
  4 linear refs move <= 2.3e-9; trbdf2 / pwl / dsed rows identical. Test fails without (+544.5 %); fuzz 61/61.
  The brief's "first step inside a ramp at a fraction of it" was not needed (the test's rejects size it).
- [ ] 2 (light-load bridge R 3e5): NOT landed. Cause confirmed: trbdf2's step 24.970 -> 25.070 ms (100 us, h_max)
  jumps the pair's forward window 24.974 -> 25.026 ms; the stage point (25.0286) falls 2.6 us past it. Tried (94d88e06,
  reverted 96632fc4): halve a step whose parabola through (t, stage, t + h) of an OFF diode / OFF pair sum peaks
  forward with no crossing taken. Nominal 8 -> 10 (v_C 3.29 mV -> 1.6e-8 V off dsed), but 12 of 61 ulp draws still 9
  (a step from the window's start to its end: pair -4.7e-5 / +1.7e-4 V, the turn-on located then held), and the full
  suite failed 4 tests: DCM buck body diode turned on (trbdf2 + esdirk43, RL 100), floating bridge with choke held
  BR__D3 211 V, buck_trbdf2 interp_tol=0 golden moved. The rule needs to tell a conduction window from a ring.
- [x] 3 (ll08 rejects): readings of today vs 3.1.0 agree to 3e-8 rel; against pwl dt 0.5 ns the row-interpolated
  v(sw) error is max 0.463 V / mean 3.51e-5 V today vs 0.492 / 3.70e-5 with interp_tol=0 (2150 rows, 43 rejects;
  3.1.0: 2155 / 50); M1 energy identical (1.8566892e-5 J; pwl 0.5 ns 1.85773e-5). 184 of today's 227 rejects are the
  stage-point interpolation test's (3.2, update-trbdf2-commutation-resolution), clustered after the turn-off (phase
  0.35-0.5). Today's run is marginally more right (~6 % on the between-row waveform), the cost (+30 % wall) left.
- [x] 4 (ten bridges fuzz): 2026-12-18 wave 33, tools/fuzzplug.py seeds 0..60 on test_the_bus_common_mode_meets_the_cut_set_kcl[False-esdirk43] with the < 200 V bound now applied: 61 of 61 pass (box: 21 of 61 at 200-860 V); exemption removed, 147e6569.
- Review 2026-12-17t: (M2, 99457f84 + f98d89e8) decimated in-loop windows take the means' pass (23.9994 V = res.avg);
  loop-only probes warned by name. (M1) sliver line fix 30fb3ca4 REVERTED (cd30b29d): exact on the test chopper
  (-9.26e-12 -> -6.5e-17 C) but 129 of 157 moved esdirk43 readings went away from dsed (chopper_with_rc_snubber.yaml
  avg i(Rsn) -4.85441e-7 = dsed -> -4.79269e-7; ll09 S_lo i_rms 6.9293e-4 = dsed -> 7.2869e-4): the row before the
  probe row is not the sliver's start on every edge kind; open. (L3) windowed V_f loss summaries: not reached.
- Checks at cd30b29d (last code change): build -j1, ctest 1161/1161, ruff + openspec 60/60 + no raw __attribute__,
  full pytest 10343 passed 0 failed (161 skipped, 60 xfailed, 5 xpassed), readings vs base_0c1975b9 0 differing on all
  four engines; wall ratio (single sweep) trbdf2 1.000, esdirk43 1.027 (interleaved off/on 1.012), pwl 1.004, dsed
  1.003. Stubs --check not run (no binding change).

### Handover (wave 31, 2026-12-18)
- Speed block, Newton path (plan `diag/speed/PLAN.md`). Already on 93ce0ca7 before this wave: factor skip
  (c17b2296), union-find path halving (089084fe), macOS reference smoke folded into the 3.12 leg.
- e83a208e: the round-off acceptance row scale uses workspace buffers (no allocation per solve; bit-identical on the
  Shockley buck and rectifier n = 51 / 483 / 1503, pwl + trbdf2). Shockley buck pwl 10.62 -> 9.98 ms, trbdf2
  7.13 -> 6.77 ms (medians of 7 interleaved runs).
- 63c02f29: stage B of update-newton-persistent-solver (5.3-5.5 ticked, 5.1 / 1.5 partial). Rectifier n = 1503 pwl
  73.7 -> 37.7 ms, trbdf2 349 -> 191 ms; B1 alone (ordering) is ~4 % of it. Off below 32 unknowns: the small
  Newton circuits whose stalls / aborts are round-off draws (`test_newton_stall_and_mask_chatter.py`,
  `test_newton_roundoff_floor.py`) failed with the reordering on and pass with the 32 rule. Fresh-context reviewer:
  no defect. `benchmarks/goldens/trbdf2/trbdf2_identity.json` was already 0/9 at 93ce0ca7 (stale local gate), not
  re-recorded.
- 06509947: macOS builds -j3, LTO off except the 3.12 Python leg: untested until a CI run.
- 5ca2246b: perf_counters.yaml bounds the Newton cells' factorisation work (round-off spread in its header).
- 44a964d0: review item 5 (decimated plain trbdf2 wording + mid-run window test against pwl at 2 ns).
- Open: fuzz seeds 6/9/15/25/33/36/45/48/52 fail the existing `test_counter_gate[diode_bridge_rectifier]`
  (trbdf2 n_diode_events 20 > 19 x 1.02), a linear cell this wave does not touch; Woodbury not tried.
- Checks: the final gate did NOT complete: its -j1 build was stopped by diskguard at 95/152 objects (disk 397 MB free,
  not this tree: build/ stayed 742 MB). Run before this wave's push: the targets touched were built and run
  (layer0 [pulsim_lu] 37 cases, the Newton zero-alloc case), the Newton / golden / identity / counter pytest subset
  (151 passed), test_decimate_accepted (10 passed), fuzz 0..60 on the new tests. Resume with the full gate_core run.

### Handover (wave 32, 2026-12-18)
- [ ] 1 partial (section 5, dadcecf2): diagnosis on today's tree: gate-ramp sub-steps per piece set globally,
  V_out 1 / 4 / 16 / 64: 19.6718 / 19.7493 / 19.7509 / 19.7511 V (trbdf2 rtol 1e-8: 19.7511 V); 1 piece runs the
  piece unarmed (0 crossings cut). Phase windows at 64 (others 1): rise only 19.659, fall only 19.764, fall first half
  19.726 V: the need is not where the IGBT's alpha moves (an alpha-law sizing read 19.659 V and was dropped). Landed:
  a ramp spanning several pieces gives each its share of the cap, ceil(64 x piece / ramp), at least 2. Boost example
  restart_substeps 5,042,306 -> 242,910, simulation 15.7 -> 2.9 s, peak 947 -> 128 MB, V_out 19.7511 -> 19.7493 V.
  The 5 J cut tests (ramp inside one step) keep 64. New test: 0.5 ms boost mean v(vout) 3.3e-3 V off trbdf2 rtol
  1e-9 (bound 0.01; one unarmed piece reads 0.058 V off). 5.2 partial: instructions per step not measured under the
  cost gate (wall only); no MOSFET gate-ramp circuit with a multi-step ramp measured.
- [ ] 2 (section 3): re-measured. The ABSOLUTE v(vout) last sample spreads 0.117 V (1.75 %) over 24 draws at 2 ns:
  that is the floating output's common mode (state difference 4e-3 of the state scale already at the first step).
  The differential v(vout) - v(rect_neg) spreads 6.09e-5 V in two clusters (6.69878 / 6.69884 V, 7 / 17 draws);
  1 ns: 6.698764 V (discretisation 1.46e-5 V). First divergence: commutation 6 at 6.2416 us, two diodes (branches 6
  and 7) turning off within 3e-12 s, ordered differently by the draw (348 vs 344 commutations). At 1 ns one draw
  refuses (hysteretic law, instant current move at 0.16 ms). Not cured; 3.3 stays open.
- [ ] 3 (dsed lcp short conduction): re-measured, still dropped at 55 / 200 us (strict xfails hold). Tried
  (a8353977, reverted 31b708b9): cap a widened pass at half the departure of the mode with the ties held ON, when that
  is past the previous pass. The 55 / 200 us cells passed, but five exact-engine tests failed
  (test_engine_conformance lcp-vs-default and mode-guard diagnostics [dsed], test_release_findings_c F-4-2 PSFB branch
  form under auto, test_soft_switching_kpi both parallel rectifier diodes on lcp x2). lcp at t_end 0.2 s dropped even
  with it (10 000 cut_set, bus 271.39984 V). The box's default-selection half is cured on today's tree without it:
  t_end 0.2 s 0 cut_set, bus 271.404664 V against trbdf2 rtol 1e-9 271.404631 V.
- [ ] 4 (13.8 / 13.9): not reached (budget).
- Extra 5 (b96feec6): counter gate cell rectifier_ladder51 (156 unknowns, partial refactor on): full factorisations
  frozen 5 / 475 (fuzz 0..60: 4-4 / 470-470), min:newton.partial_refactors 1; a frozen key the run no longer
  reports fails (it read 0). No existing frozen value raised.
- Extra: 30 boxes ticked from `pulsim_wt/OPEN_BOXES_2026-12-18.md` ("closed:" / "duplicate of" notes on each).
- Checks at 31b708b9 (last code change): build -j1, ctest 1163/1163, ruff + openspec 60/60 + no raw __attribute__,
  full pytest 10349 passed 0 failed (161 skipped, 60 xfailed, 5 xpassed), readings vs base_0c1975b9 0 differing on all
  four engines. Fuzz 0..60 on the three new tests: 0 failures. Not run: cost gate (instructions per step), stubs
  --check (no binding change), Eigen 3.4.0 build.
- Wave 33 (2026-12-18, fix/loop-charges-all-engines):
  - [x] Review 2026-12-18c item 0: dadcecf2's per-piece share of the gate-ramp cap read MOSFET switching energy
    high (leg 100 V / 10 A / dt 10 ns, mid-step ramp, vs trbdf2 rtol 1e-8: E_off +3.4 / +3.6 / +5.1 / +18 % at
    k = 2 / 4 / 16 / 64). 121ebe34: runs with a level-1 MOSFET keep the full cap: E_off +0.77 / +0.29 / -0.07 /
    -0.07 %, E_on +0.04 / -0.08 / -0.11 / -0.09 %; MOSFET boost dt 100 ns total device energy -0.05..-0.13 % (was
    +1.9 / +2.3 %). IGBT runs keep the share: boost example 242,910 sub-steps, V_out 19.7493 V (19.7511 V trbdf2).
    Pinned by test_a_mosfet_gate_ramp_keeps_the_full_cap_per_piece (61 seeds pass; the circuit has no R / C, so the
    fuzz does not touch it). IGBT leg E_on -1.3 % at k = 2 / 4 is pre-existing (-1.4 % with the full cap).
    Counter reminder: no re-freeze line when ceil(1.01 x got) equals the frozen value (ladder51 pwl 4 vs 5).
  - [ ] Open, pre-existing (3.1.0 the same): a gate ramp starting exactly on a step boundary reads E_off 17x off
    (MOSFET, k = 1) and 17 % off (IGBT) on pwl. Not taken (budget).
  - [x] test_trbdf2_lcp_and_loop_release_diagnostics: bit equality of two separately built circuits replaced by
    same step count + v within 1e-7 relative (61 of 61 fuzz seeds; was 55 of 61 failing), 147e6569.
  - [ ] test_counter_gate[diode_bridge_rectifier] (trbdf2 n_diode_events 20 > 19 x 1.02 on fuzz seeds 9, 10, 16,
    48, 50, 53, 59, 60): diagnosed, NOT cured, frozen value kept. The 20th event is a real wrong state, not a
    reordering: at the pair turn-off (2.5586 ms, seed 9) D4 is located first and D1 is left ON with exactly zero
    current; after it D1 carries reverse current growing from -3.5e-10 A to ~-1e-6 A and turns off only 0.3 ms
    later, when it leaves the leakage band (held_tolerance g_off/g_on (1 + |v_D|)). Closed form: with D4 off, v_D1
    = 2 g_off (V_s - v_out) / (g_on + 3 g_off), negative right after the turn-off, so D1 must turn off with D4.
  - [ ] Row 18 (pwl bridge, Rtie 1 MOhm): measured seeds 0-5, D4 flips 8 / 8 / 8 / 12 / 8 / 6. The extra D4 blips
    after the pair turn-off (5.986 / 5.992 ms) sit on a node whose voltage is set by Rtie against 2C/h: true v_dn
    = 2 g_off (v_s - Vc) / (4 g_off + 1/Rtie) ~ -1.6e-7 V 4 us after the turn-off, while the solve's round-off on
    it is ~ eps x (2C/h x Rtie) x 100 V ~ 4e-6 V; pwl has no predicate-noise band (trbdf2's predicate_noise).
    Same family as the trbdf2 item above (a diode decided on a leakage-held signal), but two engines and two
    mechanisms (ON diode at zero current kept ON; OFF diode flipped by solve round-off): no single tie rule.
    Not cured (budget).
- Wave 34 (2026-12-18, fix/loop-charges-all-engines):
  - [x] Review of 90f2f9d7 item 0: IGBT gate-ramp share read E_off / E_on +2.6 / +3.5 % (k = 64), kappa 100
    +2.0 / +4.9 % (16) and +4.1 / +14 % (64), V_T 12 +2.9 / +4.4 % (64). 2b7ad5bd: at least 8 per piece, the full
    cap from half a ramp: all edges within 1 % of trbdf2 rtol 1e-8 or no further off than the full cap, except
    kappa 100 k = 2 E_on -1.62 % vs full cap -1.54 % (the k = 2 quarter pieces get 16). MOSFET leg unchanged.
    Boost example 562,869 sub-steps, V_out 19.7505 V. Pinned by test_an_igbt_gate_ramp_share_meets_the_oracle
    (no R / C: fuzz cannot perturb). Clamp diagnostics band: derivation written (comment only).
  - [x] Row 38 (buck_igbt, gate referenced to the emitter, trbdf2 -3.7e6 V, V(out) 5.71 V vs pwl 14.85 V):
    traced, the turn-off came at a source breakpoint whose restart committed its probe with D1 OFF (no crossing
    step at all; DIAG4's landing branches were not involved). 55a97ae5: cascade at the source breakpoint, single
    diode-ON trials when its probe fails. After: 14.853691 V (esdirk43 14.853682) vs pwl dt 2e-8 14.853685 V;
    61 of 61 fuzz seeds. Warning text corrected.
    4156fe11: the source-corner flips recorded as commutation events; the cascade's settled probe counts as the
    refresh probe (mosl1_trbdf2 golden digests bit-identical). Readings: only buck_mosfet_nonlinear and ll08_buck_mosfet
    move (trbdf2 / esdirk43), to pwl's values (i_peak 214 A -> 8.07 / 2.89 A, min v(sw) -8.5 V -> -0.054 V).
  - [ ] Row 37 (gate referenced to ground): trbdf2 / esdirk43 now run it (14.85369 V, equal to row 38's oracle);
    pwl still aborts at 8 us (Newton two-cycle with D1 held OFF). Manifest entry kept "error" (no pwl value).
  - [ ] Row 39 (esdirk43 light-load bridge, diode charge 0.031 uC vs 52.59 uC): measured on 55a97ae5. Row 280 ->
    281 is an ON step (bits 1001 at 281) whose two stored ends carry ~0 A (7e-10 A, -6.5e-7 A) while v_C rose
    2.69 mV: no interval mean built from those ends can hold the 2.7 uC, so "always store a mean at landings" would
    not cure it; the step's own stage quadrature has to be stored (engine change, not taken). 282 -> 283 (+0.54 mV,
    bits 0000): D1 is held OFF forward there (res.i warns, 6 samples from 25.0056 ms, up to 2.58 V). Not cured.
  - [ ] Items not reached (budget): bridge D1 reverse current after D4 (counter gate seeds), dsed lcp tie cap
    (row 13), missing-right-limit warning (rows 14 / 21), snubbed-diode xfail bands (row 6).
  - Recorded (pre-existing, 3.1.0 the same): IGBT with a Shockley freewheel diode has no ramp sub-stepping, E_off
    -6.8 % / E_on -12 % at k = 16; MOSFET boost per edge at k = 4 -1.3 % / +1.6 %.

### Handover (wave 35, 2026-12-18)
  - [x] Row 36 (pwl gate ramp on a step boundary, period 1 s): reproduced on 672c8eb7 (MOSFET E_off 4.1086e-6 J vs
    trbdf2 rtol 1e-8 2.2899e-7 J, +1694 %; IGBT +17.2 %). Two links, both traced with a build: the half-open restart
    check cancelled a corner "at" both window ends (snap band 1.42e-14 s > window 1e-14 s), and after that cure the
    band +1.0..+1.42e-6 dt still read +951 %: `gate_ramp_at` / `gate_ramp_pieces` wrapped a corner just ahead of t
    into the previous period with `snap`, not the pulse's band. c527d3b5: `source_jump_near` (closed window) at the
    four centred sites, the gate-ramp tests widen snap to the pulse band. After: +2.77 % / +0.026 % over the whole
    band; IGBT k = 2, 4 on the grid within 0.7 % (default, kappa 100, V_T 12). Prediction simulated by starting a run
    at t_start = 0.75 s (dt 10 ns, 10 us periodic ramp, k = 1): 3.1.0 pwl +268 % vs +0.74 % at 0 s (pwl bit-identical
    to 672c8eb7 at the boundary case); now +0.745 % at both. A hard PWM edge was not affected (-0.56 % at both on
    3.1.0). pwl readings: 0 of 113 move.
  - [x] IGBT gate-ramp share, steep channel (review of 672c8eb7): reproduced kappa 100 E_on +2.15 % (k=8), -1.60 %
    (k=3), -1.70 % (k=4 and k=2, half-step start). Full cap here = 64 per piece (floor 64), not the review's raised
    halvings, which over-resolve pieces past half a ramp. Floors 16 / 24 / 32 and a full cap from a quarter ramp all
    left a kappa-100 case further off than the full cap (e.g. floor 24: -1.39 % vs -1.33 % at k=8 half-step). kappa
    10 / V_T 12 at the share: every edge at k = 2, 3, 4, 8, 16, 32, 64, 128, mid- and half-step starts, within 1 % or
    closer than the full cap (worst E_on -1.43 % vs -1.54 %, V_T 12 k=3 half-step). kappa 15 the same; kappa 30 ties at k=3 half-step
    (-1.50 vs -1.50 %). Rule: kappa > 15 takes the full cap (kappa 100 now reads the full-cap numbers exactly). The
    full cap's own E_on residual is pwl's outer step: kappa 100, k=8 length, -1.23 / -0.62 / -0.09 % at dt, dt/4,
    dt/16. The boost example (kappa 15) keeps its share: restart sub-step test unchanged (19.7505 V not re-measured).
  - Recorded: trbdf2 aborts ("zero-time diode cascade at a diode event ... no converged probe solve") on a buck
    with a ground-referenced IGBT gate pulse with 100 ns ramps (24 V, 35 V drive, 47 uH, 100 uF, 10 Ohm), at
    8.086 us, for kappa 10 AND 100; 3.1.0 aborts the same way, so not caused by the last push. pwl runs it (7.13 V).
  - [ ] Row 39 (esdirk43 light-load bridge): reproduced 0.0312 uC vs 2 x KCL 53.39 uC. Traced with a print at the
    landing commit: the conduction sits in ONE SDIRK trap landing [24.975981, 25.005611] ms under the ON mask
    (sdirk=1, no mean stored). Both stored ends AND the right-limit row at 280 (ON, va - vp = 0.70000000) carry
    ~0 A, yet v_C rose 2.69 mV in that trap solve: the trapezoid's start capacitor current is the history's, about
    0.18 A (inferred from C dv = h (i0 + i1)/2, not printed), consistent with no stored row. A mean from the stored
    ends cannot carry it; the mean that can is x_bar with G x_bar = b_bar - C (x1 - x0)/h under the landing's mask
    (one extra solve per landing; G can be singular with capacitor-only nodes). Not cured.
  - [ ] Not reached (budget): bridge D1 reverse current after D4 (fuzz seeds 10, 16, 48 re-confirmed failing at
    n_diode_events 20 > 19; seed 9 passed in this run), row 37 pwl, row 3, row 18, row 13.
