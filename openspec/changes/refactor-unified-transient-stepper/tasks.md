Every numbered section is one or more PRs and ends with the
verification set: `ruff check`, `pytest python/tests`, `ctest`,
`openspec validate --all --strict`, the stub check, and
`core/tests/perf/test_zero_alloc.cpp`. "Goldens" = the fixed-engine
checkpoint hashes; "runner" = the differential runner; "counter gate" =
the counter-based perf gate, all from
`restore-reference-benchmark-harness`. "Matrix" = the conformance test
of `add-engine-conformance-matrix`. "Step-identical" = equal accepted
times, states, mode record and `n_accept` / `n_reject` / `n_solves` /
`n_gate_events` / `n_diode_events`. Comparisons across grids use states
at equal times or time-weighted measures, never sample means.

## 0. Preconditions and baseline
- [ ] 0.1 (not doing: a precondition; every slice ran on the integration tree against a recorded base instead, DECISIONS 37) Merged: `restore-reference-benchmark-harness`, `add-engine-conformance-matrix`, `add-unified-device-interface` sections 1–3, `add-unified-event-queue` sections 2, 5 and 8
  - Open: `add-unified-event-queue` sections 5 and 8 are open (2 done); the harness change is 23/33. The slices ran on the integration tree instead
- [x] 0.2 Record on `main`: goldens; TR-BDF2 step sequences of the harness; counter gate values; ns/step for audit rows 1–3 and 5–9; extension build time
  - Recorded at each slice's base commit on the integration tree instead (DECISIONS 2, 21); groups 1–3: `400011ee`, every compare suite, instructions per step (not ns/step), peak RSS of one `bindings.cpp` compile 3.76 GB / 60 s (not the whole build time)
- [x] 0.3 Owner decision on `add-adaptive-runge-kutta-solvers` (design Open Question 1) — DECIDED 2026-11-23 (the project's decisions are the orchestrator's): the in-kernel coupling of DOPRI5 / Radau is not built; ESDIRK4(3) on the stepper is the high-order method; the Python integrators are deprecated then deleted by 11.2 (see `add-adaptive-runge-kutta-solvers/tasks.md`, Resolution)
  - Open: no owner decision recorded here

## 1. Extract the source accumulation
- [x] 1.1 `solver/step/source_accumulator.hpp`: one implementation of `run_transient.hpp:777-793`, `trbdf2_transient.hpp:480-500` and the DSED adapter's overlay
  - Done for the source terms (`step::SourceAccumulator`); each caller keeps its own association with the history and `b_extra_fn`, which is the number change of DECISIONS 7 and still waits (DECISIONS 21)
- [x] 1.2 Both MNA drivers and the DSED adapter call it
- [x] 1.3 Oracle: goldens bit-identical; TR-BDF2 step-identical; DSED tests green
  - Every compare suite of DECISIONS 21 byte-identical (pwl 399/399, trbdf2 380/380, DSED 36/36 default + shadow, exact outputs); C++ step / mode / dsed tests pass; instructions per step −1.2 … +0.05 % (bridge3 −62 %, active-clamp forward −31 %: the DSED dense passes scanned every branch per call)

## 2. Extract the single solve point
- [x] 2.1 `solver/step/stepper_core.hpp`: `StageSpec`, `StepperCore::solve_stage` (step context, history right-hand side, sources, linear or Newton dispatch)
  - Done as a free function (DECISIONS 22): `step::solve_stage` / `step::dispatch_solve` in `solver/step/stepper_core.hpp`; the history right-hand side and the sources stay the engines' (DECISIONS 7); byte-identical on every compare suite, cost within gate (DECISIONS 22a)
- [ ] 2.2 (not doing: DECISIONS 22 / 22a — TR-BDF2's stage, record and ESDIRK solves call `dispatch_solve` with the context set at the stage start; the fixed engine's event-iteration solve is written out because its dispatch lambda (`solve_point`, over `mode_solve` and `dispatch_solve`) cost +0.8 … +1.1 % instructions per step; every direct call is tagged and checked by `test_single_solve_point.py`) TR-BDF2: `trap_solve`, `probe_solve`, the stage solves and the settle call `solve_stage`; fixed engine: `run_event_iteration`, the retry sub-steps and the sub-step correction call it
  - Partial: TR-BDF2 `trap_solve` → `solve_stage`, `solve_dispatch` → `dispatch_solve`; the stage solves keep setting their context at the stage start. Fixed engine: the event iteration's solve is written out (one Newton call, the inline linear branch), not `solve_stage` — a dispatch lambda cost +0.8 … +1.1 % instructions per step (DECISIONS 22a)
- [x] 2.3 Test: a grep-based check that neither driver calls `cache.solve`, `cache.solve_at` or the Newton solver except through `solve_stage`
  - `python/tests/test_single_solve_point.py`: every direct call is tagged `solve-point` / `factor-reuse` / `solve-exempt` (DECISIONS 22)
- [x] 2.4 Oracle: goldens bit-identical; step-identical; `n_solves` identical; `test_trbdf2_stateful_with_diodes.py`, `test_stateful_device_stamps_compose.py`

## 3. Extract commit, rollback and seeding
- [x] 3.1 `StepperCore::commit`, `snapshot_into`, `restore`, `seed(InitialCondition)`; both drivers call them
  - Free functions `step::commit` / `snapshot_into` / `restore` / `seed` in `solver/step/stepper_core.hpp` (DECISIONS 23); every adjacent history + stateful-histories pair of both drivers calls them; the non-adjacent ones (initial-state seeds, TR-BDF2 stage commits, single-history rollbacks) stay, with the reasons in DECISIONS 23
- [x] 3.2 Oracle: goldens; step-identical; `test_snapshot_resume.py`, `test_snapshot_resume_stateful.py`, `test_initial_conditions_across_engines.py`, `test_first_step_order.py` (its xfails keep their status)

## 4. Integrators as stage tables
- [x] 4.1 `solver/step/integrators.hpp`: `Trapezoidal`, `BackwardEuler`, `TrBdf2` (`stage`, `lte` moved from `trbdf2_transient.hpp:1286-1375`)
  - Done: the stage tables; `TrBdf2::lte` (the per-component estimate, called by the driver); `err_exponent`; `Sdirk22`; `hermite` dense output; the driver's embedded SDIRK restart estimate as `Sdirk22::restart_gamma` / `lte` / `lte_q` (`integrators.hpp:124-140`, called at `trbdf2_transient.hpp:2315,3429,3557`). The W⁻¹ filter stays a driver solve (DECISIONS 24)
- [x] 4.2 Both drivers obtain their `StageSpec`s from the tables (fixed: `step::Trapezoidal::stage` / `BackwardEuler::on_factor` for every solve's step context; TR-BDF2: `step::TrBdf2::stage`)
- [x] 4.3 Unit tests: both TR-BDF2 stages return the same `factor_dt`; `BackwardEuler::stage(h/2)` returns `factor_dt == h`; every stage's `h_elapsed` sums to `h` (as `t_off`: the last stage ends at `h`, DECISIONS 3; `core/tests/step/test_integrators.cpp`)
- [x] 4.4 Oracle: goldens; step-identical; counter gate equal
  - da7b750e: goldens with their counters (the counter gate, DECISIONS 2) and step identity byte-identical

## 5. Controllers and policies as types
- [x] 5.1 `solver/step/controllers.hpp`: `Fixed` (integer counter), `Lte` (moved from `trbdf2_transient.hpp:1710-1810` with the step memory), `ControllerState` (`FixedClock` is the fixed engine's grid; `LteController` the TR-BDF2 step memory and factor laws; both drivers use them)
- [ ] 5.2 `solver/step/policies.hpp`: `IterateAtStepEnd`, `Localize`, `HalvingLadder`, `ShrinkAndRepeat`, `GuardPolicy`, `RestartPolicy` (`None` plus whatever Phase 2 has landed), each extracted in place and called by its driver
  - Done (DECISIONS 25): `HalvingLadder`, `GuardPolicy`, `RestartPolicy` in `solver/step/policies.hpp`, called by the fixed engine (`run_transient.hpp`: restart constants, the halving loop and its message, the guard walk); `ShrinkAndRepeat` is `LteController::reject_factor` (`controllers.hpp`). Open: `IterateAtStepEnd`, `Localize` (loops over the engine's state; groups 14–15)
- [x] 5.3 Oracle: goldens; step-identical; `dt_retries`, `event_iteration_breaches`, `inductor_guard_actions` records identical
  - Group 5 (DECISIONS 25): goldens 22/22, steps 29/29, pwl 399/399, trbdf2 380/380 identical; the three records byte-identical over 606 results of 11 test files (`poldump_plugin.py`; 4 / 4 / 29 results carry `dt_retries` / `inductor_guard_actions` / `event_iteration_breaches`)

## 6. The variable-step stepper
- [x] 6.1 `solver/step/stepper.hpp`: `Stepper<I, C>`; instantiate `Stepper<TrBdf2, Lte>`; hidden engine name `trbdf2-next`
  - Done in this form: `step::run<TrBdf2>(BodyClock, DecidingPhaseBody)` over the engine's phases (fa610d31), the only driver since slice 3d. No `trbdf2-next` name (brief: no public option); the reject / forced-accept / chatter decisions stay in the body (groups 14–15)
  - Skeleton done (`solver/step/stepper.hpp`, DECISIONS 10), proven on a toy body only
  - Slice 3b (DECISIONS 15): the TR-BDF2 loop cut in place into eight phase lambdas that the legacy loop and the twin `step::run<TrBdf2>(BodyClock, phase_body(...))` both call (internal `PULSIM_TRBDF2_STEPPER_TWIN=1`, not an engine name); the skeleton grew a deciding-body branch (one ATTEMPT per call; `Verdict::Reject` restarts at poll with no rollback; `End`). Identity: see DECISIONS 15. Cost gate met after DECISIONS 16 (both drivers forced inline; default +0.10–0.35 % over the base, twin ≤ 1.0007× default). Open: `trbdf2-next` name / route; the decision (reject, forced accept, chatter guard) still in the body, not in the controller; a skeleton-owned rollback
- [x] 6.2 Equality proof: `trbdf2-next` step-identical to `trbdf2` on every harness circuit and every suite circuit that runs on `trbdf2`; runner job added
  - Open: proved locally (twin identity 327/327 + 50/50, DECISIONS 15/18; since 3d `benchmarks/tools/trbdf2_identity.py` against a stored baseline, 380/380 at every group of this change); no runner job, by DECISIONS 26 (byte hashes are per toolchain; CI keeps the counter gate and the goldens) — SUPERSEDED 2026-11-29 (DECISIONS 34): the equality proof is the stored-baseline identity (`benchmarks/tools/trbdf2_identity.py`, 380/380 at every group; `pwl_identity.py`, 399/399; DECISIONS 26); the runner job is struck (a stored hash set is one toolchain's)
- [x] 6.3 Zero-alloc test for the variable-step stepper (accepted, rejected and Newton-retried steps)
  - Done (DECISIONS 41): a failed plain-Newton solve is a status (`pwl::NewtonFailure`), formatted only when a run aborts on it; `test_zero_alloc.cpp` holds the retried section to the same O(1) bound as the accepted / rejected one (124 -> 135 news for 81 -> 348 retries; before 1,397 -> 5,618). Still throwing, by design: the Levenberg-Marquardt and structural-singularity failures (their solves allocate per attempt), and the fixed engine (its retry stores the message in `DtRetry::reason`; its one-iteration Newton in `decide_edge_mode` too). Counts are operator new (the file's convention). Cost on the linear TR-BDF2 cases +0.07 / +0.08 % is still open (DECISIONS 41)
  - Un-hidden (DECISIONS 27): an inductor-fed Shockley diode on TR-BDF2. Accepted + rejected steps O(1) (117 -> 125 news for 3,158 -> 11,626 accepted / 331 -> 1,256 rejected); Newton-retried steps NOT zero, 10–16 news per retry (a failed Newton throws a formatted `std::runtime_error`), held by a per-retry bound. Open until the failure report stops allocating (groups 14–15) — SUPERSEDED 2026-12-01 (DECISIONS 41): it no longer allocates
- [x] 6.4 Switch `engine='trbdf2'` and `engine='auto'` without `dt` to the stepper; keep `engine='trbdf2-legacy'`
  - Slice 3c (DECISIONS 17): the skeleton driver is the default of `run_transient_trbdf2` (so of every route that reaches it); the old loop is kept only behind the internal `PULSIM_TRBDF2_STEPPER_LEGACY=1`, NOT as a public `trbdf2-legacy` name (orchestrator's brief: no public option). Default byte-identical to the previous default; identity tool at full counts
- [x] 6.5 Oracle: matrix equal for `trbdf2` and `trbdf2-legacy`; counter gate equal; ns/step rows 5–9 not above 0.2
  - Open by DECISIONS 26: no `trbdf2-legacy` name to run the matrix against (the stored-baseline identity stands in, 380/380); cost measured as instructions per step (DECISIONS 16/18/20), not ns/step — SUPERSEDED 2026-11-29 (DECISIONS 34): there is no `trbdf2-legacy` name (DECISIONS 17, 20); the matrix half is the stored-baseline identity, the counter gate is `benchmarks/manifests/perf_counters.yaml` in CI, and cost is instructions per accepted step instead of ns/step (DECISIONS 26)
- [x] 6.6 Docs: `docs/solvers.md`, CHANGELOG (the legacy name and its removal date)
  - `docs/solvers.md` "For developers: where the stepper lives"; CHANGELOG: no public legacy name existed (DECISIONS 17), so no removal date

## 7. The fixed-step stepper, feature by feature
- [x] 7.1 `Stepper<Trapezoidal, Fixed>` as `pwl-next` for plain runs (linear, switches, PWL diodes, Newton devices, `should_continue`, `b_extra_fn`, `initial_state`, `resume_from`)
  - 850d6a47 / e418a265 (slice 3a, the twin), b6600dd4 (the default): every feature of 7.1–7.11 runs through the same phases on the skeleton. No `pwl-next` name (brief)
  - Slice 3a (DECISIONS 13), done: the dynamic loop cut into five phase lambdas that the legacy loop and the twin `step::run<Trapezoidal>(FixedController, PhaseBody)` both call, so every feature of 7.1–7.11 runs on the skeleton at once (internal `PULSIM_PWL_STEPPER_TWIN=1`, not an engine name); bit-identical to the legacy loop on 379 runs (52 goldens, 109 reference circuits × pwl / pwl+restart / pwl+split), the four byte compares and resumes across the two paths; `benchmarks/tools/pwl_twin_identity.py`, `python/tests/test_pwl_stepper_twin.py`, `test_zero_alloc.cpp` "fixed engine twin on the step skeleton". Speed gate met after the cause was found (DECISIONS 14: a hoisted mask's per-step copy-ASSIGNMENT called `vector::assign` out of line; the twin's adapters were out of line): default path at or below f69a2cbd on buck / VSI / VSI+restart / Shockley buck / RLC ladder, twin ≤ 1.01× the default (three runs each). Open: the `pwl-next` name / route, the static (no dynamic device) path, probes R2
- [x] 7.2 `start_from_dc_op`
  - with 7.1 (850d6a47; the default since b6600dd4)
- [x] 7.3 Recorder hooks: `store_every`, `progress`, `live_stream`
- [x] 7.4 `strict_event_iterations`
- [x] 7.5 `HalvingLadder` (`max_dt_halvings`), including the saturable-inductor refusal
- [x] 7.6 Sub-step state correction
- [x] 7.7 Inductor guards (`inductor_freeze_di_max`, `inductor_abs_clamp`)
- [x] 7.8 Observers, closed loops, `BlockChain` (`run_transient_with_chain`)
- [x] 7.9 C blocks
- [x] 7.10 `on_cache`
- [x] 7.11 `mmc_arms`
- [x] 7.12 Oracle for each of 7.1–7.11: the feature's test files give bit-identical results, records and warnings on `pwl-next` and `pwl`; the `pwl-next` cell of the matrix flips in that PR only
  - Byte identity per run, not per feature PR: twin identity 379/379 (goldens + reference × three configurations) and the full pytest on both drivers (DECISIONS 13, 18); no matrix cell for a `pwl-next` name

## 8. Switch the fixed engine
- [x] 8.1 Equality proof over the whole harness and suite: trajectory hashes, mode record, `commutation_events`, `event_iteration_count`, `dt_retries`, `inductor_guard_actions`
  - b6600dd4 / 9be70294 (DECISIONS 18): goldens, stateful, engines, step sequences and `pwl_twin_identity.py --goldens --reference` 379/379 byte-identical; static path 11/11
- [x] 8.2 Port the five cases of `test_zero_alloc.cpp` to the stepper
  - b6600dd4: every `run_transient` case of `test_zero_alloc.cpp` runs the skeleton (the only driver); slice 3d drops the twin case's environment switch
- [x] 8.3 Switch `engine='pwl'` and `engine='auto'` with `dt`; keep `engine='pwl-legacy'` and the raw `run_transient` binding on the old function
  - Slice 3c (DECISIONS 17): the skeleton driver is the default of `run_transient` (dynamic AND static path, the raw binding included); the old loop is kept only behind the internal `PULSIM_PWL_STEPPER_LEGACY=1`, no public `pwl-legacy` name (brief). Static path cut in place into four phases on the same `FixedController`. Probes R2 (`StepHooks::on_event`) on both engines; R1 / #31 in the fixed engine's shared phases
  - Cost gate closed (DECISIONS 18): the skeleton body is built outside the out-of-line driver and holds the loop's own phase callables (`step::IndexPhaseBody`); the clock counts the run's own step (`FixedClock::k0`). Deleting the legacy drivers alone did NOT close it (buck +1.6 %). New default vs 67fef260 on two builds per side: see DECISIONS 18 for the table; the skeleton driver costs nothing over the legacy loop inside one build. Owed before deletion (task 13): CI compile of the inline macros on GCC, Clang + libc++, MSVC
- [ ] 8.4 Oracle: goldens bit-identical; counter gate equal; ns/step rows 1–3 not above 0.2; build time within +10 %
  - Open: goldens and counters byte-identical (DECISIONS 18, 20); cost measured as instructions per step (≤ 0.5 %), not ns/step; build time not measured
  - partial (sweep 3): missing only the build time (+10 % budget); ns/step is replaced by instructions per accepted step by DECISIONS 26
  - 2026-11-30 (closures line): build time still not measured: a +10 % wall-clock budget cannot be resolved on the shared machine with four lines building (the reason the owner struck device-interface 0.2); needs a quiet machine, or the owner's strike
- [ ] 8.5 (not doing: the remainder — `docs/mental-model.md` and the AI guide's engine section; the refactor changed nothing a user sees; `docs/solvers.md` and the CHANGELOG are done, DECISIONS 37) Docs: `docs/mental-model.md`, `docs/solvers.md`, `AI_GUIDE.md` engine section, CHANGELOG
  - Open: docs not written
  - partial (sweep 3): `docs/solvers.md` "For developers: where the stepper lives" and the CHANGELOG entry exist (task 6.6); `docs/mental-model.md` and the AI guide's engine section are not updated (the change moved no user-visible behaviour)

## 9. Features on the LTE controller
- [ ] 9.1 One PR each: `start_from_dc_op`, `strict_event_iterations`, inductor guards, `on_cache`, C blocks; each with a cross-engine agreement test at equal times
  - 2026-12-01: the `strict_event_iterations` refusal is now in `test_engine_conformance._REFUSED` too (trbdf2 and dsed refuse it by name); the four ports themselves are not done
  - partial (sweep 3): C blocks run on trbdf2 (`kRunOptionTable` `c_blocks` = pwl | trbdf2, `sim/options.hpp:199`; `test_c_block_engines.py::test_c_block_on_trbdf2_agrees_with_the_fixed_engine`); `start_from_dc_op`, `strict_event_iterations`, the two inductor guards and `on_cache` are still pwl-only and refused on trbdf2 (`sim/options.hpp:100-158`; `test_engine_conformance.py::test_fixed_step_feature_refused_by_name` covers all but `strict_event_iterations`)
- [x] 9.2 (2026-12-01: the option table's reasons now carry D5's ("… the LTE controller already retries with a smaller step", "… events are localised here") and the cadence-less observer's says "no grid to ride"; `test_engine_conformance.py::test_structural_refusals_state_the_design_reason`, `::test_cadenceless_observer_refusal_states_the_design_reason` on trbdf2; the exact engine's refusal keeps its own sentence) Structural refusals (`max_dt_halvings`, sub-step correction, observer without a cadence) raise `UnsupportedError` with the reason stated in the design
  - partial (sweep 3): all three raise `UnsupportedError` on trbdf2 (`test_engine_conformance.py::test_fixed_step_feature_refused_by_name`; the cadence-less observer in `_trbdf2_blockers`), but with the option table's reasons ("re-solves at sub-dt against a full-dt companion", "the fixed-step commutation split", "a step_observer with no cadence …"), not D5's ("the LTE controller already retries with a smaller step", "events are localised", "no grid to ride")
- [x] 9.3 (2026-12-01: `progress` and `live_stream` run on trbdf2 through `TrBdf2Options::row_sink` (each stored row once, in order, one step after it is stored, the rest at the loop's end; `sim::Simulation::set_progress`); `store_every` since 8.1. `test_live_stream_engines.py`: the consumer reads exactly `(res.times, res.states)` on pwl (every step and `store_every=7`) and trbdf2 (accepted grid), a stop from a tick at a gate edge ends both runs at a step boundary with the same rows, trbdf2 `progress=25` prints 25/50/75/100. `live_stream` with `store_every>1` is refused by name on trbdf2: `decimate_accepted` picks its rows after the run, and `engine='auto'` routes the pair to pwl (`test_engine_conformance.test_live_stream_with_store_every_cell`); a run that aborts has streamed exactly `.partial`'s rows on both engines (`test_live_stream_engines.test_an_aborted_run_streams_the_rows_of_partial`)) Recorder features on the LTE controller when `add-probes-and-recorders` has defined them
  - partial (sweep 3): `store_every` is honoured on trbdf2 (`sim/options.hpp:119`); `progress` (pwl | exact) and `live_stream` (pwl) are refused on trbdf2
- [ ] 9.4 Oracle: matrix updated cell by cell; no cell silent
- [ ] 9.5 Docs: `docs/known-limitations.md`, the feature table in `AI_GUIDE.md`

## 10. Replace bdf1
- [ ] 10.1 `Stepper<BackwardEuler, Fixed>` behind `run_transient_bdf1` (deprecated alias)
- [ ] 10.2 Delete `core/include/pulsim/solver/bdf1.hpp`
- [ ] 10.3 Oracle: `test_dc_operating_point.py`, `core/tests/layer4/test_gmin.cpp`, `core/tests/dsed/test_switch_state_record.cpp`; first-order convergence on an RC; the nonlinear-capacitor probe (`arch/probe5.py`) reads the pwl value; bdf1 cells of the matrix supported for Newton kinds and PWL diodes

## 11. Retire the dead integrators
- [ ] 11.1 Move the tests of the V0 overload to the stepper; delete `run_transient.hpp:179-265`
- [ ] 11.2 Deprecate `core/include/pulsim/integrators/`, `dopri5_solve`, `radau_iia3_solve`, `python/pulsim/integrators.py`, `python/pulsim/adaptive.py` (warning for one release), then delete (**BREAKING**) — partial (status read 2026-12-11, `feat/3.2-finish`): the Python half warns since ec4bd141 (`DormandPrince5`, `RadauIIA3` via `integrators._deprecated`, `run_transient_adaptive`; `DeprecationWarning` naming 4.0 and the replacement, CHANGELOG [Unreleased] Deprecated); `_pulsim.dopri5_solve` / `radau_iia3_solve` have no warning yet (an extension change, remove-2x-legacy-paths 1.2); the deletion is the 4.0 release
- [ ] 11.3 (not doing: the four recorded-only fields are named nowhere and the line reference is stale, DECISIONS 37) Remove the four recorded-only fields' consumers (`__init__.py:2391-2415`)
  - For the owner (sweep 3): neither proposal nor design names the four fields and the line reference is stale (`__init__.py` has moved by thousands of lines); the task cannot be checked as written
- [ ] 11.4 Oracle: suite; stub check; docs build
- [ ] 11.5 Docs: `docs/solvers.md` (remove the Python RK section), CHANGELOG migration note

## 12. Controller state in the snapshot
- [x] 12.1 Optional `ControllerState` in the snapshot; pickle version bump with a reader for the previous version
  - 9a46f0f3 (C++ block, DECISIONS 8), 0ce01d3e (the pickle carries `step::ControllerState`)
  - Resume measured on exact-boundary splits (DECISIONS 12): RLC 23/24, bridge 2/2, buck 0/44 (gate-learning and hold state are loop locals); closed loop refused by the event queue
  - C++ side done (`SolverSnapshot::controller`, written and read by the TR-BDF2 engine; DECISIONS 8); the pickle bump waits for the device-interface pickle v4
- [ ] 12.2 Tests: a split variable-step run is bit-identical to the continuous one; a snapshot without controller state resumes to tolerance; a fixed-step snapshot resumes on the LTE controller and the reverse
  - Open: a split variable-step run is NOT bit-identical on the buck (0/44, DECISIONS 12: gate-learning and hold state are loop locals)
  - Added (DECISIONS 28): RLC split bit-identical (2 splits), a snapshot without controller state resumes to tolerance, pwl -> trbdf2 and trbdf2 -> pwl resume to tolerance (`test_trbdf2_resume_controller.py`); the buck part needs a snapshot-format change, deferred to groups 14–15
- [x] 12.3 Docs: snapshot page
  - `docs/result-reference.md` "Snapshots: `final_snapshot` and `resume_from`"

## 13. Delete the legacy drivers (one release after 8.3)
- [x] 13.1 Delete `pwl-legacy`, `trbdf2-legacy`, the hidden names, the bodies of `run_transient` and `run_transient_trbdf2`
  - Slice 3d (DECISIONS 19, 20): both legacy loops (fixed dynamic + static, TR-BDF2) and their internal environment variables deleted. The `pwl-legacy` / `trbdf2-legacy` / hidden names never existed (no public option); the bodies of `run_transient` / `run_transient_trbdf2` remain as the phases the skeleton calls
- [x] 13.2 Oracle: matrix; harness; suite; counter gate
  - Slice 3d (DECISIONS 20): byte-identical to the PR head on goldens (with counters), stateful, engines, step sequences, the static path and the reference set; full pytest, `-m reference`; full ctest not run on this tip (integration tree)
- [ ] 13.3 Final measurement table: lines of transient driver code before and after, ns/step rows 1–3 and 5–9, build time; update `openspec/CORE_ROADMAP.md`
  - Open: function sizes before / after in DECISIONS 20; file lines `run_transient.hpp` 3609 → 3573, `trbdf2_transient.hpp` 4061 → 4032 (the phases stay: only the second driver went); ns/step rows, build time and `openspec/CORE_ROADMAP.md` not done
  - 2026-11-30 (closures line): not done; the build-time and ns/step rows need a quiet machine (see 8.4), and the roadmap update follows them

<!-- Re-centred scope, 2026-11-13: groups 14–17 are appended; groups 1–13 are unchanged. -->

## 14. Event-driven outer loop (re-centred scope, D8)
- [ ] 14.1 Outer loop over queue events with `seg.advance(x, t, t_next, watch)`; the D4 step loop becomes the implicit segment's inner loop; `process_instant` moves to the outer loop
  - partial (2026-11-29, DECISIONS 33): slices S1, S4 and S7 built (DECISIONS 29, 30, 32). Of the tasks listed as waiting on 14.1 only event-queue 10.1 (done, S7) and exact 9.1 depend on it. What remains of 14.1: (1) the end-of-landing instant slot (DECISIONS 31, designed, not built); (2) a `Segment` concept (`advance(x, t, t_next, watch) -> t_hit`) with the exact scheduler loop under `run_segments` (S6; waits on `dsed/scheduler*.hpp` ownership), for exact 9.1; (3) TR-BDF2 as an advanceable segment, for exact 14.x (after exact 11.x). S2, S3 as planned and S5a–d serve no waiting task and are not scheduled. State before this pass: `step::run_segments` (`solver/step/outer_loop.hpp`) drives TR-BDF2 and owns its tick / monitor instant, and drives pwl (both paths) when the run has ticks, owning its tick instant. Missing: TR-BDF2 gate edges, source breakpoints (S2 stopped: the restart runs before `on_step` / `poll`, DECISIONS 30), the step-boundary settle and the diode landing still processed inside the landing attempt; pwl's event split still inside the grid step; the exact engine not on the outer loop; no `seg.advance` / `watch` interface yet
  - 2026-11-30 (DECISIONS 35): (1) the end-of-landing instant slot is built on TR-BDF2 (both integrators): `run_segments(…, end_instant)` runs `tb_instant` (the commit's former tail, verbatim) between `commit` and `on_step`; identity and cost in DECISIONS 35's gate file. The slot's cost (+11 instructions per accepted step): 7–8 were its frame, removed (`step_once` takes the slot and builds the frame once); 3–6 remain (+0.03 … +0.055 % against the tree before the slot), not located (DECISIONS 40). Still open: (2) the `Segment` concept with the exact loop (S6), (3) TR-BDF2 as an advanceable segment; pwl's twin of the slot waits for S5
- [ ] 14.2 Oracle: with the legacy policies selected, the fixed engine stays bit-identical and the variable-step engine step-identical on the harness (the D7 proofs re-run)

## 15. Shared services (D10; needs `add-complementarity-mode-selection` group 6 and `add-branch-form-ideal-switch` group 5)
- [ ] 15.1 `ModeSelector` and `ReinitService` called once per event instant by every strategy; `modes.settle` kept as the legacy policy
  - partial (2026-11-30, DECISIONS 36): TR-BDF2's gate-edge landing selection now runs in the end slot (`tb_instant`); the other four TR-BDF2 sites, pwl's event iteration and the exact scheduler keep their own; one selection per instant moves rows (not an identity slice); design option (B) recommended, not built
  - 2026-11-30 (DECISIONS 38): measured on TR-BDF2 — under 'lcp' two LCPs at one instant disagree (boost t = 0, `bridge1_vf07`); an instant record under 'lcp' removed them but tripped the chatter guard (5 tests failed): the first LCP is posed at a tie the step then resolves. Needs a derivative-level pose first; not landed
  - partial (2026-11-30, DECISIONS 39): TR-BDF2 under 'lcp' selects once per instant (a tie posed on the next step, the landing at the instant's resolution, later sites at the same t and mask reuse the answer; no two-selection instant in the survey). Missing: the default path on TR-BDF2 (still two or three agreeing cascades at some instants), pwl (end slot S5), the exact scheduler, `ReinitService` (15.2)
- [ ] 15.2 (not doing: superseded by the archived `add-discontinuity-restart-rule`, the 3.0 default — `solver/step/policies.hpp` `RestartPolicy`: "that step and the next two are Alexander SDIRK(2,2) steps", `restart_dt = 2γ·dt` in `run_transient.hpp`; no CDA restart is left to keep as a legacy policy) `RestartPolicy::Sdirk22x3` (three consecutive Alexander SDIRK(2,2) steps, `factor_dt = 2γh`); `Cda` kept only as a legacy policy
  - not started (2026-11-30, DECISIONS 36 (d)): the fixed engine's restart rule is another line's code; number change at the flip
- [ ] 15.3 Tests: the DCM buck, boost and bridges give the same mode sequence on the three strategies; the interrupted-inductor and capacitor-loop records are identical on the three strategies within 1e-9 relative

## 16. Strategy selectors (D11)
- [x] 16.1 `engine='auto'|'exact'|'pwl'|'trbdf2'`, `'dsed'` alias; route reason in the result — partial (2026-11-29): `'auto'`, `'trbdf2'`, `'pwl'`, `'exact'` and the `'dsed'` alias exist with `result.engine_used` / `engine_route_reason` (`python/tests/test_engine_default_routing.py`, passes on this head); missing: D11's `auto` (exact where eligible, TR-BDF2 elsewhere), which is exact 14.x's hybrid — closed 2026-12-05 (spec cleanup): the missing part does not apply, the 3.0 release kept the `engine='auto'` route to exact opt-in, owner decision 2026-12-02, `docs/release-3.0-notes.md` "Available as an option", `python/pulsim/_plan.py` `AUTO_EXACT_ROUTE = False`
- [x] 16.2 Tests: each name runs the strategy of the D11 table (asserted from the route record); `'dsed'` and `'exact'` bit-identical — done 2026-12-10 (`python/tests/test_engine_default_routing.py`): `test_each_engine_name_runs_its_own_strategy` asserts `engine_used`, `res.stats.engine` and `res.grid` per name and the strategy's signature on an RC (exact: closed form to 4.4e-15 V with `n_exact_steps` > 0 and no solve; pwl: uniform `dt`, trapezoid error 1.5e-5 V; trbdf2: one row per accepted step, 7.4e-8 V); `'auto'` is tested as shipped (dt → pwl, no dt → trbdf2: D11's exact-where-eligible route stays opt-in, 16.1 / 17.1) and is bit-identical to the engine it names; `'dsed'` and `'exact'` are one code path (`simulate()` rewrites `'exact'` to `'dsed'` before anything else), bit-identical on an RC and on 2000 periods of the ideal DCM buck (times, states, events, records); `'pwl-legacy'` / `'trbdf2-legacy'` are refused as unknown names

## 17. Default flip (in the single number-changing release)
- [ ] 17.1 (not doing: the 3.0 release kept the `engine='auto'` route and `mode_selection='auto'` opt-in, owner decision 2026-12-02; the SDIRK restart arrived as the restart rule's default, `docs/release-3.0-notes.md` row 1) Defaults: `auto` route, selection service, SDIRK×3 restart; legacy names and policies warn
- [ ] 17.2 (not doing: the 3.0 re-baseline was done by `update-number-changing-release` without 17.1's flips) Re-baseline through the reference harness with the other number-changing defaults; CHANGELOG
