This change is a release checklist. Where a task names another change's task, the work and its
tick live in that change; the task here is ticked when that one is.

## 1. Before the major release
- [x] 1.1 Owner confirms the list: the removals below, and the options kept (`form='conductance'`,
  `mode_selection=None` / `'legacy'`, `discontinuity_restart=False`,
  `enable_substep_state_correction=False`, `split_snap`, `output_rtol=0`, `undriven='closed'`);
  `docs/migration-3.0.md` says every keyword of its `LEGACY_2X` set is "kept for one release",
  so its sentence is corrected to the confirmed list
  - Confirmed as written (decided 2026-12-10 by the maintainer under the owner's delegation of 2026-12-10): the removals below and the options kept (`form='conductance'`, `mode_selection=None` / `'legacy'`, `discontinuity_restart=False`, `enable_substep_state_correction=False`, `split_snap`, `output_rtol=0`, `undriven='closed'`). The `docs/migration-3.0.md` sentence is corrected to this list in the same commit
- [x] 1.2 In a 3.x minor release, a `DeprecationWarning` naming the replacement for every item
  below that has none today: `control_tick='label'`, `device_path='legacy'`, `next_edge_fn`,
  `observer_period` and the callable-only driver parameters, `run_transient_bdf1`, the dead
  integrators (`refactor-unified-transient-stepper` 11.2's warning), the snapshot views and the
  legacy pickle reader (`add-unified-device-interface` 8.3; DECISIONS 71 there planned their
  removal on the 3.0 release branch, which did not happen, so they are warned for one release
  first); and a line for each in the CHANGELOG of that minor. Warned already: `update_*` (2.1),
  `enable_nonlinear_refresh` (2.1), `integrator='rk45'` / `'bdf2'` on the exact engine (3.0.0),
  `max_newton_iterations=0` ("From the next release 0 is refused")
  - List checked complete after the 1.3 decisions (decided 2026-12-10 by the maintainer under the owner's delegation of 2026-12-10): every name 1.3 removes already warns (`run_harmonic_balance`, `run_periodic_shooting`, `make_thyristor_switch_fn`, `BlockChain.add_thyristor`, the DC, BLDC and induction-motor observers: `DeprecationWarning`), and so does the `add_igbt` default flip of 9.1 (`FutureWarning` naming 4.0), so none of them is added to the list above
  - 2026-12-10 (3.2, branch `feat/3.2-finish`): every Python-reachable item now warns, checked by running it (`python/tests/test_deprecations_for_4_0.py`, one row per item: the category, "4.0" and the replacement in the text, the caller's file as the warning's file; one row per kept name: no warning announcing a removal). New warnings: `device_path='legacy'`, `control_tick='label'` (`simulate()`, parsed off the common path: the overhead ratchet's counts are unchanged, pwl 2852 / trbdf2 3694 / exact 3722), `DormandPrince5`, `RadauIIA3`, `run_transient_adaptive`. Reworded to say 4.0: `enable_nonlinear_refresh`, `max_newton_iterations=0`, `integrator='rk45'` / `'bdf2'` on the exact engine, the four `update_*`, `run_harmonic_balance`, `run_periodic_shooting`, `make_thyristor_switch_fn`, the DC / BLDC / induction-motor observers (the PMSM observer's text is unchanged). No warning needed (private, no public keyword): `pulsim._plan.DEFAULT_UNDRIVEN = None`, `UNIFORM_ENGINE_RULES`, the harness's legacy profile (it now silences the two new warnings it triggers), the subsystem proxy's string-prefix code (internal); no Python surface at all: `next_edge_fn` (derived inside the binding from `switch_fn.next_edge_after`) and `run_transient.hpp`'s V0 overload (C++ only); the callable-only `SwitchScheduleFn` driver parameters cannot warn before the queue replacement exists (`simulate()` itself passes them). Not warned, for group 2.1: `compute_dc_op(device_path=...)` defaults to `'legacy'` (`python/pulsim/dc_strategy.py`); removing the value needs that default flipped first, which changes numbers. Still open, so 1.2 stays open — C++, unbuilt: `BlockChain.add_thyristor`'s text now says 4.0 and `add_igbt`'s `FutureWarning` names 4.0 (both in `python/bindings.cpp`, need the rebuilt extension); C++, not written (each a `PyErr_WarnEx(PyExc_DeprecationWarning, ...)` in `python/bindings.cpp`): `run_transient_bdf1`, `dopri5_solve`, `radau_iia3_solve`, `run_transient_trbdf2(observer_period > 0)`, the six `SolverSnapshot` views (getter and setter; first migrate their internal readers `steady_state.py`, `sampled_ac.py`, `_dsed_dispatch.py`), and the Pulsim 2.0 (untagged) branch of `SolverSnapshot.__setstate__`. CHANGELOG [Unreleased] Deprecated and `docs/migration-3.0.md` "Removed in 4.0" list all of them
  - 2026-12-11 (3.2, `feat/3.2-finish`): the internal readers of the snapshot views are migrated, so the views' warning can be added without firing from pulsim's own code. `python/pulsim/steady_state.py` (`_linear_history`, `_stateful_devices`, `_snapshot_like`) and `python/pulsim/sampled_ac.py` read the linear companion block of `dev_state` by its layout and build probe snapshots through the version-5 pickle state with the base's `dev_layout` / `layout_signature` (no setter exists for the layout); `_dsed_dispatch.py` already read `dev_layout` only. Results bit for bit the same (sha256 of times + states and of each analysis's output before / after: shooting on `pwl` and `trbdf2`, `frequency_response` on a buck and a boost, a dsed run + resume, a pickle round trip on `pwl` and `trbdf2`). The views are read now only for a 2.0 payload passed as `steady_state(start_from=...)`, silenced there behind a new Python `DeprecationWarning` at the caller. Checked by running the whole suite with the six views wrapped in a warning that is an error outside the tests marked `deprecated_surface` (pytest marker in `pyproject.toml`: the tests that use the views or the 2.0 pickle on purpose; delete them with 4.4); no package, example or benchmark file reads them (grep). Left for C++ (`python/bindings.cpp`, each a `PyErr_WarnEx(PyExc_DeprecationWarning, ...)` naming 4.0 and `dev_state` / `dev_layout`): the getters and setters of `history` (line 5108), `saturable_history` (5117), `coss_history` (5126), `lauritzen_history` (5135), `igbt_tail_history` (5144), `pmsm_history` (5153); the Pulsim 2.0 untagged branch of `SolverSnapshot.__setstate__` (5478, 10 to 12 fields; the tagged versions' field-11 legacy payload, 5439, is written by 3.x itself for a written view and goes with the views); and `diode_on` (5077, "Deprecated name of `mask`", not in 1.2's list: decide with the views). The test rows `SolverSnapshot.history (view)` and `SolverSnapshot 2.0 pickle` of `test_deprecations_for_4_0.py` stay xfail until then
  - 2026-12-11 (3.2, `fix/loop-charges-all-engines`): the C++ items warn (`python/bindings.cpp`, `warn_removed_in_4_0`: `PyErr_WarnEx(DeprecationWarning, ..., 1)`, rethrown as the exception when it returns -1): `run_transient_bdf1`, `dopri5_solve`, `radau_iia3_solve`, `run_transient_trbdf2(observer_period > 0)`, the six views' getters and setters, and the 2.0 untagged branch of `SolverSnapshot.__setstate__` (after its field-count check). Once per Python call; `add_igbt`'s `FutureWarning` moved to stacklevel 2 (pulsim.CircuitBuilder calls every `add_*` through `_circuit_ir`'s wrapper; at 1 it named that file). steady_state's 2.0 `start_from` branch reads and writes the views through the private `_legacy_view` / `_set_legacy_view`, which do not warn (its one warning stays its own, once per call site). The conftest fails a test where one of these warnings is attributed to a pulsim module; the views' conftest trap now re-issues the view's warning at the caller's line. `diode_on` decided: not on the 4.0 list, stays silent (migration table says so). Every row of `test_deprecations_for_4_0.py` passes, the C++ rows also in a subprocess under `-W error::DeprecationWarning`. `run_bdf1_vs_trap.py` is on the examples guard's allow-list (demonstrating bdf1 is its point).
- [x] 1.3 Decide, for each name that already warns but sets no removal date, whether this change
  removes it or leaves it (owner; the tree does not say): `run_harmonic_balance`
  (`python/pulsim/harmonic.py`) and `run_periodic_shooting` (`python/pulsim/periodic.py`), both
  delegating to `periodic_steady_state` and both still cured by `update-3.0-follow-ups` group 1;
  the motor observers (`python/pulsim/motors.py`: "The observer is kept until a later release";
  `add_dc_motor` / `make_dc_motor_observer`, CHANGELOG [2.1.0]); `make_thyristor_switch_fn`
  (`python/pulsim/switchgear.py`) and `BlockChain.add_thyristor` (`python/bindings.cpp`); the
  Python-callable adapters of `add_c_block(fn=...)` (`python/pulsim/c_block.py`) and the control
  helpers (`python/pulsim/control.py`, `_closure_warning`). Each one removed gets a group below
  and a line in the ADDED requirement; each one left gets its reason recorded here
  - decided 2026-12-10 by the maintainer under the owner's delegation of 2026-12-10, by one rule: a name is removed in 4.0 when a kernel-side replacement covers everything it does; otherwise it stays and the reason is recorded here. Removed (group 8 and the ADDED requirement): `run_harmonic_balance` and `run_periodic_shooting` (8.1), on condition that `update-3.0-follow-ups` group 1 is closed first (its four tasks are ticked as of 2026-12-10); `make_thyristor_switch_fn` and `BlockChain.add_thyristor` (8.2): `CircuitBuilder.add_thyristor` covers latching (it stays on after the gate pulse while i > I_H) and the holding current `I_H`, checked 2026-12-10 by `test_igbt_thyristor.py::test_latch_outlives_the_gate_pulse` and `::test_holding_current` on `pwl` and `trbdf2`; the helper's unused `v_breakover` ("reserved") has no counterpart to lose; the DC motor (`add_dc_motor`, `make_dc_motor_observer`; replaced by `add_dc_machine`, with `i0`, `omega0`), the BLDC (`add_bldc`, `make_bldc_observer`; `add_bldc_mna`) and the induction motor (`add_induction_motor`, `make_induction_motor_observer`; `add_induction_machine_mna`, with `omega0`) observers (8.3); a Python `T_load_fn(t, omega)` load becomes an element on the machine's `omega_node`. Kept: the PMSM observer (`add_pmsm`, `make_pmsm_observer`), because `add_pmsm_mna` has no initial stator current (`add_pmsm`'s `i_d_init` / `i_q_init`); the Python-callable adapters of `add_c_block(fn=...)` and the control helpers (`_closure_warning`), a feature with a speed caveat, not a legacy path; their warnings are unchanged
  - Motor observers, owner's decision of 2026-12-11 (the 2026-12-10 record above was the maintainer applying its own rule; the owner had said "case by case" and now confirms the outcome as the owner's decision): the DC, BLDC and induction-motor observers are removed in 4.0; the PMSM observer is kept, because its device `add_pmsm_mna` has no initial stator current

## 2. 2.x run-option values (from `update-number-changing-release` 3.4 and R3.1)
- [ ] 2.1 `device_path='legacy'` and the hand stamps (`add-unified-device-interface` 15.8 and 8.1:
  `NonlinearRefreshFn`, `nl_refresh`, `enable_nonlinear_refresh`, `has_nonlinear_devices()`,
  `nonlinear_refresh_device.hpp`, `models/device_model.hpp`; list in its DECISIONS 25), with the
  `static_assert` of its 15.8
  - `compute_dc_op(device_path=...)` (`python/pulsim/dc_strategy.py`), decided 2026-12-11 by the maintainer under the owner's delegation: its default `'legacy'` flips to `'interface'` in 4.0, in the same release that removes the value `'legacy'`. 3.2 does not warn on the default (it would fire on every call); `docs/migration-3.0.md` "Removed in 4.0" tells users to pass `device_path='interface'` now to get 4.0's numbers. Cost of the flip: measured 2026-12-11 on five circuits with Newton devices (two Shockley diodes behind 1 kΩ / 2 kΩ; a Level-1 MOSFET common-source stage; an LDO of an ideal op-amp and a Level-1 MOSFET; a Level-1 IGBT on a 10 Ω load; a power MOSFET with a Lauritzen diode), the two paths' operating points are bit-identical (largest |Δx| 0). Not general (review 2026-12-11a, `review_2026-12-11a/dcop_check3.py`): five Newton devices sharing one node, 40 random value sets × 16 bias points: 294 of 640 operating points differ, by at most 2.2e-16 V. The paths agree to the last bit (at most 1 ulp measured). `strategy='settle'` now refuses an explicit `device_path` (`test_dc_operating_point.py::test_settle_refuses_what_it_cannot_honour`)
- [ ] 2.2 `control_tick='label'` and the label-tick branches
- [ ] 2.3 Not breaking (private): the per-engine undriven-switch branches, reached only when the
  private constant `pulsim._plan.DEFAULT_UNDRIVEN` is set to `None`; the constant stays, the
  `None` case goes. The policies `'refuse'` / `'open'` / `'closed'` stay
- [ ] 2.4 Not breaking (private): the `pulsim._plan.UNIFORM_ENGINE_RULES` switch and the
  per-engine branches it guards

## 3. The harness's legacy profile (from R3.2)
- [ ] 3.1 Delete `benchmarks/goldens/pwl_legacy` and its readers
- [ ] 3.2 Remove the `@legacy` columns of `reference_status.py`, `exact_scoreboard.py`,
  `next_defaults_rehearsal.py` and their regenerated reports (`REFERENCE_STATUS.md`,
  `EXACT_SCOREBOARD.md`, `NEXT_DEFAULTS_REHEARSAL.md`) without changing any other cell
- [ ] 3.3 Remove `next_defaults.legacy()`, `LEGACY`, `LEGACY_BUILDER`, `LEGACY_YAML`,
  `LEGACY_SPLIT_SNAP`, `LEGACY_PLAN` and the tests that run under `legacy()` (each test either
  states the kept explicit options or goes)

## 4. Deprecated entry points
- [ ] 4.1 The four `update_*` bindings and the subsystem proxy's string-prefix code
  (`add-immutable-circuit-ir` 11.1, oracle 11.2; was release change 5.4)
- [ ] 4.2 `integrator='rk45'` / `'bdf2'` on the exact engine (`add-exact-propagator-strategy` 12.1).
  CHANGELOG [3.0.0] says `'rk45'` is still the way to select the event-driven integrator on a
  diode-free circuit (a `Monitor` there needs it): that path needs a replacement first
- [ ] 4.3 Rewrite `transient-timestep` "DSED BDF2 Bootstrap Is L-Stable" in the same PR: its
  scenario "Explicit BDF2 on the fast RC mode" calls `integrator='bdf2'` (keep the bootstrap
  requirement if the BDF2 fallback of `integrator='auto'` stays)
- [ ] 4.4 The snapshot views and the legacy pickle reader (`add-unified-device-interface` 8.3),
  only after the warning of 1.2 has shipped in a 3.x minor
- [ ] 4.5 `simulate(enable_nonlinear_refresh=...)` (with 2.1): rewrite `transient-timestep`
  "Kernel-Owned Nonlinear Refresh" in the same PR (`openspec/specs/transient-timestep/spec.md`,
  the requirement at line 210; scenarios "Disabling the refresh is refused" and "A circuit
  without Newton devices is unchanged", lines 230–239, pass `enable_nonlinear_refresh`): the
  refusal of a disabled refresh and the bit-identity of a linear circuit are restated without
  the keyword, and a scenario says how a passed `enable_nonlinear_refresh` fails
- [ ] 4.6 `simulate(max_newton_iterations=0)`: refused with `OptionsError` naming `None` as the
  default (the 3.0 warning in `python/pulsim/__init__.py`, `_zero_newton_iterations_is_none`,
  says "From the next release 0 is refused"); `SolverOptions(max_newton_iterations=0)` the same

## 5. Legacy inputs of the event queue
- [ ] 5.1 `next_edge_fn`, `observer_period`, the callable-only driver parameters and their
  adapters (`add-unified-event-queue` 9.1, oracle 9.2, docs 9.3), only after the warning of 1.2
  has shipped

## 6. bdf1 and the dead integrators (from R3.3)
- [ ] 6.1 bdf1 replaced by the stepper (`refactor-unified-transient-stepper` 10.1–10.3)
- [ ] 6.2 The dead integrators and the V0 overload (`refactor-unified-transient-stepper` 11.1,
  11.2, 11.4, 11.5)
- [ ] 6.3 If `bdf1` stops being an engine name: rewrite `engine-conformance`
  "Device-Kind Capability Table", "Typed Unsupported Refusal" (its scenario at line 54 runs
  `run_transient_bdf1`) and "No Silent Device Cell" (its scenario at line 87 runs the circuit
  "on `dsed` or `bdf1`") in `openspec/specs/engine-conformance/spec.md`

## 7. Release
- [ ] 7.1 CHANGELOG: one **BREAKING** entry per removal with its replacement; `docs/migration-3.0.md`
  "Keeping the 2.x behaviour" section replaced by a removal note; stubs regenerated
- [ ] 7.2 Each removed name fails as the ADDED requirement states (one test per value, keyword,
  method and module); full gates of `/Users/lgili/pulsim_wt/AGENT_RULES.md`;
  `DO_NOT_TRACK=1 openspec validate --all --strict`

## 8. Names that warned with no removal date (task 1.3, decided 2026-12-10)
- [ ] 8.1 `run_harmonic_balance` (`python/pulsim/harmonic.py`) and `run_periodic_shooting`
  (`python/pulsim/periodic.py`; the module goes if nothing else is in it): only after
  `update-3.0-follow-ups` group 1 is closed (the cure both delegate to); replacement
  `periodic_steady_state`
- [ ] 8.2 `make_thyristor_switch_fn` (`python/pulsim/switchgear.py`) and `BlockChain.add_thyristor`
  (`python/bindings.cpp`); replacement `CircuitBuilder.add_thyristor`
- [ ] 8.3 The DC, BLDC and induction-motor observers (`python/pulsim/motors.py`: `add_dc_motor`,
  `make_dc_motor_observer`, `add_bldc`, `make_bldc_observer`, `add_induction_motor`,
  `make_induction_motor_observer`); replacements `add_dc_machine`, `add_bldc_mna`,
  `add_induction_machine_mna`. The PMSM observer stays (1.3)

## 9. Default flips (decided 2026-12-10)
- [ ] 9.1 `add_igbt` without `reverse_blocking` builds the reverse-blocking IGBT (`True`), with no
  warning (`add-pwl-igbt-and-thyristor` 8.1; until 4.0 the bidirectional switch with the
  `FutureWarning` that names 4.0); update helpers and examples that relied on reverse conduction
