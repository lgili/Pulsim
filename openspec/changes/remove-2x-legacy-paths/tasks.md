This change is a release checklist. Where a task names another change's task, the work and its
tick live in that change; the task here is ticked when that one is.

## 1. Before the major release
- [ ] 1.1 Owner confirms the list: the removals below, and the options kept (`form='conductance'`,
  `mode_selection=None` / `'legacy'`, `discontinuity_restart=False`,
  `enable_substep_state_correction=False`, `split_snap`, `output_rtol=0`, `undriven='closed'`);
  `docs/migration-3.0.md` says every keyword of its `LEGACY_2X` set is "kept for one release",
  so its sentence is corrected to the confirmed list
- [ ] 1.2 In a 3.x minor release, a `DeprecationWarning` naming the replacement for every item
  below that has none today: `control_tick='label'`, `device_path='legacy'`, `next_edge_fn`,
  `observer_period` and the callable-only driver parameters, `run_transient_bdf1`, the dead
  integrators (`refactor-unified-transient-stepper` 11.2's warning). Warned already:
  `update_*` (2.1), `enable_nonlinear_refresh` (2.1), `integrator='rk45'` / `'bdf2'` on the
  exact engine (3.0.0)

## 2. 2.x run-option values (from `update-number-changing-release` 3.4 and R3.1)
- [ ] 2.1 `device_path='legacy'` and the hand stamps (`add-unified-device-interface` 15.8 and 8.1:
  `NonlinearRefreshFn`, `nl_refresh`, `enable_nonlinear_refresh`, `has_nonlinear_devices()`,
  `nonlinear_refresh_device.hpp`, `models/device_model.hpp`; list in its DECISIONS 25), with the
  `static_assert` of its 15.8
- [ ] 2.2 `control_tick='label'` and the label-tick branches
- [ ] 2.3 The per-engine `undriven=None` behaviour (`pulsim._plan.DEFAULT_UNDRIVEN = None`); the
  policies `'refuse'` / `'open'` / `'closed'` stay
- [ ] 2.4 The `pulsim._plan.UNIFORM_ENGINE_RULES` switch and the per-engine branches it guards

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
- [ ] 4.4 The snapshot views and the legacy pickle reader (`add-unified-device-interface` 8.3)

## 5. Legacy inputs of the event queue
- [ ] 5.1 `next_edge_fn`, `observer_period`, the callable-only driver parameters and their
  adapters (`add-unified-event-queue` 9.1, oracle 9.2, docs 9.3)

## 6. bdf1 and the dead integrators (from R3.3)
- [ ] 6.1 bdf1 replaced by the stepper (`refactor-unified-transient-stepper` 10.1–10.3)
- [ ] 6.2 The dead integrators and the V0 overload (`refactor-unified-transient-stepper` 11.1,
  11.2, 11.4, 11.5)
- [ ] 6.3 If `bdf1` stops being an engine name: rewrite `engine-conformance`
  "Device-Kind Capability Table" and "Typed Unsupported Refusal" (they name the `bdf1` column)

## 7. Release
- [ ] 7.1 CHANGELOG: one **BREAKING** entry per removal with its replacement; `docs/migration-3.0.md`
  "Keeping the 2.x behaviour" section replaced by a removal note; stubs regenerated
- [ ] 7.2 Each removed value refused by name (test per value); full gates of
  `/Users/lgili/pulsim_wt/AGENT_RULES.md`; `DO_NOT_TRACK=1 openspec validate --all --strict`
