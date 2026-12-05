## Why
Pulsim 3.0.0 flipped its number-changing defaults and kept the 2.x values reachable for one
release (`docs/migration-3.0.md`, "Keeping the 2.x behaviour for one release"), along with
deprecated entry points from 2.1 and 3.0. Each owning change lists its own removal as a task
"one release later". This change is the release checklist for the next major release that
removes them together, so that none is forgotten and none is removed before its warning has
shipped.

## What Changes
- **BREAKING** Remove the 2.x run-option values and the code paths they keep:
  `control_tick='label'`, `device_path='legacy'` with the hand stamps (device-interface
  DECISIONS 25), the per-engine `undriven=None` behaviour (`pulsim._plan.DEFAULT_UNDRIVEN = None`),
  and the `pulsim._plan.UNIFORM_ENGINE_RULES` switch with the branches it guards
  (from `update-number-changing-release` 3.4 and R3.1).
- Remove the harness's legacy profile: `benchmarks/goldens/pwl_legacy`, the `@legacy` reference
  columns of `benchmarks/tools/{reference_status,exact_scoreboard,next_defaults_rehearsal}.py`,
  `next_defaults.legacy()` and its `LEGACY*` tables (from R3.2).
- **BREAKING** Remove deprecated entry points: the four `CircuitBuilder.update_*` bindings and the
  subsystem proxy's string-prefix code (release change 5.4 / `add-immutable-circuit-ir` 11.1–11.2);
  `integrator='rk45'` / `'bdf2'` on the exact engine (`add-exact-propagator-strategy` 12.1);
  the legacy nonlinear-refresh path and `simulate(enable_nonlinear_refresh=...)`, the snapshot
  views and the legacy pickle reader (`add-unified-device-interface` 8.1, 8.3, 15.8).
- **BREAKING** Remove inputs and integrators that have no deprecation warning yet, after one is
  shipped in a 3.x minor: the event queue's legacy inputs `next_edge_fn`, `observer_period` and
  the callable-only driver parameters (`add-unified-event-queue` 9.1–9.3); bdf1 replaced by the
  stepper (`refactor-unified-transient-stepper` 10.1–10.3, R3.3); the dead integrators
  `core/include/pulsim/integrators/`, `dopri5_solve`, `radau_iia3_solve`,
  `python/pulsim/integrators.py`, `python/pulsim/adaptive.py` and `run_transient.hpp`'s V0
  overload (`refactor-unified-transient-stepper` 11.1, 11.2, 11.4, 11.5).
- Not removed: `form='conductance'` and `mode_selection=None` / `'legacy'` (the settle). R3.1 of
  the release change listed them, but the owner's decision of 2026-12-02 kept them as the 3.0
  defaults (`form='branch'` and `mode_selection='auto'` stayed opt-in), so they are not legacy
  values. Also kept as options, not 2.x leftovers: `discontinuity_restart=False`,
  `enable_substep_state_correction=False`, `split_snap`, `output_rtol=0`, `undriven='closed'`
  (task 1.1 confirms this list with the owner).
- The other changes' tasks are NOT moved here: this change references them, and each is ticked in
  its own change when its removal lands.

## Impact
- Affected specs: `python-bindings` (one ADDED requirement stating the removals). Two existing
  requirements name removed values and are rewritten in the PR that removes them (tasks 4.3, 6.3):
  `transient-timestep` "DSED BDF2 Bootstrap Is L-Stable" (scenario with `integrator='bdf2'`) and
  `engine-conformance` "Device-Kind Capability Table" / "Typed Unsupported Refusal" (the `bdf1`
  column) if bdf1 stops being an engine name.
- Affected code: `python/pulsim/__init__.py`, `python/pulsim/_plan.py`, `python/bindings.cpp`,
  `python/pulsim/_pulsim.pyi`, `core/include/pulsim/solver/{run_transient.hpp,bdf1.hpp}`,
  `core/include/pulsim/integrators/`, the nonlinear-refresh headers, `benchmarks/tools/`,
  `benchmarks/goldens/pwl_legacy`, `docs/migration-3.0.md`, CHANGELOG.
- Users: scripts that pass a removed value get an error naming the 3.0 replacement.
- Related changes: `update-number-changing-release` (3.4, 5.4, R3.1–R3.3 closed there and moved
  here), `add-unified-device-interface`, `add-immutable-circuit-ir`,
  `add-exact-propagator-strategy`, `add-unified-event-queue`, `refactor-unified-transient-stepper`.
