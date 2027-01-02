## Why
Pulsim 3.0.0 flipped its number-changing defaults and kept the 2.x values reachable for one
release (`docs/migration-3.0.md`, "Keeping the 2.x behaviour for one release"), along with
deprecated entry points from 2.1 and 3.0. Each owning change lists its own removal as a task
"one release later". This change is the release checklist for the next major release that
removes them together, so that none is forgotten and none is removed before its warning has
shipped.

## What Changes
- **BREAKING** Remove the 2.x run-option values and the code paths they keep:
  `control_tick='label'` and `device_path='legacy'` with the hand stamps (device-interface
  DECISIONS 25) (from `update-number-changing-release` 3.4 and R3.1).
- **BREAKING** `compute_dc_op`'s default `device_path='legacy'` becomes `'interface'` in the same
  release that removes `'legacy'` (decided 2026-12-11 by the maintainer under the owner's
  delegation). 3.2 does not warn on the default, since the warning would fire on every call; the
  migration page tells users to pass `device_path='interface'` to get 4.0's numbers now. On five
  circuits with Newton devices the two paths' operating points are bit-identical; in general they
  agree to the last bit (at most 1 ulp measured, task 2.1).
- Remove two private switches and the branches they guard, which no public keyword reaches
  (not breaking for a user of the public API): the per-engine undriven-switch behaviour,
  reachable today only by setting the private constant `pulsim._plan.DEFAULT_UNDRIVEN` (now
  `"refuse"`) to `None`; and the private `pulsim._plan.UNIFORM_ENGINE_RULES` (the migration guide
  says the uniform rules are "not reachable by any keyword") (from R3.1).
- Remove the harness's legacy profile: `benchmarks/goldens/pwl_legacy`, the `@legacy` reference
  columns of `benchmarks/tools/{reference_status,exact_scoreboard,next_defaults_rehearsal}.py`,
  `next_defaults.legacy()` and its `LEGACY*` tables (from R3.2).
- **BREAKING** Remove deprecated entry points: the four `CircuitBuilder.update_*` bindings and the
  subsystem proxy's string-prefix code (release change 5.4 / `add-immutable-circuit-ir` 11.1–11.2);
  `integrator='rk45'` / `'bdf2'` on the exact engine (`add-exact-propagator-strategy` 12.1);
  the legacy nonlinear-refresh path and `simulate(enable_nonlinear_refresh=...)`
  (`add-unified-device-interface` 8.1, 15.8); `simulate(max_newton_iterations=0)` as "the
  default" (its `DeprecationWarning` says "From the next release 0 is refused",
  `python/pulsim/__init__.py`).
- **BREAKING** Remove the snapshot views and the legacy pickle reader
  (`add-unified-device-interface` 8.3). The owner decided on 2026-11-30 (that change's
  DECISIONS 71) to remove them on the 3.0 release branch; that was not carried out, and 3.0.0
  ships them with no warning. So they get a `DeprecationWarning` in a 3.x minor first, and are
  removed in the next major after one warned release.
- **BREAKING** Remove inputs and integrators that have no deprecation warning yet, after one is
  shipped in a 3.x minor: the event queue's legacy inputs `next_edge_fn`, `observer_period` and
  the callable-only driver parameters (`add-unified-event-queue` 9.1–9.3); bdf1 replaced by the
  stepper (`refactor-unified-transient-stepper` 10.1–10.3, R3.3); the dead integrators
  `core/include/pulsim/integrators/`, `dopri5_solve`, `radau_iia3_solve`,
  `python/pulsim/integrators.py`, `python/pulsim/adaptive.py` and `run_transient.hpp`'s V0
  overload (`refactor-unified-transient-stepper` 11.1, 11.2, 11.4, 11.5).
- **BREAKING** Remove names that already warn but whose warning set no removal date (task 1.3,
  decided 2026-12-10: removed when a kernel-side replacement covers everything they do):
  `run_harmonic_balance` and `run_periodic_shooting` (after `update-3.0-follow-ups` group 1 is
  closed), `make_thyristor_switch_fn` and `BlockChain.add_thyristor` (`add_thyristor`), and the
  DC, BLDC and induction-motor observers (replaced by `add_dc_machine`, `add_bldc_mna`,
  `add_induction_machine_mna`; the motor-observer outcome confirmed by the owner on 2026-12-11). Kept, with the reason in task 1.3: the PMSM observer (no initial
  stator current on `add_pmsm_mna`), and the Python-callable adapters of `add_c_block(fn=...)`
  and the control helpers (a feature with a speed caveat, not a legacy path).
- **BREAKING** Flip the `add_igbt` default to `reverse_blocking=True` (`add-pwl-igbt-and-thyristor`
  8.1; decided 2026-12-10: it does not flip in a 3.x minor, and the 3.x `FutureWarning` names
  4.0).
- Not removed: `form='conductance'` and `mode_selection=None` / `'legacy'` (the settle). R3.1 of
  the release change listed them, but the owner's decision of 2026-12-02 kept them as the 3.0
  defaults (`form='branch'` and `mode_selection='auto'` stayed opt-in), so they are not legacy
  values. Also kept as options, not 2.x leftovers: `discontinuity_restart=False`,
  `enable_substep_state_correction=False`, `split_snap`, `output_rtol=0`, `undriven='closed'`
  (task 1.1 confirms this list with the owner).
- The other changes' tasks are NOT moved here: this change references them, and each is ticked in
  its own change when its removal lands.

## Impact
- Affected specs: `python-bindings` (one ADDED requirement stating the removals and how each
  removed name fails). Existing requirements that name removed values are rewritten in the PR
  that removes them (tasks 4.3, 4.5, 6.3): `transient-timestep` "DSED BDF2 Bootstrap Is
  L-Stable" (scenario with `integrator='bdf2'`) and "Kernel-Owned Nonlinear Refresh" (two
  scenarios with `enable_nonlinear_refresh`), and, if bdf1 stops being an engine name,
  `engine-conformance` "Device-Kind Capability Table", "Typed Unsupported Refusal" and "No
  Silent Device Cell" (they name `bdf1`).
- Affected code: `python/pulsim/__init__.py`, `python/pulsim/_plan.py`, `python/bindings.cpp`,
  `python/pulsim/_pulsim.pyi`, `core/include/pulsim/solver/{run_transient.hpp,bdf1.hpp}`,
  `core/include/pulsim/integrators/`, the nonlinear-refresh headers, `benchmarks/tools/`,
  `benchmarks/goldens/pwl_legacy`, `docs/migration-3.0.md`, CHANGELOG.
- Users: a script that passes a removed option value gets `OptionsError` naming the value and
  its replacement; a removed keyword, method or module fails as the ADDED requirement states,
  with the replacement named in the CHANGELOG and the migration note.
- Related changes: `update-number-changing-release` (3.4, 5.4, R3.1–R3.3 closed there and moved
  here), `add-unified-device-interface`, `add-immutable-circuit-ir`,
  `add-exact-propagator-strategy`, `add-unified-event-queue`, `refactor-unified-transient-stepper`.
