## Why
Pulsim 3.0.0 shipped with defects and loose ends that were measured before the tag but not fixed:
refusals and spreads decided at round-off, a timing error of per-step `b_extra_fn` inputs inside
the restart rule, a large cost of gate-ramp sub-stepping, wrong diode states and garbage
common-mode rows in two coupled-winding circuits, release findings still parked as expected
failures, and docs numbers that were not re-read or not explained. They are spread over
`docs/known-limitations.md`, `docs/release-3.0-notes.md` ("Known limitations that ship"),
`CHANGELOG.md` [3.0.0], expected failures in `python/tests` and the maintainer's state log. This
change collects them in one place so the release change `update-number-changing-release` can be
archived, and targets a 3.0.x patch release.

## What Changes
- One task group per item (11 items), each with the symptom and its measured numbers, where it
  is documented or pinned today, and a checkable "done" statement. Where the cause is not known,
  the first task is a diagnosis with a stop rule; no cause is assumed.
- Items: (1) shooting on `trbdf2` refuses at its default closure on some round-off draws, and the
  design evaluator's period-run count misses refused attempts; (2) `trbdf2` at `rtol` <= 1e-7
  refuses a saturable inductor forced into series with a linear one on some draws; (3) the
  hysteretic-primary full bridge on the fixed engine: aborts (2.x option set) and a spread of
  the last sample (release defaults) across round-off draws; (4) a per-step `b_extra_fn` read
  half a step early inside the restart steps; (5) gate-ramp sub-stepping cost; (6) `trbdf2`
  without `dt` holds a forward converter's rectifier diode in the wrong state; (7) a floating
  subnet's common-mode voltage after instantaneous current cuts; (8) the parked `trbdf2`
  probe-solve pivot work; (9) the release findings still parked as expected failures;
  (10) docs figures not re-read under 3.0 and two unexplained re-read results; (11) the stale
  generated `FINDINGS.md` of the release change.
- Moved here from `update-number-changing-release`: task R2.5.B (its open findings) and task
  R2.5.F (F-X-3, the 500-state ladder) as group 9; the rest of that change's leftovers go to
  `remove-2x-legacy-paths`.
- No behaviour is changed by this proposal itself; each fix lands with its own tests and
  CHANGELOG entry under the rules of `/Users/lgili/pulsim_wt/AGENT_RULES.md`
  (a number that moves is listed with before / after and its oracle).

## Impact
- Affected specs: `python-bindings` (shooting closure), `design-optimization` (period-run count),
  `transient-timestep` (items 2–7), `engine-conformance` (parked release findings).
- Affected code (expected, to be confirmed by each diagnosis): `python/pulsim/_transient_shooting.py`,
  `python/pulsim/periodic_steady_state.py`, `python/pulsim/design.py`, `python/pulsim/harmonic.py`,
  `python/pulsim/periodic.py`, `core/include/pulsim/solver/trbdf2_transient.hpp`,
  `core/include/pulsim/solver/run_transient.hpp`, `core/include/pulsim/pwl/cache.hpp`,
  `core/include/pulsim/sparse/*`, `docs/known-limitations.md`, the tests named in `tasks.md`.
- Related: `update-number-changing-release` (source of groups 9–11), `remove-2x-legacy-paths`
  (the removals, next major release).
