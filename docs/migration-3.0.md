# Migration guide: 2.x to 3.0 (draft)

Pulsim 3.0 changes ten defaults at once and carries a few breaking API
changes. This page says, for each one, how to tell whether your project is
affected, the smallest edit, and how to keep the 2.x behaviour for one
release. What changed and why is in the [release notes](release-3.0-notes.md).

## Keeping the 2.x behaviour for one release

Every flipped default has an explicit keyword that restores it. The legacy
values ask for nothing (`False`, `0`, `'legacy'`), so no engine refuses them;
the per-engine sets below are the ones the test harness uses. The only real
difference is `undriven`: the fixed-step and exact engines ran undriven
switches closed in 2.x, while `trbdf2` already refused them.

```python
import pulsim as p

LEGACY_2X = {
    "pwl":    dict(discontinuity_restart=False, enable_substep_state_correction=False,
                   mode_selection="legacy", control_tick="label",
                   device_path="legacy", undriven="closed"),
    "trbdf2": dict(mode_selection="legacy", control_tick="label",
                   device_path="legacy", undriven="refuse"),
    "exact":  dict(mode_selection="legacy", control_tick="label",
                   output_rtol=0, undriven="closed"),
}

# engine='auto' changed too: name the engine 2.x would have picked
# (pwl with a dt, trbdf2 without).
res = p.simulate(b, t_end, dt, engine="pwl", **LEGACY_2X["pwl"])
res = p.simulate(b, t_end, engine="trbdf2", **LEGACY_2X["trbdf2"])

# The device model is a build-time choice, not a simulate() keyword:
b.add_switch("S1", "a", "b", g_on=1e3, g_off=1e-9, form="conductance")
b.add_diode("D1", "a", "k", g_on=1e3, g_off=1e-9, form="conductance")
lc = p.load_yaml_file("circuit.yaml", switch_form="conductance")
```
<!-- src: benchmarks/tools/next_defaults.py LEGACY, LEGACY_BUILDER, LEGACY_YAML, legacy_route -->

If you turn the event split on yourself in legacy mode
(`enable_substep_state_correction=True`), add `split_snap=0.01` for 2.1's
snap band.

Not reachable by any keyword: the uniform engine rules (refusal order and
messages only; no number depends on them), the bug fixes listed in the release
notes, and the breaking API changes below. The legacy keywords are kept for
one release.

### About `next_defaults.legacy()`

The source tree has a context manager `legacy()` in
`benchmarks/tools/next_defaults.py`. It is the test harness's legacy profile,
not a library feature:

- It is **not installed** with the `pulsim` package (the wheel ships
  `python/pulsim` only), so it exists only in a source checkout.
- Inside `with legacy():` it replaces `pulsim.simulate`,
  `CircuitBuilder.add_switch` / `add_diode` and `pulsim.load_yaml_file` /
  `load_yaml_string` with wrappers that add the keywords above where the call
  did not set them (a `solver=` bundle's set fields count as set); it routes
  `engine='auto'` to `pwl` with a `dt` and `trbdf2` without; it adds
  `split_snap=0.01` to a `pwl` call that turns the split on; and it sets the
  private `pulsim._plan.UNIFORM_ENGINE_RULES` to `False`. Everything is put
  back on exit.
- It does **not** reach: a `simulate` imported by name before the `with`
  (`from pulsim import simulate`), the kernel object (`pulsim.Simulation`,
  `pulsim.RunOptions`), the MOSFET / IGBT helpers and Shockley diodes (their
  `form` did not change), the breaking API changes below, or the bug fixes.
- It patches module attributes, so it is not safe with threads that call
  `simulate` at the same time, and it does not reach the worker processes of
  `sweep` / `monte_carlo` with `backend="process"`.

For a project, prefer the explicit keywords above: they are the supported way,
and a reader of the call sees them.

## Default by default: how to tell and what to change

### Fixed-step restart rule and event split (`pwl`)

- **Affected if** a run lands on `pwl` (`engine='pwl'`, or `engine='auto'`
  with a `dt`) and does not set `discontinuity_restart`. Grep:
  `simulate(.*dt=`, `engine=["']pwl`.
- **What you see:** different numbers near switching edges and diode
  commutations, `result.reinit_records` entries for instantaneous current
  cuts, and possibly an `impulse_energy` warning
  (`result.diagnostics["messages"]`). Runs take more instructions per step
  (release notes, Cost).
- **Edit:** none needed if the new numbers are accepted; check them against
  an independent run (`engine='trbdf2'` at a tight `rtol`) where they matter. A circuit with `mmc_arms` keeps the
  rule off and says so in its route reasons.
- **Keep 2.x:** `discontinuity_restart=False` (turns the split off too), or
  only `enable_substep_state_correction=False`.

### `split_snap` (fixed engine with the split)

- **Affected if** you relied on 2.1's split moving an edge by up to `dt/100`.
- **Keep 2.x:** `split_snap=0.01`. Passing `split_snap` with the split off is
  an `OptionsError`; `trbdf2` and the exact engine refuse it.

### `mode_selection='auto'`

- **Affected if** the circuit has PWL diodes and runs on `pwl` or the exact
  engine (`'auto'` resolves to the settle on `trbdf2` for now). Read
  `result.diagnostics['mode_selection_auto']` for what `'auto'` resolved to
  and why; counters in `result.diagnostics['mode_selection']`.
- **What you see:** event counts can differ where a diode carries only leakage;
  on floating bridges, short "gauge pin" masks disappear.
- **Keep 2.x:** `mode_selection='legacy'` (the settle).

### `device_path='interface'` (`pwl`, `trbdf2`)

- **Affected:** every `pwl` / `trbdf2` run. None of the failing tests of the
  release branch's full pytest run was traced to it.
- **Keep 2.x:** `device_path='legacy'` (the exact engine stamps its own way and
  refuses only `'interface'`).

### `control_tick='state'`

- **Affected if** a `pwl` run has a control graph: `closed_loops=`,
  `step_observer=`, `controller_period=`, a `MixedDomainBlockChain`, or
  helpers such as `bind_pi_to_switch`. Grep those names.
- **What you see:** each tick samples `x(kT)` and holds from `kT`; under
  `'label'` every tick after tick 0 ran one solver step early. Closed-loop
  waveforms on `pwl` shift by up to one step. `trbdf2` is unaffected.
- **Keep 2.x:** `control_tick='label'`.

### Exact engine output rule (`output_rtol=1e-5`)

- **Affected if** a run lands on the exact engine (`engine='exact'` /
  `'dsed'`, or `engine='auto'` without `dt`, see below) without `dt`,
  `dt_out`, `store_every` or sensitivities, and not on `integrator='bdf2'`.
  Recorders do not turn the rule off.
- **What you see:** a different `len(res.times)` (fewer rows on slow
  circuits, many more on fast ones), samples at every event, and the run's
  cost following the row count.
- **Edit:** to choose the rows yourself, pass `dt_out=` (an output grid; the
  rule is then not applied).
- **Keep 2.x:** `output_rtol=0`.

### Undriven switches refused (`undriven='refuse'`)

- **Affected if** a circuit has controlled switches and the run gives no
  `switch_fn` and no closed loop that drives them. You will see
  `UnsupportedError` (`feature='switch_fn'`) with the message
  `simulate(undriven='refuse'): N controlled switch(es) have no driver: ...`.
- **Edit:** drive them (`switch_fn=`, for example `make_pwm_switch_fn`, or
  `closed_loops=`), or state the intent: `undriven='closed'` or
  `undriven='open'`.
- **Keep 2.x:** `undriven='closed'` on `pwl` / exact (without the old
  warning); `trbdf2` already refused.

### `engine='auto'` without `dt`

- **Affected if** you call `simulate()` without `engine` and without `dt`.
  Check `result.engine_used`: `'dsed'` means the exact engine ran; when it
  refused, the run fell back to `trbdf2` and the refusal is the first reason
  in `result.engine_route_reason` (reasons joined by `; `).
- **Keep 2.x:** `engine='trbdf2'`.

### Branch-form switches and diodes

- **Affected if** the circuit uses `add_switch` / `add_diode` without `form=`,
  or a YAML `switch` / `diode` without `form:`. Grep: `add_switch(`,
  `add_diode(`, `type: switch`, `type: diode`.
- **What you see:** the device is a branch with its own current unknown.
  Existing parameters still work: a given `g_on` becomes `R_on = 1/g_on`;
  `R_on` and `g_off` default to 0. Readings at leakage level and the matrix
  size change.
- **Keep 2.x:** `form='conductance'` per call; in YAML `form: conductance` per
  device, or `load_yaml_file(path, switch_form='conductance')` /
  `load_yaml_string(text, switch_form='conductance')` for a whole netlist.

### C++ kernel (`sim::RunOptions`, `pulsim.RunOptions`)

- **Affected if** you drive the kernel directly. Its defaults now follow the
  flips (restart on with the split, `control_tick_state = true`,
  `device_path` unset = Interface); `mode_selection` keeps the settle.
- **Keep 2.x:** set those fields explicitly.

## Breaking API changes

### `res.i('C')` of a linear capacitor

- **How to tell:** `UnsupportedError` (feature `record_currents`) from
  `res.i("C1")`; `res.currents()` no longer lists the capacitor. Grep
  `.i("C`, `.i('C`.
- **Edit:** `simulate(..., record_currents=["C1"])` for the current the
  integrator committed (KCL holds at the node), or
  `res.derived.i_smooth("C1")` for the 2.x reading (`C·dv/dt` of the stored
  voltage) bit for bit. The exact engine refuses `record_currents`.
- The same applies to `res.i("M")` of an `add_power_mosfet` composite: pass
  `record_currents=["M"]`.

### `pulsim.Signal` and `GridWarning` on non-uniform grids

- **How to tell:** `pulsim.GridWarning` from `.mean()` / `.std()` /
  `np.mean` of a `res.v`, `res.i`, `res.p`, `res[probe]` or `rec[probe]`
  reading on `trbdf2` or the exact engine.
- **Edit:** use `.avg()` / `.rms()` (time-weighted, optional window), or
  `np.trapezoid(y, t)` over the times. `np.asarray(sig)` gives the plain
  array. `pwl` results are unchanged (plain arrays).

### Exact engine: no silent Python-adapter re-run

- **How to tell:** a `RuntimeError` / `ValueError` from a native exact run
  that 2.x hid by re-running the circuit through the Python adapter.
- **Edit:** fix the cause the message names (a `switch_fn` mask of the wrong
  width, a gate that raises). No valid circuit used that path.

### Exact engine: one gate sampler for a plain `switch_fn`

- **How to tell:** a `switch_fn` without `next_edge_after(t)` on the exact
  engine. Numbers move at the rounding of the located edges; the polling
  warning now says "A pulse no sample hits is missed"; narrow pulses are
  counted in `res.stats.n_gate_undersampled` and warned.
- **Edit:** give the gate a `next_edge_after(t)` (or use the PWM helpers) so
  edges are landed, not sampled.

### Exact engine without `dt`: no hidden 1 µs poll

- **How to tell:** a diode-free circuit with a constant gate, no `dt`: fewer
  rows, and a `Monitor` that reads up to 10 µs after its instant (was 1 µs).
- **Edit:** pass `dt` (the poll is kept at `dt / 10`) or `dt_out=`.

### `res.events` on `pwl`

- **How to tell:** code reading `res.events` resolutions (`'within_dt'`) on
  the fixed engine.
- **Edit:** rows are now right limits at the grid point (`'settled'`,
  `t_right == t`), and a source edge that changes no mask has a row.

### `trbdf2` from an inconsistent start

- **How to tell:** a fresh `trbdf2` run from the zero state with sources that
  jump at `t = 0`. Step counts and sample counts change (an RC step: 66 → 57
  steps at the same error).
  <!-- src: CHANGELOG "TR-BDF2: a run started from an inconsistent state now starts from a consistent one, and its numbers move (F-Z-6, part 1)" -->
- **Edit:** none; there is no keyword for the old start.

### Typed refusals propagate out of `sweep()` / `monte_carlo()`

- **How to tell:** a sweep that used to record failed points now raises
  `UnsupportedError` or `NetlistError` (they hold for every point).
- **Edit:** catch `pulsim.PulsimError` around the call, or fix the refusal.
  Design records print `SingularError:` where they printed
  `SimulationAborted:`; `SingularError` is a `SimulationAborted`.

### Other changes to check

- `periodic_steady_state` / `steady_state(dt=None)` refuse an open-loop
  `switch_fn` whose state moves (`UnsupportedError`,
  `feature="hidden_controller_state"`, naming the first path that changed).
  Make the gate stateless, or use a closed loop.
- `device_loss_summary` for a device with `set_device_losses` E_on / E_off
  tables reads `result.loss_events`; its `switch_specs` / `diode_specs` entry
  is ignored with a `UserWarning`. Remove the entry.
- A list or array inside a tuple in a controller's closure is refused by
  `resume_from=`, `sweep` and `monte_carlo`.
- C++: `core/include/pulsim/magnetics/hysteretic_inductor.hpp` is removed.

- `UnsupportedError.feature == 'device'` for a device the exact engine cannot
  run (it was empty).
- A YAML `simulation: store_every` on a run that lands on `trbdf2` is now
  honoured (fewer rows).
- `integrator='rk45'` / `'bdf2'` on the exact engine: `DeprecationWarning`,
  removed in the next release. Leave `integrator` unset.
