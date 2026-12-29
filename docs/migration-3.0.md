# Migration guide: 2.x to 3.0

Pulsim 3.0 changes seven defaults at once and carries a few breaking API
changes. This page says, for each one, how to tell whether your project is
affected, the smallest edit, and how to keep the 2.x behaviour for one
release. What changed and why is in the [release notes](release-3.0-notes.md).
Going on to 3.2: [Upgrading from 3.1](migration-3.2.md).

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
                   control_tick="label", device_path="legacy", undriven="closed"),
    "trbdf2": dict(control_tick="label", device_path="legacy", undriven="refuse"),
    "exact":  dict(control_tick="label", output_rtol=0, undriven="closed"),
}

res = p.simulate(b, t_end, dt, engine="pwl", **LEGACY_2X["pwl"])
res = p.simulate(b, t_end, engine="trbdf2", **LEGACY_2X["trbdf2"])
```
<!-- src: benchmarks/tools/next_defaults.py LEGACY -->

`mode_selection`, the switch / diode `form` and the `engine='auto'` route did
not change (they stay the settle, `form='conductance'` and `trbdf2` without
`dt`); see [Options you can turn on](#options-you-can-turn-on).

If you turn the event split on yourself in legacy mode
(`enable_substep_state_correction=True`), add `split_snap=0.01` for 2.1's
snap band.

Not reachable by any keyword: the uniform engine rules (refusal order and
messages only; no number depends on them), the bug fixes listed in the release
notes, and the breaking API changes below.

In 4.0, `control_tick='label'` and `device_path='legacy'` are removed; from
3.2 each warns (`DeprecationWarning`, see [Removed in 4.0](#removed-in-40)).
These stay as options: `discontinuity_restart=False`,
`enable_substep_state_correction=False`, `split_snap`, `output_rtol=0` and
`undriven='closed'`. `form='conductance'` and `mode_selection=None` were never
changed.

The 2.x set is not supported on every circuit. With it, a nearly floating
subnet with a Newton device can abort on some round-off draws, where the 3.x
defaults complete. One case: a PSFB with a hysteretic primary at `dt` = 10 ns
aborts on 5 of 24 draws. This is accepted and will not be fixed in 3.x (see
[Known limitations](known-limitations.md)).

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
  `engine='auto'` to `pwl` with a `dt` and `trbdf2` without (the library's own
  route); it adds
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

## Removed in 4.0

Each name below warns from 3.2 (`DeprecationWarning`; the `add_igbt` default a
`FutureWarning`), at your line, with "4.0" and the replacement in the text.
Run your tests with `-W error::DeprecationWarning` to find every use. The
checklist is `openspec/changes/remove-2x-legacy-paths`.

| Removed in 4.0 | Use instead |
|---|---|
| `simulate(device_path='legacy')` | leave it unset (`'interface'` on `pwl` and `trbdf2`) |
| `compute_dc_op(...)` default `device_path='legacy'` (no warning, see below) | pass `device_path='interface'`, the 4.0 default; on five circuits with Newton devices (Shockley diodes, Level-1 MOSFET and IGBT, an op-amp LDO, a power MOSFET with a Lauritzen diode) both give bit-identical operating points; in general they agree to the last bit (at most 1 ulp measured) |
| `simulate(control_tick='label')` | leave it unset (`'state'`) |
| `simulate(enable_nonlinear_refresh=...)` | omit the keyword |
| `simulate(max_newton_iterations=0)`, `SolverOptions(max_newton_iterations=0)` | `None` (0 is refused) |
| `simulate(engine='exact', integrator='rk45' / 'bdf2')` | leave `integrator` unset |
| `CircuitBuilder.update_resistor_R` / `update_inductor_L` / `update_capacitor_C` / `update_voltage_source_V` | `builder.set_value("R1.R", v)`, or `circuit.with_value(...)` on a `pulsim.Circuit` |
| `run_harmonic_balance`, `run_periodic_shooting` | `periodic_steady_state` (and `analyze_harmonics`) |
| `make_thyristor_switch_fn`, `BlockChain.add_thyristor` | `CircuitBuilder.add_thyristor` |
| `add_dc_motor`, `make_dc_motor_observer` | `CircuitBuilder.add_dc_machine` |
| `add_bldc`, `make_bldc_observer` | `CircuitBuilder.add_bldc_mna` |
| `add_induction_motor`, `make_induction_motor_observer` | `CircuitBuilder.add_induction_machine_mna` |
| `DormandPrince5`, `RadauIIA3`, `AdaptiveSolution` | `scipy.integrate.solve_ivp(..., method='RK45' / 'Radau')` |
| `run_transient_adaptive`, `AdaptiveResult` | `simulate(..., engine='trbdf2')` |
| `add_igbt(...)` without `reverse_blocking` (`False` in 3.x) | the default becomes `True`; pass it explicitly |
| `pulsim._pulsim.run_transient_bdf1` | `simulate(..., engine='pwl')` |
| `pulsim._pulsim.dopri5_solve`, `radau_iia3_solve` | `scipy.integrate.solve_ivp` |
| `run_transient_trbdf2(observer_period=...)` with a period > 0 | `observer_periods=[...]`, `observers=[...]` |
| `SolverSnapshot.history`, `saturable_history`, `coss_history`, `lauritzen_history`, `igbt_tail_history`, `pmsm_history` | `dev_state` with `dev_layout` / `dev_layout_names` |
| loading a Pulsim 2.0 `SolverSnapshot` pickle | re-save the snapshot with 3.x |

The last five rows are kernel-level names; they warn from the compiled
extension (3.2), each view on a read and on a write. `SolverSnapshot.diode_on`,
the deprecated name of `mask`, is not removed in 4.0 and does not warn; use
`mask`. `compute_dc_op` does not warn about its
default either, because the warning would fire on every call: in 4.0 the
default becomes `device_path='interface'` and the value `'legacy'` is
refused. Pass `device_path='interface'` now to get the 4.0 operating point. The PMSM observer (`add_pmsm`,
`make_pmsm_observer`), `add_c_block(fn=...)`, the control helpers' Python
callables and the options listed in
[Keeping the 2.x behaviour](#keeping-the-2x-behaviour-for-one-release) stay.

The three most used, before and after:

```python
b.update_resistor_R("R1", 2.0)            # 3.x, removed in 4.0
b.set_value("R1.R", 2.0)                  # works in 3.x and 4.0
```

```python
m = p.add_dc_motor(b, armature_pos="a", armature_neg="gnd", R_a=0.5, L_a=1e-3, Ke=0.1, J=1e-4)
b.add_dc_machine("M", "a", "gnd", "w", R_a=0.5, L_a=1e-3, K=0.1, J=1e-4)  # speed: v("w") in rad/s
```

```python
res = p.run_transient_adaptive(b, t_end=1e-3, dt_init=1e-7)
res = p.simulate(b, 1e-3, engine="trbdf2")
```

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

**A Python controller through `b_extra_fn`.** If a `step_observer` computes an
output every step and `b_extra_fn` applies it, the three restart steps after
any discontinuity read the new output for the whole step, where a plain step
applies the mean of the last two. Check a loop that is sensitive at the step
rate (a sliding-mode observer): if a number of yours moves at a load or source
step, pass `discontinuity_restart=False` for that run, as
`examples/scripts/run_pmsm_foc_sensorless_smo.py` does.

**A MOSFET or IGBT with a ramped gate drive.** With level-1 MOSFETs / IGBTs
whose gates are driven by a pulse source with `rise_time` / `fall_time`, each
piece inside a gate ramp is cut into 64 sub-steps (`2^max_dt_halvings`), so
the run can be far slower: `run_boost_realistic_igbt.py` takes 44 s instead of
0.2 s and reads 19.751 V, the converged value, instead of 19.618 V. Passing
`max_dt_halvings=3` gives 0.5 s and 19.672 V; `discontinuity_restart=False`
gives back the 2.x cost and the 2.x numbers.

**Integrals of a switched node voltage.** The fixed engine now takes a gate
edge between two stored samples, and `res.times` still holds the `dt` grid. A
trapezoid over the plain samples of a quantity that jumps there (a pole or
line voltage, a switch current) draws each edge as a one-step ramp. For a
pole or line voltage integrate `pulsim.with_event_limits(res)` instead, which
holds both sides of every edge; for a current, `res.avg` (below). Tutorial 04's bridge with a 0.5 µs dead time at `dt = 2 µs`: the `V_ab`
fundamental reads 301.1 V from the plain samples and 308.19 V through the
view (308.18 V at `dt = 0.125 µs`). States that do not jump (inductor
currents, capacitor voltages) need nothing: read from the phase currents,
the dead-time loss of that run is 3.595 V peak (2.54 V rms) of phase
voltage at `dt = 2 µs` and 3.593 V peak at `dt = 0.125 µs`. The view is
right there (308.19 V against 308.18 V at the fine step) because each
pole voltage holds its new level until the next row; for an average, a charge or an RMS use `res.avg` / `res.rms` /
`pulsim.time_average(res, "i(D1)")`: where a quantity collapses inside
the step after an event, a trapezoid over the view is far off (a snubbed
boost's diode charge +15 %, [Solvers](solvers.md)).

**An inductor current with nowhere to go.** A switch that opens an inductor
with no clamp (a flyback's leakage, tutorial 03) now cuts the current at that
instant, books the energy and warns; 2.x let the node ring to a voltage that
grew as `dt` shrank. The tutorial's 10.73 V becomes 10.41 V, the limit of an
explicit clamp as its voltage rises.

### `split_snap` (fixed engine with the split)

- **Affected if** you relied on 2.1's split moving an edge by up to `dt/100`.
- **Keep 2.x:** `split_snap=0.01`. Passing `split_snap` with the split off is
  an `OptionsError`; `trbdf2` and the exact engine refuse it.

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
  `'dsed'`) without `dt`,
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

### C++ kernel (`sim::RunOptions`, `pulsim.RunOptions`)

- **Affected if** you drive the kernel directly. Its defaults now follow the
  flips (restart on with the split, `control_tick_state = true`,
  `device_path` unset = Interface); `mode_selection` keeps the settle.
- **Keep 2.x:** set those fields explicitly.

## Options you can turn on

Three candidates were rehearsed as defaults and stay opt-in (owner decision
2026-12-02). Nothing changes unless you pass them; costs are in the release
notes, [Available as an option](release-3.0-notes.md#available-as-an-option-not-a-default).

### `mode_selection='auto'`

- **What it does:** the complementarity solve (`'lcp'`) where it applies on
  `pwl` and the exact engine, the settle elsewhere (and on `trbdf2` for now).
  Read `result.diagnostics['mode_selection_auto']` for what it resolved to and
  why; counters in `result.diagnostics['mode_selection']`.
- **What you see:** event counts can differ where a diode carries only leakage;
  on floating bridges, short "gauge pin" masks disappear.

### The exact engine for a run without `dt`

- `engine='auto'` without `dt` stays on `trbdf2`. Pass `engine='exact'` to run
  the exact engine; `pulsim.exact_route(...)` says whether every segment of a
  circuit is exact.

### Branch-form switches and diodes (`form='branch'`)

- **How:** `form='branch'` on `add_switch` / `add_diode`; in YAML
  `form: branch` per device, or `load_yaml_file(path, switch_form='branch')` /
  `load_yaml_string(text, switch_form='branch')` for a whole netlist.
- **What you see:** the device is a branch with its own current unknown
  (`R_on` default 0; a given `g_on` means `R_on = 1/g_on`). Readings at
  leakage level and the matrix size change.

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
