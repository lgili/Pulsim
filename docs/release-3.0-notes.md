# Release notes: Pulsim 3.0 (draft)

!!! warning "Draft"
    These notes describe the release branch `release/core-next-defaults-m858`
    (proposed version 3.0.0). The full test suite, the identity gates and the
    rehearsal batch on that branch are still owed; the cost table's per-option
    split is still being measured. Every number below carries an HTML comment
    naming its source (a `CHANGELOG.md` `[Unreleased]` heading, or a release
    map file and section).

## What this release is

Pulsim 3.0 is the release in which the improvements built behind options
that defaulted off become the defaults, all at once. The fixed-step engine
now restarts at discontinuities and locates diode commutations inside a step;
switches and diodes are ideal branch elements; diode modes are chosen by a
complementarity solve; the exact engine picks its own output samples;
switches that nothing drives are refused instead of silently closed; and
`engine='auto'` without `dt` takes the exact engine when it can. **Most
numbers move.** Every old behaviour stays reachable for one release by an
explicit keyword (listed in the next section); the
[migration guide](migration-3.0.md) says how to tell whether your project is
affected and what to change.

## What changes if you do nothing

The ten defaults below changed. "Restore" is the keyword that gives back the
2.x behaviour of that one default for this release.
<!-- src: RELEASE_MAP_2026-12-01.md section 1 "Default flips"; CHANGELOG "Defaults changed (the number-changing release)" -->

| # | Default | 2.x | 3.0 | What you will see | Restore |
|---|---|---|---|---|---|
| 1 | Fixed-step (`pwl`) restart rule | `discontinuity_restart=False` | `True` (not under `mmc_arms`; a route reason says so) | Fixed-step results move, mostly toward the truth. A PWM edge is taken at its own instant, not one `dt` early (edges at 0, 3, 10, 13, 20, 23 µs instead of 2.9 .. 29.9 µs on the event-row test). An instantaneous current cut becomes an impulse record (`result.reinit_records`) and can warn (`impulse_energy`). Each run costs more instructions per step (see [Cost](#cost)). <!-- src: RELEASE_MAP_2026-12-01.md section 4 (a), test_event_rows row --> | `discontinuity_restart=False` |
| 2 | Fixed-step event split | `enable_substep_state_correction=False` | follows the restart rule (on with it) | Diode commutations are located inside the step: more factorisations per run (`event_refactors` on `buck_dcm` 75 without the split → 163 with the split and the restart re-takes), and the split's snap band is `split_snap=1e-6` (2.1 moved edges by up to `dt/100`). <!-- src: CHANGELOG "Cost of event splitting (declared)"; "Fixed engine: simulate(split_snap=...)" --> | `enable_substep_state_correction=False` (or `discontinuity_restart=False`, which turns both off) |
| 3 | Diode mode selection | `mode_selection=None` (the settle) | `'auto'`: the complementarity solve (`'lcp'`) on `pwl` and the exact engine where it applies; the settle elsewhere, and on `trbdf2` for now ("no 'auto' rule there yet"); the reason is in `result.diagnostics['mode_selection_auto']` | Event counts can change where a diode sits at leak level (the exact engine's `bridge1_vf07`: 6 events → 4, the missing pair inside the noise band; this flip or the branch form, either one restored, gives back 6). Counters under `result.diagnostics['mode_selection']`. <!-- src: RELEASE_MAP_2026-12-01.md section 4 (a), test_bridge1_vf07 row; python/pulsim/__init__.py _resolve_mode_auto --> | `mode_selection='legacy'` |
| 4 | Device stamping path (`pwl`, `trbdf2`) | `device_path='legacy'` (hand stamps) | `'interface'` (the unified device interface) | Intended to give the same numbers; none of the failing tests of the release branch's full pytest run (before its fixes) was traced to this flip. <!-- src: RELEASE_MAP_2026-12-01.md section 4 "Per default flip": device_path none attributed --> | `device_path='legacy'` |
| 5 | Controller tick time on the fixed engine | `control_tick='label'` | `'state'` | A control graph's tick k samples `x(kT)` and holds from `kT`. Under `'label'` every tick after tick 0 ran one solver step early (it sampled `x(kT - dt)`). Closed-loop numbers on `pwl` move by up to one step of controller timing; `trbdf2` ticks on the exact instants in both modes. <!-- src: docs/control-graph.md "The law" --> | `control_tick='label'` |
| 6 | Exact engine output samples (no `dt`, `dt_out`, `store_every` or sensitivities, not `integrator='bdf2'`; recorders do not turn it off) | one sample per step, steps capped at 10 µs | `output_rtol=1e-5`: every event instant plus a grid on which linear interpolation stays within 1e-5 of each state's range | A different number of rows: fewer on slow circuits, many more on fast ones (`buck_ccm` 410 → 3557 rows, `bridge3` 40009 → 4652, `active_clamp_forward` 1950 → 63444). Between events, a closed-form error at round-off (`hard_switched_rc` 1.1e-13) becomes the rule's interpolation error (2.5e-10). The integrator `'auto'` becomes `'rk45'` under the rule. Not applied when `dt_out=` is given. <!-- src: RELEASE_MAP_4_2026-12-01.md section 4 (rows); CHANGELOG "Defaults changed" (hard_switched_rc); RELEASE_MAP_2026-12-01.md section 1 row 6 (dt_out) --> | `output_rtol=0` |
| 7 | Controlled switches nothing drives <!-- src: CHANGELOG "Defaults changed" table --> | `pwl` / exact: all CLOSED with a warning; `trbdf2`: refused | `undriven='refuse'` on every engine | `UnsupportedError` (`feature='switch_fn'`) naming every undriven switch, instead of a run with them closed. | `undriven='closed'` (the old fixed-step / exact behaviour, without its warning); `undriven='open'` also exists |
| 8 | Uniform engine rules <!-- src: CHANGELOG "Defaults changed" table; python/pulsim/_plan.py UNIFORM_ENGINE_RULES --> | per engine | one rule | Count checks (`store_every`, `max_event_iterations`, `max_dt_halvings`) give one message on every engine; `on_impulse='warn'`/`'error'` is refused by name with the exact engine's `integrator='bdf2'`. Refusal order and messages only: no number depends on it. | none (no keyword) |
| 9 | `engine='auto'` without `dt` | `trbdf2` | the exact engine when every device has an exact segment, there is no `b_extra_fn` and no keyword it refuses; `trbdf2` otherwise, or when the exact run refuses by name (that refusal becomes the first reason in `result.engine_route_reason`) | `result.engine_used` reads `'dsed'` for many diode / switch circuits that ran on `trbdf2`; results, row counts and cost change accordingly. With `dt`, `'auto'` still picks `pwl`. | `engine='trbdf2'` |
| 10 <!-- src: CHANGELOG "Defaults changed" table; python/bindings.cpp kDefaultSwitchForm --> | Switch and diode model (`add_switch`, `add_diode`, YAML `switch` / `diode`) | `form='conductance'` (`g_on` / `g_off` required) | `form='branch'` (`R_on` default 0, `g_off` default 0; a given `g_on` means `R_on = 1/g_on`) | An ideal switch / diode is a branch with its own current unknown: the matrix size, `res.i` of the device and leakage-level readings change. | `form='conductance'` on the builder call; YAML `form: conductance` per device, or `load_yaml_file(..., switch_form='conductance')` / `load_yaml_string(..., switch_form='conductance')` for a whole netlist |

The C++ kernel's `sim::RunOptions` follows: restart on (split follows),
`control_tick_state = true`, `device_path` unset = Interface. Its
`mode_selection` stays the settle (`'auto'` is resolved by `simulate()`).
C++ users restore the old values by setting the fields explicitly.
<!-- src: CHANGELOG "Defaults changed (the number-changing release)", last table row and "Not flipped" -->

Not changed by this release: `integrator='esdirk43'` stays opt-in; the
MOSFET / IGBT helpers keep their own `form`; `compute_dc_op` keeps
`device_path='legacy'`.
<!-- src: RELEASE_MAP_2026-12-01.md section 1 "Not flipped" -->

## What is new

### Engines

- **Fixed step (`pwl`).** `simulate(split_snap=...)` sets the event split's
  snap band (default `1e-6`·dt; `0.01` is 2.1's value).
  <!-- src: CHANGELOG "Fixed engine: simulate(split_snap=...)" --> New counters on
  `result.counters`: `restart_substeps`, `restart_monotone_pieces`,
  `restart_crossings_unmoved`, `restart_gate_ramp_caps`. Pulse-ramp corners are
  events of the split. Level-1 MOSFETs / IGBTs in a gate ramp are handled by the
  restart rule with the split at `max_dt_halvings >= 6`, and
  `set_device_losses` accepts them (`E_cond_electrical`).
  <!-- src: CHANGELOG "Changed: a Newton MOSFET / IGBT's gate ramp under the restart rule with the split; their loss port" -->
- **Variable step (`trbdf2`).** `live_stream=` and `progress=` run (they
  raised `UnsupportedError`). `store_every=n` decimates the stored rows (the rows
  on both sides of every mode change are kept), also through
  `pulsim.Decimate(n)`; a YAML `simulation: store_every` is now honoured.
  `Recorder(keep='times', land=True)` ends a step on each requested time.
- **Exact (`engine='exact'` / `'dsed'`).** The output rule `output_rtol`
  (default, see above). `dt_out=` stores rows on a fixed output grid plus every
  event. `integrator='fixed'` (with `dt`) runs the exact engine on the grid
  `k·dt`. Floating DC rails behind ideal diodes (gauge islands) run, with the
  island potential reported at its centre (`result.diagnostics['gauge_nodes']`).
  An interrupted inductor current is an impulse record in `result.reinit_records`
  that the loss port books. Samples are stored in contiguous buffers
  (`result.exact['n_alloc_steady']`).

### Devices

- `res.i`, `device_loss_summary`, `device_thermal_summary` and `res.power`
  of the Lauritzen diode, the nonlinear capacitor and the IGBT with a tail
  on `pwl` / `trbdf2` (they raised `NotImplementedError` or were left out).
- `res.i("M")` of the `add_power_mosfet` composite (its drain-pin current),
  with `record_currents=["M"]` for its linear capacitors.
- `add_power_mosfet(..., fq_device=True)`: the power MOSFET as one f/q device
  (opt-in; the composite stays the default).
- Each phase of `add_pmsm_mna` / `add_induction_machine_mna` reports its
  absorbed power (`res.power("M_a")`, a `device_loss_summary` entry).
- YAML sensorless observers: new keys `compensate_lpf_lag` and
  `filter_adaptive_model`; the Python `SlidingModeObserver` and
  `FluxMRASObserver` take the same opt-ins.

### Probes, recorders, `Signal`, `live_stream`, scope

- **Probes.** `builder.add_probe("i(L1)")` declares a probe on the circuit
  (kept through `build()`, `to_yaml` / `from_yaml` and the netlist key
  `circuit.probes:`); `res["i(L1)"]` reads any probe name (`v(n)`, `v(a,b)`,
  `i(dev)`, `p(dev)`, `sw.on`, `dev.channel`);
  `RecordOptions(what=pulsim.Probes([...]))` keeps only the selected
  columns. See [Probes](probes.md).
- **Committed capacitor currents.** `simulate(..., record_currents=["C1"])`
  records the current the integrator committed, so KCL holds at the node (see
  the breaking change below).
- **`pulsim.Signal`.** On a non-uniform grid (`trbdf2`, exact) `res.v`, `res.i`,
  `res.p`, `res[probe]` and `rec[probe]` return a `pulsim.Signal` (an `ndarray`
  with `t`, `.avg()` and `.rms()`, time-weighted); `.mean()` / `.std()` warn
  with `pulsim.GridWarning`.
- **Event rows.** `Recorder(..., event_rows=True)` fills `res.events` with both
  limits of the whole state at every event; `pulsim.with_event_limits(res)`
  gives a view for trapezoid integrals across jumps.
- **`pulsim.Period(T, offset)`** for `Recorder(keep='times', times=...)`.
- **`live_stream`** on `trbdf2`, and on `pwl` it now pushes exactly the stored
  rows (see fixes).
- **`LiveScope`** readouts and FFT are time-weighted on a non-uniform stream.
- **Schematics.** `pulsim.schematic.render(circuit, "out.svg")` draws a
  circuit (12 recognised topologies, a force-directed layout otherwise).
  <!-- src: CHANGELOG "Added: the schematic renderer (pulsim.schematic)" -->
  See [Schematic rendering](schematic-rendering.md).

### Mode selection

- `mode_selection='auto'` (the new default) resolves to the complementarity
  solve (`'lcp'`) where it applies and to the settle elsewhere, with the reason
  in `result.diagnostics['mode_selection_auto']`.
- `'auto'` resolves to the settle on `trbdf2` for now; an explicit
  `mode_selection='lcp'` there decides each event instant with one
  complementarity problem.
- Under `'lcp'` (and `'auto'` where it resolves to it): the gauge release on
  floating diode bridges; on the exact engine a mode with a gauge island falls back to the settle bit for bit
  (counted in `diagnostics['mode_selection']['gauge_settled']`); a located
  crossing that the settle's test confirms is kept
  (`diagnostics['mode_selection']['crossings_kept']`).

### Diagnostics

- One error base class, `pulsim.PulsimError`, with `pulsim.NetlistError`
  (a `ValueError`) and `pulsim.SingularError` (a `SimulationAborted`); every
  error keeps the standard base it had. `simulate()`'s own refusals are
  `OptionsError` / `UnsupportedError`. See [Errors](errors.md).
- `result.diagnostics["messages"]`: every warning a `simulate()` call emitted,
  as `(code, message, category)` records.
- The `impulse_energy` warning: once per run when cut-set records remove more
  than 1e-6 of the largest stored energy. <!-- src: CHANGELOG "An instantaneous current cut warns by the energy it destroys" -->
- `device_loss_summary`: each `i_peak` carries `t_i_peak` (and `B_peak` its
  `t_B_peak`), taken over the stored rows and the event limits.
- `res.stats.n_gate_undersampled` (and `gate_pulse_min`,
  `gate_sample_spacing_max`) on the exact engine and on
  `pulsim.dsed.run_user_lti`, with a warning for a pulse narrower than the
  gate sampling.

## What was wrong and is fixed

Grouped by what you would have noticed. Each line gives one before → after
reading from its changelog entry.

### Wrong losses and energies

- `trbdf2`, a switch closing across a linear 1 nF C_oss at `rtol=1e-8`: the
  turn-on was jumped and the run's channel energy read −1.9 % / −2.1 % at
  `rtol` 1e-6 / 1e-8; now +2.1e-4 / +1.2e-5 against `esdirk43` at `rtol` 1e-9.
  <!-- src: CHANGELOG "TR-BDF2: a C_oss turn-on at tight tolerance is resolved, not jumped" -->
- `trbdf2`, a MOSFET's nonlinear output capacitance: conduction energy after a
  gate edge +3.80 % against its closed form → +0.057 %.
  <!-- src: CHANGELOG "### Fixed" (last Unreleased entry), first bullet -->
- Exact engine, a switch opening an inductor current (48 V, 1 mH, 2.4 A cut):
  2.88 mJ per turn-off left the state with no record; now booked as an impulse
  record, 2.879856 mJ per turn-off to the switch on both engines.
  <!-- src: CHANGELOG "Exact engine: an interrupted inductor current is an impulse record, not a silent loss" -->
- Fixed engine with the restart rule and split, a 24 V ramp into 1 mF through a
  diode: the diode's conduction energy was −41 % / −74 % / −58 % (rise time
  0.03 / 0.1 / 0.3·dt); now +8.7e-5 / +2.4e-5 / +7.5e-6.
  <!-- src: CHANGELOG "Fixed: a pulse ramp into a diode-only capacitor under the restart rule with the split" -->
- An IGBT cutting 100 A in 1 mH (5 J) with a 1 ps gate fall: record 5.000 J
  booked nowhere → freewheel diode 4.9451 J (truth 4.9347 J).
  <!-- src: CHANGELOG "Changed: a Newton MOSFET / IGBT's gate ramp under the restart rule with the split; their loss port" -->
- `pulsim.JilesAthertonModel` / `compute_bh_loop`: major-loop area −64 %
  (si_steel_m19) / −24 % (ferrite_n87) against a reference of the guarded law;
  the model now uses the in-loop device's law (within 0.05 % at 400 steps per
  cycle). <!-- src: CHANGELOG "Fixed (numbers change): JilesAthertonModel / compute_bh_loop use the in-loop device's Jiles-Atherton law" -->

### Wrong averages and readings on adaptive grids

- `LiveScope` mean on a `trbdf2` stream of a 50 Hz bridge rectifier: 63.41 V
  → 63.66 V (closed form 63.66 V less the diode drops).
  <!-- src: CHANGELOG "Fixed: LiveScope readouts average over time, not over samples" -->
- `LiveScope` FFT of a 1 kHz sine of amplitude 2 on a non-uniform grid: 0.89 →
  1.9999. <!-- src: CHANGELOG "Fixed: LiveScope FFT on a non-uniform stream" -->
- A plain `.mean()` over a grid packed at events read 3.04 V for 6.33 V: it now
  warns and names `.avg()`.
  <!-- src: CHANGELOG "res.v() on a non-uniform grid is a pulsim.Signal; .mean() warns" -->
- `device_loss_summary` peak current on a bridge rectifier (exact engine):
  the largest stored row was 254 A; the peak at the D1 turn-on's right limit,
  now reported, is 466.66420 A.
  <!-- src: CHANGELOG "device_loss_summary: every peak carries its instant" -->

### Missed pulses and events

- Exact engine, a plain `switch_fn` with a 0.6 µs or 0.3 µs pulse every
  10 µs: 0 / 0 gate events in 40 periods → 80 / 80.
  <!-- src: CHANGELOG "Changed (BREAKING for a plain switch_fn on engine='dsed' / 'exact'): one gate sampler" -->
- Exact engine, a lightly loaded sine-fed rectifier (100 µF into 1e8 Ω,
  47 Hz, `dt=2e-3`): 3 events against 19 → the small-`dt` events.
  <!-- src: CHANGELOG "Exact engine: a sine-fed diode forward-biased only inside one step is no longer skipped" -->
- Exact engine, a bridge behind an ideal transformer at `dt` 1e-4 / 2e-4:
  D1 held ON in reverse from 6 ms to 30 ms → the same nine events at every
  `dt`. <!-- src: CHANGELOG "Exact engine: a diode that leaves its zero band after a tie is no longer lost on long steps" -->
- Fixed engine with the restart rule and split, `three_phase_diode_rectifier`:
  first turn-off located at 1.2044·dt (truth 0.6299·dt) → 0.6293·dt.
  <!-- src: CHANGELOG "Fixed (numbers change): a start-up transient faster than the step no longer delays the first diode turn-off" -->
- `live_stream` on `pwl` paired each time with the previous step's state (the
  end state was never sent); it now pushes `(res.times[k], res.states[k])`.
  <!-- src: CHANGELOG "Fixed: live_stream on the fixed-step engine paired each time with the previous step's state" -->

### Aborted runs and false refusals

- Exact engine under `'auto'` / `'lcp'`, `bridge3_overlap`: aborted with
  `DiodeModeInconsistentError` at −0.28 A (126 µs) → runs; the six-pulse and
  single-phase bridges with RL loads agree with `trbdf2` at `rtol` 1e-10.
  <!-- src: CHANGELOG "Fixed: the exact engine under mode_selection='auto' / 'lcp' (diode bridges, gauge islands)" -->
- Exact engine under `'auto'`, gauge islands: refused → the settle's run, bit
  for bit, on every circuit of `test_gauge_islands.py`.
  <!-- src: same entry, second bullet -->
- Exact engine, an ideal single-phase bridge turning off at its band exit:
  refused with `DiodeModeInconsistentError` → matches the closed form within
  2e-12 V. <!-- src: CHANGELOG "Fixed: the exact engine no longer refuses a correct turn-off at its band exit" -->
- `trbdf2`, two switches with loss ports on one ambient: aborted at t = 50 µs
  ("Newton failed ... h_min") → completes, heat 7.94834e-3 J.
  <!-- src: CHANGELOG "TR-BDF2: two loss ports on one ambient no longer abort at a C_oss turn-on" -->

### Wrong waveforms on the fixed engine (restart rule and split)

- `buck_dcm` (24 V) switch-node overshoot after a diode turn-off: 26.48 V →
  24.000 V. <!-- src: CHANGELOG "Fixed: no overshoot of a fast mode on the piece after a located diode flip" -->
- A capacitor charged through a diode faster than the restart window: first
  step 0.243 V off of 20.6 V → within 4e-4 V of the closed form.
  <!-- src: CHANGELOG "Fixed (numbers change): a start-up charge faster than the restart's window" -->
- Five paralleled three-phase bridges with branch-form diodes under
  `'auto'`: bus 199.69 V (dt 1e-7) against 198.344 V from the exact engine →
  2.1e-6 V off at dt 1e-7.
  <!-- src: CHANGELOG "Fixed: mode_selection='lcp' / 'auto' on engine='pwl' reverted a located diode crossing on its leftover" -->
- Half-wave RL load at `split_snap=0.01`: right limit 25.571 V → −0.314 V
  (the source's value).
  <!-- src: CHANGELOG "Fixed-step split: a located diode turn-off no longer turns the locator's leftover current into a voltage spike" -->
- Single-phase branch-form bridge, a last-bit change of C or the source
  amplitude moved the output by 4.55e-5 V → at most 2.35e-11 V.
  <!-- src: CHANGELOG "Fixed engine, restart rule: a branch-form diode at leak level no longer decides cuts on its sign" -->
- Bridge rectifier event rows: KCL off by 2.06 mA / 17.1 mA at located
  turn-ons → the right limit is solved in the decided mode.
  <!-- src: CHANGELOG "Fixed engine, split: event rows at located diode crossings obey KCL and the diode law" -->

### Silent wrong answers, silent re-runs and leaks

- Exact engine: a failed native run was re-run through the Python adapter,
  silently (one switch RC: 206 samples whose `res.v("o")` raised
  `IndexError`); the native error now propagates.
  <!-- src: CHANGELOG "BREAKING: the exact engine no longer re-runs a failed native run through the Python adapter" -->
- Undriven switches ran closed with a warning; they are now refused by name
  (default flip 7).
- `trbdf2` KCL on probe-sized rows with a branch-form switch: 3.4e-6 A at
  the output node → below 2e-16 A on those rows (the run's largest, 1.0e-10 A,
  is at the pulse source's corner rows).
  <!-- src: CHANGELOG "Fixed: KCL on engine='trbdf2''s probe-sized rows with a branch-form switch" -->
- Post-run diode check on a branch-form diode: a planted −24 V landing gave 0
  violations; it is now seen.
  <!-- src: CHANGELOG "Fixed: the post-run diode check on a branch-form diode with a finite R_on" -->
- Exact engine without `dt`, a constant gate: 5 V across 1 Ω for 2 s returned
  2,000,002 samples (hidden 1 µs poll) → 200,001 without the output rule, 2
  with it. <!-- src: CHANGELOG "Exact engine without dt: a constant gate is no longer polled every 1 µs" -->
- A result read through `res.v` / `res.i` on a non-uniform grid was never
  freed (~2 MB per window, past 3 GB in a loop); now freed.
  <!-- src: CHANGELOG "Fixed: a result read through res.v / res.i was never freed" -->
- A control graph with no `Rate`, resumed on `pwl`, evaluated its blocks twice
  at the split instant (402 against 401 rows; an accumulator 301.72 against
  300.85); the split run now equals the unsplit run bit for bit.
  <!-- src: CHANGELOG "Fixed (numbers change): a control graph with no Rate resumes exactly" -->
- `res.i` of a stored-charge device on a resumed run read a seeded charge at
  row 0 (Lauritzen diode 1.607031 → 1.606483 A).
  <!-- src: CHANGELOG "res.i of a stored-charge kind on a resumed run: row 0 reads the snapshot" -->
- `sweep` / `monte_carlo` with `backend="process"`: workers outlived a raising
  call and the interpreter could hang at exit; the call now waits for them.
  <!-- src: CHANGELOG "sweep / monte_carlo with backend="process": no worker outlives a raising call" -->

## Breaking changes

- [ ] **The ten default flips** above: numbers move, some calls refuse
      (undriven switches), `engine='auto'` without `dt` can land on the exact
      engine.
- [ ] **`split_snap` default 0.01 → 1e-6** (fixed engine with the split): a
      PWM edge is no longer moved by up to `dt/100`. Restore with
      `split_snap=0.01`. <!-- src: CHANGELOG "Fixed engine: simulate(split_snap=...)" -->
- [ ] **`res.i('C')` of a linear capacitor** is the committed current and needs
      `record_currents=["C"]`; without it, `UnsupportedError`. The old reading is
      `res.derived.i_smooth("C")`. <!-- src: CHANGELOG "BREAKING: res.i('C') is the current the integrator committed (record_currents=)" -->
- [ ] **`res.i("M")` of an `add_power_mosfet` composite** needs
      `record_currents=["M"]` (it raised `NotImplementedError` before for every
      composite; the new refusal is still a `NotImplementedError`).
- [ ] **Exact engine: no Python-adapter fallback.** A native error propagates
      with its own type and message; an extension built without the native
      builder adapter is refused by name.
- [ ] **Exact engine: one gate sampler for a plain `switch_fn`.** Runs move at
      the rounding of the located edges; the polling `UserWarning` text changed;
      `res.stats.n_gate_events` is filled.
- [ ] **Exact engine without `dt`, constant gate, no diode:** steps on the
      10 µs ceiling; a `Monitor` there reads up to 10 µs late (was 1 µs).
      <!-- src: CHANGELOG "Exact engine without dt: a constant gate is no longer polled every 1 µs" -->
- [ ] **`pulsim.Signal` from every per-sample reader** on `trbdf2` / exact
      (`res.i`, `res.p`, `res[probe]`, `rec[probe]`); `.mean()` / `.std()` warn.
      `np.asarray(...)` gives the plain array.
- [ ] **`res.events` on `pwl`** (rule off) holds right limits (`'settled'`)
      instead of brackets (`'within_dt'`); a source edge that changes no mask
      has a row.
- [ ] **`trbdf2` from an inconsistent start** (a source onto a zero start)
      starts from a consistent state: results move (an RC step 66 → 57 steps at
      the same error; 91 of 139 reference cells moved, none changed class).
      <!-- src: CHANGELOG "TR-BDF2: a run started from an inconsistent state now starts from a consistent one, and its numbers move (F-Z-6, part 1)" -->
- [ ] **Typed refusals propagate.** `sweep()` / `monte_carlo()` raise an
      `UnsupportedError` or `NetlistError` instead of recording each point as
      failed; design records print `SingularError:` where they printed
      `SimulationAborted:`.
- [ ] **Exact engine device refusal:** `UnsupportedError.feature == 'device'`
      (it was empty).
- [ ] **YAML `simulation: store_every`** on a run that lands on `trbdf2` is
      honoured (fewer stored rows; it was dropped with a warning).
- [ ] **Narrower `except` handlers** inside `simulate()`: a refusal raised in a
      name lookup, the post-run voltage check or trace attachment now reaches
      the caller. <!-- src: CHANGELOG "Typed errors and run diagnostics (add-kernel-simulation-object, group 8)" -->
- [ ] **`periodic_steady_state` / `steady_state(dt=None)`** refuse an open-loop
      `switch_fn` whose state moves (`feature="hidden_controller_state"`) and a
      C++ extension / Python package from different builds
      (`feature="controller_state_layout"`).
- [ ] **`device_loss_summary` with `set_device_losses` E_on / E_off tables**
      reads `result.loss_events` (a `switch_specs` / `diode_specs` entry for that
      device is ignored with a warning); `device_thermal_summary` then gets the
      kernel's `P_sw_avg`, so `T_j` rises.
- [ ] **`resume_from=`, `sweep`, `monte_carlo`**: a list or array inside a tuple
      in a controller's closure is refused by name (it was let through); a frozen
      dataclass of immutable fields is accepted.
      <!-- src (three items above): CHANGELOG "Validation closeout: loss events, steady state with controller states, guides", "Changed" -->
- [ ] **`engine='auto'` without `dt`** also no longer routes `live_stream` /
      `progress` runs to `pwl`, and no longer refuses `store_every`.
- [ ] **Messages:** the refusal reasons of `max_dt_halvings` and
      `enable_substep_state_correction` on `trbdf2` changed.
- [ ] **C++:** the header `core/include/pulsim/magnetics/hysteretic_inductor.hpp`
      is removed (its only entry threw "removed").
- [ ] **Deprecated:** `integrator='rk45'` / `'bdf2'` on the exact engine emit a
      `DeprecationWarning` and are removed in the next release.
- [ ] **C++ kernel** `sim::RunOptions` defaults follow the flips (restart on,
      `control_tick_state = true`, `device_path` = Interface).

## Known limitations that ship

The full list is [Known limitations](known-limitations.md). The ones a user of
the new defaults is most likely to meet:

- **`trbdf2` rows at probe-sized steps with conductance-form devices**: KCL at a
  node can hold only to about `eps·(2L/h)·|i_L|` (3.1e-5 A on a 1.3e-13 s row of
  a 20 mH, 2.5 A diode bridge). Branch-form runs (the new default) are refined.
  <!-- src: docs/known-limitations.md, first bullet -->
- **Restart rule, switching energy**: the PSFB reference's S3 switching energy
  reads about −10 % of the exact truth.
  <!-- src: docs/known-limitations.md "Restart rule, switching energy" -->
- **A fast relaxation on a piece too short for its mode**: the DCM buck at
  `dt = 2 ns` still stores 25.52 V (24 V input) after a turn-off.
  <!-- src: docs/known-limitations.md, "A located diode turn-off with the split", "Still open" -->
- **Located turn-offs in circuits with coupled windings or refreshed devices**
  (Newton devices, IGBT tail, C_oss, machines, saturable cores) are not moved to
  the crossing; each is counted in `result.counters["restart_crossings_unmoved"]`.
- **Restart rule, recorders**: in-loop integrals and the stored-array
  trapezoid differ on a restart step (both close to the truth; documented
  bound).
- **Exact engine output rule**: the first line after an event can exceed the
  rule (closed-loop units sit at the promise, about 1.0); a thermal summary read
  from stored samples depends on the output grid.
- **Exact engine**: twelve paralleled bridges are refused by name; the
  phase-shifted full bridge does not run with device capacitances nor in
  ideal form. <!-- src: docs/known-limitations.md "Exact engine" bullet -->
- **Fixed engine, `'auto'`, paralleled bridges**: a crossing located within
  about 1e-12 s of the step end can still leave a bad second piece (2 of 20
  shifted five-bridge runs at dt 5e-8).
  <!-- src: CHANGELOG "Fixed: mode_selection='lcp' / 'auto' on engine='pwl' reverted a located diode crossing on its leftover", "Still open" -->
- **Open on the release branch**: the keep-rule sites of the paralleled-bridge
  charge test lose their order at dt 0.125 µs (pinned as an expected failure);
  with the settle (`mode_selection='legacy'`), the branch form and the split,
  a two-diode case leaves one located crossing unmoved
  (`restart_crossings_unmoved == 1`, pinned as an expected failure).
  <!-- src: RELEASE_MAP_4_2026-12-01.md section 2 (new finding) and section 3 (b6) -->

## Cost

The new defaults cost more. Measured on one LTO build, the 2.x behaviour
(`next_defaults.legacy()`) against the new defaults, medians of 7 interleaved
rounds. <!-- src: RELEASE_MAP_4_2026-12-01.md section 4 -->

Per accepted step (fixed and variable step; the step counts are unchanged or
nearly so, 1203 → 1204 on `bridge_trbdf2`, so the per-run cost moves by about
the same fraction):

| Case | 2.x instructions / step | 3.0 instructions / step | Change | Steps (2.x = 3.0) |
|---|---|---|---|---|
| `buck_pwl` | 3036 | 4919 | **+62.0 %** | 20000 = 20000 |
| `vsi_pwl` | 4636 | 8484 | **+83.0 %** | 100000 = 100000 |
| `buck_trbdf2` | 11052 | 13577 | **+22.8 %** | 3291 = 3291 |
| `bridge_trbdf2` | 12863 | 15552 | **+20.9 %** | 1203 → 1204 |

The exact engine is compared per whole run, because the output rule changes
the stored rows, not the steps:

| Case | 2.x instructions / run | 3.0 instructions / run | Change | Stored rows 2.x → 3.0 |
|---|---|---|---|---|
| `buck_ccm` | 14.8 M | 101.9 M | **+588 %** | 410 → 3557 |
| `bridge3` | 2209 M | 1611 M | **−27 %** | 40009 → 4652 |
| `active_clamp_forward` | 384 M | 6412 M | **+1570 %** | 1950 → 63444 |

In plain terms: a fixed-step run takes about 1.6 to 1.8 times the
instructions it took; a variable-step run about 1.2 times; an exact-engine run
anywhere from about a quarter less to about 16.7 times the instructions
(+1570 %), following the number of rows
the output rule stores. `output_rtol=0` gives back the exact engine's 2.x rows
and cost.

### Cost by option

**To be filled from RELEASE_COST_SPLIT** (measurement in progress). Do not
read numbers into the empty cells.

| Case | restart rule | event split | `mode_selection='auto'` | `device_path='interface'` | `control_tick='state'` | branch form | output rule |
|---|---|---|---|---|---|---|---|
| `buck_pwl` | TBD | TBD | TBD | TBD | TBD | TBD | n/a |
| `vsi_pwl` | TBD | TBD | TBD | TBD | TBD | TBD | n/a |
| `buck_trbdf2` | n/a | n/a | TBD | TBD | TBD | TBD | n/a |
| `bridge_trbdf2` | n/a | n/a | TBD | TBD | TBD | TBD | n/a |
| `buck_ccm` (exact) | n/a | n/a | TBD | n/a | TBD | TBD | TBD |
| `bridge3` (exact) | n/a | n/a | TBD | n/a | TBD | TBD | TBD |
| `active_clamp_forward` (exact) | n/a | n/a | TBD | n/a | TBD | TBD | TBD |
