# Release notes: Pulsim 3.0

!!! note "Where the numbers come from"
    Every number below carries an HTML comment naming its source (a
    `CHANGELOG.md` heading of the 3.0.0 entry, a test, or a release map file
    and section).

## What this release is

Pulsim 3.0 is the release in which the improvements built behind options
that defaulted off become the defaults, all at once. The fixed-step engine
now restarts at discontinuities and locates diode commutations inside a step;
the exact engine picks its own output samples; switches that nothing drives
are refused instead of silently closed; controller ticks sample the state at
their own instant. **Most numbers move.** Every old behaviour stays reachable for one release by an
explicit keyword (listed in the next section); the
[migration guide](migration-3.0.md) says how to tell whether your project is
affected and what to change.

## What changes if you do nothing

The seven defaults below changed. "Restore" is the keyword that gives back the
2.x behaviour of that one default for this release.
<!-- src: RELEASE_MAP_2026-12-01.md section 1 "Default flips"; CHANGELOG "Defaults changed (the number-changing release)"; owner decision 2026-12-02 (NEXT_LINES_2026-12-02.md section 3) -->

| # | Default | 2.x | 3.0 | What you will see | Restore |
|---|---|---|---|---|---|
| 1 | Fixed-step (`pwl`) restart rule | `discontinuity_restart=False` | `True` (not under `mmc_arms`; a route reason says so) | Fixed-step results move, mostly toward the truth. A PWM edge is taken at its own instant, not one `dt` early (edges at 0, 3, 10, 13, 20, 23 µs instead of 2.9 .. 29.9 µs on the event-row test). The event recorded at the start edge (t = 0) shows no jump: its left limit is row 0, already solved with the source's value, so a reader that counts every event as a source jump counts one too many. An instantaneous current cut becomes an impulse record (`result.reinit_records`) and can warn (`impulse_energy`). Each run costs more instructions per step (see [Cost](#cost)). <!-- src: RELEASE_MAP_2026-12-01.md section 4 (a), test_event_rows row --> | `discontinuity_restart=False` |
| 2 | Fixed-step event split | `enable_substep_state_correction=False` | follows the restart rule (on with it) | Diode commutations are located inside the step: more factorisations per run (`event_refactors` on `buck_dcm` 75 without the split → 163 with the split and the restart re-takes), and the split's snap band is `split_snap=1e-6` (2.1 moved edges by up to `dt/100`). <!-- src: CHANGELOG "Cost of event splitting (declared)"; "Fixed engine: simulate(split_snap=...)" --> | `enable_substep_state_correction=False` (or `discontinuity_restart=False`, which turns both off) |
| 3 | Device stamping path (`pwl`, `trbdf2`) | `device_path='legacy'` (hand stamps) | `'interface'` (the unified device interface) | Intended to give the same numbers; none of the failing tests of the release branch's full pytest run (before its fixes) was traced to this flip. <!-- src: RELEASE_MAP_2026-12-01.md section 4 "Per default flip": device_path none attributed --> | `device_path='legacy'` |
| 4 | Controller tick time on the fixed engine | `control_tick='label'` | `'state'` | A control graph's tick k samples `x(kT)` and holds from `kT`. Under `'label'` every tick after tick 0 ran one solver step early (it sampled `x(kT - dt)`). Closed-loop numbers on `pwl` move by up to one step of controller timing; `trbdf2` ticks on the exact instants in both modes. <!-- src: docs/control-graph.md "The law" --> | `control_tick='label'` |
| 5 | Exact engine output samples (no `dt`, `dt_out`, `store_every` or sensitivities, not `integrator='bdf2'`; recorders do not turn it off) | one sample per step, steps capped at 10 µs | `output_rtol=1e-5`: every event instant plus a grid on which linear interpolation stays within 1e-5 of each state's range | A different number of rows: fewer on slow circuits, many more on fast ones (`buck_ccm` 411 → 3558 rows, `bridge3` 40010 → 3669, `active_clamp_forward` 1951 → 63340). Between events, a closed-form error at round-off (`hard_switched_rc` 1.1e-13) becomes the rule's interpolation error (2.5e-10). The integrator `'auto'` becomes `'rk45'` under the rule. Not applied when `dt_out=` is given. <!-- src: RELEASE_COST_SPLIT_2026-12-01.md "Exact engine" output-rule row (rows of the shipped set); CHANGELOG "Defaults changed" (hard_switched_rc); RELEASE_MAP_2026-12-01.md section 1 row 6 (dt_out) --> | `output_rtol=0` |
| 6 | Controlled switches nothing drives <!-- src: CHANGELOG "Defaults changed" table --> | `pwl` / exact: all CLOSED with a warning; `trbdf2`: refused | `undriven='refuse'` on every engine | `UnsupportedError` (`feature='switch_fn'`) naming every undriven switch, instead of a run with them closed. | `undriven='closed'` (the old fixed-step / exact behaviour, without its warning); `undriven='open'` also exists |
| 7 | Uniform engine rules <!-- src: CHANGELOG "Defaults changed" table; python/pulsim/_plan.py UNIFORM_ENGINE_RULES --> | per engine | one rule | Count checks (`store_every`, `max_event_iterations`, `max_dt_halvings`) give one message on every engine; `on_impulse='warn'`/`'error'` is refused by name with the exact engine's `integrator='bdf2'`. Refusal order and messages only: no number depends on it. | none (no keyword) |

The C++ kernel's `sim::RunOptions` follows: restart on (split follows),
`control_tick_state = true`, `device_path` unset = Interface. Its
`mode_selection` stays the settle, as in Python.
C++ users restore the old values by setting the fields explicitly.
<!-- src: CHANGELOG "Defaults changed (the number-changing release)", last table row and "Not flipped" -->

Not changed by this release: `integrator='esdirk43'` stays opt-in; the
MOSFET / IGBT helpers keep their own `form`; `compute_dc_op` keeps
`device_path='legacy'`; `add_igbt(reverse_blocking=...)` keeps its 2.x default
(False, with a `FutureWarning`, unless `V_ce0 > 0`), and the YAML
`induction_motor` keeps `model: observer` (`model: mna` is opt-in).
<!-- src: RELEASE_MAP_2026-12-01.md section 1 "Not flipped"; owner decision 2026-12-02 (number-changing tasks 3.6 / 3.7 not flipped) -->

### Available as an option, not a default

Three candidates were rehearsed as defaults and stay opt-in (owner decision
2026-12-02). Each is a keyword you pass; nothing changes if you do not.
Costs are from the per-option split (one LTO build, 5 interleaved rounds,
instructions; "alone" = on top of the 2.x defaults; "removed" = the saving
when it was taken out of the rehearsed set, which still held the other one).
<!-- src: RELEASE_COST_SPLIT_2026-12-01.md, tables "Fixed engine", "trbdf2", "Exact engine", "Not measured" -->

| Option | What it does | Cost | Measured benefit |
|---|---|---|---|
| `mode_selection='auto'` | The complementarity solve (`'lcp'`) on `pwl` and the exact engine where it applies; the settle elsewhere and on `trbdf2`; the reason is in `result.diagnostics['mode_selection_auto']` | `pwl` per step: +11.2 % (buck) / +8.9 % (vsi) alone, −12.2 % / −11.0 % removed; `trbdf2`: within ±0.4 % (it resolves to the settle); exact per run: +26 % (`buck_ccm`), 0.0 % (`bridge3`), +10.6 % (`active_clamp_forward`) alone | Nothing measurable on these cases; on `vsi_pwl` with the restart rule and the split it raises the largest error from 1.3e-8 A to 1.4e-6 A. What it buys on stuck-mode circuits was not measured. |
| `form='branch'` (`add_switch`, `add_diode`; YAML `form: branch`; `switch_form='branch'` on `load_yaml_*`) | An ideal switch / diode is a branch with its own current unknown (`R_on` default 0) | `pwl` per step: +0.7 % (buck) / +25.5 % (vsi) alone, −7.9 % / −26.5 % removed; `trbdf2` per step: +22.5 % (buck) / +20.2 % (bridge) alone; exact per run: +22 % / +41 % / +6.2 % alone | Every measured error identical with and without it (to 3 digits). |
| `engine='exact'` instead of `engine='auto'` without `dt` | `'auto'` without `dt` stays on `trbdf2`; pass `engine='exact'` (or call `pulsim.exact_route`) for the exact engine | not measured (every case of the split names its engine) | not measured |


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

- `mode_selection='auto'` (opt-in; the default stays the settle) resolves to the complementarity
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
  <!-- src: CHANGELOG "### Fixed" (last entry of 3.0.0), first bullet -->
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

- Exact engine, default mode selection (the settle): a flyback lost its
  magnetising energy at every turn-off (the secondary diode stayed OFF;
  v_out 0.000 V). It now reads 16.3650910 V against 16.3650913 V from the
  fixed engine with the restart rule; `mode_selection='auto'` gives the same
  bits. <!-- src: CHANGELOG "Fixed (numbers change): the exact engine's default selector kept a flyback's secondary diode OFF at the gate-off" -->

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

- [ ] **The seven default flips** above: numbers move, some calls refuse
      (undriven switches).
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

- **`trbdf2` stage solves of a probe-sized step**: the post-edge and landing
  rows are now refined by default (node KCL 3.1e-5 A → 9.1e-16 A on a 20 mH,
  2.5 A diode bridge), but the two stage solves of a step that is itself
  probe-sized are not: up to 1.2e-7 A of 24 A on the three-phase VSI golden.
  `TrBdf2Options::refine_probe_solves` refines them too (+16 to +21 % on the
  circuits whose steps are nearly all probe-sized).
  <!-- src: docs/known-limitations.md "On default options: probe-sized rows on the variable-step engine" -->
- **Restart rule, the step after a C_oss collapse**: the reader rebuilds the
  post-collapse row (the engine does not export it); where the next step has an
  event the row is that step's end state. The PSFB reference's switching
  energies meet the exact truth's trapezoid within 3.2e-3 at `dt` = 10 ns (S3
  read about −10 % before the fix that is in this release).
  <!-- src: docs/known-limitations.md "Restart rule, the step after a C_oss collapse"; re-measured 2026-12-03 on main: S3 −1.8e-3 at 10 ns, −4.4e-4 at 5 ns (rule alone); triage with the full release set: S3 −1.47e-3, S4 −2.36e-3 -->
- **A fast relaxation on a piece too short for its mode**: the overshoot the
  DCM buck stored after a turn-off is fixed (25.52 V → 24.00 V at `dt` = 2 ns,
  24 V input). Still open: the row at the end of the short piece itself can be
  up to 2.6 V off the exact engine, and 16 of 191 step sizes from 0.5 to 10 ns
  still store up to 24.66 V on that row.
  <!-- src: docs/known-limitations.md, "A located diode turn-off with the split", "Still open" -->
- **Located turn-offs in circuits with coupled windings or refreshed devices**
  (Newton devices, IGBT tail, C_oss, machines, saturable cores) are not moved to
  the crossing; each is counted in `result.counters["restart_crossings_unmoved"]`.
  Plain diode circuits can leave some unmoved too, and how many is decided at
  round-off: on a single-phase bridge (`dt` = 1 µs, 40 ms) 2 to 6 crossings stay
  unmoved over parameter changes of 1e-12 relative.
- **Two diodes turning on at one instant from a node held only by leakage** are
  located within one step on the fixed-step engine, not within its usual 1e-8 s:
  on that bridge the first diode is recorded 9.05e-8 s early and the second up to
  4.4e-7 s late (`dt` = 1 µs; every single-diode commutation within 4.3e-9 s;
  2.58e-9 s with `mode_selection='auto'`). The exact engine and `trbdf2` do
  not have this.
  <!-- src: python/tests/test_recorders.py::test_event_rows_against_the_bridge_truth[pwl, pwl-rule]; fuzz of 8 bridges at 1e-12 relative, 2026-12-05, on fc3748bc with the rule and split explicit; docs/known-limitations.md -->
- **Restart rule, recorders**: in-loop integrals and the stored-array
  trapezoid differ on a restart step (both close to the truth; documented
  bound).
- **Exact engine output rule**: the first line after an event can exceed the
  rule (closed-loop units sit at the promise, about 1.0); a thermal summary read
  from stored samples depends on the output grid.
- **Exact engine**: the 2.1 notes listed twelve paralleled bridges and the
  phase-shifted full bridge as not running. Re-measured on this branch
  (2026-12-03): twelve paralleled three-phase bridges run (2 ms, both diode
  forms), and the PSFB reference with switch capacitances runs (it is the
  truth run of the soft-switching tests). Not re-measured: the PSFB in ideal
  form. <!-- src: test_mode_lcp._paralleled_bank(12) on engine='dsed'; test_soft_switching_kpi.py "dsed" baseline -->
- **Fixed engine, `mode_selection='auto'` (opt-in), paralleled bridges**: a crossing located within
  about 1e-12 s of the step end can still leave a bad second piece (2 of 20
  shifted five-bridge runs at dt 5e-8).
  <!-- src: CHANGELOG "Fixed: mode_selection='lcp' / 'auto' on engine='pwl' reverted a located diode crossing on its leftover", "Still open" -->
- **Open in 3.0** (the split is on; each passes with the
  restart rule off, as on 2.x; pinned as non-strict expected failures):
  the conductance and branch forms of the same bridge differ by 1.86e-4 V at
  t = 23.7 ms. Closed before the release: the
  split-object run stopped at 7 controller periods (was 5.07e-4 V off), the
  floating bridge's diode held OFF 13.5 mV above `V_th`, the floating
  bridge's D2 / D4 peak current (was 0.46 % low at dt = 1 µs; now 466.67 A on
  both bridges), and the phase-shifted full bridge's spurious mask-cycle
  warning with every gate off.
  <!-- src: test_branch_form_switch.py xfail reason; test_diode_state_reconstruction.py::test_bridge_with_floating_dc_side_resolves_through_ground, re-measured 2026-12-03 -->
- **Variable step (`trbdf2`), a capacitor loop closed by a gate**: a gated
  switch that closes a loop of unequal capacitors still stores the jump as a
  row (C1 = 1 µF at 10 V, C2 = 3 µF at 2 V: row 1 reads i(S) = −5.79e6 A),
  and so does a diode turn-on that falls within about 1e-14 s of any gate edge
  in the circuit. The charge and energy are in `res.reinit_records`; skip that
  row when you read a peak. A diode turning on by itself onto a capacitor no
  longer does this.
  <!-- src: docs/known-limitations.md "On `trbdf2`, an ideal diode switched by a gate onto unequal capacitors" -->
- **Fixed engine, the right limit next to a node set fed only by inductors**:
  that row can be off by up to min(ε/τ, 1e-6·G_max/G) of the row (τ the time
  constant through the member's series resistance) when the circuit has a much
  larger conductance or current somewhere else: the check that decides whether
  to refine the row looks at the whole circuit. By arithmetic, not a run: about
  3e-5 of the row through 10 Ω next to a 10 mΩ ESR on a 400 V bus. On the
  circuits measured it is below the step's own error.
  <!-- src: docs/known-limitations.md "The fixed engine takes an event closer than ..." (batch 100 paragraph) -->
- **Exact engine, a diode that carries only leakage next to another diode's
  turn-on**: on a three-phase bridge the engine turns D6 off at D2's turn-on
  (5.0000003 ms), 1.35 µs before its own turn-off (5.0013509 ms), with every
  mode selection. D6 carries leakage-level current there.
  <!-- src: python/tests/test_exact_settle_decisions.py, strict expected failure "release finding F5 (c)" -->
- **Exact engine, a very fast parasitic mode in a run with no gate edge**:
  whether it is resolved or projected away at the start depends on the run's
  length (a 0.1 ns RC is projected in a 1 ms run and resolved in a 10 µs one).
  A projection is recorded in `res.reinit_records` (`start_projection`).
  <!-- src: python/tests/test_release_findings_f3.py, strict expected failure "open (group F, item 6)" -->
- **External devices under the restart rule**: an external Lauritzen diode and
  the built-in one differ by 8.9e-9 of scale from the first step (1.5e-11
  without the rule): the consistent start is solved once for a stateful kind
  and once for an internal unknown.
  <!-- src: python/tests/test_external_device.py, strict expected failures "release finding F-Y-8" -->
- **A controller written in Python that feeds the circuit through `b_extra_fn`**
  (`step_observer` computes an output each step, `b_extra_fn` applies it): the
  engine reads `b_extra_fn` as a function of time. A plain fixed step applies
  the mean of the last two outputs; the three restart steps after any
  discontinuity in the circuit read the new output for the whole step, a
  half-step shift for three steps. Most loops do not notice: of the 13
  example scripts built this way, the 7 others the examples guard pins keep
  their claims, `run_im_direct_online_start.py` prints the same digits,
  `run_bldc_6step.py` moves by 0.06 % in mean speed and `run_pmsm_foc.py` in
  its last printed digit; `run_mmc_cascaded_pi.py` and
  `run_mmc_three_phase_dc_ac.py` were not compared. A sliding-mode observer
  does notice: `run_pmsm_foc_sensorless_smo.py` reads a speed-estimate spike of 1.12 %
  of ω after each load step against 0.32 %, and passes
  `discontinuity_restart=False` for that reason. Declaring a jump at every step
  (`b_extra_next_jump`) is not a cure (1.20 %, spread over the run).
  <!-- src: python/tests/test_b_extra_and_branch_index_contract.py, strict expected failure "open (3.0.1)"; examples/scripts/run_pmsm_foc_sensorless_smo.py comment; measured 2026-12-05 on 3.0.0, the plant sub-stepped 4x and 16x gives 0.323 % under both default sets -->
- **`trbdf2` at `rtol` 1e-7 or tighter, a saturable inductor forced into series
  with a linear one by a switch**: on some round-off draws the run refuses
  with `NewtonRoundoffBudgetExceeded` (2, 9, 23 and 17 of 200 draws at 1e-7,
  1e-8, 1e-9 and 1e-10 with the parameters moved by 1e-12; none at 1e-6 or
  the default, none on `esdirk43`). The same script can therefore run on one
  platform and refuse on another: this release's CI refused at 1e-9 on
  Windows only. Not new (the tree of 2026-12-01 gives the same rates); a run
  that completes is right (within 4.61e-4 A of the exact 0.908907 A).
  <!-- src: python/tests/test_release_findings_fs5.py::test_saturable_cut_set_opened_by_a_switch, non-strict expected failures; p3-simulation/.scratch/ex/fix/cutset_fuzz.py, cutset_fuzz2.py, measured 2026-12-05; CI run 47507947603 -->
- **Fixed step with a dead time shorter than `dt`**: the dead-time voltage
  loss is overstated under the new defaults, with no warning (2.x understated
  it). Tutorial 04's three-phase bridge with a 0.5 µs dead time loses 4.41 V
  of `V_ab` fundamental (converged; 4.40 V on `trbdf2`); `dt = 2 µs` reads
  12.16 V, `dt = 1 µs` 7.00 V, `dt ≤ 0.5 µs` 4.39–4.42 V; 2.x defaults at
  2 µs read 3.40 V. Use `dt` at or below the dead time, or `trbdf2`. The cause
  is not diagnosed.
  <!-- src: docs-reread/.scratch/reread/mine/vsi_dead.py, vsi_dead2.py, measured 2026-12-05 -->
- **Variable step (`trbdf2`) without `dt`, a forward converter with coupled
  windings driven by an opaque `switch_fn`**: the run holds the rectifier diode
  in the wrong state and says so in a `RuntimeWarning` (1677 samples); V_o
  reads 8.49 V at `rtol` 1e-5 against 4.477 V. Unchanged from 2.x. With the
  example's `dt` passed the same engine reads 4.47693 V, the exact engine's
  value.
  <!-- src: measured 2026-12-05 on 3.0.0 and on a build with the 2.x defaults (fc3748bc): projects/converters/forward, simulate_forward with engine='trbdf2' -->
- **Integrals you take yourself over stored samples**: with the event split a
  diode can turn on inside a step, and `res.times` keeps the step ends only. A
  plain `np.trapezoid(res.i("D1"), res.times)` then misses part of the first
  step of each conduction interval: on a 325 V / 50 Hz bridge with a 1 mΩ
  source the charge reads +0.61 % at dt = 1 µs and −0.055 % at dt = 0.1 µs
  (2.x closed to 1e-11 there, with the peak current 25 % low).
  `device_loss_summary` is exact (3e-11); `pulsim.with_event_limits(res)`
  reads 3.3e-4 and 8e-7. Pass the result instead of arrays:
  `pulsim.time_average(res, "i(D1)")` / `pulsim.time_rms(res, ...)` (= `res.avg` /
  `res.rms`) integrate each step as the engine took it (−6.5e-10 at 1 µs), and
  `pulsim.steady_state_stats(res, name, ...)` reads its mean / RMS the same way.
  <!-- src: measured 2026-12-03 on this branch, the circuit of test_bridge_with_floating_dc_side_resolves_through_ground -->

## Cost

The new defaults cost more. Instructions around `simulate()`, min over 3
calls per process, medians over 9 interleaved rounds, LTO packages. "Before" is
the same code with the 2.x defaults; the release set is the rehearsed set
minus `mode_selection='auto'` and minus the branch form, which stay opt-in.
The four `pwl` / `trbdf2` rows were measured on 2026-12-05, the three
exact-engine rows on 2026-12-01 (sources below the table).

| Case | Engine | Before | Change | Steps |
|---|---|---|---|---|
| `buck_pwl` | `pwl`, per step | 3040 instructions | **+38.4 %** | 20000 (unchanged) |
| `vsi_pwl` | `pwl`, per step | 4622 instructions | **+24.3 %** | 100000 (unchanged) |
| `buck_trbdf2` | `trbdf2`, per step | 11468 instructions | +0.4 % | 3291 (unchanged) |
| `bridge_trbdf2` | `trbdf2`, per step | 13136 instructions | +0.5 % | 1203 (unchanged) |
| `buck_ccm` | exact, per run | 14.8 M | **+496 %** | 410 (rows 411 → 3558) |
| `bridge3` | exact, per run | 2209 M | **−37 %** | 40009 (rows 40010 → 3669) |
| `active_clamp_forward` | exact, per run | 384 M | **+1311 %** | 1950 (rows 1951 → 63340) |

<!-- src: the exact-engine rows: RELEASE_COST_SPLIT_2026-12-01.md "Exact engine" output-rule row (rows), "Plain-language summary" (changes); RELEASE_MAP_4_2026-12-01.md section 4 (exact 2.x values). The four pwl / trbdf2 rows: the paragraph below -->

The four `pwl` / `trbdf2` rows: the integration head (fc3748bc, its own
defaults, the 2.x ones) against this release branch (0d3bbcb6), LTO packages
of both, 9 interleaved rounds, a byte copy of the base as control (within
+0.08 %): `buck_pwl` +38.35 %, `vsi_pwl` +24.32 %, `buck_trbdf2` +0.37 %,
`bridge_trbdf2` +0.51 %. The rows of 2026-12-03 (+38.0 %, +23.7 %, +0.41 %,
+0.53 % on older bases) agree to within 0.6 points.
<!-- src: p3-simulation/.scratch/m858/cost9/cost9_raw.txt (table rows "T"), med.py (2026-12-05) -->

Two accuracy repairs of `trbdf2` are on in every run (not options): the
diode right limit is the state at the event instant, and the probe-sized
trapezoidal rows keep node KCL. They are in both columns above. Against the
code before them (bd8f121c with its 2.x defaults), the release branch costs
+4.0 % per step on `buck_trbdf2`, +1.8 % on `bridge_trbdf2` and +9.3 % on the
three-phase inverter (`vsi_trbdf2`), the worst case; with the 2.x defaults
the same code reads +3.6 %, +1.2 % and +9.2 % (this span also holds the
other merges up to fc3748bc). Of 344 `trbdf2` golden and reference cells
(three mode settings), 123 change: 76 only in the stored right limits, 46 in
the trajectory, 1 only in a counter.
<!-- src: p3-simulation/.scratch/m858/cost9/cost9r_raw.txt (rows "R"; bd8f121c built with the 8754372b compile fix); cell counts: CHANGELOG [3.0.0] "engine='trbdf2''s diode right limit is the state at the event instant ..." -->

The fixed engine's right limit next to a node set that only inductors feed
(part of the restart rule) was made cheaper before the release. With the
release options set explicitly on the integration packages, its whole line
(6c97ca01 → fc3748bc, which also holds the `trbdf2` ideal-diode-onto-capacitor
change and its mode-selection scale) costs +0.25 % per step on `buck_pwl`, +0.42 % on
`vsi_pwl`, and with the restart rule alone +0.09 % on the half-bridge
transformer and +0.16 % on the forward converter.
<!-- src: p3-simulation/.scratch/m858/cost9/cost9_raw.txt (rows "H", REL=1 in instr_rel.py: discontinuity_restart, enable_substep_state_correction, device_path='interface', control_tick='state'; hbt / fwd: the rule only) -->

A level-1 MOSFET or IGBT whose gate is driven by a ramped pulse source costs
much more than the table says. Inside each gate ramp the restart rule cuts
every piece into `2^max_dt_halvings` sub-steps (64 at the default 6), because
the gate itself creates the fast mode there and no probe can read its rate
(documented in `docs/known-limitations.md`, counted in
`counters["restart_gate_ramp_caps"]` and `["restart_substeps"]`).
`examples/scripts/run_boost_realistic_igbt.py` (2 µs ramps, 20 kHz, 200 000
steps) takes 79 990 such pieces, 5.04 million sub-steps, and runs in 44 s
instead of 0.2 s for the simulation alone (the whole script 45 s instead of
3.5 s, peak memory 907 MB instead of 179 MB). That is what buys its number:
V_out 19.7511 V, the value `trbdf2` at `rtol` 1e-7 and the 2.x defaults at
dt/16 give (19.751 V), against 19.618 V with the rule off. With
`max_dt_halvings=3` the same run takes 0.5 s and reads 19.672 V (the ramps are
not sub-stepped below 6). A circuit with another Newton law is not
sub-stepped this way: the same boost with a saturable inductor takes 0.5 s and
reads 19.675 V against 19.750 V (`trbdf2`; 19.616 V with the rule off).
<!-- src: measured 2026-12-05 on 3.0.0 (macOS): boost_realistic_igbt.yaml and boost_saturable_inductor.yaml through simulate() under both default sets, counters read from the result -->

In plain terms: a fixed-step run takes about 1.25 to 1.4 times the
instructions it took; a variable-step run about the same as on this code with
the old defaults, and up to about 9 % more than before the two `trbdf2`
repairs; an exact-engine run anywhere from about a third less to about 14
times the instructions, following the number of rows the output rule stores.
`output_rtol=0` gives back the exact engine's 2.x rows and cost.

### Cost by option

Each default alone on top of the 2.x defaults (per step on `pwl` and
`trbdf2`, per run on the exact engine). Within ±1 % is the measurement
floor. This table is the 2026-12-01 measurement, on an earlier base than the
totals above: its columns add up to that day's totals (+36.6 % and +22.8 %)
within the floor, not to today's. The options that stay opt-in are costed in
[Available as an option](#available-as-an-option-not-a-default).
<!-- src: RELEASE_COST_SPLIT_2026-12-01.md tables "Fixed engine", "trbdf2", "Exact engine" -->

| Case | restart rule | restart rule + split | `device_path='interface'` | `control_tick='state'` | `undriven='refuse'` | uniform rules | output rule |
|---|---|---|---|---|---|---|---|
| `buck_pwl` | +27.4 % | +36.9 % | −0.8 % | +0.1 % | +0.1 % | −0.2 % | n/a |
| `vsi_pwl` | +9.3 % | +23.2 % | −0.6 % | −0.1 % | −0.2 % | −0.1 % | n/a |
| `buck_trbdf2` | n/a | n/a | within ±0.4 % | within ±0.4 % | n/a (2.x refuses too) | within ±0.4 % | n/a |
| `bridge_trbdf2` | n/a | n/a | within ±0.4 % | within ±0.4 % | n/a (2.x refuses too) | within ±0.4 % | n/a |
| `buck_ccm` (exact) | n/a | n/a | n/a (refused on exact) | within ±0.3 % | within ±0.3 % | within ±0.3 % | +496 % |
| `bridge3` (exact) | n/a | n/a | n/a (refused on exact) | within ±0.3 % | within ±0.3 % | within ±0.3 % | −37 % |
| `active_clamp_forward` (exact) | n/a | n/a | n/a (refused on exact) | within ±0.3 % | within ±0.3 % | within ±0.3 % | +1311 % |

What they buy: the restart rule and the split carry the fixed engine's
accuracy (`buck_pwl` v(out) max error 2.4e-2 → 3.1e-6 V; `vsi_pwl` i(La)
1.5e-2 → 1.3e-8 A; the rule alone fixes buck, the split fixes vsi). The
output rule turns switched nodes drawn wrong by up to their full swing (24 V
on `buck_ccm` v(sw), 122 V on `active_clamp_forward`) into plots within 1e-5
of range. The other four change no measured number.

On diode bridges the settle (the default mode selection) with the conductance
form costs a few more event factorisations than the rehearsed set with
`mode_selection='auto'` and the branch form: the single-phase bridge 6 event
builds / 291 cache hits / 172 refactorisations (2026-12-05) instead of
3 / 283 / 160 (2026-12-02), the three-phase rectifier 13 event builds instead
of 12. The single-phase bridge's counters are decided at round-off: over 13
parameter changes of 1e-12 relative they read 5 to 7 builds, 291 to 300 hits
and 171 to 177 refactorisations, their sum 469, 474 or 479, the same span
before and after the kept split piece became the backward-Euler solve (40
changes on 3.0.0: hits from 290, the same three sums). The counter gate
bounds that sum at 479. The
three-phase rectifier's 96 counted commutations equal the exact engine's event count on the same run (2.x
counted 54, missing most commutations of three diodes).
<!-- src: benchmarks/manifests/perf_counters.yaml diode_bridge_rectifier / three_phase_diode_rectifier pwl notes (2026-12-02); 6 / 291 / 172: benchmarks/tools/counters.py count("diode_bridge_rectifier", "pwl") on 0d3bbcb6 (2026-12-05); the 13-draw span: p3-stepper/.scratch/kp/cfuzz.py on the fc3748bc and 62718032 packages with the rule and split explicit (2026-12-05) -->
<!-- src: RELEASE_COST_SPLIT_2026-12-01.md "Fixed engine" table last column, "What the output rule buys" -->
