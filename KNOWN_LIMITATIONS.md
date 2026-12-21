# Known limitations carried into v1.3

> **For Pulsim 2.0, read [`docs/known-limitations.md`](docs/known-limitations.md).**
> It lists the limitations re-verified on 2.0, each with its measured
> effect and a workaround. This file is the 1.3 catalogue. Its sections
> were not re-verified for 2.0, except two. The "Transient engines
> (2.0)" defects still reproduce on 2.0 (the chatter one no longer with
> the Unreleased defaults: see its section); the chatter circuit aborts at 20, 10,
> 5 and 2 ns and runs at 50 ns, 2.4 % low. Its Shockley workaround is a
> model change: the output falls by 16.6 %. Two entries are out of date: `.subckt`
> is now flattened, and since 1.4.0 the AC sweep has factorised with
> the in-house `PulsimComplexSparseLuSolver`, not `Eigen::SparseLU`.
> `add_nonlinear_diode` is retired (its law sources power below
> `V_F0`); see the 2.0 page.

This file catalogues every gap we knowingly ship in **pulsim 1.3.0** —
deliberately deferred work, partial implementations, and features whose
roadmap is open in [`openspec/changes/`](openspec/changes/). Use it as the
honest companion to [`CHANGELOG.md`](CHANGELOG.md): the changelog says
what's *in*, this file says what's still *out*.

The list is organised by area. Each entry links to the tracking artefact
(OpenSpec proposal, task ID, or follow-up plan) so the next contributor
can pick it up without re-discovering the context.

---

## Post-hoc analysis

### Event losses inside the transient: fixed-step engine only

`CircuitBuilder.set_device_losses` (add-in-kernel-event-losses) reads
`E_on` / `E_off` / `V_on` tables inside the `pwl` time loop and heats a
thermal node; `trbdf2` does too. `dsed` books the energies at a fixed `Tj=`
and refuses a junction / heat node, a `V_on` table and time-varying sources by
name; `bdf1` refuses a loss port by name. `periodic_steady_state` by shooting (pwl / trbdf2)
refuses one too: each period is a fresh run. The
event energy is not drawn from the circuit, `T_j` does not change the
device, and a resumed run drops the heat still pending at the split
(pinned by `test_loss_port_seams.py`). A `Circuit` with a loss port
cannot be written as YAML or pickled (refused by name, so
`sweep(circuit, backend="process")` refuses too); `with_value` and
thread sweeps carry the port, and `value_hash` does not cover it. See
`docs/known-limitations.md` and `docs/losses-and-thermal.md`.

### Per-device loss reporting — sub-step transient resolution

`pulsim.device_loss_summary(builder, result)` walks every
**resistor**, **inductor**, **ideal-switch** and
**switched-diode** branch and reports `i_avg`, `i_rms`, `i_peak`,
plus `P_avg`/`E_total`. The switch path requires the caller to
forward the same `switch_fn=` that drove the simulation. The
diode path infers the conducting interval from the node-voltage
drop and `V_th`. PSIM-style datasheet annotations are accepted:

* `diode_specs={"D1": {"Q_rr": ...}}` or
  `{"E_rr_ref": ..., "V_R_ref": ...}` — reverse-recovery energy
  per turn-off event, accumulated from
  `SimulationResult.commutation_events`.
* `switch_specs={"M1": {"E_on_ref": ..., "E_off_ref": ...,
  "V_ref": ..., "I_ref": ...}}` — MOSFET/IGBT turn-on / turn-off
  energy scaled linearly by the (V_blocking, I_load) at each
  switch_fn edge.
* `core_loss_specs={"L1": {"material": "N87", ...}}` —
  Steinmetz / iGSE inductor core loss from `pulsim.magnetic`.

`pulsim.device_thermal_summary(builder, result, thermal_specs=...)`
pipes the same loss data through a per-device Foster network to
produce `T_j(t)`.

What is **still not** covered post-hoc:

* **In-sim switching-transient waveforms** (nanosecond V/I overlap
  at the switching edge) — the kernel's discrete trap step doesn't
  resolve sub-dt transitions, so the on-state `i_SW` and the
  off-state `v_SW` are interpreted as block-averaged samples.
  The PSIM-style annotation captures the right *energy*, not the
  *instantaneous* trajectory. For waveform-level accuracy on a
  given event, drop the dt to ≪ T_sw or use a sub-step model.

**When LossAccumulator still helps.** A state-aware
`step_observer` calling `LossAccumulator.add_sample(P_cond, dt)`
+ `add_switching_event(E_sw)` remains the right tool when you
need per-event energy bookkeeping driven by a custom datasheet
curve (e.g. `E_on(I, T_j)`) that doesn't fit the
linear-scaling `*_specs` shape.

---

## Schematic renderer

### Default backend and layout quality

`pulsim.schematic.render(builder, path)` uses the pure-Python layout
path by default: a topology template when a recogniser matches (RC /
RL / RLC filters, buck with `add_switch` + `add_diode`, flyback,
half-bridge, phase-shift full bridge, ...), force-directed placement
otherwise. Until 2.0.x the default was the `python_native` ELK backend,
which raised `AttributeError` on every 2.0 `CircuitBuilder` (0 of 25 v2
examples rendered); it is opt-in now (`PULSIM_SCHEMATIC_BACKEND=python_native`,
needs Node.js and `elkjs`) and was not exercised end to end when the
default changed, because no elkjs was installed.

Limits measured on the 25 v2 examples (all render to SVG):

- 9 of them match a template and lay out like a textbook drawing. The
  other 16 (MOSFET-with-body-diode bucks and boosts, three-phase
  stages, the op-amp LDO, ...) go through force-directed placement:
  symbols can overlap and a switch symbol's leads do not always touch
  its wires. Treat that output as a connectivity sketch.
- PNG needs `cairosvg` and the cairo C library; without the library an
  `ImportError` names it (the SVG is still written).
- The Tier-2 topology classifier calls the Anthropic API when
  `ANTHROPIC_API_KEY` is set, unless `PULSIM_LLM_LAYOUT_HINTS=0`.

### Per-cell position hints

Superseded in 3.1.0: `CircuitBuilder.set_position(name, layer=, slot=, x=, y=)`
and the YAML `position:` block give the native backend placement hints
(`docs/schematic-rendering.md`). The text below describes 1.3 to 3.0.

`pulsim.schematic.render(...)` no longer exposes a `position_hints=`
keyword. The previous prototype always raised `NotImplementedError`
when a non-empty dict was passed — neither the deprecated `netlistsvg`
backend nor the new `python_native` backend ever shipped a working
implementation. v1.3 removes the dead kwarg so the public surface
matches what actually works (auto-layout only).

**Why the prototype never landed.** netlistsvg 1.0.2's `--layout` flag
has two real upstream bugs documented in the
[`add-schematic-position-hints`](openspec/changes/add-schematic-position-hints/)
analysis: the Promise path renders into `undefined` when `elkData` is
supplied, and overriding `(x, y)` on cells without recomputing the
cached edge `sections` produces tangled wires through empty space.

**Roadmap.** The full topology-aware renderer (template library +
LLM-assisted classification + constraint-aware ELK layout) is tracked
as [`add-schematic-renderer-v2`](openspec/changes/archive/2026-12-11-add-schematic-renderer-v2/)
(archived 2026-12-11); its open follow-ups (the ELK default, an end-to-end
`elkjs` run, the examples that match no template) are task 12.14 of
[`add-ai-usage-guide`](openspec/changes/add-ai-usage-guide/tasks.md).

---

## SPICE importer

`pulsim.spice_to_builder` parses the everyday subset — `R`, `C`, `L`,
`V` (DC/SINE/PULSE), `D`, `M` — and the standard engineering suffixes.
The intentional gaps for v1.3:

* ~~`.subckt` / `.ends` — subcircuit definitions are recognised in the
  lexer but not flattened into the builder.~~ Flattened since then
  (checked on 2.0: an `X` instance of a one-resistor subcircuit loads
  its node as expected).
* `Q` (BJT) / `J` (JFET) — device models are not implemented.
* `K` — coupled inductors are deferred until the magnetics layer
  exposes a stable Python-facing mutual-inductance helper.
* `.param` expressions — only numeric assignments; algebraic forms
  (`{R*2}`) raise.
* Behavioural sources (`B`, `E` with expressions) — not parsed.

For complex netlists, the YAML loader (`pulsim.load_yaml_file`) or
hand-built `CircuitBuilder` is the recommended path.

VDMOS cards keep their charge since add-power-mosfet-datasheet-device
(CGS, CGDMAX/CGDMIN/A, CJO/VJ/M, TT, RG → `add_power_mosfet`); still
dropped: subthreshold conduction (KSUBTHRES), FC linearisation, and BV
when TT makes the body diode Lauritzen. `charge="drop"` restores 2.0.

---

## MMC stack (Phase 20)

| Layer | Status | Notes |
|---|---|---|
| L0 — averaged arm | ✅ shipped + cross-validated against Sousa (2022) Cap 4.3 / 5 |
| L1 — discrete multilevel arm (PS-PWM, IPD) | ✅ shipped |
| L2 — SM-equivalent (dead-time + min-pulse-width) | ✅ shipped |
| L3 — detailed per-SM with balancing | ⚠️ shipped but slow; full O(N_sub²) sort each step |

The L3 layer is correct but not optimised for large submodule counts.
For N_sub ≥ 16 prefer L2 with a separate balancing observer until a
faster sort path lands.

---

## M3C converter (Phase 22)

The M3C project ships the heuristic Fast-SVM selector **and** the
Dead-Beat Predictive Controller (DBPC) introduced in Phase 22.13. They
target different operating regimes:

* **Heuristic SVM + cost-function selector** (default) — fast, works
  for f_out ≠ f_in, validated against Gili (2024) Tab. 16.
* **DBPC** (`m3c_dbpc.py`) — recommended when f_out crosses f_in (the
  Phase 22.14 motor-ramp scenario) or when capacitor pre-charge
  matters (Phase 22.15). Heavier per-step cost, but produces lower
  capacitor ripple at the f_out ≈ f_in singularity.

Pick the controller per-application; both are public API in v1.3.

### Input-side current + capacitor outer loop

The Phase 22.8/22.9 input-side dq controller and capacitor outer loop
are shipped as closed-loop infrastructure, but they are tuned for the
Tab. 16 operating point. Other operating points (large f_in/f_out
ratios, weak grids) need re-tuning; reproducible PI presets ship with
the DBPC variant instead.

---

## Sparse LU stack

### Complex-scalar path

`pulsim::sparse::PulsimSparseLuSolver` covers every real-scalar path
in production. The AC small-signal sweep
(`pulsim::analysis::mna_sweep`) is the **only** remaining call site
using `Eigen::SparseLU<std::complex<Real>>` instead of the in-house
solver. The directive is to drive that last third-party LU out of
production code paths.

**Roadmap.** Templating `PulsimSparseLuSolver` on `Scalar` is tracked
as [`add-pulsim-complex-sparse-lu`](openspec/changes/add-pulsim-complex-sparse-lu/);
the Gilbert-Peierls + path-based partial-refactor algorithms
generalise to `std::complex<Real>` with no algorithmic change.

### Runtime integration of `solve_rank1`

The path-based partial-refactor fast path is exposed at the
`PulsimSparseLuSolver` level and exercised by the benchmark suite,
but the Layer 5 `run_transient` driver does not yet call
`solve_rank1` for single-bit Gray-code switch transitions. Wiring
that integration is tracked as `add-pwl-rank1-runtime-integration`
(TBD — see CHANGELOG § 1.3.0 *Not changed*).

### First visit of a switch state: full factorisation

A lazy cache factorises every newly visited mask in full, on the
shared symbolic analysis. Tier 2 of `update-linear-time-assembly`
(`partial_refactor` on the nearest resident mask's factor) was
measured on 2026-11-13 and not landed: on the switched ladder most
single-switch flips exceed the 0.6·n path gate and the first visit got
slower. Tier 3 (stored reciprocal pivots, 1.2× on the triangular
solve) is held until the TR-BDF2 step grid stops amplifying last-bit
differences beyond the 1e-9 gate. See that change's DECISIONS.md,
items 13–14.

---

## LiveScope GUI

LiveScope (`pulsim.scope.LiveScope`) ships with single-panel real-time
plotting, GIL release, and downsampling. The polish backlog —
multi-panel layout, cursors, channel statistics — is queued as
**task #145** (`LiveScope polish — multi-panel + cursors + stats`)
for the v1.4 cycle.

---

## Controlled and waveform current sources (2.x)

- Linear only: VCVS, VCCS, CCCS, CCVS and the gyrator have constant
  gains. There is no behavioural (expression) source, and SPICE `B`
  sources are refused. Use `b_extra_fn` or a closed loop for a
  nonlinear law.
- The piecewise-linear table is a current source only
  (`add_pwl_current_source`); there is no PWL voltage source.
- Engines: `pwl`, `trbdf2`, `dsed` and the DC operating point run all
  seven kinds. The AC sweep (`run_mna_sweep`) runs the four controlled
  ones; the waveform current sources are independent and add no AC
  excitation. `trbdf2` lands on table knots and pulse corners through a
  local step clamp, until `update-trbdf2-error-control` provides
  breakpoints.
- A YAML `pwl_current_source` `file:` path is relative to the working
  directory, not to the netlist, and is not echoed by `components()`.

## Magnetic networks (2.x)

- Gyrator–capacitor form only: no fringing, no core-shape library, and
  the in-loop loss is classical eddy loss (`add_magnetic_resistance`),
  the Jiles-Atherton loop (`add_hysteretic_permeance`) and Bertotti's
  excess loss (`add_excess_loss`, regularised below a flux rate `eps`:
  its sine loss is (3/4)·(eps/Û)² below the square-root law). No loss
  model is validated against measurement.
- A magnetic island without a node on `gnd` is refused; no tie resistor
  is inserted on a magnetic node.
- DC flux rows are linear: a saturable permeance on an internal
  magnetic node makes the DC operating point fail by name. `set_initial`
  ignores a saturable permeance without a warning.

---

## Transient engines (2.0)

### Which engine runs which device: one table, typed refusals

The kernel's capability table (`pulsim.engine_capabilities()`, mirrored
in `docs/known-limitations.md` and checked by
`test_engine_conformance.py`) decides which engine simulates which
device kind. Newton devices (smooth / Shockley / Lauritzen diode,
level-1 MOSFET / IGBT, saturable inductor, junction capacitor, PMSM) run
on `pwl` and `trbdf2` only; `dsed`, `run_transient_bdf1` and the kernel
AC sweep refuse them with `pulsim.UnsupportedError`. Before the table, a
junction capacitor on `dsed` / `bdf1` was silently absent (6.3186 V
instead of 1.0216 V). The retired `add_nonlinear_diode` is opt-in only
(`allow_non_passive=True`). Feature keywords an engine cannot honour
refuse the same way, with `feature` set to the keyword. Controllers
(`closed_loops`, `step_observer`) run on `pwl` and `trbdf2` only; `dsed`
refuses them.

### Switch-mask width: checked at the Python entry points and on `pwl`

A mask whose width is not `graph.num_switches` is refused on every
engine reached from Python and on the C++ `run_transient` /
`run_transient_bdf1`. The C++ `trbdf2` and `dsed` kernels
(`trbdf2_transient.hpp`, `dsed/scheduler*.hpp`) called directly from C++
do not check it yet; their Python bindings do.

### Ideal switch (branch form): opt-in, first slice

`add_ideal_switch` / `add_diode(form='branch')` solve the switch current
as an unknown, so `R_on = 0` and `g_off = 0` are representable. They
run on `pwl`, `trbdf2`, the exact engine and the AC sweep, not on `bdf1`
(`docs/known-limitations.md`, branch-form table). A mode that makes a state dependent (an
inductor opened by an ideal switch with `g_off = 0`, two capacitors
paralleled through `R_on = 0`) runs on `pwl` with
`discontinuity_restart=True` and on `trbdf2` (re-initialised by three
SDIRK(2,2) steps and recorded in `res.reinit_records`, the same record
on both); on `pwl` without the rule it is refused with
`feature='dependent_states'` (on `trbdf2` it also runs next to a
stateful device history since the release fix group D2; a nonlinear state
INSIDE the dependent set is still refused by name). On
`trbdf2` no diode crossing is located inside the re-initialisation step
itself (a diode left on its forbidden side is re-decided at the next
step's start; one that crosses and returns inside it is missed). The
re-initialisation step's size is the controller's previous proposal,
not error-controlled for the dependent states. The record takes
`d = K·x(t+h)`, so on `trbdf2` (h is the controller's step, not the
user's dt) Λ and ΔW also contain the source motion over that step when
the cut-set or loop holds a time-varying source. Both engines project
with a diagonal M (coupled windings in a cut-set are not handled). The
round-off floor of the error estimate is off on SDIRK steps, so it does
not apply to the three re-initialisation steps;
an island bounded only by open ideal elements (OFF ideal diodes
included: the gauge of D3 is not implemented) with `floating_node`; a
loop of closed ideal elements and voltage sources with
`ideal_voltage_loop`, with the same four fields on both engines.

### Fixed engine: first order after a discontinuity (by default)

`engine='pwl'` keeps the trapezoidal derivative across a gate edge, a
diode flip, a source jump and an inconsistent start: first order and a
Nyquist alternation after each event (buck CCM `i_L` error 1.18e-2 A
at T/50, order 1.00; DCM idle `v(sw)` alternating 0.48 / 26.1 V).
`discontinuity_restart=True` takes the step containing each one and the
next two as SDIRK(2,2) steps (1.17e-7 A, order 2.0; idle within 0.05 %)
and samples the gate at the step start. Off by default until the flip
of the migration plan.

Limits with the rule on:
- an edge off the `dt` grid stays first order unless
  `enable_substep_state_correction=True` splits the step at it (order
  2: RL edge +0.3 dt 1.01e-6 A at 2 µs; buck D = 0.4567 `v_C` 1.07e-6 V
  at T/50 instead of 8.08e-2 V). The split needs an edge oracle
  (`next_edge_after`): an opaque `switch_fn` is still taken at the next
  grid point (counted in `res.counters["unlocated_gate_steps"]`, one
  `UserWarning`);
- a `b_extra_fn` jump restarts, and with the split is split at, only
  when the callable declares it through `next_jump_after(t)` (RC step
  at 2.037 µs: order 1.97); undeclared ones stay first order;
- a step that needs the dt-retry ladder is re-taken without its
  interior events (the next step restarts on the new mask);
- the split is second order on the integrated devices (MLCC charge
  table, DC machine, controlled sources, pulse / sine / table current
  sources, diode with `V_f`: orders 1.9-2.0 to T/800, probe
  `split_devices.py`) but not on a power MOSFET switched through its
  gate: its channel crosses `V_T` between grid points, which is no
  event, and the run is not second order with the flag off, the rule
  or the split (identical with the edges on the grid);
- the event table keeps one factor per mask: the split's dt1 / dt2
  solves and the restart stages at 2γ·dt refactor the same entry in
  turn (VSI 10 ms at 1e-7 with the split: 2395 event refactors, 307
  ns/step against 252 with the rule alone);
- an MNA PMSM retries every fixed step at dt/2 with the rule on or off,
  so its steps are never split.
- a diode that turns off inside stage 2 of a restart step because of
  the SDIRK overshoot (dt/τ ≫ 1, a rectifier charging its bus) is
  re-tried as backward Euler from stage 1: that step is first order
  (bus within 1e-4 of the source peak, but 0.76 V max error vs trbdf2
  at dt/τ = 10, 0.36 V at dt/τ = 1).

Resolution diagnostics (`res.resolution`, `pulsim.ResolutionWarning`):
the truncation estimate covers linear capacitors and inductors only
(the stateful devices are seen by the ringing detector through their
node voltages and branch currents); it is skipped on steps whose
three-point stencil straddles a mask change, restart, split, retry or
built-in source jump (an undeclared `b_extra_fn` jump is not seen); it
is an estimate, not an error bound. Thresholds (1e-2; 1 % over four
steps) come from one prototype and five circuits. Cost with it on:
+5 % to +14 % ns/step (design gate: 3 %), so it is OFF by default
(`resolution_diagnostics=True` turns it on). With the shipped examples
under the example test's all-gates-OFF drive, six warn: buck,
buck_converter, stress_buck_switching (an inductor behind a 1e-9 S
switch rings at Nyquist: true), half_bridge_pwm and
stress_large_rc_ladder (truncation 0.67 / 0.056 at their dt: true), and
flyback (`T1.s` 1.27e3: the normalisation of a winding current that is
~0 everywhere — a false positive the 1e-3-of-kind floor does not
remove).

### DSED exact propagator: what is still numeric or refused

`engine='dsed'` steps a mask with constant sources exactly (tier 1
eigen, tier 2 Padé; `result.exact["masks"]`). A mask that passes
neither bound (tier 3: stiff and non-normal, e.g. a 1e12 Jordan block)
is refused by name (`UnsupportedError('dsed', 'cost')`) unless
`allow_implicit_segments=True`, which runs it on the old numeric path,
recorded with its reason (task 13.2); the implicit strategy hand-off
needs the unified stepper (task 2.4). Sine, PWM and pulse voltage
sources and sine / pulse / table current sources are exact (corners are
time events); a user `b_extra_fn` makes the mask numeric, refused as
`'source'` unless allowed. `integrator='bdf2'` is numeric throughout and
not refused. Without `dt` the exact engine samples every 10 µs (its step ceiling
`dt_max`; every `dt_max / 10` = 1 µs when the gate names no edge: no
`switch_fn`, or a plain callable without `next_edge_after`) plus its
events: exact at those instants, but a waveform interpolated between
them is not (pass `dt` for a finer output grid). Capacitor loops (parallel
capacitors) are refused by the extractor, so the charge-conserving
start for inconsistent `c0=` values is not reachable yet. Coupled
inductors stay refused (task 7).

**Two diode-mode guards on `dsed`.** The zero-band settle of the
exact-propagator slice can keep a diode ON through reverse current (or
OFF while forward-biased). The complementarity guard (default; see the
next section) judges every settled mode and repairs the wrong ones with
the LCP: the boost (12 V, 100 µH, 47 µF, 100 kHz, D = 0.5, 3 ms) with
V_th = 0 at 20 / 50 / 500 Ω and V_th = 1e-3 at 20 / 50 Ω now ends on
trbdf2 rtol 1e-10 (7 / 16 / 23 / 1 / 3 repairs), and the half-wave RL
rectifiers run right (2 and 1 repairs). The batch-4 stored-sample guard
stays: it checks every stored sample against the diode law and raises
`DiodeModeInconsistentError` (a `RuntimeError`, in
`pulsim._dsed_dispatch`); it is cheap and independent of the kernel.
Until the event-locator fix (integration batch 6b) it caught what the
kernel guard did not: the `V_th = 0` LC tank of
`test_double_crossing_inside_one_step_is_seen` returned v(k) = -5.18 V at
10 µs (trbdf2 and a DOP853 reference: 9.49998506 V); now dsed finds all
four edges and the end state of the reference. With the kernel guard on
in default mode it fired on no circuit of the test suite (batch 6b); it
names every case above when `MODE_GUARD = False`, and under
`mode_selection='lcp'` it catches the floating-bus bridge below. It reads
stored samples only, so a wrong mode shorter than one stored step is not
seen.

### Complementarity mode selection: dsed and pwl, not trbdf2

`mode_selection='shadow'` / `'lcp'` and the default-mode guard run on
`engine='dsed'` and `engine='pwl'`; `trbdf2` still decides with its
settle and refuses `'shadow'`/`'lcp'` by name (add-complementarity-mode-selection
task 4.2). On `pwl` they are not posed for a circuit with a Newton device
or a branch-form (ideal) diode (`'shadow'`/`'lcp'` refuse by name there;
the guard is off), nor with `max_event_iterations = 0`. A circuit with a
gated PWL device (IGBT with `reverse_blocking`, GTO, thyristor, TRIAC)
refuses `'shadow'`/`'lcp'` and runs without the guard, for its plain
diodes too (the port knows no gate; `diagnostics['mode_guard']`). The pwl guard
judges only a settle that ended without a fixed point (a mask cycle or an
exhausted round budget): a converged settle obeys the diode law by
construction. The settle's own solve on a floating island (a bridge's DC
bus on a tie) rounds the island's common mode to ε·(C/h·v)/G_tie — 3e-4 …
0.3 V behind 1 GΩ at dt/1 … dt/1000, measured against a double-double solve
(DECISIONS F1) — and the settle decides on that; the LCP's port model
corrects it, the trajectory is not changed. On the V_f = 0 bridge with
the restart rule or the event split the settle ends 6.8e-3 / 4.5e-3 V off
trbdf2 where `'lcp'` lands within 3.1e-5 / 4.6e-7 V (DECISIONS F3); the
guard does not see it (the settle converged). `'shadow'` keeps the
trajectory bit-identical but not the cache counters (its judge solves
candidate masks). A restart stage or split sub-step entered with the
previous stage's mask cycle is not solved by the settle at all (the
cycle flag is kept per outer step and the event iteration stops on it
before its first round); the shadow and the guard skip that site
(DECISIONS F3).

On `dsed` the guard and the LCP decide at events; a commutation the
event locator misses is not decided. A diode predicate that starts a
step at exactly zero is located from the side it leaves to over the
first `100·h_e` (DECISIONS #19); a crossing back inside that sliver is
not seen, nor is a predicate at zero that leaves toward its event side
(a mode the decision at that instant should have set). With the guard
off (`h_e = 0`) the read-ahead is `1e-6·h`, so a diode sliding on its
threshold advances by that much per event until the chatter detector
stops it. Current zero-crossing and custom predicates starting at zero
are still skipped for the step. A diode predicate that starts a step
past its threshold by more than the zero band (1e-12 × the largest node
voltage) is not an event, whether it comes back or not (DECISIONS #23):
such a start is a mode the decision at that instant (guard or LCP)
should have set. With the guard off (a module switch for A/B runs) the
settle is still judged and refuses where the guard would repair
(DECISIONS #26). The guard repairs only the modes it judges
inconsistent over `1e4·h_e`; a mode consistent that long and wrong
later is not caught.

### dsed: a diode island tied to ground through a huge resistor

On `engine='dsed'` a diode island whose only path to ground is R_tie
(a floating DC bus) is decided through G + C/h; its rounding error on
the island gap is about ε·C·|dv/dt|/G_tie. Where that exceeds the tie
tolerance (1e-9 × the voltage scale) the run stops with RuntimeError
"factorize failed (numerically singular)" naming the node, e.g. 1e12 Ω
with 2 mF, and at 1e9 Ω only at some `h_e`. Use `pwl`, or a smaller
R_tie (1 MΩ runs within 6.2e-9 V of pwl). The failure is a
`RuntimeError`, not a typed `UnsupportedError`.

### Many-diode rectifiers with line inductance on dsed

Ten three-phase bridges (60 diodes) behind 0.2 mH line inductors, each
on its own DC bus, run on the dsed default and on `'lcp'` at `V_th = 0`
(181.808127 V, pwl at `dt = 1 µs` 181.81 V); with the guard off the
settle chatters ("is chattering at t = 7.39 ms"), and `'lcp'` at
`V_th = 1e-2` chatters at `t = 0`. Paralleled onto one DC bus, five
bridges run on the default and on `'lcp'` (1.5e-4 V from pwl; the
default's settle hits its round cap at rest and the LCP decides those
events); ten bridges did not when this was written (the mode at rest, all
30 diodes ON, had no exact step and the numeric fallback made no progress
past 1 µs). Re-measured 2026-12-04: ten bridges (100 V sources, 0.2 mH,
`V_th = 0`, 2 mF ∥ 5 Ω), in phase or shifted 6° per bridge, run 2 ms on
the default and on `'lcp'` (299.415 V in phase), and twelve run in either
diode form. `trbdf2` aborts on them
("non-finite step … h_min"). `engine='pwl'` runs both (183.28 V /
200.01 V at `dt = 1 µs`) (add-complementarity-mode-selection DECISIONS
#20, #23, #24, #25).

### Fixed-step controller ticks land on the `dt` grid

On `pwl` a controller tick is delivered at the first grid point at or
after `t_start + k*T`. When `T` is not a multiple of `dt` each tick is
late by less than `dt` (`simulate` warns; `result.control_tick_jitter_max`
records the largest lateness); `T < dt` is refused. `trbdf2` lands every
tick exactly. Pick `dt = T/n` for an exact fixed-step cadence.

### Closed loops: what each engine gets right

Measured against an independent reference outside pulsim (expm flow per
mode / Radau, the PI law re-typed, ticks at `kT`:
`openspec/changes/add-compiled-control-graph/probes/closed_loop_reference.py`).
The gate of `bind_pi_to_switch` declares its edges (G23).

- **`trbdf2` is the reference.** At rtol 1e-10 it meets `v(kT)` within
  1.1e-7 of the span on the five closed-loop benchmark circuits; default
  tolerances within 7e-5.
- **`pwl` is first order** in a helper loop: label time samples
  `x(kT - dt)`. Without the event split it also samples the gate on the
  grid, so the duty moves in steps of `dt/T` (5 % at 100 kHz, `dt` =
  0.5 µs) and the loop dithers: `cl_boost_pi` 0.20 of the span. Pass
  `discontinuity_restart=True, enable_substep_state_correction=True` to
  split at the gate's edges: 4.2e-4.
- **`trbdf2`: no post-edge sample at an edge that is also a tick**
  (`core/include/pulsim/solver/trbdf2_transient.hpp`,
  `restart_after_gate_event` refuses its commit when
  `t + h_p >= t_next_tick - h_min`). A loop's period start is a tick, so
  every rising edge ramps in the record across the first post-edge step,
  whose length follows rtol: the states converge, `V(sw)` does not
  (`ll14` rtol 1e-8 vs 1e-10: 0.06). Reproducer
  `probes/trbdf2_tick_edge_sample.py` (closed loop 0/199 rising edges
  with a post-edge sample, open loop 199/199). `ll14` / `ll15` trbdf2 and
  pwl+split are frozen `disagree` on `V(sw)` until the engine fires the
  tick before the commit; pwl and pwl+restart also miss the states (gate
  sampled on the grid, duty in steps of dt/T: `ll14` I(L1) 0.13).
- **`trbdf2`: the learned narrowest pulse never relaxes**
  (same file, `learn_gate_toggles`: `gate_pulse_min` is a running
  minimum and caps every later step at twice it). A `switch_fn` with no
  edge oracle that shows one 0.28 ns pulse is stepped at 0.56 ns for the
  rest of the run (`cl_boost_pi` hit `max_steps` at 5.59 ms of 30 ms
  before G23). Reproducer `probes/trbdf2_sticky_pulse_cap.py`.
- **`resume_from` and C blocks: the snapshot carries no block state.**
  Every run without `resume_from` restarts each C block (G22); a resumed
  run continues whatever state the blocks hold, which is the state at the
  end of the circuit's LAST run, not at the snapshot. `half = simulate(c,
  t1)`, any other `simulate(c, ...)`, then `simulate(c,
  resume_from=half.final_snapshot)` resumes the circuit from `half` and
  the controller from the other run (found by the batch-11 review, not
  yet reproduced in a test). Resume only from the run just made.
- **External devices: no sandbox, no events, no PWL modes.** A model
  library is native code with your privileges (a YAML netlist loads only a
  library listed in `allow_native_code=[...]`). A model declaring event
  functions is refused (no engine locates an external zero crossing yet);
  external devices are Newton devices only (no PWL switching kind) and the
  exact engine and `bdf1` refuse them. OSDI / Verilog-A is not hosted.

### TR-BDF2 still refactors on every new step size

`engine='trbdf2'` solves through one event solver per switch state.
Since `update-trbdf2-factor-reuse` (parts 1-2) the table holds every
visited state within the segment byte budget (it used to hold 8, so
the three-phase VSI rebuilt entries 3,198 times in 20 ms) and a refactor
allocates nothing — but each new `h` or stage fraction is still one
numeric factorisation (10,716 refactors in a 10 ms buck run), because
the controller's step sizes are continuous. Landing steps at an event
refactor whatever the grid. Memory: one `J`, its `G`/`C` values and one
LU factor per visited state, released only by the budget's LRU
(`CacheMetrics.event_evictions`). **Fix.** Part 3 of the proposal (a
geometric step grid with factor slots) is a numerical change awaiting
the owner's accuracy sign-off.

### Newton: what the persistent analysis does not cover

Since `update-newton-persistent-solver` (stages A1 and A2) a run
analyses the Newton Jacobian once per sparsity pattern and refactorises
it in place with the in-house LU, without allocating. Still per
iteration: one full numeric factorisation, although only the device
columns change. Stage B (the low-rank update) was measured on
2026-11-13 and not landed: `partial_refactor` on the device columns
gains ≤ 1.26× and never runs on the rectifier; Woodbury gains 1.87× at
n = 483 but changes the iteration trace and diverges on two golden
circuits (see that change's DECISIONS.md, item 17). The Levenberg-Marquardt fallback and the line-search
trial refresh build their matrices afresh on every attempt. A user
refresher whose stamp positions depend on `x` changes the pattern and
re-analyses on each change (correct, just slower); a refresher that
stamps nothing on a call keeps the explicit zeros of earlier calls in
`J_nl`. The DC operating point and continuation (calls without a run
workspace) still use `Eigen::SparseLU`.

### Newton at a small step: a nearly floating subnet's potential

**Not with the defaults of the number-changing release (Unreleased).**
With the restart rule on (the default there) the PSFB reproducer runs at
`dt` = 10, 5 and 2 ns: last `v(vout)` (t = 0.2 ms) 6.858 / 6.883 / 6.863 V
with the saturable primary, 6.689 / 6.718 / 6.761 V with the hysteretic
one, 6.851 V with the linear one at 10 ns (re-measured 2026-12-04). What follows is the behaviour with
`discontinuity_restart=False` (and of 2.0).

A transformer secondary held to ground only by the preflight's 1 GOhm
tie (and, with the rectifier off, an output held by 1e-9 S OFF
diodes) has a potential the Jacobian barely sees. With a Newton device
in the circuit (saturable or hysteretic magnetics, a smooth junction),
Newton's step `J dx = -f` turns the residual's rounding into a step of
volts on that subnet every iteration, and the absolute `dx` test never
passes. This was first filed as diode-mask chatter; it is not: the
diode mask is fixed during the solve.

Since this release, on the fixed engine, a step whose Newton failure
survives every dt halving walks the halvings once more with each failed
solve retried in Newton's direct form, which reaches a bit-for-bit fixed
point there; a run that completed before never takes that walk.
Reproducer: the PSFB rectifier in
`python/tests/test_newton_stall_and_mask_chatter.py`. With a saturable
primary it now runs at `dt` = 20, 10 and 5 ns (it aborted near
t = 1.5 µs below 50 ns).

When the direct form fails too, a third walk retries those solves with
the preflight's tie stiffened to 1 kOhm, but only for a tie that is its
isolated island's only path to ground (so it carries no current in
exact arithmetic). A solve is accepted when the tied iteration's step
is below the absolute `dx` tolerance and the ORIGINAL equations'
residual passes the existing residual test at both of its last two
iterates. The original equations' own step test does not pass there
(that is why the solve failed): the tie sets the island's potential. In
the computed solution the island sits at mV, not 0, so the tie leaves a
residual on the original equations (measured at most 5.0e-7 A), which
only the scale-relative branch (1e-9 of max(|x|, |b|)) passes. The run
says so once (a `RuntimeWarning`, `res.counters['newton_tie_accepts']`,
`res.diagnostics['newton_tie']`). With a hysteretic primary the PSFB now
runs at 20 and 10 ns (it aborted at 181.5 and 11.5 µs) (6.8581 and 6.8598 V against 6.8709 V with an
explicit 1 kOhm from `rect_neg`; 33 accepts at 10 ns, at most
5.0e-7 A left).

Still open, and why: with a hysteretic primary at 5 and 2 ns and a
saturable one at 2 ns the run still aborts (at 391 µs, 1.5 µs and
1.61 ms). With the secondary tied, the direct form still cycles with
period 2 (by 0.5-1.5 mV, residual 3e-9 to 1e-8 A) in a part held only
by OFF devices (1e-9 S against companions near 1e6 S at these steps),
not isolated by topology: its potential is set by those leakages, so a
tie there is not exact (one at `rect_neg` left 7e-5 A). `trbdf2` and
`auto` refuse that circuit at t = 0 (they take neither retry; tied, the
t = 0 solve left 6.5e-7 A against a scale-relative bound of 1.1e-7 A).

**A smaller `dt` makes it worse, not better.** Loosening the Newton
tolerances is not the remedy either (see the section above).

**Workaround.** Tie the floating output to ground with a resistor (for
the PSFB, `rect_neg` to ground): as the subnet's only path to ground it
carries no current in exact arithmetic (measured: at most 1e-10 A on
the fixed engine, 6e-5 A on `trbdf2`), and it replaces the preflight's
1 GOhm tie. With 1 kOhm the saturable-primary PSFB runs at 10 ns
(6.9835 V), at 2 ns
(6.9493 V) and on `trbdf2` (6.9472 V); `v(vout) - v(rect_neg)` over
1.5-2 ms.

### Reference benchmark suite: what runs on 2.0

The harness reader maps 111 of the 126 `pulsim-v1` benchmark circuits;
108 complete on `engine='pwl'`. Skipped (15): eight closed loops built
from control blocks other than PI → PWM (`hysteresis`, `integrator`,
`limiter`, `lookup_table`, `gain`, `pid_controller`, `rate_limiter`,
`sample_hold`), four PLL / dq circuits, a p-channel MOSFET, the v1
saturable-inductor law, and a MOSFET with a loss/thermal block. Failing
on `pwl` (2): `buck_igbt` (Newton does not converge),
`ll05_diode_rectifier_filter` (no consistent DC diode configuration).
`ll13_active_clamp_forward` and `ll16_flyback_closed_loop` have no DC
operating point: Vin, Lleak_prim and Lm_core form a source-inductor
loop. The DC solve refuses it by name (`UnsupportedError`, feature
`dc_operating_point`) and the v1 reader starts both from zero state,
with a warning. ll16 is not a flyback as written (Lm_core and Lsec are
uncoupled): I(Lm_core) ramps to 604 A and the secondary is dead.
The differential matrix (strict gate: every observable, every interval)
records its `disagree` / `error` cells as `known:` per configuration in
`benchmarks/manifests/v2_triage.yaml` (counts in
`benchmarks/REFERENCE_STATUS.md`). Each is an open finding, not a
tolerance. One circuit has no valid reference and is `unverified` on
every engine (`reference: suspect`): `ll16_flyback_closed_loop`, which
is not a flyback (`Lsec` is not coupled, `V(vout)` = 0, so the PI
integrates a constant error; every turn-off interrupts `I(Lm_core)`
(604 A) into `roff` = 1e7 Ω: pwl `V(drain)` 9.5e3 V at dt, 3.7e4 V at
dt/4, and trbdf2 fails Newton at `h_min` at 7-14 µs, so nothing
converges). (`sepic` carried the mark while its trbdf2
reference ground to `max_steps`; that grind is fixed and the reference
gives pwl 1.9e-3 and trbdf2 3.0e-5, both agree; dsed is a frozen
`error`. `cuk_converter` carried it because its diode was reversed; see
below.)

**`cuk_converter` runs in DCM: −17.5 V, not −12 V.** Until 2026-11 the
file and its ngspice deck had `Drect` reversed (anode at ground), so with
S1 and Drect both OFF the two inductor currents met at `mid` through
`g_off` = 1e-6 S (`mid` at 2.6e4-3.5e6 V). The diode now has its anode at
`mid`. The output is not the CCM value: D = 0.49 (dead time),
K = 2·(L1‖L2)/(R·T) = 2·23.5 µH/(20 Ω·20 µs) = 0.1175 < (1−D)² = 0.26,
so the converter is in DCM and V_out = −V_in·D/√K = −17.15 V in steady
state (CCM would give −V_in·D/(1−D) = −11.5 V). The 2 ms run has not
settled: V(out) over 1.5-2 ms is −17.4951 V (trbdf2 rtol 1e-8) and
−17.4971 V (pwl). Every configuration agrees with the trbdf2 reference
(pwl 8.5e-4, pwl+restart 7.8e-6, pwl+split 6.2e-6, trbdf2 9.3e-5); the
reference takes 18,192 steps with 15 forced accepts. dsed is a frozen
`error`: "diode configuration did not settle" at t = 3.3e-4 s.

Circuits whose v1 file has no `uic: true`
start from the DC operating point, which `dsed` cannot take (refused).

#### Triage causes (`cause:` of a `known:` entry in `v2_triage.yaml`)

Every frozen `disagree` / `error` cell names one or more of these ids;
`python/tests/test_benchmark_harness.py::test_every_known_cell_names_a_cause_that_resolves`
keeps them resolvable. The per-circuit numbers are in the manifest's
comments and `benchmarks/REFERENCE_STATUS.md`.

- **TC-EDGE-GRID** — a gate edge between grid points on `pwl`: the stored
  samples bracket the edge and the trace ramps over one step (timing ≤ 1-2
  steps; the edge diagnostic is within tolerance, the states agree off the
  edges; REFERENCE_STATUS notes "Fixed-step event splitting" and its edge
  diagnostic table). The strict
  gate is not changed for it, so the cells stay frozen.
- **TC-CLOSED-LOOP** — a helper closed loop: `pwl` samples the gate on the
  grid and ticks in label time (first order), `trbdf2` records no post-edge
  sample at an edge that is also a tick ("Closed loops: what each engine
  gets right", above).
- **TC-PWL-ORDER** — `pwl` is first order after a diode / source event or
  from an inconsistent start ("Fixed engine: first order after a
  discontinuity", above): the `pwl` cell disagrees and the `pwl+restart` or
  `pwl+split` cell of the same circuit agrees or is much smaller.
  `boost_pfc_open_loop`: chatter / undersampled on `pwl`, split agrees.
- **TC-GATE-NODE** — a Level-1 MOSFET driven through its gate node: its
  channel crosses `V_T` between grid points, which is no event, so neither
  the restart nor the split makes it second order (same section). The
  reader's `K = kp` (half v1's law; restore-reference-benchmark-harness
  DECISIONS 14 R1) is a second, open defect on these circuits.
- **TC-OPEN** — not isolated: the cell is frozen with its measured error and
  the manifest comment says what is known. `transformer_leakage` (linear, no
  switching: 4.1e-3 on every `pwl` configuration), `ll06_buck_vcswitch`
  (edge error above tolerance on `pwl` / `pwl+restart`, edges ~99 steps
  apart), `high_q_rlc_ringdown`
  (`pwl` 0.0229, `trbdf2` 0.00566 against rtol 1e-8), `ll11_llc_resonant_converter`
  (`error` on every configuration), `ll13_active_clamp_forward` (`pwl` 4.51;
  no DC operating point, started from zero state).

### TR-BDF2 on a bridge whose DC side floats on a tie resistor

`engine='trbdf2'` follows the exact mode sequence of the 1 MΩ-tied
floating-bus bridge (`benchmarks/BRIDGE_GROUND_TRUTH.md`). Its 30–40 ms
bus average is 311.341410 V against the exact 311.343881 V at rtol 2e-5
(the default step ceiling's O(h²) error; 1.9e-4 V at rtol 1e-7), and a
1e-15 perturbation moves it by at most 9e-6 V. The number of diode
events still varies under rounding (leakage-scale decisions at the
zero-current turn-offs), without effect on the waveforms. Average a
variable-step result over a window with its end points interpolated: the
samples after 30 ms divided by 10 ms read 311.154 V here.
`engine='dsed'` (exact) reads 311.343881428 V on the same bridge
(−4.5e-10 V, integration batch 11 tree); it read 311.316685 V, 0.0272 V
low, before the floating-island fix.

### First stored sample of algebraic nodes

On `engine='pwl'` and `'trbdf2'` the first stored sample is the initial
state, not the solution at `t = 0⁺`: an RL step reads 0 V across the
inductor at `t = 0` where the answer is 10 V (`dsed` returns 10 V).
Comparisons in the reference harness exclude that sample; the fix is the
consistent-initial-conditions solve.

---

## Machines (`add-mna-native-machines`)

`b.add_dc_machine`, `b.add_pmsm_mna` and `b.add_induction_machine_mna`
are solved in the matrix on `pwl` and `trbdf2`; the PMSM, BLDC and
induction-motor observers are not, stay first order on `pwl`, and warn
as deprecated. The DC operating point holds a machine's speed and angle
at `omega0` / `theta0` (no torque balance) and refuses a speed or angle
node another device drives; the PMSM and the induction machine have no
AC-sweep stamp; `dsed` refuses them by name. A flux-map PMSM
(`FluxMapDQ.from_tables` + `b.add_pmsm_flux_map`, saturation and
cross-coupling as one co-energy) has a held DC point only at
`omega0 = 0`, no YAML form (the emitter refuses it), and is defined on
its grid plus a band of 10 % of each axis span (an accepted state
outside it is refused by name; Newton iterates may pass through a
smooth, unmeasured extension). Reciprocity is judged on the tables'
cross derivatives by central differences: a coarse grid adds
truncation (0.19 % on a 1 A grid of a synthetic map, against the 2 %
default). The
induction machine has no saturation. None of the machine tests is a validation against a
measured machine: they check analytic properties of the equations and
independent integrations of them.

---

## Passives (`add-realistic-passives`, composites)

ESR/ESL/`c_par`, the `R_ac` ladder and the π-section line are networks
of R, L, C (YAML reads `esr`, `esl`, `c_par` and `rac:` ladder cells;
an `(f, R_ac)` curve is refused by name). The MLCC DC-bias capacitor
(`fit_mlcc_dc_bias`, YAML `nonlinear_capacitor` with `dc_bias:`) is a
Newton device (pwl / trbdf2) integrating the small-signal curve (no
hysteresis). `model="bergeron"` is the exact travelling-wave line (kind
`TransmissionLine`; YAML `transmission_line`): pwl and trbdf2 (step
capped at the delay; its interpolation error is not in the trbdf2 error
estimate, so set `dt=` to resolve the waves), the AC sweep, DC as a wire;
esdirk43, the exact engine, bdf1 and `periodic_steady_state` refuse it
by name (`docs/transmission-line.md`).
The π line overshoots an ideal step by 27 % at any section count (the
exact line does not): give the source a rise time and use
`recommend_line_sections`. A fitted ladder reproduces its own data; it
is not a validation, and it extrapolates outside its band as its last
cell does.

---

### Composite MOSFET / IGBT diodes: a zero-width band

The body / freewheeling diodes of `add_mosfet`, `add_mosfet_with_body_diode`,
`add_mosfet_level1` and `add_igbt_level1(with_fwd=True)` are
`add_diode(V_th=0, V_f=V_F)`: they turn on and off at the same voltage
(no hysteresis band). A diode that turns on from zero current at a
dead time could chatter on `dsed`; an H-bridge of four `add_mosfet` with
200 ns dead time settles (measured), and a run that does not settle
or settles a mode its law forbids raises a named error
(`DiodeModeInconsistentError` for the latter). For a band, build the device from `add_switch` and
`add_diode(V_th=V_f + 1e-3, V_f=...)`. The composites keep a fixed
1 mΩ diode slope (`g_on_diode` only on `add_mosfet_with_body_diode`).
`add_igbt(..., V_ce0=, reverse_blocking=True)` is the PWL IGBT with a
knee that blocks reverse current (no diode: add one); `add_igbt` with
`reverse_blocking` unset is still the bidirectional switch for this
release (`FutureWarning`). The gated PWL devices (IGBT with reverse
blocking, GTO, thyristor, TRIAC) run on `pwl` and `trbdf2` and are
refused by name on `dsed` and `bdf1`. The deprecated Python thyristor
closure `make_thyristor_switch_fn` with `i_holding = 0` turns off only
if a sample lands within 1 pA of the current zero (60 Hz half-wave at
dt = 10 µs: −2.140 V mean instead of 29.699 V); use `add_thyristor`.

### Level-1 MOSFET: negative slope near threshold

The logistic blend of `add_mosfet_level1` / `add_power_mosfet` leaked the
saturation term at V_DS = 0 (`α(1−β)·K·V_OV²`, 2.6 mA at V_GS = 3.2 V for
K = 1.43, κ = 15). Since 2026-11-19 each quadrant subtracts it times
e^{−κ|V_DS|}: zero current at zero voltage, C¹ across V_DS = 0, the old
law to the bit where the channel is fully on or |V_DS| ≫ 1/κ
(add-unified-device-interface DECISIONS #44). Left: the triode
polynomial at small or negative overdrive. dI/dV_DS < 0 at V_DS = 0 for
V_OV in (≈ −0.72/κ, 0), and just past saturation onset at any overdrive
(down to −0.040 S for K = 1.43, κ = 15). There `i·v` reaches −0.29 mW, at
V_OV = −3/κ, V_DS = −3.2/κ.

## Open OpenSpec proposals as of v1.3.0

The following proposals are accepted as in-flight work but **not**
required for the v1.3 release. They will land incrementally on `main`
without blocking the tag.

| Proposal | What it adds |
|---|---|
| [`add-long-simulation-stress`](openspec/changes/archive/2026-11-30-add-long-simulation-stress/) | Multi-second / high-freq stress benches + drift-conservation KPI |
| [`add-pulsim-complex-sparse-lu`](openspec/changes/add-pulsim-complex-sparse-lu/) | Templated `PulsimSparseLuSolver` for AC sweep |
| [`add-schematic-renderer-v2`](openspec/changes/archive/2026-12-11-add-schematic-renderer-v2/) | Topology-aware renderer + LLM-augmented classifier |
| [`add-soft-switching-validation`](openspec/changes/archive/2026-11-30-add-soft-switching-validation/) | ZVS / ZCS KPI helpers + LLC / PSFB benches |
| [`add-textbook-reference-cases`](openspec/changes/archive/2026-11-30-add-textbook-reference-cases/) | Erickson / Mohan / Kassakian reference comparisons |
| [`replace-klu-with-pulsim-sparse-lu`](openspec/changes/archive/2026-11-30-replace-klu-with-pulsim-sparse-lu/) | Already shipped via v1.3.0 — proposal kept as historical record |
| [`update-electrothermal-component-observability`](openspec/changes/archive/2026-11-30-update-electrothermal-component-observability/) | Per-component electrothermal contract in `loss_summary` / `thermal_summary` |

---

## How to add to this list

When you hit a "we'll fix this later" decision while implementing a
change, capture it here in the same commit as the change itself. A
clear entry has:

1. **What is missing** — the user-visible gap, one paragraph.
2. **Workaround** — what the user can do *today* to get the same
   result, even if less ergonomic.
3. **Roadmap** — the OpenSpec proposal, task ID, or named follow-up
   that owns the closure.

Keeping the catalogue honest is cheaper than answering the same Slack
question for the third time.
