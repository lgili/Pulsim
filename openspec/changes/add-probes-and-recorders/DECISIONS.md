# add-probes-and-recorders — decisions (track feat/core-p3-probes-recorders)

Base: 656b894f (draft PR #147 head). Loop freeze in force: no edit to
`solver/run_transient.hpp`, `solver/trbdf2_transient.hpp`,
`dsed/scheduler.hpp`.

## 1. Scope of this slice

Kernel probes and recorders with exact windowed statistics, fed from what
exists today (tasks.md section 0b). The result-type unification (sections
1-3, 5-7, 9-10: one constructible `SimulationResult`, `GridKind`,
`RunStats`, event rows on every engine, the `_result_i` ladder replaced by
`ProbeSet`) is not started; nothing in the default path changed.

## 2. One expression parser

`record::Probe::compile` cuts the readings out lexically — `v(`, `i(`,
`p(` at an identifier boundary up to the matching `)` — replaces each by a
placeholder `__a<k>` and compiles the rest with `ir::Expr::compile`. So a
probe has every operator and function of the IR's parameter expressions
and no grammar of its own. Readings take names, not expressions
(`v(abs(x))` is refused). Atom text is normalised (blanks removed) and
de-duplicated. Dotted channels (`M1.q_gate`, `S1.on`) are not in this
slice.

## 3. Signal model and exactness

Between two accepted samples a probe is the straight line from the step's
start (the right limit where the engine stored one, else the previous
sample) to its end (the left limit). Integral h(a+b)/2, square
h(a²+ab+b²)/3 — exact for that line; no squared samples, no trapezoid of
y². This is the arithmetic of `pulsim.time_average` / `time_rms` (the
same `_lerp`, operation for operation), so the two agree to round-off on
the same samples (measured ≤ 3.1e-15 relative on the bridge runs). For a linear probe of the
engines' linear dense output this is the exact integral of the dense
output. A nonlinear probe (`v(out)*i(L1)`) is linear between ITS samples,
like `time_average` of the product trace; the exact product of the two
lines (`_result_views.pl_integral_product`) differs by O(h²). Chosen for
agreement with `time_average` (brief requirement 4); an exact bilinear
mode is a possible follow-up.

## 4. Window clipping and the two limits

- A window [t0, t1] is clipped by interpolating on the step that straddles
  each edge (`stats._lerp`).
- A window that starts exactly at an event instant starts from the right
  limit; one that ends exactly at an event ends on the left limit: the
  piece that ends at t0 has zero overlap and is skipped, the piece that
  starts at t1 likewise.
- min / max see both limits of an event strictly inside the window (the
  left limit ends one piece, the right limit starts the next); `t_min` /
  `t_max` are the first occurrence.
- Declared windows must lie in [t_start, t_end] (refused by name before
  the run) and be covered by the record (refused after it otherwise).
  Period windows [offset + kT, offset + (k+1)T] have edges multiplied,
  not accumulated; only complete periods are reported in Python (C++
  keeps the `complete()` flag).
- Zero-length steps (repeated times) contribute nothing; the later row
  becomes the start of the next step.

## 5. Feeding modes (which one is active)

(Superseded for pwl / trbdf2 by 19, slice 3.)

- **Python (active on every engine): stored-array pass.** After the run,
  `_recorders.record_result` evaluates each reading over the stored
  result (`res.v`, `res.i` — the existing per-kind laws under the
  recorded stamped mask) and calls `record::feed_table`. The exact
  engine's right limits come from `right_limit_index` /
  `right_limit_states` (through `_result_views.with_right_limits`).
- **C++ (available, pwl and trbdf2): in-loop through the existing
  `events::StepHooks::on_accept`** (`record::attach`), state columns
  only. The hook carries neither the step's start state nor a right
  limit: the record starts at the end of the first accepted step unless
  the caller seeds `t_start`; no event rows. The exact scheduler has
  `set_hooks` but no test feeds a recorder from it here.

## 6. Right limits per engine

(Superseded for pwl / trbdf2 by 19, slice 3.)

Only the exact engine stores right limits; pwl and trbdf2 store one row
per accepted step and their record is continuous, so no event rows are
reported there (a switched device's current under the next step's mask
at the same state is not stored). The D4 re-initialisation jumps of
pwl / trbdf2 (`reinit_records`) are not modelled by the recorder, as
`time_average` does not model them.

## 7. Exact engine closed forms

The design fixes linear dense output (Non-Goals: no higher-order dense
output), so the recorder does not compute segment integrals through the
augmented matrix exponential. Recorded as a request (R4). Measured: the
exact engine's bridge average through the recorder is −4.5e-10 V off the
mpmath truth already.

## 8. Snapshot and resume

Recorder state is not in the snapshot (pickle stays version 5 / 17
fields). `simulate(recorders=..., resume_from=...)` is refused by name
(tasks 0b.7).

## 9. store_every

(Superseded for pwl / trbdf2 by 19, slice 3.)

A stored-array pass on a decimated record would alias (the comment on
`switch_state_bits` measures +14 %), so `store_every > 1` with recorders is
refused by name; `Recorder(keep='decimate', every=n)` keeps fewer rows
with statistics from every step.

## 10. Option table

`recorders` is honoured by every engine. `sim::kRunOptionTable` is not
at 656b894f (it is on feat/core-p3-simulation-object); when that branch
integrates, the row `{"recorders", kEvery, Unset::Falsy, "", ""}` is
needed — its test asserts the table's names equal simulate()'s
parameters (tasks 0b.5).

## 11. Allocation

`Recorder::reserve(n_samples, t_last)` sizes kept rows and period
windows (two spare: a piece looks one window past t_last). Measured: a
statistics-only and a decimating recorder fed in-loop on the fixed engine
make the same number of `operator new` calls for 2000 and 4000 steps
(11 / 11), and their buffers keep their capacity over 2·10⁵ samples. An
event row allocates (events are not per step).

## 12. Accuracy bounds used in tests

The RC charge on pwl (dt = 1 µs, τ = 1 ms) is off by −1.33e-3 V in a
window average: the fixed engine's first-order start from the
inconsistent t = 0 state (owner note fixed-engine-first-order-start),
bound V·dt/τ. trbdf2 (rtol 1e-8) −9.7e-7 V, exact −2.2e-7 V, bound
2e-5·V.

## 13. Warning attribution

With `recorders=` the engines' warnings are attributed to
`_recorders.py` (one frame deeper); without it nothing changed.

## 14. Fresh-context review (opus, read-only), fixed

Clipping vs `time_window`, events at t0 / t1 / inside / on row 0 / on the
last row, ties, the period loop and the Python row split were checked
correct. Fixed:
- a window edge within 4 ulps of a sample snaps to it (`3 * 0.1` above a
  run ending at 0.3 dropped the last period in 8527 of 24000 typed
  `t_end = n*T` cases; an edge one ulp before an event started on the
  left limit);
- `offset` must be finite (NaN reached an undefined float-to-size cast);
  more than 1e8 period windows are refused;
- `__a` in probe text is refused (it aliased the placeholders);
- a blank inside a name (`v(a b)`) is refused instead of merging with
  `v(ab)`;
- `right_limit_index` without `right_limit_states` raises a named error.
Not changed: `attach()` with `Keep::Every` regrows if `reserve` under-
counts (the caller sizes it; the in-loop test covers None and Decimate).

## 15. One result type (sections 1, 2 — slice 2)

- `SimulationResult` is default-constructible; the exact engine's adapter
  (`_dsed_dispatch._exact_result`) fills an empty one through
  `_adapter_fill(times, states, switch_states, reinit_records)` and
  `_set_run_info(engine, grid, stats)`. `_PEDSimulationResult` is deleted;
  `isinstance(res, pulsim.SimulationResult)` on every engine.
- Byte compare against 656b894f (all 109 harness circuits x 3 engines,
  every public attribute, `res.v/i` of every observable, the warnings,
  `device_loss_summary`): see the hand-off for the numbers. Type changes
  on the exact engine, values bit-identical: `times` is the read-only
  float64 view (was a list of floats, as pwl's was before
  update-fixed-step-loop-bookkeeping); `switch_states` /
  `switch_states_unsolved` are fresh writable arrays per access (were
  read-only); `reinit_records` are `pulsim.ReinitRecord` (were
  SimpleNamespace; same fields, plus `cause = ""`); the result gains the
  pwl attributes (`final_snapshot` with `valid = False`, `newton`,
  `counters`, `dt_retries = []`, ...), so code that tested
  `getattr(res, "final_snapshot", None) is None` must test `.valid`
  (every in-tree caller already did).
- `n_accept`, `n_reject`, `n_events`, `n_rk45_steps`, `n_bdf2_steps`,
  `n_exact_steps`, `cpu_time_seconds` are read-only properties over
  `res.stats`, present on exact-engine results only: on pwl / trbdf2 they
  raise AttributeError as before, because `design.py` and
  `periodic_steady_state.py` use `getattr(res, "n_accept", None)` to tell
  the engines apart (a trbdf2 `n_accept` there would have changed the
  `engine_steps` count design studies report).
- The exact-engine extras stay instance attributes (`states_reduced`,
  `has_full_states`, `right_limit_*`, `exact`, `event_times`, ...).
- `_result_views.with_right_limits` returned `copy.copy(result)` with
  patched arrays; a kernel result's arrays are read-only properties, so it
  now returns a `_ResultView` (attributes it sets, the rest read from the
  result; the result type's Python methods run against the view).
- shortcut: `res.grid` / `res.stats` are set by the Python finalisation
  of `simulate()` (pwl and trbdf2 tails, the exact adapter), not by the
  C++ drivers (loop freeze). A bare `run_transient` result carries
  `grid = Uniform` and `stats.engine = ""`. pwl reports only
  `n_solves`, `n_factorizations`, `n_newton_iterations` (from
  `res.newton`); `n_steps` is 0 there (`store_every` hides it). trbdf2
  maps its dict (`n_diode_events` -> `n_state_events`); exact: its
  integrator counts, `n_events` -> `n_mode_events`.
- `_trbdf2_stats` stays, the same dict, for one release (2.2);
  `_trbdf2_warn_stats` keeps reading its `stats` argument (in simulate()
  the numbers of `res.stats`): tests drive its confessions with edited
  dicts on a real result.

## 16. Measures and t_eval (sections 4, 0b.8)

- `res.avg / rms / integral / minmax(probe, t0=None, t1=None)` and
  `res.at(probe, t)` are Python methods over the kernel recorder pass
  (`record::feed_table`), not C++ members of `SimulationResult`: the
  readings come from `res.v` / `res.i` (the per-kind laws live in Python
  until section 5's `ProbeSet`). Same arithmetic as `time_average` /
  `time_rms` (tests: rel 1e-12 on three engines).
- `at(t)` at an exact-engine event returns the right limit; pwl / trbdf2
  store no right limit (section 3), so there `at` and the windows see a
  jump as a ramp over the following step, as `time_average` does.
- `Recorder(keep='times', times=[...])` (t_eval, `Times{land=false}`):
  one row per requested time, linear on the step that holds it, the right
  limit at an event instant, `interpolated` flags the rows that are not
  samples. Landing (`land=true`) needs `OutputSample` events in the loop:
  not done (loop freeze, event-queue integration).
- `RingSink`: `Recorder::stream_to(LiveRing*)` pushes every kept row (C++;
  in-loop use through `attach`). `live_stream` from Python on every engine
  waits for in-loop Python feeding (0b.6).

## 17. Device readings in the stored-array pass (item 3)

- `p(dev)` = `v(from, to) * i(dev)` per sample (both limits on the exact
  engine) for kinds whose `i()` is exact on a stored sample and runs from
  the first terminal to the second through the device: resistor,
  inductor, PWL diode, switch, Shockley diode, and the voltage sources
  (absorbed power; a source that delivers reads negative — tested:
  source energy = resistor energy + capacitor energy).
- Refused by name before the run (reading and reason):
  `i()` / `p()` of `capacitor` (derivative of the stored voltage, not the
  companion law: section 6, owner decision pending),
  `nonlinear_capacitor`, `mosfet_level1`, `igbt_level1`,
  `nonlinear_diode`, `lauritzen_diode`, `vcvs`, `saturable_inductor` (no
  per-sample current law on a stored result); `p()` of any other kind
  (multi-terminal, or a source whose sign convention is "out of n_pos").
  `i()` of the remaining kinds is `res.i` (the existing ladder).

## 18. Sections stopped, and why

- 3 (event rows on pwl / trbdf2): the drivers must store the right limit
  at every event: an edit to the loop bodies (freeze); requests R1/R2.
- 5, 10 (`ProbeSet` in C++, delete the `_result_i` ladder): precondition
  0.1 (device-interface section 9: generic pin currents) is not merged on
  this base; the per-kind laws stay in Python until it is.
- 6: owner decision pending (BREAKING capacitor current).
- 7 (in-kernel recording at the push sites): loop freeze; waits for the
  stepper's single hook.
- 8.1 (decimation on the accepted grid, lifting the `store_every`
  refusal) waits for in-loop feeding (0b.6); 8.2 landing: see 16.
- 9 (`Signal` ndarray subclass, `GridWarning`): not started. It changes
  what `res.v` returns on trbdf2 / exact (a subclass propagates through
  arithmetic) and every in-tree `.mean()` over those results would warn;
  it needs its own PR with the suite run under `-W error::GridWarning`.

## 19. In-loop feeding (0b.6) and event semantics (slice 3, 2026-11-20)

- **Feeding mode per engine** (`Recording.feeding`, `res.recorder_feed`):
  pwl and trbdf2 through the kernel `Simulation` object: **in-loop**
  (`record/loop_feed.hpp`, `LoopFeed` on `StepHooks::step` / `on_event`;
  `Simulation::set_hooks`; Python `_recorders.attach_loop_feed`, called by
  `_run_on_simulation` and the trbdf2 object route). Stored-array pass
  (the fallback, unchanged numbers): the exact engine (its scheduler's
  hook carries `accepted` only, left limits; the stored right limits are
  exact, so the pass is the better feed there), the routes that bypass
  the object (`_kernel_run`, sweep recipes, `control_tick='state'` queue
  groups, the static and legacy loops — the hook does not fire), and any
  reading that is not a function of the state vector alone. In-loop
  readings: `v(n)`, `v(a,b)`, `i()` of a state column (inductor, voltage
  sources, branch-form switch / diode) or a resistor, `p()` of those
  (product of two linear forms) — the same columns / laws `res.v` /
  `res.i` read from a stored sample.
- **Agreement, same run, both feeds** (`test_in_loop_feeding_equals_the_
  stored_array_pass`): pwl bit-identical on RC, rectifier, bridge (kept
  rows, windows, periods). trbdf2 bit-identical on RC and bridge; the
  rectifier differs by 5.5e-10 relative in the window statistics, a
  legitimate difference: trbdf2 STORES its settled post-event probe as an
  extra sample (4 ns after each zero crossing: 1007 stored vs 1004
  accepted steps), while the in-loop record starts the next line from the
  same settled state as an event row.
- **store_every lifted** when the feed is in-loop: the recorders see every
  accepted step, so store_every = 50 gives bit-identical windows / periods
  / event rows to the full run (pwl rectifier; C++ `LoopFeed` test with
  store_every = 10, statistics-only keeps capacity 0, event rows reserved,
  no per-step allocation). When the run cannot be fed in-loop,
  `store_every > 1` is refused AFTER the run (the route is decided inside
  simulate()), naming why. trbdf2 refuses store_every itself.
- **Event rows** (`event_t`, `event_t_right`, `event_resolution`):
  `exact` (the exact engine's stored right limit), `settled` (trbdf2's
  `on_event`: the settled post-event state at the instant; the next line
  starts from it), `within_dt` (a bracket: left limit at `event_t`, the end
  of the first step under the new mode at `event_t_right`; the line is not
  moved, no right limit is fabricated) — pwl always (its `on_event`);
  trbdf2 where its settle did not report (a gate edge with
  refresh_after_event off, a landing without a net flip, an entry into a
  mode with dependent states: the step was solved under a mask other than
  the previous step's, with no settled report; bracket [t0, t] of that
  step). A restart from a state other than the committed one is a
  `settled` row (`n_jumps`; none seen on the validation circuits).
- **Bridge truth table** (mpmath, 11 commutations; `test_event_rows_
  against_the_bridge_truth`): exact 11/11 rows `exact`, |dt| <= 1.1e-11 s,
  v_C both limits <= 7.4e-8 V; pwl dt = 1e-6: 787 rows (diode chatter),
  every truth instant inside a bracket, v_C limits <= 7.6e-3 V; trbdf2
  rtol 1e-7 (after the review fixes): 17 rows, 3 `settled` + 14
  `within_dt`; every truth instant has a row whose left limit is within
  2.6e-8 s of it (v_C left <= 1.6e-3 V); the `within_dt` rights are the
  end of the first step under the new mode (v_C up to 0.25 V off where that
  step is 40 us long).
- **Pure observer**: the feed reads its arguments only; `Simulation`
  passes the hooks pointer, the loops' hook tests are the existing
  run-invariant ones. Verified by the step-sequence compare (see the
  hand-off) and the goldens with no recorder.

## 20. Device readings in the loop (item 1, slice 4, 2026-11-19)

- **Definition (orchestrator):** a device's `i()` is read under the mode the
  engine COMMITTED, at the committed state, in the step hook after commit
  (`StepHooks::step`'s end mask is the stamp the step was solved under).
  A capacitor's `i()` is the KCL-CONSISTENT current: the companion's
  committed branch current (`HistoryState` entry `i_prev` after the
  commit: trapezoidal `2C/h·Δv − i_n`, the restart's `C/h_e·Δv`, the
  TR-BDF2 stage-2 derivative) — so Σ i = 0 at every node of a recorded
  sample and the trapezoid of i_C over a trapezoidal step is C·Δv. Not
  C·dv/dt from samples (the stored pass still refuses it).
- **How a listener reads it:** `StepHooks::start(x0, mask0, RunView)`; the
  `RunView` (`history`, `stateful`, `probe_dt`) is set once per run by the
  two loops (the only loop hunks: `run_transient.hpp` and
  `trbdf2_transient.hpp`, the `hooks->start` line); `on_start` listeners
  seed the start row from the histories at t0.
- **Laws (record/loop_feed.hpp `DeviceCurrent`, resolved from the pool's
  kind by `LoopFeed::set_circuit`):** PWL switch / diode
  `pwl::PwlBranchLaw` (the loss tracker's `v_of_` / `i_of_`, moved into
  one header and used by both); capacitor (above); Shockley / smooth
  diode, MOSFET, IGBT level 1 `pwl::static_reading` (one branch, the law
  both device paths stamp); saturable inductor, nonlinear capacitor,
  Lauritzen diode `for_each_stateful_reading` summed per branch (IGBT
  tail included); current sources (constant, sine / pulse / table at t);
  inductor, voltage sources, VCVS, branch-form switch / diode: the state
  column (as before). `p()` = v(from, to)·i, or Σ v_pin·i_pin for a
  Newton law (MOSFET / IGBT: drain-source and gate pins).
- **Event right sides (TR-BDF2):** the right side is a settled probe; the
  histories at the report are the left side's, so a capacitor's right
  current is the probe's own companion current
  `g_eq(probe_dt)(v_r − v_prev) − i_prev` (what `refresh_derivatives`
  stores). A report at a step's end that arrives before the step hook
  (the slots may be replaced by the probe's before the hook) keeps the
  history readings taken at the report for the sample. Limitations: a
  stateful device's right side uses the left committed rate (Coss's
  current is its rate: its right value is the left one); at a diode
  landing the right side is the h_zero cascade probe's companion current,
  which the engine does not commit (no derivative refresh at diode
  events): the next step starts from the landing's own committed current,
  so the first piece after such a row is not exactly C·Δv and the right
  value carries ~2C·eps·|v|/h_zero of noise.
- **Refused by name (nothing else):** in the loop, kinds with no current
  law here — VCCS, CCCS, CCVS, gyrator, ideal transformer, PMSM / IM,
  external devices (`set_circuit` names the reading; the run falls back to
  the stored-array pass, which reads what `res.i` reads); `p()` of a
  current source (sign convention "out of n_pos": write it). On the
  stored-array pass (exact engine, routes that bypass the Simulation
  object): `i()` / `p()` of capacitor, nonlinear capacitor, MOSFET, IGBT,
  nonlinear / Lauritzen diode, saturable inductor, VCVS — before the run
  on `engine='exact'`, after it otherwise (the route is decided inside
  simulate), naming why the run was not fed in the loop.
- **Measured** (`test_recorder_device_readings.py`): KCL at every node of
  every sample, RC / buck / capacitor-filtered rectifier, pwl and trbdf2:
  ≤ 5.6e-11 of the node's current scale except where the solver's own
  floor C·eps·|v|/h dominates (femtosecond trbdf2 steps near events:
  8e-7 A at h = 1e-13 s); event right sides likewise. ∫ i_C dt vs C·Δv
  over windows that start and end mid-step: pwl ≤ 2.3e-5 relative (RC
  1e-9: the residue is the two partial steps), trbdf2 ≤ 4.5e-4 (the BDF2
  stage). Energy balance from recorder outputs only (buck, window mid-step,
  stored energy from `keep='times'` rows at the window ends): pwl
  1.4e-5, trbdf2 3.8e-7, exact (stored-array pass, dt = 1e-6 samples)
  1.1e-5 relative; Tellegen (Σ ∫p = 0 over the six devices) ≤ 1e-9.
  Newton kinds against a series resistor (KCL at the terminal) on both
  engines; VCVS and a sine current source.

## 21. Recorder state in the snapshot (0b.7), cost, leftovers (slice 4)

- **Pickle field 18** (version 5, 19 fields): `(recorder_spec, recorder_state)`
  or None; `SolverSnapshot.recorder_state` / `recorder_spec`. Every older
  layout still loads (2.0, v3, the v4 variants, 17- and 18-field v5). The
  state is `LoopFeed::save()`: the last sample's state, mask, a settled
  event at it, the counters, and each `Recorder::save()` — the line's
  start (a partial window ends there), kept rows, event rows, every
  window's and period's statistics. So a resumed run's `recorded` IS the
  uninterrupted run's (not only from the seam on). Saved before
  `finish()` (no `keep='times'` flush is counted twice). The spec
  signature must match on resume (refused by name otherwise).
- **Resume without state** (an older pickle, or a run without in-loop
  recorders): the recorders start at the resume instant and
  `res.recorder_feed["resume"]` says so; only complete periods are
  reported; a declared window that began before the instant is refused
  ("not covered"), never reported complete. A snapshot WITH state on a
  run that cannot be fed in the loop is refused. A run that ends with an
  event report pending writes no state and says so.
- **Windows past t_end** are allowed now (`t0 < t_end`): reported open
  (NaN statistics), continued by a resume.
- Measured: pwl buck split at 0.43 ms (mid-window, mid-period), through
  the pickle: kept rows, event rows, windows, periods bit-identical to
  the uninterrupted run; trbdf2: the resumed controller takes its own
  steps (2 rows fewer), statistics within 6.0e-6 relative.
- **Cost (instructions per accepted step, in-process, min of 6; buck,
  one statistics-only recorder, period 1e-4):**

  | probes | pwl before | pwl now | trbdf2 before | trbdf2 now |
  |---|---|---|---|---|
  | 0 | 3091.9 | 3094.5–3102.8 (≤ +0.35 %) | 10983.6 | 10981.3–10990.3 (≤ +0.06 %) |
  | 1 | 4033.2 (+30 %) | 3954.7–3957.1 (+28 %) | 12393.1 (+13 %) | 12800.7–12840.4 (+17 %) |
  | 4 | — | 4504.7 | — | 14215.3 |
  | 16 | — | 6555.8 | — | 19676.5 |

  Per-step C++ cost of one probe (pwl, run length doubled): ~820
  instructions; a microbenchmark of the feed alone: ~665 per step
  (Recorder::sample ~200 with no window, +~190 with a period: two
  floor() + three window visits with 4-ulp snaps; LoopFeed::on_step ~280:
  std::function dispatch, the jump check, the state copy). Marginal per
  extra probe: ~175 (pwl), ~470 (trbdf2, fewer steps: fixed Python setup
  weighs more). Done: plain `v(n)` probes bypass `ir::Expr`; windows
  wholly outside a piece are skipped before the snaps; the jump check
  compares bitwise first. The +5 % / +3 % targets are NOT met: they need
  a current-window fast path (cached window index and edges; snaps only
  near an edge) and a leaner feed step — next slice.
- **Exact engine in the loop (item 4): requested, not wired.** The
  scheduler's hook calls `accepted` only (left limits;
  `dsed/scheduler.hpp` `hook_accepted_`); no per-segment callback carries
  both limits. Request R5 below; the stored-array pass stays.
- **Leftovers done:** a Simulation's feed is detached after every run
  (`clear_loop_feed`, in a `finally`: a run that threw cannot feed a later
  run on that object); every column a reading reads is bounds-checked at
  the run's start (the per-step reads stay unchecked). NOT done:
  `stats.time_average` delegation, `live_stream` over `RingSink`, the
  result reference page.

## 22. Cost of a recorder fed in the loop (0b.10, slice 5, 2026-11-19)

- **Method.** Instructions retired (`proc_pid_rusage`), in-process around
  `simulate()`, min of 4-5; buck of the golden set (pwl dt = 1e-7, 20000
  steps; trbdf2 3299 stored steps, 2471 hook steps, 829 event rows). The
  per-step and fixed parts were separated by running 1x / 2x / 4x the
  length; the C++ feed was isolated by RECORDING the hook calls of a real
  run and replaying them into a `LoopFeed` in a standalone binary
  (instructions per hook step), then ablating pieces of it. Tools (not
  committed): `.scratch/instr2.py`, `.scratch/bench/replay.cpp`.
- **Where the instructions went, before** (pwl, 1 probe, per step):
  loop side + hook dispatch ~170 (an ablation whose feed returns at once:
  the `device_state` / `accepted` / mask bookkeeping in the loop and the
  `std::function` hop — outside `record/`); `LoopFeed::on_step` ~280;
  `Recorder::sample` ~200 (no window) / +185 with a period (two `floor`,
  three window visits with 4-ulp snaps per piece) / +85 keep every;
  and, the largest item with `keep='every'`, ~770 per KEPT ROW in Python:
  `snap.recorder_state = feed.save()` built a Python list of every saved
  double (kept rows, event rows) and converted it back to a vector — on
  every run, not only on resume. On trbdf2 also ~1.2k instructions per
  EVENT ROW in `Recording.__init__` (a Python loop over the resolution
  codes) and ~176 per step of fixed Python setup at this run length.
- **Changes** (all in `record/`, `record_bindings.cpp`, `_recorders.py`;
  no loop-file hunk):
  1. `LoopFeed.save_to(snapshot, spec)` writes the state in C++; the
     resolution labels are one numpy take.
  2. Flat reading tables: a reading that is one state entry (v(n), a state
     column) is `{column, destination}` (`0 + x[c]`, the general sum bit
     for bit, -0 included); linear forms (v(a,b), a resistor's current)
     one CSR table with the general path's operation order; products and
     device readings keep the general path.
  3. `LoopFeed::on_step` fast step: no report pending, no event row at the
     start, the same mode, the start state bit for bit the last sample's
     (one vectorised pass) — exactly what the general path does there,
     without its branches; the general path out of line.
  4. `Recorder::sample` forced inline with its helpers; a per-probe source
     table for plain probes; cold throws out of line; the start copied in
     place (no `vector::operator=`); `piece()` only when there are
     statistics.
  5. Period windows: a fast path for a piece inside the current window's
     interior (64 ulps from its edges, beyond the 4-ulp snap of it and of
     its neighbours' shared edges; only once the windows a piece there
     could request exist): the same operations as `accumulate` on that
     window alone. Oracle test: period windows equal the same windows
     declared (which visit every window on every piece) on a jittered grid
     with samples within ±6 ulps of the edges and events — 0 mismatching
     windows bit for bit over 117 grids with both the old and the new
     header (`.scratch/bench/oracle.cpp`); the committed test uses 1e-12.
- **Identity.** Recorder outputs on 12 cases (buck pwl / trbdf2 with ten
  probes incl. i(D1), i(C), p(C), products, period + declared windows,
  store_every = 10 with decimate + times, vsi, Shockley buck, MOSFET,
  saturable inductor, 16-node RLC) — kept rows, event rows (both limits,
  resolution, t_right), windows, periods, counters AND the snapshot's
  recorder state: bit-identical to 2b61202d; recorder on vs off: the same
  step sequence (times and states hashes) on all 12. Goldens 22/22
  identical (no recorder: the default path untouched).
- **Cost after** (instructions per accepted step; base = no recorder):

  | buck, 1 probe | pwl before | pwl after | trbdf2 before | trbdf2 after |
  |---|---|---|---|---|
  | none (base) | 3095 | 3080 | 10986 | 10989 |
  | keep='every' | 4626 (+49 %) | 3569 (+15.9 %) | 13401 (+22 %) | 11700 (+6.5 %) |
  | keep='none', period 1e-4 | 3950 (+28 %) | 3573 (+16.0 %) | 12802 (+17 %) | 11743 (+6.9 %) |
  | keep='every', 4x length | — | +450 (+14.7 %) | — | +559 (+5.6 %) |

  Each extra plain probe (v(n) / state column), 4x length: pwl 26
  (keep='none') / 49 (keep='every'), trbdf2 50 / 67; in the replayed feed
  alone 36 per probe on pwl (16 probes, a third of them v(a,b)).
- **Targets NOT met** (+5 % pwl, +3 % trbdf2). What remains, pwl, one
  probe, keep='every' (~450 per step at 4x): ~170 outside `record/` (loop
  bookkeeping with a listener + the `std::function` hop: measured by the
  return-at-once ablation; changing it is a loop-file edit); in the feed
  (replay 335 per hook step): dispatch ~45, the jump test + state copy
  ~75 (5 entries; it decides whether a jump row is due and cannot be
  dropped without changing event rows), the recorder ~70-90, the
  readings ~15, the 447 event steps through the general path and the
  branches the rest; Python ~25 per kept row (snapshot copy, arrays).
  trbdf2 (replay 566 per hook step): one event row per three hook steps
  (each: two readings of both sides, the event row, the general path of
  the next step) and ~170 per step of fixed Python setup at 3299 steps
  (recorder construction, reading resolution, result arrays), ~45 at 4x.

## 23. Leftovers of slice 5: 4.2, 8.3, 1.4 (2026-11-19)

- **4.2.** `stats.time_average` / `time_rms` (and so `steady_state_stats`
  mean / rms) are the kernel recorder's window statistics
  (`_pulsim._record_pass` over the clipped trace with the window it
  covers exactly): one implementation. `time_window` keeps the clipping,
  the refusals and the repeated-timestamp rule (a duplicate start is
  dropped; an inner duplicate is a zero-length piece in both). Results
  move at rounding level only (different summation order). NOT
  delegated: `_result_views.pl_integral*` — they take per-step right
  limits (`y_start`) and `|y|`, which `_record_pass` does not express
  without event rows per step; the loss paths keep them.
- **8.3.** `Recorder(stream=NativeLiveStream(...))`: the stream is
  attached with one column per probe (probe texts as channel names) and
  its ring handed to the recorder's `RingSink` — `LoopFeed::stream_to`
  in the loop (pwl, trbdf2: rows arrive while the engine runs), the
  `ring=` argument of `_record_pass` on the stored-array pass (exact
  engine: after it). `NativeLiveStream.attach` now resets its reader
  counters (a re-attached stream read nothing from its new ring before).
  Test: the consumer reads exactly the recording's kept rows on the three
  engines, and only the second run's rows after a re-run.
- **1.4.** `docs/result-reference.md` (nav: Result Reference), with the
  note on a run that throws (the feed is detached; re-run with the same
  or fresh `Recorder` objects).
- **Reviewer items left recorded:** the right side read at a diode
  landing (20) and the Coss right side: neither is a small change
  provable against an analytic value in this slice (both need the
  device-state law at the event instant, i.e. R2 of the stepper track).
- **Fresh-context review** (opus, read-only, diff from 2b61202d): no
  bit-identity defect in the fast paths (plain / linear tables, the
  on_step fast step, the cached period window, save / restore). Fixed:
  a loop feed that fell back to the stored pass (`n_dropped > 0`)
  re-attached the stream and pushed every row again into a new ring (now
  the loop's rows stay); a window a few ulps wide averaged to -0 (the
  recorder snaps its edges together; the helpers use the line there,
  test added); docs: the stream's `decimate` applies, `recorder_feed`
  keys per mode, re-attach per run. Left: `save_to` needs a bound
  `SolverSnapshot` (every route that reaches it returns one today); no
  test drives the fast step through a jump / bracket mask change / restore
  mid-window against the general path (covered by the 12-case bit-identity
  compare, not by a committed test); time_average sums step by step
  (CHANGELOG note).

## 24. Cost of a recorder fed in the loop, second pass (0b.10, slice 6, 2026-11-19)

- **Method.** As 22: instructions retired, min of 3, A/B interleaved
  against the merged-base build (b0f7822c's extension with this tree's
  Python). The C++ side alone: the buck through `sim::Simulation`
  (`.scratch/bench/engine_bench.cpp`) with ablations (an empty hooks object,
  a do-nothing step sink, a do-nothing batch sink, pieces of the feed
  compiled out); the feed alone: a real run's hook calls recorded and
  replayed (`replay_b.cpp`). Not committed.
- **Where the instructions went, at the merged base** (C++ only, per
  accepted step, one probe keep='every'): pwl +413 = loop side ~124 (the
  `std::function` step hop, `device_state` / `accepted` tests, the start
  copy) + feed ~290 (recorder row ~110, the jump test and state copy ~80,
  readings and branches ~100); trbdf2 +501 = loop side ~110 + the event
  cycle: TR-BDF2 reports nearly every event (799 of 827) BEFORE the hook
  step that covers it (`t_last < t_ev < t`), so every third hook step went
  through the general path (~1.3k instructions each with the event row:
  `vector::insert` of a few values, `require_bound` three times, the
  out-of-line `eval`, the Eigen state assign).
- **Changes.**
  1. `StepHooks` step sink (`set_step_sink`): one plain function pointer,
     told when the step is contiguous (starts bit for bit where the previous
     call ended: `x_start` / `mask_start` nullptr), and optionally batched:
     contiguous steps under one mask are copied into a 128-row buffer sized
     at `start()` and handed over at a mask change, an event, a non-
     contiguous step, when full and at `flush_steps()` (both loops call it
     after `run_twin`). The common append is inlined into the loop, the
     rest (`step_other`) out of line. `on_step` functions keep their
     signature and run first.
  2. Loops: run-invariant `hook_ds` / `hook_acc`; a `hook_contig` flag
     (pwl: every step but the first; TR-BDF2: unless an attempt in between
     fired no hook, `t == t_start`); TR-BDF2 copies the start only for an
     `on_step` function or a non-contiguous step.
  3. `LoopFeed`: the sink takes contiguous steps without a jump test
     (`xs == nullptr`) and, on the fixed engine with only unit / linear
     readings, batches (readings of a block, then `Recorder::sample_block`:
     columns written per probe, the line moved from the last row). Not on
     TR-BDF2: a batch of ~3 rows cost more than the calls it saved
     (measured: +78 per step). The general path gained the two TR-BDF2
     event steps as straight-line branches (the same operations, without
     the general path's tests).
  4. `Recorder`: `sample_row(t, const Real*)` (the feed's bound row),
     statistics and keep modes other than every / none out of line
     (`sample_slow`), `event()` through the plain-probe table,
     `push_event` by `push_back` (a third of `insert`'s cost for a few
     values), `save_size()` so `LoopFeed::save` reserves once.
- **Identity.** Recorder outputs on the 12 cases bit-identical to the
  merged base (kept rows, event rows, windows, periods, counters, the
  snapshot's recorder state); recorder on vs off: the same step sequence
  on all 12. Goldens 21/21, stateful 40/40, engines 35/35, steps 28/28,
  pwl_identity 390/390, trbdf2_identity 371/371 identical. No recorder:
  buck pwl 3097.0 -> 3102.0 (+0.16 %), vsi pwl 4762.3 -> 4777.7
  (+0.32 %), buck trbdf2 11055.5 -> 11045.8 (-0.09 %), bridge trbdf2
  12840.1 -> 12797.3 (-0.33 %).
- **Cost after** (Python level, `simulate(recorders=...)`, per accepted
  step; base = no recorder 3102 pwl / 11046 trbdf2):

  | buck | merged base | this slice |
  |---|---|---|
  | pwl, 1 probe keep='every' | 3573 (+15.4 %) | 3362 (+8.5 %) |
  | pwl, 1 probe period 1e-4 | 3587 (+15.9 %) | 3433 (+10.7 %) |
  | pwl, 16 probes keep='every' | 4626 | 4161 |
  | pwl keep='every', 4x length | +454 (+14.8 %) | +225 (+7.3 %) |
  | trbdf2, 1 probe keep='every' | 11760 (+6.4 %) | 11622 (+5.2 %) |
  | trbdf2, 1 probe period 1e-4 | 11798 (+6.8 %) | 11691 (+5.8 %) |
  | trbdf2, 16 probes keep='every' | 14228 | 13904 |
  | trbdf2 keep='every', 4x length | +591 (+5.9 %) | +437 (+4.4 %) |

  C++ alone (engine_bench): pwl +413 -> +206, trbdf2 +501 -> +370. Each
  extra plain probe at 4x: pwl 41, trbdf2 80.
- **Targets still NOT met** (+5 % pwl, +3 % trbdf2). What remains, one
  probe keep='every':
  - pwl (+206 C++ per step, + ~20 Python per kept row): the loop side
    ~145 (ablations: the inlined batch append 87 — a 7-double row copy,
    the mask compare, the buffer bookkeeping; the event test's mask
    compare 32 — this existed before; the rest layout), the feed and the
    recorder ~60 per row (readings, column writes, the 447 bracket rows
    through the general path ~22). To go further the loop would have to
    stop copying the state per step (the recorder would read the engine's
    own stored arrays after the run, i.e. the stored pass), or skip the
    mask comparisons that decide the event rows.
  - trbdf2 (+370 per engine step): the loop side 112 (the sink call per
    hook step, the event `std::function`, the engine's own bookkeeping),
    the sink step ~150 per fast hook step (register saves of the sink
    function, mask compare, readings, the row push, the state copy), the
    event cycle ~330 per event (one event per three hook steps: report,
    the left sample, the event row, the next sample); Python ~600k per
    run (~180 per step at 3299 steps: `_checked` + `Recording` 249k,
    `attach_loop_feed` 239k, `feed.result` 138k, `_refuse` 47k,
    `_spec_signature` 41k).
- **Function sizes** (arm64 instructions, the buck bench binary):
  `run_transient` 10807 -> 10844, `run_transient_trbdf2` 26789 -> 27337
  (the inlined batch append at each `tw_on_step` instantiation).
- **Event right sides at diode landings (R2 reviewer item).** A PWL
  diode's right side is its law under the settled mode at the settled
  state: proved against the analytic value — a bridge rectifier on
  TR-BDF2 with zero off conductance reads exactly 0.0 on the right of
  every turn-off (reverse current ~1e-6 A on the left) and never reverse
  current on the right (`test_diode_right_side_is_exactly_zero_after_turn_off`).
  No code change was needed for it. Left recorded, with the missing piece
  named:
  - a CAPACITOR's right current at a landing is the settled probe's
    companion current `g_eq(h_probe)(v_r - v_l) - i_l`; with h_probe at
    femtoseconds it carries `2C·eps·|v|/h_probe` of roundoff (seen 1e-8 A
    of KCL residual on the rectifier, scale 0.5 A). The exact right current
    is the KCL of the right-side mode at fixed capacitor voltages and
    inductor currents: a consistent-current solve at the event instant
    (capacitors as voltage sources, inductors as current sources) that the
    engine does not perform; the feed has no node incidence to do it
    itself. Changing the value would also change the 12-case recorder set
    (buck i(C)), which this slice holds bit-identical.
  - Coss (and every stateful device's) right side uses the left committed
    rate: the stateful histories are committed at step ends, not at the
    post-event probe, so a Coss charge step's closed form (i = C(v)·dv/dt
    of the right mode) has no committed rate to read at the instant. The
    missing piece is the device-state law evaluated at the probe (a
    `device_state` call after the settle with the probe's step), on the
    stepper side.
- **Committed tests for the fast step (reviewer item of 23).**
  `LoopFeed: the fast step through a jump, a mask change and a restore
  mid-window equals the recorder fed by hand` (both engines' conventions:
  the fixed engine's batches and bracket, TR-BDF2's sink step and settled
  event inside the next hook step; five jumps, eight mode changes, a
  save / restore into a new feed at t = 1.16 inside the period window
  [1.0, 1.25]); and on the Python side, the stream after a dropped event
  report (the feed's `n_dropped` forced to 1: the record falls back to the
  stored pass and the stream holds the loop's rows once,
  `test_stream_after_a_dropped_event_report_keeps_the_loop_rows`). No real
  run in the suite drops a report, so it is forced.

- **Fresh-context review** (opus, read-only, diff from 447ee802): the
  no-recorder path byte-identical by construction (every new local is read
  only inside a hook call; `flush_steps` with nothing held returns at
  once); no view read after the state moved (pwl: `x_prev = x` only at the
  step's begin and `mask_start` set right after the hook; TR-BDF2: every
  write of `x` / `x_mask` is followed by `tw_on_step` in the same attempt,
  and an accepted attempt with `t == t_start` clears the flag); no recorded
  value changed (each fast branch traced against the general path).
  Fixed: a comment said a run that throws drops its held rows (they stay
  held until the next `start()`); `set_step_sink` now flushes rows held
  for the sink it replaces (a null batch function could be called);
  a recorder that streams turns batching off (its rows reached the ring up
  to 128 steps late). Left: `LoopFeed::stream_to` after `attach` keeps
  batching (the C++ route; correct, rows later); the `save_size` check is
  an `assert` (gone in release; covered by a debug run of four keep modes).

## Requests to the stepper track

- **R1.** One per-accepted-step call for all engines, after commit:
  `on_step(t_prev, x_start, mask_start, t, x_end, mask_stamped)` where
  `x_start` is the state the step started from (the right limit at
  `t_prev`, after any settle / re-initialisation) — today's
  `StepHooks::accepted` lacks it. With it the recorder needs no seeding
  and pwl / trbdf2 gain right limits (and reinit jumps) for free.
- **R2.** `on_event(t, x_left, mask_left, x_right, mask_right)` after the
  settle at an event instant, on every engine (the exact engine stores
  these rows today; pwl / trbdf2 do not).
- **R3.** At commit, the device interface's pin currents under the
  stamped mode (so `i(dev)` can be a reading in-loop, not only post hoc).
- **R4.** Exact engine: an optional segment-integral callback
  (∫x dt, ∫x xᵀ dt over the LTI segment through
  `dsed/period_integrals.hpp`) so recorders can be exact rather than
  linear-between-samples there.
- **R5 (exact engine, slice 4).** In `dsed/scheduler.hpp`, beside
  `hook_accepted_`: `hooks_->step(t0, x_start, mask_start, t, x_left,
  mask)` per accepted segment and `hooks_->event(t, x_left, mask_left,
  x_right, mask_right)` where the scheduler stores a right limit — one
  call each, so the exact engine can be fed in the loop (memory with
  `store_every`).
- All four: no allocation per step, zero cost with no listener (as
  `StepHooks::empty()`).

## Hand-off

Slice 2 (this branch, after 2b18f11a):
- Done: one result type (1.1-1.3, CHANGELOG), `GridKind` / `RunStats`
  (2.1-2.3), result measures `avg / rms / integral / minmax / at` (4.1,
  part of 4.2-4.3), 0b.8 (`keep='times'`, `RingSink`, `at`), `p()`
  readings and pre-run refusals of inexact `i()` / `p()` (17), in-loop
  feeding through the exact scheduler's `set_hooks` tested
  (`test_exact_queue_ticks.cpp`: equals the stored-array pass of the
  left-limit table to 1e-12), `attach()` keep-every with an undercounting
  `reserve` tested, engine warnings of `simulate(recorders=...)` at the
  caller's line (re-emitted; under `-W error` the run's own exception
  wins).
- Byte compare against 656b894f: 109 circuits x 3 engines (327 cells;
  every public attribute, `v/i` of every observable, warning lists,
  `device_loss_summary`): identical except, on the 100 exact-engine
  cells, `times` list -> array (same bytes) and the new pwl attributes
  (`dt_retries`, `heat_injected`, `n_restart_steps` were absent).
  Goldens 22/22 IDENTICAL (syncbuck_dsed: counters absent -> 0).
  Reference: `pytest -m reference` 368 passed, REFERENCE_STATUS.md
  unchanged. pytest 5214 passed / 108 skipped / 6 xfailed. C++: record +
  dsed targets on Eigen 3.4.0 (13 + 126 cases) and locally (`ctest -R
  'record|dsed'` 32/32). Full ctest NOT run (orchestrator rule: the
  integration tree runs it).
- Open: 0b.5 (option-table row at the Simulation-object integration),
  0b.6 (stepper R1-R3), 0b.7 (snapshot index 17, see tasks), 1.4 result
  reference page, 3, 4.2 delegation of `stats.time_average`, 4.3 PR #140
  check, 5-10 (see 18).

## Hand-off (slice 3, 2026-11-20)

- Done: 0b.6 in-loop feeding (19), event resolution on every engine (19),
  `near` -> `close_to` in `recorder.hpp`, api-reference feeding table.
- Cost per accepted step (instructions retired, in-process, min of 6):
  no recorder — buck pwl 3096.1 (baseline 3093.7, +0.08 %), buck trbdf2
  10959.9 (baseline 10963.1, -0.03 %); one statistics-only recorder (one
  probe, period 1e-4) — pwl 4031.6 (+935, +30 %), trbdf2 12375.5 (+1416,
  +13 %). Not optimised: the probe is evaluated through `ir::Expr`, every
  piece walks the period windows k0-1..k1, and the jump check compares
  the whole state vector.
- Open (not started in this slice):
  - item 3 / section 6: KCL-consistent `i(C)` / `p(C)` and the nonlinear
    kinds' readings at commit through `device_state`
    (`pwl/device_readings.hpp`: `for_each_static_reading`,
    `for_each_stateful_reading`), then the energy-balance test on three
    circuits; until then those readings are refused / stored-array.
  - 0b.7 snapshot: a new pickle index after the 17 fields with a reader
    branch (`python/bindings.cpp` ~4589-4752, SolverSnapshot pickle;
    field-count tests: test_device_state_snapshot, test_loss_port_seams,
    test_snapshot_controller_block, test_switch_state_record,
    test_tick_phase_resume); needs `Recorder` state export / import
    (partial windows, period index, start row, LoopFeed's last state and
    mask); `resume_from` stays refused.
  - 4.2 `stats.time_average` delegation, 8.3 `live_stream` from Python
    over `RingSink`, 1.4 result reference page.
  - The exact engine stays on the stored-array pass: its scheduler hook
    (`set_hooks`) calls `accepted` only (left limits); feeding it in-loop
    needs its `step` / `event` calls in `dsed/scheduler.hpp` (owned by the
    exact-engine agent).

## Hand-off (slice 4, 2026-11-19)

- Done: item 1 device readings in the loop (20), 0b.7 recorder state in
  the snapshot (21, pickle field 18), first cost steps (21), leftovers
  (feed detached after every run; column bounds at the run's start).
- Loop hunks (each the existing `hooks->start` line, now passing the run
  view): `solver/run_transient.hpp:1632` and `:3504` (static path),
  `solver/trbdf2_transient.hpp:1553`. No per-step code in the loops.
- Fresh-context review (opus, read-only): A committed-mode readings and
  C pure observer — no defect; fixed: restore rejected counters above the
  state length (a long `keep='none'` resume threw; test added), a resumed
  run with no hook firing reported "in-loop" (now requires steps from THIS
  run), the pwl bracket read a source at the report's t (now the step's
  end row), the static path's `start` dropped the view, reserve before
  restore (now after), the constant current source read from the pool.
  Recorded, not fixed: the diode-landing right side (20). Checked after
  the review: a split ON a gate edge (buck, 0.42 / 0.45 ms) gives the
  uninterrupted run's 41 event rows on trbdf2 and pwl, one at the seam
  on trbdf2 (no duplicate).
- Open: cost targets (0b.10: a current-window fast path, a leaner feed
  step); R5 (exact engine in the loop); 4.2 delegation, 8.3 `live_stream`
  over `RingSink`, 1.4 result reference page. Eigen 3.4.0: record / perf / step / thermal targets 29/29 at 98419f48.


## Hand-off (slice 5, 2026-11-19)

- Done: 0b.10 cost work (22; targets still NOT met: pwl +16 %, trbdf2
  +6.5 % for one probe keep='every'), 4.2 for `time_average` /
  `time_rms` (23), 8.3 `Recorder(stream=)` (23), 1.4 result reference
  page (23). No loop-file hunk in this slice.
- Open: 0b.10 remainder (~170 instructions per pwl step outside
  `record/`: loop bookkeeping + the `std::function` hop, a loop-file
  change; the jump test + state copy), `pl_integral*` delegation, R5
  (exact engine in the loop), the diode-landing / Coss right sides (R2).
- Verified on this tip: pytest full, `-m reference`, REFERENCE_STATUS.md
  unchanged, ruff, openspec --strict, stubs --check; record + perf + step
  targets on Eigen 3.4.0 (record + perf on Eigen 5). Full ctest NOT run.


## Hand-off (slice 6, 2026-11-19)

- Done: 0b.10 second pass (24: step sink, batches on the fixed engine, the
  TR-BDF2 event steps straight-line; targets still NOT met: keep='every'
  +8.5 % pwl, +5.2 % trbdf2); the diode right side proved exact against
  the analytic 0 after turn-off; committed tests for the fast step (jump,
  mask change, restore mid-window, both engines) and for the stream after
  a dropped event report (forced).
- Loop-file hunks: `run_transient.hpp` (run-invariant `hook_ds` /
  `hook_acc`, `hook_contig` passed to `hooks->step`, `flush_steps` after
  `run_twin`); `trbdf2_transient.hpp` (`hook_ds` hoisted, `hook_fns` /
  `hook_contig` in `run_twin`, `flush_steps` after it).
- Open: 0b.10 remainder (24: the per-step state copy and mask compares in
  the loop, the sink call, ~600k instructions of Python per run on
  trbdf2); the capacitor right side at a diode landing (a consistent-
  current solve at the event instant) and the Coss right side (the
  device-state law at the post-event probe) — both stepper-side;
  `pl_integral*` delegation; R5 (exact engine in the loop).
- Full ctest NOT run on this tip.

## 25. `res.i('C')` on a stored result (task 6.1; 2026-11-29, the owner's delegate, close-out pass 2026-11-29)
Decided: in the coming release `res.i('C')` returns the companion-law
current (BREAKING, migration note in the CHANGELOG when it lands); the
previous derivative stays available as `res.derived.i_smooth(name)`.
Not implemented in this pass.

## 26. The probe set (group 5; 2026-11-30)

- `ProbeSet` is a compile step plus a dispatcher, not a second law: a
  name is parsed (`ProbeSet::parse`), resolved against the circuit
  (`compile`: node ids, the branch, pin `from` / `to`, the mode bit) onto
  the reading `res.i` already took — the branch unknown (inductor,
  transformer windings, voltage-source family, branch-form switch),
  `pwl::LinearBranchLaw` (resistor, PWL switch / diode under each row's
  mode, current sources, VCCS, CCCS, gyrator) or `pwl::static_reading`
  (static Newton kinds, machine phases) — and anything else (capacitor,
  nonlinear capacitor, Lauritzen diode, tailed IGBT, `dev.channel`) is
  `recorded`: Python reads the run's trace through `res.i` /
  `res.device_output`, or refuses naming `record_currents=`.
- `p(dev)` = v(from, to) · (current into `from`); a current source /
  VCCS / CCCS reads OUT of `n_pos`, so its sign is −1 (entry `sign`).
  Checked by Tellegen: Σ p over a capacitor-free circuit with every
  reading kind ≤ 1e-9 of the source power at every solved row.
- `i(dev.from|to)` on a result is `sign · res.i(dev)` (`res.i`'s routing
  for every kind, the composite and the table included), and the kernel's
  own evaluation of the pin forms equals it (tested).
- The mode of a switch / diode for `res.i` is still resolved in Python
  (the recorded mask, else `switch_fn`) and passed as data; `res[...]`
  passes the recorded `switch_states` and refuses without one.
- Nothing runs per step: the set is built and evaluated only when a
  result is read (`res.i`, `res[...]`); the in-loop recorders keep their
  own atoms (`record::Probe`).
- Not done: `res[...]` takes one probe name, not an expression
  (`v(a)*i(b)` is a recorder probe / `res.avg`); probes declared on the
  circuit (`builder.add_probe`) are group 7.

## 27. Probes declared on the circuit, and `what = Probes` (group 7; 2026-11-30)

- Storage: `CircuitBuilder::declare_probe` / `probes()` (a vector of
  names on the builder, so `clone`, `ir::Circuit` and `to_builder` carry
  it with no extra code); `record::declare_probe` resolves the name with
  `ProbeSet::compile` first, so `builder.add_probe`, the netlist YAML
  `circuit.probes:` and the IR `probes:` list all refuse an unknown name
  with the probe set's own error (Python: `NetlistError` + nearest names).
  A name is resolved against the devices present when it is declared.
- Recording: a probe that is a function of the stored row and mode record
  is NOT recorded per step (design D1: "record every device's current
  always" was rejected; the row already has it) — `res[...]` evaluates it.
  A declared `i(C)` / `p(C)` of a linear capacitor (or of a power_mosfet
  composite's C_gd / C_ds) goes through the SAME path as
  `record_currents=`: `attach_xdev_trace` adds its name to
  `OutputTrace::record_capacitors` (one helper, `capacitor_names`, expands
  both). `_XdevTrace.wanted` (C++) reads `probes()`, so a run without
  declared probes executes no new Python (simulate's bytecode ratchet).
  A run whose declared probes are all row functions attaches no trace.
- `RecordOptions(what=Probes([...]))` is a Python dataclass passed in
  `recorders=` (not a new `simulate` keyword: the bytecode ratchet). After
  the run the selected columns are taken (`res[name]`, so bit-equal to the
  full run's reading), the trace reference is dropped and the C++ state
  buffer is released (`SimulationResult::states_withheld`; the `states`
  getter refuses with `UnsupportedError(feature="what")`). The engines
  still store the rows while they run (they read them: resume snapshots,
  the trbdf2 post-run diode check), so the peak memory is a full run's;
  storing only probe columns in the engine is not done.
- Kept on a `what = Probes` result: `times`, the switch mode record and the
  event rows (`right_limit_states`, `inner_events`: per event, not per
  row). The row accessors (`res.v`, `res.i`, `res.avg`, `res.at`) read the
  rows and refuse with the same error; `res[name]` reads the kept columns
  under the name as written (blanks removed; an alias is not mapped).
- `structure_hash` / `value_hash` do not include the declared probes (a
  probe observes the circuit, it does not change it); a cache keyed on them
  (design.py's static cache) may hand back a circuit whose probes differ.
- Fresh-context review (opus, medium): fixed — a built `Circuit` passed
  with `what=Probes` crashed (`probe_compile` on the `Circuit`: now resolved
  on its `to_builder()`); `Probes("v(out)")` iterated characters; the
  refusal named a non-existent `what=All`; 7.5 / 7.6 notes overclaimed
  (event rows kept, no capacitor in the bit-equality list); mental-model
  doc listed the old `to_yaml` keys.

## 28. Decimation on the accepted grid, the DCM boost figure, step starts (8.1, 3.3, 3.2; 2026-11-30)

- **8.1.** `Decimate(n)` (`RecordOptions(when=...)`) is `store_every = n`. On
  the fixed grid nothing changes. On trbdf2 the option table now honours
  `store_every`: the kernel object's run (`sim::Simulation::run`) calls
  `solver::decimate_accepted` after the engine returns, so the trajectory,
  the in-loop recorders and `res.events` are the full run's; kept: rows
  0, n, 2n, ..., the last, both rows on either side of every change of the
  stored switch / gate mask, every row a record points at (right limits,
  re-initialisations, unsolved rows). Every dropped row has its neighbours'
  mask, so each merged interval is one mode: decimation changes the
  quadrature between kept rows, never a jump. Bound used by the test: over
  a merged interval [a, b], |ΔI| ≤ (t_b − t_a)·max|y_k − chord(t_k)|.
  Peak memory is a full run's (the rows exist before the pass); the
  returned result holds the kept rows (capacity released). The trbdf2
  route that bypasses the object (a sweep replay, an uncompilable circuit)
  refuses `store_every > 1` by name. `engine='auto'` without `dt` and with
  `store_every` now runs trbdf2 (it raised before), and a YAML
  `simulation: store_every` on a trbdf2 run, dropped with a warning
  before, is now honoured. Run on the decimated rows: the voltage sanity
  check runs before the pass (every row); the Python missed-commutation
  warning after a trbdf2 run reads the kept rows only. A run that fails
  (`SimulationAborted`) returns its partial result undecimated. Not done: landing
  (8.2), the C++ `Sampling` variant (7.1).
- **3.3 amended.** The 0.0535 A figure is commit 194566bb (2026-11-06,
  "0.05345 A from C·dVout + ∫Vout/RL", the exact engine's reading in that
  build; it reads 0.053402 A today, −0.09 %, after the later exact-engine
  fixes) on the boost of
  `test_switch_state_record._boost(0.7, 500 Ω)`, steady-state window
  t ≥ 2 ms (`test_switched_branch_charge_closes_in_steady_state`). Today
  D1 reads 0.053366 (pwl, T/1000) / 0.053401 (trbdf2) / 0.053402 A
  (exact), each equal to its load's KCL charge within 1e-4. The task is
  amended to 0.0534 A and tested with event rows requested.
- **3.2 kept as is.** Measured on that boost with event rows requested,
  feeding `res.events` right limits (`settled` / `exact`, t_right = t) to
  `step_start_states`: trbdf2 moves D1 / Q averages by ≤ 1.2e-6 relative;
  pwl moves D1 0.0533664 → 0.053665 A (+0.56 %; the exact engine reads
  0.053402) and Q 0.1499614 → 0.1496618 A (−0.20 %). On pwl the
  trapezoidal step starts from the stored left state's history, so the
  load's KCL charge closes with the left-limit line (to 1e-9) and the
  right-limit line moves D1 away from both oracles. And pwl computes
  right limits only when event rows are requested (a run that asks for
  nothing pays nothing), so reading them would make every loss reading
  depend on what a recorder asked for. The exact engine's
  `step_start_states` already reads the right limits `res.events` is
  mapped from.

## 29. A chain with no Rate resumes exactly; Times landing on trbdf2; Signal on every reader (8.2, 8.4, 9.1, 9.2; 2026-11-30)

- **Resume of a chain with no `Rate` (known-limitations, found 2026-11-30).**
  Mechanism, measured: the fixed engine calls a step observer at (t_start,
  x_0) once, then (t_k, x_{k-1}) before step k. A run stopped at t_s made
  its last call at (t_s, x_{s-1}); the resumed run primes at (t_s, x_s).
  The unsplit run has no call at (t_s, x_s): the resumed graph evaluated
  its every-step blocks twice at the label t_s (channel history
  `[..., 2.04e-4, 2.05e-4, 2.05e-4, 2.06e-4]`, 402 rows against 401; an
  accumulator 301.72 against 300.85). The earlier guess ("the step at the
  split is evaluated twice") was right about the label; the second call
  carries the resumed state, not the same one. Rate groups were already
  exact: their tick at the horizon is left out by the first run and served
  at the prime with the stored state (`horizon_x`). Fix in the graph, not
  the engine (the prime is what serves that horizon tick, and a fresh
  controller on a resume still needs its first call): after
  `restore_state`, a call at the label of the graph's last evaluation
  skips group 0 (no-rate observer: the whole call; `observe_fixed_step`:
  group 0, the rate ticks still run). `step()` now keeps `last_t_` (the
  no-rate path never set it), so a snapshot of a no-rate graph carries the
  instant of its last evaluation; `dump_state` / `load_state` leave the
  flag as they found it. A plain Python `step_observer` still sees the
  extra call (known-limitations).
- **8.2 landing.** trbdf2 has the queue and the landing rule (ticks,
  source corners, gate edges in `tb_clamp`); `Recorder(keep='times',
  land=True)` passes its times to `TrBdf2Options::output_land_times`
  (through `Simulation::set_output_land_times`), and each one ends a step
  by the tick landing rule: no restart, no gate re-sample, and the
  "extend a step past an edge to t_end" shortcut does not skip one. The
  recorder's existing rule (a requested time equal to a sample takes the
  sample, `interpolated` False) then keeps the solved state. Oracle: with
  times kT the landed run and a run with no-op controller ticks at period
  T take the same steps and states bit for bit. Default `land=False`
  (design D said `land = true`): landing adds steps, so a default `True`
  would move every existing `keep='times'` trbdf2 run. Fixed grid: no
  landing (the restart rule's split is the only sub-grid step and it is
  being reworked on another line); a time on a grid point is a sample,
  others interpolated and flagged. Exact engine: its stored rows (its
  `dt_out` grid lands uniform outputs). `Period{T}` is not a separate
  type: `times=offset + k·T`.
- **9.1 / 9.2.** `res.i` (every kind), `res.p`, `res[...]` and
  `Recording[probe]` return a `Signal` exactly where `res.v` does (the
  result's memo of the grid answer; a recording caches its own answer, a
  bool). The `GridWarning`-as-error filter is NOT committed: under it the
  suite fails 121 tests (transmission_line 39, dc_operating_point 17,
  engine_conformance 12, hostile_circuits 10, circuit_yaml 8,
  partial_results 6, engine_auto 4, globalization_promotion 3, and 2 or 1
  in stored_kind_coverage, simulation_object, sensitivity_step,
  phase2_review_fixes, newton_device_currents, engine_default_routing,
  dsed_refuses_wrong_answers, circuit_params, restart_rule_integration,
  python_bindings, nonlinear_diode_retired, fixed_step_event_splitting,
  device_path_equivalence, ac_linearize); every one passes without it.
  Each reads an unweighted mean of a variable-step trace: converting them
  (to `.avg()` or `np.asarray(...)` where a sample mean is meant) is the
  rest of 9.2.


## 30. `Recorder(keep='times', land=...)` default (the owner, 2026-11-30)
The default stays `land=False` on the integration branch (entry 29: a
default `True` adds steps to every existing `keep='times'` trbdf2 run).
Flipping it to the design's `True` is a release-branch item, with the
other number-moving default flips.

## 31. The "121 failures under `-W error::GridWarning`" are not GridWarnings (2026-11-30, closures line)
Re-run of entry 29's 22 files with `-W error::pulsim._signal.GridWarning`
on the command line: 121 failed again, but no failure is a
`GridWarning`: the `E` lines are 71 `RetiredDeviceError` and 50
`TypeError`. The command-line filter imports `pulsim` (to resolve the
category) from `python/` before `python/tests/conftest.py` clears the
modules and re-imports them through `build/python` (a symlink to the same
source), so two copies of each module and exception class exist and
`pytest.raises(<class>)` of one copy misses the other's raise. With the
ini form (`-o filterwarnings=error::pulsim._signal.GridWarning`, resolved
after conftest) `test_ac_linearize.py` fails 1 of 25 (a
`RetiredDeviceError` despite `allow_non_passive=True`; not diagnosed).
So the count of tests that really take a plain mean of a variable-step
trace is not known yet; the filter stays out of `pyproject.toml`.

## 32. `GridWarning` is an error in the suite; the 121 failures were one double import (9.2, 4.4; 2026-12-01, grid-warning line)
Entry 31 is corrected: the ini form does NOT resolve the class after
conftest. pytest 8.4 wraps `pytest_load_initial_conftests` in
`catch_warnings_for_item`, whose `apply_warning_filters` imports the
category's module for the ini and the `-W` spelling alike, so `pulsim` is
imported from `python/` before `python/tests/conftest.py` runs. The conftest
then saw a module outside `build/python/pulsim` (a symlink to the same
source), cleared `sys.modules` and imported a second copy, which wrapped the
shared native `CircuitBuilder` methods a second time: the outer
`add_nonlinear_diode` wrapper drops `allow_non_passive`, hence the
`RetiredDeviceError`s, and the outer `_circuit_ir` wrapper the `TypeError`s.
A full run with the ini form on the old conftest: 121 failed, none of them a
`GridWarning`. Fix: the conftest compares real paths, so a pulsim that is
already the build tree's source is kept (`-W` then works too:
`test_ac_linearize.py` 25 passed; it failed 1 before).

With that fix the full suite under the filter: 8174 passed, 0 failed. No
test and no library path takes a plain `.mean()` / `.std()` / `np.mean` /
`np.std` of a non-uniform `Signal`; nothing was converted and no asserted
number moved. The library sites that do take plain means were read: each is
on a uniform grid (a fixed `dt`, or resampled first: `ac_analysis`,
`plot.scope_fft`, the B-H spectrum in `losses`), a one-sample fallback after
the time-weighted branch (`losses`, `_result_views.fraction`), or on plain
state arrays. The live `Scope` readouts (`scope.py`: cursor mean / RMS,
ripple mean / RMS, duty as a fraction of samples) are sample statistics of
whatever grid is streamed into the ring buffer: a defect candidate on a
variable-step stream, not a `Signal` path, left for its own change.

The filter is an autouse fixture in `python/tests/conftest.py`
(`_grid_warning_is_an_error`), not ini `filterwarnings` (the reviewer
refuted the ini form): an ini category is imported before the conftest sets
the path, so a checkout run without `PYTHONPATH` stopped at startup on the
stale site-packages pulsim (no `pulsim._signal`) instead of reaching the
conftest's own redirect / stale-install check; and `filterwarnings` marks
are applied after the ini filters, so `ignore::UserWarning` on two tests
(`GridWarning` is a `UserWarning`) would have hidden a plain mean there.
The fixture runs after the marks (a planted `np.mean` under that mark
fails) and imports nothing early. Tests that silence warnings with
`warnings.catch_warnings()` + `simplefilter("ignore")` inside their body
still hide it: the reviewer's AST scan found no mean / std inside such a
block (helpers they call are not covered by that scan).
`test_signal.py::test_the_suite_runs_with_grid_warning_as_an_error` fails
without the fixture (checked). Full suite with the fixture: 8175 passed, 0 failed; `-m reference` 415
passed. The example scripts that take means were
run under the same filter (CI runs them in subprocesses, outside pytest's
filters): see 4.4.

## 33. Two task texts narrowed (the owner, 2026-12-01)
- 6.2: the per-step `∫i dt = C·Δv` to 1e-12 holds by method only on pwl (trapezoid: 1.9e-19 of a
  1.2e-6 C·Δv on a stored result); on TR-BDF2 the BDF2 stage is not the trapezoid (6.5e-10 of
  1.2e-5), so the per-step clause is limited to pwl. The task stays open for that check.
- 7.2: the `bdf1.hpp` push sites are dropped from the task: bdf1 is being retired
  (`refactor-unified-transient-stepper` 10.x replaces it with the stepper's backward Euler; on the
  release branch it refuses branch-form devices by name, `update-number-changing-release` 1.7), so a feed there would be
  deleted with it. The rest of 7.2 stays open.

## 34. Task 6.2 narrowed to trapezoidal steps (the maintainer, 2026-12-11)
- The per-step `∫i dt = C·Δv` identity on pwl is specified on trapezoidal steps. On the default
  fixed engine's restart steps (the restart rule's SDIRK start at an event) the stored-sample
  reading differs from C·Δv by an h³ reporting term while KCL holds at every stored sample
  (settled by an earlier review: 1.2e-7 relative per step, 5.6e-9 over the whole run). Met by
  `test_recorder_device_readings.py::test_capacitor_charge_per_step_on_the_trapezoidal_fixed_step`
  (restart-less pwl, every step after the first, band 200·ε·C·|v|).

