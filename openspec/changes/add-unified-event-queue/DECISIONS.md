# Decisions taken while implementing add-unified-event-queue

## 1. The queue (task 2.1) — `core/include/pulsim/events/event_queue.hpp`

- **Linear scan, not a binary heap.** A run registers a handful of sources
  (one gate source, one periodic source per control rate, the end of the
  run). A scan of that many slots is cheaper than heap maintenance and
  needs no reordering on `invalidate`. Marked in the header as a
  `shortcut:` with the upgrade condition (more than ~32 sources).
- **Three source shapes instead of one `TimeSource` concept.**
  `add_periodic(kind, Rate)` (integer counter, the k-th event is
  `(t0 + offset) + k·period` computed directly), `add_function(kind,
  next)` (an oracle "first event strictly after t": the analytic gate
  edges of `SwitchSchedule`, `NativePwm2Switch`, `NativeMultiMaskPwm`),
  `add_located(kind)` (events a locator finds: the bisection of an opaque
  gate function) and `add_once(kind, t)` (the end of the run). They cover
  every source the engines have today; a concept with type erasure would
  add code and no caller.
- **Half-open run.** A periodic source fires at every `k ≥ 0` with
  `t_k < t_end` (the `fix-control-tick-semantics` rule, open question 6):
  about `ceil((t_end − t0 − offset)/period)` events; when that quotient is
  within rounding of an integer the `t_k < t_end` test decides (T = 1e-3/3
  over 50 ms gives 151, not 150). An exhausted source reports `+inf`.
- **Simultaneity is the caller's tolerance, applied as today.**
  `take_due(t, tol, kinds)` takes a source's event when `t >= t_k − tol`,
  written exactly that way: the TR-BDF2 engine passes its `h_min`, the
  comparison it used before, so the tick instants and counts did not move.
  `dsed/time_eps.hpp`'s rule is the natural default for new callers; it is
  not imposed because it would have changed which TR-BDF2 steps fire a
  tick.
- **Order at one instant (D2)** is `Kind` order (sample, tick, gate edge,
  breakpoint, end), then registration order inside a kind. Tested with
  sources registered in the reverse order.
- **Lazy oracle refresh** (`next_after(id, t)`): a function source asks its
  oracle only when its pending edge is invalid (a tick invalidated it) or
  no longer after `t`; a located source drops an edge it has passed. This
  is the TR-BDF2 edge cache's rule moved into the queue, unchanged.
- **Allocation**: `start` sizes the take buffer (the only allocation);
  `take_due`, `next_after`, `next_of`, `invalidate`, `locate` allocate
  nothing (`[event_queue]` case of `core/tests/perf/test_zero_alloc.cpp`:
  10 000 steps with two tick rates, a six-edge gate oracle invalidated
  every 97 steps, zero `operator new`). The engine builds its queue per
  run (setup); the test covers the queue, not the engine's loop.
- **Bit-equality across compilers**: `(t0 + offset) + k*period` is two
  roundings; the tree is built with `-ffp-contract=off` (CMakeLists.txt)
  and MSVC's /fp:precise does not contract, so no compiler fuses it into an
  FMA and every engine, platform and the old Python scheduler compute the
  same double (see 5). The unit tests compare against the queue's own
  `periodic_time` exactly and against an independent product to 1e-12 of a
  period.
- `invalidate(id)` leaves periodic and one-shot sources alone (their
  events depend on no register), like `invalidate(Kind)`. An oracle that
  answers a time not after its own event is asked again by the next
  `next_after` instead of being re-taken (an endless loop otherwise).

## 2. TR-BDF2 on the queue (task 2.4)

- Tick sources (one per controller rate, ids 0..n−1 = the source index
  `j` of `tick_fn(j, t, x)`), the gate-edge source (the analytic oracle
  when the binding found one, else a located source the sampling and
  bisection write with `locate`) and the end of the run are registered on
  one queue. The tick block is `take_due(t, h_min, ControlTick)`; the tick
  landing, the post-event commit guard and the post-event sample guard
  read `next_of(ControlTick)`; the edge landing reads
  `next_after(edge_src, t)`; a tick invalidates the gate source; the step
  clamp reads the end-of-run event (`next_of(EndOfRun)`, equal to
  `t_end`); the loop condition still reads `t_end`.
- **The three landing clamps keep their own comparisons.** The tick clamp
  is `t_tick − t < h`, the breakpoint and edge clamps `t_x <= t + h`, in
  that order, each followed by `max(·, h_min)`, and the engine needs to
  know which one landed (`landed_on_edge`, `landed_on_bp`). Replacing them
  by one `h = min(h, next_landing() − t)` changes which comparison decides
  a tie at the last bit, and so the accepted-step sequence; the migration
  invariant is an identical sequence. The single landing belongs to the
  unified stepper (`refactor-unified-transient-stepper`), which may change
  sequences.
- **Source breakpoints stay in the engine** (`next_breakpoint_after`):
  they are recomputed from `t + h_min/2` at every step, which a cached
  pending event would not reproduce at the last bit. Moving them is task
  7.1.
- Oracle (task 2.5): `.scratch/probe/golden_baseline.py` (the golden
  compare of earlier batches plus 13 cases for this change: one and two
  closed loops, a loop plus a 20 kHz monitor, a periodic observer, an
  opaque Python gate, a dead-time pair and a pulse-driven RC on trbdf2;
  closed loops and a dead-time pair on pwl; an opaque gate and a closed
  loop on dsed). All 34 byte-identical (times, states, switch states,
  every TR-BDF2 counter, kernel counters) against the tree before the
  change (a50a2c77).

## 3. Rate offsets on trbdf2 (part of task 4.1)

- `TrBdf2Options::observer_offsets` (parallel to `observer_periods`,
  empty = 0) registers `Rate{T_j, offset_j}` on the queue;
  `ControlPlan.for_variable_step` passes the control graph's group
  offsets (zeros for closed loops and observers), and the
  `control_rate_offset` refusal is removed. A `compute_delay` time is
  still refused (it needs a second event per tick).
- The graph's tick handler learned `t0` from its first call; with an
  offset that call is at `t0 + min offset`, so `observe_tick` now sets
  `t0 = t − min_group_offset()` (exact at t_start = 0; at other starts it
  can differ by an ulp, inside the graph's 1e-9·period tick tolerance;
  tested at t_start = 3e-4 s).
- Not done in 4.1: `add_tick` / `TickInfo{scheduled_t, k}` (the handlers
  still receive the step time, which on trbdf2 is the tick time); the
  fixed engine's ticks are still Python (`FixedStepTicks`).

## 4. The control graph's PWM gate is a modulator with edges (towards group 6)

Superseded at the merge of integration batch 11 (a0ae6bb8). Slice 1
implemented the gate's edge declaration (db687962) at the same time as the
control graph's G23, which batch 11 merged. The merge keeps ONE
implementation, G23's: `ChainPwmGate::next_edge_after`, the adapter branch
in `switch_fn_adapter.hpp`, and `make_combined_switch_fn` building a
`SwitchSchedule` with `follows_controller = true`. What this change adds
on top is only the consumer: trbdf2 reads that oracle through the queue's
gate source, and a tick invalidates it (the duty-register invalidation of
D3 without a separate register type; `CarrierPwm` / `DutyRegister` /
`LatchPolicy` are group 6). Slice 1's test file
`python/tests/test_control_graph_gate_edges.py` is kept: it checks the
edges equal `make_pwm_switch_fn`'s exactly, that the mask is constant
between edges, the trbdf2 counters of a landed closed loop, and the
combination.

The closed-loop reference rows are those of a0ae6bb8 (cl_boost_pi agree on
trbdf2 and pwl+split; ll14 / ll15 disagree as frozen there). Slice 1 called
the ll14/ll15 trbdf2 movement a cost of losing the gate-sampling step cap;
the control-graph agent's diagnosis replaces that: trbdf2 records no
post-edge sample when a rising edge falls on a control tick (the reference
and the cell then differ on V(sw) between samples), plus a sticky
narrowest-pulse cap. Both are fixed in `trbdf2_transient.hpp` by the
TR-BDF2 track, not here; no step cap from the modulator's period is added.

## 5. The fixed engine's ticks on the queue (group 5), step hooks, breakpoints

- **Ticks.** `run_transient(..., const events::TickPlan* ticks, events::StepHooks* hooks)`:
  the kernel registers one periodic `ControlTick` source per Python tick source
  and runs `take_due(t, 1e-9*dt)` at every observer call (the priming call at
  `t_start` included), BEFORE the observer. The queue is started with
  `t_end - 1e-9*dt` as its end, which is the old Python rule
  (`due < t_end - tol`) written once. `_control_plan.FixedStepTicks` is
  deleted; `ControlPlan.fixed_tick_kwargs()` passes `tick_periods` /
  `tick_fns`; counts and lateness come back as
  `SimulationResult.kernel_tick_counts` / `kernel_tick_jitter_max` and are
  copied into `control_tick_counts` / `control_tick_jitter_max` as before.
- **Tick instants are the same doubles.** The Python scheduler computed
  `t0 + k*T` (two roundings, no FMA); the queue computes
  `(t0 + 0.0) + k*T` and the whole tree is built with `-ffp-contract=off`
  (CMakeLists.txt; MSVC /fp:precise does not contract), so the instant is
  the same double, not merely a correctly rounded neighbour. (This also
  corrects DECISIONS 1's "may be contracted to an FMA": not with this
  build.) Drift: event k is computed from k directly, so the error is one
  rounding of `k*T` plus one of the sum at any k; over 1e9 periods the
  relative error stays ~2 ulp of t_k, with no accumulation.
- **Order kept.** Before, the fixed engine's observer ran, per step: the
  internal drivers simulate() puts in front (MMC arms, `on_cache` hooks),
  the closed-loop graphs (label time), the Python tick sources, the
  every-step observers, the C blocks. The kernel keeps that order: what ran
  before the ticks is `TickPlan::before` (`run_transient(tick_before=)`),
  what ran after is the observer. (A first version ran the ticks before
  the whole observer; the review found it moved MMC and `on_cache` runs.)
  Graph-plus-Python-tick runs now compose the graphs into one C++ observer
  instead of a Python loop over them; covered by the golden cases
  clmon_pwl / clmon_split.
- **Speed.** Python ticks used to put a Python object (`FixedStepTicks`) in
  the observer, so every step crossed into Python even when no tick was due;
  now Python is entered only at a tick, and a run whose other observers are
  all C++ graphs takes the composed C++ observer.
- **Mask reuse between oracle edges (5.1, second half) is not done.** Reusing
  the mask of `switch_fn(t_last)` until the oracle's next edge is bit-identical
  only if the oracle and the mask function agree to the last bit at an edge
  that falls on a grid point (a 100 kHz PWM at dt = 1e-7 puts every edge on
  the grid). `NativePwm2Switch` shares `pwm_phase` between both, a Python
  `next_edge_after` need not; the gate memo already makes one call per
  distinct time. Left for the unified stepper, which may change sequences.
- **Event splitting reads the same oracle** (`next_edge_fn` with its
  passed/invalidated cache); moving that cache into a queue source is a
  rename with identical semantics and was not needed for the gate.
- **Step hooks** (`events/step_hooks.hpp`, the commutation callback the
  in-kernel event losses hook on, its task 3.1): `on_accept(t_prev, t, x,
  mask)` once per accepted step and `on_commutation({t, before, after,
  x_before, x_after})` when the solved mask changes between two accepted
  steps. Wired in pwl (dynamic and static paths) and trbdf2 (the three
  accept sites: normal step, post-edge commit, diode landing; the
  post-event probe sample, which trbdf2 may drop later, is not an accepted
  step). dsed is not wired. No listener: one branch per step, results
  unchanged. Zero allocation after `start` (tested on pwl).
- **Source breakpoints and the run end on trbdf2's queue (7.1, trbdf2 part).**
  The corner table is a `SourceBreakpoint` function source asked at
  `t + h_min/2`, refreshed only when passed; the loop end reads the
  `EndOfRun` event. Every corner table holds offset 0, so a cached corner
  P > q implies q sits in the same period as when P was found and a fresh
  query returns P (review). "No corner" (+inf) is not cached: a single-
  offset table (PWM source at duty 0 or 1) with a user h_min below
  ulp(t) can answer +inf once from the floor index, and the old per-step
  query recovered on the next step.

## 6. A short pulse at a period boundary (the exact engine's dropped pair)

- The exact engine lost both edges of a PWM at D = 1 − 1e-7 (a 1e-12 s
  pulse at the period end) and gave 0 W. Its scheduler asks
  `next_edge_after(t)` and skips an answer that is `near_time` of the edge
  it just fired (`dsed/scheduler.hpp` `next_time_event_` / the `past`
  lambda): two distinct edges closer than its time tolerance are taken for
  one.
- The queue consumes events by identity, not by time: a function source
  holds ONE pending edge; `take_due` takes it and refills from
  `next(ev.t)`, strictly after the edge just taken, however close. An
  engine that calls `take_due(t, tol)` until it returns nothing gets both
  edges of the pulse, in order, each with its own `ev.t`; a tolerance wider
  than the pulse still yields two events. Tested in
  `core/tests/modes/test_event_queue.cpp` with the real `NativePwm2Switch`
  at D = 1 − 1e-7 (tolerances 0, 1e-15, 1e-11) and with a one-ulp pulse at
  1000 period boundaries; both exact (integer / nextafter arithmetic).
- `scheduler.hpp` is owned by the exact-engine agent and is being changed
  there; it is NOT edited here. What its consumption site needs: register
  the switch function's oracle (`next_edge_after`) and the source corners
  (`next_source_corner_after`) as `add_function(Kind::GateEdge, …)` /
  `add_function(Kind::SourceBreakpoint, …)` on one `EventQueue`; replace
  `next_gate_edge_(t)` by `queue.next_landing()` after
  `queue.next_after(id, t)` on each source; at a landed edge call
  `take_due(t_gate, eps)` in a loop and fire each event at `ev.t` in the
  order returned (Kind, then registration); drop the `near_time(r,
  last_time_event_t_)` skip, which identity consumption makes unnecessary;
  `invalidate(GateEdge)` after a control tick. Opaque Python gates keep
  their poll until the shared `SampledGate` adapter (group 3) exists.

## 7. Gate sources and the carrier modulator (tasks 2.2, part of 6.1)

`core/include/pulsim/events/gate_source.hpp` holds both, one header
instead of the `gate_source.hpp` + `modulator.hpp` pair the tasks name:
the modulator is a gate source and nothing else uses it yet.

- A source states `owned_bits`, `resolution` (0 = exact edges), `apply`
  (writes only its bits) and `next_edge`. `GateSet` composes BY INDEX: a
  bit outside the circuit, or one already owned, is refused naming the bit
  and both sources; an unowned bit stays OFF. `to_schedule()` gives the
  engines a `SwitchSchedule`, with edges only when every source is exact,
  so the engines need no new entry point.
- `CarrierPwm` reuses `pwm_phase` and `make_*_fn`'s thresholds, so for a
  constant duty its masks and edges equal `make_pwm_switch_fn` /
  `make_dead_time_pwm_pair_fn` bit for bit (tested on grid points, edges
  and their one-ulp neighbours).
- `DutyRegister::AtCarrierStart` latches by carrier PERIOD INDEX (with the
  carrier's own snap), not by comparing t with the period-start time, so
  the register and the modulator never disagree about which period an
  instant within the snap tolerance belongs to. The period start is always
  one of `next_constant_crossing`'s candidates, so a latch is never missed.
- Not done: `EdgeList`, the Python bindings, and wiring `bind_pi_to_switch`
  (6.2) — the control graph's PWM gate (section 4) already gives the
  closed-loop rows their edges, and moving it onto `CarrierPwm` must keep
  a0ae6bb8's rows byte-identical; that is the next step, not this one.

## 8. Published signatures (for the control-graph and event-losses agents)

Stable as of this commit; all in `namespace pulsim::events`.

| need | signature | header |
|---|---|---|
| tick registration (control graph 6.1) | `std::uint32_t EventQueue::add_periodic(Kind::ControlTick, Rate{period, offset, origin = NaN}, bool lands = true)`; engine entry: `run_transient(..., const TickPlan* ticks)` with `TickPlan{std::vector<Rate> rates; fn(std::uint32_t j, const TickInfo& {scheduled_t, k}, Real t, const Vector& x); before(Real t, const Vector& x)}`; trbdf2: `TrBdf2Options::observer_periods / observer_offsets / observer_origin` | `event_queue.hpp`, `run_transient.hpp`, `trbdf2_transient.hpp` |
| modulator latch and dead time as queue events (control graph 6.2) | `CarrierPwm{T, phase, const DutyRegister* duty, Index hs, Index ls = -1, Real dead_time = 0}`, `DutyRegister{value, LatchPolicy::{Immediate, AtCarrierStart}, T, phase}::write(Real v, Real scheduled_t)`; `GateSet::add(gate, name)` then `GateSet::to_schedule()` gives the engines the edges (dead-time edges and the carrier start that latches a held duty are among them); after a write, `EventQueue::invalidate(edge_src)` (trbdf2) | `gate_source.hpp` |
| commutation callback (event losses 3.1) | `StepHooks::on_commutation(std::function<void(const Commutation&)>)`, `Commutation{Real t; const SwitchStateMask& before, after; const Vector& x_before, x_after}`; `StepHooks::on_accept(fn(Real t_prev, Real t, const Vector& x, const SwitchStateMask& mask))`; engines: `run_transient(..., TickPlan*, StepHooks* hooks)`, `run_transient_trbdf2(..., StepHooks* hooks)` | `step_hooks.hpp` |

**Tick phase on resume.** `Rate::origin` (NaN = the run's t0) puts a
periodic source on the grid `(origin + offset) + k*period` and starts it at
the first instant `>= t0 - t0_tol` (`EventQueue::start(t0, t_end,
t0_tol)`; the fixed engine passes its take tolerance `1e-9*dt`, the same
tolerance that left that tick out of the previous run's end). `TickInfo::k`
is then the index on the original grid. Python: `run_transient(...,
tick_origin=)` and `run_transient_trbdf2(..., observer_origin=)`. A run
resumed at 1.53 ms with origin 0 ticks at 1.6, 1.7, 1.8 ms. On trbdf2 these
are bit-equal to the uninterrupted run (tested). On the fixed engine the
scheduled instants are bit-equal, and the step time is the first grid point
of the resumed grid at or after each instant. NOT done: carrying the origin
in `resume_from` snapshots and lifting `simulate()`'s trbdf2 resume
refusal. That is the caller's wiring: pass the original `t_start` as the
origin.

**`control_tick="state"`** (control-graph branch, not yet on
feat/core-integration). The kernel tick sources call `fn(j, info, t, x)`
with the step's (t, x), which is the "label" mode. "state" mode samples at
the state time; when that branch merges, it maps onto `TickPlan::fn`
reading `info.scheduled_t` against `t`. Both modes must stay bit-identical
to `FixedStepTicks`, so this needs a golden row each. Pending merge.

## 9. The exact engine on the queue (groups 3 + 7, consumption site)

`dsed/scheduler.hpp`, `PEDSimulator` only (the BDF2 and auto schedulers
are untouched and refuse ticks: `simulate()` routes a run with controllers
to the event-driven integrator, an explicit `integrator='bdf2'` is
refused by name). Functions touched: `simulate()` (queue start, ticks at
t = 0, the loop-top tick block, the two landing sites), `next_gate_edge_`
(now reads the queue), `next_time_event_` (the probe horizon also stops
at the next tick), `next_switch_edge_` (deleted, its poll inlined);
added `start_time_events_`, `tick_due_`, `run_due_ticks_`, `set_ticks`,
`tick_counts`.

- **One queue per run**: tick sources (ids 0..n-1 = the plan's j), the
  gate oracle (`GateEdge`), the source corners (`SourceBreakpoint`).
- **The oracles are asked at every step, as before.** A cached edge is
  NOT bit-identical: the three-phase SPWM oracle answers the same edge
  one ulp apart depending on the query point (vsi_dsed moved by 8.7e-19 s
  in times, 2e-12 in states with the lazy refresh). So both sources are
  invalidated before each `next_after`; caching belongs to the unified
  stepper, which may change sequences. The poll of a gate with no oracle
  is unchanged.
- **Ticks land like gate edges**: the step target is
  `min(t_gate, t_end, next tick)`. At a landing that is an edge, a tick or
  both, the ticks of that instant run FIRST (D2), then the existing gate
  event samples the switch function at the right limit (dropped when the
  mask did not change), so a duty written at a period start already
  decides that period's rising edge (tested: duty 0 written at the 5th
  period start keeps the switch OFF from that instant). A tick
  invalidates the gate source and the RK45 FSAL slope (a driven source
  may have jumped). Take tolerance: `max(1e-12, 8 eps |t|)`, the
  engine's `near_time` rule. Ticks run with the full MNA state rebuilt
  through the current mode (`recover_full`); the step time equals the
  scheduled instant to that tolerance.
- **Count rule** as everywhere: instants `t_k < t_end`.
- **A tick and a diode event at one instant** are ordered by path: on the
  exact path a diode root located at the very end of the step fires
  first and the tick runs at the next loop top on the projected state;
  on the RK45 path a root at the step end is not taken and the tick runs
  on the pre-event state. Both are one instant; D2 does not order state
  events against ticks (that is group 11's single selection).
- A native-adapter rejection with controllers raises the named
  `step_observer` refusal; `sensitivities=` with controllers is refused
  (the sensitivity run has no ticks).
- **t_start != 0 with controllers is refused**: the engine runs its gate
  in local time from 0, the controller in `simulate()`'s time.
- Result: the six closed-loop reference circuits were refused on dsed
  for want of ticks. Now cl_boost_pi 1.3e-6, cl_buck_aggressive_pi
  3.2e-5, cl_buck_pi 1.8e-5 agree; ll14 / ll15 / ll16 are refused for a
  Shockley diode (a Newton device the exact engine does not run), which
  their earlier refusal had hidden. Open-loop dsed byte-identical (buck,
  buck at dt, VSI, pulse RC, sync buck, opaque gate).
- Not allocation-free: the exact engine's RK45 step returns vectors per
  step, so the zero-alloc test is not extended to it; the queue calls
  themselves allocate nothing after `start`.

## 10. A declared monitor (`Kind::Monitor`)

The TR-BDF2 branch had added no monitor kind (checked:
`git log origin/feat/core-p2-trbdf2 -- core/include/pulsim/events`), so it
is added here, appended to the enum so no existing value moves:
`Kind::Monitor = 5` (`kAllKinds` 0x3F), last at an instant (since
DECISIONS 18: last but `OutputSample` = 6; `kAllKinds` 0x7E).

- A monitor source is registered with `lands = false`. Engines call it at
  the first accepted step at or after each instant (`t >= t_k - tol`),
  with that step's (t, x), and once more after the loop for instants
  inside the last step, so the count is the controllers' rule,
  ceil(span / T). It never ends a step, never invalidates the gate,
  never resets the RK45 slope and is not read by any landing or cap
  (those read `next_of(Kind::ControlTick)`), so the trajectory is
  bit-identical to the run without it.
- `TickPlan::monitor` (per rate, empty = none), `TrBdf2Options::
  observer_monitors` (trbdf2 consumption sites: the registration and the
  loop-top tick call), dsed `tick_monitors`. The fixed engine has no
  landings: a monitor ticks there like any source (unchanged).
- Python: `pulsim.control.Monitor(fn, period)` passed as `step_observer`;
  `_control_plan.monitor_flags` tells the engines. Tested bit-identical
  on pwl, trbdf2 and dsed (times and states), with a control that the
  same observer undeclared does move the run.
- A monitor's `t` is the accepted step's time, not its scheduled
  instant (dense output at the instant is not done); on dsed it runs at
  the loop top, so at an event instant it sees the post-event state.
  A step that spans several instants calls each one (`take_due` is
  repeated until none is due; a 1 us monitor under 20 kHz PWM: 2000
  calls in 2 ms on trbdf2 and dsed, runs still bit-identical).
- dsed: ticks force the event-driven (rk45) integrator. For a monitor
  alone on a diode-free circuit that would change the integrator the run
  uses, so it is refused unless `integrator='rk45'` is passed.

## 11. Step hooks on the exact engine (event losses task 3.1)

`PEDSimulator::set_hooks(StepHooks*)`: `start` after the t = 0 settle and
ticks, `accepted(t0, t, x, step_mask)` at both accepted-step sites, with
the pre-event state (`x_pre_event`) when an event ended the step. So
`on_commutation` fires at every change of the integrated mask with the
state before the event, as on pwl and trbdf2 (a zero-time cascade is one
commutation). Tested against the result's own record (`step_masks`):
same count and same instants on a PWM buck with a freewheel diode.

## 12. Modulators: the control graph's PWM gate on `CarrierPwm` (group 6)

- `events/modulator.hpp` holds `LatchPolicy`, `DutyRegister`,
  `CarrierPwm` (moved out of `gate_source.hpp`) and the new `EdgeList`
  (sorted (t, bit, on) edges; a bit holds its last edge at or before t,
  OFF before its first; the last edge of an instant wins). It includes
  only `pwm_phase`, `switch_state` and `sources/pwm_leg.hpp` (the leg
  thresholds, moved verbatim out of `switch_schedule.hpp`), so the
  control graph can include it without pulling in the engines.
- `ChainPwmGate` is a list of `CarrierPwm` legs. Each leg reads a
  `DutyRegister` the chain owns (`BlockChain::duty_register(slot)`,
  `std::deque` for stable addresses, Immediate latch). The chain writes
  every register after each call that can change what a sink sees:
  `compile`, `run_pass` (both exits), `step`, `set_output`,
  `set_channel`, `reset`, `restore_state`. So the tick handler writes
  the register, and the gate reads only the register.
- Why byte-identical: `CarrierPwm::apply` sets the bit to
  `!reached(p, d)`, which is `p.u < d - tol` (the old test) for every
  non-NaN duty; `next_edge` is the same `next_constant_crossing` call on
  the same duty. Two legs on one bit used to OR; that is now refused
  ("driven by two legs"), as `GateSet` refuses it. No caller did it.
- `bind_pi_to_switch` builds its gate through `make_pwm_gate`, so it is
  on `CarrierPwm` with Immediate latching. The throttle task 6.2 names
  (`control.py:1350-1355`) no longer exists: the loop is a control graph
  whose rate group ticks once per period.
- Python: `pulsim.DutyRegister(value, latch='immediate'|'carrier_start',
  period, phase)`, `make_carrier_pwm_fn(period, duty, switch_idx,
  num_switches, low_side=-1, dead_time=0, phase=0)` and
  `make_edge_list_fn(edges, num_switches)`. Both return a
  `SwitchSchedule` with edges, so every engine lands them; the carrier
  one holds its register (shared_ptr) and is `follows_controller`.

## 13. Tick phase in snapshots (resume)

- `SolverSnapshot::tick_origin` / `tick_next_k`: one entry per tick
  source of the run, in registration order. The origin is the grid's
  (`Rate::origin`, or the run's t0); next_k is the index of the next
  instant (`EventQueue::grid_origin`, `next_k`). Filled at the end of a
  pwl and a trbdf2 run (the final-snapshot sites only).
- Pickle version 4 = version 3's 13 fields + these two (15 fields).
  Version 3 (12 or 13 fields) still loads, with no tick phase.
- `simulate(resume_from=)` passes the origins back when the snapshot has
  one per tick source of the resumed run: `observer_origins` (trbdf2)
  and `tick_origins` (pwl Python tick sources). The queue then starts
  each source at its first instant >= t_start on the old grid, with the
  old k. trbdf2 no longer refuses a graph resumed between two of its
  ticks; it still refuses when the snapshot has no usable origins
  (pickled before version 4, built by hand, or a different number of
  tick sources, as after a pwl run whose graphs tick themselves).
- Number change: a plain Python tick source resumed mid-period on pwl
  used to restart its grid at t_start; it now keeps the run's grid.

## 14. The edge oracle under a driven duty; the restart rule reads declared edges

- **The oracle was not wrong.** A `bind_pi_to_switch` gate is a
  `ChainPwmGate`: `CarrierPwm` legs on chain-owned `DutyRegister`s
  (DECISIONS 12). Its `next_edge_after` reads the register the tick handler
  writes, so inside the current tick interval it IS the gate's edge
  (carrier crossing of the latched duty), and the fixed engine drops its
  memo after every observer call (the only place a tick runs). Measured on
  ll15 during a run (a probe calling `next_edge_after` after each observer
  call): 0.3226 us after the t = 0 tick (duty 0.0645), then 50.25,
  55.25 us ... (duty 0.05, the PI's minimum, for the whole run). The
  "2.5 / 7.5 us" of the hand-off is what the oracle answers BEFORE the
  run's first tick (the register's construction value, duty 0.5): a query
  outside a run, not a stale answer inside one. `make_combined_switch_fn`
  keeps the oracle only when every part declares one; an opaque Python
  callable declares none (`adapt_switch_fn` gives no `next_edge`), and a
  label-time `ChainSignalGate` declares +inf on purpose (control-graph G16:
  its changes are at observer calls, i.e. on the grid). So "declared edge"
  already means "provably where the gate changes until the next tick"; no
  oracle code changed.
- **What the two symptoms were.** (i) ll15 pwl+split records one
  `switch_states` change because every pulse (0.25 us at duty 0.05) lies
  inside one 0.5 us step and the sample at t is post-edge (OFF): the split
  places the pulse (v(out) at the ticks 9.9e-6 of the span against
  `closed_loop_reference.py`); the reference_status 0.050 is V(sw) against
  trbdf2's samples ("chatter"), a sampling artefact, unchanged. (ii) fix B
  read the gate's left limit at t whenever the oracle had an edge inside the
  step; for a pulse that starts on the grid and ends inside the step that is
  OFF for the whole step, so every ll15 pulse was dropped (V(sw) 0.0659 ->
  0.216 against trbdf2). D4 widens the same pulse to the step. Both are
  first order; neither is the oracle.
- **Fix B + one rule: written, measured, NOT on this branch.** Code on
  branch `feat/core-p3-event-queue-fixb` (pushed; two loop hunks of
  `run_transient.hpp`: the `restart_gate_time` lambda after `snap`, its
  call after `gate_memo_n = 0;` in the dynamic loop, and the static
  path's `gate_t`). Restart rule without the split: a step whose schedule
  declares an edge in (t_prev + snap, t - max(snap, left_by)) reads the
  gate's left limit at t; on the dynamic path a bit that turned at t_prev
  and is back by t (a pulse narrower than the step: ll15 at its minimum
  duty, the high side of a dead-time pair) keeps D4 (per bit: a
  whole-mask test missed the dead-time pair, fresh-context review).
  Measured (old = fix A only / new; truth = 50-digit exact engine unless
  named):
  - exact, pwl+restart, every solved circuit: 5 better, 1 worse, 75
    identical. vcswitch_resistor 0.0592 / 0; ll06_buck_vcswitch 0.117 /
    0.0510 (dt/4 0.0259); ll07_boost_vcswitch 0.0183 / 0.00217;
    boost_pfc_open_loop 0.0304 / 0.0191; boost_switching_complex 3.07e-4 /
    2.98e-4; WORSE interleaved_buck_3ph 0.00249 / 0.00966 at dt (dt/4:
    0.00246 / 0.00058: the old does not converge, the new does).
  - ll15 (Radau reference, max |v(out) - ref| / span at the ticks):
    pwl+restart 0.0300 / 0.0300 (dt), 0.00257 / 0.00105 (dt/2), 0.00076 /
    0.00105 (dt/4); pwl and pwl+split byte-identical (pwl+split 9.9e-6).
    reference_status V(sw): 0.0659 / 0.0659 (pure fix B: 0.216).
  - ll14 (Radau): pwl+restart 0.0402 / 0.0648 (dt), 0.0257 / 0.0197
    (dt/2), 0.0148 / 0.0106 (dt/4). reference_status 0.221 / 0.195.
  - reference_status pwl+restart: ll16 0.208 / 0.116, vcswitch 0.0682 /
    0.0332, boost_pfc agrees (0.0191), cl_boost_pi 0.0579 / 0.0543, ll06
    0.118 / 0.0704; exit 0; counts 89/19 -> 90/18.
  - goldens: all byte-identical except `vsi_pwl_restart` (SPWM, off-grid
    edges): V(a) rms vs a dt/20 split run 19.0 / 2.69 V, I(La) rms 3.9e-3
    / 3.6e-3 A, I(Lb) rms 4.9e-3 / 5.5e-3 A.
  - full pytest: 6 tests pin D4's rule-alone numbers and fail:
    `test_restart_rule_integration::test_controller_ticks_are_unchanged_
    and_the_gate_moves_one_step` (an off-grid edge now moves zero samples,
    not one), `test_fixed_step_event_splitting` rule-alone values (RL
    edge at 0.3 dt: -8.50e-3 / +3.64e-3; at 0.7 dt: -3.64e-3 /
    +8.48e-3; buck duty edge: 0.0808 / -0.409 V; the two stateful
    devices' "rule alone is not second order"). The strict xfail
    `test_the_restart_rule_fires_a_declared_gate_edge_on_time` passes.
- **Why it is not merged.** Fix B moves each off-grid edge from the next
  grid point (D4, displacement (1 - f) dt) to the previous one
  (displacement f dt): the sample at t is in the right mode (the exact
  score's gain on algebraic nodes), but the state error only changes
  sign and size with f, so it is worse whenever f > 1/2 (buck duty
  f ~ 0.83: 5x; ll14 at dt). That is a coin flip on the states, not a
  move toward the truth. Proposal for whoever takes it (the stepper,
  which owns the loop): on the dynamic path round each declared edge to
  the NEAREST grid point (f < 1/2: left limit at t; f >= 1/2: D4), which
  bounds the displacement by dt/2 and is never worse than D4 on the
  states; keep the left limit on the static path (exact there); re-pin
  the six tests with measured values; the split stays the order-2 answer.
- **Requests for the stepper / TR-BDF2 tracks (loop locals, not done here).**
  (a) TR-BDF2: a run resumed AT a gate edge misses it (stepper DECISIONS
  11): the post-edge "edge already landed" cache is a loop local; put
  `edge_from` / the landed-edge time in `SolverSnapshot` (new pickle index)
  and seed the queue's `GateEdge` source from it. (b) TR-BDF2 opaque-gate
  learning (`gate_pulse_min`, sampled gate history, noise-held decisions)
  is loop-local: buck resume 0/44 bit-identical (stepper DECISIONS 12); move
  it into a `SampledGate` object (tasks 3.1) owned by the skeleton and
  carried by the snapshot. (c) The queue never takes an instant AT t_end
  (half-open [t0, t_end), fix-control-tick-semantics; control-graph G15):
  a per-source `Rate::closed_end` is a queue-only change, but the fixed
  engine starts its queue at `t_end - 1e-9 dt` and runs ticks only at
  observer calls (the last one at t_n-1's step), so landing it needs a
  final observer call in the loop: stepper. (d) With fix B, the retry
  comment at `run_transient.hpp` ~2628 ("the gate keeps the step's start
  sample, as the restart rule alone") is stale: `gate_t0` can be the left
  limit at t. (e) The restart-rule "declared edge one step late" strict
  xfail (`test_gated_device_seams.py`, owner this track) passes with fix
  B; it stays an xfail here until the edge-placement rule is chosen.

## 15. One locator, one mode-set service (group 8, 2026-11-19)

- **`events/locate.hpp`** (8.1): `Bracket` + `illinois(bracket, max_iter,
  skip, trial, moved, done)`. The caller owns the trial (TR-BDF2: a
  trapezoidal or ESDIRK re-step from the committed state) and the signal;
  the locator owns the secant point clamped to the inner 90 %, the side
  test, the Illinois halving and the stop order (skip before a trial, a
  failed trial ends with the bracket as is, `done` after a move). The
  TR-BDF2 crossing localisation runs on it; `Vector x_ta = x;` (the
  committed state at `ta`) stays at the call site, before the bracket is
  built, and the `moved` callback is the only writer of `x_ta` / `x_tb`.
  Unit tests on analytic crossings (`tests/modes/test_locate.cpp`, tag
  `[event_locate]`: linear, sin at pi, a convex exponential that needs the
  halving, the inner-90 % clamp, skip / failed trial).
- **`events/mode_set.hpp`** (8.2): `crossing_signal` / `forbidden` /
  `held_tolerance` (moved from `detail_trbdf2`, which keeps them as
  using-declarations), `redecide` (the floored re-decision), `MaskCycle<N>`
  (the masks of ONE settle call: `reset` per call, `repeat` = cycle or
  record, `seen` for the ideal-loop release check) and `settle(max, round)`
  with a `SettleReport{rounds, settled, cycle, stopped}`; a round returns
  `Round::{Settled, Flipped, Cycle, Stop}`.
- **Callers** (8.3): the five TR-BDF2 zero-time cascades (initial,
  step-boundary, crossing, landing, gate edge) are `events::settle`; the DC
  operating point's diode loop is `events::settle`; the fixed engine's
  event iteration (dynamic and static path) uses `MaskCycle` and
  `redecide`. The restart-stage rule (a stage stops only on a cycle found
  in its own call) is now structural: `masks_seen.reset()` at every call.
- **The fixed engine keeps its own do-while.** `events::settle` in that
  loop cost +57 to +63 instructions per accepted step (buck_pwl 3100 ->
  3163, vsi_pwl 4763 -> 4827, +1.8 %: spills from the second round
  counter, even with the round lambda forced inline); a variant on the
  caller's counter (`settle_counted`) still cost +1.0 % (vsi 4762 ->
  4812). With the do-while kept and `MaskCycle` + `redecide` in it: buck
  3095 / 3095, vsi 4767 / 4764 (min of 2 interleaved rounds). The loop
  shape is one comment-marked place in each path.
- **Not moved**: the DSED predictor (out of this slice, see below), the
  TR-BDF2 chatter guard and noise holds (engine policy, not the service).
- **What the exact engine needs to call 8.1 / 8.2** (not touched here;
  `dsed/` belongs to the exact-engine agent). `dsed/event_predictor.hpp`
  has two locators: `illinois(g, ta, tb, ga, gb, tol, max_iter)` (the
  UNCLAMPED secant `(ta·gb − tb·ga)/(gb − ga)`, stop on |g| < tol or
  bracket < tol, returns the secant point, throws when not bracketed or not
  converged; also called from `scheduler.hpp` on the Hermite interpolant)
  and `locate_root_bracket` (time bracket only, every fourth step a
  bisection, returns tb). `events::illinois` covers the iteration but
  fixes the trial point (TR-BDF2's clamped secant `ta − sa(tb − ta)/(sb −
  sa)`, a different rounding). To move them without changing their
  numbers: add an optional `propose(bracket, it) -> t` hook (default: the
  clamped secant) — unclamped secant for the first, "bisect every fourth"
  for the second — and keep the throws and the return point at the call
  site; `trial` = g(t) returning true, `moved` = nothing, `done` = the
  caller's stop. The exact engine's mode settle (`settle_and_project_`) is
  a projection with its own cycle rule; `events::settle` fits its outer
  loop if its round returns `Round`.

## 16. SampledGate (group 3, 2026-11-19)

- **`events/sampled_gate.hpp`** (3.1/3.2): TR-BDF2's opaque-gate state and
  its three jobs (pulse-width learning, the period / pulse step caps, the
  sampling + bisection of a step) moved verbatim into `SampledGate`, owned
  by the run (a local of `run_transient_trbdf2`, as the vectors were).
  Accessors `resolution()` (h_max / 4, the declared spacing),
  `n_gate_undersampled()`, `gate_pulse_min()`, `gate_spacing_max()`.
  Goldens, stateful, engines, step sequences, 390/390 and 371/371
  byte-identical. Not carried by the snapshot: a resumed run relearns
  (unchanged; DECISIONS 14 (b) asks for it, needs a pickle index).
- **3.3 left open**: DSED is out of this slice. What it needs: construct a
  `SampledGate` over its segment (it has the same `switch_fn` and the
  h_min / h_max pair) and call `locate` where `dsed_bindings.cpp` samples
  today; the learned caps then bound its segment length.
- **3.4 (trbdf2)**: it already warns on `n_gate_undersampled`; the pwl
  diagnostic comes with the fixed engine's gate counts (section 17).

## 17. Resume at an edge, an instant at t_end, gate counts (2026-11-19)

- **Resume exactly at a gate edge (DECISIONS 14 (a))**: one change in the
  step clamp. A resumed run whose snapshot committed no edge
  (`post_edge_derivatives` false) and whose first step reads other gates
  than its x was solved under lands that edge with an h_min step, as an
  edge one ulp after t_start is. Opaque buck split at 4.3 T (the gate is
  still ON at the split instant by one ulp): 3.19e-4 V off the
  uninterrupted run with 7 rejects before, 9.1e-7 V and 0 rejects after.
  Declared-edge splits (4 T, 4.15 T, 4.3 T) unchanged.
- **An instant at t_end (DECISIONS 14 (c))**: opt-in `Rate::closed_end`
  (default false, the half-open rule). The queue takes a closed rate's
  instant up to `t_end_closed` (`start`'s new optional argument, NaN =
  t_end). The fixed engine passes t_end + tick_tol: its last observer call
  is labelled t_end (state x_{n-1}, as every tick), so no extra call is
  needed (the note in 14 (c) that it was "at t_n-1's step" read the loop
  wrong). A resumed run does not fire it again (its `k0` is past it).
  Tests: `[event_queue]` closed_end queue case and the fixed-engine case
  in `test_zero_alloc.cpp` (5 ticks, the last at t_end; the resume fires
  4, from 125 us).
  TR-BDF2 not done: its ticks come from `observer_*` options, not from a
  `TickPlan`; it needs an option and `fire_due_ticks` to stop at
  t_end + h_min for closed sources.
- **Gate counts on the fixed engine (5.3/5.5)**: `counters['n_gate_events']`
  and `['n_gate_events_unresolved']`, counted on the event-split path with
  an edge oracle only (where the step walks the oracle; 0 elsewhere, so the
  default path costs nothing). An edge inside the step counts when the
  gate changes across it; an edge within snap before the step end or
  exactly on it counts without a gate read (a read is a counted
  switch_fn call and would move the goldens' counters). Unresolved = step
  events merged into an earlier one closer than snap. Analytic constants
  (0.3/5.4, `test_gate_event_counts.py`): PWM buck over 5.15 periods,
  2 edges per period x 5 = 10 on pwl and on trbdf2; a 40 ns pulse
  (narrower than the 68.7 ns step, both edges inside one step in some
  periods) 2 x 5 + 1 (its sixth fall is before t_end), 0 unresolved; a
  0.2 ns pulse: 11 counted, 5 unresolved (the first fall is taken at the
  step start), warned. DSED not done (out). Cost: none on the default
  path (no splitting); pwl buck/vsi instructions per step unchanged.
- **3.4 (pwl)**: `simulate` warns on `counters['n_gate_events_unresolved']`
  (events merged within split_snap*dt: a pulse that narrow is lost).
- **Moved test**: `test_trbdf2_resume_controller.py::test_an_explicit_h_init_still_wins`
  split at 10 T, exactly at an opaque edge: its 1e-9 first step was the
  defect (1.0e-4 V off the uninterrupted run; 3.5e-7 V with the edge
  landed). It now splits at 10.2 T, where the explicit h_init still wins.
- **Hand-off (slice 3, not done)**: (1) the resume-edge test compares the
  gate bits with the snapshot's mask, so a gated device (IGBT, thyristor)
  whose gate bit the zero-time settle already moved may not see the edge
  (review finding; plain switches are fine): compare with the gates held
  before the settle, or carry them in the snapshot. (2) `closed_end` on
  TR-BDF2 (an `observer_*` option + `fire_due_ticks` / monitors up to
  t_end + h_min for closed sources) and in the bindings. (3) DSED: 3.3,
  3.4, 5.3 and the dsed column of 5.4. (4) Group 10 (samples as events)
  not started. (5) `n_gate_events` without event splitting (the default
  fixed path) is 0: counting there costs a mask compare per step.

## 18. Samples are the last event at an instant (group 10, 2026-11-29)

- **D9 supersedes D2 step 1.** `Kind::OutputSample` was value 0, first at
  an instant (D2: record `x(t⁻)` before the ticks). D9 puts samples at the
  lowest priority, after state events, ticks, gate edges and breakpoints, so
  a sample reads the state the instant settled to. The enum value moved to 6
  (after `Monitor`, 5); the other kinds keep their values, so their relative
  order and every kind mask are unchanged; `kAllKinds` is 0x7E (bit 0 is
  unused). The left limit at an event, when a recorder keeps event rows, is
  the recorder's job (D2 step 6), not a sample's.
- **No engine registered an `OutputSample` source** before this change
  (only the queue's own test), so no engine's results can move: pwl, trbdf2
  and exact identity suites against 7d4b087c are in the slice's gate record.
- **Two sample shapes, no new API.** A fixed `dt_out` is
  `add_periodic(Kind::OutputSample, Rate{dt_out}, /*lands=*/false)`; a user
  list is `add_function(Kind::OutputSample, <upper_bound over the sorted
  list>, false)`. `lands = false` keeps a sample from ending a step; an
  engine that must step onto its samples (TR-BDF2's output times) registers
  them with `lands = true`. Taking a sample invalidates nothing: no mode
  change, no restart (`[event_queue]` "output samples" case).
- **10.2 held before 10.1**: the fixed engine already decimates by keeping
  rows (`store_every` 7 gives the same doubles at the same times as 1) and
  the exact strategy's event counts do not depend on `dt` (the syncbuck
  golden: 399 mode events at the default grid, `dt` = 1e-7 and 7e-7).
  `python/tests/test_samples_as_events.py` pins both (CCM and DCM buck; the
  fixed case with and without `discontinuity_restart`). On the exact
  strategy `dt` is the step cap, not an output grid (review): its samples
  are its steps, so the exact half of 10.2 as written waits for an output
  grid separate from the step; the test pins counts and states at common
  times (scaled, 1e-6) meanwhile. 10.1 and 10.2 stay partial.
- **Not done**: no engine reads its output grid from the queue yet. That
  move belongs with stepper 14.1's outer loop (the samples are the last
  `take_due` of each instant there) and, on the exact engine, with the
  output-grid work in `dsed/scheduler*.hpp`.

## 19. Task 0.2 struck (2026-11-29, the owner's delegate, close-out pass 2026-11-29)
The golden recording (state hashes, TR-BDF2 counters, DSED event counts,
ns/step on four circuits) is replaced by the identity tools
`benchmarks/tools/pwl_identity.py` / `trbdf2_identity.py` and the exact
bit-identity probe, which every slice of this change already ran against.


## 20. Task 0.1 struck (the owner, 2026-11-30)
"Record its schedule × engine and feature × engine cells": the
conformance tests are the record: `python/tests/test_engine_conformance.py`
(device x engine and feature x engine cells, the schedule adapters on each
engine) with `test_pwm_grid_edges.py` / `test_gate_event_counts.py` for the
schedules; a separate recording would restate them (same reason as 0.2, entry 19).

## 21. The exact engine samples an opaque gate with SampledGate (3.3 / 3.4 / 5.3, 2026-11-30)

- **Where**: `python/dsed_bindings.cpp::GateSampler`, the `next_edge_after` of a switch_fn
  with no oracle (both `PySwitchFnSSM`, the `simulate()` path, and `PySwitchFn`, the
  `run_user_lti` path). Each poll window `(t, t + h]`, `h = min(dt_max/10, learned cap)`, goes
  to `SampledGate::locate`; the first change is bisected to 1e-15 s; `learn_toggles` records it.
  The window end is read at `advance_past(t + h)` (where the scheduler samples after landing;
  that read is the next window's start mask). The cap (`pulse_cap`: 64 x the recent narrowest
  pulse, 2 x the run's narrowest on a quiet bit) is floored at `h/1000` so a glitch cannot
  stall the run. A non-bit mask (a user system's Python object) is sampled through one
  indicator bit "differs from the window's start mask", with learning off.
- **Why not keep the engine's own search**: it read only the window end, so a pulse that
  began and ended inside one window was never seen and never reported. Now it is landed
  whenever a sample hits it (always when wider than the spacing, h/4 before learning), and a
  seen pulse narrower than its bit's spacing counts in `n_gate_undersampled` (3.4) and warns.
- **Counts (5.3)**: `res.stats.n_gate_events` = `GateEdge` events, read from `event_types`
  after the run (no per-step work). No `n_gate_events_unresolved` on dsed: it has no snap;
  edges within its time margin (>= 1e-15 s) are one instant.
- **Also sampled**: a `SwitchSchedule` with no edges (`make_combined_switch_fn` with a plain
  Python part) has no oracle, so it reaches the sampler too (review: a 0.3 us pulse in such a
  combination is now landed, 80 events in 40 periods).
- **Known (review)**: `dsed_period_map` / `dsed_periodic_orbit` reuse one switch_fn object over
  many period runs; the sampler's learned widths, walking-sample position and counters carry
  over between them, so one period run of an opaque gate can depend on the calls before it
  (the old search kept only a window cache). Gates with an oracle are unaffected.
  **Decided (2026-12-01): kept, on purpose.** Measured (the test
  `test_dsed_sampled_gate_user_lti.py::test_orbit_keeps_what_its_sampler_learned_and_reports_it`
  asserts the orbit = the declared-edge orbit; the fresh-map figures are from a probe run):
  ten 50 ns pulses per 10 us
  period, 0.25 us spacing. The orbit (17 period runs, one sampler) converges to 3.3297944 V
  with all 20 edges, the declared-edge orbit's value; ONE fresh period map from that state
  sees no pulse (x(T) = 3.0129 V), and 300 fresh maps iterated from 0 settle at the
  no-pulse orbit (2.0e-5 V, never an event). So the carry-over does change a result, toward
  the right one: every run calls the gate on the same [0, T], so a width learned in one run
  is the width in the next (a gate whose pulse widths differ between period runs is not a
  function of t, which the window cache already assumes), and learning only adds samples.
  Resetting per run would make the map reproducible but as blind as its first run.
  `periodic_steady_state` refuses an opaque gate before any period run (not reproducible to
  rounding), so this is the private kernel entry points' behaviour only.
- **3.4 on run_user_lti and the period kernels (2026-12-01)**: a non-bit mask (a user
  system's Python object) is sampled through the indicator bit with learning off; its
  diagnostic is the dwell between two located changes, counted when narrower than the
  window's spacing (poll / 4, 1 % margin, the SampledGate's glitch floor), so a dead time
  narrower than the spacing between two different masks counts as well.
  `run_ped_native` / `run_bdf2_native` / `run_auto_native` (so `run_user_lti`, which warns),
  `dsed_period_map` and `dsed_periodic_orbit` (over all its runs) return
  `n_gate_undersampled` / `gate_pulse_min` / `gate_sample_spacing_max` when a gate was sampled.
- **Cost**: the schedules with an oracle never reach the sampler (`locate_` is out of line, behind the
  oracle test); a control graph's gates moved from the Python `next_edge_after` to the shared
  C++ adapter (1.2), same values.

## 22. Graph ticks on pwl from the queue: the parked attempt and the design that follows (4.2 / 4.3, 2026-12-01)

- **Parked** (`origin/wip/core-pwl-queue-ticks-4.2`, 5a8a9a59; hand-off
  `p5-machines/.scratch/pq2/HANDOFF.md`): every pwl graph rate group a queue source under
  `control_tick='label'` (`TickPlan::marks_from`, the chain's rearm keeps marks, counts from the
  kernel). Reviewer refuted "behaviour-preserving": (1) such runs leave the `Simulation` route
  (`_via_sim` needs `not _plan._queue_groups`), so closed-loop pwl runs refuse
  `record_currents=[...]` and `Recorder(event_rows=True)`; (2) +0.64 … +1.00 % instructions per
  step on a closed-loop buck; (3) `set_queue_driven(True)` outlives the run (0 ticks instead of 4
  when the graph is then given to `run_transient`); (4) a reused loop after a forward gap ticks 10
  times instead of 20 with its own index 10 behind; (5) pwl snapshots carry one origin per graph
  group (order risk on a pwl → trbdf2 resume). Kept from it: the order split (`marks_from`:
  graph groups before `before`; without it the loop's tick at a shared instant ran one call late)
  and its oracle (`pq2/plug/simrec.py`: 617 `simulate()` calls digest-compared).
- **Design** (design D11; tasks 4.2.1–4.2.7): a C++ `Simulation::add_graph_tick` carries the
  group's grid (origin, k0, closed end, catch-up) so the runs stay on the `Simulation` route (the
  runs that never use the object, `sweep()` replays among them, keep the list hand-off to
  `run_transient`); the group's tick callable marks it with the queue's `TickInfo` and the graph's
  observer runs every marked group in one pass, as now (a pass per tick was rejected in review: it
  splits a shared instant into two passes and reorders the C graph and `'state'` graphs ahead of
  the Python ticks); the cost answer is a cheaper queue pass (no per-call allocation, early return)
  and, if measured, the plain driver for graph-only plans; a per-run RAII guard in each kernel
  entry point owns the queue-driven flag; `Rate::catch_up` reproduces today's one-per-call
  catch-up after a forward gap, with the graph's index taken from the queue; snapshot entries keep
  today's set per plan, written in the plan's canonical order by a per-registration slot index,
  and `Simulation::run`'s resume test counts only the sources that carry entries.
  Not decided here: whether the catch-up itself should go (a number change for the owner).
- **Measure first** (4.2.1): how the parked +0.64…1.00 % splits between the segmented driver,
  the per-call queue scan and the graph observer's own per-call work; the design's choice between
  the plain and the segmented driver for graph-only plans follows that number.
- **Review** (fresh context, 2026-12-01): confirmed every code reference checked and the
  catch-up mechanism against `EventQueue::start` / `take_due`; refuted the first draft's "the tick
  runs the group's pass" (splits a shared instant, loses the observer's bookkeeping, reorders the
  C graph and `'state'` graphs), its silence on the runs that never use `Simulation` (`sweep()`
  replays), the resume size test of `Simulation::run`, and "no reader uses the `'state'` group
  entries" (trbdf2 reads them by length). All four are answered in D11 as it stands.
- **Implemented** (2026-12-02, `feat/core-pwl-queue-ticks-d11` on `feat/core-integration-9`
  5c9b08be). Measured, LTO both sides, 7 interleaved rounds, control copy spread <= 0.15 %:
  - 4.2.1 split. (a) The base with a dummy Python tick (period 1 s: the segmented driver,
    `take_due` and the observer wrapper, the graph still ticking itself): +1.81 / +1.59 /
    +1.14 % per step (`cl_off` / `cl_rule` / `cl_split`). (b) The parked tip against its own
    base caaf69a9: +1.03 / +0.98 / +0.63 % (the design's numbers). The graph observer's
    per-call `tau` vector was the larger item the other way: with it a member scratch, the plain
    driver for graph-only plans and the queue read at every observer call, this branch reads
    −6.99 / −6.77 / −6.08 % against 5c9b08be. Choice: graph-only plans (`marks_from == 0`) keep
    the plain driver; a plan with a Python tick keeps the segmented one.
  - Identity: 619 `simulate()` calls of the 44 tick / closed-loop / control-graph / resume test
    files (`pq2/plug/simrec.py`, the base's own test files against both packages)
    digest-identical (one call needed the base test's leaked-flag assertion removed to be
    reached).
  - Readings of the design where it was silent or contradicted itself, each taken to keep
    today's results: (1) the lone user chain under `'label'` with no other controller keeps the
    chain entry point and registers no group (4.2.7's non-goal); (2) 4.2.6's "the `'state'`
    snapshot's group entries removed" contradicts D11 5.(i) (the set stays): the set stays, and
    the order is the canonical one; (3) on a resume the fixed engine reads only the Python
    sources' entries (by slot), a graph group's grid comes from the graph, as before; (4)
    `catch_up` is set for every continued graph under `'label'` (`ControlPlan`'s `cont`; the
    graph caught up when it ticked itself), never under `'state'` (its groups were queue sources
    before, which drop the overdue instants) and never for a Python source. Under `'state'` the
    graph's index now follows the queue's, so after a forward gap `control_tick_jitter_max`
    reads the ticks' own lateness (0) instead of the gap (5T in the review's probe; ticks,
    counts and states identical).
  - Found, not fixed: a `'state'` group's snapshot entry is its queue origin `t0 + offset + dt`
    (the state-time lag), and trbdf2 schedules the group there after a pwl → trbdf2 resume:
    the graphs tick one fixed step late (24.05T, 25.05T, ... for a resume at 24T, before and
    after this change; the Python sources now tick on their grid, 24T, 26T, where they read the
    loop's lagged entry before). Writing the unlagged origin would change every `'state'`
    snapshot's values: an owner decision, xfail in `test_control_graph_pwl_queue.py`,
    `docs/known-limitations.md`.
- **Review of the implementation** (fresh context, 2026-12-02) and its fixes: (1) `catch_up` was
  also set for `'state'` continuations (15 ticks instead of the base's 10 after a forward gap):
  now `'label'` only; (2) `Simulation.run_until` continuations re-applied the first call's `k0` /
  `catch_up` / NaN origin (21 to 41 ticks instead of 20 on a split run): a continuation now takes
  the graph's own next index on the first call's grid; (3) a `Rate` shorter than `dt` beside
  another controller under `'label'` is refused before the run (`ControlGraphBuildError`), where
  the run raised `SimulationAborted` before: CHANGELOG BREAKING. Not built: the observer's early
  return when nothing is marked (design D11 2.); the member scratch alone measured below the base.
