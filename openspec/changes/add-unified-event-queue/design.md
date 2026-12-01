## Context

Paths: `core/…` = `core/include/pulsim/…`; RT = `core/solver/run_transient.hpp`,
TB = `core/solver/trbdf2_transient.hpp`, PY = `python/pulsim/__init__.py`,
BN = `python/bindings.cpp`, DB = `python/dsed_bindings.cpp`.

Today a run has four independent notions of an event:

| Event | Fixed (`pwl`) | Variable (`trbdf2`) | Event-driven (`dsed`) |
|---|---|---|---|
| Gate edge | mask sampled at the step end (RT:892, RT:956); quantised to `dt` | analytic oracle if the binding recognised the object, else 5 samples per step plus bisection (TB:960-1190) | analytic for three native types, else poll at `dt_max/10` plus bisection (DB:174-258) |
| Control tick | observer called every step; the observer throttles itself | scheduled at `k·T` (TB:1063-1078), one period for all observers | refused |
| Source breakpoint | sampled on the grid | step capped at `period/20`, `width/3` (TB:361-392) | not checked |
| Diode commutation | re-solve the step until the mask repeats (RT:930-1040) | sign change of `crossing_signal`, Illinois on trial solves (TB:1375-1710) | analytic predicate plus Illinois |
| Output sample | every step, or every `store_every`-th | every accepted step | every accepted step |

What is already right and must survive: `SwitchSchedule::next_edge_after`
(a returned edge may be a no-op, never a missed one), the grid-exact
`pwm_phase` arithmetic, the integer step counter `t = t0 + k·dt`, the
single diode law `SwitchedDiode::decide` / `crossing_signal`, the
contract that an observer fires before the mask of the coming step is
read, and the honest records (`n_gate_undersampled`, forced accepts,
event breaches).

Owner notes that are requirements here: *simulate-engine-dispatch-order*
(composition must not live in an engine branch),
*switchstatemask-takes-a-size* (compose by index, never by treating a
size as a pattern), *time-weight-averages-on-adaptive-grids* (events
create clustered samples; the left and right limits must both be
representable).

## Goals / Non-Goals

Goals:

- One place that knows every instant at which the circuit, its drive or
  its observers change discontinuously.
- Gate drives that state their edges; an opaque callable is an adapter
  with a declared resolution and a diagnostic, never a silent sampler.
- Exact, per-rate control ticks on every engine.
- One state-event locator and one mode-decision loop.
- A migration in which the fixed goldens stay bit-identical and the
  variable-step step sequence stays identical for analytic schedules.

Non-Goals:

- No change to what a step does at an event. The restart rule and the
  fixed-step event splitting belong to `add-discontinuity-restart-rule`
  and `add-fixed-step-event-splitting`; the TR-BDF2 post-event restart
  to `update-trbdf2-post-event-restart`. This change supplies the event
  times and the ordering they use.
- No control graph (`add-compiled-control-graph`). A tick handler here
  is a callback slot; the graph becomes one handler.
- No event-triggered loss injection (`add-in-kernel-event-losses`); the
  hook is named below.
- The step loop itself is unified by `refactor-unified-transient-stepper`.

## Decisions

### D1. Time events are a k-way merge over sources

```cpp
namespace pulsim::events {

enum class Kind : std::uint8_t {         // also the order at one instant
    OutputSample = 0, ControlTick = 1, GateEdge = 2, SourceBreakpoint = 3, EndOfRun = 4 };
// (as built: OutputSample = 6, after Monitor = 5 — D9 and DECISIONS 18)

struct TimeEvent { Real t; Kind kind; std::uint32_t source; std::uint64_t ordinal; };

// A source of time events. `next_after` is pure and strictly increasing in t.
template <class S>
concept TimeSource = requires(const S& s, Real t) {
    { s.kind() }        -> std::same_as<Kind>;
    { s.next_after(t) } -> std::convertible_to<Real>;   // +inf when none
    { s.lands() }       -> std::convertible_to<bool>;   // must a step end here?
};

class EventQueue {
public:
    template <TimeSource S> std::uint32_t add(S source);       // setup only; allocates
    void  start(Real t0, Real t_end);
    Real  next_landing(Real t) const noexcept;                 // earliest event that must end a step
    std::span<const TimeEvent> take_at(Real t) noexcept;       // all events at t, in Kind order
    void  invalidate(std::uint32_t source) noexcept;           // its next_after changed (duty written)
    const EventCounters& counters() const noexcept;            // n_gate_events, n_ticks, ...
};
}
```

- Storage: a fixed vector of type-erased sources (erased once, at
  `add`; the erased call is one function pointer per *event*, not per
  step) and a binary heap holding one pending event per source. Taking
  an event refills that source's slot. Nothing allocates after `start`.
- Equality of times: two events are simultaneous when their times
  differ by less than `time_eps(t)` (the existing `dsed/time_eps.hpp`
  rule, one relative epsilon); the earlier `Kind` goes first.
- Periodic sources compute `t0 + k·T` from an integer `k`. No source
  accumulates `t += T`.
- `lands()`: gate edges, ticks, breakpoints and the end of the run cut
  the step on a variable-step controller. Output samples cut it only
  when the recorder asks for exact samples (`add-probes-and-recorders`).

- Alternatives considered.
  - *A sorted list of all events built before the run.* Rejected: a
    closed loop changes future edges at every tick, and a 1 s run at
    100 kHz with dead time is 4·10⁵ edges per leg.
  - *Each engine keeps its own `min()` over its own candidates* (what TB
    does at TB:1100-1135). Rejected: it is the duplication being
    removed, and it is why the fixed engine has no ticks.
  - *A general discrete-event simulator with a priority queue of
    closures.* Rejected: allocation per event and no static knowledge of
    kinds, which the ordering rule and the counters need.

### D2. Order at one instant

At an instant `t` with pending events, in this order:

1. `OutputSample`: record `x(t⁻)` under the mask that produced it (the
   left limit). *Superseded by D9 (DECISIONS 18): samples are last at an
   instant; the left-limit row of an event is the recorder's (step 6).*
2. `ControlTick`: every handler whose rate fires at `t`, in
   registration order, reads `x(t)` and may write duty registers and
   source terms. Handlers of different rates never see each other's
   skipped ticks.
3. `GateEdge`: gate sources apply their bits. Sources whose register
   changed in step 2 were invalidated and have recomputed their edge.
4. `SourceBreakpoint`: sources take their post-break value.
5. State settle: `ModeSet::redecide` under the new mask until stable
   (zero-time cascade), as the engines do today after an edge.
6. If anything in 3–5 changed the mask or a source: record the right
   limit `x(t⁺)` when the recorder keeps event rows, and raise the
   `restart` flag that the Phase 2 restart rules consume.

This is today's contract ("the observer fires before `switch_fn(t)` is
sampled", RT:866-871, TB:1063) made explicit and shared.

- Alternative considered: ticks after gate edges (the controller sees
  the post-edge state). Rejected: a sampled controller reads the ADC at
  the tick and its duty applies to the coming carrier period; the
  existing tests pin this order.

### D3. Gate sources

```cpp
namespace pulsim::events {

struct DutyRegister { Real value; Real shadow; LatchPolicy latch; bool dirty; };
enum class LatchPolicy : std::uint8_t { Immediate, AtCarrierStart };

template <class G>
concept GateSource = requires(const G& g, Real t, topology::SwitchStateMask& m) {
    { g.owned_bits() } -> std::convertible_to<std::span<const Index>>;
    { g.apply(t, m) }  -> std::same_as<void>;           // writes its own bits only
    { g.next_edge(t) } -> std::convertible_to<Real>;    // strictly after t; +inf if none
    { g.resolution() } -> std::convertible_to<Real>;    // 0 = exact
};

struct CarrierPwm {       // one leg or one switch
    Real T, phase;  Carrier carrier;                    // sawtooth / triangle
    const DutyRegister* duty;  Real dead_time;
    Index hs, ls;                                       // ls = kInvalidIndex for a single switch
};
struct EdgeList     { std::vector<Edge> edges; };       // (t, bit, value), sorted; setup-time allocation
struct ScheduleGate { sources::SwitchSchedule sched; std::vector<Index> bits; };   // today's helpers
struct SampledGate  { std::function<topology::SwitchStateMask(Real)> fn;
                      std::vector<Index> bits; Real resolution; };
}
```

- **Composition is by index.** Each source declares the switch bits it
  owns. Two sources owning the same bit is a `NetlistError` naming the
  switch and both sources. The run's mask is built by letting every
  source write its bits into one mask of `num_switches` bits; there is
  no `mask | mask` and no "default mask" lambda. A controlled switch
  that no source owns is handled by the single undriven-switch policy of
  `add-kernel-simulation-object`.
- **`ScheduleGate`** wraps the existing helpers unchanged
  (`make_pwm_switch_fn`, `make_dead_time_pwm_pair_fn`,
  `make_spwm_pair_fn`, `make_phase_shift_full_bridge_fn`,
  `make_three_phase_spwm_fn`, `make_combined_switch_fn`,
  `NativePwm2Switch`, `NativeMultiMaskPwm`). Their `pwm_phase`
  arithmetic is not touched.
- **`CarrierPwm` with a `DutyRegister`** is the first member of the
  modulator family (`add-compiled-control-graph` calls it `Modulator`
  and writes the same register) and is what `bind_pi_to_switch`
  builds. A tick writes `duty->value` and sets `dirty`; the queue calls
  `invalidate` for the modulators that read it. With
  `LatchPolicy::Immediate` the mask at any `t` equals what today's
  closure returns (the closure reads the same variable), which is the
  invariant of the migration step.
- **`SampledGate`** is the only way an opaque Python callable enters.
  It finds edges by the algorithm that TB:960-1190 uses today (sample,
  learn the narrowest pulse, bisect), to a declared `resolution`.
  Defaults reproduce today: `h_max/4` on the variable-step engine,
  `dt` on the fixed one. It reports `n_gate_undersampled` and
  `gate_pulse_min`, and a pulse found to be narrower than the resolution
  is a `Diagnostic` of severity warning (error under strict mode).
- `next_edge` may return a no-op edge; it must never skip a real one
  (the `SwitchSchedule` contract, kept).

Extension points: `add-compiled-control-graph` writes `DutyRegister`s
and provides modulator blocks; `add-in-kernel-event-losses` subscribes
to `GateEdge` events with the pre- and post-edge states.

- Alternatives considered.
  - *Keep `t -> mask` and require a companion `next_edge` from the
    user.* Rejected: it is today's `SwitchSchedule`, and it does not
    compose (two schedules cannot be merged without sampling) nor let a
    tick change one duty without invalidating everything.
  - *Forbid opaque callables.* Rejected: it breaks every user script.
    The adapter keeps them working and makes their cost and resolution
    visible.

### D4. Control ticks

```cpp
struct Rate { Real period; Real offset = 0; };      // fires at t0 + offset + k·period, k ≥ 0
using TickHandler = std::function<void(Real t, const Vector& x)>;   // called at ticks only
std::uint32_t EventQueue::add_tick(Rate, TickHandler);
```

- Every `step_observer` with a period, every `ClosedLoop`, every C
  block and every `BlockChain` registers its own `Rate`. A handler
  without a period is legal only on a fixed-step controller, where it is
  registered at `Rate{dt}` (today's "every step").
- A tick fires at every `t0 + offset + k·T` (`k ≥ 0`) earlier than
  `t_end`: `ceil((t_end − t0 − offset)/T)` ticks on every engine (40 for
  a 2 kHz loop over 20 ms, the count the audit uses; `TrBdf2Stats`
  documents `floor(span/T) + 1`, see Open Questions). On the fixed engine a tick that is not on the grid
  fires at the first grid point at or after it, and the handler receives
  the scheduled tick time through `TickInfo` so that it does not measure
  its own period from step times.
- The Python throttles (`control.py:1350-1355`, `c_block.py:387-390`)
  and `BlockChain::make_step_observer(dt)` are deleted when their owners
  register rates. The unthrottled `.tick` attribute (PY:2231) becomes
  the handler.

### D5. Source breakpoints

Each time-varying source kind supplies `next_breakpoint(t)` from its
parameters: a pulse source its delay, rise, width, fall and period
corners; a PWM voltage source its carrier edges; a sine source none.
The step caps of TB:361-392 remain as accuracy caps for smooth sources;
for sources with breakpoints they are replaced by landing. When
`update-trbdf2-error-control` has already introduced a breakpoint table
in TB, that table is moved into a `TimeSource`, not rewritten.

### D6. State events

```cpp
// g(t) sampled at the two ends of an accepted step with opposite signs.
struct Bracket { Real t0, g0, t1, g1; };

template <class Trial>   // Real trial(Real t): g at t, by whatever means the strategy has
Real locate(Bracket b, Trial&& trial, Real t_tol, Real g_tol, int max_iter = 60);   // Illinois

class ModeSet {          // every self-commutated mode device of the circuit
public:
    bool redecide(const Vector& x) noexcept;       // applies decide(); true if any bit changed
    Real crossing_signal(Size i, const Vector& x) const noexcept;
    bool settle(SolveAt solve, Size max_iter, CycleReport* out);   // redecide + re-solve until stable
};
```

- One Illinois. The three trial evaluators are supplied by the
  strategies: a trial trapezoidal solve from the step start (TB today),
  the analytic trajectory (DSED today), linear interpolation between
  the step ends (`add-fixed-step-event-splitting`).
- One `settle`: the fixed-step event iteration, the DC operating point,
  the TR-BDF2 zero-time settle and boundary settle, and the DSED settle
  call it. Its cycle detection replaces the 64-entry `masks_seen` array
  (kept as the implementation, hoisted once, as
  `update-fixed-step-loop-bookkeeping` requires).
- Device `events()` of the unified interface are offered to `locate`
  exactly like `crossing_signal`.
- The chatter guard, the held-diode re-decision and the forbidden-side
  tolerance of TB stay where they are in this change; they move with
  the step loop in `refactor-unified-transient-stepper`.

### D7. One detection in the binding

```cpp
events::AnyGateSource to_gate_source(py::object obj, Size num_switches, Real default_resolution);
```

Order: `SwitchSchedule` (→ `ScheduleGate`, analytic when
`has_edges()`), `NativePwm2Switch`, `NativeMultiMaskPwm`, a Python
`Modulator` object, else any callable (→ `SampledGate`). Used by the
fixed, variable-step and DSED bindings. `add-engine-conformance-matrix`
already replaces the three detections (BN:2598-2636, BN:4016-4047,
DB:749-815 on this branch) by one shared adapter; this function is that
adapter with a gate source as its result. If Phase 0 has not landed,
step 1 does the replacement itself.

### D8. How each engine uses the queue during the migration

| Engine | Use | Invariant |
|---|---|---|
| `trbdf2` | `h = min(h, queue.next_landing(t) − t)` replaces the three separate landings; `take_at` replaces the tick block | accepted-step sequence identical for analytic schedules |
| `pwl` | the mask of step `k` is obtained from the gate sources at `t_k`; between two edges the mask is reused without evaluating anything; ticks come from the queue | fixed goldens bit-identical; `n_gate_events` equals the analytic count |
| `dsed` | the scheduler asks the queue instead of its own poll | native schedules unchanged; opaque callables land to the declared resolution |

On the fixed engine an edge inside a step is applied at the first grid
point at or after it (today's sampling). Two edges of the same bit
inside one step cancel on the grid: the queue still counts both and
raises `n_gate_events_unresolved`, with a warning diagnostic. Splitting
the step at the edge is `add-fixed-step-event-splitting`, which reads
the edge time from `next_landing`.

## Performance constraints

- No heap allocation after `EventQueue::start`: fixed-size heap, the
  event span returned by `take_at` points into a preallocated buffer.
- Cost per step with no pending event: one comparison
  (`t_next > t + h`). No mask is built and no gate source is called
  between edges.
- A Python callable is invoked only by a `TickHandler` or inside a
  `SampledGate`; with native gate sources and no observers the run
  never takes the GIL.
- The fixed engine's per-step work must not rise: the counter gate of
  the harness (`n_solves`, cache hits) is unchanged and ns/step on audit
  rows 1–2 is not above the value before the change.
- Thread safety: the queue is owned by the run; sources are immutable
  except `DutyRegister`, which is written only inside tick handlers.

## Risks / Trade-offs

- **Reordering simultaneous events changes closed-loop results.** → The
  order in D2 is today's; the invariant of each migration step is an
  identical step sequence or identical goldens, checked by the harness.
- **`Immediate` duty latching hides a modelling choice** (real PWM
  peripherals latch at the carrier start). → `LatchPolicy` is explicit;
  the default reproduces today; the other policy is opt-in and
  documented.
- **A `SampledGate` default resolution that is too coarse** keeps
  today's silent miss. → The default equals today's sampling, and the
  miss is no longer silent for pulses that are seen; a one-shot pulse
  that is never sampled cannot be detected by construction, which the
  documentation and the diagnostic text state.
- **Tick time on the fixed grid.** A tick between grid points fires up
  to `dt` late. → The handler gets the scheduled time; the count is
  exact; landing a fixed-step sub-step on the tick is left to
  `add-fixed-step-event-splitting`.
- **Type erasure cost.** → One indirect call per event, measured
  against the 380–640 ns step.

## Migration Plan

Precondition: `add-engine-conformance-matrix` merged. Each step is
shippable alone.

| # | Step | Invariant |
|---|---|---|
| 1 | `to_gate_source` in the binding (the Phase 0 adapter, returning a gate source), used by the three engine bindings; no kernel change (the result is converted back to today's `switch_fn` + `next_edge_fn`). | Goldens bit-identical; TR-BDF2 counters identical; the schedule × engine cells of the conformance matrix unchanged or improved. |
| 2 | `events/` with `EventQueue`, `ScheduleGate`, tick and end-of-run sources. TB uses it for gate, tick and end landing (TB:1063-1135). | For every harness circuit with an analytic schedule: `n_accept`, `n_reject`, `n_gate_events`, `n_ctrl_ticks` and the states identical. |
| 3 | `SampledGate`: move TB:960-1190 into it unchanged; TB calls it. Then DSED calls it instead of DB:174-258. | TB identical. DSED with an opaque callable: edges within the declared resolution of the analytic edge (**BREAKING** for that case; the sync-buck regression reads 11.49 V). |
| 4 | Per-rate ticks: handlers register `Rate` on the queue; the per-source period list that `fix-control-tick-semantics` passes to the TR-BDF2 driver and its fixed-engine tick counters are replaced by queue sources. | The tests of `fix-control-tick-semantics` (40 and 400 ticks; two loops without `dt`; `control_tick_counts`) pass unchanged on the queue. |
| 5 | Fixed engine on the queue: mask from gate sources with reuse between edges; ticks from the queue; delete PY:2420-2455 in favour of index composition. | Fixed goldens bit-identical for circuits without ticks; with ticks, identical to the `fix-control-tick-semantics` behaviour; `n_gate_events` equals the analytic count on pwl, trbdf2 and dsed. |
| 6 | `CarrierPwm` + `DutyRegister`; `bind_pi_to_switch` builds one with `Immediate` latching; Python runs at ticks only. | Closed-loop tests identical on pwl and within tolerance on trbdf2; measured ns/step before and after. |
| 7 | Source breakpoints as time sources (moving the table of `update-trbdf2-error-control` when present). | Pulse-driven RC error on TR-BDF2 decreases with `rtol` below the 1.8e-4 V floor; fixed goldens bit-identical. |
| 8 | `locate` and `ModeSet`; TB's Illinois, the DSED predictor, the fixed-step event iteration and the DC operating point call them. | `commutation_events`, `event_iteration_count` and `n_diode_events` identical on the harness; half-wave conduction instants unchanged. |
| 9 | Delete the adapters' legacy inputs after one release: `next_edge_fn`, `observer_period`, DB:174-258, the Python throttles, `BlockChain::make_step_observer`. | Conformance matrix; full suite. |

Rollback: each step reverts alone; steps 2, 5 and 8 keep the previous
code path behind a compile-time switch until the harness has run on
both for one nightly cycle.

## Open Questions

1. Default `SampledGate` resolution: keep today's (`h_max/4`, `dt`), or
   require the user to state it once a callable is opaque?
2. Should a pulse narrower than the declared resolution be an error by
   default (refusal culture) or a warning (today's `n_gate_undersampled`
   behaviour)?
3. Fixed engine, tick between grid points: this change follows
   `fix-control-tick-semantics` (fire at the first grid point at or
   after the tick, warn when the period is not a multiple of `dt`,
   refuse a period shorter than `dt`). Should the queue instead cut a
   fixed step at the tick once `add-fixed-step-event-splitting` exists?
4. `LatchPolicy` default for `bind_pi_to_switch`: `Immediate` (today's
   behaviour) or `AtCarrierStart` (what a real PWM peripheral does),
   with the change of result that implies?
5. Is the DSED change of result for opaque callables (step 3)
   acceptable in a minor release?
6. A tick that falls exactly on `t_end` does not fire (half-open
   `[t0, t_end)`, the rule of `fix-control-tick-semantics`: 40 ticks for
   2 kHz over 20 ms). The comment at `solver/trbdf2_transient.hpp:180-183`
   says `floor(span/T) + 1` and should be corrected there; confirm.

## Re-centred scope, 2026-11-13

> Appended; D1–D8 stand except where named.

### D9. Samples are time events

A sample source is a `TimeEventSource` with the output grid (fixed
`dt_out`, or a user list of times). Its events have the lowest priority
at an instant (after state events, ticks, gate edges and breakpoints,
D2), carry no mode change and never arm a restart. On the exact
strategy the sample is the flow evaluated at its time; on the implicit
strategies the step lands on it as today (`Fixed`: on the grid; `Lte`:
the controller truncates to it, as the existing output-time handling
does).

### D10. The decision at an instant

D2's order gains one step at its end:

1. state events located at `t` (their crossing devices marked);
2. ticks; gate edges; breakpoints (D2 as written);
3. **one mode selection** for the whole instant
   (`add-complementarity-mode-selection` D6), then the
   re-initialisation service (`add-branch-form-ideal-switch` D4);
4. samples.

`ModeSet` keeps `crossing_signal` (the location of state events) and
loses `redecide`/`settle` at the default flip; until then
`settle` is selected by `mode_selection='legacy'`. A device's declared
`events()` (unified device interface) are still located by the same
Illinois.

### D11. Control-graph ticks from the fixed engine's queue, on the `Simulation` route (design 2026-12-01; tasks 4.2.1–4.2.7, DECISIONS 22)

**Status.** On pwl the Python tick sources are queue sources (DECISIONS 5); a control graph's
rate groups are queue sources only under `control_tick='state'` (`_control_plan.py:126-135`);
label-time graphs (closed-loop helpers, C blocks, user graphs under `'label'`) still tick
themselves in their every-step observer (`blockchain/chain.hpp:1366`, `run_pass`). A first
version that put every graph group on the queue (`origin/wip/core-pwl-queue-ticks-4.2`, 5a8a9a59,
hand-off `p5-machines/.scratch/pq2/HANDOFF.md`) was parked after review; its five failures are
the requirements below.

**Goals.** Every pwl tick instant decided by the run's one queue; `control_tick_counts` from the
queue; the `Simulation` route kept (and regained by `'state'` runs); results, counts, jitter and
snapshots of every existing run identical; no default-path cost. **Non-goals.** Changing the
catch-up behaviour of a reused graph after a forward gap (that is a number change for the owner,
below); the lone user chain's raw entry point (`__init__.py:4686-4690`, which takes no tick plan;
it stays self-ticking until a later slice measures it); trbdf2 and dsed (they tick graphs from
their queues already).

**1. The queue feeds the existing route.** Today `_via_sim` is false whenever a plan has queue
groups (`__init__.py:4216-4223`) because `Simulation::add_tick(period, fn, offset, monitor)`
(`sim/simulation.hpp:250`) cannot carry a group's grid: the `TickPlan` it builds
(`simulation.hpp:398-411`) has no per-rate `k0` except from a snapshot, no `closed_end`, no
`marks_from`, and `_run_on_simulation` maps only `tick_periods` / `tick_fns` / `tick_before`
(`__init__.py:2186-2197`, anything else is an `AssertionError`). The parked version therefore
moved every closed-loop pwl run to the pre-object driver and lost `record_currents=[...]` and
`Recorder(event_rows=True)` there. The design adds one C++ registration to `sim::Simulation`:

```cpp
// a control graph's rate group: ticks on the graph's own grid, run in C++ (no GIL)
void add_graph_tick(blockchain::BlockChain& g, int group, Real period, Real origin,
                    std::uint64_t k0, bool closed_end, bool catch_up);
```

registered after the Python ticks (so `TickPlan::marks_from` = the first graph id, set by the
object, never by the caller). On the `Simulation` route `ControlPlan` calls it through the
binding; the runs that do not use the object (`sweep()` recipe replays, `_KERNEL_RUN`, no run
circuit: the other conditions of `__init__.py:4221-4222`, which call `run_transient` with
`fixed_tick_kwargs` at `:4739-4755` and store them in the recipe) keep today's list hand-off
(`tick_origins` / `tick_next_ks` / `tick_closed_ends` / `tick_marks_from`), so both entry points
register the same sources. `_via_sim` loses
its `_plan._queue_groups` condition (a removed condition: `simulate()`'s bytecode ratchet only
goes down); `_run_on_simulation` gains no keyword. Both label-time and `'state'` runs then take
the `Simulation` route, so the two features return for `'state'` runs as well (that `'state'` runs
refuse them today follows from the same `_via_sim` line; not re-run).

**2. Cost: make the graph's queue pass cheap; do not split it.** Measured on the
parked branch (LTO, 7 rounds, control spread ≤ 0.15 %, `pq2/instr_tick.py`, 10 kHz closed-loop
buck, dt = 1e-7): +1.00 % (`cl_off`), +0.84 % (`cl_rule`), +0.64 % (`cl_split`) instructions per
step; the six standard cases inside the floor. Not measured: how that splits. Candidates, each
with its own measurement in 4.2.1: (a) a helper-only run had no `TickPlan` before and ran the plain
driver; with ticks it runs the segmented one (`run_transient.hpp:7690-7705`, and `:8073-8087` on
the static path) plus `take_due` and the observer wrapper at every call (`:511-525`); (b) the
graph's observer still ran every step in its queue pass, rebuilding its `tau` vector
(`chain.hpp:1379`, a heap allocation per call) to look for stashed instants (`:1388-1392`), on top
of the queue's scan; (c) the parked runs also changed route (pre-object driver instead of
`Simulation`), which this design removes as a confound. Design: the group's tick callable only
MARKS the group (with the queue's `TickInfo`), and the graph's every-step observer runs every
marked group in ONE pass, as the parked branch did. Running a group's pass from the tick itself
was considered and rejected (review): two groups due at one instant would become two passes
(signal flow between groups, recording rows and `n_evals` change; `chain.hpp:1376-1435` steps all
due groups' blocks in `order_`, then all updates), and the observer's per-call bookkeeping
(`chain.hpp:786-824`: rearm, `n_calls_`, `last_t_`, `t0_`, horizon state, the resume's "served"
rule; `:1369-1375` pending `Delay::Time` publications; `sync_duties`) would have no home, while
`ControlPlan`'s continuation test reads `n_calls` / `last_call_t` / `grid_t0`
(`_control_plan.py:206-207`). It would also move the C graph and `'state'` graphs (which run in
the observer after the Python ticks, `run_transient.hpp:513-523`, `_control_plan.py:124-142`)
ahead of the Python ticks. The cost answer is therefore inside the queue pass: no per-call
`tau` allocation (a member scratch), and an early return when no group is marked and no
publication is pending (bookkeeping only); plus (a): if 4.2.1 shows the segmented driver above
the floor, a plan whose ticks are all graph groups keeps the plain driver with the queue read in
the observer (the base ran graph ticks inside the observer, never at a segment boundary).
Whether this reaches the base's cost is not known; 4.2.5's gate decides.

**3. The queue-driven flag lives for one run.** Parked: `set_queue_driven(True)` was never reset
(`_control_plan.py:130` sets it per plan), so a graph used by `simulate()` and then handed to
`run_transient` directly ticked 0 times (4 before). Design: `ControlPlan` no longer calls
`set_queue_driven`; each kernel entry point marks the graphs whose groups it was given
queue-driven for the duration of that run with an RAII guard in C++ (reset on return and on
throw): `Simulation::run` for `add_graph_tick` registrations, the `run_transient` binding for the
list hand-off (its `make_queue_tick` callables hold their chain, `bindings.cpp:6506-6513`). A graph outside any
`Simulation` run is self-ticking, always. The same leak exists today for `'state'` plans (the
flag set by a `'state'` run survives it); assumed from the code, checked by 4.2.4's test.

**4. A reused graph after a forward gap.** Parked: run 0–5 ms, then `t_start` = 10 ms: base 20
ticks (10 catch-ups, one per call, at stale instants: jitter 5 ms), parked 10 on the grid with the
graph's own `k` 10 behind (its `Delay::Time` publications stale). Mechanism: `fixed_tick_kwargs`
continues the graph's grid (`_control_plan.py:206`: `cont` when time did not go back) and passes
`k0 = group_next_k`, but `EventQueue::start` takes `k0` only when it is the neighbour of the first
instant at or after `t0` (`event_queue.hpp:224-226`), so the 10 overdue instants are dropped
while the graph's counter is not told. Design: (i) the graph's index comes from the queue: the
tick callable sets the group's `k` from `TickInfo::k` before the pass (one source of truth);
(ii) `Rate::catch_up` (new, default false): `k0` is taken unconditionally and the overdue
instants fire one per call, which is what `take_due` already does for a slot whose instant is in
the past (`event_queue.hpp:336-369`). A continued graph is registered with `catch_up = true`, so
the 20 ticks, their instants and the jitter are today's. Whether catching up is right is a
separate decision (owner): dropping the overdue instants is the queue's own rule and would move
those runs' numbers.

**5. Snapshot order.** Parked: pwl snapshots carried one origin per graph group after the Python
sources; a pwl → trbdf2 resume could match the vector by size with a different order. The readers:
pwl takes the vector only when its length is the Python sources plus the graph groups
(`_control_plan.py:187-196`); trbdf2 takes it only when its length is its own source count,
`_plan.ticks` + `rate_ticks` + the C graph's rate ticks (`__init__.py:3394-3397`,
`_resume_tick_origins` exact length at `:5077`), and blocks a graph resumed off its grid
(`_off_tick_grid`). Matching by length alone is the risk. Design: (i) the SET of entries a
snapshot carries stays today's per plan (label-time graphs: none, their grid stays in the graph,
`grid_t0` / `group_next_k`; `'state'` graphs: one per group), so the parked branch's 18 pwl
identity cells that differed only in new entries do not move; (ii) their ORDER is the plan's
canonical source order (the order `for_variable_step` registers on trbdf2), carried as a snapshot
slot index on each registration (Python ticks and `add_graph_tick` alike), and the kernel writes
`final_snapshot.tick_origin` / `tick_next_k` by that index instead of by queue id
(`run_transient.hpp:8138-8141` writes every rate in queue order today); (iii) `Simulation::run`'s
resume test (`simulation.hpp:387-393`, `size() == ticks_.size()`) counts the sources that carry
snapshot entries, not every registered source, or every closed-loop resume on the route would
restart its Python ticks at `t_start`; (iv) the pwl reader reads by the same index. Whether
today's `'state'` order already equals the canonical order for every plan is not checked; the
4.2.4 test covers a plan with a closed loop, a user rate graph and a Python observer.

**Order at one instant** (kept from the parked version, DECISIONS 22 there): graph groups are
taken before `TickPlan::before`, the Python sources after it; without that split the loop's tick
at a common instant ran one call late (the 40 / 400 test fails).

**Measured vs assumed.** Measured (parked branch): the five failures, the cost numbers, 617
`simulate()` calls of 44 tick / closed-loop / control-graph / resume test files digest-identical
(times, states, `control_tick_counts`, jitter), the 1-call-late order defect without `marks_from`.
Assumed: the split of the cost among (a)–(c); that a cheap queue pass (no allocation, early
return) brings the cost back inside the floor; that `'state'` runs refuse the two features today
and leak the flag.
