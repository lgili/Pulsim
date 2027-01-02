# transient-timestep Specification

## Purpose
TBD - created by archiving change improve-convergence-algorithms. Update Purpose after archive.
## Requirements
### Requirement: Richardson LTE Estimation

The system SHALL implement Richardson extrapolation for Local Truncation Error (LTE) estimation as an alternative to step-doubling.

Richardson LTE estimation SHALL:
- Use stored solution history (last 3 solutions)
- Compute LTE estimate without additional matrix solves
- Provide comparable accuracy to step-doubling
- Reduce computational cost by approximately 3x

#### Scenario: LTE computation with sufficient history

- **GIVEN** a transient simulation with at least 3 completed timesteps
- **WHEN** LTE is computed using Richardson extrapolation
- **THEN** the estimate uses polynomial extrapolation from history
- **AND** no additional Newton solves are performed
- **AND** the estimate is within 10% of step-doubling estimate

#### Scenario: LTE computation with insufficient history

- **GIVEN** a transient simulation in the first 2 timesteps
- **WHEN** LTE is computed
- **THEN** the system falls back to conservative estimate
- **AND** uses smaller timesteps until history is available

#### Scenario: Richardson vs step-doubling accuracy

- **GIVEN** a BDF2 integration with tolerance 1e-6
- **WHEN** both Richardson and step-doubling LTE are computed
- **THEN** Richardson estimate is within factor of 2 of step-doubling
- **AND** resulting timestep control produces similar accuracy

### Requirement: Timestep Controller

The system SHALL implement an adaptive timestep controller that
combines LTE-based and Newton-iteration-based feedback. The
controller SHALL adjust the timestep based on the LTE estimate
versus tolerance, reduce the timestep when Newton iterations exceed
the target, increase the timestep when Newton iterations fall below
the minimum threshold, and apply smoothing to prevent timestep
oscillation.

The controller's tuning fields SHALL live under
`opts.advanced.timestep.*` (per the AdvancedOptions namespace
reorganization). The legacy boolean
`SimulationOptions::adaptive_timestep` SHALL be deprecated; the
canonical selector is `opts.step_mode = TransientStepMode::Variable
| TransientStepMode::Fixed`.

#### Scenario: LTE-based timestep reduction

- **GIVEN** a transient simulation where the LTE estimate exceeds
  the tolerance
- **WHEN** the timestep controller runs
- **THEN** the next timestep is reduced

#### Scenario: Newton-feedback timestep growth

- **GIVEN** a transient simulation where Newton consistently
  converges in fewer than the target iteration count
- **WHEN** the timestep controller runs
- **THEN** the next timestep grows by a bounded factor

#### Scenario: Step mode is the canonical enable switch

- **GIVEN** a user sets `opts.step_mode = TransientStepMode::Fixed`
- **WHEN** the simulator runs
- **THEN** the timestep controller is bypassed and the user's `dt`
  is used unchanged

#### Scenario: Legacy adaptive_timestep emits deprecation warning

- **GIVEN** legacy user code that sets `opts.adaptive_timestep = true`
- **WHEN** the field is accessed
- **THEN** the equivalent `opts.step_mode = TransientStepMode::Variable`
  is applied
- **AND** a deprecation warning is logged once per process

### Requirement: Event-Driven Timestep Control

The system SHALL detect switching events and adjust timesteps to hit event times precisely.

Event detection SHALL:
- Monitor control signals of all switches
- Detect threshold crossings between timesteps
- Use binary search to find exact crossing time
- Force timestep to land at event time

#### Scenario: Switch transition detection

- **GIVEN** a MOSFET switch with Vgs threshold = 5V
- **WHEN** Vgs changes from 4V to 6V between t1 and t2
- **THEN** a switch event is detected
- **AND** the crossing time is computed via bisection

#### Scenario: Timestep adjustment for event

- **GIVEN** current time = 10us and switch event at 12us
- **WHEN** the controller computes next timestep
- **THEN** the timestep is adjusted to land exactly at 12us
- **AND** the switch state is updated at the event time

#### Scenario: Multiple events in timestep

- **GIVEN** two switch events detected at 12us and 15us
- **WHEN** the controller computes next timestep
- **THEN** the timestep targets the earlier event (12us)
- **AND** subsequent step handles the 15us event

#### Scenario: PWM source breakpoints

- **GIVEN** a PWM source with period 10us and 50% duty cycle
- **WHEN** transient simulation starts
- **THEN** breakpoints are scheduled at 0, 5us, 10us, 15us, ...
- **AND** timesteps are adjusted to hit these breakpoints
- **AND** PWM edges are captured accurately

### Requirement: Solution History Management

The system SHALL maintain a history of recent solutions for LTE estimation and event detection.

#### Scenario: History buffer management

- **GIVEN** a transient simulation in progress
- **WHEN** each timestep completes
- **THEN** the solution vector is stored in a ring buffer
- **AND** buffer maintains last 3 solutions
- **AND** older solutions are discarded

#### Scenario: History with variable timesteps

- **GIVEN** timesteps [1us, 0.5us, 2us] with corresponding solutions
- **WHEN** LTE is computed
- **THEN** the computation accounts for non-uniform timesteps
- **AND** polynomial extrapolation uses correct time coefficients

### Requirement: Transient Options Extension

The system SHALL extend `TransientOptions` with new timestep control parameters.

New options SHALL include:
- `timestep_method`: Richardson or StepDoubling (default: Richardson)
- `event_detection`: Enable event detection (default: true)
- `event_tolerance`: Tolerance for event time bisection (default: 1e-9)
- `target_newton_iters`: Target Newton iterations (default: 5)
- `timestep_increase_factor`: Max increase per step (default: 1.5)
- `timestep_decrease_factor`: Decrease factor on slow convergence (default: 0.5)

#### Scenario: Use step-doubling for compatibility

- **GIVEN** TransientOptions with `timestep_method = StepDoubling`
- **WHEN** transient simulation runs
- **THEN** LTE is computed using step-doubling
- **AND** behavior matches previous implementation

#### Scenario: Disable event detection

- **GIVEN** TransientOptions with `event_detection = false`
- **WHEN** transient simulation runs
- **THEN** switch events are not detected
- **AND** timesteps are controlled only by LTE and Newton feedback
- **AND** simulation runs faster but may miss sharp transitions

#### Scenario: Aggressive timestep increase

- **GIVEN** TransientOptions with `timestep_increase_factor = 2.0`
- **WHEN** LTE and Newton iterations allow increase
- **THEN** timestep may double between steps
- **AND** simulation completes faster with acceptable accuracy loss

### Requirement: Deprecated Integrator Enum Values

The `Integrator` enum SHALL mark `BDF3`, `BDF4`, `BDF5`, `Gear`, and
`SDIRK2` as deprecated for one release cycle (v0.11), then SHALL
remove them in v0.12. Users explicitly selecting any of these values
SHALL receive a compile-time `[[deprecated]]` warning (C++) and a
YAML parser `PULSIM_YAML_W_DEPRECATED_FIELD` warning.

**Rationale**:
- `BDF3 / BDF4 / BDF5`: not A-stable for stiff switching topologies;
  zero benchmark coverage; oscillations on diode commutation make them
  unsafe defaults. Replacement: `TRBDF2` (order 2, A-stable) or
  `RosenbrockW`.
- `Gear`: literal alias for `BDF2` (zero behavioural difference).
  Replacement: `BDF2`.
- `SDIRK2`: research-grade implementation with zero benchmark coverage
  and no production validation. Replacement: `TRBDF2`.

#### Scenario: Deprecated integrator emits warning in v0.11

- **GIVEN** a user selects `Integrator::BDF5` (or `BDF3`, `BDF4`,
  `Gear`, `SDIRK2`) in v0.11
- **WHEN** the code compiles
- **THEN** the C++ compiler emits a `[[deprecated]]` warning with the
  suggested replacement
- **AND** the integrator still works at runtime (deprecation cycle)

#### Scenario: Deprecated integrator removed in v0.12

- **GIVEN** the same code in v0.12 (after the removal cycle)
- **WHEN** the code compiles
- **THEN** the enum value no longer exists and the compile fails
- **AND** the migration message points the user at the replacement

### Requirement: Kernel-Owned Nonlinear Refresh

The transient drivers and the DC operating point SHALL stamp every
static Newton device (smooth diode, Shockley diode, level-1 MOSFET,
level-1 IGBT) without the caller supplying a refresh callback: when the
pool holds such a device and no callback is given, the kernel SHALL
build the standard chain itself. A transient run that is asked to
disable the refresh on a circuit with Newton devices SHALL raise
`UnsupportedError`; it SHALL NOT simulate those devices as open
circuits. The DC operating point MAY keep an explicit opt-out that
returns the linear network.

#### Scenario: Raw driver stamps the diode by default
- **GIVEN** 10 V through 1 kΩ into a Shockley diode to ground with
  100 nF across it
- **WHEN** the bound `run_transient` is called with its default
  arguments at `dt = 1 µs` for 1 ms
- **THEN** the node settles at 0.594 V within 0.01 V (it read 10.000 V
  before this requirement)

#### Scenario: Disabling the refresh is refused
- **WHEN** `simulate(b, 1e-3, dt=1e-6, engine='pwl',
  enable_nonlinear_refresh=False)` is called on that circuit
- **THEN** it raises `UnsupportedError` naming `engine == 'pwl'` and the
  diode, as `engine='trbdf2'` already does

#### Scenario: A circuit without Newton devices is unchanged
- **WHEN** a linear RC is run with `enable_nonlinear_refresh` set to
  `None`, `True` or `False`
- **THEN** the three state trajectories are bit-identical

### Requirement: Native Schedules Supply Exact Edges

Every native schedule SHALL be an edge oracle: each C++ switching
schedule that exposes `next_edge_after` — `SwitchSchedule`,
`NativePwm2Switch` and `NativeMultiMaskPwm` — SHALL be recognised by every transient driver, called without re-entering
Python, and used as the edge oracle by the variable-step engines, so
that each edge is a step boundary and no pulse is located by sampling.

#### Scenario: A narrow window is not stepped over
- **GIVEN** a half bridge on a 1 H / 10 Ω load driven by
  `NativeMultiMaskPwm(T = 1 ms, [0.5, 0.501, 1.0], [hi, lo, hi])`
- **WHEN** 20 periods run on `engine='trbdf2'`
- **THEN** `n_gate_events == 40` and each edge time is within 1e-12 s
  of `k·T + 0.5·T` or `k·T + 0.501·T` (the run saw 0 events before
  this requirement)

#### Scenario: Schedules already recognised are unchanged
- **WHEN** the same half bridge is driven by `NativePwm2Switch` at
  `D = 0.37`, `T = 100 µs`, on a 1 mH / 10 Ω load for 10 periods
- **THEN** the run reports 20 gate events and the same step and solve
  counts as before the change

### Requirement: Fixed-Step Truncation Estimate

The fixed-step engine SHALL estimate, at every step, the local
truncation error of each linear capacitor voltage and inductor current
as `(dt/12)·|f_{k+1} − 2·f_k + f_{k−1}|`, with `f` the derivative the
trapezoidal companion stores (`i_C/C`, `v_L/L`), and SHALL record per
stored sample the largest estimate since the previous sample, relative
to the running peak magnitude of its variable, together with the
worst value of the run, its branch and its time. An estimate SHALL be
formed only when its three derivative values were produced under one
stamped switch mask with no restart step and no source jump among
them. The estimate SHALL NOT change any state: a run with
`resolution_diagnostics` on and off yields bit-identical states.

#### Scenario: RC stepped far above its time constant
- **GIVEN** a 10 V step into an RC run at `dt = 10·τ`
- **WHEN** the result is read
- **THEN** the worst relative truncation is above 0.1 (the node is
  1.87 V off and overshoots to 11.11 V, and nothing is reported
  without this change)

#### Scenario: RC resolved
- **GIVEN** the same RC at `dt = τ/100`
- **WHEN** the result is read
- **THEN** the worst relative truncation is below 1e-5

#### Scenario: A well-resolved converter
- **GIVEN** a 24 V buck (100 µH, 47 µF, 1 Ω, 100 kHz) in continuous
  conduction at T/100
- **WHEN** it runs for 40 periods
- **THEN** the worst relative truncation is below 1e-3 and no estimate
  was formed across a gate edge

#### Scenario: Diagnostics do not change results
- **GIVEN** any fixed-step circuit, with or without Newton devices
- **WHEN** it runs with `resolution_diagnostics` on and off
- **THEN** the two state trajectories are bit-identical

### Requirement: Fixed-Step Nyquist Ringing Detector

The fixed-step engine SHALL record every node voltage or branch
current whose step-to-step difference changes sign on four or more
consecutive steps while each difference exceeds 1 % of that entry's
magnitude at the two samples it joins. A record SHALL carry the
entry, the time the run of alternating steps started, its length and
its largest difference.

#### Scenario: Under-resolved RC rings
- **GIVEN** the RC at `dt = 10·τ`
- **WHEN** it runs
- **THEN** a ringing record names the capacitor node with a run of at
  least 4 alternating steps

#### Scenario: Idle interval of a DCM buck
- **GIVEN** a buck in discontinuous conduction at T/100 on the engine
  without the discontinuity restart rule
- **WHEN** it runs
- **THEN** a ringing record names node `sw` (its samples alternate
  0.50 V / 26.15 V around the true 13.31 V)

#### Scenario: Smooth run is silent
- **GIVEN** an ideal LC oscillation resolved with 100 steps per period
- **WHEN** it runs for 1000 periods
- **THEN** no ringing record is produced

### Requirement: Diode Commutation Signals With Forward Drop

Every engine SHALL decide a PWL diode's state through the single
`SwitchedDiode` law (`decide`, `crossing_signal`), so that no engine
lets an ON diode conduct backwards: the pwl event iteration, DC
operating point and seeding through `DiodeEventState::update_from_state`;
the pwl sub-step watcher on `v − V_on`; TR-BDF2 crossing localisation,
held and forbidden checks on `v − V_f` while ON and `v − V_on` while OFF;
the DSED turn-ON predicate on `v − V_on`, the turn-OFF predicate on
`v − V_f`, and the DSED settle through `decide`. When the DSED settle
cannot converge, its error SHALL suggest a hysteresis band
`V_th = V_f + 1e-3`.

#### Scenario: Resistive half-wave turns on and off at V_f
- **GIVEN** 10 V peak, 50 Hz into a diode (`g_on = 20`, `V_f = 0.7`) and
  10 Ω
- **WHEN** simulated on pwl, trbdf2 and auto
- **THEN** conduction starts near 223 µs and ends near 9.777 ms, the
  output averages 2.8268 V, and the diode current never falls below
  −(1e-7 A + 1e-4·max|i_D|): OFF leakage `g_off·|v|` (1e-8 A on pwl)
  plus a variable-step landing just past the current zero (−1.6e-7 A on
  trbdf2 and auto), far above the −g_on·V_f = −14 A a decision site
  that ignored `V_f` would allow

#### Scenario: DSED needs a band
- **GIVEN** a circuit whose diode turns on at zero current
- **WHEN** it runs on `engine='dsed'` with `V_th = V_f + 1e-3`
- **THEN** it matches pwl
- **AND** with `V_th ≤ V_f` it either settles or raises an error that
  names the band advice

### Requirement: Control Tick Instants

Each control tick source SHALL have its own period: a source with period
`T` SHALL fire at `t_start + k·T` for every integer `k ≥ 0` such that
`t_start + k·T < t_end`, and at no other time. The instant SHALL be
computed from the integer `k`, not accumulated. The number of ticks of a
source SHALL therefore be `ceil((t_end − t_start)/T)` on every engine
that accepts it. Sources due at the same instant SHALL fire in
registration order, and the state passed to a tick SHALL be the solution
at that instant.

#### Scenario: Tick count is the same on both engines
- **GIVEN** an observer with `controller_period = 100 µs` on a 2 ms run
- **WHEN** it runs on `engine='pwl'` at `dt = 1 µs` and on
  `engine='trbdf2'`
- **THEN** the observer is called 20 times on each (it was called 2001
  times on `pwl`)

#### Scenario: First tick at the start
- **WHEN** a 2 kHz closed loop runs for 20 ms
- **THEN** it ticks 40 times, the first at `t_start` with the initial
  state and the last at 19.5 ms

#### Scenario: Coincident ticks keep registration order
- **GIVEN** three sources registered in the order 1 kHz, 2 kHz, 4 kHz
- **WHEN** they run for 10 ms
- **THEN** they fire 10, 20 and 40 times, and at every multiple of 1 ms
  the three fire in the order registered

### Requirement: Exact Multi-Rate Ticks on the Variable-Step Engine

The variable-step engine SHALL land a step boundary on every tick
instant of every source and SHALL fire, at that boundary, only the
sources due there. A tick SHALL fire before the gate functions are
sampled for the step that follows it. A run with a single source SHALL
be bit-identical to the engine before per-source periods existed.

#### Scenario: A slow loop is not driven at the fast rate
- **GIVEN** a buck with a PI loop at 2 kHz and a passive observer with
  `controller_period = 50 µs`, 20 ms, no `dt`
- **WHEN** it runs on the variable-step engine
- **THEN** the PI updates 40 times and the observer is called 400
  times; the time-weighted V_out over the last 5 ms is within 0.01 V of
  the run without the observer (13.033 V). Before, the PI updated 400
  times and V_out read 12.091 V

#### Scenario: Ticks land on their instants
- **WHEN** the tick times of that run are compared with `k·T`
- **THEN** each is within `1e-12·T`

### Requirement: Scheduled Ticks on the Fixed-Step Engine

The fixed-step engine SHALL deliver tick `k` of a source at the first
grid point at or after `t_start + k·T`, counting `k` as an integer, so
that no tick is lost or duplicated. It SHALL refuse a period shorter
than the step. When the period is not an integer multiple of the step it
SHALL warn once, stating that ticks are late by less than one step, and
SHALL record the largest lateness in the result.

#### Scenario: No tick is lost
- **GIVEN** two bucks with loops at 20 kHz and 2 kHz, 10 ms,
  `dt = 1 µs`
- **WHEN** the run completes on `engine='pwl'`
- **THEN** the loops ticked 200 and 20 times (the 20 kHz loop ticked
  198 times before)

#### Scenario: Period shorter than the step
- **WHEN** a source with `T = 0.5·dt` is passed to `engine='pwl'`
- **THEN** the call raises an error naming the period and the step

#### Scenario: Period that is not a multiple of the step
- **WHEN** a source with `T = 2.5 µs` runs at `dt = 1 µs` for 1 ms
- **THEN** it ticks 400 times, one warning is emitted, and the recorded
  largest lateness is below 1 µs

### Requirement: DSED Auto Integrator Prefers the Exact Stepper

The DSED engine with `integrator='auto'` SHALL advance a mode with the
closed-form (exact) propagator whenever that mode has one, regardless of
the mode's stiffness. It SHALL fall back to the stiffness detector's
choice between the explicit and the BDF2 integrator only for a mode
without an exact stepper. The result SHALL report the number of steps
taken by each of the three paths.

#### Scenario: Fast RC mode on the default integrator
- **GIVEN** 100 V through 10 Ω onto a node with 1 nF to ground and a
  1 mΩ switch to ground, gated at 100 kHz, 50 % duty, 4 periods
- **WHEN** `simulate(b, 4e-5, engine='dsed', switch_fn=fn)` runs with
  the default integrator
- **THEN** in each interval with the switch open the node voltage
  follows `100 − 99.99·exp(−(t − t_off)/10 ns)` within 1e-5 V, it stays
  within 0 V and 100.001 V over the whole run, and
  `n_exact_steps > 0` with `n_bdf2_steps == 0` (it ranged from −99.98 V
  to 196.08 V before)

#### Scenario: A mode without an exact stepper still runs
- **WHEN** a circuit whose current mode has no exact stepper is run
  with `integrator='auto'`
- **THEN** the run completes on the numeric integrators and agrees with
  the fixed-step engine at a converged step within 0.1 % of the
  observable's span

### Requirement: DSED BDF2 Bootstrap Is L-Stable

The first step of every DSED BDF2 segment SHALL be a backward-Euler
step, `(I − h·A)·y₁ = y₀ + h·b(t + h)`. It SHALL NOT be a
Crank–Nicolson step. The integrator SHALL remain second order on
non-stiff modes.

#### Scenario: Stiff start does not overshoot the source
- **GIVEN** `y' = (100 − y)/τ` from `y₀ = 0`
- **WHEN** one bootstrap step is taken with `h/τ = 100`
- **THEN** `y₁ = 99.0099` within 1e-9 relative (it was 196.0784), and
  the following BDF2 step gives 100.4731

#### Scenario: Explicit BDF2 on the fast RC mode
- **WHEN** the circuit of the previous requirement runs with
  `integrator='bdf2'`
- **THEN** the first sample after each turn-off is
  `100·(h/τ)/(1 + h/τ)` within 0.01 V, `h` being the step the run took
  (90.909 V at 0.1 µs), and the node voltage stays between 0 V and
  102.8 V (it reached 166.67 V and −99.98 V before)

#### Scenario: Second order is kept
- **WHEN** a mode with `h/τ = 0.01` is integrated at `h` and at `h/2`
- **THEN** the global error falls by a factor of 4 within 10 %

### Requirement: Fixed-Step Event Location

The fixed-step engine SHALL locate, inside a step, the time of every
diode commutation, gate edge and source jump when
`enable_substep_state_correction` is set. A diode commutation SHALL be
located by linear interpolation of `SwitchedDiode::crossing_signal`
between the state at the start of the step and the first solve of the
event iteration, taken under the bits the step started with. A gate
edge SHALL be taken from the schedule's `next_edge_after` when it has
one; a `switch_fn` without it SHALL keep the restart rule's
start-of-step sampling. `SimulationResult::commutation_events` SHALL record
the located time.

#### Scenario: Diode turn-off in a DCM buck
- **GIVEN** a buck in discontinuous conduction at T/100 for 1000
  periods
- **WHEN** the result's `commutation_events` are read
- **THEN** every turn-off event's `t_estimated` is within 0.05 dt of
  the zero crossing of the inductor current (it is an integer grid
  index 0.32–0.33 dt early without this change)

#### Scenario: Edge from a schedule with an edge oracle
- **GIVEN** a `NativePwm2Switch` whose duty is not a whole number of
  steps
- **WHEN** it drives a fixed-step run
- **THEN** each edge is split at `next_edge_after`

### Requirement: Fixed-Step Event Splitting

The fixed-step engine SHALL take a step that contains a located event
as a trapezoidal sub-step up to the event under the pre-event mask,
followed by the discontinuity restart rule from the event: an
SDIRK(2,2) step to the grid point and SDIRK steps for the next two grid
steps. The stored samples SHALL stay on the uniform grid
`t_start + k·dt`. Events in one step SHALL be taken in time order; an
event closer than 1 % of dt to a boundary of its interval SHALL be
taken at that boundary. Every sub-step solve SHALL pass the stateful
devices the step size and the integration rule it uses. The engine
SHALL thereby be second-order accurate for gate edges that do not lie
on the grid. The number of split steps SHALL be reported in
`SimulationResult::n_split_steps`.

#### Scenario: Gate edge off the grid is second order
- **GIVEN** 10 V, a switch, 1 Ω and 1 mH, the switch closing at
  `(k + 0.3)·dt`
- **WHEN** it runs at dt = 8, 4, 2 and 1 µs
- **THEN** the inductor-current error 0.5 ms after the edge is at most
  1e-5 A at dt = 2 µs (2.43e-3 A on the engine before the restart
  rule; first order with the restart rule alone, which snaps the edge
  to a step boundary)
- **AND** it falls by a factor of at least 3.7 per halving of dt

#### Scenario: Duty that is not a multiple of dt
- **GIVEN** a 24 V buck (100 µH, 47 µF, 1 Ω, 100 kHz) with D = 0.4567
  against the exact piecewise-LTI solution
- **WHEN** it runs 40 periods at T/50 … T/800
- **THEN** the output-voltage error is at most 2e-5 V at T/50 and
  falls by a factor of at least 3.5 per halving of dt

#### Scenario: Result does not depend on where the grid falls
- **GIVEN** a buck in discontinuous conduction run to steady state at
  T/100, T/101 and T/400
- **WHEN** the output voltage at the end is compared
- **THEN** the three values agree to below 1e-4 relative (T/101 is
  0.47 % away from the other two on the default engine; the restart
  rule alone already brings it to 6.9e-6)

#### Scenario: Output grid is unchanged
- **GIVEN** any run with split steps
- **WHEN** `result.times` is read
- **THEN** `times[k] = t_start + k·dt·store_every` exactly and
  `n_split_steps` is greater than zero

#### Scenario: Stateful device in a split step
- **GIVEN** a circuit with a charge-based nonlinear capacitor and a
  gate edge inside a step
- **WHEN** the step is split
- **THEN** the device is stamped at `dt1` under the trapezoidal rule
  and at `γ·dt2` for the SDIRK stages, and its result converges at
  second order (Richardson ratio between 3.4 and 4.7)

### Requirement: Event Splitting Requires The Restart Rule

`enable_substep_state_correction` SHALL require the discontinuity
restart rule and the engine SHALL raise an error naming both options
when it is set without it. With the option off the fixed-step engine
SHALL produce the results of the restart rule alone, bit for bit.

#### Scenario: Option set without the restart rule
- **GIVEN** `enable_substep_state_correction=True` and
  `discontinuity_restart=False`
- **WHEN** `simulate` is called
- **THEN** it raises `UnsupportedError` (a `ValueError`) that names
  both options

#### Scenario: Option off
- **GIVEN** a circuit with off-grid edges
- **WHEN** it runs with the option off
- **THEN** its states equal those of the restart rule alone, bit for
  bit, and `n_split_steps` is 0

### Requirement: Fixed-Step Schedule Evaluation Count

The fixed-step engine SHALL evaluate `switch_fn` exactly once for each
distinct time at which it solves during a step. Event iterations at the
same time SHALL reuse that gate mask and combine it with the current
diode mask. The result SHALL be identical to evaluating `switch_fn`
before every solve whenever `switch_fn` returns the same mask for the
same `t` within a step.

#### Scenario: One call per nominal step
- **GIVEN** a circuit with a PWL diode and a schedule that counts its
  calls, run without dt-retries or sub-step correction
- **WHEN** it is run for `N` steps and again for `2N` steps
- **THEN** the second run makes exactly `N` more calls than the first

#### Scenario: A retry sub-step reads the schedule at its own time
- **GIVEN** a step that is re-taken as two half-steps
- **WHEN** the step completes
- **THEN** the schedule was called once for each of the two sub-step
  times and not again for the event iterations inside them

#### Scenario: Result unchanged
- **WHEN** the reference golden circuits are run
- **THEN** states, the switch-state record and
  `event_iteration_count` are equal to the goldens (`np.array_equal`)

### Requirement: Fixed-Step Segment Lookup Memoisation

The fixed-step engine SHALL NOT search the mask table for a solve whose
mask equals the mask of the previous solve, provided the cache has not
been structurally modified in between. The cache SHALL expose a
generation counter that changes on every insert, eviction, parametric
refactor and clear; a memoised segment SHALL be discarded when the
generation differs. A memoised hit SHALL update the segment's recency
exactly as a searched hit does.

#### Scenario: Searches bounded by mask changes
- **GIVEN** a buck converter run for 10 000 steps over 100 PWM periods
- **WHEN** the run completes
- **THEN** `counters["segment_searches"]` is at most the number of mask
  changes plus one

#### Scenario: Eviction invalidates the memo
- **GIVEN** a lazy cache with a byte budget that holds one segment
- **WHEN** the mask alternates between two values
- **THEN** every solve uses a valid segment and the states equal those
  of a run with an unlimited budget

### Requirement: Fixed-Step Loop Has No Per-Step Scratch Initialisation

The fixed-step engine SHALL allocate and initialise its event-iteration
scratch once per run. Rollback snapshots SHALL copy only state that a
rollback restores, and SHALL NOT be taken when no rollback path is
enabled for the run.

#### Scenario: No rollback path, no snapshot
- **GIVEN** `max_dt_halvings = 0` and
  `enable_substep_state_correction = false`
- **WHEN** a run completes
- **THEN** `counters["rollback_snapshots"]` is 0 and the states equal
  the goldens

#### Scenario: Rollback still restores the step start
- **GIVEN** a circuit whose step is re-taken at a smaller `dt`
- **WHEN** the run completes
- **THEN** the states equal those produced before this change

### Requirement: Sparse Source And History Passes

The right-hand-side contribution of sine, PWM and pulse sources SHALL
be written only to the rows those sources own, from index lists built
once per run. Companion coefficients that depend only on `dt` and a
device parameter SHALL be computed once per `dt` value. The assembled
right-hand side SHALL be bitwise equal to the one produced by the dense
passes.

#### Scenario: Right-hand side unchanged
- **WHEN** the reference golden circuits with sine, PWM and pulse
  sources are run, including one that takes a dt-retry
- **THEN** the states match the goldens by value and by byte hash

### Requirement: Fixed-Step Loop Counters

A fixed-step run SHALL report `switch_fn_calls`, `segment_searches`
and `rollback_snapshots`. The counters SHALL be deterministic for a
given circuit and options.

#### Scenario: Counters are reproducible
- **WHEN** the same circuit is run twice with the same options
- **THEN** the three counters are equal between the runs

### Requirement: Fixed-Step Discontinuity Restart

The fixed-step engine SHALL, when
`SimulationOptions::discontinuity_restart` is set, take the step that
contains a discontinuity and the next two steps as Alexander SDIRK(2,2)
steps (`γ = 1 − 1/√2`, L-stable, second order) instead of trapezoidal
steps, and SHALL keep the trapezoidal rule on every other step. Each
SDIRK step from `t0` over `h` SHALL be two backward-Euler-like stages of
`γh`: stage 1 ends at `t0 + γh`; stage 2 ends at `t0 + h` and starts
from the pseudo previous state `x0* = x0 + ((1 − γ)/γ)(x1 − x0)`; the
commit SHALL be taken once per step from stage 2.

A discontinuity is:
- a change of the stamped switch mask (gate or diode) with respect to
  the previous committed step;
- a diode flip found by the event iteration of the step itself, including
  one inside a restart step, which SHALL re-arm the window for the next
  two steps;
- a source jump at or inside the step;
- a jump declared by a `b_extra_fn` through its optional
  `next_jump_after(t)` attribute;
- the first step of a run, except a run resumed from a `SolverSnapshot`
  and a `start_from_dc_op` run.

The number of steps still owed SHALL be carried by
`SolverSnapshot::restart_steps_left` and its pickle. Both stages SHALL be
solved on one factor per mask at the fixed stage step `2γ·dt`, built
once. The number of restart steps SHALL be reported in
`SimulationResult::n_restart_steps` and the factorisations made for
them in `SimulationResult::n_restart_factorizations`. Undeclared jumps
of a `b_extra_fn` SHALL NOT restart. Enabling the rule together with
`enable_substep_state_correction` SHALL be refused, naming both options.

#### Scenario: Gate edge on the grid is second order
- **GIVEN** 10 V, a switch (`g_on` = 1e3 S), 1 Ω and 1 mH in series,
  the switch closing at a grid point `te`
- **WHEN** it runs on the fixed engine at dt = 4, 2 and 1 µs with the
  rule on
- **THEN** the inductor current 0.5 ms after `te` is within 2e-6 A of
  the exact value at dt = 2 µs (it is 6.07e-3 A off without the rule)
- **AND** the error falls by a factor of at least 3.7 per halving of dt

#### Scenario: Buck in continuous conduction converges at second order
- **GIVEN** a 24 V buck (100 µH, 47 µF, 1 Ω, 100 kHz, D = 0.5, PWL
  switch and diode) with both gate edges on the grid, started from
  rest, against the exact piecewise-LTI solution
- **WHEN** it runs for 40 periods at T/50, T/100 and T/200 with the rule
  on
- **THEN** the inductor-current error at the end of period 40 is at
  most 2.5e-7 A at T/50 (1.18e-2 A without the rule)
- **AND** it falls by a factor of at least 3.8 per halving of dt

#### Scenario: One factor per mask
- **GIVEN** a buck run of 1000 periods with the rule on
- **WHEN** the run completes
- **THEN** the event-solver build and refactor counters are zero and no
  stage solve refactors

#### Scenario: A consistent start does not restart
- **GIVEN** a circuit started with `start_from_dc_op=True` whose mask
  and sources do not change during the run
- **WHEN** it runs with the rule on and with the rule off
- **THEN** the two state trajectories are bit-identical and
  `n_restart_steps` is 0

#### Scenario: A run resumed inside a restart window stays exact
- **GIVEN** a buck run stopped one step after a gate edge, its
  `final_snapshot` pickled and resumed
- **WHEN** both parts use the rule
- **THEN** the snapshot owes two restart steps and the resumed
  trajectory equals the uninterrupted one to 1e-12

#### Scenario: Resonant modes survive the restarts
- **GIVEN** a Q = 50 series tank driven at resonance by a ±50 V PWM
  source (two restart windows per period)
- **WHEN** it runs 400 periods at T/50 and T/100 with the rule on
- **THEN** the steady-state peak current error is within 1.5 times the
  error without the rule
- **AND** an ideal LC beside an electrically isolated PWM source keeps
  its energy after 100 periods within 0.5 % of the rule-off value

#### Scenario: A declared b_extra_fn jump restarts
- **GIVEN** an RC driven by a 10 V step injected by a `b_extra_fn` that
  declares its jump through `next_jump_after`
- **WHEN** it runs at dt = τ/10 with the rule on
- **THEN** the step restarts and the largest error is below 5e-3 V
- **AND** the callback is called once per stage time, never twice for
  the same time

### Requirement: Fixed-Step First Step From An Inconsistent Start

With the restart rule on, the fixed-step engine SHALL be second-order
accurate from a start that carries no derivative history: a zero
state, builder initial conditions (`i0=`, `c0=`) and `initial_state=`.
The first three steps of such a run SHALL be restart steps.

#### Scenario: RL decay from an initial current
- **GIVEN** 1 Ω and 1 mH in parallel with `i0` = 5 A
- **WHEN** it runs to 5 τ at dt = 4, 2, 1 and 0.5 µs
- **THEN** the relative error against `5·exp(−5)` is below 1e-5 at
  dt = 4 µs (1.997e-3 without the rule) and its order is above 1.85
- **AND** each of the first three steps multiplies the current by the
  SDIRK(2,2) amplification factor of `di/dt = −(R/L) i`, and the fourth
  is trapezoidal

#### Scenario: A start that was already consistent stays second order
- **GIVEN** an RL driven from rest by a sine source that is 0 V at
  t = 0
- **WHEN** it runs to 5 τ at dt = 4 µs
- **THEN** the relative error stays below 1e-6 and the order above 1.9

### Requirement: Fixed-Step Gate Sampling At The Step Start

With the restart rule on, the fixed-step engine SHALL stamp the step
`(t_{k−1}, t_k]` with the gate mask `switch_fn(t_{k−1})`, so that a
right-continuous schedule whose edge lies on a grid point takes effect
exactly at that point, on the dynamic path and on the static path (no
inductor or capacitor) alike. `SimulationResult::switch_state_bits`
SHALL keep recording, for every stored sample, the mask that sample was
solved under. With the rule off the engine SHALL keep stamping the step
with `switch_fn(t_k)`.

#### Scenario: Right-continuous PWM on the grid
- **GIVEN** the RL circuit above and a schedule that is closed for
  `t ≥ te`, `te` on the grid
- **WHEN** it runs with the rule on
- **THEN** the first sample recorded with the closed mask is the one at
  `te + dt` and the equivalent edge-time error is below 0.01 dt
  (+0.500 dt without the rule)

#### Scenario: The static path follows the same rule
- **GIVEN** a switch and resistors only, with a PWM source, run through
  `run_transient` on a cache built at dt = 0
- **WHEN** it runs with the rule on
- **THEN** the first closed sample is one step later than with the rule
  off and the sample on a PWM jump reads the left limit

#### Scenario: Recorded mask is the stamped mask
- **GIVEN** any fixed-step run with a `switch_fn`
- **WHEN** the result is read
- **THEN** `switch_state_bits[k]` equals the gate mask at the start of
  the step that produced sample `k`, combined with the diode bits the
  sample was solved under

### Requirement: Restart Step Event Iteration

Each stage of a restart step SHALL run its own diode event iteration
from the state at the start of that stage. A diode flip in either stage
SHALL extend the restart window to cover the following two steps.

#### Scenario: Freewheel diode picks up the inductor current
- **GIVEN** the buck above at T/100
- **WHEN** the switch opens on a grid point
- **THEN** the freewheel diode is ON in the first stage after the edge
  and the output settles at the reference value (12.229 V at the end of
  period 40)

#### Scenario: A late diode flip re-arms the window
- **GIVEN** a series L-C-diode whose half-sine lasts 1.5 dt after a gate
  edge
- **WHEN** it runs with the rule on
- **THEN** the diode turns off in the second restart step and the
  window is extended: 7 restart steps in all (6 without the re-arm)

#### Scenario: No alternation in the idle interval of a DCM buck
- **GIVEN** the same buck with 50 Ω and D = 0.3 (discontinuous
  conduction)
- **WHEN** it runs at T/100 and at T/400 with the rule on
- **THEN** `v(sw)` stays within 1 % of `v_out` over the idle interval
  (it alternates 0.50 V / 26.15 V around 13.31 V without the rule)

#### Scenario: Hard-switched capacitor
- **GIVEN** 100 V through 10 Ω into a node with 1 nF and a 1 mΩ switch
  to ground, switched at 100 kHz
- **WHEN** it runs at dt = 1e-8 with the rule on
- **THEN** the on-state switch current stays within 10.00 ± 0.01 A
  (−9.8 / +29.8 A without the rule)
- **AND** at dt = 1e-9 it stays within 10.00 ± 0.02 A (−79 / +99 A
  without the rule)

### Requirement: Backward-Euler Stage For Stateful Devices

`pwl::TrBdf2Stage` SHALL provide a `BackwardEuler` stage,
`dX/dt = (X − X_n)/h_e` with `h_e` the interval the solve advances,
and the nonlinear capacitor, the saturable inductor (including gapped
and Jiles–Atherton cores), the Lauritzen diode, the IGBT tail and the
MNA-native PMSM SHALL each stamp and commit under it, and SHALL each
extrapolate their stored charge or flux to the stage-2 pseudo previous
state. The Jacobian of the `BackwardEuler` stage at `h_e` SHALL equal
the Jacobian of the `Trapezoidal` stage at `2·h_e`; the saturable
inductor's row SHALL stay in conductance form. Every solve SHALL set the
device step and the device stage at the single point all solves pass
through.

#### Scenario: Charge is conserved from the first step
- **GIVEN** a charge-based nonlinear capacitor charged from rest by a
  constant 6 A at dt = 2e-11
- **WHEN** it runs with the rule on
- **THEN** `Q(v(t))` equals `I·t` to 1e-6 relative at every sample
  from the first (it equals `I·(t − dt/2)` without the rule)

#### Scenario: Saturable inductor across an edge
- **GIVEN** a saturable inductor driven into saturation behind a
  switch that closes on a grid point onto 10 V and 1 Ω, against a
  reference integrated to 1e-12
- **WHEN** it runs to 0.5 ms at dt = 4, 2, 1 and 0.5 µs with the rule
  on and off
- **THEN** with the rule on the current error falls by a factor of at
  least 3.7 per halving of dt (it halves without the rule)

#### Scenario: Stateful devices and coupled windings through a restart
- **GIVEN** a Lauritzen diode reversed by a source jump, an IGBT with a
  tail turned off by a gate jump, a two-winding transformer behind a
  switch, and a salient MNA PMSM stepped by a source jump
- **WHEN** each runs at four step sizes halving from the coarsest with
  the rule on
- **THEN** the step-halving differences of the observed current shrink
  by a factor between 3.5 and 4.6 (second order); without the rule the
  first three shrink by a factor of about 2

#### Scenario: Same matrix as the trapezoidal stage
- **GIVEN** each of the five device kinds at an arbitrary operating
  point
- **WHEN** it is stamped under `BackwardEuler` at `h_e` and under
  `Trapezoidal` at `2·h_e`
- **THEN** the two Jacobian contributions are equal to 1e-14 relative

### Requirement: Fixed-Step Source Jumps

With the restart rule on, the fixed-step engine SHALL know the jump
times of pulse sources with zero rise or fall time and of PWM voltage
sources. A step that ends on a jump SHALL evaluate that source at its
left limit, and the step that starts on the jump SHALL be a restart
step. A jump strictly inside a step SHALL make that step a restart
step.

#### Scenario: Source step on the grid into an RC
- **GIVEN** a 0 → 10 V pulse source whose edge lies on a grid point,
  1 kΩ and 1 nF (τ = 1 µs)
- **WHEN** it runs at dt = τ/10, τ/20, τ/40
- **THEN** the largest error against `10·(1 − exp(−(t − te)/τ))` is at
  most 5e-3 V at dt = τ/10 (0.475 V without the rule)
- **AND** it falls by a factor of at least 3.5 per halving of dt

### Requirement: Transient Newton Roundoff Acceptance

A Newton solve taken by a transient engine SHALL return its last
iterate instead of failing, when its iteration budget is exhausted
without the absolute convergence test passing, if the step `dx` did
not contract over its last two iterations, `‖dx‖∞` is at most 1e-6 of
`max(1, ‖x‖∞)`, and the row-wise backward error
`max_i |f_i| / (|J|·|x| + |b|)_i` is at most eight times the machine
epsilon, with `|J|·|x| + |b|` the sum of the magnitudes of the terms
the row is made of. Every such acceptance SHALL be recorded in the
result (count, the largest backward error, the row it came from) and
reported to the user once per run, and an abort whose acceptance
check declined SHALL say which condition failed. The absolute tolerances `tol_newton_dx` and
`tol_newton_res` SHALL keep their meaning and their defaults, and a
solve that passes the absolute test SHALL return exactly what it
returned before.

#### Scenario: Series inductors below the roundoff floor
- **GIVEN** 10 V, 10 Ω, two series 100 µH inductors carrying 0.9 A and
  a Shockley diode
- **WHEN** it runs on the fixed engine at dt = 1e-11, 1e-12 and 1e-13 s
- **THEN** each run completes (each aborts with `‖dx‖` = 2^-29, 2^-26,
  2^-23 without this change) and reports its roundoff acceptances
- **AND** the inductor current's change over the run, divided by
  `dt/L`, equals that of the dt = 1e-8 s, 10 mH run (no acceptance) to
  1e-3 relative

#### Scenario: A converging run is unchanged
- **GIVEN** a circuit whose every Newton solve passed the absolute
  test before
- **WHEN** it runs with the acceptance enabled
- **THEN** its states are bit-identical and no roundoff acceptance is
  recorded

#### Scenario: A bouncing iterate is still refused
- **GIVEN** the phase-shifted full bridge with PWL rectifier diodes and
  a hysteretic primary at dt = 2 ns, whose Newton iterate bounces at a
  residual near its rounding, untied and with the secondary's tie
  stiffened (at 10 ns the tie retry now converges)
- **WHEN** it runs
- **THEN** the roundoff acceptance does not accept it and the run
  aborts with the floating-subnet diagnostic, which says the tie retry
  was tried

#### Scenario: An isolated island's tie is stiffened only on the fixed engine's last walk
- **GIVEN** the same bridge with a hysteretic primary at dt = 10 ns,
  whose failed solves the direct form cannot finish either
- **WHEN** it runs on the fixed engine
- **THEN** a third walk of the dt halvings retries those solves with the
  preflight tie of the isolated secondary (its only path to ground)
  stiffened to 1 kOhm, accepts a solve only when the tied step passes
  the absolute `dx` test and the ORIGINAL equations' residual passes
  the existing residual test, counts the accepts and the largest
  residual left in `counters`, and warns once
- **AND** a circuit with no isolated island aborts as before

### Requirement: DC Cascade Keeps The Absolute Step Test

The roundoff acceptance SHALL NOT be available to the DC operating
point solves (direct, gmin stepping, source stepping, continuation,
pseudo-transient). Those solves SHALL keep the absolute `dx` and
residual tests as their only convergence criterion, so that a direct
solve that cannot reach the absolute tolerance still falls through to
the next stage of the cascade.

#### Scenario: Stiff diode chain falls through to gmin stepping
- **GIVEN** the diode chain of
  `test_gmin_stepping_solves_what_the_direct_solve_cannot`
- **WHEN** the DC operating point is computed with `auto`
- **THEN** the direct solve fails, gmin stepping supplies the answer,
  and the operating point equals the previous one bit for bit (it does
  not stop at the root 10.67 V away)

