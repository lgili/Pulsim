# Known limitations of Pulsim 2.1

This page lists the defects and gaps that Pulsim 2.1 ships with (the
rows written for 2.0 were re-checked on the 2.1 code base; the fixed
ones are gone). Each row gives the
measured effect and one workaround. Where a test pins the defect, the
row names it. These tests are strict xfails, so the suite fails as soon
as the defect is fixed and the row has to be updated.

The usage traps are not repeated here. They are behaviour by design
that returns a plausible wrong number: a diode `V_th` that is not a
forward drop, `.mean()` on the variable-step grid, `SwitchStateMask(n)`
taking a size, MOSFET bit numbering, undriven switches that close, a
broad `except` around `simulate`. They are in the
[AI usage guide, section 5](ai-guide.md#5-traps) (`python -m
pulsim.guide`). How to check a result is in its
[section 6](ai-guide.md#6-how-to-verify-a-result). Newton failures and
their messages are covered in [Gotchas](gotchas.md).

## Opt-in features of 2.1 with open findings

These options default off; with default options none of this is reached.
The numbers are in the `Known limitations` part of the 2.1.0 entry of the
[changelog](https://github.com/lgili/Pulsim/blob/main/CHANGELOG.md).

* **A located diode turn-off with the split** (`discontinuity_restart=True,
  enable_substep_state_correction=True`): the event is taken at the
  crossing by moving the current of each uncoupled linear inductor the
  turn-off pins (one the move takes to zero current: the diode's series
  branch) along its slope by at most `split_snap·dt`; capacitors and other
  inductors are not moved, their rate being continuous at a zero-current
  turn-off. This applies inside a step and
  within the snap of either step edge. What is moved is that inductor's
  history (what the next step integrates from) and the event's right-limit
  row, which is solved from it. The solved state `x` is not moved: the
  stored grid row at the same instant, the loss booking, a transmission
  line's history and a snapshot's `x` keep the locator's leftover, at most
  the inductor's slope times `split_snap·dt` (about 26 µA between the two
  rows at one instant on the 10 V half-wave RL load at `split_snap=0.01`).
  Not moved at all, and so keeping the locator's leftover current in the state
  and in the row (at most its slope times `split_snap·dt`, read through
  `1/g_off`: 25.6 V on a 10 V half-wave RL load at `split_snap=0.01`, under
  0.003 V at the default `1e-6`): every circuit with coupled windings or
  with any device the engine refreshes each solve (Newton devices such as
  the level-1 MOSFET, the Shockley / Lauritzen diode and external devices;
  stateful ones such as an IGBT tail, a Coss, a machine; nonlinear
  capacitors; saturable cores), and a crossing whose shift comes out
  beyond `split_snap·dt`. Each such crossing is counted in
  `result.counters["restart_crossings_unmoved"]`, the first one's time in
  `"restart_crossing_unmoved_t"` (None when there is none). A row that is not a pure located
  turn-off (another diode flipping, a gate edge at the same instant) is
  solved in its decided mode and counted in `n_right_limit_fallbacks`.
  The pinned inductor is found by size, not topology: one the move takes
  halfway to zero, or, when none is, the one whose move is nearest the
  diode's leftover current (within half of it; an inductor a leakage holds
  off zero, as on the DCM buck). When exactly one is pinned it is moved by
  the leftover itself, so the right-limit row reads the OFF law to
  round-off; two or more are each moved by their own slope.
  Transmission-line and other line histories are not moved either. Two
  turn-offs inside one snap share one shift (the larger signal's); the
  other keeps at most its slope times the gap between the crossings. A
  fast relaxation the flip excites is no longer overshot on the piece that
  starts at it (fixed: the SDIRK step is L-stable but not monotone, R(z) < 0
  for z < −(1 + √2); the 24 V DCM buck stored V(sw) = 26.48 V 2 ns after a
  turn-off). When the flipped diode's signal reads a mode in that range and
  a backward-Euler re-take of the second stage has the smaller local error
  in the stored-energy norm, with the one-mode fit's misfit on the re-take
  counted against it (an under-resolved oscillation or a second mode on the
  piece is left to SDIRK), the piece keeps the backward-Euler stage, counted
  in `result.counters["restart_monotone_pieces"]` (fixed: it kept a mix of
  the stages, SDIRK's slow content with the re-take's fast mode, which no
  solve produced; the stored row broke KCL at the capacitor's nodes by
  4.2e-4 of its current on that row (3.4e-4 of the node's peak current),
  1.12 mA on a 100 V bridge rectifier at
  dt = 15–100 µs; against the exact engine it was about as accurate, its
  largest state error up to 1.6× smaller at a coarse step). The step after such a piece runs the
  same test on the same diode's signals (counted there too), for what the
  piece leaves of the mode: all of it when the piece is too short for the
  mode (z > −(1 + √2) on it), or the re-take's own lag. Before, that step's
  SDIRK overshoot was stored and the trapezoidal steps after it rang down
  from it (fixed: the same buck stored V(sw) = 25.52 V at dt = 2 ns,
  26.37 V at 1 ns, 28.03 V at 0.7 ns, above its 24.065 V bound; now 24.00,
  24.05 and 24.00 V; the rows 2–20 steps after a turn-off are 0.14 V off the
  exact engine at 2 ns instead of 2.46 V). The row at the end of the short
  piece itself, for z < −(1 + √2) on it, takes the mode's exact decay e^z
  (fixed: it kept SDIRK's overshoot R(z), down to −0.072 of the mode, or the
  re-take's lag: 16 of 191 step sizes from 0.5 to 10 ns stored up to
  24.656 V on that row and its value was up to 2.78 V off the closed form;
  now none above 24.0 V and within 2.4e-5 V). The two second stages of the
  piece (SDIRK's and the backward-Euler re-take, both solves at its end) give
  the mode's error along their difference; the row moves along it and its
  capacitor currents are the same combination of the two solves', so its
  KCL holds as on any other row. Not with sensitivities on (the move has no
  recorded derivative: that row keeps the integrator's value, so the states
  differ from the same run without sensitivities there), a Newton device, a
  stateful history, or a circuit with an island the cut rows shift (anywhere in it). Still open: a piece with z in
  (−(1 + √2), 0) keeps its own error on the mode (up to 2.05 V off the
  closed form at dt = 0.65 ns, inside the bound).
  On a piece much shorter
  than the step (the gate edge 1.9e-14 s before a grid point at
  dt = 10 ns) the row's capacitor current is solved through C/(γh) and
  reads one or two ulps of the capacitor voltage times that: 4.4e-5 A of
  KCL at the DCM buck's output node, on those rows only. A start-up transient faster than the step (a
  capacitor charged from 0 V through a diode, τ = dt/10) is sub-stepped when
  the backward-Euler re-take's own fast error decides the sign it keeps
  (`result.counters["restart_substeps"]`, at most 2^`max_dt_halvings` pieces
  per step): the turn-off lands within 6e-4·dt of the truth; a later step
  whose turn-off is real but decided by such a mode is sub-stepped too (it
  was located on single SDIRK trials, 0.02–0.04·dt early at τ = dt/5 –
  dt/2.5; now within 3.1e-4·dt). A sub-stepped step keeps every piece as a
  line: its turn-off is an `inner_events` row and its losses are booked per
  piece (at most 1024 pieces per step whatever `max_dt_halvings` asks). A charge faster than γ²·dt (τ < 0.0858·dt), which the start's
  probe reads as a jump, is sub-stepped too when the capacitor's terminals
  carry PWL diodes only and the step (or the split's piece) does not start at a
  time event (a gate edge, a source jump; a pulse ramp's corner is none) or a located diode crossing (it was a `capacitor_loop` record at t = 0 with no
  turn-off: v(dt) off by 0.24 V of 20.6 V just below that τ, 0.04 V at
  τ = dt/100; now within 4e-4 V from τ = dt/5 to dt/1000, no record). A
  switch closing onto a charged capacitor keeps its impulse (also with a
  diode in series), and so does the rule without the split. Still open: a mode of
  −(1 + √2) < z < 0 is not judged at all; and past the restart window the
  trapezoidal steps under-resolve the same tail (τ = 0.8·dt – 3.2·dt: the
  turn-off 0.45 – 0.15·dt early, the method's own error, converging).

* **Two diodes turning on at one instant from a leakage-held node, with the
  split** (`discontinuity_restart=True, enable_substep_state_correction=True`):
  the fixed-step engine locates such a tie within a step `dt`, not within the
  locator's usual accuracy (1e-8 s or better for a single diode). On the 325 V
  diode bridge of `python/tests/test_recorders.py` (D1 + D4 at 23.578 ms, their
  common node `dn` held only by a 1 MΩ tie and the 1e-9 S off-conductances,
  dt = 1 µs) pwl reads v(dn) = −8.65e-5 V about 1 µs before the turn-on where the
  exact engine reads −1.078e-4 V, locates D4 alone 9.05e-8 s early, and D1 after
  it anywhere from 1.04e-8 s early to 4.4e-7 s late, or not apart from D4
  (8 bridges with their parameters moved by 1e-12 relative). Which way the tie falls also moves
  `restart_crossings_unmoved` (2 to 6 on those bridges) and the event-factor
  counters. The exact engine and `trbdf2` do not have it; with
  `mode_selection='auto'` the same bridge reads 2.58e-9 s (nominal run only).

* **Restart rule with branch-form diodes** (`discontinuity_restart=True`):
  an ON branch-form diode whose current stays inside the noise band
  (about 1e-8 A) over the solved interval, or reads inside it at a solve of
  a cut's pieces, keeps its state, so the sign of a leak-level current no
  longer decides cuts. A crossing slower than the band per step is
  therefore held until it leaves the band, with the reverse current bounded
  by the band.

* **Restart rule** (`discontinuity_restart=True`): the ideal-switch
  flyback on the fixed engine gets worse under step refinement; an edge
  off the `dt` grid stays first order without event splitting.
  **2.1.0 (the released version) can also return a wrong steady state
  with the rule on:** a diode that turns off inside the restart step's
  second stage is not located, and the stage starts from an extrapolated
  capacitor voltage. Measured on a boost with a 1 nH residual inductance:
  51.34 V with the rule on, against 42.11 V (an independent ODE solve;
  `trbdf2` reads 42.111 V, the fixed engine with the rule off 41.86 V).
  This line fixes it: the turn-off is located and the restart step is cut
  there (counted in `result.counters["n_restart_cuts"]`; the same boost
  reads 42.75 V; re-measured on this line with the 0.5001 h gate sample:
  42.750 V 0.1 us after the edge, 42.114 V at 0.4 us against 41.48 V). On 2.1.0 the rule is off by default; with it on, compare
  against `trbdf2` before trusting it on a converter whose diode commutates
  right after a gate edge.
  Without event splitting, a diode that turns off inside a restart step's
  first stage is not located either: the step keeps a first-order kick
  (`half_bridge_transformer_dc`, dt = 100 ns: up to 3.3e-6 V on V(out) per
  such turn-off; with `enable_substep_state_correction=True` it is located).
  Without event splitting, a sample of an algebraic signal that is
  discontinuous at a rounded edge is the pre-edge value: `scr_halfwave_r`
  on `pwl` with the rule reads 0.0271 against its analytic truth (1.47e-16
  with the rule off).
* **Restart rule, the step after a C_oss collapse**: `with_right_limits(result,
  collapse=True)` rebuilds the post-collapse row x(t_e+) from the next step's
  line (the engine does not export it); where that step has an event, a
  record or another mode, the row is the step's end state, h·x' off. The
  loss readers (`step_start_states`) still read that step as its end power
  times h. Starting it at the post-collapse row instead was measured and not
  taken: on the PSFB and LLC references (dt = 10 ns, both restart options)
  it moves `device_loss_summary`'s `P_avg` / `i_rms` by at most 9e-5
  relative (the PSFB's lightly loaded D3 / D4: 1.1e-3 / 5.9e-3), and
  against the exact engine (1 ns) it is closer for S1, S3, D1 and D3 but
  farther for D5, each by at most a fifth of the run's own error (D3
  `i_rms` −9.4e-2 → −8.9e-2). The PSFB reference's switching energies meet the exact truth's
  trapezoid within 3.2e-3 at dt = 10 ns ([Soft switching](SOFT_SWITCHING.md)); measured
  worst, S4: −3.12e-3 with `discontinuity_restart=True` alone, −2.50e-3 with
  `enable_substep_state_correction=True` as well (S3 −1.77e-3 / −1.56e-3, S1 and S2
  about −1e-4).
* **Fixed engine without the restart rule, C_oss turn-on**: a switch
  closing across its charged C_oss discharges it inside one step and the
  ½·C·v² is lost to numerical damping, booked to no device (−96 % of one
  edge's energy at dt 1e-8). With `discontinuity_restart=True` it is a
  `capacitor_loop` record booked to the switch as `E_impulse`, not
  `E_cond_electrical` (each record within 8e-4 of E_oss on the 48 V C_oss
  buck at dt 1e-7 / 5e-8, the run's energy balance over a turn-on closed to
  second order in dt); see [Losses and thermal](losses-and-thermal.md).
* **TR-BDF2, C_oss turn-on, cost**: the step resolves the discharge mode
  (tau about 1 ps at 1 mOhm, 1 nF) instead of stepping over it: about 170
  accepted steps within 10 tau of each turn-on at the default tolerances
  (48 V, 1 nF, 5 Ohm: 172 with a nonlinear C_oss, 163 with a linear
  capacitor; re-measured 2026-12-03). This is the requested tolerance, not
  an estimator artefact: the capacitor voltage (or charge) decays with the
  mode, so `atol + rtol·|v|` shrinks as fast as the error, and the step sits
  at about 0.057 tau where TR-BDF2's true local error is 0.72 of that
  tolerance (the estimate reads 0.73). The count grows as `rtol^(-1/3)`
  while `atol/rtol` is below the steady voltage (82, 172, 355 at `rtol`
  1e-4 to 1e-6); at `rtol` 1e-8 the default `atol` floors the scale at
  1 V: 1092 (1630 with `atol=1e-11`). Fewer steps: a larger `atol` (a
  looser absolute tolerance on every state; 24 per edge at `atol=1e-2`)
  or `integrator='esdirk43'` (26 per edge at the defaults, 2 to 22 with
  the linear capacitor; 1.4x the linear solves per run here).
* **Restart rule, recorders** (finding F-Z-12): the in-loop feed and the
  stored-array pass agree bit for bit on every sample-type output (kept
  rows, `min` / `max` and their times) and on the event rows. The
  integral-type readings (`integral`, `avg`, `rms`) are two different
  quadratures: the in-loop record is the method's own SDIRK quadrature,
  which keeps `∫i_C dt = C·Δv` and the energy ledgers closed to round-off;
  the stored-array pass is the trapezoid of the state values. They are
  equal off restart steps and differ on a restart step by the leading-order
  estimate (smooth piece) or the bound (mixed-mode step) derived in the
  recorders section of [API reference](api-reference.md). A window that
  ends inside a mixed-mode restart step is first order in that end
  (the charge `∫i_C` against `C·Δv` of the read states: 2.6e-5 relative at
  1 µs on a PWM buck, half that at 0.5 µs; 1.7e-3 before the fix).
  On the measured DCM buck (restart rule, no split, dt = 1 µs) the stored
  trapezoid was the closer of the two to the truth (the exact engine at
  dt = 25 ns): the window integral of i(L) is +2.9e-5 relative from the
  stored arrays, −1.97e-4 in the loop (on a smooth gate-switched RL cell
  the two agree to 1e-9). The gap is a cancellation, not a better
  quadrature: it comes from the steps whose mode changes without a
  located event (a diode turn-off inside the step), where the two
  quadratures are equally far from the truth with opposite signs (sum
  −1.14e-4 in the loop, +1.10e-4 stored, over 160 such steps); the stored
  sign happens to cancel the other steps' −7.8e-5. The feeds' agreement is
  asserted in `python/tests/test_release_findings_b2.py`. The result now
  stores each restart (sub)step's quadrature start
  (`result.quadrature_starts`), and the time integrals of
  `device_loss_summary` (PWL diodes and switches, resistors, inductors,
  branch-form ideal elements), the thermal summary's power of the PWL
  diodes and switches, `pulsim.design`'s `p_in` and the stored-array
  recorder pass (`res.avg`, `res.integral`, `res.rms`) start their lines
  there: they equal the in-loop record except on the held lines named
  below. With the restart rule and the split, on the 325 V / 1 mΩ
  bridge (470 µF ‖ 1 kΩ, `dt` = 1 µs, 60 ms) the summary's diode charge
  against `C·Δv + ∫i(RL)` moved from 3.1e-4 to 2.9e-12 (5.6e-5 → 5.9e-12
  at 0.5 µs; transformer rectifier at 2 µs 1.46e-4 → 2.9e-12). Still from
  the state values: a trapezoid over `with_event_limits` (it shows the
  trajectory), the summary's Newton devices and `pulsim.design`'s other
  readings (`v_out`, the declared node averages); a line that ends at a
  mixed-mode step's held-pieces row (`quadrature_starts["held"]`) keeps
  its old start too (not re-measured since the next change). Since
  [Unreleased] a step the restart rule sub-steps is read piece by piece
  after the run too, as the in-loop record reads it (the boost below with
  100 nF, one turn-on in 150 sub-stepped: +1.09e-7 C on one line before). The diode's turn-on
  collapse of the capacitor from V_th is a `capacitor_loop` record whose
  charge (`ReinitRecord.charges`) `res.avg` / `res.integral` /
  `time_average` and the summary add to the diode since 3.1 (the 100 nF
  boost read −7.98e-4 before, +9.9e-6 now); a kernel recorder's window
  keeps the regular part (the in-loop record −8.08e-4), as a window that
  spans a `resume_from` could not take the first run's records. A step that
  carries a re-initialisation record starts from its stored quadrature
  start where it has one, not from its end sample. Without
  the rule nothing is stored and every reader reads 3e-12, because the
  trapezoid is then the method. A snubbed boost (1 nF across the diode,
  `dt` = T/400, rule + split) closes to −2.2e-7 at `V_th = 0.7` with the
  recorded turn-on collapses added, in `res.avg` and the summary alike
  (−9.98e-6 before 3.1; about 2e-11 C per turn-on is left, not explained)
  and +4.3e-9 at `V_th = 0` (summary −3.1e-7): its turn-on inside the
  first stage of the gate-edge restart step is located. Without the split
  nothing locates it: the capacitance's charging ramp up to the turn-on is
  carried as a move that no integral holds (the rule alone: +1.95e-4 of
  the diode charge at `V_th` = 0 and 0.7).
* **Restart rule, a stateful device's current in a recorder** (fixed
  engine): the current of a nonlinear capacitor or a Lauritzen diode
  (`i(Coss)`, `p(X)`) is given by the engine at the restart lines' points
  like a linear capacitor's, and its window integral is the device's charge
  change (C_oss turn-off on the 48 V buck of
  `python/tests/test_release_findings_de.py`: 3.5436e-8 C, equal to
  q(v) at the window ends to 4e-16 relative). Two things remain. Without the
  event split the turn-off's charge-up is carried as a move that no line
  holds, so `i(Coss)` over that window reads 2.4e-12 C, not 3.54e-8 C (the
  run's trajectory, not the recorder). At an event's right limit, solved by
  Newton for such a circuit, KCL across the event row holds to that solve's
  own tolerance (1e-9 V times the node's conductance, C/ε for a capacitor at
  the node: 1.7e-9 A beside a 1 A capacitor current on the Lauritzen
  recovery of `python/tests/test_recorder_probe_interference.py`), not to
  round-off.
* **Restart rule, a capacitor loop closed at the start** (finding F-Y-7):
  two charged capacitors closed by a 0 V source at t = 0 get a
  `reinit_records` entry with the right `|lambda_|` and `dW` on both
  engines, and each engine's `sample` is the stored row that ends the
  pulse (pwl: row 1, the end of the pulse step, whose row 0 is the start
  solved and already reads the shared charge; the exact engine stores the
  right limit itself as row 0). The fixed engine names no device (it
  names only switches and Newton devices at the dominant state's
  terminals, never the source that closes the loop; the exact engine
  names `V0`), and the two engines sign `lambda_` oppositely (the fixed
  engine: the charge moved into the dominant state; the exact engine's
  constraint record: along the loop's constraint). Read `abs(lambda_)`.
* **A capacitance across a switch at its turn-off** (restart rule +
  split), measured on the 48 V buck with a nonlinear C_oss and a
  branch-form diode of `python/tests/test_release_findings_de.py`: the
  load current charges C_oss to 48 V in 2.164 ns, a lossless transfer
  (the source gives V·Q_oss = 2.19·E_oss, C_oss keeps 1.00, the inductor
  gets 1.19). The restart step is cut where the diode clamps that ramp
  (at 2.164 ns, as a fine `trbdf2` run), and the ramp is integrated as
  ONE piece of that length whatever `dt`: its own truncation leaves
  about +0.0117·E_oss per turn-off in the energy balance (0.2 µs around
  the edge: +0.0175 / +0.0120 / +0.0117·E_oss at `dt` = 100 / 25 /
  12.5 ns, +0.0023 at 1 ns once `dt` resolves the ramp; 5 µs from 1 µs
  before it, with the ON interval's second-order line: +0.060 / +0.024 /
  +0.015 at 100 / 50 / 25 ns; over 0.4 ms +1.87e-5 / +7.6e-6 of the
  source energy at 100 / 50 ns). Without the split nothing locates that ramp:
  the turn-off step carries it as a move that no integral and no record
  holds, about −1·E_oss per turn-off whatever the step (the inductor
  misses the ramp's ∫v·dt). `pulsim.design`'s energy balance books no
  `E_impulse`: on a 100 kHz buck with 1 nF across its switch it reads
  +1.0e-3 of `p_in`, the turn-on collapse (C·V²/2 per period).
* **A gate edge exactly at `t_end`**: the stored last row is its left
  limit on `trbdf2` and on the fixed engine under the restart rule, and
  the loss port's half-open window (`t_from <= t < t_to`) leaves the edge
  to the next run; both engines' kernel counters, `E_on` / `E_off` and
  junction heat follow that window too (19 turn-ons on the C_oss buck
  over 0.4 ms; a resume to 0.41 ms reads 20, as the uninterrupted run).
  `trbdf2` still books the edge in its loss state, which the snapshot
  carries to the resumed run. The rule-off fixed engine books it one step
  early (its first-order edge, in its trajectory).
* **Event splitting** (with the restart rule): a retried step is re-taken
  without its interior events; an even number of edges of an opaque
  `switch_fn` inside one step is not seen. A diode flip in the restart
  window after an event is located (turn-on and turn-off), except: a flip
  in the first stage of a sub-step that starts at an event (taken at the
  event) unless the start probe carried a state's ramp up to that flip
  as a move (a switch-node capacitance charged to a diode's threshold:
  located), and a second flip in the rest of an already cut restart step (a
  turn-off in the run's first step whose transient is faster than the step,
  such as `three_phase_diode_rectifier`'s at 0.63·dt, is located on
  sub-steps: `python/tests/test_restart_startup_substeps.py`). A current that
  stops inside stage 1 of the run's first step (an inductor freewheeling from its
  initial current through a diode row 0 turns on) is not a jump (fixed 2026-12-03:
  3.125 µJ `cut_set` → none); the fix reads row 0's v_L only for an inductor at
  that diode and only up to 2·Σ|v| of the sources and capacitors + 1 V; the
  resistors' drops join that sum only for a current that stopped in stage 1
  (|i| at the stage's end within 2·g_leak·(1 + v_max) + 1e-8·(1 + |i0|), the
  OFF leakage's hold, with g_leak the circuit's summed OFF conductance; a 100 Ω
  load's drop put a real 139 V v_L above the bound and booked a false 0.5 µJ
  before 2026-12-04; a current that decays into a resistor instead, 1 A into
  1 kΩ or 1 MΩ, L/R below the step, is a fast mode and is recorded). The sums
  run over the whole circuit, not the inductor's loop. A decay that leaves less
  than that threshold reads as stopped (a resistor near 1/g_leak, or L/(R·γh)
  below about 1e-8); a decay a diode stops (1 A in 1 µH into 100 V + 1 kΩ,
  stopped at 2.4 ns) is believed with or without the split (no record, as the
  exact engine): under the split the step's first piece ends where the probe
  read the current come to rest, and that piece counts as stopped although its
  own stage 1 does not reach zero (before 3.1 it booked a false 0.605 µJ; the
  samples were right). A saturable core's allowance is
  widened by L(0)/L(i0) up to the same bound (its flux rate grows as a stopping
  current leaves saturation; 0.85 µJ booked falsely before). An inductor
  whose row-0 voltage is above the bound keeps the old record, which without the
  split carries ½·L·i0² of the freewheel too. Measured (100 V freewheel through
  1 µH at 2.5 A, L2 = 1 µH at 1 A from the diode node into: an OFF switch of
  g_off 1e-9 S: 3.625 µJ, split 0.500 µJ, exact engine 0.500 µJ; 1 kΩ: 3.785 µJ,
  split 0.503 µJ; 1 MΩ: 3.625 µJ, split 0.500 µJ, exact engine 0.500 µJ; an OFF
  switch of g_off 1e-3 S: 3.785 µJ with and without the split; dt = 0.1 µs, the exact engine
  at 0.1 ns, which resolves the 1 ns decays of the 1 kΩ and 1e-3 S cases and
  books nothing there). The sources in
  that bound are the independent voltage sources and the capacitors only: a
  freewheel into 100 V made by a VCVS (gain 100 of 1 V) or an ideal
  transformer reads a 3 V bound and keeps the false 3.125 µJ `cut_set` (the
  exact engine books nothing). Counting a controlled source's output was
  tried and dropped: a VCVS or CCVS that reads a node held only by g_off
  copies its ~1e9 V into the bound and hid a real 0.5 µJ cut. Two
  inductors declared at different currents in series (3 A and 1 A, 1 µH
  each) keep their declared currents in row 0 (the exact engine stores the
  flux-conserving 2 A there and records the 1 µJ cut at sample 0); the rule
  records the same 1 µJ `cut_set` at sample 1, and the later rows follow the
  exact engine by time (to the step's accuracy: 1.1868 A against 1.2131 A
  at 0.1 µs through 10 Ω at dt = 0.1 µs, 3e-4 off at 10 ns; exactly in a
  lossless loop). Without the rule the cut is not recorded and the stale
  start history leaves an offset of h·V/(2·ΣL) in a lossless loop (1.67 A
  at dt = 0.1 µs, 0.167 A at 10 ns: the first-order start below).
  The rule alone dates
  a diode flip inside a step at the step end (no locator): on
  `forward_converter` the D_fw hand-over after the switch turn-on costs the
  exact grade 1.5e-4 / 3.3e-5 / 3.5e-5 at dt = 100 / 50 / 25 ns (first
  order, phase dependent); with the split 1.0e-6 / 3.2e-7 / 2.7e-7 (the
  waveform's own level). (F-R-4, fixed: the D_rect re-conduction 6.1 ns
  after the turn-off was held off for a step because the edge's projection
  fitted one of the two winding modes; it now conducts from the edge.)
  Locating an event costs trial solves, each a factorisation: 4–7 trials per located event.
  A current that ramps to zero inside a restart piece after a switch
  turn-off (an exponential freewheel diode: there is no diode state to
  locate) was read by the restart probe as a jump when it ended within
  1.185·γh of the event: the step recorded a `cut_set` and dropped the
  current as an impulse (`ll15_boost_closed_loop` at dt = 0.5 us: 60 mA
  conducting 84 ns, V(vout) 4.3e-3 V low). With the split the piece is now
  cut where the ramp ends (fixed: ll15 V(vout) offset 2.2e-4 V, the charge
  over the edge step 0.52 -> 2.51 nC). Still open: a ramp shorter than
  γ²h ≈ 0.086·h stays an impulse (the probe cannot tell it from a fast
  mode; ll15's start-up edges, 413 records). One ending between 1.185·γh
  and 3γh ≈ 0.88·h is read from the probe's stages (at rest by its third,
  or a kink in its third confirmed at rest by one more stage) and cut
  there too (fixed: +17 % charge at 0.70·h, −24 % at 0.36·h, now within
  0.5 %); one ending after 0.88·h is still integrated across by SDIRK
  (+6.5 % of its charge at 0.88·h, +2.1 % at 0.95·h,
  `python/tests/test_restart_ramp_end_cut.py`). The rule alone keeps the
  impulse and the late window (an edge on the grid: +17.8 % at 0.5·h; an
  edge off the grid is sampled at the step start, so its pulse is lost). The probe runs only where a rate can jump inside a piece (a PWL
  diode, a Newton device or stateful history, a `b_extra_fn`, a pulse,
  PWM or current-waveform source). A pulse source's ramp corners (rise and
  fall start and end, a non-zero rise or fall time) are events of the split
  (not time events: the state is continuous there), so no piece integrates
  across one: a 24 V ramp into a diode-only 1 mF capacitor (τ = dt/1000,
  tr = 0.1·dt) books its conduction energy within 2.4e-5 (was −74 %; −91 %
  with the edge off the grid, its samples 0.08 V off); the ramp's own
  piece is sub-stepped from the probe's reading of its fast mode (within
  0.26 % over τ = dt/1000 … dt/30, tr = 0.01 … 0.3·dt).
  `python/tests/test_restart_pulse_ramp_corners.py`. A current waveform's
  corners are not landed (only its jumps). In a circuit with a Newton law
  corners are landed only when its Newton devices are level-1 MOSFETs /
  IGBTs without a tail and every ramped pulse source drives their gates
  (directly or through resistors), at `max_dt_halvings` ≥ 6 (fewer pieces
  left up to 3.1 J of a 5 J cut booked nowhere): each piece inside such a ramp is
  sub-stepped at the cap (`2^max_dt_halvings` pieces; the gate creates the
  fast mode inside the ramp, so no probe reads its rate; counted in
  `counters["restart_gate_ramp_caps"]`) and the decay after the ramp's end
  is followed on the inductor's current. An IGBT or MOSFET cutting 100 A in
  1 mH (5 J) with a 1 ps or 100 ps gate fall then books no record and puts
  each device within 1e-3 of the 5 J of a tight variable-step run at
  `max_dt_halvings=8` (`set_device_losses` on the MOSFET / IGBT reads its
  ∫v·i). At the default cap (6) the residual is second order in the
  pieces: the IGBT's share off by 0.8–2.1 %, the MOSFET's by 6.4 % (100 ps),
  up to 1.2 % of the 5 J not conserved by the pieces; a mode faster than the pieces' probe window
  (the MOSFET's 1 ps fall at the default cap) is the cut-set record,
  caused by the device, as before. Only ramps inside the restart's steps
  are sub-stepped (a gate ramp longer than the restart window's three
  steps is integrated as before past them). A ramp spanning several steps gives each
  piece its share of the cap, `ceil(2^max_dt_halvings × piece / ramp)`, at least 8, and the
  full cap where a piece covers half the ramp or more (IGBT boost, 2 µs ramps at 100 ns: 8
  per piece, V_out 19.7505 V against 19.7511 V `trbdf2`; at least 2 read IGBT E_off / E_on
  +2.6 / +3.5 % at a ramp over 64 steps, +4.1 / +14 % for kappa 100).
  Pre-existing (3.1.0 the same), recorded 2026-12-18: an IGBT with a Shockley freewheel
  diode gets no ramp sub-stepping at all and reads E_off -6.8 % / E_on -12 % at a ramp over
  16 steps; the MOSFET boost per edge at a ramp over 4 steps reads -1.3 % / +1.6 %.
  Runs with a level-1 MOSFET, or an IGBT with `kappa` above 15, keep the full cap per piece:
  the channel turns over a narrow band of the sweep, and the share read E_off +3.4 % (MOSFET,
  ramp over 2 steps) to +18 % (64 steps), E_on +2.15 % (IGBT kappa 100, 8 steps) against
  `trbdf2` at `rtol` 1e-8; with the full cap within 0.8 % (MOSFET) and -1.0..-1.7 % E_on
  (IGBTs at ramps over <= 16 steps), measured with an energy window ending off the `pwl`
  grid: `pwl` stops at the last grid point <= t_end, which alone reads E_on -1.5 % (ramp
  starting mid-step) to -3.2 % (starting just before a grid point), so the residual is at
  least partly that window artifact (-0.6 % at dt/4, -0.09 % at dt/16).
  Cured 2026-12-18 (wave 35): a gate ramp starting on a step boundary with a long pulse
  period (1 s), or any grid-aligned periodic ramp past about 7e7 steps, read E_off up to 17x
  off on `pwl` (MOSFET; IGBT +17 %): the pulse's snap band exceeded the restart window.
  The pieces cost Newton solves: on the
  Level-1 MOSFET chopper (`mos_l1` in
  `openspec/changes/update-linear-time-assembly/probes/golden_baseline.py`, dt = 1e-7,
  5e-4 s) its 400 restart steps take about 35 solves each against one for an ordinary
  step: 19,003 solves and 33 ms against 5,000 and 5 ms with `discontinuity_restart=False`
  (2026-12-11). Each such step is cut into about 17 pieces, each of two Newton
  stages. Where that cost matters more than the ramp's booking, `discontinuity_restart=False` or a lower
  `max_dt_halvings` (below 6 the ramp is not sub-stepped) removes it. Every other Newton law
  (saturable inductors, nonlinear capacitors, Lauritzen diodes, an IGBT
  tail, machines, external devices) keeps the corners unlanded: the ramp's
  own piece and the decay after its end are not sub-stepped there (the
  rules that do it read linear diode-only capacitors); a ramp through a
  diode into a nonlinear capacitor, or into a capacitor with a saturable
  inductor at its node, would lose its conduction energy (−100 % at
  τ = dt/1000). Without corners the ramp stays a jump: a cut set's record
  holds its energy, and a ramp into such a diode-capacitor books the ideal
  edge's energy as a `capacitor_loop` record (50–76× the true conduction
  energy at τ = dt/1000, tr = 0.1·dt; ½CV² for a linear C), its sample at a
  ramp end on the grid 3.4–5.2 V off (τ = dt/30, tr = 0.1·dt). With the
  rule off these circuits are worse: an IGBT or MOSFET cutting 100 A in 1 mH
  (5 J, 1 ps or 100 ps gate fall, dt = 1 ns) is not resolved: the inductor
  current is reflected from −100 A to +99.6 A through the free-wheeling (body)
  diode, so 4.96 J stays in the inductor, the devices book 0.033 J, no record is
  made and v(sw) reads 2e8 V on one sample. The rule with
  `enable_substep_state_correction=False` books 4.97 J of the 5 J nowhere when a
  1 ps gate fall lies inside a restart step (gate edge at 1.5 ns: 0.478 A left in
  the inductor, no record, `test_release_findings_c2.py`; with the edge at
  1.02 ns it records the whole 5 J as a cut). With the rule off the diode-capacitor charges to 45–62 V from 24 V (samples
  21–38 V off to the end of the run); the diode's conduction energy is off
  with either setting (DECISIONS of `add-discontinuity-restart-rule`,
  `python/tests/test_restart_newton_gate_ramp.py`).
  At a located turn-off under the rule, a diode left at a tie (|v_D| at
  the 1e-14 V level) can still add or remove one restart cut. On the
  single-phase bridge both outcomes agree to 2.3e-11 V (`n_restart_cuts`
  4 or 5).
* **Exact engine output rule** (`engine='exact', output_rtol=...`): what
  it bounds is each STORED COLUMN's line between two samples — the states
  and the recovered node voltages and branch currents alike — within
  `max(output_rtol · range, atol, floor)`, `range` the column's range over
  the run so far (at least 1e-3 of its peak). Not bounded: a quantity computed nonlinearly from columns (a
  power `v·i` or `g·v²` read as the line through its end values: a boost
  switch's on-time is one stored line, and that line overstated its
  `g·v²` integral by 0.22 % at 1e-5 (measured 2026-12-29, the default rule reads that
  integral within 2.1e-9, but at `output_rtol=0` an expression probe `v(k)*i(L)` on a 5 MHz RLC
  still reads +580 %); the thermal summary now integrates the
  product exactly, its `T_j_avg / (R_th · P_cond_avg)` within 1.1e-4 of
  the fixed engine's). The bound is relative to the column's whole range:
  a 20 mV conduction drop on a node that swings 24 V is held to 2.4e-4 V
  at 1e-5, a three-phase line current swinging ±10 A to 2e-4 A. The
  first line after an event obeys it (1.5e-5 of the bound on `cl_buck_pi`
  at 1e-5, 3.5e-4 at 1e-6). Closed-loop units sit at the promise:
  `cl_buck_pi` reads 1.08 raw / 0.999 on the reference's chord at 1e-5;
  at 1e-6 it reads 2.93 raw / 1.25 on the chord, which the referee cannot
  resolve (`inside_band`; `buck_dcm` 1.14 / 1.000), not a pass.
* **Sensitivities** are refused by name at a recorded cut-set jump (a
  DCM buck on `pwl` with splitting that returned a number before).
* **Exact engine**: twelve paralleled three-phase bridges
  (`_paralleled_bank(12)` of `python/tests/test_mode_lcp.py`) run 2 ms with
  either diode form. The phase-shifted full bridge runs with capacitances
  across its devices (the soft-switching reference `psfb_full_bridge_zvs`,
  200 pF across each switch, over its 30 µs;
  `examples/phase_shift_full_bridge.yaml` with 300 pF across each switch and
  100 pF across each rectifier diode, 2 ms, 24.072 V) and in ideal form
  (branch form, `R_on = 0`) without them (2 ms, 24.071 V). Ideal form WITH
  those capacitances is refused: `DiodeModeInconsistentError` (rectifier D1
  ON at a negative current) at 0.87 ms with the default mode selection,
  0.17 ms with `mode_selection='auto'` or `'lcp'` (the same at `rtol` 1e-6
  and 1e-9). The `V_th` band the error message advises does not help on this
  circuit; the conductance form, or `pwl` / `trbdf2`, does (see the row on an
  ideal diode bridge with capacitors below).

## On `engine="exact"`: recorder window extrema next to an attosecond parasitic

An in-loop `Recorder` window's min / max is the extremum of each exact step's solution. A mode
with a parasitic time constant of 1e-18 s or less (a 1 uOhm resistor with a 1 fF capacitor
across an inductor) still reads the step ends without a warning (review case: 0.106 A for a
2.095 A swing); 1e-15 s reads right. Read `res.i()` / `res.v()` at the default output rule there.

## On default options: probe-sized rows on the variable-step engine

In a circuit with no branch-form device, `engine='trbdf2'` (and `auto`
without `dt` when nothing routes it to `pwl`) stores probe-sized rows: right
after an edge the stored row is a step of 1e-12 s or less, where an
inductor's 2L/h row can be taken as a node's pivot and that node's KCL then
holds only to about `eps·(2L/h)·|i_L|`. Since [Unreleased] the solves that
give most of these rows (the post-edge sample and the event landings, both
short trapezoidal steps) are refined by default, so their KCL holds as on the
ordinary rows. The price is a few percent per accepted step where most edges are refined
(the three-phase VSI golden +10 %, the golden buck +3.6 %, with the diode right limit at the
instant; CHANGELOG [Unreleased]). Worst node KCL on the stored probe-sized rows, before -> after
(nodes joined only by R, L, diode, switch; ordinary rows in brackets):

| circuit | before | after |
|---|---|---|
| 20 mH, 2.5 A diode bridge (`test_result_i_all_kinds.py`) | 3.1e-5 A | 9.1e-16 A (8.5e-10 A) |
| `chopper_with_rc_snubber` | 5.9e-7 A | 2.2e-16 A (2.1e-12 A) |
| `ll04_rlc_underdamped` | 5.0e-7 A | 1.2e-15 A (1.6e-12 A) |
| `full_bridge_dc` | 1.2e-8 A | 6.7e-16 A (3.7e-14 A) |
| `pwm_voltage_rl_filter` | 7.7e-10 A | 6.9e-18 A (9.8e-16 A) |
| `ll09_half_bridge_inverter_leg` | 1.4e-11 A | 4.2e-14 A (2.9e-14 A) |
| the three-phase VSI golden (`vsi_trbdf2`), 24 A | 4.2e-5 A | 1.2e-7 A (4.0e-10 A) |

`ll10_full_bridge_inverter_lc` has no node the table can read: during its
dead time the legs' common mode is held only by 2e-6 S and flies to
±36.7 kV, and on its post-edge rows the loss showed as a common-mode error
of up to 67 V on both legs (the leg-to-leg voltage was right); against the
exact engine its worst error went 6.7e-5 -> 7.6e-6.

What is left: the two TR-BDF2 stage solves of a step that is itself
probe-sized, and the backward-Euler post-event row of the restart check, are
not refined by default. The stage solves' loss is smaller (backward error at
most 3.4e-9 of the currents a node sums, over 108 benchmark circuits; the
backward-Euler ones at most 2.8e-9), but on the VSI golden it is the 1.2e-7 A
above. `TrBdf2Options::refine_probe_solves` (low-level
`run_transient_trbdf2(..., refine_probe_solves=True)`) refines those too
(above 1e-9); it stays off by default because on the circuits whose steps are
nearly all probe-sized (`synchronous_flyback`, `flyback_converter`,
`forward_converter`, `ll09_half_bridge_inverter_leg`,
`half_bridge_transformer_dc`) checking every stage solve costs +16 to +21 %.
The exception (since wave 21): under a switch state that leaves a node group held to
ground only by inductors and OFF leaks below 1e-7 S (a VSI star, a switch node with
1e-9 S leaks), every probe-sized solve is refined to 64 eps, up to 4 steps.
Newton runs are not touched (their own iteration corrects the node rows; a
run whose Newton tolerance is the limit, `ll13_active_clamp_forward`, reads
2.8e-5 A of 132 A on those rows with or without this change).

Two exact-engine cells moved the wrong way when the history after a repaired
row stopped carrying the old error: `ll07_boost_vcswitch` with
`integrator='esdirk43'` 4.45e-6 -> 4.76e-6 and `synchronous_flyback`
1.106e-5 -> 1.108e-5. In both the change is ten times smaller than the
engine's own distance to the exact solution (`ll07`: I(L1) 1.8e-7 A below
it before, 2.0e-7 A after, a shift of 1.8e-8 A); `ll10` and the other cells
improved or did not move. Numbers: CHANGELOG [Unreleased].

## On default options: the interpolation test's step floor on `trbdf2`

The stage-point interpolation test (`interp_tol`, [solvers](solvers.md))
does not act on steps at or below `min(1e-4·h_max, 1e-2·r)`. `h_max`
follows the period (period/20), so at long periods that floor is tens of
nanoseconds, longer than a gate's commutation. `r` lowers it, but only for
the ramps it sees: the rise and fall times of a pulse source, and the
RC of a Level-1 MOSFET's or IGBT's gate (the linear capacitance on the gate
node over the resistor conductance on it). A ramp that comes from elsewhere
leaves the test silent at long periods: a PWM voltage source or a PWL source
(no ramp parameter), a nonlinear gate capacitance, a power MOSFET's internal
capacitances, or a gate driven by a controlled source. Measured 2026-12-11 on
a 48 V Level-1 buck at a 10 ms period with an ideal-edged gate source into
5 Ω and 1 nF: turn-off +7.09 % against a `pwl` reference before the gate
RC was read, −1.12 % now; the same buck with its 1 nF modelled any other
way reads the +7.09 %. A period-independent floor was measured too (5e-11 s
to 5e-10 s, on every circuit). Caps of 2e-10 s and below resolved the edge
but added rows on `boost_pfc_open_loop` (+275 to +547 of 51822) and
ll12 / ll14 / ll16. A cap of 5e-10 s left the test silent. **Workaround:**
give the gate source an explicit rise and fall time (a pulse source's
`t_rise` / `t_fall`), or pass an `h_max` that puts `1e-4·h_max` under the
gate's ramp, or run `engine='pwl'` with a `dt` below the ramp.

## On default options: nonlinear output capacitance on the variable-step engine

A MOSFET with a nonlinear output capacitance on `engine='trbdf2'` (and on
`auto` without `dt`, which lands there): in 2.1.0 the conduction energy after
a gate edge read +3.91 % against its closed form (a Coss buck). Since
[Unreleased] it reads +0.057 % at the defaults (+0.007 % at rtol 1e-8): the
step after the edge starts from the consistent post-edge point. For a tighter
number, lower `rtol` or pass `dt` (fixed step). That reference is a trapezoid
over the run's own rows, so it is coarser on a sparser grid: with
`integrator='esdirk43'` (2484 rows against 7591) it reads +0.14 %, but
against the converged energy (both integrators at rtol 1e-8 agree within
1.3e-6) the in-kernel number is +0.018 % with `esdirk43` and +0.041 % with
TR-BDF2 (re-measured 2026-12-03). The same row sparsity makes waveforms and
trapezoid KPIs read from an `esdirk43` run coarser than TR-BDF2's at the same
`rtol` (switching energy of the LLC benchmark: +3.2 % against +0.2 %).

## On `trbdf2`: a junction temperature at the step ceiling

A loss port's conduction heat reaches the thermal network as each step's mean power, a
constant over the step. That costs T_j an error of order h² that the error estimate does not
see (the source is constant over the step), so `rtol` does not reduce it; the step ceiling
`dt` does. Measured on the RL chopper of `test_device_losses_variable_step.py` (5 Ω ‖ 100 µF,
1 ms) against `engine='dsed'`: `integrator='esdirk43'` stays on its ceiling (span / 1000,
1015 steps) at rtol 1e-8, 1e-9 and 1e-10 and reads T_j 3.4e-5 K low on each; with `dt` 5e-7 /
2.5e-7 / 1.25e-7 s: 1.2e-5 / 2.9e-6 / 7.2e-7 K. The default integrator reads 2.6e-5 K low at
its defaults, and at rtol 1e-8 its electrical error estimate shortens the steps (3304) and T_j
reads within 2.6e-7 K. So a resumed run on `esdirk43` (another step grid) agrees with the
uninterrupted one only to that size: 3.4e-5 to 5.9e-5 K, against 3.4e-6 K on the default
integrator. Also on `esdirk43`: an edge's stored sample is not always the row the junction's
impulse is added to, so the stored T_j peak of a two-stage Foster network read 31.3612 K
against `dsed`'s 31.4885 (the default integrator: 31.4885). Workaround: set `dt` (the step
ceiling) to about 1 % of the thermal network's shortest time constant, or use `engine='dsed'`.
`update-3.0-follow-ups` 13.23.

## On `integrator='esdirk43'`: switching energies at a capacitance-free switch node

The stage-point interpolation test (`interp_tol`, 3.2) that resolves a commutation at a switch
node with no capacitance (a Level-1 MOSFET or IGBT, or a PWL switch, with no Cds / Cgd /
snubber there) runs on every TR-BDF2 step. On `integrator='esdirk43'` it runs (on its c = 1/2
stage) only inside a pulse source's rise / fall ramp and after a gate edge whose probe excited
a fast mode. On the IGBT half-bridge leg of `python/tests/test_trbdf2_commutation_resolution.py`
(100 ns gate ramps) the worst Q1 edge reads +0.19 %, the whole run +0.02 % (before the ramp
rule: +544.5 % / +26.8 %). A commutation driven by anything other than a pulse source's ramp
(a PWM source's ideal edge into a gate RC, a controller output) can still be crossed in one
ESDIRK43 step at such a node: use the default integrator for switching energies there, or cap
the step with `dt`. `update-3.0-follow-ups` 13.20.

## On default options: light-load diode-bridge recharges on `trbdf2`

Cured on a bridge whose source has one side grounded: measured 2026-12-29, the 20-100 ms
ripple equals `dsed`'s (3.2784 / 0.9854 / 9.815 mV at 1 mF / 3e5, 1 mF / 1e6, 10 mF / 1e4).
Still open, with no warning, on a bridge whose source floats with one side tied to ground
through 1 MOhm (V_f 0.7 V, 100 V, 50 Hz): `trbdf2` and `esdirk43` miss recharges and read the
ripple 13.14 / 6.91 / 29.65 mV against `dsed`'s 3.28 / 0.985 / 9.81 mV, the mean up to 3.9 mV
low (the same on 3.1.0). Workaround: ground one side of the source, or use `engine='pwl'` with
`dt`, or `engine='dsed'`.

Cured in [Unreleased] down to about 1 mV of droop. A V_f = 0.7 V bridge onto C at light
load turns on for a short window at each source peak, its overdrive the capacitor's droop
per half-cycle (about 1/(R·C) V at 100 V, 50 Hz). At 1 mF / R 3e5 and 1e6 and at 10 mF /
R 5e3 and 1e4 both integrators take every recharge (61 round-off draws), and on the
default integrator with any step cap `dt` from 100 us to 0.1 us (1 mF, R 1e4 / 1e5 / 1e6).
Open on the default integrator: the diode charge and loss read by `res.integral`, `device_loss_summary`
and the in-loop `Recorder` (window 20..100 ms) miss the charge the capacitor received,
because a recharge spans a few TR-BDF2 steps longer than the pair's R·C and the stored
rows are not the current the step integrated (rows 0 and 0.055 A where the stage carried
0.11 A): charge against `dsed` -0.59 / -1.76 / -6.3 % at 1 mF, R 1e5 / 3e5 / 1e6, -3.8 %
at 10 mF / 1e4, loss within 0.6 % of the charge's error. esdirk43 stores its stage
quadrature and reads them within 2e-4. (Storing TR-BDF2's quadrature mean on such steps
cured this to -0.25 / -0.40 / -0.50 % and -0.005 %, but no predicate tried kept ordinary
converters' readings in place: a capacitor-and-source loop test missed rectifiers with a
source resistance, and joining resistors admitted loops through 10 kOhm paths and moved
`three_phase_diode_rectifier` readings away from `dsed`; reverted, 2026-12-28. A second
try stored the mean only where an ON diode's quadrature missed its chord by 1e-3 of its
current: -0.020 / -0.058 / +0.002 % and -0.005 %, but it was not landed either, because it
breaks Kirchhoff's current law between series devices — a bridge with one unequal diode read
D1 6.700e-5 C against its series partner D4 5.929e-5 C (`dsed` 5.928e-5), a three-phase
bridge with `dt` = 1 us read +18 % on one diode, the active-clamp forward's S_clamp average
3.9 % off — and the readers then disagree (loss summary against `res.avg` +1.0 %).)
v_C between recharges against `dsed` (default integrator / esdirk43): 1 mF at 3e5
0.4 / 14 uV, at 1e6 2.1 / 11 uV; 10 mF at 1e4 115 / 23 uV, at 5e3 101 / 20 uV (at most
1.2 % of a droop). Remaining, measured 2026-12-27 (100 V, 50 Hz unless marked, against
`engine='dsed'`; charge and loss over 20..100 ms):

| case | default integrator | esdirk43 |
|---|---|---|
| 1 mF, R 1e7 (0.1 mV droop) | every third recharge missed, v_C up to 108 uV (one droop) low | 1 recharge of 9 taken, v_C up to 0.62 mV low |
| 3 mF, R 1e6 | charge -48.9 %, loss -44 % (rows; v_C 87 uV low in the first 40 ms) | alternate recharges missed: ripple +93 %, charge -1.8 % |
| 3 mF, R 3e6, 60 Hz | charge -95 %, loss -75 % (rows) | recharges missed: ripple +132 %, charge -35 %, loss -27 % |
| half-wave, 10 mF, R 1e6 | charge -43 %, loss -40 %, ripple -13 % | charge -0.3 % |
| bridge 20 kHz, 100 uF, R 1e5 | charge -99.9 %, ripple +126 % | charge +0.8 %, ripple +190 % |

On esdirk43 the charge read from the run closes the capacitor's balance in every row:
what is wrong there is the trajectory, not the reading. On esdirk43 a missed recharge is a
turn-on that carries no charge: at 3 mF / 3e6 / 60 Hz the pair turned on at 20.8267 ms
(sum +8e-9 V) and off 13.3 us later at the source's mirror point with v_C unchanged (not
diagnosed further). A window is retaken only when the step's parabola also fits the step
before it, so a window right after a much shorter step can still be missed (no counter for
that). Runs where a window is retaken take more steps (3 .. 55 %) and more wall time
(+3 .. +62 % on the cured cases, review 2026-12-27g); ordinary converters keep their step
counts. Not changed by this cure (same on both builds): a DCM boost with 50 pF across its
diode takes 80 turn-ons where `dsed` takes 3268. Workarounds: `engine='pwl'` with `dt` =
1e-6 or `engine='dsed'`. Tests: `python/tests/test_trbdf2_bridge_light_load.py`.

## Megavolt rows at a snubberless inductive turn-off are the netlist's own spike

When a switch opens in series with an inductance and nothing else can carry its current
(a transformer's leakage with no clamp or snubber, a dead time with no body diode), the
current flows through the OFF conductance: v = I / g_off, for tau = L / R_off. On the
flyback family that is about 3.6e6 V for 10 ps; on `ll13_active_clamp_forward` about
3.5e8 V for 0.2 ps. `trbdf2` resolves this decay and its rows meet the winding law at
every step. `pwl` and `dsed` replace it with an instantaneous jump and book its energy apart
(`E_impulse_total`, `P_impulse_avg`), so their peaks and their `P_avg` leave it out.
Since [Unreleased] the jump's volt-seconds are part of `res.avg` / `res.integral` of a node
voltage (each cut record carries them per node, `ReinitRecord.area_nodes` / `areas`); before,
those readings left them out (the 19.45 V and 27.99 V below). Since [Unreleased] a `Recorder`
window / period `integral` and `avg` of `v()` take them too (in-loop and stored pass, every engine;
an LLC's switch node read 50.5999 V for `res.avg`'s 50.1293 V). `Signal.avg`, a recorder's rms /
min / max read the regular part only. One rule decides which other probes take the volt-seconds
(since [Unreleased], `res.avg` / `res.integral` and both recorder feeds alike): a probe takes them
only through a `v()` it is affine in with constant coefficients (`2*v(a)-v(r)`, `v(a,r)`). Any
other probe of such a node (`v(a)*v(r)`, `v(sw)*i(L)`, `abs(v(a))`, `min(v(a),1e9)`,
`v(a)+1e-9*v(a)*v(r)`) reads its regular part and a `RuntimeWarning` names it once per result:
the impulse has no value there. Referee (the LLC's cut made finite by a resistor Rp from the
switch node to ground, exact engine, window 72..95 us): `v(a)` converges to the record's
50.12925 V (50.09207, 50.12553, 50.12888 V for Rp 1e4 / 1e5 / 1e6), while `v(a)*v(r)` grows with
Rp (5461.7, 6743.1, 19552.4: two nodes jump at the same instant) and `abs(v(a))` (53.544) or
`v(a)*i(Lr)` (144.54) converge to values the record cannot give; `min(v(a),1e9)` caps every
positive spike. Before, three silent treatments: `1e-12*v(a)*v(r)` added a random point's slope
times the areas, `v(a)+1e-9*v(a)*v(r)` dropped them, `min(v(a),1e9)` took them. Read the node on
its own (or an affine expression of nodes), or the regular part knowingly. A coefficient held by a
source (`v(a)*v(dcp)`, v(dcp) a DC source) is not recognised for a voltage (it is for a device
current's charge): it warns too.
On plain `trbdf2` (not `esdirk43`) the in-loop window of such a node starts each gate edge's
first step from the edge's settled right limit, while the engine's own flux and `res.avg` follow
the pre-edge row: on a flyback with no clamp (80 kHz, window 50..150 us) the in-loop `v(d)`
reads 25.440 V for `res.avg`'s 24.002 V and the primary's flux balance 24.000 V (rtol 1e-9:
24.573 V); an LLC's switch node 50.043 V for 50.130 V (measured 2027-01-01). On a buck without a
spike the right limit is the better one (21.722739 V, flux 21.722727, `res.avg` 21.722431), so
no rule is switched yet. Read such a node with `res.avg` or `integrator='esdirk43'` (24.000001 V).
On `engine='exact'` the rms of a sum of readings (`v(a,r)`) over a window whose bound falls inside
a stored interval interpolates that interval's piece (the sum's `avg` / `integral` are exact).
Compare the integral readings, not the peaks (measured 2026-12-12, the `dsed` / `pwl` avg
v(sw) re-measured 2026-12-16; oracles: avg v(sw) = vin − Δλ₁/T, switch loss from the energy
balance):

| circuit | avg v(sw): oracle / `trbdf2` / `dsed` | switch loss: oracle / `trbdf2` / `dsed` P_avg + impulse |
|---|---|---|
| `synchronous_flyback` | 23.93 / 23.93 / 23.93 V (22.09 before) | 4.04–4.10 / 4.09 / 0.022 + 4.07 W |
| `flyback_converter` | 24.00 / 24.00 / 24.00 V (19.45 before) | 25.0 / 24.9 / 1.43 + 23.6 W |
| `forward_converter` | 24.00 / 24.00 / 24.0006 V (22.72 before) | 6.5–7.0 / 7.04 / switch split not re-measured (below) |
| `ll13_active_clamp_forward` | v(drain) 45.46 / 45.48 / (`pwl` 0.1 ns) 45.46 V (27.99 before) | both switches 703.0 / 670.8 W / – |

`forward_converter` on `dsed` records all 100 of its turn-off jumps since 2026-12-16 (it
kept 1: the 3.15 A leakage collapse fell under the record threshold, 1e-3 of vs·g_on): its
total booked loss reads 17.1901 W against the energy balance's 17.1900 W (13.63 W before)
and avg v(sw) 24.0006 V against the flux oracle's 24.0000 V.

`integrator='esdirk43'` on `flyback_converter` reads 24.000 V, its switch 24.91 W against the
default integrator's 24.93 W (measured 2026-12-29; it read 24.07 V and 25.06 W, and 184.85 V
and 2015 W before its steps took the stage test after a gate edge whose first probe moves
the states). ll13's switches stay 4.6 % (`esdirk43` 4.9 %) below the energy balance: the
backward-Euler step after each edge (0.15–0.3 tau) dissipates 1/2 L di^2 of its own; over
61 ulp draws of its resistors and capacitors 0.944 to 0.991 of it (measured 2026-12-16). To
read a realistic peak, add the clamp or snubber the hardware has.

## On default options: a phase current crossing zero inside a dead band on `trbdf2`

In a voltage-source inverter with an R-L load in star, the star and load-side nodes
are held to the rest of the circuit only by the inductors' h/(2L). At a probe-sized
step (h of 1e-15 to 1e-12 s, right after an edge or a diode turn-off) a KCL residual r
left by the linear solve becomes a common-mode error r·2L/(3h): `trbdf2` stored those
nodes tens of kilovolts off (1e4 .. 1.9e5 V, 53 to 30 233 rows per 0.06 s run on the VSI
of `python/tests/test_spwm_triangle_carrier.py`; `dsed` 557 V). Since 2026-12-17 every
probe-sized solve is refined to a backward error of 64 eps, and the nominal runs read
555.2 V (sawtooth) / 557.1 V (triangle) with the star within 1.02 V of the pole mean.

Still open: 2 of 61 round-off draws (`FUZZ_SEED` 34, 44) store 2 rows off, up to
1.2e6 V, at a 6.9e-14 s step after a gate edge. There h/(2L) = 7e-12 S is below eps
of the legs' conductances, the refinement step does not lower the backward error, and
the solve cannot fix the star's common mode. The phase currents and loss averages are
unaffected. Workarounds: `integrator='esdirk43'`, `engine='dsed'`, or `engine='pwl'`
with a `dt`.

## On default options: the exact engine on large linear circuits

`engine='dsed'` builds a dense propagator for each mode. Its default output
rule then bounds every stored sample against every mode. The build grows as
the cube of the state count, the rule's cost per sample as its square. On the 500-section RC ladder
(`ladder500_rc`, 20 µs, re-measured 2026-12-10) the run takes 26–29 s, against
0.03 s on `engine='pwl'` at `dt` = 10 ns. Both runs agree on the mid-ladder
voltage to 3e-9 V.

| sections | 100 | 200 | 300 | 400 | 500 |
|---|---|---|---|---|---|
| `dsed` wall time | 0.3 s | 2 s | 9 s | 17 s | 26–29 s |

At n = 500, the mode build takes about 10 s, half of it a Jacobi SVD for the
eigenbasis's condition number. The output rule takes about 16 s for 1856
samples. Workaround: use `engine='pwl'` or `'trbdf2'` for linear networks with
hundreds of states. With `output_rtol=0`, `dsed` stores only its steps (3 rows
here) in about 10 s. The perf-counter cell `ladder500_rc / dsed` stays skipped
(a strict xfail in `test_benchmark_harness.py`).

## Non-default configurations: `enable_newton_lm=True`

Requested Levenberg-Marquardt is not a more robust default on these circuits (measured
2026-12-12 on the 113 benchmark references, default tolerances):

* `engine='pwl'`: `ll12_pfc_boost_continuous` reads one row more than 1 % of range off: at
  3769.25 µs it reads 329.3 V where the run without LM reads 13.7 V (it was 500 of 20001 rows
  before). `ll08_buck_mosfet` now agrees with the run without LM to 3.5e-10 of range.
* `engine='trbdf2'`: only `ll11` aborts ("Newton failed ... with h already at h_min"), as it
  does without LM; the other 7 references that used to abort now finish.

Measured 2026-12-29.

Workaround: leave `enable_newton_lm` off (the default); the plain solve promotes LM by itself
where it is needed. `update-3.0-follow-ups` 13.28.

## Non-default configurations: open marks

Each row is a strict expected failure in the test suite on a configuration a keyword reaches but
the defaults do not: the restart rule off (`discontinuity_restart=False`), or the rule on with the
event split off (`enable_substep_state_correction=False`). Decided 2026-12-10
(`update-3.0-follow-ups` 9.10): documented, not fixed. Every number was re-measured on
2026-12-10 unless it says otherwise. The workaround for every row: keep the defaults (the
restart rule and the event split on).

| Configuration and finding | Measured | Pinned by |
|---|---|---|
| Restart rule off (F-4-5): a switch closing across its charged C_oss dissipates the discharge energy in the step and books it nowhere. | `dt` = 1e-7: 2.92e-5 J booked against 4.17e-5 J. | `test_release_findings_de.py::test_coss_turn_on_energy_on_the_fixed_engine` |
| Restart rule on, split off (F-SB-2): a `switch_fn` edge inside a step goes to the nearer grid point. | `vcswitch_resistor`: the edge lands −0.005 h from its instant. | `test_restart_scoreboard_findings.py::test_a_scheduled_switch_edge_is_placed_at_the_edge[restart-alone]` |
| Restart rule on, split off (release group C2, task 3): a gate jump or a continuous 1 ps gate fall inside a restart step is not recorded. | Gate jump at 5.6 and 5.95 ns: no record. Continuous fall: `i_L` reads +0.478 A against 0; 4.97 J of 5 J booked nowhere (as recorded in `update-3.0-follow-ups` 9.10, not re-measured). | `test_release_findings_c2.py` (three cells) |
| Restart rule off (guide trap 9): first order after the start. | RL and RC from an initial state or driven from rest: observed order 0.9990 / 0.9995 / 0.9998 between successive halvings of `dt` (the error halves per halving: first order); RL from `i0`: relative error 2.0e-3 → 2.5e-4 over three halvings (four runs). Re-run 2026-12-10. See also the row "With `discontinuity_restart=False` ..." under [Engines](#engines). | `test_first_step_order.py::test_the_fixed_engine_is_second_order_from_every_start` (four cells) |
| Restart rule off (trap 9): hard turn-on energy of the soft-switching cells. | Case A 2.57e-6 J against 6.283e-5 J; case B 9.08e-8 J against 1.688e-6 J. | `test_soft_switching_validation.py::test_hard_turn_on_energy_is_booked[pwl-*]` |
| Restart rule off (trap 9): the full-ZVS low side's clamp diode rings step by step. | The switch node reads −0.686 V just before the gate, above the diode clamp (below −0.7 V). | `test_soft_switching_validation.py::test_full_zvs_low_side_turns_on_at_its_diode_clamp[pwl]` |
| Restart rule off (trap 9): LLC and PSFB dead-time commutation against the exact truth. | LLC: `i_Lr` at the 3.7 µs turn-off is off by more than 2.5e-4 A. PSFB: `i_Llk` at the 4.92 µs turn-off is off by more than 5e-3 A; the mean of I(Lo) over 20–30 µs is off by more than 1e-3 relative; S4 reads ZVS on 2 of 3 turn-ons. | `test_soft_switching_validation.py` (`LLC_KNOWN`, `PSFB_KNOWN` cells on `pwl`) |
| Restart rule off (trap 9): ZVS and switching-energy KPIs of the soft-switching references (`pwl_plain`). | LLC `S_hi` energy 9.250e-11 J against 7.022e-11 J (+32 %); PSFB `S1` 6.623e-10 J against 5.702e-10 J (+16 %); the ZVS / turn-on-voltage cells of the LLC, PSFB and hard-switched buck fail as their reasons state. | `test_soft_switching_kpi.py` (five `pwl_plain` cells) |

## Non-default configurations: `integrator='esdirk43'`

Measured 2026-12-11 on the 3.1.0 build; the default integrator (TR-BDF2) has neither.

| Finding | Measured | Pinned by |
|---|---|---|
| The floating diode bridge does not finish. `simulate(engine='trbdf2', integrator='esdirk43')` refuses it part way with `SimulationAborted` (the controller is grinding); the default integrator finishes it. | 325 V 50 Hz through 0.5 Ω + 1 mH into four diodes, 470 µF ‖ 100 Ω floating on a 1 MΩ tie, `t_end` 40 ms, `rtol` 1e-7, `atol` 1e-10, all 4 rounding draws of the test: branch-form diodes abort at t = 16.037 ms (200,000 accepted steps advance 8.3e-8 s; about 2 s); conductance-form diodes at 16.267 ms (`max_steps` 1e7 exhausted; about 10 s, 0.5–1 GB). The default integrator: about 2960 rows in milliseconds. | `test_trbdf2_monotone_times.py::test_floating_bridge_times_increase_under_rounding_fuzz[esdirk43-*]` (xfail); `add-high-order-stiff-integrator/probes/esdirk43_floating_bridge_grind.py` |
| A diode turn-off can be landed later on long runs. A turn-off lands just past the zero of the diode current, by at most 1e-4 of the landing step (the engine's locating stop, on both integrators). esdirk43 lands some turn-offs at the end of a step near `t_end`/1000, so its time error grows with the run length; the default lands each after a step of a few ns. | Ideal DCM buck (`test_branch_form_trbdf2.py::_ideal_dcm_buck`), worst time error over the run: 3 / 20 / 100 periods: esdirk43 4.5e-14 / 1.4e-12 / 4.9e-11 s (i_L −4.1e-9 / −1.3e-7 / −4.4e-6 A at the landing); default 1.5e-13 / 1.8e-15 / 2.0e-15 s. | `add-high-order-stiff-integrator/probes/esdirk43_turnoff_landing_sweep.py` |

Workaround for both: keep the default integrator.

## Engine capability matrix

Which engine simulates which device kind. This table is the kernel's
(`pulsim.engine_capabilities()`); `test_engine_conformance.py` checks
that it equals this page and that every "yes" agrees with `engine='pwl'`
within 1 % of the observable's span and every "no" raises
`pulsim.UnsupportedError` naming the engine and the branch. `ac_sweep` is
the kernel AC sweep (`run_mna_sweep` with `freqs=`): a "yes" Newton kind is
linearised at the DC operating point from its device law
(`test_ac_linearize.py` checks each against its closed form and a
small-signal transient). `NonlinearDiode` is retired: `add_nonlinear_diode` refuses
unless called with `allow_non_passive=True`.

<!-- engine-capabilities:begin -->
| Kind | Class | pwl | trbdf2 | dsed | bdf1 | ac_sweep |
|---|---|---|---|---|---|---|
| Resistor | Linear | yes | yes | yes | yes | yes |
| VoltageSource | Source | yes | yes | yes | yes | yes |
| Switch | Switch | yes | yes | yes | yes | yes |
| Capacitor | Linear | yes | yes | yes | yes | yes |
| Inductor | Linear | yes | yes | yes | yes | yes |
| Diode | PwlDiode | yes | yes | yes | no | yes |
| NonlinearDiode | NewtonStatic | yes | yes | no | no | yes |
| CurrentSource | Source | yes | yes | yes | yes | yes |
| PWMVoltageSource | Source | yes | yes | yes | yes | yes |
| SineVoltageSource | Source | yes | yes | yes | yes | yes |
| PulseVoltageSource | Source | yes | yes | yes | yes | yes |
| MosfetLevel1 | NewtonStatic | yes | yes | no | no | yes |
| IgbtLevel1 | NewtonStatic | yes | yes | no | no | yes |
| VCVS | Linear | yes | yes | yes | yes | yes |
| SaturableInductor | NewtonStateful | yes | yes | no | no | yes |
| NonlinearCapacitor | NewtonStateful | yes | yes | no | no | yes |
| ShockleyDiode | NewtonStatic | yes | yes | no | no | yes |
| LauritzenDiode | NewtonStateful | yes | yes | no | no | yes |
| PmsmMna | NewtonStateful | yes | yes | no | no | yes |
| IdealTransformer | Linear | yes | yes | yes | yes | yes |
| VCCS | Linear | yes | yes | yes | yes | yes |
| CCCS | Linear | yes | yes | yes | yes | yes |
| CCVS | Linear | yes | yes | yes | yes | yes |
| Gyrator | Linear | yes | yes | yes | yes | yes |
| SineCurrentSource | Source | yes | yes | yes | yes | yes |
| PulseCurrentSource | Source | yes | yes | yes | yes | yes |
| PwlCurrentSource | Source | yes | yes | yes | yes | yes |
| InductionMachineMna | NewtonStateful | yes | yes | no | no | no |
| ExternalDevice | NewtonStateful | yes | yes | no | no | yes |
| ExcessLoss | NewtonStatic | yes | yes | no | no | yes |
| TransmissionLine | LinearDelay | yes | yes | no | no | yes |
<!-- engine-capabilities:end -->

## Option capability matrix

Which engine honours which `simulate()` keyword. This table is the
kernel's (`sim::kRunOptionTable`, `pulsim.option_capabilities()`);
`test_simulation_object.py` checks that it equals this page and that
every "refused" cell raises `pulsim.UnsupportedError` naming the engine
and the keyword (`feature`) when the keyword is set to a value that asks
for something (`None`, `False`, `store_every=1`, `max_dt_halvings=0`,
`mode_selection='legacy'`, `control_tick='label'` ask for nothing). No
engine accepts a keyword and ignores it. The defaults are
`sim::Defaults` (`core/include/pulsim/sim/defaults.hpp`).

<!-- option-capabilities:begin -->
| Keyword | pwl | trbdf2 | exact (dsed) | default |
|---|---|---|---|---|
| `engine` | yes | yes | yes | 'auto' |
| `rtol` | refused | yes | yes | 1e-5 (trbdf2), 1e-6 (exact) |
| `atol` | refused | yes | yes | 1e-8 (trbdf2), 1e-9 (exact) |
| `dt_init` | refused | yes | yes | kernel's choice (trbdf2), 1e-9 (exact) |
| `integrator` | refused | yes | yes | 'auto' (exact), TR-BDF2 (trbdf2) |
| `stiffness_threshold` | refused | refused | yes | 10.0 |
| `h_bdf2` | refused | refused | yes | 1e-6 |
| `t_start` | yes | yes | yes | 0.0 |
| `switch_fn` | yes | yes | yes | None |
| `b_extra_fn` | yes | yes | yes | None |
| `step_observer` | yes | yes | yes | None |
| `start_from_dc_op` | yes | refused | refused | False |
| `enable_nonlinear_refresh` | yes | yes | refused | None (stamp the Newton devices when there are any) |
| `max_newton_iterations` | yes | yes | refused | 50 |
| `max_event_iterations` | yes | yes | refused | 16 |
| `strict_event_iterations` | yes | refused | refused | False |
| `max_dt_halvings` | yes | refused | refused | 6 |
| `voltage_sanity_factor` | yes | yes | yes | 100 |
| `store_every` | yes | yes | refused | 1 |
| `auto_regularize` | yes | yes | yes | True |
| `tol_newton_dx` | yes | yes | refused | 1e-9 |
| `tol_newton_res` | yes | yes | refused | 1e-9 |
| `enable_newton_line_search` | yes | yes | refused | False |
| `enable_newton_lm` | yes | yes | refused | False |
| `newton_roundoff_budget` | yes | yes | refused | 130 |
| `enable_substep_state_correction` | yes | refused | refused | None (pwl: follows discontinuity_restart) |
| `discontinuity_restart` | yes | refused | refused | None (pwl: True; not under mmc_arms) |
| `split_snap` | yes | refused | refused | 1e-6 (2.1.0: 0.01) |
| `resolution_diagnostics` | yes | refused | refused | False |
| `on_impulse` | yes | yes | yes | 'record' |
| `inductor_freeze_di_max` | yes | refused | refused | None (off) |
| `inductor_abs_clamp` | yes | refused | refused | None (off) |
| `progress` | yes | yes | yes | False |
| `initial_state` | yes | yes | yes | None (the circuit's ICs) |
| `should_continue` | yes | yes | refused | None |
| `closed_loops` | yes | yes | yes | None |
| `live_stream` | yes | yes | refused | None |
| `mmc_arms` | yes | refused | refused | None |
| `on_cache` | yes | refused | refused | None |
| `controller_period` | yes | yes | yes | None |
| `resume_from` | yes | yes | yes | None |
| `solver` | yes | yes | yes | None |
| `sensitivities` | yes | yes | yes | None |
| `mode_selection` | yes | yes | yes | None ('legacy') |
| `allow_implicit_segments` | refused | refused | yes | None |
| `undriven` | yes | yes | yes | None ('refuse') |
| `recorders` | yes | yes | yes | None |
| `output_rtol` | refused | refused | yes | None (1e-5 without dt; 0 = off) |
| `dt_out` | refused | refused | yes | None (the steps are the rows) |
| `interp_tol` | refused | yes | refused | 1e-3 (0 = off) |
| `edge_limits` | refused | yes | refused | None (False) |
| `record_currents` | yes | yes | refused | None |
| `control_tick` | yes | yes | yes | 'state' |
| `device_path` | yes | yes | refused | None ('interface') |
| `t_end` | yes | yes | yes | required |
| `dt` | yes | yes | yes | None (pwl: required; trbdf2: kernel ceiling; exact: 1e-5) |
<!-- option-capabilities:end -->

`store_every` on trbdf2 decimates after the run (rows 0, n, 2n, ..., both rows of every mode change): peak memory is a full run's, the post-run missed-commutation warning reads the kept rows only, a failed run's partial result is not decimated, and the exact engine refuses it.

The charge laws `ChargeLaw.table` / `.vdmos_cgd` are the
NonlinearCapacitor row. `add_power_mosfet` is a composite of the
MosfetLevel1, Capacitor, NonlinearCapacitor, Resistor, Inductor and
Shockley / Lauritzen diode rows: it runs on `pwl` and `trbdf2` and is
refused on `dsed`, `bdf1` and the kernel AC sweep, naming the channel.
With `fq_device=True` (opt-in) it is ONE f/q device (channel, C_gd,
C_ds, body diode: the ExternalDevice row) plus the Resistor, Inductor
and Capacitor rows of R_d, R_g, L_s, C_gs: it runs on `pwl`, `trbdf2`,
the DC operating point and the kernel AC sweep, and is refused on `dsed`
and `bdf1`, naming the device.

The branch form of a switch or diode (`add_ideal_switch`,
`add_diode(form='branch')`, YAML `form: branch`; opt-in) has its own
column; "no" raises `UnsupportedError(feature='branch_form')`. A mode
whose ideal elements (`R_on = 0` or `g_off = 0`) make a state dependent
(an inductor cut-set, a capacitor loop) runs on `pwl` with
`discontinuity_restart=True` and on `trbdf2` (always: three SDIRK(2,2)
steps after the entry), and an impulsive entry is recorded in
`res.reinit_records` (`on_impulse='error'` refuses it with
`feature='impulse'`; on `dsed` a jump is recorded only above 1e-9 of the
circuit's current or voltage scale, so a tiny cut in a circuit with a
very large current scale is projected without a record; a conductance-form
switch that cuts an inductor current into its g_off, whose L·g_off transient the
exact engine's event projection settles at the event, writes the same `cut_set`
record with the energy the projection removed, when it moves a state by more than
1e-3 of its scale); on `pwl` without the rule, and on `trbdf2` with a
Coss, Lauritzen, IGBT-tail, PMSM or saturable-inductor history, it is
refused with `feature='dependent_states'`; a node bounded only by open ideal elements with
`g_off = 0` is refused with `feature='floating_node'` (on `dsed`, default mode selection, an island whose OFF diodes bound it from both sides runs at the centre of that interval; there its boundary diodes' predicates are min / max of smooth pair sums, so the locator's no-crossing certificate does not cover them (two crossings inside one scan interval rely on the scan alone), the output rule does not certify linear interpolation of the island's potential across an instant where the bounding diode changes (the stored samples are exact), and `periodic_steady_state` / `sensitivities=` refuse such a mode), a loop of closed
ideal elements and voltage sources with `feature='ideal_voltage_loop'`.

Two parallel ideal (`R_on = 0`) diodes that must share a freewheel current are decided
one-ON by the exact engine. Two gaps remain on the other engines. First, when a run
starts with an inductor current forced into such a pair, `pwl` and `trbdf2` record row 0
with both ON, each carrying half the current; from row 1 on, the modes agree with the
exact engine. Second, `trbdf2` releases one diode of the loop; when the loop
forward-biases the diode it released (the other path has an offset, even 1e-10 V), the
run is refused at that edge with `feature='ideal_voltage_loop'`, while the exact engine
runs it with that diode alone. A forward voltage difference under 1e-12·max(1, |x|) is
a tie: `trbdf2` keeps the released diode OFF, as `pwl` does.

<!-- branch-form-capabilities:begin -->
| Form | pwl | trbdf2 | dsed | bdf1 | ac_sweep |
|---|---|---|---|---|---|
| Switch | yes | yes | yes | no | yes |
| Diode | yes | yes | yes | no | yes |
<!-- branch-form-capabilities:end -->

The gated PWL devices are a form of the Diode row with their own column
(`add_igbt(reverse_blocking=True)` and `add_gto`: GateHeld;
`add_thyristor` and `add_triac`: Latching); "no" raises
`UnsupportedError(feature='gated_diode')`. Not modelled: turn-off time
`t_q` and commutation failure, dv/dt and break-over firing, a latching
current distinct from `I_H`, gate power, reverse recovery and switching
energies. `I_H > 0` chops an inductive current into `R_off` (a voltage
`I_H·R_off` without a snubber).

<!-- gated-capabilities:begin -->
| Form | pwl | trbdf2 | dsed | bdf1 | ac_sweep |
|---|---|---|---|---|---|
| GateHeld | yes | yes | no | no | yes |
| Latching | yes | yes | no | no | yes |
<!-- gated-capabilities:end -->

Circuit-level limits, also raised as `UnsupportedError` (with `feature`
set): coupled inductors (`add_transformer`, `add_inductor_coupling`) on
`dsed` and `bdf1`; PWL diodes with `integrator='bdf2'` on `dsed`;
capacitor loops (parallel capacitors) on `dsed`; C blocks, an every-step
`step_observer` (no `controller_period`), `device_path='interface'`,
`start_from_dc_op`, `store_every`,
`live_stream`, `max_dt_halvings`, `mmc_arms`, `on_cache`, the inductor
guards, `enable_substep_state_correction` and `discontinuity_restart` on
`dsed`; the fixed-step keywords (`discontinuity_restart` among them) on
`trbdf2`; a control-graph `Rate` with a `compute_delay` time
(`compute_delay`) on `trbdf2`; a `b_extra_fn.next_jump_after` declaration is read by `pwl`
only (a no-op on `trbdf2` / `dsed`, which control the step on their own
error estimate); `enable_nonlinear_refresh=False` with a smooth /
Shockley diode, MOSFET or IGBT on every transient engine;
`sensitivities=` on every engine but `dsed`, and on `dsed` a parameter
that is not an R, L, C, DC-source value or the duty of a single-switch
trailing-edge PWM (`sensitivity_parameter`; a dead-time pair's duty is
refused), a time-varying source, a Newton device, an opaque gate or
`b_extra_fn`, a mode without an exact propagator, an RK45 step, a
grazing diode event (`grazing_event`), and a KPI window edge on a moving
event where the signal jumps.

## Engines

| Limitation | Measured | Workaround |
|---|---|---|
| **The exact engine's reduction of a mode whose algebraic block G_aa is singular (a capacitor loop, an inductor cut-set) runs in plain double precision.** Full-rank modes are refined in double-double (`refine_schur_`); the singular branch (the SVD pseudo-inverse of the equilibrated G_aa) is not, and will not be in 3.x (decided 2026-12-10, `add-exact-propagator-strategy` 2.6). | Two 1.5 µF capacitors at 8 V and 0 V tied by a 0 V source, discharged through 1 kΩ for 1 ms (`test_exact_dependent_states.py`): 1.1e-13 V absolute (3.8e-14 relative) against 4 e^(−t/3 ms), the two voltages within 1.6e-14 V, the moved charge 6 µC to 8e-22 C (re-measured 2026-12-10). Not measured: a singular mode whose block mixes a 1e-6 S tie with 1e3 S conductances (the spread the full-rank refinement was built for; there it holds about 1e-7 relative). | Where a singular mode carries such a spread, compare against `pwl` with the split at a small `dt`. |
| **`trbdf2` on the active-clamp forward converter (`ll13_active_clamp_forward`): every switch turn-off edge costs tens of steps below 1e-11 s at the defaults, hundreds at `rtol=1e-8`.** The committed trapezoidal edge probe (dtp = 34 to 1.2e4 tau, amplification -0.89 to -0.9998) carries the parasitic mode (tau ~ 2e-13 s, L/R_off of the 1e7 Ohm OFF switches) past the edge almost undamped and with one sign flip; TR-BDF2 then resolves its decay without oscillation (one L/C entry dominates the estimate, its scale falls monotonically). The step starts where the mode's local error meets the tolerance and grows as amplitude^(-1/3) (1.8 fs to 25 fs over 1.4 ps at rtol 1e-8, estimate / tolerance 0.72 throughout), about 3·tau / h_0 steps. The estimate is the mode's real error: at h ~ 0.01 tau the stage-matrix filter is about 1, so it does not change the count. | Re-measured 2026-12-11, 50 us: 5 to 36 steps below 1e-11 s per turn-off edge at the default tolerances (373 in the run), 15 to 319 at rtol 1e-8 (2776 in the run); counted the same way, 3.1.0 took 6 to 39 (406) and 19 to 343 (2788). The three aborts at those nodes ("Newton failed ... at h_min" at rtol 1e-6 / 1.6 us, 1e-8 / 3 us and 1e-10 / 100 us) are fixed: Newton's round-off acceptance now takes an iterate whose step is at the rounding propagated to each unknown. All 18 measured runs (rtol 1e-6 / 1e-8 / 1e-10, 1.6 to 100 us) complete on macOS arm64. At `rtol=1e-8, atol=1e-12`, with `C_clamp`, `Cout` and `Rload` each moved by -8 to +8 steps of 2.2e-16, all 4913 draws run (3.1.0: 34 aborted at h_min at 1.5 us or 21.5 us after an edge probe that converged at 3.5e8 V; the round-off acceptance fixes in [Unreleased] carry the steps after it); over the 34 and 300 others the largest difference from the nominal run at smooth instants is 1.5e-6 of the signal's range (measured 2026-12-11, macOS arm64). At `rtol=1e-10, atol=1e-14` 120 of 120 draws run (3.1.0: 40 of the same 120 aborted), and against `engine='pwl'` at `dt` = 1 ns the nominal run reads v(drain) 6.9e-8 of range (3.1.0 1.0e-7), v(clamp_node) 3.9e-7 (6.1e-7), i(Lout) 7.3e-8 (4.9e-7) at smooth instants. Rows above 1e8 V on this circuit are not a defect: 40 A into `roff` = 1e7 Ω is the netlist's own ~0.2 ps L/R_off mode at 3e8 to 4e8 V (no drain capacitance in the model), and the engine now resolves it: each turn-off stores 9 to 20 rows on `V(drain)` only, within 2·tau (3.2e-13 s) of the edge and below that edge's closed-form t_e+ (= (I_Lleak − I_Lm − I_Lsec + g·v_clamp)/(2g), g = 1/`roff`; 25 ulp draws: peak/t_e+ ≤ 0.98, span ≤ 2.55e-13 s; `test_13_19_ll13_rows_above_1e8_are_the_fast_mode`). Stepping over it is what lost the switch energy (3.1.0: 168 W against 703 W balance). Read means with `res.avg`, not sample means. Counts of such rows (3.1.0 stored them too: over 25 ulp draws of `C_clamp` at the defaults, 13 of 25 on 3.1.0 and 18 of 25 now; with a 3 MV source beside it at `rtol=1e-6`, 8 of 25 on 3.1.0, largest 3.84e8 V, and 15 of 25 now, largest 3.57e8 V; with the gate PWM phase at 0 and `tol_newton_dx=1e-13`, 0 of 25 on 3.1.0 and 2 of 25 now, 4.2e8 V, measured 2026-12-11). | For fewer steps, use `engine='pwl'` with an explicit `dt`. |
| **`trbdf2` on a Shockley-diode flyback without a clamp: on a few value draws a solve at h_min is declined and the run aborts.** With 1e7 Ohm off-state switches and no clamp, the drain reaches 1.5 MV at turn-off; when the output diode turns off at h_min, the secondary nodes swing to about -1e6 V and stop at a round-off cycle (steps of 7e-6 to 1.5e-5 V). On these draws one step in the last 8 iterations falls far below the others (5.6e-8 V), and every window split reads that as contraction ("Roundoff acceptance declined ... contracting"). Three other mechanisms on these flybacks are fixed in [Unreleased]: a round-off cycle whose rare large step was read as growing, a turn-off taking more than 130 round-off accepts in a row, and a line search backtracking on rounding. | Measured 2026-12-10 (macOS arm64), every R and C moved by -8 to +8 steps of 2.2e-16 per draw: the flyback (k = 0.98, 48 V, 250 kHz, Is = 1e-12 A, n = 1.2) without a clamp: 2 of 100 draws abort at the defaults, 3 of 100 at `rtol=1e-8, atol=1e-12` (before [Unreleased]: 17 of 100 at the defaults; the nominal values run). With an RCD clamp: 100 of 100 at both (3.1.0: 1 of 30 at the latter). | `engine='pwl'` with an explicit `dt`, or a clamp. |
| **`trbdf2` on the LLC resonant converter (`ll11_llc_resonant_converter`): aborts at 5 µs at the default tolerances.** At the half-bridge midpoint with both switches off, Newton's step at node mid stays at exactly 41.98 V for the whole iteration budget while the residual there is 9.5e-7 A (1.6e-16 of the row's largest term, but 4.1e4 eps of the start state's scale), and the run stops at h_min. A guess, not traced: the midpoint is held only by the off-state conductances, so its row is nearly singular and Newton jumps between two states of the resonant tank. The flyback fixes in [Unreleased] do not change it (the same abort, same numbers). | Measured 2026-12-10 (macOS arm64); `engine='pwl'` also errors on this circuit (benchmarks/manifests/v2_triage.yaml). | None known on `trbdf2`. |
| **The exact engine's locator reads a step's predicates at its scan points; some crossings inside one long step are still not found.** Fixed: a diode kept in its mode at exactly zero signal after a tie (its drift out of the significance band later in that step was skipped on steps of 10 µs or more); a sine-driven diode forward-biased only inside one step (both ends of the step read the blocking side: the no-crossing certificate now covers sine sources, the oscillator modes and the predicate's own source term included). Still open: a diode left at a nonzero value inside its band by a just-fired event whose mode was kept (the drift exclusion of the last-fired predicate, read from the code); two crossings within one scan interval on a mode without a tier-1 eigenbasis (no certificate: near-defective modes, e.g. a critically damped RLC, measured as tier 2, where the miss itself was not reproduced); a non-diode threshold predicate starting at exactly zero is skipped for the step (only C++ users that register their own predicates: the shipped engine registers diode predicates only). Explained, not a locator miss: `bridge1_vf07` (single-phase bridge, V_f = 0.7) places its sixth event, D2's turn-off, at 15.36798 ms on the default 1 µs poll and at `dt` = 1e-5 against 15.36602 ms at `dt` <= 1e-6 (1.97 µs); the closed form puts it at 15.36632 ms. D2 then conducts alone and carries only the `g_off` leakage of the other three diodes (it holds the floating bus's common mode): its ON signal v_D − V_f = i/g_on is ~1e-13 V, a difference of ~100 V node voltages, moving at 5.2e-9 V/s. Both runs find a sign change between two values inside the significance band (B = 1.34e-13 V), which places the root within B/\|ġ\| = 25 µs of the true crossing; one ulp of the node voltages alone is 2.7 µs. The capacitor voltage does not depend on it (the modes differ by `g_off` terms: the two runs' v_C agree to 2e-12 relative at 15.45 ms, a round-off gap already there before the event); the floating nodes `p`, `n` move 0.18 V at the event, so they differ between the two runs for those 2 µs. | Bridge behind an ideal transformer (`test_mode_passivity`): before the fix D1 stayed ON in reverse from 6 to 30 ms (-3.19e-8 V against a -1e-10 V band) at `dt` = 1e-4 / 2e-4; now nine events at `dt` = 2e-4 to 1e-5. Sine rectifier, 100 µF into 1e8 / 1e6 Ω at 47 Hz, `dt` = 2e-3: 3 / 9 events against 19 before; 9.7 kHz into 1e6 Ω on the default poll: 11 against 39 (`test_exact_sources`); now the small-`dt` events within 1e-11 s. | Without `dt` a diode circuit keeps the 1 µs poll; with `dt`, compare with `dt` / 10. |
| **Without `output_rtol`, the exact engine projects out at an event every mode faster than `dt_max / 100`, including a real one when `dt` is coarse.** This is the documented parasitic-mode rule; each projection is listed in `diagnostics['event_projections']`. | Three-phase ideal bridge, R_on = 0.01, C = 1 mF (charging mode 2·R_on·C = 2e-5 s), `dt = 4e-3`: the cut is 4e-5 s, so the start moves v_C from 173.205 V to √3·100 V at t = 0 (`event_projections`: amplitude 8.1e-5 V, tau 2e-5 s). `dt ≤ 1e-3` records no projection. | Use `dt ≤ 100·tau` of the fastest real mode, or read `event_projections`. |
| **`trbdf2` with junction loss ports: the femtosecond steps after a C_oss turn-on are mostly Newton solves accepted at round-off.** The step size is set by the C_oss charge's error estimate (the decaying-mode cost above); the round-off accepts follow from it. At h = 4e-15 s a 1 mF C_th is a 5e11 S companion, so the ambient source's row sums 1.4e13 terms and its current cannot be resolved below about 1e-2 A; Newton stops at that floor and the solve is accepted at round-off (`result.newton_roundoff_accepts`). | Two interleaved 48 V switches (1 nF C_oss, 1e-4 J edges, two 1 mF junctions on one ambient), 0.4 ms: 7728 accepts in 10174 samples, 0.47 s; heat 7.94834e-3 J against 7.94832e-3 J at `rtol=1e-8` (70746 accepts). It aborted at t = 50 us at h_min before this change. | None needed; cross-check a thermal result at a tighter `rtol`. |
| **The fixed engine can turn a diode on at a node a floating capacitor island holds to ground only through a high-value tie: it reads that node's round-off as a forward voltage.** A diode with `V_th` = 0 turns on at v_D ≥ 0. On a node whose voltage to ground every solve sets only to about u·κ·|v| (κ ≈ C/(γ·h·g_tie), the island's common-mode weight against its tie), that round-off is the diode's v_D: on the bridge of `test_recorder_device_readings` (100 µF across the DC side, 100 Ω load, 1 MΩ from `dn` to ground, `dt` = 1 µs) `v(dn)` reads −7.2e-6 to 0 V in steps of 3.6e-6 V after D1 and D4 turn off (u·C/(γh)/g_tie·95 V = 1.1e-16 · 3.4e8 · 95 V = 3.6e-6 V), and D4 turns on and off again on it: 16 to 19 commutations in the 40 ms run where the bridge has 14, depending on the values' last bits. The diode carries no current there (it holds `dn` at 0 V, where 1 MΩ held it within microvolts), so currents and the voltages across the island are right; but a restart step whose second stage the flip changes can be kept as backward Euler (first order): one such step moved the capacitor voltage by 2.79e-7 V (3e-9 of it; it decays with the RC) against the values one ulp away. Since [Unreleased] a window's charge on such a step is still C·Δv (the step's own quadrature; the recorder used its ends' trapezoid and missed that 2.79e-11 C). A diode that really conducts in a step's first stage only still has that step read by its ends: with the split off the bridge's turn-on steps read their charge 5.6e-7 C off C·Δv (Kirchhoff's current law holds on them). A cure needs the turn-on test to know the solve's forward error at that node (a threshold tied to it), or the island's common mode set on every row (the correction the fixed engine runs on cut rows); neither is done. | Bridge above, 61 ulp draws: 23 of 60 draws had one such kept step (measured before the fix); every per-step window without a located event within 84·u·C·\|v\| of C·Δv after the fix (25 draws measured). | Tie the DC side with a lower-valued resistor or a capacitor to ground, or give the diodes a small `V_th`. |
| **The fixed engine takes an event closer than `100·eps·C/(γ·g_hold)` to a step end at that end, not inside the step.** `C` is a capacitor between two non-ground nodes whose island (capacitors and sources tied, inductors open) has no tie to ground, `g_hold` that island's driving-point conductance to ground through resistors and OFF switches / diodes, γ = 1 − 1/√2. A shorter piece's backward-Euler stage stamps `C/(γh)` with a round-off above 1 % of `g_hold`: the island's common mode then swings by tens of volts inside the piece, and on paralleled bridges a floating bus lost its charge (fixed). The event's time error is at most that length; with a large floating capacitor held by very little conductance it can reach a step, and the event is then first order (the split acts as the restart rule alone there; `res.counters['split_piece_min_dt']` gives the length in steps). A diode turn-off taken at the step end that way keeps the current it reached by then (up to its slope times that length); the leftover is moved to the crossing only within the split's snap band (`split_snap`·`dt`) and never in a run with a transformer or a Newton device, so beyond it the event's right limit reads that current through the OFF diodes. The phase-shifted full bridge of `test_newton_stall_and_mask_chatter.py` (its floating secondary held by the preflight's 1 GΩ tie: 0.62·`dt`) at `dt` = 10 ns turned D1 and D4 off 3.4 ns late carrying 8.9 mA, so the solved right limit at 125.76 µs read −1.73e7 V at `pri_pos` (8.9e6 V at `sec_neg`), the conductance model's L/R_off mode of about 1e-14 s, a row the next step does not start from (it starts from the states). Since 2026-12-04 such a row (a turn-off taken at a step end farther than `split_snap`·`dt` from its crossing, its leftover not moved) is not published: `right_limit_index` omits it, and the overvoltage warning, `res.minmax`, a recorder's min / max, `res.at` and `keep='times'` read the left sample there, and the loss tracker books a commutation there from the step's start or a later row, as for a row whose solve failed (57 rows at 10 ns: 14 solved and 43 whose solve fails, 28 of them because the leftover read through `g_off` (1e6 to 1e7 V) keeps the pins from converging and 15 because the ε solve's factor is singular at the floating `vout`; 42 of those 43 failed the same way before the inductor-set change below and were stored with their left sample, which since that change is not stored either, and since [Unreleased] each of the 43 is counted in `n_right_limit_fallbacks` as any failed row (100 → 143 on that run); 17 rows before it; none at 5 or 2 ns. The exact engine's run with the 10 MΩ tie (untied, it refuses at 10 µs) reaches at most 100.62 V at `pri_pos` and 24.60 V on the secondary, at none of those instants: no overvoltage is hidden there). Only a turn-off taken at a step's start or end: one taken at a gate edge inside the step stays published (that row is the edge's own right limit; not observed on this bridge). A gate edge's right limit on the same bridge used to read the OFF devices' leak where it pinned two inductors in series (L_leak and the primary through `pri_pos`; the secondary and L_out through two ON rectifier diodes): −48.7 V and +356 V at 10 ns untied, −7.0e4 V (and the warning) at 5 ns with the 10 MΩ tie. Those currents are no longer pinned (the set's voltage follows from the derivative of its KCL, as the exact engine's row): the untied 10 ns run's `res.minmax("v(pri_pos)")` is its stored range, and with the 10 MΩ tie the right limits that have an exact-engine row at the same instant are within 28 mV of it at 5 ns (198 rows; 74 of 184 were more than 0.1 V off, up to 7e4 V) and within 2.8 mV at 10 ns (200 rows; 86 of 199 were). Such a set's row publishes its members' currents at their left values while the row's other unknowns read them one ε later; it is extrapolated over ε (2·x(ε) − x(2ε)) only where that increment δ, read through the strongest conductance, exceeds 1e-6 of the row's current scale max(largest branch current, largest node voltage · G_max) (the inductor chain's 3.4e-6: extrapolated). Below it the row keeps that error: on a three-phase inverter into an RL star (`vsi_pwl_restart`, 1 ms) skipping moved 1 of 80 rows by 1.4e-9 V (2.3e-12 of the row), and the rows stay 0.092 V (median) and 0.147 V (worst, 2e-4 of the row) from the exact engine's either way, the step's own trajectory error. A conductance weaker than G_max in series with a member reads its δ up to G_max/G larger than the test assumes, and so does a large current anywhere in the circuit (the test's scale is the whole circuit's largest conductance and largest current, not the member's own path): an unrelated low-value resistor or a 10 A branch switches the extrapolation off, and a node fed through a member's series resistance then reads up to min(ε/τ_series, 1e-6·G_max/G) of the row off (by the reviewer's arithmetic, not run: about 3e-5 of the row through 10 Ω next to a 10 mΩ ESR on a 400 V bus; the inductor chain with a 1 mΩ shunt added anywhere reads n1 = 4.99998 V again). Below the step's own trajectory error on the circuits measured; a measured test (one back-substitution on the ε factor) is the planned replacement. With a saturable primary the same cuts are recorded as re-initialisations of about 1e-9 J. Its output, `v(vout) − v(rect_neg)` averaged over the last period, is then 0.10 % low, 0.21 % high and 0.03 % high of the converged 6.7887 V at 10, 5 and 2 ns (the last sample of `v(vout)` alone also carries the floating common mode, 0.8 mV to 40 mV). The length is reckoned with every diode OFF, so it is conservative (a 0.1 F bus on 1 GΩ read 2e-6 V with the old 4e-14 s snap, 1.17e-3 V now). Only islands a diode touches count. A diode-free floating island's common mode is set again after every piece of a cut step from the island's summed KCL (2 mF on 1 MΩ, a 3 ps piece: the stored sample read 2.0 V off for 50 V, now 1.46e-5 V, the step's own error), but only when the island is held by resistors alone (an inductor or coupled winding with both ends on the island, or one that brings into it a node held only by the island's resistors, moves with it: a 1 mH inductor in series with 1 kΩ across the test island read the 2 µs sample 0.104 V off with the split, 4.7e-6 V without it, now below 1e-6 V) and the run has no device that reads a node besides its two terminals (MOSFET / IGBT gate, controlled source, machine); on any other diode-free floating island (an inductor or winding to ground, or between two capacitor islands, a switch or a current source on it; and any run with a `b_extra_fn`, device losses, or a device with a gate / control node) a sample stored at the end of a piece shorter than that length still reads the common mode off (the next sample is right again). With the split on, such a run now warns once per island it does not correct, naming the nodes and the reason. Measured with `discontinuity_restart=True` and the split, the 3 ps piece before 2 µs: two capacitor islands joined by a 1 mH inductor read 3.8 V off, an island tied to a node a 1 mH inductor holds to ground 2.7 V, an inductor island with 1 MΩ from its untied node to ground 0.64 V; it does not shrink with `dt` (the same at 1 µs to 1 ns), and only the common mode is off (v(p) − v(n) within 2.5e-5 V). A saturable inductor on the island is moved with it, but when the 3 ps piece's Newton solve fails, the step is taken again in halves with no cut and no correction: the 2 µs sample then reads 7.7e-5 V off (4.6e-6 V without the split), and the run lists the halving in `res.dt_retries`. The correction shifts node voltages only: parameter sensitivities with the split are not shifted with them. Applies to located diode crossings, gate edges, source jumps and the restart's sub-steps, with or without the split. A device the estimate does not model (MOSFET, IGBT, transformer, machine) counts as a tie, so its island is not floor-limited. | Paralleled bridges, 2 mF bus on 1 MΩ: 1.5e-10 s (0.6 % of dt 2.5e-8). Bridge onto 0.1 F on 1 MΩ: 7.7e-9 s (7.7 % of dt 1e-7). | A capacitor to ground, or a lower-valued resistor holding the island (the bridge above with 10 MΩ from `rect_neg` to ground: 0.0036·`dt`, its output within 1e-6 of the converged value at 10 and 5 ns, no warning or record at 10 ns, no warning at 5 ns). |
| **The fixed engine stores no right limit at an event whose ε solve is numerically singular on a floating capacitor island; a real overvoltage there is then read from the next stored sample only.** The row is solved at ε = 1e-3·γ·`dt` after the event: a capacitor `C` on an island held to ground by `g_hold` alone stamps `C/ε` beside `g_hold`, and past a ratio near 1/eps the factor's pivot on that island vanishes. The solve then throws, the row is counted in `n_right_limit_fallbacks` and not stored, and the overvoltage warning, `res.minmax` and a recorder's min / max read the stored samples. The same island can also move the event to the step's start (the row above). Not caused by the inductor-set change of 2026-12-04 (the same before it). | A 1 V source, 0.1 Ω and 10 µH into a switch with 1 kΩ across it (3.93 A when the gate opens at 50.0012 µs; `dt` = 10 ns, the rule and the split), a 20 to 80 µH inductor through 10 Ω and a diode into the same node, and a separate 100 µF capacitor between two nodes each held by 1 GΩ and an OFF diode (C/ε = 3.4e7 S against 2e-9 S): the factor at ε = 2.9e-12 s is singular at the island's node, the edge has no row, and `res.minmax("v(sw)")` and the warning read 1305 V (the sample 10 ns later); the peak is 4025 V. Without the island the edge is located inside the step and its row reads 4025 V. | Tie the island to ground with a capacitor or a lower-valued resistor, or check an event the run counts in `n_right_limit_fallbacks` with `engine='dsed'` or `'trbdf2'`. Since [Unreleased] such a run warns (code `right_limit_fallbacks`) and lists up to five instants of switch changes without a stored event row: a superset of the fallbacks, because the counter carries no instants and an event where nothing jumps stores no row either. The other known cause is a gate turn-off that cuts several inductors' current at a Newton (Shockley) diode's node (`ll11`: 399, `ll13`: 16): the after-collapse row runs in linear modes only. |
| **`engine='pwl'`, a diode closing onto a capacitor (a rectifier's inrush, a snubber dump): the readings are right where the restart rule sub-steps the step, and only there.** Since [Unreleased] `res.avg`, `res.rms`, `res.integral` and the loss summary read a sub-stepped step on its pieces, as the in-loop recorder does; before, they drew one line over the step. A step the rule does not sub-step (a coarse `dt` against the charging time constant, an inrush that lasts many steps) is still read on one line per step, and a product (i², v·i) over it reads high. The in-loop `Recorder` and `res.avg` can then disagree. | Measured 2026-12-27 against `dsed`. Cured: 50 kHz boost, 100 nF across D1 (V_th 0.7): charge through D1 +2.5e-4 at T/3200 before, −4.0e-7 now; D1 conduction loss +0.73 % → +0.089 % (−0.026 % at T/400). `three_phase_diode_rectifier` Dbh P_avg 11.33 → 2.694 W (2.6915), i_rms 47.60 → 23.209 A (23.198); `res.avg("p(Dbh)")` 2.705 W. Half-wave rectifier into 1 mF at 0 V: diode i_rms +158 % → +0.047 %, P_avg +565 % → +0.094 %. Still open: a half-wave rectifier at `dt` = 10 µs reads `res.avg("p(D)")` 7.70 W for 5.126 W (+50 %); a 325 V bridge at 20 µs +45 %; a three-phase rectifier at 20 µs reads one diode's loss 97 % low; a 100 µF bank closed at 1 µs +26 %. A cure that sub-steps such an inrush reached +0.05 / +0.04 / +0.36 / +0.05 % (2026-12-28) but also sub-stepped a step two independent rectifiers share and moved one's turn-off 2.6e-10 s (beyond the locator's 1e-10 s band); not landed. Judging only a diode the step turns on (2026-12-29) keeps the first three but loses the bank (its D already conducts S's 1 nS leakage when S closes), does not cure the two rectifiers (the second one's own turn-on is judged: it alone takes 63 sub-steps) and leaves the three-phase bus 1.50 V high after the second step (`dsed` 166.36 V; the first step is exact, 147.211 V for 147.209 V), so `i(Dah)` after the inrush reads −2.4e-3 against −1.2e-3 unjudged; not landed. A bank closed at `dt` = 10 µs is an impulsive record: `p(S)` / `p(D)` keep the regular part (they warn), the energy is each device's `E_impulse_total` (a series resistor's too). Two independent loops closing in the same step are one record: its devices are named without shares and the cause keeps both loops' dW (0.309 J on S, `dsed` 0.228 J); per-loop energies are not split. | Use `engine='dsed'` for the loss of an inrush or a dump; on `pwl` choose `dt` well below the charging time constant and compare `res.avg` with the in-loop `Recorder`. |
| **`engine='pwl'`, a capacitor loop closed inside one step: two bookings that are not the devices' true shares.** (1) A capacitor directly across the source that is charged at the start, at the same instant a switch closes onto a second capacitor: the one record's whole `dW` is the switch's. (2) A loop whose series path the walk cannot follow (a resistor around a capacitor's ESR, three capacitors): the record names the devices (`energy_devices`) with no `energies`, and `device_loss_summary` leaves the whole `dW` with the cause. The cure is a share from each switch's own pre-instant voltage (½·q·v) per loop, which needs the per-edge energy oracle matrix and is not built. | Measured 2026-12-29 (the 64a-7 review). Case 1, 10 V, 1 µF each: S 1.0e-4 J; `dsed` and `trbdf2` 5.0e-5 J (the other half is the source's own); 3.2 before this round reads the same. Case 2, a bank with a 20 mΩ resistor around a 5 mΩ ESR: cause D 0.163 J; `dsed` S 0.204 / D 0.020 / Rx 0.102 / Rp 0.181 J over the same 20 µs. **Update 2026-12-30 (64a-8):** parallel devices between the same two nodes now share by conductance (two diodes: S 0.2351 / D 0.01045 / D2 0.00522 J = `dsed` to 4 digits), an inductor in series takes no share (S 0.1923 / D 0.01923 / Rf 0.03846 J = `dsed`), and a capacitor directly across the source no longer books the source's part to the switch (S 5.0e-5 J = `dsed`; the record lists `V`). Still not split: a loop that is not one series path with one time constant (a third capacitor behind its own resistor: all 0.3000 J on S, `dsed` S 0.2256 / DX 0.0226 / Rf 0.0451 / R3 0.0067 J; a shunt resistor across a capacitor; a diode with a forward drop): the conserved `dW` stays with the closing device, never more than the total, and `device_loss_summary` warns once per call and loop, naming the devices. | Read such an edge on `engine='dsed'`, or give the switch a series resistor and a step that resolves the charging. |
| **`engine='pwl'`, an inrush on a coarse step (0.25 ≲ `dt`/τ ≲ 2.4, τ the charging time constant): the step is not sub-stepped and its energy reads high.** The restart rule damps the charging mode by its stability function, not by e^(−dt/τ), and the rule's sub-step judge fires only where that function would flip a sign (`dt`/τ ≳ 2.41). Below it the step is taken whole and the product is read on one line. A cure must keep sub-stepping across steps until the mode has decayed (the inrush is not over after its first step), which is not built. | Measured 2026-12-29: 100 V through a 5 mΩ diode into 1 mF (τ = 5 µs): energy of the first step +1.43 % / +5.32 % / +18.29 % / +52.87 % at `dt`/τ = 0.25 / 0.5 / 1 / 2, +0.08 % / +0.32 % at 4 / 8 (sub-stepped). Three-phase rectifier at `dt` = 2τ: the bus after two steps 168.597 V (`dsed` 166.356 V). **Update 2026-12-30 (64a-8):** opt-in cure: with `PULSIM_INRUSH_SUBSTEP=1` in the environment the restart step is sub-stepped when its own stages show the charging mode's state or energy off by more than 1e-4 / 1e-3. By default the energy figures on the left now read +0.44 / +1.51 / +4.49 / +9.92 % (4, 8: +0.016 / +0.061 %) because the product is integrated exactly per step (below); the rows are the same, so the STATE after the first step is as wrong as it was (−6.5e-4 / −5.4e-3 / −4.7e-2 / −0.50 V at `dt`/τ 0.25 / 0.5 / 1 / 2). Measured default -> opt-in: first-step energy +0.44 / +1.51 / +4.49 / +9.92 % -> +0.012 / +0.013 / +0.012 / +0.010 %; half-wave `p(D)` +8.3 -> +0.007 %, bridge +7.4 -> +0.006 %, three-phase `p(Dah)` −96.7 -> +0.031 %, bank `p(S)` +4.6 -> +0.010 %; three-phase bus at `dt` 20 µs after 1 / 2 / 5 steps +10.8 / +2.2 / +0.06 V -> +0.002 / +0.001 / +0.000 V (`dsed` 166.356 V at 2 `dt`); a sine start-up at τ = 4 `dt`: v(out) after one step +1.05e-2 -> +4.1e-4 V. **Update 2026-12-30 (64a-10): ON by default** (`PULSIM_INRUSH_SUBSTEP=0` turns it off): no reference reading moves away from `dsed`, the two duty readings move toward it, instructions on the references it does not touch +1.02 % at worst, and the device × h/τ matrix is no worse in any cell; an IGBT or a plain switch closing the capacitor with no diode in the loop is still not seen (+4.5 / +9.9 % at h/τ 1 / 2). It was opt-in for two reasons: two reference readings move (D2 / D3 conducting duty of `boost_pfc_open_loop` 0.34844, `dsed` 0.348483: toward, none away), so the default needs a readings baseline; and the suite was run with it on only together with the dropped Newton-diode re-take (10 failures, not all separated between the two; the round's handover lists what the judge alone fails and its cost on the 114 references). Not cured: a switch closing a capacitor loop with NO diode in it (the judge has no diode signal there; an attempt to judge the switch's voltage did not fire): booked / lost stays 1.134 (R ratio 2) and 1.071 (ratio 10). | `dt` ≤ τ/4 for the energy of the inrush itself, or `engine='dsed'` / `'trbdf2'`. |
| **`engine='pwl'`, a Shockley (Newton) diode that runs out of current between gate edges: the node rings by the trapezoid until the next edge.** The diode's turn-off is no event on the fixed engine, and the trapezoid does not damp the inductor – `R_off` mode it leaves: the switch node alternates around its value each step. | Measured 2026-12-29, `ll15_boost_closed_loop`: `v(sw)` −279.3 / +303.3 / −279.3 V on three rows before the edge at 120.25 µs (12.0 V after; inductor current ±3e-5 A); ±36.7 V at `dt`/10; `trbdf2` minimum 0.0 V. **Update 2026-12-30 (64a-8):** a cure was built, measured and NOT shipped: re-taking the step as a restart step when the diode's voltage reverses inside it. On `ll15` the stored rows stopped ringing (v(sw) 11.8 … 424.2 V over the run, rms 47.780 V against 47.848 V) but `res.minmax` still read −279.7 V (−279.3 V before; a limit inside the re-taken step), it moved 135 readings of `ll11` / `ll14` / `ll15` / `ll16` that have no `dsed` oracle to grade them, and it broke four pinned properties (a built-in Shockley diode no longer equal to its declared twin, factorisation counts with and without sensitivities). The hunks are kept in the round's handover. | Read the node from `trbdf2` / `dsed`, or use a PWL diode (its turn-off is an event). Averages over a period are not affected (the ringing alternates). |
| **`engine='pwl'`, `res.avg("p(D)")` of a Shockley diode that turns off inside a restart step can read orders of magnitude high.** The reader starts the step's line at the restart rule's quadrature start, a state the diode was never in, and evaluates the exponential law there. | Measured 2026-12-29, `ll13_active_clamp_forward`: average `p(D_free)` 5.4e5 W, all of it from one step (3.60 → 3.65 µs: v_D 1.42 V at the quadrature start reads 8.4e7 A); `dt`/10 0.01366 W, `trbdf2` 0.01410 W on [0, 6 µs]. **Update 2026-12-30 (64a-8):** the READER now bounds a quadrature-start reading of a Newton device that is more than 4× the larger of the step's two end readings: `ll13` average `p(D_free)` over [0, 6 µs] 4.5e6 W -> 0.014454 W (`pwl` `dt`/10 0.013655 W: +5.8 %; `trbdf2` 0.014105 W: +2.5 %; the 2 % target is not met). An in-loop `Recorder` window still reads 4.5e6 W. The bound is a repair of a reading the law cannot give, and the reader warns when it applies it (`RuntimeWarning` naming the device): where a Newton device carries an INRUSH shorter than the step, both ends of the step read ~0 and the bounded reading loses the step. Measured (10 V, switch, 1 Ω, Shockley diode, 1 µF, against `pwl` at `dt` 1e-8: Q 9.547e-6 C, E 7.084e-6 J; `trbdf2` 9.548e-6 / 7.085e-6): charge / energy −100 / −100 % at `dt`/τ 10 and 5, −54.6 / −56.9 % at 2, +5.95 / +6.07 % at 1 (not bounded); unbounded the same steps read +5.3e9 %, +1.2e9 %, +40.6 %. The opt-in inrush sub-stepping does not see a Newton diode. Use a smaller `dt` or `trbdf2` there. **Update 2026-12-30 (64a-9):** the restart rule's stage values are now read for a static Newton device (Shockley diode, level-1 MOSFET / IGBT): the in-loop `Recorder`, `res.avg` and `device_loss_summary` read `ll13` average `p(D_free)` 0.013800 W each (`dt`/10 0.013654 W: +1.1 %), and the inrush case above reads the run's own charge on every reader (+58.5 / +2.4 / +0.4 / +0.2 % of the energy at `dt`/τ 10 / 5 / 2 / 1: the coarse run's trajectory, `C·Δv` equal to the charge read). Still bounded (with the warning): a start that is not a stage combination (a mixed-mode or mode-corrected restart step) and a Lauritzen diode. **Update 2026-12-30 (64a-10):** the summary's `i_avg` / `i_rms` take the stage values too (`ll13` D_free 0.0142974 -> 0.0162009 A = `res.avg`), and its power keeps the line of p on an ordinary step in which the device changes mode, as `res.avg` does. Left: the in-loop `Recorder` reads `p()` as the line of its samples on every step, `res.avg` / the summary the product of the v and i lines: they differ by h/6·Δv·Δi per step (a Shockley rectifier at `dt` 50 µs: 0.65186 against 0.64712 W, `dt`/10 0.65209 W; at the references' `dt` within 0.01 %). | Any of the three readers; at `dt`/τ above ~2 a smaller `dt` or `trbdf2`. |
| **A control block's memory is checked for a non-finite value only where the kernel holds the state.** Since [Unreleased] a kernel block with state (integrator, PI / PID, filter, differentiator, delay, sample-and-hold) on the way to a switch gate, a PWM duty or a controlled source is refused at the tick its stored state takes a NaN or an infinity. Not covered: state a `PythonBlock` or a C block keeps for itself; a block whose own state overflows from finite inputs (its infinite output is judged where it is used); a sample-and-hold whose very first sample is the bad value (its start sentinel is replaced by it). | Measured 2026-12-29 on a buck, three engines: one tick of +inf into `Integrator -> Limiter(0.05, 0.9)` pinned the duty at 0.9 (v(out) 24.8 V) silently; now `NonFiniteControlError` naming the producer and `the stored state of block 'm'`. `Integrator(max=0.9)` and `RateLimiter` keep a finite state and run. A plain struct state is scanned as doubles, compared with its count when the value first appeared, so limits at +-inf do not count. | Keep state in kernel blocks; clamp a `PythonBlock`'s own state, or test it with `math.isfinite` and raise. |
| **`engine='trbdf2'`, a voltage source the control graph drives (`drive_source`, a C block's `v` wire) stepping onto a capacitor leaves no charge record, and `p(source)` reads wrong.** The step is taken as part of a step, not as a zero-time charge: there is no `ReinitRecord` at the tick, so the reader has no charge to add. | Measured 2026-12-29 (own review, not fixed this round): 0 -> 10 V at 1e-4 s onto 1 µF ‖ 1 kΩ, window [0, 2e-4] s: `res.integral("p(source)")` +6.07e-5 J grounded, +5.57e-5 J on a 5 V source, for the closed forms −1.10e-4 / −1.15e-4 J; `pwl` (dt 0.1 µs) reads −1.10e-4 / −1.15e-4 J. A pulse or PWM source device is right on both engines. | Use `engine='pwl'`, or a pulse / PWM source device, when the source's energy at such a step matters. |
| **`res.avg("p(X)")` / `res.integral("p(X)")` join the product's samples by a line (second order); `steady_state_stats` needs memory in proportion to the restart sub-steps.** The product of a linear `v` and `i` is a parabola: per step the line reads `h/6·Δv·Δi` high. A run with Newton devices stores every restart sub-step as a row of the two-limit views the readers build. | Pulsed buck, `dt` = 1e-7: `res.avg("p(Q1)")` +2.35e-5 (+1.47e-6 at `dt`/4), the loss summary +5.3e-8. `boost_realistic_mosfet_v14` (50 001 rows, 1.28 M sub-steps): `steady_state_stats` peak RSS 2.1 GB (2.4 GB before [Unreleased]). **Update 2026-12-30 (64a-8):** the product is now integrated exactly per step on `pwl` / `trbdf2` (`integral("p(R)")` equals `R·rms(i)²·T` to 1e-15; a pulsed buck's `p(Q1)` no longer +2.35e-5 high); an interval whose two rows are in different modes with no right limit between them, and an in-loop `Recorder` window, keep the line. The memory is unchanged: `boost_realistic_mosfet_v14` (1.28 M restart sub-steps) run 384 MB, `steady_state_stats` +571 MB traced, peak RSS 1.39 - 1.47 GB (`with_inner_events` +166 MB, `with_right_limits` +167 MB twice); under 500 MB needs the result sliced to the window first. | Conduction loss from `device_loss_summary` or `res.rms("i(X)")**2 * R_on`; on such a run read a shorter result (`t_start` / resume) or `res.avg` on `trbdf2`. |
| **`engine='trbdf2'`: a floating capacitor island the rule refuses keeps its common mode only to round-off.** Every solve sets the island's voltage to ground at round-off of `C/(h·g_hold)`, so its rows read the common mode off, most on the shortest steps (the voltages across its devices and every current are right). The fixed engine's correction now runs after every stored row of the variable-step engine too (2 mF on 1 MΩ per node: the 2.8 fs step at a nearby edge read 78 V off, now 3.6e-15 V), on the same islands: held by resistors alone, inductors that move with the island allowed, a diode or switch with both ends inside it allowed (since [Unreleased]: tutorial 03's flyback secondary read `sec_gnd` up to 1.35e9 V before), and no `b_extra_fn`, device losses, or device that reads a node besides its two terminals in the run. The islands the rule refuses keep the uncorrected rows, and the run warns once per such island, naming its nodes and why (`res.floating_island_notes`; an island a switch or diode joins to another node, or a transistor, transformer or machine touches, is not named: a switch's or diode's island is the floating-bridge path's). The exact correction for them needs the joining inductor's stage conductance and a second history commit, inside the step (DECISIONS); the first row (the initial condition as given) and parameter sensitivities are not shifted. An island with a node only its winding brings in and a resistor ties (the two-tie flyback's `sec_pos`) is corrected at every solve, not only on its rows (since [Unreleased]); left: the landing step that ends on a gate edge can read that winding's voltage off by up to 9.5 mV (1 of 120 two-tie draws with ulp-perturbed values; median 1.4e-7 V, three ties at most 7.9e-6 V), `integrator='esdirk43'` corrects only the stored rows (as the first version did): rows from 0.1 µs on are within 6.4e-4 V of `dsed` far from events, but on 8 of 61 two-tie ulp draws the 20 ns row reads 0.051 V off: Q1 turning on at t = 0 starts the island's common mode on its ~2e-11 s leakage-and-tie mode, the start takes the initial step t_end·1e-5 (2e-8 s) straight after that edge, and ESDIRK43's stability function leaves about 4.5e-3 of the 11.3 V jump in that row (its error estimate sees the mode as µA on the secondary current, below `atol`; correcting every ESDIRK stage made the start take that step on every draw). An island tied to ground only from such a node (the flyback tied from `sec_pos` alone) is corrected since [Unreleased] (it was refused: `sec_gnd` 4.8e7 V near t = 0); `v(sec_pos)` stays at round-off and rows far from events are within 1.6e-5 V of `dsed` (0 of 801 ulp draws diverge); in DCM (R_L 2 kΩ, D 0.2) a `Dout` turn-off whose zero fell within 1e-4·h of a step's start stored a spike (5 of 120 ulp draws: 659 to 9.85e4 V; tied from `sec_pos` and `vout` too, 3 of 120: 42.9 to 101 V); since [Unreleased] it is located there (default integrator; `integrator='esdirk43'` keeps the flip at the step's start), and no row on 120 draws of either layout leaves the circuit's range (`dsed`'s peak 31.43 / 15.71 V) by more than 2.7 % (an ordinary step at a Q1 turn-on, the same before). | 3 ps edge before 2 µs, against `engine='dsed'`: two capacitor islands joined by a 1 mH inductor 105 V off at the edge row (7.45e5 V at `rtol=1e-6, atol=1e-9`, the only one that warns), an island tied to a node a 1 mH inductor holds to ground 24.4 V at the last 3 ps step (2.71 V at the tight tolerances), an inductor island with 1 MΩ from its untied node to ground 66 V (corrected since [Unreleased]: such a node follows its island by its own current law, its winding's dt/(2L) one of its links; 0.016 V now). v(p) − v(n) within 2.4e-8 V in all of them. | Measure across the island (v(p) − v(n)), or tie the island to ground with a capacitor or a lower-valued resistor. |
| **A node group joined by ON switches (`g_on`) and tied to the rest only by OFF switches or weak resistors (`g_off`) has its potential to about `eps·g_on/g_b` of the tie voltages on every engine, `g_b` being the sum of its ties.** Each solve forms the group's common potential as a difference of `g_on`-sized terms. The run warns (`node group {…} is joined inside by up to … S but tied … by … S`) when `eps·g_on/g_b` exceeds the default relative tolerance (1e-6 exact, 1e-5 `pwl` / `trbdf2`; ratio above 4.5e9 / 4.5e10), and refuses when it reaches 1 (ratio 4.5e15). The exact engine refuses earlier, from the ratio where its reduction's rank cut takes the group's common mode (1e13 with one tie in the measurement). The group is measured on each switch mask the run recorded; a circuit with a controlled source, transformer, MOSFET / IGBT or Newton device is not measured. At ratios of 1e17 and up `pwl` and `trbdf2` abort on their own first (a factor singular, a step at `h_min`); the abort names the group. | Group x–y–z (two ON switches) tied by OFF switches to a 1 µF node fed from 10 V through 1 Ω, 20 µs (2026-12-04 on a989ceda + this fix). `pwl` / `trbdf2` error of v(x), relative, by each switch's g_on/g_off: 1e12 7.6e-6…1e-4, 1e13 4.4e-4…2.3e-3, 1e14 1.2e-3…4e-3, 1e15 4.6e-2…1.4e-1 (warned), 1e16 refused. Before: the exact engine returned v(x) = −1e10 V with the capacitor frozen at 0 V (ratio 1e13, one tie) or −9e8 V with v(c) = 9.09 V (ratio ≥ 1e14, two capacitor ties); `pwl` returned 1e104 V (ratio 1e16). | Raise `g_off` or lower `g_on`, or tie the group to ground through a resistor. |
| **The exact engine's LCP (`mode_selection='lcp'`, and `'auto'` which resolves to it) does not pose a mode with a gauge island.** The island's KCL on the port currents is not built. Under `'auto'` such a decision is the settle's (counted: `diagnostics['mode_selection']['gauge_settled']`, with the reason); an explicit `'lcp'` refuses by name. | Every circuit of `test_gauge_islands.py` under `'auto'`: bit-identical to `mode_selection='legacy'`, no decision by the LCP. | `mode_selection='auto'` or `'legacy'`; or `R_on > 0` with one `g_off > 0`. |
| **`dsed` refuses an ideal diode bridge (branch form, `R_on = 0`) with capacitors across its switches and rectifier diodes when the bridge commutates with all four diodes able to conduct.** The stored-sample guard raises `DiodeModeInconsistentError`, so no wrong result is returned. At a gate edge, an OFF rectifier diode whose voltage is held at zero by the three ON ideal diodes around it (its capacitor pinned) is re-decided by the sign of its rounding-level voltage, which the decision's significance bound, scaled by the signal itself, counts as real. It is turned ON; that closes a loop of ideal diodes, and the LCP that then decides picks a mode whose ON diode carries a negative current. It stops the run under every `mode_selection` since a second cause was fixed on 2026-12-04 (the event locator stepped over a dip through zero and back inside one step in a Padé-tier mode; it stopped `'auto'` / `'lcp'` at 167.4 µs). That fix reads inside a step only where the slope at an end of the scan interval (state and sources) points at the threshold and the cubic through both ends dips past it: in a Padé-tier mode a dip whose ends both slope away from the threshold, or that the cubic does not show (two or more swings inside one interval), is still stepped over. Diagnosed 2026-12-04, not fixed. | `examples/phase_shift_full_bridge.yaml`, ideal form, 300 pF across each switch and 100 pF across each rectifier diode, 2 ms: at the 869.9 µs gate edge D1's OFF voltage is +1.54e-12 V and moves 7.7e-14 V over the 50 ns decision horizon on a 100 V circuit (zero band 1e-10 V); the first rung (5e-20 s) reads it against a bound of 3e-27 V; after the LCP D1 carries −0.0274 A. A zero-band floor on that decision clears this edge, but the run is then refused at 499.9 µs (a re-settle reaches a mode that cannot be posed; measured before the locator fix). Same under `'auto'` / `'lcp'` (−0.0275 A). With capacitors across the rectifier diodes only, it is refused differently (default: D_LS_A chattering at 9.9 µs; `'auto'`: D1 at −0.0963 A at 1.45 ms). `V_th = 1e-2` (the error message's advice) is refused too (D4 ON at −0.099 A at 270.0 µs by default, at 1.40 ms under `'auto'`; not diagnosed); `R_on = 1e-6` has no exact step. `R_on = 1e-3` and the conductance form (`g_on = 1e3`) with the same capacitances run: 24.07155 V over the last 10 %. | `R_on = 1e-3` or the conductance form, or `engine='pwl'` / `'trbdf2'`. |
| **Under `mode_selection='lcp'` (and `'auto'` where it decides), a diode whose only drive is a CCCS (or an external device) is refused when its port's companion impedance is small; a VCCS or gyrator drive runs since 2026-12-04.** The selection's current scale (`iscale`, both walks: `dsed`'s `branch_scale_walk_`, the stepping engines' `pwl/mode_ports.hpp` `scale_of_branches_`) counts independent current sources, branch currents of the state, and vscale·G of resistors, VCCS (`g_m`) and gyrators (`\|g\|`); not a CCCS. A CCCS copies a current the parameters do not bound: when that current is a state that starts at zero (an inductor's), iscale is still the 1e-12 A floor at the start, and Lemke's method ends on a "secondary ray" (trbdf2) or pwl's floor misreads the port as an ideal loop. | VCCS (`g_m` = 1 S) or gyrator (`g` = −1 S) fed by 1 + 1.001 sin(2π·100 kHz·t) V into a branch-form ideal diode (`R_on = 0`, `g_off = 1e-9`) ‖ 10 nF, 50 µs: `dsed` `'lcp'` / `'auto'` and trbdf2 `'lcp'` refused at t = 0, pwl (`dt` = 1e-8, restart) `'lcp'` / `'auto'` at 2.9e-9 s, before; now all run, rows bit-identical to the default's (10 transitions on `dsed`, 11 on pwl / trbdf2). Still refused: a CCCS (β = −1) copying the current of a 1 V sine across 1/(2π·100 kHz) H into the same diode: pwl `'lcp'` / `'auto'` at 2.9e-9 s, trbdf2 `'lcp'` at 5e-10 s; `dsed` and the defaults run (`dsed` `'lcp'` / `'auto'` take 8 transitions where its default takes 1: the copied current 1 − cos touches zero five times in 50 µs). | The default `mode_selection`; or any resistor, or a DC current source, at the current's scale. |
| **A NaN / inf control value is refused on discrete control-graph blocks, PI / PID integrators and PWM duties, not inside a continuous control group.** A block of a `continuous` rate group is integrated with the circuit; a non-finite value there reaches the circuit's own solve, which fails on its own terms (not `NonFiniteControlError`). Other stateful discrete blocks (an integrator, a filter) are covered through their inputs: every channel they read is checked when written; one reading a node voltage directly is not. | Wave 64a-6. | Keep the guard upstream: a reference built as a `LookupTable1D` or a block output is checked at its first tick. |
| **Fixed-step controller ticks land on the `dt` grid.** Source j ticks at `t_start + k*T_j` on both engines; `trbdf2` lands each instant, `pwl` delivers it at the first grid point at or after it. | `T = 2.5*dt` over 100 µs at `dt` = 1 µs: 40 ticks, each late by less than `dt` (`result.control_tick_jitter_max`), with a warning; `T < dt` raises. | `dt = T/n`, or omit `dt` (`trbdf2`). |
| **A `control_tick='label'` resume on `pwl` from a snapshot of every tick source (a `trbdf2` run, or a pwl 'state' run) restarts its Python tick sources' grid at `t_start` when the run also has control-graph groups.** A label pwl run carries only its Python sources' entries, so a snapshot listing the graph groups too does not match its count and is not read. (The 'state' resumes across engines tick where the uninterrupted run does: `test_a_cross_engine_state_resume_ticks_where_the_uninterrupted_run_does`.) | Closed loop at `T` = 10 µs, user graph at 4T, a Python loop at 2T, `dt` = 0.5 µs, trbdf2 to 24.3T, pwl 'label' to 44T: the Python loop ticks at 24.3T, 26.3T, ... (the uninterrupted pwl run: 26T, 28T, ...). | `control_tick='state'`, or resume on the engine that wrote the snapshot. |
| **A user control graph (no `label_time`) resumed on `pwl` at another `dt` than its last pwl run labels its ticks with the first run's step.** The graph infers the step once, from its first two fixed-step calls; a variable-step run in between re-arms it. | User graph at Rate 4T, pwl at `dt` = T/20, then resumed at `dt`/4: ticks recorded at 15.9625T, 19.9625T for 16T, 20T. | Resume at the same `dt`. |
| **With `discontinuity_restart=False` (the 2.x default; this release turns the rule on) the fixed engine is first order after a discontinuity.** The start (ICs included), every gate edge and every source jump leave a stale trapezoidal history (`v_prev`, `i_prev`). Guide trap 9; pinned by `test_first_step_order.py` and `test_fixed_step_discontinuity_order.py`. | RL decay, R = 1 Ω, L = 1 mH, `i0` = 5 A: relative error at 5 τ 1.997e-3, 9.99e-4, 5.00e-4 at `dt` = 4, 2, 1 µs (order 1.00); with the rule, the default (three SDIRK(2,2) steps per discontinuity) 6.66e-6, order 2.00. Buck CCM `i_L` at T/50: 1.18e-2 A, 1.17e-7 A with the rule. An edge off the `dt` grid stays first order unless `enable_substep_state_correction=True` (the default with the rule) splits the step at it: buck D = 0.4567 `v_C` at T/50 8.08e-2 V → 1.07e-6 V, order 2. An undeclared `b_extra_fn` jump stays first order either way. With the rule the start (zero state, builder ICs, `initial_state=`) takes the same restart as a source jump at t > 0: an RL stepped from rest at t = 0 and one stepped at 5·`dt` give the same rows after the step (4.52e-8 at 4 µs, 1.13e-8 at 2 µs, order 2.00, also with the split, `control_tick="state"` and `device_path="interface"`). Sample 0 stores the start solved (`v(a)` = -5 V, the consistent value); the step from it still integrates from the given vector. | Keep the defaults (restart rule and event split on). |
| **Row 0 of `pwl` / `trbdf2` keeps the start vector as given in some cases, and what reads the start before the first step reads that vector.** Row 0 is solved at `t_start` (capacitor voltages and inductor currents kept, the rest solved under the recorded mode, `pwl/consistent_row.hpp`). The static Newton laws (Shockley / Newton diode, level-1 MOSFET, level-1 IGBT without tail) are solved by a damped Newton iteration. A free diode the solved row contradicts (recorded OFF and forward-biased, or ON and reverse-biased) is re-decided for row 0 alone, and row 0's recorded bit follows; the run's first step still decides from the given vector. A saturable or hysteretic inductor holds its current like a linear one (its voltage is the circuit's; before 2026-12-03 its circuit kept the given vector: a 2 V capacitor through 1 kΩ into a saturable core read v(a) = 0 V at row 0 where 2 V is right). Row 0 stays the given vector when: the circuit has a stateful device (nonlinear capacitor, Lauritzen diode, IGBT tail), a PMSM or induction machine, a transmission line, a flux node, an external law or a `b_extra_fn` (the DC machine is a linear composite: its row 0 is solved); the Newton solve does not converge within 300 iterations (`res.start_row_newton_failed` is then `True`; a source onto an uncharged capacitor first takes the charge share and Newton restarts once); a caller's deprecated `nl_refresh` override is set (it is not called an extra time); the declarations contradict the circuit in a way no charge resolves (a loop of voltage sources that do not add up; a capacitor loop whose ICs do not add up to its sources' takes the charge the sources push through it, as the first step and the exact engine do; a charge the share would push through an ideal ON branch-form switch keeps the declared row, whose re-initialisation the first step records at sample 1); no diode mode holds within 16 tries; or the circuit has more than 512 unknowns plus capacitors. Left out on purpose: a machine (its stator law reads the shaft and flux states the DC point holds per machine), a line (its port law reads the history at t − τ), a flux node (its rows are linear-only), a `b_extra_fn` (a Python callable with its own state, not called an extra time) and the dense size limit. The integration, controllers primed at `t_start` and `step_observer`'s calls up to the first step read the given vector; the first step from a row 0 that re-decided a diode reads row 0's inductor voltages at that diode's nodes as their rates when it tests for a jump (a stop between two inductors at that diode: since 2026-12-04 row 0's split by L makes those rates the exact ones, and the false 1 µJ `cut_set` that a 400 V freewheel of 2 × 1 µH booked at sample 1 is gone, as on the exact engine). A loss port's tracker starts from the solved row in row 0's recorded mode (the re-decided one, where row 0 re-decided a diode). A discrete identity taken over the samples (an energy balance) holds from row 1: the first interval mixes the solved row with the start's step (a DC machine on a sine with a 2 V offset: 7.9e-8 over the whole run, 8.7e-15 from row 1). A current circulating in a loop of capacitors and voltage sources takes the loop's d/dt KVL with each waveform source's slope at `t_start` taken as 0. A node reached only through inductors and current sources (the held inductor currents leave it no equation) takes the d/dt of the equations its held currents enter, di/dt = v_L/L (the cut's d/dt KCL; before 2026-12-04 it kept the given 0 V: a 1 A source into 1 µH at 1 A into 1 Ω read v(m) = 0 V where 1 V is right; 2 V through 1 µH + 3 µH in series at 1 A into 1 Ω read the midpoint at 0 V where 1.75 V is right). A saturable inductor counts with its inductance at the held current; a hysteretic or coupled inductor's di/dt is left free there, so a node such an inductor decides keeps the given value (coupled windings below), and a node it decides together with plain inductors reads the one constraint they leave with the least change (not the exact value). A node next to one held only by `g_off` follows that node's `g_off` value (below). A waveform source's slope at `t_start` enters (forward differences of its value over 0.025 ns and 0.0125 ns, combined to second order; 1 + sin(2π·100 kHz·t) A into 1 µH at 1 A into 1 Ω: 1.628 V, which a run continued from an earlier run's last row also keeps); where the differences over 0.1, 0.05, 0.025 and 0.0125 ns do not shrink as a smooth source's do (a source edge or corner within 0.1 ns of `t_start` in a source that enters a cut's equations) every cut of the circuit keeps the given value, its slope not being one number (the check is one for all cuts). A capacitor's held voltage inside the cut's equations enters with its rate i_C/C (not when any capacitor of the circuit is shorted by an ON switch or diode: then every capacitor's term is left out) (a VCCS of gm = 1 S reading a 1 µF capacitor at 0.5 A between two cut nodes: 1 V, as the exact engine; 0.75 V before). The cut equations weigh each inductor by 1/L with a 1e-9 relative threshold, so a cut whose inductors are more than about 1e9 times larger than another cut's in the same circuit can fall below it and keep the given value. Against the exact engine's row 0, these still differ: a gate the two engines decide differently at `t_start` (a closed loop's first PWM decision); coupled windings, whose induced voltage needs di/dt and so is not part of a solve that holds the currents (a forward converter's secondary: 0 V on row 0, 16.1 V on the exact engine, whose rectifier diode is ON); an inductor into a node held only by `g_off` (the exact engine lets that fast mode decay at `t_start`; row 0 holds the current and reads the `g_off` divider); a capacitor that an ON switch shorts (the exact engine discharges it at `t_start`; `pwl` / `trbdf2` hold its declared voltage in row 0 and discharge it in the first step). | 103 benchmark circuits the exact engine runs: 63 → 9 → 8 → 6 differ. The re-decided diodes fixed `boost_switching_complex` (1.0 → 6e-16 of the scale) and `three_phase_diode_rectifier` (1.0 → 2e-16). `psfb_full_bridge_zvs` went from 1.0 to 1.0e-5 of 400 V: node `a` is 0.002 V from the exact engine. On this release the exact engine stores the same row 0 as `pwl` / `trbdf2` for `forward_converter` and `active_clamp_forward` (`sec_p` 0 V; the coupled-winding rise is a 0.1 ps fast mode) and `interleaved_buck_3ph` (`sw_b` 16 V, decaying in picoseconds); measured 2026-12-27. Still different: `cl_boost_pi` (the gate) and a capacitor that an ON switch with finite g_on shorts at t = 0 (`llc_half_bridge_zvs`: C_oss_hi declared at 400 V across S_hi ON, tau 0.2 ps): `pwl` / `trbdf2` store the declared state (midpoint 0 V), the exact engine the state after the discharge (400 V); from 10 ns on they agree. Newton circuits (the exact engine refuses them), against the integration's own consistent point (row 1 of a 1e-12 s step from the same start): of 10 benchmark circuits, 6 read the whole scale off; 5 of those now read within 5e-7. `buck_igbt` does not converge: an IGBT gated ON at the start carries only the diode's 1e-6 S leakage, deep in its exponential tail, and its row 0 stays the given vector (flagged). Rows from row 1 on are bit-identical on all 335 benchmark runs (`pwl`, `pwl` with the release options, `trbdf2`); row 0 moved on 29. | Declare every capacitor's IC; `start_from_dc_op=True` for a DC start; read the run from row 1 where row 0 is kept. |
| **The start vector does not place a waveform source's node; the start a source shares by charge is reached in the first step.** `builder.initial_state()` places the declared capacitor ICs and, once a declared value is nonzero, the nodes the DC voltage sources hold. It shares the charge the sources push through the capacitors: an undeclared capacitor first reads the voltage the declared ones give it, else 0 V, as on the exact engine. That share (`pwl/charge_projection.hpp`) carries the charge through every element that can carry it in zero time: voltage sources, a VCVS, a CCVS, an ideal transformer, a CCCS driven by one of them. A charge the share would push through an ideal ON branch-form switch is the first step's recorded re-initialisation instead (`reinit_records`, sample 1: C1 1 µF at 10 V and C2 3 µF at 2 V across a switch ON from t = 0 keep 10 V / 2 V at row 0 and read 4 V from row 1, 24 µJ recorded at sample 1; the exact engine stores 4 V at row 0 and records the loss at sample 0); that start keeps the declared row. Resistors, inductors, current sources, conductance-form switches and diodes, and the resistive / inductive Newton laws carry none, wherever they are. Before 2026-12-03 any controlled source, transformer, branch-form switch or nonlinear device anywhere in the circuit dropped the share: 400 V onto C_top undeclared + C_bot at 100 V read 100 V at the midpoint on every row, against 250 V on the exact engine. Still placed without the share: a circuit with a nonlinear capacitance or a Lauritzen diode whose voltage the share would change (the share takes no charge through it only when its voltage stays put), a branch-form switch whose voltage the share would change (the builder does not know its state), and a machine, line, gyrator, external law or flux node anywhere. A VCVS that drives a capacitor takes that charge from its own output, as the first step does; the exact engine's start is the least C-weighted change over every capacitor, which couples the two through the gain (a C_e of 100 pF on a 0.5-gain VCVS of the midpoint: 250 V / 125 V here, 235.29 V / 117.65 V on the exact engine). A sine / pulse / PWM source's value is the run's (`t_start`), so its node is left out of that vector: the integration starts from it and the first step shares the source's value by charge, and row 0 stores that shared start where the row is solved (not for the circuits listed in the row above: there row 0 is the given vector). An empty or all-zero declaration is the zero start (the same reading as none on the exact engine); when a declaration contradicts a DC source every source is left out of the vector. The exact engine refuses a waveform source in a capacitor loop. | 400 V onto C_top (undeclared) in series with C_bot (`c0` 100 V): a = 250 V from row 0 on `pwl` / `trbdf2` with a DC, sine, PWM or pulse source, and on the exact engine with the DC source. With a VCVS, CCVS, CCCS, ideal transformer, branch-form switch, Shockley diode or level-1 MOSFET on other nodes: a = 250 V from row 0 (it was 100 V on every row; the midpoint's error against the exact engine over 0.2 ms: 150 V → 0.031 V on `pwl`, 2.2e-4 V on `trbdf2`). A nonlinear capacitor on the midpoint: still 100 V. The start vector holds a = vin = 100 V for the waveform sources. | Declare every capacitor's IC, or pass `initial_state=`. |
| **A nearly floating subnet with a Newton device: the fixed engine aborts at a very small step** (2.0, and `discontinuity_restart=False` after it; with the defaults of the number-changing release the reproducer runs at every step from 50 to 2 ns). Filed as diode-mask chatter; measured otherwise: the diode mask is fixed during a Newton solve. The secondary is held to ground only by the preflight's 1 GOhm tie (the output, with the rectifier off, by 1e-9 S OFF diodes), so its potential is a near-null direction of the Jacobian and Newton's step turns the residual's rounding (1e-11 A) into 0.01-8 V every iteration. On the fixed engine a step whose Newton failure survives every dt halving now walks the halvings once more with each failed solve retried in Newton's direct form, which reaches a fixed point (a run that completed before never takes that walk). When that fails too, a third walk retries with the preflight's tie stiffened to 1 kOhm, only for a tie that is its isolated island's only path to ground (no current in exact arithmetic), accepted when the tied step is below the absolute `dx` tolerance and the ORIGINAL equations' residual passes the existing test (the original step test does not: the tie sets the island's potential; it leaves at most 5.0e-7 A there, passed by the scale-relative branch), and said once in a `RuntimeWarning` and `res.counters['newton_tie_accepts']`. Still open: where the direct form, tied, still cycles (period 2 by 0.5-1.5 mV) in a part held only by OFF devices (1e-9 S against companions near 1e6 S), which no tie makes exact. Pinned by `test_newton_stall_and_mask_chatter.py`. | PSFB with a saturable primary and a floating secondary. V_out = `v(vout) - v(rect_neg)`, time-averaged over 1.5-2 ms. Before: aborted near t = 1.5 µs at `dt` = 20, 10, 5 and 2 ns. Now: 6.9694, 6.9732 and 6.9568 V at 20, 10 and 5 ns (the linear primary: 6.9790, 6.9790, 6.9571 V; 50 ns: 6.9839 against 6.9819 V); 2 ns aborts at t = 1.61 ms (41.5 µs before the tie retry). Hysteretic primary: aborted at 181.5 and 11.5 µs at 20 and 10 ns; 6.8581 and 6.8598 V with the tie retry (33 accepts at 10 ns, at most 5.0e-7 A left; 6.8709 V with an explicit 1 kOhm from `rect_neg`; 50 ns: 6.8762 V); it still aborts at 5 ns (391 µs) and 2 ns (1.5 µs). With `discontinuity_restart=True` (the default of the number-changing release) every step from 50 to 2 ns runs, before and after. Under the full 2.x option set (`next_defaults.legacy()`: the restart rule off, `control_tick='label'`, `device_path='legacy'`) the hysteretic primary at 10 ns still aborts on some round-off draws: 5 of 24 with `V_BUS`, `A_CORE` and `L_GAP` moved by 1e-12 (11 of 24 reach the tie walk at 20 ns, 15 of 24 at 10 ns); the release defaults complete 24 of 24. Accepted, not fixed in 3.x (decided 2026-12-10, `update-3.0-follow-ups` 3.2); the non-strict mark on the 10 ns cell stays. | `dt` of 5 ns or more; or a resistor from the floating output to ground (`rect_neg`, 1 kOhm): as the subnet's only path to ground it carries no current in exact arithmetic (measured at most 6e-5 A), and the PSFB then runs at 2 ns (6.9493 V) and on `trbdf2` (6.9472 V). |
| **A node far smaller than a declared bus on the same network is judged at the bus's nominal unless it is declared too.** An undeclared node follows the largest nominal declared on its galvanic network. A 95 uV filtered shunt node beside a declared 325 V bus read 4.2e-4 from the reference on `trbdf2` (3.4e-5 with nothing declared; 2.9e-5 with the sense nodes declared), with no warning: the too-large-nominal cap is per kind. | Declare the small node (`set_nominal("sense", 1e-4)`); `circuit.nominal_tables()` shows what each unknown got. |
| **A floating island's level can jump on one sample of a sliver step (`trbdf2`, esdirk43).** A diode bridge held to ground only by 1 GOhm / 3 GOhm leaks, on esdirk43 at `dt=1e-5`: right after a landing mid-run the engine may commit one step of 1e-13 .. 1e-11 s on which the whole island (all four nodes together) moves, and the next sample is back at its level. With 1e5 V declared on its 100 V nodes the island is held at 150 V (557 kV uncapped), but with every R and C perturbed by a few ulp 1 of 61 draws read 5.9e7 V on that one sample (a 3.4e-13 s step after a landing at 13.26 ms; it was described as the zero start before). The honestly declared run does it too (100 V declared: 1.83 kV at 23.26 ms on another draw), so the cap is not the cause; undeclared, this island is refused. The cause is not located. | Read such an island over an interval, not at single samples, and cross-check on `engine='pwl'`; declare the nominal the node really reaches (the cap warning names a declared one far too large). |
| **A floating island's common mode stalls the fixed engine's Newton solves unless nominals are declared.** An island held to ground only by OFF devices (a floating AC source, a diode bridge and a boost inductor in DCM: 3e-9 S) has its common mode resolved to its rows' round-off over that hold (eps · 960 A / 3e-9 S ≈ 7e-5 V on a 24 V rectifier input), so Newton's step there never falls below the absolute 1e-9 V: the solve runs its 50 iterations with the same step on every node of the island and the residual flat at another row's round-off (the Jacobian has two singular values near 1e-9 S beside 2e4: the islands' common modes). Undeclared this is unchanged. With `set_nominal` on one node of the island or on the bus it feeds (the nodes it reaches through devices follow that nominal), such a step passes when the island's summed current balance cannot tell the two iterates apart (see [Scaling and units](scaling-and-units.md)). What pins the island's stored voltage is that leak balance, to its rows' round-off over the hold, not a charge: closed-form islands read it within 2.5e-10 per unit (a leak divider) and 3.7e-4 (a diode bridge held by two 1 GOhm leaks; 3.5e-4 undeclared). `trbdf2` and esdirk43 have no such rule: on the 12-device cut below they run to the end with 8.5 % and 7.8 % of their Newton solves out of iterations, declared or not, and a diode bridge held by two leaks beside a grounded Newton part swings to several times its source voltage on them (leak balance off by 0.1 .. 6 of 100 V / 1 GOhm; undeclared without a first step the run aborts at 4.46e-5 s). | PulsimGUI example 22 (six-step drive, `pwl`, `dt` 0.5 us, 0.5 s): undeclared it aborts at 0.1418615 s. With 400 V declared on its eleven voltage nodes (rectifier, boost, motor phases and star point) it runs to 0.5 s: 16 of 2 882 098 solves at the budget, 0 round-off accepts, 0 dt halvings, 2.9 iterations per solve (2630 s on a shared machine). With the motor phases left undeclared (eight nodes) it reaches 0.2976 s in 1150 s with 20 355 of 1 683 528 solves at the budget (1.2 %): the step that failed there was on an undeclared node; since the undeclared nodes follow their network's declared nominal, 400 V on the DC bus alone gives the eleven-node run to the digit (16 of 2 882 098 solves at the budget, 8 292 831 iterations). Before the rule, same eight nodes: 0.3647 s, 95 856 of 2 059 612 (4.7 %). Cut to 12 devices (`test_weak_island_newton_stall.py`): 2433 of 72 306 solves at the budget before, 0 after. | Declare a nominal on the bus (or any node of the island); or a resistor from the floating source (or its rectifier's negative rail) to ground. On `trbdf2`: the resistor. |
| **TR-BDF2 femtosecond landing step after a diode turn-off: no longer reproduces (re-measured 2026-12-02).** Pinned by `test_trbdf2_stateful_with_diodes.py::test_no_kilovolt_artefact_on_the_internal_node`. | L-D-RC rectifier, 20 V source, constant 111 µH. The L-D node peaked at 1539 V on a 3e-14 s step (1897 V at default tolerances); today it peaks at 20.0 V (the source amplitude) on `simulate()` without `dt` and on `engine='trbdf2', dt=4e-6`. Which change cured it is not identified (the 1897 V reading postdates DECISIONS 16 of `update-trbdf2-error-control`). | None needed. |
| **A V_th = 0 bridge whose DC bus is tied to ground only through 1 MΩ: the single-ended rails jump by tens of volts at a turn-off, so a small turn-off time difference reads as a large single-ended one.** Re-measured 2026-12-02 against `engine='dsed'`: the common mode is defined (the resistors fix it algebraically; while D2 is off D3 carries the tie's 0.3 mA), and TR-BDF2 follows it. The earlier "undetermined common mode" figures (41 V, 265 V, 32 V) were taken against `pwl` at `dt = 1e-6`, which is itself up to 29.7 V off the exact engine on 4.0 ms of a 60 ms run (it warns of mask cycles). | 325 V, 1 mH line, 470 µF, 100 Ω, 60 ms, against `dsed`: v(dp) − v(dn) within 0.042 V at the default rtol (0.0021 V at 1e-7). v(dp) alone is within 1 V except for up to 0.4 µs after each of three D2 turn-offs (one at rtol 1e-7), where it is up to 44.3 V off: TR-BDF2 lands the turn-off 62 ns after the exact engine and v(dp) then steps by 43.5 V through the 1 ns L/R_tie mode. | Measure the bus as v(dp) − v(dn), or ground one DC rail. |
| **On `trbdf2`, `res.switch_states` alone shows a diode event one row late; the stored right limit shows it at its located time.** The engine lands a step on the located commutation and stores that row as the left limit (the pre-event mask). The new mask first shows in `res.switch_states` on the next row, one accepted step later, although that step was solved in the new mode (no reverse current flows: the minimum diode current after each of 49 landings on `full_bridge_dc` is `g_off`·24 V = −2.4e-5 A). Since 2026-12-03, every diode event also stores a right limit (`result.right_limit_index` / `right_limit_states` / `right_limit_switch_states`). It holds the post-event state AT the located instant and its mask, and reading the rows through `pulsim.with_event_limits(res)` shows the event at its located time, and `res.at(probe, t_e)` returns the post-event value. Since [Unreleased] that state keeps the left row's inductor currents and capacitor voltages and solves the rest under the new mask at `t_e`, with the event probe's own factor (no factorization; about +0.4 % per accepted step on the trbdf2 goldens, CHANGELOG). Before, it was the cascade's last probe, a step of 1e-12 to 3e-11 s past the event, whose states had already moved: on `diode_half_wave_rl_load`'s turn-off (τ = L·g_off = 1 ns) I(L1) by 7.8e-9 A and V(out) by 7.8e-3 V, now held and within 2.3e-12 V of Vin(t_e) − I(L1)/g_off. Still the probe (h_p past the event): a run with a Newton device (no linear factor), and a circuit whose capacitors form a loop with a voltage source (their states are not independent: a resonant half bridge with Coss across both switches, `llc_half_bridge_zvs`, `psfb_full_bridge_zvs`), and an event whose probe's factor is no longer resident at the probe's step. `res.events` (recorder event rows) still reads the probe on every diode event. The stored rows, step counts and solves are unchanged. Loss, thermal and diode-state readers do not use these right limits as step starts (see [Losses and thermal](losses-and-thermal.md)); only the peaks of `device_loss_summary` (`i_peak` / `t_i_peak` of a resistor, diode or switch) read them, as `res.minmax`, `steady_state_stats` and `with_event_limits` do. The located time is also in `res.commutation_events[k].t_estimated`. On the floating bridge below, where it differs from the exact engine, the difference is the run's own trajectory error over the current's slope (see the `rtol` note in [Solvers](solvers.md)), not the landing. | 31 diode benchmarks against `engine='dsed'` (2026-12-03), every switch column's instants matched to the nearest. `res.switch_states` alone → with the right limits: on 14 the worst or median offset differs by more than 20 %, e.g. `full_bridge_dc` worst 1.35e-7 → 6.5e-11 s at the default `rtol` (4.5e-8 → 6.4e-13 s at 1e-7; the row offset is the size of the step after the event), median `diode_bridge_rectifier` 1.5e-6 → 4.5e-10 s, `three_phase_diode_rectifier` 2.5e-6 → 1.3e-10 s, `diode_clamp_overvoltage` 2e-6 → 5e-18 s. A floating V_th = 0 bridge (325 V, 1 mH, 470 µF ‖ 100 Ω, 1 MΩ tie): D2 turn-offs located 2.5e-7 to 4.8e-7 s after the exact engine at the default `rtol` (1.5e-8 to 2.6e-8 s at 1e-7), equal to two or three digits to the run's current error at the exact turn-off over its slope (the row above read 62 ns there on its own circuit). Pinned by `test_trbdf2_diode_turn_off_time.py`. | Read the rows through `pulsim.with_event_limits(res)`, or the event times from `res.commutation_events`; tighten `rtol` for the trajectory's part. |
| **On `trbdf2`, the gate-edge right limits are opt-in (`edge_limits=True`) and move some peaks away from `engine='dsed'`.** | Re-measured 2026-12-16 against the default (off) on the 113 runnable references: 33 derived readings in 13 references moved (35 in 13 with `integrator='esdirk43'`), 12 toward `engine='dsed'` and 4 away (13 and 6). `ll13_active_clamp_forward` now reads the same avg v(drain) and switch losses with the option on as off (45.48 V, `S_main` 343.5 W; volt-second balance 45.46 V); the 1020 V / 23 250 W quoted here before came from a build whose gate-edge probe committed a trapezoid at ~1e8 V. Its peaks still move (max v(drain) 4.35e8 V on, 3.36e8 V off: the L/R_off spike, see the stored-row entry). The aways are peaks and peak times: `flyback_converter` and `synchronous_flyback` max v(sw_drain) (1.92e7 / 8.62e6 V on, 1.80e7 / 8.56e6 V off), `ll09_half_bridge_inverter_leg` `Rbleed` t_i_peak, and `sepic` avg v(mid) by 2e-5 relative; rms v(sw_drain) of `flyback_converter` is unchanged (4987 V, 1167 V on `dsed`). | The default leaves them off; read the right limits of these circuits on `engine='dsed'` (linear PWL) or on a small fixed step. On `ll13` the megavolt right limits themselves are correct: at a dead-time edge of an inductor current cut into two `roff` = 1e7 Ω switches the state just after the edge is v = I·`roff` (3.5e8 V), equal to the closed form to 1.5e-4 (worst 2.3e-4; `test_edge_limits_ll13_right_limit_is_the_roff_cut_state`). `engine='pwl'`/`'dsed'` collapse that decay into a flux-conserving jump and book it as an impulse, which is why they read the clamp voltage (41 V) instead; that post-collapse state is a different quantity, not a correction of this one. |
| **`trbdf2` aborts on `ll11_llc_resonant_converter` at the second dead time (9.6 us), both integrators.** | The netlist's half-bridge has ideal switches with no body diode or output capacitance. When S_lo opens on the tank's 5.6 A, that current has no path but the two 1e8 ohm OFF resistances: a 2.8e8 V spike decaying in about 80 fs, after which mid, res and prim are held only by 2 g_off = 2e-8 S. With the Shockley rectifier the solve is Newton, and its step on that node group's common mode is round-off over 2e-8 S: it grows inside the iteration (to 6.7e6 V) at every step size, and the run aborts at h_min. `engine='pwl'` runs it (it collapses the spike into a flux-conserving jump); `dsed` refuses the Shockley diode. The direct-form Newton retry lets `esdirk43` finish (703 A tank peak against `pwl`'s 402 A: the dead-time energy bookkeeping differs) while `trbdf2` then grinds at femtosecond steps, so it is not enabled. The first dead time (4.6 us, an idle circuit) no longer aborts. | Put antiparallel diodes or C_oss across the switches (a real LLC half-bridge has both), or run `engine='pwl'` with an explicit dt. |
| **`pwl`: a user `switch_fn` whose state disagrees with its own `next_edge_after` report is read at the reported edges and the step samples, as in 3.1.0.** A switch whose state flips after its reported edge (late, by round-off or more) is held to the next reported edge or step start, whichever comes first; one that flips early is taken at the step start that first reads it. The error is about one step per lagging edge: an edge `(k + D) P` with a state `(t / P) % 1 < D` (round-off) reads duty 0.3612 as 0.37709 at 20 kHz and 1 µs, 0.37 as 0.37175. Over 400 random schedules in each class (one to three switches, same and opposite lags, shared instants, lags from round-off to two gaps, edges on grid points ± 1 ulp, dead-time pairs, spurious edges, the last edge near `t_end`), the worst duty error is 0.03 of a 2e-4 s run and 0.06 with a lag past the gap to another switch's edge. Three unreleased attempts to recover the flip each read some schedules worse than 3.1.0 (two switches sharing a reported instant, one late by 1e-15 s: −0.395) and were withdrawn. An edge with no change on either side is a no-op; `+inf` means no more edges; `trbdf2` reads the round-off case within 1e-6. | Make the state callable agree with the edges it reports: compute both from the same expression, for example the state from the edges with `bisect_right(edges, t) % 2`, or use a built-in schedule helper. |
| **On `trbdf2`, an ideal diode or switch closing a loop of unequal capacitors is a recorded charge transfer, not a row.** Since 2026-12-04 an ideal diode (`R_on = 0`) whose threshold is above its ON drop (`V_th > V_f`) closing a capacitor loop is a recorded charge transfer: a `capacitor_loop` entry in `res.reinit_records` at the landing (its `sample` is the next row, the step that starts from the jump), the landing's right limit is the charge-shared state, and no row carries the impulse (before, the restart step's row read −(2+2√2)·λ/h, −1.2e4 A for 1e-11 C, and `res.minmax` / `i_peak` read it). `V_th = V_f` (`V_th = 0` included) crosses where ON holds, so nothing changes there. Since [Unreleased] a capacitor loop entered by a gated switch (or a diode forced ON by a gate edge, or one turning on within about 1e-14 s of an unrelated gate edge) is recorded the same way, at the edge (not with `refresh_after_event=False`, in a parameter-sensitivity run, when the edge's probe fails, or when the same mode also opens an inductor cut-set: those keep the restart row), and the record's `charges` hold the device's charge, so `res.avg` / `res.integral` count it (before they read the restart row's impulse instead, with the wrong sign). Left: the record's `sample` row. Since [Unreleased] the fixed and exact engines' gated-loop records carry `charges` too (one Kirchhoff rule on all three, also along a chain of switches), so `res.integral` of i(S) reads the same on all three; a charge the rule cannot decide stays NaN and the measure warns (`RuntimeWarning`). | 1 + 1.001 sin(2π·100 kHz·t) A into a branch-form diode (`R_on = 0`, `g_off = 1e-9`, `V_th = 1e-3`) ‖ 10 nF, 400 µs: i(D) min −1.2071e4 A on 39 turn-on rows → −9.5e-12 A (the `g_off` leak; the exact engine −1.8e-14 A); 41 records, \|λ\| = 1e-11 C and dW = 5e-15 J (within 2e-5) as the exact engine's 40 (trbdf2's λ has the opposite sign convention, as on a gated entry) (trbdf2 also records the turn-on at 1e-11 s that the exact engine starts ON); right limit i(D) = 3.18e-3 A as the exact engine's (was +1.2e4 A); 4607 → 4247 rows. C1 = 1 µF at 10 V, C2 = 3 µF at 2 V, an ideal switch closing at t = 0 (at 1 µs): row 1 read i(S) = −5.79e5 A (−8.4e3 A), now within 1e-3 A; one record, λ = 6e-6 C = C1·C2/(C1+C2)·8 V and dW within 1e-6, every row after it 4 V, `res.integral` of i(S) 6e-6 C within 1e-6. With 1 kΩ across C2: `res.integral` of i(S) 6.0045e-6 C (was −8.7e-5 C at t = 0, −3.5e-5 C at 1 µs). | Read the impulse from `res.reinit_records`; skip the record's `sample` row in a peak. |
| **A voltage source's zero-time charge is booked, but `v*i` takes it only across a DC or sine source's held node.** Since [Unreleased] `ReinitRecord.charges` books a loop's charge to the voltage sources it flows through as well (impulse 3.1), so `res.integral('i(V)')` equals minus the series switch's i(S). A probe nonlinear in i(V) takes the impulse only when its other factors are voltages a chain of DC or sine sources holds (to ground, or across a floating source: `v(a, c)`), a sine read from its own law at the record's instant; a pulse / PWM source (its own edge may fall at the instant) and any node that can jump refuse (`UnsupportedError`). On `pwl` a sine source's record charge is C·vs(t + dt), O(dt) late (1.1e-4 at 100 kHz, dt = 1 ns). | 10 V – S (ON from t = 0) – 1 µF at 0 V ‖ 1 kΩ, 5 µs: i(V) −1.005e-5 C and `v(a)*i(V)` −1.005e-4 J on all three engines. 10 V ‖ Cin (0 V) – ideal diode – C1 (5 V) ‖ 1 kΩ: i(V) −1.505e-5 C on all three engines (`pwl` read −5.05e-6 C before [Unreleased]; re-measured 2026-12-27). | Measure `v(a, c)*i(V)` across a floating source. |
| **On `trbdf2`, a voltage source across uncharged capacitors at the start read i(V) far off: fixed in [Unreleased], two cases left.** No ideal element closes such a loop, so no record was written and the start stored a 1e-16 s row carrying the charging impulse (−2·C·Δv/h), which the trapezoid of `res.integral` spread over both neighbouring steps. The start is now the charged row 0, recorded as `pwl` / `dsed` record it (a `capacitor_loop` at t = 0 listing the source with charge 0). | Buck, 24 V with Cin = 10 µF at IC 0 directly across it, 100 µs: `res.integral('i(Vin)')` −2.8996e-3 C before, now −2.595746e-4 C (`pwl` −2.595747e-4, `dsed` −2.595736e-4). Half bridge, 400 V onto 2 × 100 µF at IC 0: −4.0039e-2 C before, now −3.931437e-5 C (`pwl` −3.931442e-5). 10 V ‖ 1 µF (IC 0) ‖ 1 kΩ, 5 µs: −1.1005e-4 C before, now −5.0e-8 C on all three engines (the regular part; the rule of the row above). The run reads the same integrals as one declaring row 0's charged voltages as ICs, a re-decided start included; its first rows can differ where the declared start (all ICs 0) takes the start probe and the projected one does not (12 V, 0.5 Ω, 2 mH into an 8 V emf, plus 1 µF at 1 V across a 0 V source: first step 5.8e-11 s against 2e-8 s, i_L 7.50e-8 A there against 1.16e-7 A exact; integrals 6.5e-11 C apart on 3.409e-3). A source across a mismatched capacitor that also feeds an ideal diode's loop at t = 0 is recorded too (10 V ‖ 1 µF at 0 V, ideal diode into 1 µF at 5 V ‖ 1 kΩ: `i(V)` −1.7657e-6 C before, −5.000002e-8 C now, `pwl` / `dsed` −5.0e-8) (buck from Q OFF, L at 2 A, Co at 10 V, Cin at 0 V: `i(Vin)` +6.2855e-5 C with a 1.7e11 A row before, now −1.068501e-4 C, `pwl` −1.068506e-4). A pulse or PWM source stepping across a capacitor after the start (rise or fall 0) is recorded the same way at the edge since [Unreleased]: `add_pulse_voltage_source('V', 'a', 'gnd', 0, 10, t_start=1e-6, pulse_width=1.0)` (no period, rise and fall 0) across 1 µF at IC 0 ‖ 1 kΩ, run to 5 µs, read `i(V)` −1.018493e-5 C with a 5.8e9 A row at 1 µs, now −4.0000005e-8 C (`pwl` −4.0e-8 at dt 1 ns, peak 0.01 A on both); a 1 MHz, 30 % PWM source 0/10 V into the same load −9.98e-5 C on 3.1.0 (peak 4.0e12 A), now −1.4999992e-8 C (`pwl` −1.5e-8), one record per edge, also for the edges before a `phase` of one period or more (they were no breakpoints: phase 1 µs kept a 6.83e11 A row at 0.3 µs); the same pulse edge with a gated switch closing 10 Ω + 1 µF ‖ 1 kΩ onto the node at that instant `i(V)` −1.3482603e-5 → −3.3376756e-6 C (`pwl` −3.3376755e-6). `dsed` refuses a waveform source in a capacitor loop. A finite rise (1, 10, 100 ns) carries a regular C·dv/dt and is integrated, not recorded, as before: `i(V)` −1.003989e-5 / −1.003985e-5 / −1.003940e-5 C against the exact −1.0039995e-5 / −1.003995e-5 / −1.00395e-5 (9.7e-11 C off at the default tolerances, 7e-14 at `rtol=1e-8`); its ramp corner's femtosecond row reads 2·C·dv/dt (2e4 A for the 1e4 A of a 1 ns rise), not the current, in a peak. Still open: (a) a sensitivity run (`sensitivities=[...]`) keeps the old start and the old edge rows: 10 V ‖ 1 µF at 0 V ‖ 1 kΩ reads `i(V)` −1.100500e-4 C (peak 4e12 A) instead of −5.0e-8 C, silently; (b) an edge whose share an ideal ON switch or diode would carry keeps its row, writes no record and is not refused by `on_impulse='error'` (the pulse above with 1 kΩ across the source, then an ideal switch ON throughout into 1 µF ‖ 1 kΩ: `i(V)` −1.022493e-5 C, peak 5.8e9 A; through an ideal diode (`R_on = 0`) instead: −5.914411e-5 C, a 9.66e11 A row; `pwl` at dt 0.1 ns −8.0e-8 C on both with no record, so its `i(S)` / `i(D)` read +4.0e-8 C and leave the 1e-5 C out too); (c) a mismatch below `atol + rtol·|v|` (1e-4 V on 10 V) keeps the old row: 10 µV off reads −4.999014e-8 C against −5.0e-8 C (2e-4 relative) with a 0.131 A peak against 0.01 A. Separately, the half bridge's midpoint (1 MΩ to ground) makes trbdf2 sensitive to round-off with any non-round IC, declared or projected alike: over 150 draws of R and C at ±1 %, the worst i(Vdc) is 7.5e-5 off `dsed` (the same run with row 0's voltages declared reads the same). Pinned by `test_trbdf2_source_across_capacitor_start.py` and `test_trbdf2_source_edge_across_capacitor.py`. | Declare the capacitor ICs at the source voltage (for (a), (c)); for (b), measure on `pwl`; for a ramp's peak, skip the corner row. |
| **On `trbdf2`, a declared start whose diode enters a few µV off its loop reads that entry as a row impulse (fixed for a mismatched start at t = 0 in [Unreleased]).** Since [Unreleased] an ideal diode closing a capacitor loop at t = 0 is recorded at the start, as on `pwl` / `dsed` (1 µF at 10 V – ideal branch-form diode – 1 µF at 0 V ‖ 1 kΩ: `res.integral('i(D1)')` −2.0455e-5 C before, +5.012484e-6 C now, `pwl` and `dsed` the same to 3.8e-10; a series switch and a diode bridge onto an uncharged capacitor read the same way). What stays: an ideal bridge from a stiff 10 V source with its capacitor declared at 10 V drifts 8 µV off and re-enters at 1.6 ns as a 153 A row; `res.integral('i(V)')` −1.632269e-6 C against −5.000010e-8 C on `pwl` / `dsed`. The same on 3.1.0. | Measure on `pwl` / `dsed`, or declare the capacitor below the source (any mismatch is recorded at t = 0). |
| **`dsed` refuses two ideal diodes that close into one capacitor at t = 0.** `pwl` booked the charge one loop at a time (the second record with no charge); since [Unreleased] it books both (re-measured 2026-12-27: 6e-6 / 2e-6 C on the first circuit, +5.0e-6 C to the diode on the source variant). The `pwl` numbers in the next cell are the earlier ones; `dsed` was not re-measured. | C1 = 1 µF at 10 V and C3 = 1 µF at 6 V, each through an ideal branch-form diode into C2 = 2 µF at 0 V (1 kΩ across C2 and C3), 5 µs: all three end at 4 V, so D1 carries 6e-6 C and D2 2e-6 C. `trbdf2` books 6e-6 / 2e-6 C (`i(D1)` +6.006661e-6, `i(D2)` +1.999999e-6 C); `pwl` (dt 0.25 ns) books 6.66667e-6 C to D1 and a second record with no charge (`i(D1)` +6.673328e-6, `i(D2)` −3.3e-17 C); `dsed` raises `DiodeModeInconsistentError`. The same with a source: 10 V ‖ 1 µF at 0 V, a diode from 1 µF at 15 V into the source node: `pwl` books nothing to that diode (`i(D2)` −1.2e-16 C for 5e-6 C), `dsed` refuses. | Measure such a start on `trbdf2`, or declare the capacitors at their shared voltage. |
| **A bridge whose DC side is held by a large resistor reads the two switch forms apart under the fixed engine's split.** With `discontinuity_restart=True` and the split, a pair (D1 with D4) that turns on together is located on whichever diode's own chord crosses first. D4's voltage is the DC side's potential, held by the resistor against the capacitor's C/h, so it is resolved only to the solve's round-off, and round-off picks D1 in one form and D4 in the other. The same round-off decides how each form counts the turn-offs in `res.counters['restart_crossings_unmoved']`. | 100 V / 50 Hz bridge, 1000 µF ‖ 100 Ω, Rg = 1 MΩ, `dt` = 10 µs: cuts 9.8e-8 s apart, the bus 1.861e-4 V apart at 23.7 ms (1.5e-11 V with the split off), back to 7e-9 V by 23.8 ms; each form is 2.2e-3 / 2.4e-3 V from a `dt` = 1e-7 run there. `restart_crossings_unmoved` 6 / 4 (conductance / branch) at 10 µs, 3 / 4 at 5 µs, 2 / 4 at 1 µs. | Read the bus as v(p) − v(n) and judge it against the integration error (a run at `dt` / 2), not against the other form. |
| **A diode turn-on's peak current on the fixed engine without the split is first order in `dt`, and `max(res.i(...))` is not the peak on any engine.** Without `enable_substep_state_correction=True` a PWL diode's turn-on is not located inside the step, so the jump's right limit (`i_peak` of `device_loss_summary`) is read late on a decaying current. With the split it is the located event's right limit, and on `engine='trbdf2'` the diode event's stored right limit (before 2026-12-03 TR-BDF2's `i_peak` read the rows: 169.44 A on the tied bridge here, then 175.007 A from the probe h_p past the turn-on, 175.009 A since [Unreleased] from the state at the located instant; the exact engine 175.000 A). The stored rows sample the decay after the jump, so their maximum depends on where the event falls in the step (documented in [Losses and thermal](losses-and-thermal.md)). Floating and ground-tied DC sides read the same. Pinned by `test_split_floating_island_rows.py`. | Three-phase bridge (325 V star, 1 mΩ per phase, V_th = 0.7 without ON drop, 470 µF ‖ 1 kΩ, DC side floating or tied by 1 MΩ), 60 ms. Truth V_th / (2 Rs + 2/g_on) = 175 A (the exact engine: 175.000 A). `i_peak` of the four diodes of the steady-state pairs at `dt` = 1, 0.1, 0.01 µs: rule and split off (the 2.x default) 140.4–141.8, 170.7–170.8, 174.55–174.57 A; `discontinuity_restart=True` alone 152.4–153.8, 172.4–172.5 A at 1 and 0.1 µs (174.76 A at 0.01 µs, one diode, not re-measured); rule + split (the default of this release) 175.00–175.02 A (`mode_selection='auto'` too, at 1 and 0.1 µs). `max(res.i)` with rule + split: 131.0 / 154.8 A at 1 µs (110.8 A over 20–30 ms alone), 174.1 A at 0.1 µs, 174.8 A at 0.01 µs; the exact engine's own rows: 106.5 A. | Read `i_peak` with the defaults (rule and split on); or a smaller `dt`. |
| **A floating diode bridge under the fixed engine's split: a diode that turns on alone can still be a step late in the cases listed here.** With `discontinuity_restart=True` and the split, when the event iteration turns ON one diode of a pair alone (D1 without D3) on a floating bridge's AC side, that diode's own voltage is a round-off of the island's common mode. The turn-on is located on the pair's summed voltage (in the split step, inside a restart window and in the pieces after a gate edge, for any number of floating bridges), and the cut row's common mode is set from the OFF diodes' leakage KCL, with any current a `b_extra_fn` or a loss port injects into the island's node rows on its right-hand side (so is every solve of the split's settle on any floating island a diode bounds, before a diode reads it: a pair then crosses together on its sum; the LCP site (`mode_selection='lcp'`) and a Newton solve do not take that step). Runs with a `b_extra_fn` (even a zero one) or device losses take this path too (they used to be left out of it for the whole run, and such a pair turned on a step late). Not covered: a gated device on the island, a diode with both ends inside it, a turn-on whose pair sum has no sign change over the step, a diode between two floating islands inside a restart window (an isolated bridge whose output side also floats; the window's locator does not join them as the split step does; untested), and a controlled source that senses an island node (the KCL shift moves the island under it). A time-varying current injected into the island itself (a `b_extra_fn` row on an AC node) holds a diode OFF up to 9 mV forward (a warning; 0.1 µA at 50 Hz), as before the fix, and the split's kept pre-event row takes the injection of the step's last locator trial (up to about 1 mV off there). A current source on an AC node joins the AC side to ground: the island is not floating and this path does not act. | One bridge, 470 µF ‖ 1 kΩ, `dt` = 1.25e-7: with a zero `b_extra_fn` or device losses the charge residual per D1 / D3 window was −1.389e-8 C (D1 on at 24.367000 ms, `engine='dsed'` 24.366969 ms); now −3.3e-15 C and 24.366969 ms, bit-identical to the run without them. | A smaller `dt` for the cases left: a late turn-on's charge error is first order in it. |
| **The fixed engine's cut row at a turn-off that cuts a leakage inductance can still hold the inductor currents: it then reads `v = i·R_off` on the cut node.** The row after the collapse is published only where the collapse is faster than the row's step, turns on a plain diode that was OFF (a flyback's output diode, with or without ties; within 7.7e-5 V of `engine='dsed'`) or, since [Unreleased], books an inductor cut that commutes nothing (an inductor, a resistor and a MOSFET without body diode: 12 V as `dsed`, 2.36e8 V before; `flyback_converter`'s turn-offs, whose record removes the whole stored energy: 24 V with the currents at the leak, 1.92e7 V before), and lands where the step's first stage does. Elsewhere the row is the model's own instant after the edge, as in 3.0.1 (re-measured 2026-12-27: a transformer with a 10 Ω secondary reads 29.33 V and a flyback with its dot reversed 24 V, both as `dsed`; they read 1.43e9 V and 2.5e9 V in 3.0.1); the row is the state BEFORE the cut's collapse, the cut current through the OFF device, where `dsed` stores the state after it: a four-winding push-pull (k = 0.97, 500 µH) up to 3.9e9 V for 24 V without body diodes (the collapse's jump does not resolve it: the row after it read 20.08 / 35.88 V and is withheld; since [Unreleased] `with_event_limits(result, collapse=True)` adds the row after the record's collapse, 24.00002377 V for `dsed`'s 24.0000238 V), and 1.9e9 V for 32.15 V with them, its 20 turn-off rows also counted in `n_right_limit_fallbacks` (the body diodes are not taken as the commutation). The stored samples, the loss summary and `res.avg` are not affected. | Read the peak of a node a switch cuts from the stored samples (`res.v`, `res.minmax`), not from the cut rows; or give the switch node the capacitance or snubber the real circuit has; or use `engine='dsed'`. |
| **The fixed engine can leave an event's right-limit row out, decided by round-off.** The row is counted in `res.n_right_limit_fallbacks` and no value is published for it. | (1) Beside a floating island whose two windings' currents meet their shared node's KCL only to about 1e-6 (a chain whose core reaches ground only through its two windings): the row pins both currents, which the node cannot hold, and its solve diverges; 6 of 61 value draws at a few ulps (4 of 61 beside the singular island of the same test). (2) A diode at a node only a winding reaches: the row's mode re-decision can cycle past its 4 rounds (9 of 61 draws on `test_a_diode_the_shift_turns_on_is_on_in_the_cut_row[on_1mH]`). Fixed: a pin whose residual stalls inside the solve's own forward error (the refinement step's correction) counts as converged; it was tested to 1e-9 of its kind's largest state only, which left out the edge row beside such an island on 16 of 61 draws (now 6, the case above) and a flyback's first turn-off row, whose output capacitor starts at round-off. 3.0.1 behaves as before the fix. | Read `n_right_limit_fallbacks`. Where the row matters, give the island a tie to ground. |
| **TR-BDF2 can miss PWL-diode commutations.** Guide trap 13. The two measured cases below no longer reproduce (re-measured 2026-12-02); the row stays for the warnings, which still fire on other circuits (the floating-rectifier row below). | 230 V rms bridge (source between the two AC nodes, DC− grounded), 0.1 Ω, 470 µF, 1 kΩ, `V_th = 0`, 80-100 ms: 322.057 V and 6.375 V pp without `dt`, against 322.058 V and 6.376 V pp with `dt=1e-6` (it ran half-wave before: 318.79 V and 12.91 V pp). Snubbed boost (24 V, 220 µH, 50 kHz, D = 0.5, 1 nF across D1, 100 µF, 30 Ω), V_out over 2-3 ms without `dt`: 54.878 V with `V_th = 0` and 54.886 V with `V_th = 0.7`, against 54.886 V and 54.893 V with `dt = 1e-8` (before: 24.64 V and 56.18 V). Both boost runs warn of 127 and 150 steps forced-accepted at the step floor. | Pass `dt`. Rerun with `dt` whenever `simulate` warns that a diode "rode its conduction boundary", or `res.i` warns that one was held "in a state its commutation rule forbids". |
| **TR-BDF2 allocates on a step whose Newton solve is retried.** Accepted and rejected steps do not allocate; the retry builds the failure's error message (DECISIONS 27 of `refactor-unified-transient-stepper`). | About 10 to 16 allocations per retried step, held by a test as a bound. | None needed for results; it costs time only on runs with many Newton retries. |
| **`trbdf2` and `auto` refuse the saturable-primary PSFB of the floating-subnet row at t = 0.** Newton does not converge on the first step even at h_min. Measured: the same floating-output potential as that row (the iterate bounces by 1-50 V at vout / rect_neg with the residual at 1e-8 A); this engine does not take the fixed engine's direct-form or tie retry (tried in that solve, the direct form cycled by 1.08 V; tied, it converged but left 6.5e-7 A on the original equations against a scale-relative bound of 1.1e-7 A, so both were left out). A linear primary runs. At `t_end = 10 µs` a Newton failure at the chatter guard's step floor used to be retaken at that floor until `max_steps`; it now retakes shorter and reaches the refusal. | Every `t_end` tried, without `dt`: `SimulationAborted` ("Newton failed ... with h already at h_min") within about a second. | Pass `dt` (the floating-subnet row: 5 ns and above runs), or the 1 kOhm tie of that row (`trbdf2` then reads 6.9472 V). |
| **A rectifier whose DC side floats starts on `engine='auto'` but warns.** Guide trap 8. The abort this row recorded (`factorize failed (numerically singular) ... node dcn`) does not reproduce (re-measured 2026-12-02). | 100 V / 50 Hz bridge, 1 Ω, 100 µF, 100 Ω, DC rails not connected to ground, 80-100 ms: 77.765 V without `dt`, against 77.768 V on `dsed` and with `dt = 1e-6`. It warns that a diode rode its conduction boundary on 6 steps, that the zero-time probe could not factor the floating rails' common mode, and that D3 was held in a forbidden state on 3 samples by up to 0.044 V. | Ground one DC rail, or pass `dt`. |
| **TR-BDF2 can step over the first pulse of a Python `switch_fn`; the run warns when it lands a pulse narrower than its sampling.** Before a gate bit has closed a pulse the engine samples it at 4 equal points of each step plus one walking point, at most `h_max/4` apart, and more coarsely while another bit toggles with wider pulses. Once it has closed a pulse, no later pulse at least half as wide as the bit's narrower recent width (quiet: the run's narrowest pulse) is stepped over (`simulate` docstring, `switch_fn`). Pinned by `test_trbdf2_post_event_restart.py`. | Tick buck, 100 ns pulses every 30 µs, then every 10 µs, 1 ms run (h_max = 1 µs): the four regular samples are 250 ns apart and phase-locked to the 10 µs period, so only the walking sample can hit a pulse before one is seen. Both device forms stepped over the 30 µs pulse; the branch form stepped over the 60 µs one too, and saw every pulse from 90 µs on. The run warns ("switch_fn produced a gate pulse of 1e-07 s, narrower than the spacing at which the engine had been sampling that gate (at most 2.5e-07 s), so pulses that narrow may have been stepped over ..."). | Pass `dt` of at most 4x the first pulse's width (one gate bit), start that pulse on a source breakpoint or a controller tick, or declare the edges (`p.NativePwm2Switch`, `next_edge_after`). |
| **DSED samples a Python `switch_fn` without `next_edge_after`, so a pulse no sample hits is missed.** Windows of at most `dt_max/10` (1 µs by default), 4 samples each until the gate's pulse widths are learned (TR-BDF2's `SampledGate`), each change bisected to the edge. Before 2026-11-30 only the window end was read and a pulse inside one window was never seen. | A 50 ns pulse every 10 µs at the default `dt_max`: seen only when the walking sample hits one (counted in `res.stats.n_gate_undersampled` and warned), every pulse after it landed (`test_dsed_sampled_gate.py`). 0.3 µs and 0.6 µs pulses: all landed within 1e-12 s. | Give the callable `next_edge_after(t)`, use a built-in schedule helper, or pass a `dt` of at most 4x the narrowest pulse. |
| `start_from_dc_op=True` works only on the fixed engine. | Without `dt` it raises `ValueError: ... start_from_dc_op is a fixed-step entry point`. | Pass `dt`. |

## AC analysis

| Limitation | Measured | Workaround |
|---|---|---|
| **The kernel AC sweep (`run_mna_sweep` with `freqs=` and `v_in_branch_id=`) linearises at the DC operating point only the kinds marked `ac_sweep` in the table above.** It covers R, L, C, coupled and multi-winding transformers, ideal transformers, VCVS, VCCS, CCCS, CCVS, gyrators, sources (waveform current sources add no AC excitation), switches / PWL diodes held at the `mask=` you pass, and the Newton devices (smooth, Shockley and Lauritzen diodes, level-1 MOSFET/IGBT with the tail, saturable inductor with the atan or table law, nonlinear capacitor, PMSM at rest, external devices) through their device law at the DC point of `mask`. Refused with `UnsupportedError` naming the device: the induction machine; a Jiles-Atherton inductor (no unique incremental inductance); a nonlinear permeance on a magnetic node (no DC point yet); a PMSM held at speed or not in torque balance (no equilibrium). Switches without `mask=` are refused too. | Shockley diode at 1 A behind 1 Ω: `\|H\| = 0.0252` (it used to read 1, then was refused). | Time domain: `run_ac_sweep`, `pulsim.fra.run_fra`, `frequency_response`, or `run_mna_sweep(..., use_kernel=False, dt=, t_end=)`. |

## Periodic steady state

| Limitation | Measured | Workaround |
|---|---|---|
| A slow mode limits the orbit's accuracy to the map's rounding over one minus the Floquet radius. | Zero-mean sine current into 1 µF ∥ 1 TΩ, period 1 ms (Floquet radius 1 - 1e-9): at the default `rtol` (1e-9) the call raises `ConvergenceError` ("the orbit error estimate ... stopped decreasing above the requested rtol ... the period map's rounding, amplified by 1/(1 - \|mu\|) ... Loosen rtol."); with `rtol=1e-6` v(0) = 0.15915472 V against 0.15915494 V (2.2e-7 V off, `orbit_error_estimate` 1.8e-7). | Add the real loss; check `floquet_radius`; loosen `rtol` (`orbit_error_estimate` read 1.8e-7 here, below the 2.2e-7 V error). |
| `engine='pwl'` / `'trbdf2'` shooting differentiates the map by finite differences (`n` period runs per Jacobian, Broyden updates between them), so it costs more runs than the exact stepper and has no orbit sensitivities (`sensitivities=` refused). `pwl` needs a gate edge at `t = 0` and `T/dt` an integer; `trbdf2` needs a schedule with `next_edge_after` and fixes the step ceiling at `dt` (default `T/100`); nonlinear devices are refused on both. | DCM buck from zero: 12 period runs on `pwl` (6 on the exact stepper). Orbit vs the engine's own 4000-period transient: 1.2e-11 (`pwl`) and 2.6e-9 (`trbdf2`) of the state scale. | `engine='exact'` when the circuit is in its coverage. |

## Design evaluation (`pulsim.design`)

| Limitation | Measured | Workaround |
|---|---|---|
| The `pss` route's thread scaling needs the kernel batch: a circuit-form evaluator with declarative KPIs (`Kpi.*`, `Kpi.formula`) runs in one GIL-free call; a factory (`build=`), a callable KPI, `gradients=` or a thermal loop take the Python path (named in `counters["batch"]`). | Buck Pareto, 4096 designs, load 15-19 on 10 cores: kernel batch 10022 / 21621 / 25369 evaluations/s on 1 / 4 / 8 threads; the Python thread path 3597 / 2286 / 2405. | `Evaluator(circuit=..., fields=..., schedule=...)` with `Kpi.formula`; else `backend="process"`. |
| With `discontinuity_restart=False` (the 2.x default; this release turns the rule on), `method="transient"` on the fixed-step `pwl` engine is first order at gate edges (the step ending at an edge takes the new mask at its end), and its KPIs with it; the energy balance closes on the engine's own trajectory, so it does not flag this. The error does not shrink steadily with `dt`. The record says that its KPIs carry the engine's error (`counters["kpi_accuracy"]`). With `SteadySpec(error_estimate=True)`, `counters["kpi_error"]` measures it (the refined run halves `dt`, turns on `discontinuity_restart` and, since the rule makes the engine second order and the periodic settle's share can then dominate, settles 100 times below the settle distance reached or `tol`, whichever is smaller). | DCM buck at T/200: `p_out` 0.87 % low, T/400 0.41 % high, T/800 0.083 % low, T/1600 0.083 % low (probe `openspec/changes/archive/2026-11-30-add-design-optimization-workflow/probes/pin_quadrature.py`). `kpi_error` reads 0.875 % at T/200 and 0.084 % at T/800 (`dt` / 2 alone read 0.00057 % at T/800). `ripple_i.L` reads the sample at the gate edge: CCM buck at T/200 1.0e-2 off, T/800 2.5e-3 (with `discontinuity_restart` 4e-8). With the restart rule (and the other release options) at the default `tol` 1e-6 the settle sets the error: `p_out` 1.6e-6 (relative) off at T/200 and T/800 (1.0e-7 and 6.4e-9 at `tol` 1e-8); `kpi_error` reads 0.99 to 1.0 times it (0.72 to 0.81 at `tol` 1e-8; with the default mode selection instead of `'auto'` 1.00 to 1.02, and 0.74 at `tol` 1e-8; a refined run at the same `tol` read 21x low at T/200 and 350x at T/800). | `method="pss"` (2e-7 at T/200), or keep the restart rule (the default; 3.5e-6). |
| A device whose power no loss model covers (Lauritzen diode, level-1 MOSFET/IGBT, controlled sources) refuses the efficiency. | Buck with a Lauritzen diode: efficiency would read 0.99989 without the diode's 1.36 W of 28.4 W; it is `refused` (`feature="losses"`). | Evaluate without `loads=` for the other KPIs, or use the PWL diode / switch. |
| `method="transient"` (and `method="pss"` on `pwl` / `trbdf2`) settles to the engine's own orbit, so the settle distance (`counters["settle_distance"]`) is not the KPIs' error. These records say so in `counters["kpi_accuracy"]`. With `SteadySpec(error_estimate=True)`, `counters["kpi_error"]` measures the error by a second evaluation with the engine refined. That costs about 1.3 to 6 times the evaluation, so it is opt-in. The estimate is of the order of the error for averages, powers and efficiency. It can be far below the error of a peak, and it does not see an error that the refinement does not reduce. On `pwl` the transient route's refined run also settles 100 times below the settle distance reached (or `tol`), with twice `max_periods`, so the estimate covers the periodic settle's share as well as the engine's; a design that does not settle that far is "not estimated". `pss` on `trbdf2` runs at `rtol` 1e-10 unless `options` say otherwise, and is refined from there. With an explicit `rtol` the step ceiling (T/100), not `rtol`, sets the error, so the refinement also halves it. An error below about 1e-7 relative is not resolved. | DCM buck on `trbdf2`: settle distance 1.9e-10, `p_out` 2.3e-5 off the exact orbit, `kpi_error` 1.8e-5; `i_peak.D1` on the `pin_quadrature` buck 3.1e-6 off, `kpi_error` 2.3e-8. CCM buck on `pss`/`trbdf2` at `rtol` 1e-5: `p_out` 7.0e-5 off, `kpi_error` 3.5e-5 (7.0e-6 when only `rtol` was refined); DCM buck at `rtol` 1e-6: `ripple_v` 2.4e-8 off, `kpi_error` 27 times that. A PWM voltage source on `trbdf2` (24 V / 0 V, D = 0.4 into 100 µH, 47 µF ‖ 5 Ω) now settles (4.3e-9 at 1024 periods); its `ripple_i.L` is 2.3e-6 off (it read 1.0e-3 high before the extremum reading stopped fitting a parabola across the source's corner). | `method="pss"` on `dsed` (exact stepper), or a switch with a schedule instead of a PWM source. |

## Event losses in the transient (`set_device_losses`)

| Limitation | Measured | Workaround |
|---|---|---|
| `engine="pwl"` and `engine="trbdf2"` read loss tables inside the run. `dsed` / `exact` reads them at a fixed `Tj=` (switching energy at each event, conduction as the exact ∫v·i of each mode, impulsive energy booked to the switch) runs the junction temperature loop (a `junction=` / `heat_node=` node: each step's heat as the network's exact response, each event's energy as an impulse; the reconstructed current of a branch the heat flows through at once, e.g. the ambient source's, excludes that heat current), and refuses by name a deposit node an algebraic node voltage reads instantly, a `V_on` conduction table, time-varying sources, and `integrator='bdf2'` (a `resume_from` continues the ledgers, field 17; a fresh `t_start` run books the zero-start run's ledgers with event times shifted by `t_start`); `bdf1` refuses every loss port (`UnsupportedError`, feature `device_losses`, the device). | Conformance cell `test_device_losses_cell`. | `engine="pwl"` or `"trbdf2"`, or the post-hoc `device_loss_summary` / the periodic-orbit evaluator on the exact engine. |
| The event energy is not drawn from the circuit: the PWL switch is ideal, the table energy only heats the junction. | By design, as in PLECS and PSIM. | Model the transition (`add_power_mosfet`) when the electrical side must see it. |
| `T_j` does not feed back into the device (`V_f`, `g_on` stay fixed). | Task 4.1 (optional) not done. | Re-run with `V_f` / `g_on` at the settled `T_j`. |

## Node domains

| Limitation | Measured | Workaround |
|---|---|---|
| Only declared tags, PMSM speed/angle pins, the induction machine's speed pin and the magnetic (winding / permeance) pins set a domain. A DC machine's `omega_node` / `theta_node` stay electrical unless declared, but read `rad/s` / `rad` (and the devices on them `N·m` / `rad/s`) in `res.unit`, `Circuit.unit_of` and the loss summary: the helper records them. **A node of plain primitives (resistors, capacitors, sources) that models a non-electrical quantity is indistinguishable from an electrical node: `res.unit` reads `V` / `A` / `W` there unless the node is declared** (`motor_dc_brush_step_load`, a hand-built mechanical or control network). **The same holds behind a two-port: a second shaft behind an ideal transformer or gyrator (a gearbox) reads `V` / `A` / `W` unless its node is declared mechanical.** A switch pin on a mechanical node is refused, so the far side of a clutch built from an ideal switch cannot be declared and reads electrical units (its reinit record's charges read `?` in `res.record_units`). An external device with internal unknowns reads `?` for its branch currents. | DC machine with `omega_node` declared mechanical: `node_domain` reads `mechanical`, samples bit-identical to the untagged run. | `builder.node(name, "mechanical")` / `"thermal"` before `build()`. |
| A circuit whose impedance level is scaled by 1e6 (a 1e4 Ohm diode bridge with g_off = 1e-15 S) is refused on every engine (`pwl` SingularError, `trbdf2` / esdirk43 abort at t = 0, `dsed` UnsupportedError at 4.46e-5 s) unless nominals are declared: g_off is below the 1e-14 absolute pivot floor, so the off diode reads as a missing branch. With the voltages and the source current declared the pivot test reads the scaled matrix and all four engines run it, reading the 1 A copy's capacitor voltage within 1e-6. The weak-conductance thresholds of the island finder and the event bands are still absolute. | `python/tests/test_nominal_cap_and_derived.py` (`test_a_microampere_bridge_factors_like_its_ampere_copy`); `python/tests/test_scale_invariance.py`, bridge cells at kz = 1e6 | Declare nominals (`set_nominal` on the nodes and on the source current), or keep g_off at or above 1e-12 S. |

## Devices

| Limitation | Measured | Workaround |
|---|---|---|
| **`res.i` of a PWL diode first checks the diode's recorded mode against its commutation rule.** The current itself is the kernel's probe reading (as are the loss and thermal summaries' currents since 2026-11-30); the check (rule violations, warnings) runs once per result and diode. | 100k-row buck, first `res.i('D1')`: 1.4 ms (0.73 ms the probe evaluation, 0.3 ms the check's array operations), 13 ms at 1M rows; repeat calls 0.7 ms. | None needed; the check is cached per result. |
| **`res.power` / `P_avg` of a resistor, PWL switch or PWL diode is a per-step integral in Python.** Each step integrates `v·i` along the device law from the step's start (the right limit at an event) to its end; the rows' currents are probe readings, the integral between rows is not a probe. | A branch-form switch / diode with `R_on > 0` reports the solved branch current: it moved by ≤ 3.2e-11 rel when the summaries switched to probes. | None needed. |
| **External devices (`add_external_device`) are refused by the exact engine (`dsed`) and `bdf1`.** `dsed` propagates each topology mode in closed form and admits no Newton device; a law known only through `f`, `q` and their Jacobians at sampled points has no closed-form propagator. No sandbox: a model library is native code. Event functions (`n_events > 0`) are refused: no engine locates an external zero crossing yet. A YAML `external_device` loads only a library listed in `allow_native_code=[...]`; inline `code:` is not accepted. | `UnsupportedError(kind='ExternalDevice')` on `dsed` / `bdf1`. | `pwl`, `trbdf2`, the DC operating point and the kernel AC sweep run it (`docs/external-devices.md`). |
| **`add_nonlinear_diode` is retired.** Its law `logistic(κ(v − V_F0))·(v − V_F0)/R_d` sources power for `0 < v < V_F0`. It now raises `RetiredDeviceError` unless called with `allow_non_passive=True` (YAML: `allow_non_passive: true`). | Default parameters, 0.636 V forced: −1.3923 A. 20 V / 1 kHz sine clamp through 10 Ω: `pwl` at `dt = 1 µs` aborts; `trbdf2` RMS 9.634 V against 10.01 V for the PWL and Shockley diodes. | `add_diode(..., V_f=)` or `add_shockley_diode`. |

## Switching helpers

| Limitation | Measured | Workaround |
|---|---|---|
| **A plain Python `step_observer` sees the split instant twice on a `pwl` resume.** The fixed engine primes a resumed run at `t_start` with the resumed state, the label the first run's last call already had (with the state one step earlier). A `MixedDomainBlockChain` skips that call and resumes bit for bit (`test_a_chain_without_a_rate_resumes_exactly`); a bare Python function cannot tell. | One extra call at `t_start`. | Ignore a call whose `t` equals the last one you saw, or wrap the logic in a `PythonBlock`. |

## Sources

| Limitation | Measured | Workaround |
|---|---|---|
| **No behavioural sources.** The controlled sources (`add_vcvs`, `add_vccs`, `add_cccs`, `add_ccvs`, `add_gyrator`) are linear with constant gains; there is no expression source (SPICE `B`, PSIM math block) and no polynomial or table-driven gain. | `spice_to_builder` refuses `B` sources. | A nonlinear law of node voltages or branch currents: `b_extra_fn` or a closed loop. |
| **The table source is a current source only.** There is no PWL voltage source. | `add_pwl_current_source` exists; `add_pwl_voltage_source` does not. | A voltage table: drive a 1 Ω load with the current table and use it through a VCVS (`add_vcvs`), or a `b_extra_fn`. |
| **A controlled source on the fixed engine shows the engine's first-order start** (guide trap 9), like any reactive circuit. | Gyrator (g = 0.01 S) with 1 µF, 1 V through 10 Ω, `dt = 1e-6`: 63.19 mA at 1 ms against the exact 63.21 mA, error `dt/(2τ)`. An identical 10 mH inductor gives the same trace to 1e-9. `trbdf2` is within 1.5e-8, `dsed` within 1e-15. | Halve `dt` and compare, or run without `dt`. |
| `dsed` runs all seven new kinds. | A circuit with every controlled kind: `trbdf2` and `dsed` agree to 1e-7 after 10 µs. Sample 0 differs by design: `dsed` reports the consistent algebraic state, the other engines 0 V. | None needed. |


| Limitation | Measured | Workaround |
|---|---|---|
| **`device_loss_summary` and `device_thermal_summary` have no time window.** Both average the whole record, start-up included. | Bridge of trap 13 (`V_th = 0.7`, `dt = 1e-6`, 0.1 s): the conduction model (`V_f0 = 0.7`, `r_on = 0.02`) on `BR__D1` reads 2.338 W over the run and 0.136 W over 80-100 ms (17.2x). | Apply the model to `res.i(name)` with `p.time_average(t, ..., t_from=...)` (guide 3.4). |
| **`p.time_rms(t, y)` / `np.trapezoid` over the stored samples read a fixed grid's events wrong.** Lines through the samples see no edge, so each hard edge becomes a one-step ramp. Without the restart rule the fixed engine takes the step after a gate edge half under each mask: the edge sits at its midpoint, and nothing in the trace marks it. With `discontinuity_restart=True` a diode event falls inside a step, and `res.times` holds step ends only. The sub-step after it and the next two steps start from the method's quadrature starts (`res.quadrature_starts`), not from the right limit that `with_event_limits` shows. The array form stays as it is. Guide trap 14. | Buck 48 V to 12 V, D = 0.25, 100 kHz, 100 µH, 47 µF, 4 Ω, `g_on` = 1e3 S, switch RMS over 1-2 ms against the exact engine at `dt` = 1e-7 / 5e-8. `time_rms(res.times, res.i(...))`: −6.79e-3 / −3.39e-3; with the rule −9.25e-4 / −4.46e-4. Floating-DC bridge (325 V / 50 Hz, 1 mΩ, C ‖ R, 60 ms), D1 + D2 charge against `∫v_dc/R dt + C·Δv_dc`: `np.trapezoid(res.i(d), res.times)` reads +6.14e-3 / −5.50e-4 at `dt` = 1e-6 / 1e-7 with the rule (−4e-12 / −2e-11 without). The same trapezoid over `with_event_limits(res)` reads +3.25e-4 / +7.9e-7 with the rule (at 1e-6, +9.5e-6 C per turn-on), and +10.5 % / +15.4 % on a boost with 100 nF / 1 nF across its diode (`dt` = T/400): the 700 A right limit at each turn-on collapses in 0.1 ns / 1 ps, and the view draws a line from it to the next row (measured 2026-12-09). | Pass the result: `p.time_rms(res, "i(Q1)", t_from=...)` / `p.time_average(res, "i(D1)")` (= `res.rms` / `res.avg`). Since 2026-12-03 a step that flips a mask without the rule is read as its midpoint jump there. Buck switch RMS: +2.7e-8 / +6.7e-9 with the rule; −9.4e-6 / −4.4e-6 without it (was −6.79e-3 / −3.39e-3 through `res.rms`), equal to `device_loss_summary` for window bounds on stored rows. A bound inside a flip step cuts the jump, and the summary interpolates `i²` there: they differ by up to 4e-5 on a 1 ms window. Bridge charge: −3.4e-12 with the rule against `res.avg("v(p)")` (−6.5e-10 when `∫v/R` is itself a sample trapezoid), −3.9e-12 without. Pinned in `python/tests/test_pulsed_readers.py`. `p.steady_state_stats(res, name, ...)` reads its `mean` / `rms` the same way (an array argument keeps the line through its samples). Not yet: the in-loop recorder on `pwl` without the rule reads the line through a flip step. `with_event_limits` is for plots and peaks, not integrals. On `trbdf2` `res.avg` starts each step at a diode event's right limit (as the view) and the summary at the stored row; the summary is the closer there: the bridge above's D1 + D2 charge +1.3e-4 against +2.2e-4 (KCL), a 230 V bridge's 80–100 ms average diode current +4.7e-4 against +2.1e-3 (exact engine; `python/tests/test_loss_window.py`). |
| **The missed-commutation warning of `res.i` repeats once per call site.** Python's default filter keys on the calling line. | Six reads of one diode from four lines print it four times. | `warnings.filterwarnings("once", message=".*commutation rule forbids")` prints it once. It matches both the "OFF while forward-biased" and the "ON while reverse-biased" form. |

## Importers

| Limitation | Measured | Workaround |
|---|---|---|
| **`add_power_mosfet` (default composite) with `R_d = 0`: `res.i` needs its linear capacitors declared.** Its drain current is the sum of its parts at the internal drain (channel + `C_ds` − `C_gd` − body diode); a linear capacitor's committed current is recorded only on request. | `res.i("Q1")` raises (`UnsupportedError`, also a `NotImplementedError`) naming `record_currents=`; `device_loss_summary` leaves it out with a warning. With `R_d > 0` it is `R_d`'s current, no declaration needed. | `simulate(..., record_currents=["Q1"])` (the device's name declares its `C_gd` / `C_ds`). |
| **`add_power_mosfet(fq_device=True)`'s loss row is `v_DS · i_D` of the external drain / source pins.** The gate-drive energy is not in it, and at a switch event elsewhere in the circuit the device current's right limit is taken as its sample (the device itself is continuous). | `res.i("Q1")` is the drain-terminal current: within 1e-9 of a 1 mΩ sense resistor on `pwl`; on `trbdf2` 2.73e-9 of the peak at a 2e-16 s sliver step (4.35e-9 before the passive level-1 law; bound 5e-9 in `python/tests/test_power_mosfet.py`). | For gate loss, read `res.i("Q1.rg")`. |
| **The level-1 MOSFET's channel is smoothed at threshold and at the saturation knee.** Since 2026-12-03 the law is `K·[s(V_GS − V_T)² − s(V_GD − V_T)²]·(1 + λ\|V_DS\|)` with the softplus `s` of sharpness `kappa`: passive (`i·V_DS ≥ 0`) and monotone in `V_DS` everywhere (the old blend delivered −0.29 mW near threshold). It differs from the ideal square law by up to 0.73·K/κ² at `V_DS ≈ V_OV` and at threshold, and sub-threshold it conducts `≈ K·(e^{κV_OV}/κ)²` instead of 0. | K = 1.43, κ = 15: at most 4.6 mA from the ideal law; 1.9 nA at V_OV = −0.5 V. | Raise `kappa` (the error scales as 1/κ²). |
| **`add_power_mosfet` non-goals:** p-channel, live T_j inside the law (T_j is run-constant), drain inductance and package networks, avalanche, SiC/GaN effects; a table channel (`channel=p.ChannelTable(...)`) is taken at the T_j it was measured at (temperature coefficients refused with it). | - | - |
| **A tabulated channel (`p.ChannelTable`) is inferred below its lowest `V_GS` row and fades above its top row.** A datasheet curve set says nothing below its first curve. Since 2026-12-03 the current falls smoothly from the lowest row to exactly 0 at `t.v_off`: the square law through the two lowest rows at the last `V_DS` point (`√I` linear in `V_GS`), not below 0 V when the lowest row is above 0 V. An all-zero lowest row puts the cutoff at that row. Above the top row the transconductance decays over a third of the top row spacing, so the current saturates. Between nodes the law is monotone in both arguments, so it differs from the earlier interpolation (which was not). | Rows at 4, 5, 6, 8, 10 V (the 4 V row conducts): `v_off` = 3.03 V, `i_D(0 V, 400 V)` = 0 (was −9.9 A). Square-law table (13 rows, 15 columns): largest change between nodes 0.71 A of 173 A; against the square law it samples, 2.76 A (was 2.45 A). | Give the table a row at or below the real threshold (all zeros) to set the cutoff yourself; extend the top row to the gate drive. |
| **A gate transient on `pwl` needs a step that resolves it.** | The 400 V / 10 A double pulse with a 65 ns plateau: 7501 steps at `dt` = 0.2 ns; `trbdf2` takes about 1200. | `engine="trbdf2"`. |
| **VDMOS import: absent capacitances are 0 (LTspice), not ngspice's defaults** (CGDMAX 2 nF, CGDMIN 20 pF, CGS 1.4 nF, CJO 0.5 nF). CJO uses the junction law without SPICE's FC linearisation. | - | Write every charge parameter in the card; `charge="drop"` restores the ideal-gate device. |
| **`spice_to_builder` reads a subset of SPICE.** | `Q` (BJT) and `K` (coupled inductors) raise `NotImplementedError`. A `{...}` expression takes the parameter grammar (no unit suffixes inside the braces). `B` sources raise `ValueError`. `.subckt` is flattened correctly. | Build those parts with `CircuitBuilder` (`add_transformer` for coupled inductors) or a YAML netlist. |

## Machines

| Limitation | Measured | Workaround |
|---|---|---|
| **Native machines: DC machine, PMSM and induction machine are solved in the matrix; the observers are not.** `b.add_dc_machine`, `b.add_pmsm_mna`, `b.add_induction_machine_mna` are MNA-native on `pwl` and `trbdf2`; `p.add_pmsm`, `p.add_bldc`, `p.add_induction_motor` are explicit observers on `pwl` only (first order). The DC operating point holds a machine's speed and angle at `omega0` / `theta0` (no torque balance; a speed or angle node another device drives is refused by name); the PMSM and induction machine have no AC-sweep stamp; `dsed` refuses them (speed-dependent, not LTI between events). No machine model is validated against measurements: the tests check analytic limits of the equations and independent ODE integrations. | DC motor observer, sine drive, speed error 13.6 % at `dt` = 100 µs (6.6 / 3.2 / 1.6 % at 50 / 25 / 12.5 µs: first order, the forward-Euler speed and the previous step's back-EMF; the same with the release options; the observers warn `DeprecationWarning`); `add_dc_machine` 0.48 % (second order). Induction machine free acceleration: 1.0e-5 of synchronous speed at 20 µs on `pwl` with `discontinuity_restart=True`. | Use the native machines; halve `dt` to check an observer run. On `pwl` pass `discontinuity_restart=True` for a three-phase start (first order otherwise). |
| **Flux-map PMSM: DC point only at rest, no YAML form, defined on its grid plus a 10 % band.** `p.FluxMapDQ.from_tables` fits one co-energy spline to both flux tables (reciprocal by construction) and `b.add_pmsm_flux_map` stamps it on `pwl` and `trbdf2`. The held-mechanics DC point refuses `omega0 != 0` by name (the stator law is nonlinear in the current when spinning); `yaml.emit` refuses the map; the law is defined on the grid plus 10 % of each axis span (checked positive definite there; an accepted state outside is refused by name, Newton iterates pass through a smooth unmeasured extension). Reciprocity is judged from the tables' cross derivatives (central differences). The induction machine has no saturation. | Synthetic cross-coupled map: reciprocity defect 0.19 % (reciprocal, 1 A grid), 9.1 % with λ_q × 1.1 (refused at the default 2 %). | Tabulate the whole operating range; start a flux-map machine from zero state or at rest. |
| No `components()` entry for a composite machine as a whole (its sub-elements are listed). | — | — |
| **Sensorless observers near zero speed.** `SlidingModeObserver` and `FluxMRASObserver` (and their YAML chain adapters) read the back-EMF, zero at standstill: the showcases run I-f below 10 % (PMSM) / 5 % ± 1 % (IM) rated, and the PMSM I-f start needs the rotor parked at a known angle. | SMO angle error > 18.2° at \|ω\| ≤ 7.5 % rated; I-f start fails from θ_e = 160°; hand-over torque steps up to 55 % rated (`run_pmsm_foc_sensorless_smo.py`). | Hand over above the lost band. |

## Passives

| Limitation | Measured | Workaround |
|---|---|---|
| **The π-section line overshoots an ideal step by 27 % at any section count.** `b.add_transmission_line(model="pi")` (the default) is a lumped ladder. `model="bergeron"` is the exact travelling-wave line ([Transmission line](transmission-line.md)). | 50 Ω, 100 ns, source-matched, open end: far-end peak 1.271 V with 50 sections (exact 1.000 V). With a 20 ns edge and `recommend_line_sections` (55) the peak is 1.046 V. A property of the lumped ladder, not of the integration: `pwl` at 25 / 12.5 ps, the release options and `trbdf2` all give 1.2713 V; 10 / 200 sections 1.2635 / 1.2733 V. | `model="bergeron"`. |
| **Bergeron line: the variable step does not estimate the line's interpolation error.** On `trbdf2` the step is capped at τ and set by the reactive states; a feature recorded at one end is landed a delay later at the other, but nothing refines a smooth wave below the step that first recorded it. `esdirk43`, the exact engine, dsed, bdf1 and `periodic_steady_state` refuse the line by name. | A resistive circuit with a 100 ns line driven by a 3.3 MHz sine: 6.6 mV error on 0.5 V at any `rtol`. | Set `dt=` (the step ceiling) to resolve the waves, or use `pwl` with τ a multiple of `dt`. |
| **`rac:` takes ladder cells only.** YAML `transmission_line` is the Bergeron line (`model="pi"` is Python only). `rac: {R_dc, L_hf, R: [...], L: [...]}` is read; an `(f, R_ac)` curve is refused by name (fitting needs Python). `nonlinear_capacitor` takes `law:` or `dc_bias: {v, C}` (no residual check: `dc_bias` points become knots as given). An unknown key of an older type is ignored with a `UserWarning` naming the device and the key; keys inside its `windings:` / `secondaries:` entries are not checked. | — | Fit with `p.passives.fit_rac_ladder` / `fit_mlcc_dc_bias` in Python and write the cells or the table. |
| One ESR value (no frequency dependence), single-pair line (no coupled three-phase cable). The DC-bias capacitor is a Newton device (`pwl` / `trbdf2` and the AC sweep, linearised at the DC point; dsed and bdf1 refuse it by name) and integrates the small-signal curve: no hysteresis, no ageing, no temperature. | — | Read ESR at the switching frequency; fit `R_ac(f)` of windings with `fit_rac_ladder`; the MLCC curve with `fit_mlcc_dc_bias`. |
| **A capacitor's `res.i` is the committed companion current, which the trapezoid can ring.** `res.i(C)` (with `record_currents=[C]`) is the current the integrator committed: KCL holds at every row (at a solved row 0 it reads the current that closes KCL there, from the row's solve: 20 V through 5 Ω onto 1 nF reads 4 A in both the resistor and the capacitor; before 2026-12-03 it read the start companion's 0 A; a row 0 that keeps the given vector still reads the start companion), but a capacitor whose time constant is far below `dt` (a small capacitor on a switching node behind an ideal switch) alternates sign step by step on `pwl`'s trapezoid; the voltage is right. A property of the trapezoidal rule, not of the reader: it is A-stable but not L-stable, so a mode with `dt` ≫ τ is multiplied by ≈ −1 per step; the current still carries the exact charge of each trapezoid step (`(i_k + i_k+1)·h/2 = C·Δv`). On the restart rule's three steps after each edge (on by default) the trapezoid taken over the stored samples is not the step's own quadrature: it misses that step's C·Δv by an h³ term (buck, 47 µF, `dt` = 1e-7: at most 8.3e-14 C, 1.2e-7 of the largest per-step C·Δv; 8× smaller per halving of `dt`; KCL holds to 7e-12 A), which over a whole 0.2 ms run leaves the integral 5.1e-12 C (5.6e-9 relative) short of C·Δv; with the rule off it equals C·Δv to 6e-21 C. A reporting mismatch, not a charge error: the stored charge C·v is consistent. For averages and energies use `res.avg` / the loss summary, the supported route. A trbdf2 snapshot taken on a gate edge resumes with the post-edge rate at row 0 (the stored state is the left limit). | Buck, 2 nF on the switching node (τ = 2 ps), `dt` = 0.2 µs, over 1–2 ms: rms 0.274 A on `pwl` (the sign flips on 4900 of 5000 steps), 2.4e-7 A with `discontinuity_restart=True`, 1.3e-5 A with the release options (restart rule and event split); `C·dv/dt` (`res.derived.i_smooth`) 0.024 A. Over the start-up (0.1–0.3 ms) 0.69 / 0.049 / 0.011 A. The exact current is ≈ 0 between edges and a 4.8e-8 C impulse at each edge (re-measured 2026-12-02). Edge resume: row 0 −0.099 A against 0 A. | `discontinuity_restart=True` or `engine="trbdf2"`; `res.derived.i_smooth` for the smoothed derivative. |
| **After an impulsive start, `pwl` on its default options rings a source current or an inductor's node voltage at ±(2C·ΔV or 2L·ΔI)/dt every step for the whole run, with no record or warning.** A declared state that contradicts a source (a source across a capacitor at another voltage, a current source in series with an inductor at another current) is a jump at `t_start`; the default trapezoid does not restart there, so the algebraic variable the jump drives alternates sign each step and never decays (an unresolved mode, multiplied by −1 per step). The states are right and the trapezoidal average is within 1 %; an RMS over the rows is not. `discontinuity_restart=True` (alone or with the release options) records the jump (`capacitor_loop` / `cut_set`, the exact engine's dW) and is exact from row 1. Separately, row 0 of a node reached only through the current source and the inductor reads 0 V on `pwl` and `trbdf2` even when the start is consistent (its voltage needs di/dt, like the coupled windings above). | Against `dsed` by time, `dt` = 1e-7, 1.2 ms (re-measured 2026-12-04 on 82380472). 10 V across 1 µF at 0 V ‖ 10 Ω: i(V1) −201 / +199 A alternating to the end (exact −1 A), RMS 200 A, trapezoidal average −1.008 A; restart, restart + split, or a consistent IC: −1 A, error 1e-16. 1 A in series with 1 µH at 0 A into 1 Ω: v(m) −21 / +19 V (exact −1 V), RMS 20 V; restart, restart + split, consistent IC: −1 V from row 1 (row 0: 0 V). | `discontinuity_restart=True` or the release options; or declare ICs that agree with the sources. |
| **ESL resonance on the fixed step.** `esl` in series with `C` resonates at `1/(2π√(esl·C))`; a fixed step that does not resolve it rings at the Nyquist rate. A property of the trapezoidal rule (its amplification tends to −1 for an unresolved mode: it barely damps it), on any option set. | 10 µF, `esr` 5 mΩ, `esl` 5 nH (712 kHz, ζ 0.34) behind 10 mΩ, 1 V step, against the closed form: at `dt` = 1 µs the trapezoid damps the mode by 0.77 per step for the exact 0.22, error 1.4e-2 V after 10 µs (8.2e-2 peak); with the release options 7.9e-3 (4.4e-2); `dt` = 70 ns (period / 20) 8.6e-7 (1.8e-3); `trbdf2` 2.3e-8 (6.2e-5). | `dt <= 1/(20·f_res)`, or `engine="trbdf2"`. |
| **A winding with an `rac=` ladder cannot be coupled.** `add_inductor_coupling` refuses it with `UnsupportedError` (feature `rac`): coupling the main inductor alone would leave the cells' flux uncoupled. | — | Couple windings built with `esr=`, or use `add_transformer`. |

## Magnetic networks

| Limitation | Measured | Workaround |
|---|---|---|
| **No fringing and no core-shape library.** `add_air_gap` is `P = μ₀·A/l` on the given area; every section takes its own area, length and permeability. Shipped parameters are synthetic. | — | Enlarge the gap area by your fringing factor; enter the sections of the core yourself. |
| **Rate-dependent loss is eddy loss only, and not validated against measurement.** `add_magnetic_resistance` gives `R_m·(dΦ/dt)²`, `add_hysteretic_permeance` the Jiles-Atherton loop and `add_excess_loss` Bertotti's `c·sign(u)·\|u\|^½`, linear below the flux rate `eps` (sine loss (3/4)·(eps/Û)² below the square-root law; the exact engine refuses it by name). `fit_core_loss_elements` maps loss data to `R_m` and `c`; a fit is not a validation. | — | `add_hysteretic_core_inductor` for one flux path; Steinmetz / iGSE after the run. |
| **DC operating point: a saturable permeance on a node reached only through permeances is refused by name** (its flux row needs the Newton DC refresh). Linear permeances get flux rows (per node, or per group joined by magnetic resistances and winding ports); the DC flux is solved from zero. | — | Start the transient from zero or from `initial_state=` (tutorial 09). |
| `set_initial` takes a linear capacitor or permeance, an inductor or a voltage source only; any other device (a saturable permeance, a resistor) raises `ValueError` naming it. | — | Write a saturable permeance's MMF into `initial_state` at its node. |
| A saturable permeance runs on `pwl` and `trbdf2` only; `dsed`, `bdf1` and the AC sweep refuse it by name. | — | Linear permeances run on every engine. |

## Found by the examples audit (2026-11-13)

Reproducers are in `probes/` (run them against the tree to re-measure);
each example affected says so where it prints the number. Fixed since
the audit (see the CHANGELOG): the `pseudo_trans` divergence,
`run_transient_adaptive` reading low, the forward-Euler induction-motor
flux and `run_ac_sweep` reading inside the start-up. The `b_extra` sign
and the moving `branch_var_id_for_*` index are contracts, documented in
`simulate` and `docs/api-reference.md`.

| Limitation | Measured | Workaround |
|---|---|---|
| **`device_loss_summary` on `engine='trbdf2'`: the stored-charge kinds' step after a gate edge is the trapezoid from the pre-edge row.** TR-BDF2's step after a gate edge starts at the edge under the post-edge mask; switches, PWL diodes, resistors (since 2026-12-02), Shockley diodes, the static Newton kinds (level-1 MOSFET / IGBT) and branch-form ideal elements (2026-12-03) read it from its end values. The kinds read through `res.i` (Lauritzen diode, an IGBT with a tail, the f/q power MOSFET, nonlinear capacitor) still take the trapezoid from the pre-edge row there. Owner: `python/pulsim/losses.py`. | Buck 48 V → 12 V, the device in series with the switch, 1–2 ms, `dt = 5e-8`, against the fixed engine with the restart rule: Lauritzen `i_rms` within 5e-8 (TR-BDF2 takes tiny steps at its edges); the other stored-charge kinds not measured. Shockley `i_rms` −1.35e-4 → +2.3e-5 with the end values (the switch's own +2.3e-5). | `engine='pwl'` with `discontinuity_restart=True`. |

## Older entries

[`KNOWN_LIMITATIONS.md`](https://github.com/lgili/Pulsim/blob/main/KNOWN_LIMITATIONS.md)
at the repository root was written for 1.3. It covers the schematic
renderer, MMC, M3C, the sparse LU and LiveScope, and it was not
re-verified for this page. Its 2.0 engine section covers the
`h_min` stall and the floating-subnet abort above.

The library follow-ups are tracked in
`openspec/changes/add-ai-usage-guide/tasks.md`, section 12.

## `res.avg` of a DCM switch node on plain trbdf2

On plain `trbdf2`, `res.avg` of a DCM converter's switch node reads 1.5e-4 low against `dsed`
(16.6659 V against 16.6683 V on the buck of `test_pwl_dcm_turn_off_right_limit`; +7.4e-5 on a
DCM boost). Measured cause: after each diode turn-off the engine stores its probe 1e-10 s past
the instant (v(sw) 0.046 V under v(out)), and the next stored step draws a 1 us line from that
row: -2.2e-8 V*s per period, the whole gap. The in-loop `Recorder` receives the stored right
limit, so its window and `period=` statistics are the closer reading (16.668373 V, 2.4e-6 from
`dsed`; DCM boost 11.99997 V against 11.99999 V; `period=` statistics within 2.6e-6).
Two cures were measured and
withdrawn on 2026-12-19: dropping the probe row broke 13 tests that depend on it and moved the
PSFB reading away from `dsed`; reading the row as the right limit in `res.avg` moved 15 of 18
changed `trbdf2` readings away from `dsed`, because on circuits with real fast dynamics that row
carries them. Measured 2026-12-18 and 2026-12-19.

## esdirk43 light-load bridge: a missed early recharge (1 mV droop)

Cured in [Unreleased]: at R 1e6 / 1 mF every recharge is taken on 61 of 61 round-off
draws, and the window's charge and loss are within 4e-4 of `dsed`. Measured 2026-12-29, the
grounded bridge takes every recharge at 1 mF and 10 mF; a bridge whose source floats, tied to
ground by 1 MOhm, still misses recharges (see "On default options: light-load diode-bridge recharges
on `trbdf2`").

## Forward converter without a reset path: pwl device losses

On `pwl`, a circuit where an inductor current is forced through a switch's or diode's
off-conductance (no clamp, reset winding or snubber: a megavolt spike decaying in L*g_off)
books that cut's energy whole to the switch. The total is right only when dt is >= ~50x or
<= ~0.1x that time constant, and the split between devices only at the fine end. On the
benchmarks' `forward_converter` (L_m g_off = 2e-10 s) at dt 1e-7..2e-8 the total is right
(8.176 W) but the rectifier's 1.12 W is booked to the switch; at dt 4e-9, 2.17 W of 8.18 W
(27 %) is missing. Voltages and currents are right at every dt, and buck, boost and the
unclamped flyback with the same devices close their balance. 3.1.0 behaves the same. The
impulse-energy warning says so. Add the reset path, clamp or snubber, or read losses from
`engine='trbdf2'` (balance closed to 1e-3 W at default tolerance). Measured 2026-12-18.

## Round-off-decided refusals (measured 2026-12-18)

- `pwl` on the hysteretic-primary full bridge at dt 1 ns refuses on 16 of 24 round-off draws
  (the consistent restart cannot carry a Jiles-Atherton core's flux jump); 4 ns and 2 ns run
  on every draw. No other engine runs this circuit, so its step error is known only by
  extrapolation (2.6e-4 V at 4 ns).
- `dsed` on `active_clamp_forward` refused on 20 of 61 round-off draws
  (`DiodeModeInconsistentError`, D_fw ON at -11.5 mA at 0.639 ms). Fixed by the wave 41
  exact-engine changes: re-measured 2026-12-19 with the same method (the esdirk43-against-dsed
  readings test in `test_interval_means.py`, seeds 0..60), 0 of 61 draws refused on the new
  build, 20 of 61 on the build before those changes with the fuzz plugin of 2026-12-18 (a
  running RNG), and 0 of 61 against 16 of 61 with the current plugin (a hash of each value).

## pwl gate ramps beside a Shockley freewheel diode

On `pwl` with a Shockley freewheel diode, per-edge switching energies are within about 1 % for
most ramps and up to 3.3 % off for the shortest, at the default `max_dt_halvings = 6` (64
uniform pieces per step that touches a gate ramp). The error is the piece count alone: a
level-1 MOSFET on a 2-step ramp turns its current off within about 0.84 ns of a 10 ns step,
5 of the 64 pieces, and the reading moves with where the ramp sits on the grid (-2.69 % to
-3.51 % over a 20 ps shift). Oracle: `trbdf2` at rtol 1e-8 (rtol 1e-10 agrees to 0.04 %, and
`pwl` at dt/4 converges onto it), half-bridge leg 100 V / 10 A, dt 10 ns, windows ending on the
grid, ramps of 2, 3, 4, 8, 16 and 64 steps. Worst cell per family, and the Newton iterations of
a 12 -> 34 V boost at dt 10 ns / 50 ns (3.1.0, without sub-steps: 45,150 / 10,299, with its
average output 2.3e-4 / 2.8e-4 off the oracle against 1.9e-6 today):

| `max_dt_halvings` | MOSFET | IGBT default | IGBT kappa 100 | IGBT V_T 12 | boost iterations |
|---|---|---|---|---|---|
| 6 (default) | 3.33 % | 1.09 % | 1.10 % | 2.16 % | 105,942 / 35,143 |
| 7 | 1.21 % | 0.54 % | 0.22 % | 1.04 % | 162,363 / 57,162 |
| 8 | 0.25 % | 0.11 % | 0.09 % | 0.19 % | 273,871 / 100,679 |

Set `max_dt_halvings = 8` where per-edge energy on short ramps matters. Values of 11 and above give the pieces of 10 (1024). The same leg with a PWL diode stays within +0.50 % at the default. An
`add_power_mosfet` with `fq_device=True` (external law) gets no sub-steps. Measured 2026-12-18
and 2026-12-19.

## A non-passive diode law has more than one operating point

A diode declared with `allow_non_passive=True` whose blend makes it deliver power while forward
biased has three operating points over a range of source voltage whenever the series resistance
outside the diode is more than about 10 times its on-resistance (the cap-less 400 V / kappa 20
rectifier of the dt-retry tests: three roots for -69 V < v_ac < 0). Every sample the engines
return there is an exact, stable root of the stated law, but which root depends on the solver's
history: after each turn-off the conducting branch is carried until it ends (v_ac = -68.98 V),
so samples read 10.7 / 40.8 V (8.4 / 8.6 ms) and 30.8 / 60.8 V (25.2 / 25.4 ms) away from the
physical OFF root. The same on `pwl`, `trbdf2`, every dt, and 3.1.0. No warning fires. The
device is refused unless `allow_non_passive=True`. Measured 2026-12-19.

## trbdf2 diode bridge: one extra diode event on some round-off draws

On the light-load diode bridge of the counter gate, round-off decides which diode of a series
pair turns off first, and the other is then held until its leakage reaches the turn-off band:
one more diode event (20 for 19). Re-measured 2026-12-19 after the band was kept across
unrelated mode changes, with the counter gate's `diode_bridge_rectifier` cell over fuzz seeds
0..60: 11 of 61 draws with the current fuzz plugin (a hash of each value; the build before the
wave 41 changes gives the same 11 seeds), 8 of 61 with the plugin of 2026-12-18 (a running
RNG). The "2 of 61" given here before was not reproduced with either plugin. The output
matched `dsed` to 1e-6 V on the draws checked before; not re-checked on these.

## trbdf2: a snapshot pickled by an older version resumes late near a current zero

Snapshots taken on this version hold each diode's turn-off band, and a resumed run turns the
diode off within 1.1e-10 s of the continuous run. A snapshot pickled by an older version still
loads but has no band: taken shortly before a light-load diode's current zero, it resumes with
a late turn-off (up to a whole half-cycle, 1.0 ms at 1 kHz). Take the snapshot again on this
version, or resume away from the current zero. Measured 2026-12-19.

## trbdf2: a diode turn-off just after a gate edge that closes a capacitor loop can be microseconds late

On `trbdf2` and `integrator='esdirk43'`, when the gate edge that drops a load also closes an
ideal switch across two capacitors, the diode recharges the shared capacitance in picoseconds
and the first step after the edge is too long to resolve that. If the diode is already
reversed at the end of that step, the turn-off is recorded at the step's end: up to 2.2 us
after `dsed`'s instant, with the half-cycle average up to 4.5e-3 off (half-wave rectifier,
1 V, 1 kHz, 1 pF output, 100 pF switched in 1 us before the current zero). Before
[Unreleased] the same cases were up to 246 us late. Also measured, and the same before and
after:

- 100 pF switched in 100 us before the zero: the diode turns off 1 to 2 ps after the edge and
  back on 9 to 18 ps later (`dsed` has no such pair; `esdirk43` at `rtol=1e-6` has two); the
  average is 1.7e-5 off. On `trbdf2` at `rtol=1e-6` no turn-off event is recorded at all,
  with the same average.
- 10 pF, 10 ns before the zero, `esdirk43`, `rtol=1e-6`: no turn-off event is recorded,
  although the average is right (2.6e-6).
- A run resumed from a snapshot taken 1 to 10 ns after such an edge (1 pF + 1 pF, 1 us before
  the zero, `rtol=1e-6`) still turns off 247 us late (average -0.476 V against -0.318 V).
  The resumed run re-decides the reversed diode as off at its start and then reads it from
  the capacitors' history of the on state, which turns it back on with no event recorded.
  Not fixed. Take the snapshot before the edge.

The same drop with no loop (one output capacitor) is right. Workaround: `engine='dsed'`.
Measured 2026-12-19.

## Flyback rectifier diode loss: the three engines book the turn-off collapse differently

On the flyback reference (off conductances 1e-6 S, no snubber), each switch turn-off collapses
the leakage energy into the off conductances in about 0.1 ns. Solved in closed form (the two
coupled windings loaded by the off conductances and the diode's PWL law), the rectifier diode
dissipates 1.3962 W in that reverse spike plus 0.0478 W in conduction, 1.4439 W, and the
switch 25.023 W.

- `trbdf2` reports 1.4443 W in the diode (3e-4 relative).
- `dsed` reports 1.44396 W in the diode and 25.0228 W in the switch: it cuts the collapse
  where the rectifier opens (19.3 ps in) and splits each span between the devices that
  carry it. Before 3.2 it booked the whole collapse to the switch and read 1.4091 W in the
  diode (-2.4 %).
- `pwl` reports 0.048 W in the diode, its conduction alone, and books the collapse (26.35 W)
  as impulse energy that is not split per device.

What stays open on `dsed`:

- The split is exact only where every diode keeps its law along each cut span and along the
  rest of the collapse (diodes that open in turn are cut in turn, up to 8). Elsewhere the
  cut is booked whole to the switch and the `impulse_energy` warning names the devices.
  Branch-form (`R_on = 0`) diodes never take a share: an ideal-diode flyback books the
  whole cut to one device, as before.
- A flyback with three windings (a bias winding with its own diode): the switch / bias-diode
  split is 5.2e-3 W off the exact value, with no warning (it was 10 W off before the split).
- A flyback with two secondaries at `g_off` 1e-6 / 4e-6 S: the second rectifier (about 1.5 W)
  reads +5.3e-4 / +7.7e-4 W off over the first 0.1 / 0.2 ms (+4.4e-4 / +3.3e-4 W before the
  split); it is 7 times closer than before at 0.4 ms and 41 times at 1 ms (6.56e-4 against
  2.7e-2 W).
- Peaks right after a collapsed transient: the row stored at the event instant is the state
  `dsed` keeps once the fast transient is removed, not a value the circuit passed through.
  On the flyback reference the rectifier current really reverses 19.3 ps after the
  switch-off and peaks at 0.5284 A; `max i(T1.s)` reads 0.59 to 0.60 A depending on the
  run (0.56 to 0.57 A before 3.2) and the drain peak 0.59 to 0.60 MV (0.56 to 0.57 MV
  before; 19.2 MV at the cut instant in the exact solution).
  From 40 ps on the stored rows are closer to the exact waveform than before (0.047 A
  against 0.070 A).
- Losses on a run with a step cap `dt`: a mode that decays within one step is sampled
  after each event, so the flyback reference at `dt=1e-9` reads 1.444102 W in the diode
  (1.443956 W without `dt`; it read 1.645 W). A circuit with no diode at all
  (a switch charging 30 nF through 1 Ohm at `dt=1e-7`) now reads its resistor loss within
  7e-8 (it read +11.8 %; measured 2026-12-29). Not covered: `dt_out` grids, which still draw
  such a tail as one chord. Read losses from a run without `dt`, or with a `dt` well below
  the fastest time constant that carries loss.
- A negative share (a correction of the sampled conduction) is a negative heat deposit at
  the event instant in that device's thermal node (the two-secondary flyback's second
  rectifier: shares down to -9.25e-6 J over 1 ms); the energy over a run is right. `dsed` refuses a thermal junction on the circuits where this happens, and
  the forward converter still refuses `set_device_losses` on `dsed`.

Measured 2026-12-20.

## `dsed`: a long run without `dt`

A flyback with an RCD clamp, run on `dsed` without `dt`, used to lose clamp-diode
turn-ons when the run got longer (coupling 0.999, 200 us: about a quarter of them). It now
finds the turn-ons of a `dt=1e-9` run, also when each part value is changed by one part in
1e12 (coupling 0.9999, 50 us: 61 of 61 runs give the same 48 events). What is still off:

- Rows, memory and reading time. Such a run stores a row for every clamp ring, about 1e10
  rows per simulated second, and reaches the 2-million-row budget (at 165 us of the 200 us
  run). Readings after that point are right (clamp-diode loss over the last 30 us
  1.0387e-3 W, as `dt=1e-9`), but reading that result peaks at 2.4 GB (process size;
  1.9 GB for five readings, 0.98 GB after the run; 2.7 GB for the readings before wave 65)
  and takes 30 s for five readings (42 s before) plus 13 s for a loss summary.
  `dt_out=1e-9` gives the same trajectory in 201,000 rows.
- A half-bridge LLC with two fast modes (the standing battery's, 0.5 ms) stores 599,000
  rows where it stored 77,000: the old rows missed real rings (the line between them read
  a 400 V node 24.6 V off), so the rows are the price of a stored waveform within
  `output_rtol`. The run takes 9–12 s for 3.1 s; reading 12 probes takes 15 s (48 s before
  wave 65, 0.33 s at 77,000 rows): one exact pass over every row (about 6 s) and the
  interval means (about 4 s) on the first reading, 0.3 s for each later one. A loss
  summary takes its own pass (8 s). The memory in use peaks at 705 MB while reading (757 MB
  before) for 197 MB after the run (malloc heap); the exact products kept for the readings
  hold 129 MB. Pass `dt_out`, or a larger `output_rtol`, when the rings do not matter.
- Of 23 circuits run at 1, 4 and 20 times their length, the two DCM boosts refused as
  "chattering" at 4 and 20 times and the DCM flyback with coupling 0.9999 that missed every
  other 24 ps rectifier turn-on from 182.5 us on now match the `dt=1e-9` run's event count
  (wave 66). A diode that conducts on every period of a fast ring costs one event per
  blip, and the output rule samples the ring about 440 times per period (its
  `output_rtol` promise): a run without `dt` that follows a ring of period at most
  1e-3 of `dt_max` (10 ns by default) stops with `ConvergenceError` (`kind="max_steps"`,
  naming the diode and its period) once it has stored 1.5 million rows (about 650 MB),
  but only if one diode has fired 33 times inside `dt_max`/100 in that run (the test
  earlier releases refused as "chattering"); the row count stops no other run, however many
  rows it stores (snubbed boost 20 nH / 50 pF, a 6.3 ns ring, 130 us: 9021 events as
  `dt=1e-9`, 1.60 million rows, 670 MB). Of the review's 102 circuit runs (2026-12-28) 8 stop there, all refused as
  "chattering" before wave 66, 4 of them with readings that matched `dt=1e-9` on the
  way (flyback, coupling 0.999999; DCM boost with a 300 MHz ring); the DCM boost at 20
  times its length (2.1 million rows) stops there too. Pass `dt` (the `dt=1e-9` runs
  store 50,000-110,000 rows) or `dt_out` (same events, fewer rows). Reading a result of 1.5 million rows still
  takes about 1.2 KB per row for one `res.avg` (2.4 GB at 1.86 million). A 500 MHz half-wave rectifier with a 1 ps
  output time constant is refused by the end-of-run diode-law check (its turn-off is
  degenerate: the capacitor current cancels the diode's while the source still reads
  31 mV), also with `dt=1e-11`; use `engine='pwl'` or `'trbdf2'`.

- A break that only grazes its threshold (an overshoot of 5.7e-12 V on a ramp under a
  fast ring) is found 2.0 to 3.6 ns late at 3 of 17 run lengths; it changes no state.

Compare the event count of a long `dsed` run with a `dt` run when a diode conducts in
short blips on a fast ring. Measured 2026-12-27. Wave 67 (2026-12-28): two scan starts
that lost such blips on long steps are fixed (the review's four lossy runs now take the
`dt=1e-9` count). Wave 68 (2026-12-28): the forward converter with coupling 0.99999 and a
snubber, refused by the end-of-run diode-law check without `dt` (its first 1.28 ns
rectifier half-wave sat inside the first 3.9 ns scan interval after a start just past the
threshold), now runs with the `dt=1e-9` run's events (12150 over 100 µs, 1124 over 20 µs,
13232 over 200 µs).

A half-bridge LLC with body diodes and 1 nF snubbers across the rectifier diodes (the
standing battery's `llc`, 0.5 ms) was refused on `dsed` by the end-of-run diode-law check
("D3 ... is ON while carrying -2.68e-01 A at t = 1.458e-04 s"): at D2's turn-on the mode
guard judged the settled mode 100 resolutions ahead, saw D3 forward-biased there and let
the complementarity selection turn D3 ON with D2, 1.064 ps before D3 reached V_f. Wave 70
(2026-12-29): a repair that only adds diodes whose predicates have not crossed (each
clearly inside its OFF law at the event and one resolution later, on the settled mode's
own trajectory) is left to the diode's own crossing (`diagnostics["mode_guard"]["deferred"]`).
The battery case runs: average output over 0.4-0.5 ms 24.948255 V (`trbdf2` at rtol 1e-6:
24.948185 V, `esdirk43` at rtol 1e-6: 24.948244 V); over 120-147 us 31.7834449 V against
`trbdf2` at rtol 1e-8 31.7834923 V (the full 0.5 ms at rtol 1e-8 stores more rows than
2.6 GB holds). The same repair made an event depend on the run length (forward converter,
k = 0.99999: D3's turn-on, 4.7 ps after the clamp diode's, was merged into it in runs
shorter than 9 us and in none of the longer ones, because the guard's horizon follows the
run length); runs of 4.5 to 20 us, with and without `dt=1e-9`, now locate both events.
The guard still repairs where the complementarity selection removes a diode or where the
violation is read on the held state or an impulse (93 repairs in the battery LLC run).

A `dsed` start that discards a declared capacitor voltage (a capacitor across a switch
that is ON at t = 0) books the jump's charge and energy to that switch and warns once;
the jump's peak current is in no row, so `max i(S)` from t = 0 reads the conduction peak
(2.9 A on `llc_half_bridge_zvs`, where `pwl` and `trbdf2` read 4e5 A). A start jump that
also moves an inductor current by more than 1e-9 of the jump's energy, or that no ON
switch carries, keeps a record without devices and its loss stays out of the per-device
readings.

The passive-mode check (a reduced state equation that creates energy is refused by name)
reads only circuits of sources, R, L, C, transformers, switches and diodes, and only an
error that creates energy: a wrong matrix that happens to dissipate (the 2026-12-21 LLC
defect put -116 S as often as +116 S on the capacitor's row) passes it.

On `psfb_full_bridge_zvs` the rectifier diodes' currents obey KCL on the stored rows to
1.3e-11 A (2.11e-3 A before 2026-12-29, 3.29e-3 A in 3.1.0: the rows of a mode whose
recovery map holds entries of 1/g_off are now summed without rounding error). What is left
on those two diodes against `trbdf2` at rtol 1e-9 and the 40-digit solution: `i_peak`
19.89650 / 20.33174 A for 19.89652 / 20.33177 A (2.2e-5 / 2.9e-5 A low: a peak is the
largest stored row, and the output rule's rows bracket it 0.5 ns away; `dt=1e-9` reads it
within 9e-6 A), `i_avg`, `i_rms` within 2.1e-7 A, `P_avg` within 5e-9 W. The exact sums
cover every mode whose map can lose digits (Skeel's condition of the algebraic block past
1e-12 / u), and the stored rows, the right limits, the readers, the in-loop recorders, the
control ticks and the loss port; the guards and the propagation read the plain map, so an
event time of such a mode still carries the plain sum's rounding (event times are the same
to the bit as before the change). Not a row sum: with three inductors in series through two
ON diodes (a node group held by no conductance at all), the stored states themselves miss
the group's constraint I(L1) = I(L2) by up to 3.1e-6 A (mean 1.8e-6 A; `trbdf2` 2.5e-11 A),
so a diode current read from those rows misses KCL by 1.5e-6 A; measured 2026-12-30, open.
At the commutation instants of the same circuit 19 stored rows read both inductor currents
0 with 5.3 mV across the ON diode (a 5.3 A miss; the same in 3.1.0-era builds), open.

`dsed` against 3.1.0, in instructions per whole `simulate()` call (3 interleaved rounds,
2026-12-30, spread below 0.5 %; the 53 standing battery cases and
`three_phase_diode_rectifier`, 47 run on both with the same events and rows except three
whose results changed since): 38 are within 1.03x or below (a ZVS half bridge 0.85x, the
three-phase rectifier 0.86x), nine above: a snubbed boost 1.11x, a MOSFET leg 1.08x, a
flyback 1.06x, a snubbed buck 1.05x, a half-wave rectifier at 100 kHz 1.05x, a diode
clamp behind 1 GΩ 1.05x, three at 1.03-1.04x. Two references cost more: `flyback_converter`
1.41x and `cl_buck_pi` 1.31x (with 2.5 % and 5.5 % more stored rows), not yet traced. The
exact row sums of every digit-losing mode cost at most 0.6 % on these cases. What is known
to be left is the output rule's check of each mode against the flow's first call (one
complex exponential and division per mode and stored row once the flow outlasts the mode's
half-life), added on 2026-12-19 so that ten paralleled bridges no longer hit the sample cap.

## `dsed` losses on an output grid

With `dt`, `dt_out` or `output_rtol=0`, `dsed` follows the trajectory of the run without a
grid and reads losses, averages and RMS values from the exact flow between rows (forward,
flyback, buck, synchronous buck and three-phase inverter references: device losses within
7e-4 with `dt`, 6.6e-7 with `dt_out`). What is still off:

- Which probe expressions are exact between rows: one reading (`"i(L)"`), its RMS, a sum
  or difference of readings with constant factors (`"v(a)-v(b)"`), and a product of two
  readings with an optional leading sign (`"v(a)*i(b)"`, `"-v(a)*i(b)"`). Any other
  expression of several readings (`"v(a)*i(b)*i(b)"`, `"(v(a)+v(b))*i(c)"`, a quotient)
  is read from three points per row interval: off by up to 9e-6 on the references, and it
  warns where it differs from the line between the rows by more than 1e-3.
- `device_loss_summary` splits a collapsed transient by its own rule, so a switch's
  `P_avg` can differ from `res.avg("p(S)")` while the entries still add up to the source
  energy (synchronous buck, high-side switch: 2.86e-3 W in the summary, 4.31e-3 W from
  `res.avg`); when two switches of a full bridge turn on at the same instant the whole
  collapse energy is booked to one of them (3.37e-3 W and 1.27e-3 W for two equal
  switches). With or without a grid.
- Branch-form circuits (`form: branch`) keep the old collapse with `dt` /
  `output_rtol=0` (a branch-form voltage doubler is 1.5e-6 V off the exact state after
  events).
- Critical damping: a mode at or within 1e-11 of critical damping can be refused
  (`UnsupportedError`) without a grid, with `dt_out` and with `output_rtol=0`. Whether it
  is depends on round-off and on the platform: the acceptance estimate of one such circuit
  read 7.96e-11 on macOS and 1.218e-10 on Linux and Windows against a 1e-10 limit. On
  macOS an exactly critical RLC now runs and closes its energy within 1.8e-10; Linux and
  Windows were not re-measured. With `dt` such a run reads within 6.5e-5 of the exact run,
  except exactly at critical damping, where a change of a few units in the last place of R
  or C can read the split between devices +56 % off, silently (not re-measured). Use
  `trbdf2` for a critically damped circuit.
- A run resumed from a snapshot taken within 12 us after an event that drives a node to
  megavolts (the flyback reference at 0.168 ms: 1.29e7 V) ends 8.9e-9 of range from the
  uninterrupted run; other cut points resume bit for bit.
- Reading costs more than it did (before -> now): flyback reference without a grid, first
  reading 0.029 -> 0.116 s, 12 probes 0.108 -> 0.265 s, loss summary 0.009 -> 0.075 s,
  peak memory 75 -> 106 MB; three-phase inverter on a 400,000-row grid (`dt_out=1e-8`),
  first reading 1.02 -> 1.04 s, 30 probes 9.7 -> 16.5 s, loss summary 0.91 -> 1.40 s,
  peak memory 1864 -> 1149 MB. Results with many more rows cost more: see the section
  above.
- A mode without an eigenbasis (a Pade-step mode) and a product in which the basis
  cancels keep a quadrature; when that gives up as well the reading raises a
  `RuntimeWarning` naming the probe and returns the row reading (5 of 108 near-critical
  cases).

Measured 2026-12-27.

## trbdf2: a diode turning on across a small capacitor

A diode that turns on across a small capacitor (10 pF across a flyback secondary) dumps it
through its on-resistance in about 10 fs. Without a hold such runs chatter and stop with
"max_steps exhausted"; `trbdf2` holds the diode on through the dump and the runs finish
with output averages within 1.3e-4 V of `dsed`. What they still read wrong:

- The dump itself is not resolved: the stored diode current peaks at hundreds of amperes
  (700 A against 0.7 A on `dsed`) for one row, the run warns "missed commutation", and
  peak readings (`res.minmax`, `i_peak`) show that row. Averages no longer integrate from
  it: `res.avg("p(D1)")` on a snubberless flyback reads within 1e-3 of `dsed` at 45 %,
  10 % and 1 % duty at the default `rtol` (a snubbed flyback: +3.1e-3 at 1 % duty,
  +3.9e-3 at 0.9 %). Still off: 1 % duty at `rtol=1e-6` (+1.07e-2, in the stored
  samples); a 5 ns gate pulse (0.05 % duty), where the output reads 5.1e-4 V
  against 1.45e-3 V on `dsed` and `p(D1)` hundreds of times `dsed`'s, because `trbdf2`
  dissipates the dump in the diode and `dsed` books it in its capacitor-loop record.
- A run with `store_every` keeps the pre-dump row and loses the rows that show the hold,
  so `res.avg("p(D1)")` on the decimated rows is useless there: with `store_every=50` it
  reads 0.87 times the right value at 45 % duty, 9.4 times at 10 %, about a thousand times
  at 2.4 % and ten thousand times at 1 %. The in-loop `Recorder` is right on such a run
  except at 1 % duty. A run resumed exactly at a held turn-on reads the recorder's
  `p(D1)` 0.5 % low. Use `res.avg` or `device_loss_summary` on a run that stores every
  row, or a `Recorder`.
- A snubberless switch: `dsed` removes the leakage energy as a current cut (with a
  warning), `trbdf2` dissipates it in the switch's off-conductance (14.5 W against
  3.9e-3 W on `dsed` at 45 % duty). `trbdf2` at `rtol=1e-10` agrees with itself to 4e-4;
  the two engines model different circuits there. Add a snubber or a clamp.
- An RCD clamp on a transformer with coupling 0.999: the clamp diode's late conduction
  blips ride a 5 MHz ring, and at the default `rtol` their turn-offs are 27 ns off
  (median; 98 ns worst) against `dsed` with `dt=1e-9`; 3 of 666 have no match within
  1e-7 s (15 at `rtol=1e-6`). At `rtol=1e-8` they agree within 0.08 ns. Every average is
  unchanged. The hold is not involved.
- `integrator="esdirk43"` does not have the hold.

Measured 2026-12-21.

## trbdf2: floating islands

A floating island is a part of the circuit tied to the rest only through a high resistance
(an isolated converter's secondary on 1 MOhm). On the default integrator, two interleaved
flybacks now step at most 3.1e-6 V against `dsed` after a gate edge over 61 one-ulp draws
(up to 2.7e-3 V before [Unreleased]'s island rule), and their 1 to 2 ms averages are within
9.2e-5 V. Still open:

- `integrator="esdirk43"` does not have the rule (there it made other circuits worse and
  stalled a forward converter with a reset winding): three interleaved flybacks with
  snubbers step 3.0e-3 V at `rtol=1e-6` (4 of 21 draws above 1e-5 V, average up to
  5.3e-4 V).
- Three interleaved flybacks at `rtol=1e-6` on the default integrator: 6 of 244 runs step
  above 3e-6 V, the worst 3.3e-6 V.
- On two interleaved flybacks the rule adds one 1e-13 s sample that overshoots a body
  diode's voltage (a "held in a forbidden state" warning, 0.52 V; the diode's state
  matches `dsed`) and moved one output's average from 6.8e-8 to 1.7e-5 V off on one draw.
- An island whose output capacitor is tiny (100 pF in place of 94 uF) steps 2.8e-2 V on
  the default integrator and 5.9e-2 V on `esdirk43` (3.7e-2 V at `rtol=1e-6`); the rule
  does not fire there.
- The rule costs steps on some circuits and is not a gain everywhere: a half-bridge LLC
  takes 2.8 % more steps on average (7 of 21 draws more than 10 %), a flyback island with
  an LC output filter 14.5 % more on one draw with its worst step going from 1.61e-4 to
  1.79e-4 V, and an isolated centre-tapped full bridge at `rtol=1e-6` reads its average
  1.03e-4 V off on one draw (9.0e-5 V before) while its worst step improves from 5.1e-5
  to 1.7e-5 V.

Use `engine="dsed"` when per-step island waveforms matter. Measured 2026-12-21.

## trbdf2: a half-bridge LLC with a small switch-node capacitor is costly at tight tolerance

A half-bridge LLC with 200 pF at the switch node and 1 mOhm switches runs on `trbdf2` at the
default `rtol` (21 of 21 one-ulp draws since [Unreleased]). At `rtol=1e-6` it now finishes (avg v(o)
24.94819 V against 24.94809 V at the default `rtol`; measured 2026-12-29) but takes 1.4 million
steps and about 1 GB; on `integrator='esdirk43'` it stopped at both tolerances (not re-measured). A diode re-initialisation step that a gate-edge landing stretches can loop the
same way (not seen in a run). Workaround: the default `rtol`, or `engine='pwl'` with an
explicit `dt`. Measured 2026-12-20.

## trbdf2: more step rejections on diodes carrying nanoamperes

A clamp diode carrying 10 nA to 1 uA costs 244 step rejections where 3.1.0 took 69, with a
smallest step of 2.4e-9 s against 3e-8 s; the answers are the same. Measured 2026-12-19.

## pwl: a run whose `t_end` is not a multiple of `dt` stops one step short

`pwl` stops at the last whole step (`t_end=0.1` at `dt=3e-6` ends at 0.099999 s). Since
[Unreleased] the run warns once at the start, naming the last grid point; a reading window
(`res.avg` / `rms` / `integral` / `minmax`, `p(X)`, `device_loss_summary`'s `t_to`) that ends
past the last row by less than one `dt` of the run is read to that row with one warning naming
it (it read NaN with no error before, on 3.1.0 too), and one ending a `dt` or more past it is
refused (`ValueError`, as a window before the start). This holds for `pwl` results only: a
`trbdf2` / `dsed` result ends at `t_end`, and a window past its last row is refused. End the
window at `res.times[-1]`, or put `t_end` on the grid. Measured 2026-12-19; warning
2026-12-28; window rule 2026-12-29.

## dsed: round-off-decided refusals and high-node diode currents

The round-off-decided refusals of `engine='dsed'` listed before are fixed:
`active_clamp_forward` (20 of 61 draws refused before, 0 now: see "Round-off-decided
refusals"), the ideal-diode rectifier (39 of 141 swept values of C refused before, 0 now) and
the ten-bridge output-rule grind (at most 10 839 rows for the 20 ms run over 60 draws, nominal
6 788). Diode currents read as a 1 kS on-conductance times the
difference of two ~100 V node voltages carry about 3e-3 A of round-off per sample
(`psfb_full_bridge_zvs` D5 and D6); read the series diode across a low node instead (D8 and
D7 agree with the exact solution to 1e-7 A). Measured 2026-12-19.

## Found on 2026-12-29

Wrong readings found while re-measuring this page on the release candidate. None warns in a way
that names the reading.

- **`pwl`, closed-loop boost reference:** `ll15_boost_closed_loop.yaml` at its own `dt` (5e-7)
  stores two rows of v(sw) at -279.3 V (119 and 120 us; the node swings 0 to 424 V and `trbdf2`
  never goes below 0 V). The only warning is "1 event right limit(s) could not be computed".
  Workaround: `trbdf2`, or leave those rows out of peaks.
- **`pwl`, split DC link charged at start-up:** a half bridge with 400 V onto two 100 uF
  capacitors at 0 V books 4.000 J (2000 W over 2 ms) on switch S1, which is outside the
  charging loop; `dsed` books 0. Same on 3.1.0. Workaround: declare the capacitors' initial
  voltages.
- **`trbdf2`, plain flyback losses:** a flyback with k 0.99, no snubber, 100 kHz books 1.69 W in
  switch plus diode against about 17.3 W from the energy balance (`dsed` 17.27 W); 3.1.0 booked
  3.72 W. The run warns only about a node at 6.5e8 V. Workaround: `dsed`, or the snubber the
  hardware has.
- **`trbdf2`, two interleaved flybacks:** 31 switch-node samples read below -0.5 V, down to
  -14.85 V (each a ~1e-13 s row at a turn-off; `dsed` never below 0 V), while the held-diode
  warning reports one sample at 0.52 V. Workaround: leave sub-picosecond rows out of peaks.
- **`trbdf2`, narrow pulses from a Python `switch_fn`:** with 100 ns pulses every 30 us and then
  every 10 us and no marker source, up to 18 consecutive pulses are skipped depending on the
  pulse train's phase (61 of 79 edges seen), not only the first. It warns about the narrow
  pulse. Workaround: `next_edge_after`, or `dt` at most 4 times the pulse width.
- **`trbdf2`, cost on `ll13_active_clamp_forward.yaml`:** 698 steps below 1e-11 s in 50 us (up to
  70 per turn-off), where 3.1.0 takes 406.
- **`integrator='esdirk43'`, nonlinear gate capacitance:** a 48 V level-1 MOSFET buck with a 10 ms
  period and the gate capacitance as a 1 nF nonlinear capacitor reads its turn-off energy
  +18.8 % (0.99476 against 0.83741 uJ); the default integrator reads -4.7 %, and -0.4 % with a
  linear gate capacitance. Workaround: the default integrator, or `dt`.
- **`dsed`, ideal LLC:** a 400 V, 120 kHz half-bridge LLC (Cr 24 nF, Lr 60 uH, k 0.999, ideal
  rectifier bridge, 100 uF with 5 Ohm, 200 pF at the midpoint) reads an average output of
  6277.6 V where `trbdf2` reads 28.55 V, and its 5 Ohm resistor 7.94 MW from 3.10 W of input,
  silently. Workaround: `trbdf2`.
- **`dsed`, LLC with capacitive rectifiers:** the same kind of LLC with 200 pF at the switch node
  and 1 nF across each rectifier diode is refused (`DiodeModeInconsistentError` at 145.8 us);
  `trbdf2` runs it.
- **Inputs not checked:** `R=0` (infinite current), a negative or NaN resistance, `C=0`, `dt`
  larger than `t_end` (a one-row result at t = 0), and a PWM with negative frequency or duty
  above 1 are accepted without a word (same on 3.1.0).
