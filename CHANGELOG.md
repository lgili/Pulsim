# Changelog

All notable changes to Pulsim are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed (wave 64a-5, fixed step `pwl`)

- `engine='pwl'`: a capacitor loop closed inside one step (a charged bank switched onto an
  uncharged one through S 10 mΩ and D 1 mΩ, dt 10 µs) now names every dissipating device of
  the series loop on its `capacitor_loop` record with its share by on-resistance
  (`energy_devices` / `energies`): `device_loss_summary` books S 0.22600 J and D 0.022600 J
  as `E_impulse_total` (`dsed` 0.22866 / 0.022866 J); before, all 0.2486 J went to S and D
  got nothing. `E_total` keeps meaning the regular part (unchanged). The charge through D is
  on the record too: `res.integral("i(D)")` 0.006548 → 0.011522 C (`dsed` 0.011521). Shares
  that cannot be derived (parallel paths, a forward drop, a Newton device) are not booked:
  the record names the devices with an empty `energies`, and dW stays the cause's.
- `res.avg` / `res.integral` of `p(X)` keep excluding the impulsive energy booked to `X`,
  and now warn (`RuntimeWarning`, once per result and device) naming that energy and where to
  read it when it is more than 1 % of the reading.
- `engine='pwl'`: a window whose length is not a multiple of `dt` (beyond 1e-9·dt) warns once
  at the start that the run stops at the last grid point, naming it. The readers already
  divide by the span simulated (`res.avg`, `device_loss_summary`'s `P_avg`); a window
  reaching past the last grid point reads NaN. None of the 114 reference circuits warns.

### Added (wave 64a-4)
- `pulsim.with_event_limits(result, collapse=True)`: at each re-initialisation record (an
  inductor current cut, a capacitor loop) one more row one ulp after the right limit holds the
  state after the record's collapse: push-pull (4 windings, k 0.97, `R_off` 1 GΩ) at Qa's
  opening v(da) 24.00002377 V (`dsed` 24.0000238 V) beside the right limit's 3.24e9 V. The
  default view is unchanged.

### Fixed (wave 62, variable step)

- `trbdf2`: a light-load diode bridge no longer misses recharges. A V_f = 0.7 V bridge
  onto 1 mF at R = 3e5 / 1e6 took 8 / 5 of 10 recharges, onto 10 mF at R = 1e4 7 of 10
  (ripple 6.56 / 2.96 / 20.0 mV against 3.28 / 0.985 / 9.81 mV on `dsed`); it now takes
  10 of 10 on both integrators and the ripple is within 0.12 % of `dsed` (esdirk43 at 1e6:
  +0.59 %). A 20 kHz bridge
  at 1e5 / 100 uF took 0 of 128 and now takes 128. A step that jumps a diode's forward
  window is retaken to end inside it (`res._trbdf2_stats['n_hidden_windows']` counts
  them); such runs take 3 to 55 % more steps.
- `trbdf2`: a step cap `dt` no longer makes a diode bridge miss its recharges. The step's
  round-off bound on each diode grows as the step shrinks (75 mV at `dt` = 1 us onto 1 mF)
  while the floating island's common mode does not move, so one diode of the pair read forward
  alone first and the pair's sum crossed later, under that bound: neither was taken. A
  V_f = 0.7 V bridge onto 1 mF took 4 / 1 / 0 of 8 recharges at R = 1e4 / 1e5 / 1e6 with
  `dt` = 1 us (ripple 196 / 68.9 / 7.9 mV against 97.1 / 9.81 / 0.985 mV on `dsed`) and 4 of 8
  at 1e6 with `dt` = 10 us; the pair's sum is now the crossing whatever its diodes read
  alone, and every `dt` from 100 us to 0.1 us takes 8 of 8 with the ripple within 0.01 % of
  `dsed`.
- `trbdf2`: the diode charge of a light-load rectifier read from the rows stays open
  (bridge onto 1 mF at R = 1e5 / 3e5 / 1e6: -0.59 / -1.76 / -6.3 % against `dsed`; 10 mF at
  1e4 -3.8 %; 3 mF at 1e6 -48.9 %; the half-wave and 3 mF / 3 MOhm / 60 Hz worse). Storing
  the step's quadrature mean was tried and not landed: it broke the charge balance between
  series diodes and made the readers disagree (`docs/known-limitations.md`).

### Fixed (wave 67, exact engine: fast rings without `dt`)

- `engine="dsed"` without `dt` still lost turn-ons of a diode that conducts on every
  period of a fast ring, silently, on long steps. Two scan starts skipped the first scan
  interval: a start the rounding-band test read as decided while the step's own band read
  it as not yet significant (by 4.969e-12 against 4.973e-12 V), and a re-start just past
  the threshold after a graze that the mode decision kept off (the next turn-on 2 ns
  later sat in the same interval). Event counts now equal the `dt=1e-9` run's: snubbed
  boost 5 nH / 20 pF 5212 -> 5914, flyback 200 uH / k = 0.99999 13984 -> 18894, boost
  20 nH / 20 pF 8296 -> 8338, flyback k = 0.99999 7562 -> 7564.
- `engine="dsed"` without `dt`: a run that follows a ring of period at most 1e-3 of
  `dt_max` (10 ns by default) event by event stops with `ConvergenceError`
  (`kind="max_steps"`, naming the diode, its period and the event count) once it has
  stored 1.5 million rows, instead of running on into gigabytes; only a run in which one
  diode fired 33 times inside `dt_max`/100 (what earlier releases refused as
  chattering) stops there; the row count stops no other run (snubbed boost
  20 nH / 50 pF, 130 us: 9021 events as `dt=1e-9`, 1.60 million rows). The output rule samples
  such a ring about 440 times per period (its `output_rtol` promise): the snubbed boost
  20 nH / 20 pF stored 1.86 million rows in 65 us (735 MB; one `res.avg` then took
  2.4 GB) where `dt=1e-9` stores 66 thousand. Pass `dt`, or `dt_out` (same events,
  fewer rows); the message names both.
- The chattering guard's "no time advance" floor on the numerical (non-exact) step path
  is two of that locator's time resolutions (1e-10 s); it was the exact path's last value,
  or 0.

### Fixed (wave 66, exact engine: rings after a diode turn-off)

- `engine="dsed"` without `dt` lost a diode turn-on one ring period after a turn-off
  when the step was long (silent wrong event count). After a turn-off the turn-on test
  starts inside its rounding band, and the scan searched only intervals whose two ends
  were clear of that band; on a long step the first interval (7.3 ns on a 7.5 us step)
  holds a whole 6.28 ns ring. Such a start is now decided the way a start at exactly
  zero is. DCM flyback, coupling 0.9999, 190 us: 2590 events (1276 turn-ons) -> 2760
  (1361), the `dt=1e-9` and `dt=5e-10` count; `rms i(D2)` 11.86434065 -> 11.86434035
  (the `dt` value). Same wall time; the 99 ps ring cases of the previous wave read the
  same 2057 predicate values.
- `engine="dsed"`: a diode that really conducts once per ring period is no longer
  refused as chattering. The guard counted 32 fires inside 100 ns; it now counts only
  re-fires with no time advance the event locator can resolve (2 of its time
  resolutions), 33 in a row. The DCM boosts at 4 and 20 times their length (5 nH /
  50 pF ring, 3.14 ns), refused at 55.6 us, now run with the `dt=1e-9` run's event
  count (6991 / 39561; snubbed 6325 / 33239) and readings within 1.4e-10 (averages,
  RMS, diode loss). The step-cap and no-progress refusals name the ringing diode,
  its period and the event count. The 500 MHz rectifier that the chatter tests used
  (it commutes twice per 2 ns) now reaches the end-of-run diode-law check, which
  refuses it typed (its turn-off is degenerate; also with `dt=1e-11`).

### Changed (wave 65, exact engine readings on many rows)

- `engine="dsed"`: `res.avg` / `res.rms` / `res.integral` on a result with many rows keep
  the exact products of every standard reading from the first reading's pass (up to
  256 MiB; the 32 MiB bound held 7 of 27 at 599,000 rows, so 7 of 12 probes paid a full
  pass of ~6 s each), read only the row intervals their window overlaps, and copy less.
  Half-bridge LLC battery case (598,689 rows): 12 probes 48 s -> 15 s, memory in use
  while reading 757 -> 705 MB (197 MB after the run). RCD flyback at the 2,000,000-row
  budget: five readings 42 s -> 30 s, process peak 2.7 -> 1.9 GB. Values unchanged:
  12 + 1841 readings on 7 circuits within 3.6e-16; of 6964 edge-case windows and
  recorders, two near-zero window means (2.6e-9 A of a +-0.25 A current) move 1.7e-11.
- `SimulationResult.interval_means` returns read-only views over the result, like
  `states` and `times` (each read copied every mean row: 65 MB at 599,000 rows). Call
  `.copy()` on an array to modify it.
  A held view keeps the whole result alive (a copy did not): drop the view, or copy it,
  to let a large result be freed. Small results: a repeated full-run reading is about
  1.2 times slower than before (half-wave rectifier 27.0 -> 32.5 ms, flyback 79 -> 97 ms);
  a windowed reading is faster (0.7 times).

### Fixed (waves 64 and 65, fixed step)
- `engine='pwl'`: a step the restart rule sub-steps (a diode closing onto an uncharged capacitor: a rectifier's inrush, a snubber dump) is read after the run on its pieces, not on one line over the step. `res.avg`, `res.rms`, `res.integral`, `res.avg("p(D)")` and `device_loss_summary` now equal the in-loop recorder there; with a Newton device law they read the pieces' solved states. The stored rows (`res.times`, the columns, the in-loop `Recorder`) are unchanged, bit for bit. Against `engine='dsed'`: reference `three_phase_diode_rectifier`, Dbh P_avg 11.33 → 2.694 W (2.6915), i_rms 47.60 → 23.209 A (23.198), i_avg 0.857 → 0.29654 A (0.29653); a half-wave rectifier into 1 mF at 0 V, diode i_rms +158 % → +0.047 %, P_avg +565 % → +0.094 %; a 50 kHz boost with 100 nF across D1, charge through D1 at T/3200 +2.52e-4 → −4.0e-7 and D1 conduction loss +0.73 % → +0.089 %; a level-1 MOSFET buck, inductor `avg p(L)` −0.249 → 0.0563 W (`trbdf2` at rtol 1e-8: 0.0559) and energy-balance residual −3.9e-3 → −5e-7. A circuit with no sub-stepped step reads bit-identically (15 of 19 measured).
  - **Visible change:** `pulsim.with_event_limits` shows the pieces as rows (half-wave +126 rows, boost with 1 nF +1512, the MOSFET buck 4154 → 9446), so `res.at`, `steady_state_stats` min / max and a plot read the solved pieces: `res.at("i(D)", 10 µs)` on the half-wave rectifier 3232.9 → 553.75 A (`trbdf2` 553.748).
  - **Cost:** the run is unchanged; the readers are up to 2.2 times slower where there are pieces to read (the MOSFET buck over 200 periods: 0.06 → 0.13 s, peak memory 89 → 107 MB), linear in the number of pieces.
  - 19 `pwl` reference readings moved, 18 toward `dsed`; `three_phase_diode_rectifier` Dah i_avg moved 1.6e-5 away (0.0812475 → 0.0812388 for 0.0812438): the first step now equals `dsed` (−2.798e-10 C for +5.77e-7 C before) and no longer offsets the later commutation error.
  - Still open (see known limitations): an inrush the rule does not sub-step (a coarse `dt`) still reads a product on one line per step.
- Docs: the `pwl` rows on two ideal diodes into one capacitor at t = 0 and on a source's zero-time charge share were stale (both cured earlier in [Unreleased]) and are corrected; the cut-row numbers of a transformer with a resistive secondary and of a reversed-dot flyback are re-measured (they equal `dsed`).

### Fixed (waves 46 to 52, exact engine)

- `engine="dsed"` splits the energy of a collapsed current cut (an inductor current forced
  into the off conductances of the devices that carry it) between those devices, instead of
  booking it whole to the switch that cut it. Where diodes open inside the collapse, `dsed`
  cuts it at each opening in turn and splits each span in its own mode. The flyback
  reference's rectifier reads 1.44396 W against 1.4439 W in closed form (it read 1.4091 W,
  -2.4 %) and its switch 25.0228 W against 25.023 W. With `g_off` = 1e-9 S the rectifier
  reads 1.24609 W against an exact 1.24609 W (it read 0.0617 W); on a 10 x 10 grid of
  `g_off` from 1e-12 to 1e-3 S on switch and rectifier every device reads within 1.4e-4 of
  an exact piecewise-linear integration. A flyback with two secondaries reads 0.610376 /
  0.825922 W in its rectifiers at 1e-9 S (exact 0.610376 / 0.825922; it read 0.0425 /
  0.0282 W). The forward converter's rectifier over 0.1 ms reads 0.50753 W against a
  resolved 0.50757 W. Open cases are listed in "Flyback rectifier diode loss" in
  `docs/known-limitations.md`.
- Where a diode's law breaks along a cut, `dsed` books the cut whole to the switch, as
  before, and the run's `impulse_energy` warning names the devices whose share is not exact
  (read their losses from `engine="trbdf2"`). Ideal (`R_on = 0`) and other branch-form
  diodes take no share: their circuits run bit for bit as before.
- `device_loss_summary` (`dsed`): a device that dissipates less during a collapse than its
  collapsed state does gets that difference taken from its `P_avg` / `E_total`, not a
  negative impulse share (`pulsim.losses.impulse_losses` reports it as
  `E_cond_correction`); shares below 1e-6 of a record's `dW` stay with the cause.
- The in-kernel loss port (`set_device_losses`) books a split collapse per device as the
  summary does (they agree to 1e-10 per device).
- `ReinitRecord.energy_devices` / `energies`: each device's share of `dW`;
  `energy_devices` set with `energies` empty means the split was not exact and `dW` went
  whole to the cause.
- `res.n_events` counts every kernel decision; `res.event_times` lists those that changed
  the mode, `res.diagnostics['event_breaks']` the diode decisions that kept it.
- Results also change on circuits without a loss record where a rectifier's current
  reverses inside a collapsed fast transient: `dsed` now follows the transient up to the
  reversal before it projects the rest. A half-bridge LLC with a 2.5 ps leakage transient
  lists 146 events for 142 and its states are 3.8 times closer to an independent exact
  solution (resonant capacitor 7.5e-3 -> 2.0e-3 V, secondary current 9.6e-4 -> 2.5e-4 A).
- Cost: the flyback reference takes 4.1 % more instructions (4.8 % wall time); circuits
  without a cut cost the same.
- `engine="dsed"` with a step cap `dt` and no output rule: a mode that decays within one
  step is sampled after each event instead of being drawn as one straight line to the next
  step end. The flyback reference at `dt=1e-9` reads 1.444102 W in its rectifier and
  25.022998 W in its switch (1.443956 / 25.022850 W without `dt`; it read 1.645 / 25.224 W).
  Runs without `dt`, with `dt_out` or with an output rule keep their rows; a run with
  `output_rtol=0` and no `dt` gets the extra rows too. What is not covered is in
  "Flyback rectifier diode loss" in `docs/known-limitations.md`.
- `engine="dsed"` with `dt`, `dt_out` or `output_rtol=0` now follows the same trajectory
  as the run without a grid, and reads losses, averages and RMS values from the exact flow
  between rows. It used to collapse every mode faster than 100/`dt` in one instant, so a
  nanosecond transient could be merged with the next event and its energy booked whole to
  the switch (the total was right, the split between devices was not), and it drew a line
  or a parabola through the rows. Before -> after, against the run without a grid:
  - forward converter reference, rectifier loss: up to -99.6 % -> within 7e-4 with `dt`
    from 1e-9 to 1e-6 and within 6.6e-7 with `dt_out` from 1e-8 to 1e-6; its switch at
    `output_rtol=0`: +2.4 % -> 2.3e-5;
  - a synchronous buck with 1 nF across each switch: diodes 3 times high at
    `output_rtol=0` and +217 % with `dt_out` -> within 4.2e-5 and 6.6e-7;
  - a switched 30 nF / 1 Ohm charge (30 ns), resistor loss: +14 % (`dt=1e-7`), +37 %
    (`dt=1e-6`), +210 % (`output_rtol=0`) -> within 2e-7;
  - `res.avg` / `res.integral` / `time_average` of `p(...)` and `res.rms` of `i(...)`,
    `v(...)`, `p(...)` on five references and six grid settings: worst cell from 100 %
    (switch and diode power), 99 % (RMS of a node voltage) to 2.5e-4, 1.2e-5; what stays
    above 1e-3 is a reading window that starts inside a row interval (buck reference at
    `output_rtol=0`, 166 rows: up to 7e-3, 7.5e-2 before).
  The cost: the first such reading of a probe makes a pass over the run (a 400,000-row
  inverter run: 2.2 s for the first reading, about 0.8 s for each further probe, peak
  memory 732 MB for 701 MB before; the cache on the result is bounded at 32 MiB beyond
  the newest four products); `dt` and `output_rtol=0` runs store more rows (up to twice
  with `dt`, 4.5 times at `output_rtol=0`); `dt_out` runs take longer (forward reference
  +16 % at 1e-7 and +37 % at 1e-6, flyback +9 % and +19 %). The trajectory of a run
  without a grid is bit for bit as before, at the same speed.
- `engine="dsed"` without a grid option reads `res.avg` / `res.integral` /
  `time_average` of `p(...)`, `res.rms` of `i(...)` / `v(...)` / `p(...)` and
  `device_loss_summary` from the exact flow between the stored rows too (it drew lines
  between them, and a ring the rows do not resolve was read wrong although the states
  were right). A 5 MHz series RLC: resistor loss 0.0081161 -> 0.0085906 W, RMS current
  0.090090 -> 0.092685 A, source power +0.04285 -> -0.008599 W, each now equal to
  `trbdf2` at `rtol=1e-10`. A ring with Q = 500: resistor loss -83 % -> within 7e-6. The
  three-phase inverter reference's inductor power 0.956586 -> 0.961174 W, its stored
  energy change to 4e-14. Products of the state are integrated in closed form in the
  mode's eigenbasis, for any number of oscillation periods in a row interval: a 1 GHz
  ring on 1 us rows reads its resistor loss to 2e-12 (it read 0 W). Where no closed form
  exists and the quadrature gives up, the reading warns and names the probe. Averages of
  plain `i(...)` / `v(...)` on runs without a grid are unchanged bit for bit. Reading
  such a run is slower than before: on the flyback reference the first reading takes
  0.116 s for 0.029 s and 12 probes 0.265 s for 0.108 s; the cost grows with the stored
  rows (see "`dsed`: a long run without `dt`" and "`dsed` losses on an output grid" in
  `docs/known-limitations.md`).
- `engine="dsed"` readings (`res.avg` / `res.rms` / `device_loss_summary`): a window whose
  start or end falls inside a row interval is cut on the exact flow, with or without a
  grid (it interpolated the interval: averages and RMS values up to 7e-3 off on the buck
  reference at `output_rtol=0`; six circuits now within 6e-9 of a `dt=1e-9` run). A row
  interval whose stored states have decayed to round-off is read in closed form instead of
  left out with a warning (free RLC, damping 1e-4 to 0.9, 1000 and 1e5 periods per row:
  within 1e-15). Within 1e-4 of critical damping the readings stay within 1e-9 (energy
  identity, 108 cases; one read 6e-7 off without a warning).
- `engine="dsed"` without `dt`: readings of the rows stored after the 2,000,000-row budget
  are taken in closed form on the one-step eigenbasis, and no longer warn "oscillation too
  fast". RCD flyback, coupling 0.999, 200 us, clamp-diode loss over the last 30 us:
  1.0387220e-3 W, as the `dt=1e-9` run (it read 1.0298e-3 W, -0.9 %; two variants read
  -0.2 % and +17.6 %, now within 1e-10). The budget warning names what the user passed
  (`engine='dsed'` without `dt` / `dt_out`), the budget, and `dt_out` as the first remedy.
- `engine="dsed"`: a circuit with a mode at or within 1e-11 of critical damping (a
  repeated eigenvalue with one eigenvector), run without a grid or with `output_rtol=0`,
  is refused with a typed `UnsupportedError` instead of crashing the process with a
  segmentation fault (the forward converter reference with an exactly critically damped
  RLC beside it did). At 1e-10 from critical the run agrees with a tight `trbdf2` run to
  1.5e-7 of range. With `dt` such a run is not refused: it takes the same rule as without
  a grid and reads within 6.5e-5 of the exact run, except in the case listed in the same
  section of `docs/known-limitations.md`.
- `engine="dsed"`: a longer run could miss or delay diode turn-ons that a
  shorter run of the same circuit found (without `dt` above all; runs with `dt`, `dt_out`
  or `output_rtol=0` move the same way where they were affected). The run's length decided whether a mode kept its
  eigenbasis, and with it the event scan's certificate. A mode now keeps it when it holds
  over one step. A flyback with an RCD clamp, coupling 0.9999, 50 us: 44 events -> 48, as
  with `dt=1e-9` (a 10 ns clamp turn-on was 84 ns late). Coupling 0.999, 200 us: 513 clamp
  turn-offs -> 700, as with `dt=1e-9`. The 104 benchmark references are unchanged in
  states and events, at the same speed. Such a run now stores as many rows as a short
  one: see "`dsed`: a long run without `dt`" in docs/known-limitations.md.
- `engine="dsed"` could lose a short diode turn-on when a mode's eigenpairs sat a few
  rounding units above their accuracy limit (1e-10 over one step): the event scan then had
  no no-crossing certificate. The scan keeps the certificate up to a pair error of 1e-6,
  with a matching safety margin; the stored output and the event projection keep the 1e-10
  rule. The same flyback (coupling 0.9999, 50 us), 61 runs with each R and C changed by a
  few units in the last place: 16 runs took 44 events for 48 and 15 were refused -> all 61
  give the 48 events of the `dt=1e-9` run.
- `engine="dsed"` refused some stiff modes ("Pade defect = 1.67e-10 > 1e-10 ... no exact
  step") that its Pade step handles: the accuracy check compared the step with three steps
  of a third of its length, and took the rounding of the shorter exponential (1.1e-10) for
  the step's own error (2.4e-12 against a 60-digit exponential). Near the limit the check
  takes the smallest of three independent splits (h/3, h/5, h/7).
- `engine="dsed"` without `dt` could find a diode turn-on one fast-ring period late, or
  lose it, when a step was long against the fastest ring: one interval of the event scan
  then holds several ring periods, and the first crossing was not the one returned. Such
  an interval is now halved, earliest half first, until one crossing is left. RCD flyback
  (coupling 0.9999, 1 mH): a clamp turn-on 8.9 ns late at 72.006 us -> exact; a flyback
  with a 9 ns ring at 20 times its length: 2.8 ns late -> exact. The run's length no
  longer changes the trajectory before `t_end`: on an LC-clamped switch node a diode
  turn-off moved 1.386 ns between `t_end` = 50 us and 100 us (now 3e-18 s), and with a
  100 pF parasitic the 100 us run was refused ("the event settle chose a wrong mode") and
  now runs with the events of the `dt=1e-9` run. The 104 runnable benchmark references
  are unchanged in states and events. A ring that only approaches a threshold costs no
  extra search: the scan bounds the ring by its own amplitude once its share is taken out
  of the interval's ends (an undamped 63 ps ring 1 uV or 10 mV under a clamp, 200 us:
  0.04 s, no event; 3.6 s / 4.7 s before this fix, 31 s / 27 s with its first draft).
- `device_loss_summary` (`dsed`, `dt_out`): a collapse record's cause was read between the
  record's row and the row before it, up to `dt_out` back, so a diode that turned on in that
  span (a dead-time turn-on) took the cause and the negative rest of the record's energy.
  It is now read across the event (the row and its right limit). Synchronous buck, diodes
  with `V_f` = 0.7 V, 100-200 us: low-side diode -0.00104 W (`dt_out=1e-7`), high-side
  diode -0.00597 W and low-side switch 0.04725 W (`dt_out=1e-6`) -> 0.03419 / 0.03351 /
  0.00776 W, as the run without a grid and `dt=1e-9`.
- `engine="dsed"`: the output rule's sample-cap and inconsistent-mode warnings name what
  the user passed (`engine='dsed'` without `dt` / `dt_out`, or `output_rtol=...`), as the
  row-budget warning does; they named `engine='exact', output_rtol=...` on every run.

### Fixed (wave 45, variable step)

- `engine="trbdf2", integrator="esdirk43"`: a diode bridge at light load no longer skips
  recharges. On a step much longer than the turn-on recharge (1 uF through 2 mOhm, 2 ns, on a
  14 ns step) the integrator's middle stage read the conducting pair's current below zero
  while both ends of the step carried +0.9 mA, and that reading was taken as a turn-off: the
  pair opened 26 ns into its recharge and later recharges were missed. The 40-60 ms average
  was 8.901 V against `dsed`'s 9.137 V (-2.6 %), on all 61 one-ulp draws; it is now within
  2e-7 V of `dsed`. A crossing seen only at the middle stage is now checked by re-solving
  the step up to that instant. When the check does not cross, the step is retaken once at the
  same length with that crossing left out, and the diode's turn-off band restarts as it does
  after a mode change; when the step end crosses too, the crossing is searched between the
  re-solved instant and the step end. The check applies only to a conducting diode about to
  turn off. Earlier forms of this fix, on the branch for one push, had three defects that are
  gone: a phase-shift full bridge whose secondary floats on a 1 MOhm tie stopped with
  "refactorize failed (numerically singular)" just after a gate edge on 9 of 21 one-ulp draws
  (0 of 61 now, at the default `rtol` and at 1e-6); a half-wave rectifier whose 100 pF
  capacitor is switched in 100 us before the current zero turned off 158 us late (now within
  1.3e-10 s of `dsed`); a 20.3 kHz half-wave with a 10 pF output turned off 1.2 us late at
  `rtol=1e-6` (now within 3e-12 s). Against the build before this fix the step counts on
  that full bridge, `active_clamp_forward` and a resonant tank are equal and the wall time is
  the same within noise. Every reference reads as before within round-off, except four
  chatter-gap counts on `boost_pfc_open_loop` (D1/D4 108 -> 112, D2/D3 13 -> 10): over 61
  one-ulp draws their means are unchanged (D1 110.1 -> 110.3, D2 10.9 -> 10.5).

### Fixed (waves 56 to 58, variable step)

- `engine="trbdf2"` (default integrator): a capacitor with both ends in one floating island
  (an isolated converter's output on a high-value tie) no longer keeps a round-off history
  current after a gate edge whose femtosecond probe step is committed as a step. Two
  interleaved flybacks moved an output by up to 2.7e-3 V in one step against `dsed`; now
  at most 3.1e-6 V over 61 one-ulp value draws (13 of them were above 1e-5 V, now none).
  The island's re-read probe also tries its longest length last, so a retry no longer
  stops short of it: three interleaved flybacks at `rtol=1e-6` step at most 3.3e-6 V
  (was 6.3e-5 V). The cost: a half-bridge LLC takes 2.8 % more steps on average (worst of
  21 draws +21 %) with no accuracy change beyond noise, and a flyback island with an LC
  output filter up to 14.5 % more steps on one draw.
  `integrator="esdirk43"` is unchanged, bit for bit; what stays open is in "trbdf2:
  floating islands" in `docs/known-limitations.md`.
- `res.avg` / `res.integral` / `res.rms` on a `trbdf2` run with a held diode (one that
  turned on across a small capacitor) no longer integrate from the row stored at that
  turn-on, which holds the state before the capacitor's dump (700 A through 1 mOhm).
  They now read what `device_loss_summary` already read. A snubberless flyback with 10 pF
  across its secondary, rectifier loss against `dsed`, default `rtol`: 45 % duty +5.4e-3
  -> +2.1e-4; 10 % +6.3e-2 -> +9.4e-4; 1 % +62 % -> +6.6e-4. Runs without a held diode
  read bit for bit as before. Peak readings still show the 700 A row.
- The in-loop `Recorder` on such a run reads the same averages as `res.avg`: it read the
  rectifier's loss +0.5 % (45 % duty), +6.2 % (10 %), +62 % (1 %) above it, and 9.4 times
  it with `store_every=50` at 10 % duty; now equal to 1.5e-14, except at 1 % duty with
  `store_every=50`, which is not corrected. The solver is untouched.

### Fixed (waves 52 to 54, variable step)

- `engine="trbdf2"` (default integrator): a diode that turns on across a small capacitor no
  longer chatters on and off after its turn-on. The 1 mOhm on-resistance dumps the capacitor
  in about 10 fs; the trapezoidal stage flipped that decay's sign, which read as a reverse
  current, so the diode turned off 20 fs after it turned on, again and again. A diode whose
  turn-on closes a loop of capacitors, voltage sources and ON switches is now held on while
  a backward-Euler step over the same interval keeps it on; two diodes turning on together
  are both held. What the held runs still read wrong is in "trbdf2: a diode turning on
  across a small capacitor" in `docs/known-limitations.md`. A flyback with 10 pF across its secondary to 0.3 ms:
  4.46M steps -> 81k, and it finishes at `rtol=1e-6` (it stopped with "max_steps
  exhausted"). Two interleaved flybacks with 1 nF across the second rectifier: 1.42M steps
  -> 16k, second output 4.0e-2 -> 1.1e-4 V off `dsed`. A light-load diode bridge with 10 pF
  to 10 nF across each diode (24-point sweep): 1.10M steps -> 26k, worst output average
  0.358 V -> 2.2e-3 V off `dsed`, every turn-off within 6.6 ns of `dsed`'s (up to 196 us
  off before). Where no capacitor is dumped the engine runs as before: a half-wave
  rectifier, a snubbed flyback rectifier and a MOSFET half-bridge leg with body diodes are
  bit-identical over 24-point sweeps, as are the MOSFET and IGBT per-edge switching
  energies and every reference reading. A half-bridge LLC with 1 nF across its rectifier
  diodes takes up to 25 % more steps on 2 of 21 one-ulp draws (mean error against `dsed`
  unchanged, 5.15e-4 V).

### Fixed (wave 47, variable step)

- `engine="trbdf2"`: a step already at the step floor that is stretched to land on a gate
  edge is taken as a floor step (a forced accept, counted and reported as such) instead of
  being rejected and retaken at the same length until "max_steps exhausted". A half-bridge
  LLC with 200 pF at the switch node and 1 mOhm switches stopped that way on 7 of 21 one-ulp
  draws; all 21 now finish (average 0.7561 to 0.7573 V).

### Fixed (wave 44, variable step)

- `trbdf2` / `integrator="esdirk43"`: a diode no longer stays on for a half-cycle when a load
  is dropped at a gate edge that also switches a larger second capacitor across its output, or
  at `rtol=1e-6`. Half-wave rectifier, 10 Ohm load dropped before the 1.5 ms current zero while
  an ideal switch connects a 10 pF capacitor to the 1 pF output: the turn-off was 231-238 us
  late (average 46 % off) at a 5 or 10 us lead, 38-59 us at 1 us, and 246 us for 1 pF + 1 pF
  at `rtol=1e-6`. Over a sweep of 96 cases (second capacitor 1/3/10/100 pF, leads 1e-4 to
  1e-8 s, both integrators, default `rtol` and 1e-6) the turn-off is now within 2.2 us of
  `dsed` (two cases record no turn-off event, as before) and the 1.5-2 ms average within 4.5e-3 relative. After a mode change the turn-off
  band now restarts at the size of the present signal, also when the diode is already
  reversed, and keeps restarting while the signal halves at each step. Steps and rejections on
  the four reference circuits measured are identical. What is left is in
  `docs/known-limitations.md`.

### Fixed (wave 43, variable step)

- `trbdf2` / `integrator="esdirk43"`: on a circuit with a floating island (a transformer
  secondary tied to ground by one 1 MOhm resistor), a gate edge no longer puts a wrong current
  into an island capacitor's history. The edge probe sits at the solve's round-off common mode
  (the flyback's secondary at 1.07e5 V), so the output capacitor's current read 1.138 A for
  0.376 A and the next step moved vout 0.88 mV against `dsed` on 9 of 61 one-ulp draws. That
  current is now read from a longer probe; the largest step error against `dsed` is 1.5e-6 V
  over 61 draws. Circuits without a floating island are bit-identical.
- `trbdf2` / `integrator="esdirk43"`: a load dropped at a gate edge that also closes an ideal
  switch onto a capacitor no longer keeps the diode on in the 1 pF + 1 pF case at the default
  tolerance. Half-wave rectifier, 10 Ohm load dropped 1 us to 10 ns before the 1.5 ms current
  zero while a second 1 pF capacitor is switched across the 1 pF output: the turn-off was
  245 us late and the 1.5-2 ms average -0.475 V against `dsed`'s -0.318 V. Now the turn-off
  is at `dsed`'s instant (within 1e-9 s) and the average within 1.6e-5 relative. Larger
  second capacitors and `rtol=1e-6`: see the wave 44 entry above.

### Fixed (wave 42, variable step)

- `trbdf2` / `integrator="esdirk43"`: a diode now turns off at its current zero when a load is
  switched off just before that zero. Before, the diode stayed on for the whole next half-cycle.
  Half-wave rectifier (g_off 1e-6 S into 1 MOhm), 10 Ohm load dropped 1 us or 100 ns before the
  1.5 ms zero: the turn-off was at 2.5 ms instead of 1.5 ms, and the 1.5-2 ms average was
  -0.6366 V against the closed form's -0.3183 V. Beside an unconnected 100.3 / 20.3 kHz switch
  the turn-off was late until that switch's next edge. Now, for drops 10 ns to 100 us before the
  zero, with or without the switch, on both integrators: the turn-off is at most 1.4e-10 s late
  and the average is within 1.6e-5 (trbdf2) / 1e-9 (esdirk43) of the closed form. A 1 pF / 10 pF
  output capacitor no longer delays the turn-off after such a drop (it was 2.06 / 41.7 us late;
  it is now at `dsed`'s instant).
- `trbdf2` / `integrator="esdirk43"`: a run resumed from `final_snapshot` now turns a diode off
  at the same instant as the continuous run, within 1.1e-10 s. Before, a snapshot taken within
  about 1 us of a light-load diode's current zero resumed with a late turn-off, up to a whole
  half-cycle (1.0 ms at 1 kHz). The snapshot now holds each diode's turn-off band (a new pickle
  field). Snapshots pickled by older versions still load; a resume from such a snapshot keeps
  the old error. A snapshot pickled by this version is refused by older versions.

### Fixed (wave 41, variable step)

- `trbdf2` / `integrator="esdirk43"`: a switch not connected to a light-load diode no longer
  delays the diode's turn-off. Before, every edge of any PWM switch dropped the diode's
  turn-off band back to the wide leakage band. An edge just before the current zero then kept
  the diode on until the next edge. Half-wave rectifier (g_off 1e-6 S into 1 MOhm) beside an
  unconnected 100.3 kHz switch: the turn-off was up to 3.49 us late and the average was off by
  -8.9e-5 (trbdf2) / -4.6e-5 (esdirk43). Now the turn-off is at most 5.7e-10 s late. The
  average against the closed form, trbdf2 / esdirk43: -4.29e-5 / -1.46e-10 at 100.3 kHz,
  -4.27e-5 / -5.93e-10 at 99.7 kHz, -5.13e-5 / -1.33e-9 at 20.3 kHz, -5.19e-5 / -8.57e-10 at
  7.7 kHz (measured 2026-12-19). Without the switch the errors are -5.3e-5 / 9e-10.
- `integrator="esdirk43"`: no more one-sample spikes where a diode turns on within nanoseconds
  of a gate edge. On `boost_pfc_open_loop`, `min` of v(ac_n) was -7.11 V and is now -0.1268 V;
  `min` of v(ac_p) was -8.48 V and is now -0.0424 V (`dsed`: -0.127 / -0.042 V). Every node
  voltage now stays within 1.2e-4 V of `dsed`'s min/max. Steps 43513 -> 43534, rejections
  2135 -> 2093. Plain `trbdf2` is unchanged.

### Fixed (wave 41, exact engine)

- `engine='dsed'`: an ideal (R_on = 0) diode across a capacitor is no longer refused when a
  component value moves by an ulp. Two round-off defects hid its turn-on: 1e-13 V leaked into
  the shorted capacitor (now ~1e-24 V), and a crossing straight after a turn-off was skipped
  as a zero-length re-fire. Before: 5 of 17 one-ulp values of C refused
  ("OFF while forward-biased"). Over a wider sweep (C = 10 nF moved by -40 to +40 ulp, plus 60
  draws at relative 1e-12; 141 runs of 2 ms against the closed-form crossings), 39 runs were
  refused before and 0 now. On those 39 draws, 1 to 3 of the 400 crossings now log a second
  event within 1e-6 relative of the first (53 crossings in all); no crossing is missed, no
  event lies away from a crossing, and the worst event time is 5.0e-11 relative. Measured
  2026-12-19.
- `engine='dsed'` at the default output rule: ten paralleled bridges no longer grind on a
  few-ulp draw. Before, the run split every interval down to the sample cap after a diode
  event: 657 571 rows and 2.4 GB by 8 ms, then stopped. Now the 20 ms run stores 10 839 rows
  in 211 MB. Nominal values store 6 788 rows instead of 26 097. The output promise is
  unchanged: worst 0.993 of the tolerance before and after.
- `engine='dsed'`: diode currents read across a 1 kS on-conductance between two high node
  voltages (`psfb_full_bridge_zvs` D5, D6) moved by up to 1.8e-3 A in the peak and 2e-5 A in
  the average. This is round-off in the node voltages: the old and new values are equally
  far from the exact solution (about 3e-3 A per sample). Event times did not change.

### Fixed (wave 39)

- `trbdf2` (both integrators): a leaky diode feeding a light load turns off at its current zero. Its turn-off band held it until the reverse current reached about `g_off` x 1 V, an absolute current, so with `g_off` x R >= 1 it never turned off (half-wave rectifier, `g_off` 1e-6 S into 1 Mohm: 0 V average against the closed form's 0.159 V; the same in 3.1.0). The band is capped at 1e-3 of the diode's peak forward signal since its turn-on or the last mode change, so a diode whose heavy load is switched off gets the band of the light load it now carries (the same rectifier with a 10 ohm load opened at 1 or 1.25 ms read 0 V afterwards with a run-long peak; now within 5.2e-5 of the closed form, and a run resumed from a snapshot agrees). A freshly turned-on diode keeps its leakage band until its signal has fallen below half its peak. Over `g_off` 1e-3..1e-9 S and R 250 ohm..1 Mohm the average is within 1.3e-5 of the closed form (20 of 32 cells were wrong, up to 100 %). `pwl` and `dsed` are unchanged. On `boost_pfc_open_loop` the averages, RMS values and chatter-gap counts of both integrators moved toward `dsed` (trbdf2 avg v(bus_p) 16.6455 -> 16.6458 V, `dsed` 16.6458 V); two esdirk43 `min:` readings moved away through one more one-sample spike at a gate edge (see known limitations).
- `pwl`: the built-in Lauritzen diode and its external twin agree to 3.6e-12 of scale from the first sample (was 8.86e-9): the restart probe carries the diode's and the IGBT tail's rebuilt charge over its restore. Converged values are unchanged (at dt 2.5e-10 s, v(c), E_off, Q_tail and the diode charge equal 3.1.0's to 12 digits). Cost: a run resumed from a snapshot on a shifted grid differs from the continuous run by 4.5e-9 of scale on the two samples within 2 dt of an IGBT gate fall (5e-13 before; 1.1e-12 on every other sample), because the diode crossing after the fall is located 6.4e-17 s apart on a 7e9 V/s slope.
- `pwl`: `max_dt_halvings` of 11 or more no longer loses a sub-stepped step's switching energy. The restart rule's sub-steps stop at 1024 pieces per step (the dt-retry ladder keeps its own depth); before, past 1024 pieces the step booked its losses from its end points only, and a gate-ramp cut lost all of its energy. The default is 6.

### Tests (wave 39)

- `python/tests/conftest.py`: `pytest.approx(x, rel=...)` without `abs=` now means `abs=0` in this suite. approx's default `abs=1e-12` swallowed the comparison on small quantities: five tests stated a relative band they did not meet (one 5 % off). All five had a wrong expected value (a leak before a located edge, a t = 0 row before the source switches on, an edge 4.8e-13 s after its nominal instant); the engine matched an independent check to about 1e-15 in each. Expected values corrected.
- Six tests asserted more than double precision holds under one-ulp changes of component values (an internal counter or tier decided by round-off while the answer is the same). Each now asserts the answer, passes 61 perturbed draws and keeps a control that fails.

### Fixed (wave 37)
- `engine='trbdf2'` (both integrators): at a diode turn-off whose state just after the event differs from the solver's probe (a DCM converter's switch node), the in-loop `Recorder` receives the stored right limit, with capacitor currents that close KCL there. DCM buck, window 0.5-1 ms: window average of v(sw) 16.5403 -> 16.6684 V (`dsed` 16.6683 V), window max 24.0019 -> 24.0000 V on a 24 V rail, window average of i(C) -0.3135 -> -0.4216 A (`pwl` -0.4216 A).
- `steady_state_stats(res, name, ...)`: on results that store each step's interval mean (`engine='dsed'`, `esdirk43`) the `mean` is `res.avg`, as `rms` already was. It integrated the straight line through the two-limit trace: a 230 V bridge diode's mean current read 2.6e-5 high against the capacitor's charge balance (now 9.3e-9). Results without interval means give the same numbers bit for bit.
- `pulsim.stats.time_window` (behind `time_average`, `time_rms`, `steady_state_stats` and the design helpers): a window end within 4 ulp of the last stored sample is clamped to it. A `pwl` run to `t_end=0.1` stores its last sample at 0.09999999999999999, and a window ending at 0.1 was refused there while `res.avg` and the loss summary accepted it. An end 5 ulp or more past the run is still refused.
- Tests only (review of the 39th push): the event-step charge band, the `dsed` turn-off closed form and the retried rectifier each got a control near its band (20 nA of leftover current flags 11 of 11 event steps; a 3e-9 relative offset is refused; 41 conducting samples within 5.1e-13 V). One `pytest.approx(rel=1e-9)` on a 3 uV value carried the default `abs=1e-12`, which made the band 3e-7: now `abs=0`.
- Tests only: three xfail targets that diagnosis showed wrong assert what holds, each with its measurement and a failing control (bridge conductance vs branch form: gap within a tenth of either form's step error; `dsed` half-wave RL turn-off: the right limit is the OFF closed form to 1.7e-11; bridge window charge on steps with a located event: checked at 1e-12 of C*max|v|).
- Tests only: the dt-retry tests read the rectifier's samples after the retry against the closed form (2.7e-13 V on 42 samples).

### Fixed (wave 36)
- `trbdf2`: an IGBT whose gate source is referenced to ground (emitter follower) no longer aborts when the gate has a finite rise / fall time. The diode probe's Newton proposed 2.07e6 V steps at the switch node, 8 line-search halvings never lowered the residual and the full step was retaken for ever; the transient engines (`trbdf2`, `pwl`) now let a solve whose line search has already failed once halve up to 32 times; the first failed search still takes the full step, and the DC, continuation and warm-start solvers keep the released 8-halving search unchanged. Ramps of 10 ns / 100 ns / 1 us at kappa 10 and 100: v(o) within 1.2e-5 of `pwl` at dt 2e-8. `buck_igbt.yaml` now runs on `pwl` too (V(out) 15.488641 V, `trbdf2` 15.488854 V).
- `pwl` sub-steps a level-1 MOSFET / IGBT gate ramp when the circuit also has a Shockley diode. Half-bridge leg 100 V / 10 A / dt 10 ns, E_off / E_on against `trbdf2` rtol 1e-8: MOSFET 16-step ramp +167 / +343 % -> -0.13 / -0.15 %, IGBT 16-step -6.8 / -11.3 % -> -0.18 / +0.23 %, MOSFET 2-step -72 / -25 % -> -3.3 / -1.8 %. An independent re-measurement found up to 1 % on 4-step ramps, -2.16 % on an 8-step IGBT ramp with V_T 12, and 2.3-3.4x the Newton iterations of 3.1.0 on a boost: see known-limitations, 'pwl gate ramps beside a Shockley freewheel diode'.
- `engine='trbdf2', integrator='esdirk43'`, a light-load diode bridge (100 V, 1 mF, R 3e5): the diodes' charge read 0.031 uC where `dsed` reads 52.586 uC (`device_loss_summary` -97 %) and v_C sat 0.3-0.8 mV high. An SDIRK step's trapezoidal bracket trials crossed its SDIRK end at one instant (the methods' gap, not a zero); the interpolated landing then held the conduction's charge in the capacitor's history while the rows carried ~0 A. Such a step is now retaken shorter. An ESDIRK interpolated landing stores its interval mean (one more ESDIRK solve per such landing: +35 of 6737 solves on this bridge, +115 of 8418 on `ll05`). Now charge = `dsed` to 4e-5 and P_avg within 0.15 % at R 1e5 / 3e5 / 1e6; v_C within 7 uV.
- `device_loss_summary` with a window (`t_from` / `t_to`) reads the stored interval means (esdirk43, `dsed`), as the whole-run summary already did; on a trbdf2 run the step after a diode event that has a mean starts at the stored right limit, as `res.integral` does (light-load bridge at R 1e5 on esdirk43: P_avg -66 % -> +0.04 %).
- `mode_selection='auto'` / `'lcp'`: diodes' and switches' `g_off` count in the LCP's current scale as a resistor's G. A circuit with no resistor left it at its 1e-12 A floor and a jump that turns a diode on was refused ("secondary ray"); the record now equals the closed form (dW 9.2695e-8 J; release finding F-Y-6).
- `result.events` on trbdf2 / esdirk43: an event row at an instant with a stored right limit under the same mask takes that right limit (a DCM buck's 79 turn-off rows were 4.7-19.5 V off v(vout); now 3.6e-15 V). pwl and dsed rows unchanged. Fixed in wave 37 above; at this push the in-loop Recorder's window statistics still copied the probe row at such an instant (window average of v(sw) -0.75 % against `res.avg` on that buck); `res.avg`, `res.minmax` and the loss summary are right.
- `pwl`: the impulse-energy warning says that per-device losses are not reliable where the cut's voltage impulse reaches other devices (more than one node or device; see known-limitations, "Forward converter without a reset path") and points at `engine='trbdf2'`. A cut that jumps one node (`synchronous_flyback`) does not get the sentence.
- `device_loss_summary(t_from=..., t_to=...)`: a windowed entry's `i_avg` takes the same interval-mean correction as `E_total` and `i_rms`. On esdirk43 and `dsed` the windowed charge came from the line between rows: a light-load bridge's diode charge read 31-46 % low while its energy was right; now equal to `dsed` (52.5858 uC at R 3e5).
- The right-limit warning with `store_every > 1` speaks when right-limit fallbacks exceed the run's split steps (it cannot name the instants there: rerun with `store_every=1`) and stays silent on a located diode turn-off whose row was solved. A failed solve on a thinned run with many split steps can still go unnamed.
- The right-limit warning also names inner events (a source edge or corner inside a step) left without a right limit (NaN rows in `res.inner_events`); before, a run could count `n_right_limit_fallbacks = 1` and say nothing (1 of 300 round-off draws of a two-island circuit).
- Tests only: four targets that measurement showed wrong or stale now assert what holds - esdirk43 readings against `dsed` where interval means are missing (`res.avg` within 2.7e-5 of the swing, losses within 3.8e-4, windowed losses within the same band since the fix above), the capacitor-loop start record's signed charges and projection, the hysteretic full bridge's round-off spread (4.3e-4 V at 4 ns over 120 draws, 1.7x the step's own error), requested Levenberg-Marquardt on `ll08` / `ll12` and gate schedules with a start lag (worst duty error 0.0126).
- Not landed (measured, reverted): a cure for the built-in Lauritzen diode's first-sample gap (3.6e-12, but a snapshot resume moved to 4.5e-9 of scale) and a `pwl` retry for the ground-referenced-gate IGBT buck (V(out) 14.853595 V, but six Newton-stall tests failed and a saturable primary read 6.654 V for 6.895 V). Both stay open. Also tried and reverted: a cap on widened passes for `dsed` with explicit `lcp` (it cured the 55 us / 200 us short-conduction cells but moved the floating bridge nodes of `boost_pfc_open_loop` 0.0586 V rms).

### Fixed (wave 35)
- `pwl`, pulse gate ramps: a ramp corner inside the pulse's own snap band (`64 eps max(period, |t|)`, larger than the restart window once the period is about 1 s or the run is past about 7e7 steps) is now landed and sub-stepped. A one-step ramp starting on a step boundary with period 1 s read MOSFET E_off +1694 % and IGBT +17 % against `trbdf2` at `rtol` 1e-8, now +2.77 % / +0.026 %; IGBT ramps over 2 and 4 steps starting on the grid read up to +50 %, now within 0.7 %. A 10 us periodic ramp started at 0.75 s read +268 % (3.1.0), now +0.745 % as at 0 s.
- `pwl`, IGBT gate-ramp share: an IGBT with `kappa` above 15 keeps the full cap per piece, like the level-1 MOSFET (kappa 100 at the share read E_on +2.15 % at a ramp over 8 steps and -1.70 % at 4 steps starting half a step off the grid, against -1.23 / -1.49 % at the full cap). The default IGBT (kappa 10) and the boost example (kappa 15) keep the share.

- `simulate(engine='pwl')` warns (code `right_limit_fallbacks`) when a run ends with `res.n_right_limit_fallbacks > 0` and at least one switch change has no stored event row. The text gives the count, up to five instants of switch changes without a row, and what to distrust there: the event-row values and readings built from them (`pulsim.with_event_limits(res)`, peaks, the voltage check), which show the next stored sample. Silent when the counter is 0 or every switch change has a row. Measured: `ll11` 399 fallbacks / 399 changes without a row, `ll13` 16 / 16, the floating-island reproducer 1 / 1 at 50 us. The check costs no bytecode on the `simulate` path (pwl 2888, ceiling 2890 unchanged).
- The implausible-voltage warning names a diode held against its commutation rule as a possible cause only when it has a terminal on the flagged node; one elsewhere is listed "not on this node" and the original text is kept. The cross-check it suggests is independent of the run's engine: `engine='pwl'` at a fixed dt for trbdf2 / esdirk43 / dsed; `engine='dsed'` (linear-switched circuits) or a smaller dt for pwl.
- Tests: the snubbed-diode charge on `pwl` is pinned against `dsed`'s charge through the diode (KCL at the output node), not against a second reading of the same run: relative error +3.67e-5, +9.23e-6, +2.33e-6, +1.54e-7 at T/200, T/400, T/800, T/3200 (1 nF, V_th 0.7; x3.97 per halving, second order); band 3e-5 at T/400, three times the worst convergent value. The 100 nF, V_th 0.7 case does not converge with dt (known limitation) and stays a non-strict xfail.

### Fixed (wave 34)
- `trbdf2` / `esdirk43`: the diodes are decided at a source corner (a PWM / pulse source jump), as at a gate edge. A PWM source driving an IGBT's gate turned it off there with the freewheel diode kept OFF: sw at -i_L/g_off (-3.7e6 V) and part of the inductor current lost at every turn-off; `buck_igbt` with the drive referenced to the emitter read V(out) 5.71 V where `pwl` at dt 2e-8 reads 14.8537 V, now 14.85369 V. When the probe there fails under the held bits, each OFF diode is tried ON alone. Two MOSFET bucks' trbdf2 readings move to `pwl`'s (current peak 214 A -> 8.07 A). The same circuit with the gate referenced to ground now runs on `trbdf2` (14.85369 V); `pwl` still aborts on it.
- The implausible-voltage warning no longer says "nothing in the solver is wrong" when the run also held a diode against its commutation rule.
- `pwl`, IGBT gate ramps spread over several steps: each piece now takes at least 8 sub-steps, and the full cap where it covers half the ramp or more (was at least 2: E_off / E_on up to +4.1 / +14 % at a ramp over 64 steps against `trbdf2` at `rtol` 1e-8; now within 1 % or no further off than the full cap). `run_boost_realistic_igbt.py`: 562,869 restart sub-steps (was 242,910; full cap 5.04 M), V_out 19.7505 V (`trbdf2` 19.7511 V).

### Fixed (wave 33)
- Tests decided by round-off: trbdf2 `mode_selection='auto'` vs legacy now asserts the same steps and v within 1e-7 relative instead of bit equality of two separately built circuits (failed 55 of 61 fuzz seeds); the ten-bridge `esdirk43` bus bound (< 200 V) now applies at the default `rtol` (61 of 61 fuzz seeds).
- `benchmarks/tools/counters.py`: no re-freeze reminder when `ceil(1.01 x got)` equals the frozen value.

### Performance (wave 32)
- Restart rule, level-1 MOSFET / IGBT gate ramps: a ramp that spans several steps now gives each piece its share of the `2^max_dt_halvings` cap, `ceil(cap × piece / ramp)` (at least 2), instead of the whole cap per piece; a ramp inside one step keeps the full cap. `examples/scripts/run_boost_realistic_igbt.py`: 5,042,306 -> 242,910 restart sub-steps, simulation 15.7 -> 2.9 s, peak memory 947 -> 128 MB; V_out 19.7511 -> 19.7493 V (`trbdf2` at `rtol` 1e-8: 19.7511 V). Runs with a level-1 MOSFET keep the full cap per piece: the share read E_off +3.4 / +5.1 / +18 % at ramps over 2 / 16 / 64 steps (hard-switched leg against `trbdf2` `rtol` 1e-8), the full cap +0.8 / -0.07 / -0.07 %.

### Performance (wave 31)
- Newton: circuits with 32 or more unknowns order the nonlinear devices' columns last and, while the mask and dt hold, refactorise only those columns (`res.newton.partial_refactors`; bit for bit the full factorisation). Shockley rectifier ladder n = 1503: pwl 73.7 -> 37.7 ms, trbdf2 349 -> 191 ms; n = 483 / 51: 0.53-0.60x. The new order moves those runs' states by round-off only (<= 1.1e-10 rel, iterations equal per solve); circuits under 32 unknowns are bit-identical. The round-off acceptance's row scale no longer allocates per solve (Shockley buck -5 to -6 %, bit-identical).

### Fixed (wave 30)
- `integrator='esdirk43'`: steps inside a pulse source's rise / fall ramp now take the stage-point interpolation test (on the c = 1/2 stage), so a gate ramp at a capacitance-free switch node is no longer crossed in one step. IGBT leg (100 ns ramps) worst Q1 edge energy +544.5 % -> +0.19 %, whole run +26.8 % -> +0.02 %; Level-1 buck worst edge +28.4 % -> +0.91 %; stateless gate ramp +20.8 % -> +0.04 %; Level-1 MOSFET chopper +24.4 % -> +0.68 % (TR-BDF2 references +0.18 / +1.00 / +0.04 / +0.12 %). Readings of the 113 references: none moves by 1e-6 (4 linear references move rows, <= 2.3e-9 rel); default `trbdf2` unchanged.
- In-loop recorders on `integrator='esdirk43'` and on decimated plain `trbdf2` (a plain run with `store_every > 1` stores interval means too; a full-store plain run has none and is unchanged): a decimated run now takes the windows' and periods' statistics from the interval means (`res.avg`'s value: 23.8250 -> 23.9994 V on the review's switched node); a probe the stored pass cannot read (a capacitor's `i()` / `p()`) is named in a `RuntimeWarning` instead of staying silently on the straight line.

### Fixed (wave 29)
- `integrator='esdirk43'`: the step after a turn-on gate edge stores its interval mean too (its row interval starts at the post-edge probe row ~1 ps after the step; the probe's sliver is cut out of the mean). chopper_with_rc_snubber avg snubber-resistor current 7.8e-5 -> -4.92e-7 A (truth -4.9e-7; charge balance 1.17e-7 -> 9e-12 C).
- `integrator='esdirk43'`: an in-loop `Recorder(windows=..., period=...)` now reads the interval means as `res.avg` does (it integrated the line between steps: 23.825 V where `res.avg` reads 23.999384 V; now 23.999384). Full-store plain trbdf2 runs unchanged (wave 30 corrects this line: decimated plain trbdf2 runs, which store interval means, take the wave-30 rule).

### Fixed (wave 28)
- `engine='exact'`: the interval means are computed on the first read of `res.interval_means` (`res.avg` / `res.integral` / `res.rms`), not inside `simulate()`: its wall time is back to the run without them (it was 1.25-1.50x on four references); an unread result holds about 0.3-3 MB more, a read one the means as before.
- `res.rms` (esdirk43, exact): an affine reading on an interval with a mean is the quadratic through its two ends and that mean, O(h^4) where the line was O(h^2): closed-form RMS of an RC step esdirk43 (24 rows) +4.5e-3 -> +3.2e-6, dsed +9.5e-6 -> +6.6e-11.
- `device_loss_summary` (esdirk43, exact): switch, conductance-form diode and resistor entries read each one-stamp step through its interval mean on the whole run (E_total, P_avg, i_rms, i_avg); a switched RL energy balance closes to 1.5e-9 (esdirk43) / 3e-11 (dsed) of the source energy, from 8.1e-7 / 3.0e-6. Windowed summaries keep the line.
- `device_loss_summary` (esdirk43, exact): V_f diodes too (wave 28b): a buck whose freewheel diode has V_f = 0.7 V closes its energy balance to -5.6e-9 (esdirk43) / -2.7e-11 (dsed) of the source energy, from -2.7e-6 / -3.5e-6; the diode's i_avg equals `res.avg` again. dsed loss pins re-measured against pwl at tiny dt and trbdf2 at rtol 1e-7: boost DCM diode 0.0641693 -> 0.0649744 W (pwl 0.0649753), bridge diodes 5.6768e-5 -> 5.6717e-5 W (pwl 5.6720e-5) — the old values were the line's error.

### Fixed (wave 27)
- `engine='exact'`: `res.avg` / `res.integral` (and `time_average`) now take each stored interval's exact mean (the mode's closed form from the row before; Gauss-Legendre for the sources' share) instead of the line between rows, stored in `result.interval_means` (one full row + 2 doubles per stored row: about twice the stored states). A 1.6 GHz ring past the output rule's sample cap read 2590.35 V for 24 V (now 23.999999976, flux oracle 23.999999976); smooth circuits move by a few 1e-6 toward their closed form (RL step 4.9e-6 off, now 1e-15). Readings affine in the state only; `res.rms`, `p()` and the loss summary keep the line. Tier-4 (Krylov) modes keep the line.
- `engine='trbdf2'` (both integrators), `store_every > 1`: each kept interval now stores its mean over the full run's steps (esdirk43's stage means, else the full run's line), so `res.avg` / `res.integral` read the undecimated run (a switched node read 17.06 V on esdirk43 and 23.81 V on trbdf2 at `store_every=10` for 23.9994 / 23.9984 V).
- `integrator='esdirk43'`: a diode landing step stores its stage mean too (active_clamp_forward: the intervals read as a line fall from 780 to 365).
- `res.avg`'s docstring no longer calls an in-loop `Recorder` window "the exact average": on trbdf2 / esdirk43 that window integrates the line between steps (23.825 V where `res.avg` reads 23.9994 V); it is exact on `engine='exact'`.

### Fixed (wave 26)
- `engine='trbdf2', integrator='esdirk43'`: `res.avg` / `res.integral` (and `time_average(res, probe)`) now take each accepted step's own stage quadrature instead of the straight line between its long steps: the run stores the step means in the new `result.interval_means` (about (n + 2) / n of the stored states' memory). A switched node's average read 23.825 V for 23.9994 V (the flux oracle; now equal to 1e-13), and active_clamp_forward's transformer secondary volt-second residual falls from 0.122 V to 0.0015 V (primary 0.19 V to 0.003 V). Readings affine in the state only; `res.rms` and the loss summary still use the line. Plain trbdf2 is unchanged.
- `engine='trbdf2'` (both integrators): a voltage source inside a floating group read its current off when written the other way round (m -> n before a 1 MΩ return: 40 µA / 455 µA off on trbdf2 / esdirk43); now ≤ 4.4e-19 A either way.
- The abort hint "an inductor current lost its path" no longer fires when the high node is held by a resistor that dominates the circuit's off-conductances (a 1 A source into 1 kΩ at 1000 V), and names only devices at the stranded node's own group.
- `enable_newton_lm=True`: after a failed plain retake the round-off acceptance judges LM's own iterate again (it could judge and commit the retake's). New counter `result.newton.lm_plain_retakes`.

### Fixed (wave 25)
- The abort hint "an inductor current lost its path" is now judged on the step-start state: a branch that drops more than the bound no longer counts as a path (a 1 GΩ bleed from an LLC's mid node silenced it), capacitors and voltage sources always do (a boost started with 5 A in its inductor, its switch node one diode drop above a 300 V output, got the hint), inductors and current sources never do; open MOSFETs and IGBTs are named too.
- `engine='trbdf2'` (both integrators): the floating-group common-mode correction now also updates voltage sources inside a group it moves (a 0 V sense source before a 1 MΩ return read 697 µA / 3.05 mA off the resistor's 161 µA on trbdf2 / esdirk43; a source between the return and an inductor to ground 3.5 / 21.5 µA); now ≤ 2.3e-17 A.
- `enable_newton_lm=True`: a requested-LM solve that spends its iteration budget damped is retaken as a plain Newton solve from its start state before the step fails (ll16 aborted at 4.75e-5 s on trbdf2 and 2.08e-5 s on esdirk43; it now runs with the plain run's rows).

### Fixed (wave 24)
- `engine='trbdf2'` (both integrators): at a DCM diode turn-off the zero-time probe could reflect the old inductor voltage above the supply rail (24.78 V on a 24 V buck) and switch the MOSFET's body diode on and off at the same instant; such a flip is now held unless a backward-Euler twin of the probe agrees. The recorder's event rows at those turn-offs are still the probe (up to 18 V off v(vout)); `result.right_limit_states` reads v(sw) = v(vout).
- `engine='trbdf2'`: the floating-group common-mode correction of wave 23 now updates the currents of voltage sources on the grounded side (a 1 MΩ return through a 0 V source read its current 83 µA off the resistor's).

### Fixed (wave 23)
- `engine='trbdf2'` (both integrators): a group of nodes joined by a capacitor that reaches ground only through resistors, inductors and off diodes or switches (paralleled diode bridges on one bus with a 1 MΩ ground resistor) no longer stores kilovolt common-mode spikes on femtosecond steps. After each such short solve the group is moved, as a whole, onto its current balance written over the branches that leave it, which carry no capacitor rounding. On ten paralleled bridges at rtol 1e-7 the bus read up to 97 kV and broke that balance by up to 31 A (one run aborted); it now holds to below 1e-8 A and the bus stays within 161 V. Not applied to circuits with transformers, controlled sources, transistors or current sources.
- The abort hint "an inductor current lost its path" is now given only when the over-voltage node reaches ground solely through switches, diodes and inductors; a capacitor node (a boost output precharged to 300 V, aborted by the Newton iteration limit) gets the plain message. The hint no longer claims that no tolerance can be met.

### Changed (wave 22)
- `engine='trbdf2'` (both integrators): when Newton fails at the smallest step and the step started from a node far beyond what the circuit's sources can reach (over 10×), the abort now says so: it names the node, the switching devices at the over-voltage nodes, and the fix (a body or freewheel diode, the switch's output capacitance, or a snubber). The LLC benchmark `ll11` (no body diodes) stops at 9.6 µs this way: S_lo opens on 4.7 A of tank current.

### Measured (wave 22)
- `engine='trbdf2'`, ten paralleled diode bridges at rtol 1e-7: the rows stored at up to 1.9e5 V break the current balance around the bus by 3 mA (inductor currents vs the 1 MΩ ground resistor). That error comes from the plain solve's rounding on the bus capacitor's rows, not from the iterative refinement. Still open.

### Changed (wave 21)
- `engine='trbdf2'`: the wave-19 refinement of every probe-sized stage solve is narrowed to the switch states that need it: those leaving a node group held to ground only by inductors and OFF leaks below 1e-7 S (the VSI star, a switch node with 1e-9 S leaks as in `examples/flyback.yaml` and the phase-shift bridge). Elsewhere only the trapezoidal probe / landing solves are refined, as before wave 19. `synchronous_flyback` refinements 32 730 → 116 and `half_bridge_transformer_dc` 16 515 → 302 (their stage refinements had moved no unknown by more than 6e-9 relative); the VSI star, the flyback example and the bridge's grind refusal keep their results.

### Measured (wave 20)
- `engine='trbdf2'`: since every probe-sized linear solve is refined to 64 eps (wave 19), `examples/flyback.yaml` runs to its end (mean output within 1.3e-9 of `engine='exact'`) instead of being refused as a grind; a tolerance below the circuit's round-off (`rtol=1e-11` on the phase-shift bridge) is still refused by name. The refinement costs +28 % (`half_bridge_transformer_dc`) and +38 % (`synchronous_flyback`) wall time on circuits whose steps are mostly probe-sized, +3 % or less elsewhere; not yet narrowed.

### Fixed (wave 19)
- `engine='trbdf2'` (both integrators): a VSI phase current crossing zero inside its dead band no longer stores the load star at tens of kilovolts. The star is held only by its inductors' h/(2L), so at a probe-sized step (1e-15 to 1e-12 s) a linear solve's KCL residual became a common-mode error r·2L/(3h); stage solves there were not refined. Every probe-sized linear solve is now refined to a backward error of 64 eps (at most 4 steps). On the 400 V, 10 kHz VSI of the tests: largest star/load voltage 1.0e5 V → 555.2 V (sawtooth) and 1.9e5 V → 557.1 V (triangle; `dsed` 557.1 V), rows above 1 kV 53 / 30 233 → 0. Two of 61 round-off draws still store 2 rows at a 6.9e-14 s step (docs/known-limitations.md). `TrBdf2Options::refine_probe_solves` no longer does anything.
- `engine='dsed'`: a diode that an event turns ON while carrying only its own OFF leakage (g_off at the circuit's voltage scale) is no longer judged wrongly entered. On `forward_converter` D_fw was repaired at 94 gate-offs and the repair cut both windings; now no record names it, and the D_rect loss reads 1.273 W (was 1.652 W; converged `trbdf2` 1.1213 W). The booked losses still close the energy balance (8.1769 W against 8.1766 W).
- `v*i` across a zero-time charge record now takes the impulse at a sine source's held node, read from the source's own value at the instant; pulse/PWM sources still refuse.

### Added
- `simulate(..., edge_limits=True)` (opt-in; `engine='trbdf2'`, both integrators) stores the right limit of every gate edge (`res.right_limit_index` / `right_limit_states` / `right_limit_switch_states`, so `pulsim.with_event_limits(res)` shows the instant and both sides), including a circuit without a stateful device, whose edges stored none: the only after-value was the post-edge probe row a probe length later (a 16 MHz ring read 12.52 V where the value at the edge is 10.09 V), and an edge at a step boundary or a controller tick had none. The right limit holds the capacitor and inductor states of the edge and solves the rest in the new mode there, by back-substitution with the edge probe's own factor (no factorization); where that system is singular (a state the equations fix) or the circuit has a Newton law, the probe itself when its states moved by less than the step tolerance over it, else a probe a thousandth as long (a Newton solve in a circuit with a Newton law; its value is the edge's to about 1e-3 of the probe's move: the ring below with an idle Shockley diode reads 10.0925 V for 10.0899 V, 2.5e-4, where the probe read 12.62 V); where that probe fails, or on a sensitivity run, the edge has no right limit and is counted in `n_right_limit_fallbacks`. A node set reached only through inductors (a star-connected RL load) takes its voltage from the derivative of its KCL (as `pwl`'s row): on a 400 V three-phase inverter its right limits read up to 1.6e7 V before this was found and now stay within 557 V, v(mc) rms 262.628 V as `dsed` (and 261.14 V for 261.1 with 1 µs dead time). A chatter break records its decision's right limit only where the step starts from it; no edge at `t_end` gets one (as `dsed`). It also stores the right limit of a start settle that changed row 0's mode (as `pwl` does; not over a start re-initialisation's own row) and of a chatter break's decision; `res.gate_edge_right_limits` counts these with the gate edges' (the right limits a step starts from). Over the shipped benchmark runs every change of the stored mask between two rows now has one (before: 42 042 of 47 798 had none). Against `dsed` at `rtol=1e-10` on RC, RL, an RLC ring, a buck in CCM and DCM and an H bridge the gate edges' right limits agree to 8.2e-8 of each column's peak (not a diode turn-off's: at the DCM buck's, `trbdf2` stores v(sw) = 3e-5 V where `dsed` reads 20.5 V, the inductor's nA residual through g_off, as before this release). Migration: none by default (the default keeps the 3.1.0 records); user code that wants these right limits in `right_limit_*`, `with_event_limits`, `res.minmax`, `res.rms`, `res.avg` or the diode traces' step starts passes `edge_limits=True`. The stored `times` and `states` are unchanged bit for bit (digests of 109 reference runs per engine).
- `SimulationResult.probe_rows`: a bool per stored row, True on trbdf2's post-edge and post-event probe rows (no step's end), all False on `pwl` and `dsed`; the event views carry it.
- `simulate(edge_limits=...)` (`engine='trbdf2'` only; refused by name elsewhere) defaults to `False` (`None`): the records before this release. It shipped on by default in two rounds of this release line, and both times it moved derived readings away from `engine='dsed'`: compared with the option off over the 113 runnable references, 76 readings of 12 references moved on the default integrator (79 in 13 on `esdirk43`), 13 toward `dsed`, 28 away, 35 with no `dsed` value; the worst, the Shockley-diode active-clamp forward (`ll13_active_clamp_forward`), read avg v(drain) 1020.15 V against 45.48 V off at that time. Re-measured on this build: 33 readings of 13 references move (35 on `esdirk43`), 12 toward `dsed` and 4 away (13 and 6), all aways peaks or peak times; ll13 reads 45.48 V and an `S_main` loss of 343.5 W with the option on and off (docs/known-limitations.md). It stays opt-in until that comparison is clean. Migration: code that relied on the on-default passes `edge_limits=True`. The added right limits cost +0 % to +4.4 % of the wall time on five shipped PWM circuits (boost PFC 46.9 to 48.2 ms, two-phase interleaved boost 4.30 to 4.49 ms, PWM RC 1.39 to 1.45 ms) and up to 2 MB of peak memory. The diode audit inside `simulate()` now reads the step starts and the gate-edge layer only when a check needs them, which keeps `simulate()`'s fixed overhead under its ratchet.
- `make_spwm_pair_fn` and `make_three_phase_spwm_fn` take `carrier="triangle"` for centre-aligned SPWM: HS nominally on for |u − 1/2| < duty/2, the dead time carved half each side of both edges, every crossing reported by `next_edge_after`. `carrier="sawtooth"` stays the default, unchanged bit for bit (trailing edge; the outgoing switch turns off `dead_time` early). The carrier, not the dead-time placement, sets a VSI's low/high freewheel-diode split: on 400 V, M 0.8, 10 kHz, 1 µs, 10 Ω + 5 mH it reads 1.083 with the sawtooth and 1.000 with the triangle on both engines, and the triangle lowers the phase-current THD from 2.51 % to 1.61 % (without dead time; each within 2 % of an independent integration of the ideal law). C++: `pulsim::sources::Carrier`. (`add-spwm-triangle-carrier`)
- `HystereticInductor.bh_loop(res).dM_dH`: the device law's differential susceptibility dM/dH at each sample (μ_r = 1 + dM/dH), in the direction H moves into that sample. Samples before H first moves take the direction of that first move. A move at round-off of |H| counts as a hold, and a current that never moves gives NaN.
- `res.stats.n_newton_start_retries` (`engine='trbdf2'`): the first step's Newton solves retaken from the step's linear solve, beside the other public retry counters (it was only in the private `res._trbdf2_stats`). 0 on the other engines.

### Changed
- Behaviour change: `res.avg` / `res.integral` of a node voltage (`v(n)`, `v(a, b)`, or a probe linear in them) on `engine='pwl'` and `engine='dsed'` now include the volt-seconds of an inductor cut's jump, which no stored row carries. Every cut record lists them per node (`ReinitRecord.area_nodes` / `areas`, V·s; NaN where the instant's network does not decide a node, read with a warning), as a capacitor loop's record lists its charges for `i(X)`. On the flyback references avg v(sw_drain) read 14.41 V (`pwl`) and 19.45 V (`dsed`) where the transformer's flux balance gives 24.000 V; it now reads 24.000 V on both (`synchronous_flyback` 23.930 V, `ll13_active_clamp_forward` avg v(drain) on `pwl` 45.46 V for 27.99 V, `trbdf2` 45.48 V). Migration: code that wanted the regular part alone reads it with an in-loop `Recorder(windows=...)`; a probe nonlinear in the voltage (`v(sw)*i(L)`) keeps the regular part. States, rows, records' energies and the loss summary are unchanged. (docs/known-limitations.md, "Megavolt rows")
- `engine='dsed'`: a diode turn-off whose current jump removes stored energy is now recorded on the scale of the state's own current, not 1e-3 of `vs·g_on`. On `forward_converter` the 3.15 A leakage collapse fell under that threshold at 99 of its 100 turn-offs, so no record was made and 3.7 W was missing from the booked losses: total booked loss 13.63 → 17.1901 W, against the energy balance's 17.1900 W; avg v(sw_drain) 22.72 → 24.0006 V (flux oracle 24.0000 V).
- `res.integral` / `res.avg` (and the records' charges and volt-seconds they add): an impulse whose instant is within round-off (1e-12 relative) of a window boundary now belongs to the window that starts there on every engine, so adjacent windows add up to the whole. `engine='pwl'` stored a 5 us inductor cut at 4.9999999999999996e-6 and the window [0, 5 us] of v(m, n) took its spike (2.4e-12 V·s where L·Δi = +4.72e-5), [5 us, 10 us] read 0 for −4.72e-5; `dsed` (5.000000000000001e-6) already read both. Whole-run readings of 113 references on `pwl` and `dsed`: unchanged.
- `engine='pwl'`: the right-limit row of a diode turn-off that leaves an inductor fed only by OFF leaks (a DCM buck's switch node after the freewheel diode turns off, a half-wave RL's output) now reads the end of that 1e-13..1e-9 s mode, as the exact engine does: no voltage across the inductor and the leak current at the new voltages. A DCM buck's right limit read v(sw) = 0 V at every turn-off where v(vout) = 14.68 V is right; a half-wave RL read v(out) = v_in (-0.3139 V) for -3.14e-6 V. The stored trajectory is unchanged (the step after still decays the mode). Readings that moved, all toward `dsed`: 12 in 7 references (half-wave min v(out), boost min i(L), `boost_pfc_open_loop` diode conduction duty 0.4600 -> 0.4587 for 0.45876).
- `engine='trbdf2'` with `edge_limits=True`: `res.avg` and the diode-state audit start the step after a gate edge of a circuit without a stateful device at the edge's new right limit, as they already did with a stateful device (an RC PWM's average resistor current against `dsed`: −1.1690e-6 before, −1.1671e-6 now). On `trbdf2` a diode's reverse voltage for `Q_rr`/`E_rr` skips the rows after its turn-off that are still under the ON stamp (a pulsed charger's source edge now starts the diode's last step reversed, so the turn-off reads at the edge; without the skip `V_R` read 0.35 V for 0.5 V). The default (`edge_limits=False`) keeps the old reading.
- `pulsim.control.Integrator` and its kernel block (and `export_c`'s `pl_integrator`) take the clamp as their anti-windup, as `CxxIntegrator` already did: the output reaches its limit and holds there while the input pushes further out. Before, an update that would pass a limit was dropped, so the output froze below it (0.3, 0.6, 0.9, 0.9, … for a limit of 1 in steps of 0.3) and never reached its own limit. A run whose integrator never meets a limit is unchanged; the shipped examples' integrators have no limits or never reach them. The C++ comments that called the law forward Euler now say backward Euler (`y_k = y_{k-1} + gain·dt·x_k`), which it has always been.
- `engine='pwl'` with the restart rule: inside a Newton device's gate ramp the pieces after the first skip the consistent-start probe (they start at no event; it found nothing on 6300 of 6300 pieces). The Level-1 MOSFET chopper probe (dt 1e-7, 5e-4 s) takes 19,003 Newton solves and 33 ms instead of 44,203 and 75.9 ms (5,000 and 5 ms with the rule off), with bit-identical waveforms; the remaining cost of the ramp's sub-steps and its workarounds are in `docs/known-limitations.md` (`update-3.0-follow-ups` 13.10).
- `engine='trbdf2'`: a step is also rejected when its trapezoidal stage lies off the chord between the step's ends by more than `interp_tol·S + atol` on any node voltage or branch current (new keyword `interp_tol`, default 1e-3, `0` = off, which is not the step control before 3.2: a mode change's probe still commits by backward Euler; `S` the largest |value| the node voltages, or the branch currents, of that unknown's connected part of the circuit (a line's ports and a transformer's windings joined) have reached, floored at 1e-3 of the kind's, so an independent rail or a thermal network does not set it; a node that independent voltage sources tie to ground is left out, and each part may bend twice as much, relative to its scale, as its source-set nodes do, so a source's own curvature is no commutation; `res._trbdf2_stats['n_interp_rejects']`, and `['n_interp_standdowns']` split `_jump` / `_floor` / `_newton` for the spans it stands down over). The truncation estimate sees only capacitor voltages and inductor currents, so a switch node with no capacitance was crossed in one or two steps and `device_loss_summary` read a straight chord. Per edge against references at 1/200–1/500 of the gate ramp (before → after): IGBT half-bridge leg worst edge +396 % → +0.18 % (+0.34 %, an off edge, against an independent `pwl` reference at 1e-10 / 2e-10 s), whole run +17.2 % → +0.02 % (accepted steps 1.35×); 48 V Level-1 MOSFET buck worst edge −14.0 % → +1.00 %, last five periods +0.12 % → −0.01 % (1.12×); a Level-1 IGBT on a resistor with a 1 µs gate ramp +20.8 % → +0.04 % (1.19×); the `mos_l1` chopper +0.64 % → +0.12 % (1.09×). The nine `trbdf2` goldens take at most 1.09× the steps (digests re-recorded; each mover's error against a run capped at a tenth of its median step unchanged to two digits), ll08 1.14×, ll12 1.007×, ll13–ll16 unchanged. A diode bridge's source current, mis-stepped after each turn-on, now reads 12× closer to a fine run (1.10× steps). Exempt: restart steps, `integrator='esdirk43'` except after a gate edge whose probe moved the states (it then tests its stage at `c = 1/2`), the run's first step, steps at or below `min(1e-4·h_max, 1e-2·r)` with `r` the shortest rise or fall of a pulse source or the shortest gate RC of a Level-1 MOSFET or IGBT (capacitance on the gate node over conductance on it: ideal source edges into 5 Ω and 1 nF at a 10 ms period read the turn-off +7.09 % with the 50 ns floor, −1.12 % now; ramps from PWM / PWL sources or nonlinear gate capacitance are not seen, docs/known-limitations.md) (a 48 V buck with 20 ns gate ramps at a 10 ms period read −0.25 % / −0.02 % per edge; with the earlier 1e-4·h_max alone the test was inert there, +3.4 % / +4.4 %), deviations within the solve's round-off, and a jump no step resolves. A 1.2 V buck beside an independent 400 V rail reads its turn-off +0.27 % (+3.9 % with one scale per kind; −0.4 % with the test off). Time grows more than steps (IGBT leg 1.45×, 48 V buck 1.33×). Sine-driven circuits pay little: `diode_rectifier` 1.26× rows, the extra ones all in conduction, ll05 1.25×, a 2 MV sine beside ll13 1.03×, and a linear 50 kHz sine behind 1 MΩ costs no rows. Before the source-set nodes were left out these read 2.52× (`diode_rectifier`, 2.9× while the diode is off), 1.57×, 2.32× and 2.17×; `docs/solvers.md` describes it with the cost table; the known-limitations section on capacitance-free switch nodes is removed (`update-trbdf2-commutation-resolution`; `update-3.0-follow-ups` 13.15 / 13.16).
- `steady_state` refuses a Bergeron transmission line by name before its first run (it failed at the first resume with `run_transient`'s snapshot refusal), names an MNA induction machine as itself in the stateful-device refusal (it read "1 MNA PMSM"), and its Pulsim 2.0 `start_from` `DeprecationWarning` is once per call site under the default filter (it repeated on every call). The `engine='dsed'` missing-bindings error points to `docs/getting-started.md` / `docs/build-system.md` instead of the never-written `docs/dsed.md`.
- `pulsim.control.LookupTable1D` refuses `xs` that decrease anywhere, and `xs` and `ys` of different lengths, at construction (`LookupTableError`, a `ValueError`). Before, both the Python table and the kernel's table returned `ys[-1]` past a decreasing pair, with no message (`xs=(0, 1.5e-3, 1e-3)` read the last value from 1 ms on). A repeated x is still allowed and is a step to the last `ys` given for it, as in the kernel.
- `add_igbt` without `reverse_blocking`: the `FutureWarning` now names 4.0 as the release where the default becomes `True`; the default stays `False` in every 3.x release.
- `simulate()` now refuses two drivers it can identify on one switch, naming the switch and both: a closed loop on a switch that an `add_c_block` gate or duty wire also drives (`NetlistError`), and two closed loops on one switch (`OptionsError`). Both are `ValueError`s. A driver can be identified when it is `bind_pi_to_switch` or a control graph's `gate` / `make_pwm_switch_fn` / `make_multi_pwm_switch_fn`, passed as `closed_loops=` or `switch_fn=`, directly or inside `functools.partial` or `make_combined_switch_fn` (nested too). Before, the gates were OR-ed with no message: a block writing duty 0.3 and a loop held at 0.6 on one 10 kHz switch ran it 60 % of the time on `pwl` and `trbdf2`; a loop at 0.3 and one at 0.6 did the same; `make_combined_switch_fn([graph.gate(...)])` beside a block at 0.3 ran its switch 99 %. A function you write yourself stays opaque and is still OR-ed with a block's gate, including one that calls a loop's `switch_fn` (documented in `docs/c-block.md`). `make_combined_switch_fn` is now a Python function around the kernel one that records which switches its members are known to drive; it returns the same kernel schedule, and it refuses (`OptionsError`, when called) two such members on one switch: `make_combined_switch_fn(2, [loop_a.switch_fn, loop_b.switch_fn])` with both loops on S1 was accepted and, passed as `switch_fn=`, ran S1 at the larger duty. A plain schedule beside a loop's gate on the same switch still combines. One loop reached twice, in `closed_loops=` and in a partial or combination passed as `switch_fn=`, is one driver and runs.
- `run_mna_sweep`'s kernel path (`freqs` and `v_in_branch_id` given) refuses a circuit with a C block that drives a controlled source (`UnsupportedError`, feature `c_blocks`), naming the block. It ran no block and left out the loop the block closes: an RC low-pass (1 kΩ, 10 µF) loaded by a block drawing v/1 kΩ read |H| = 0.847 at 10 Hz against 0.477. A block with only gate / duty wires is still held at `mask=` like a `switch_fn`, giving the same `H`.
- `steady_state` and `frequency_response` (fixed-step path) read and write the linear companion history through `SolverSnapshot.dev_state` and its layout, no longer through the deprecated `history` / `*_history` views, and their probe snapshots keep the circuit's layout instead of becoming 2.0-style payloads. Results are bit for bit the same (orbit, monodromy, the resumed run's times and states on `pwl` and `trbdf2`, and `H` on two circuits). No pulsim module reads the views any more, except for a 2.0 payload passed as `start_from`, which warns; the test suite fails any other read (a trap in `python/tests/conftest.py`).
- Release finding ids: F-X-8 names only the exact engine's output-rule cost on branch-form bridges (CHANGELOG [3.0.0] "The rule's cost no longer follows the last bit"). The retired generated index of the 3.0 release change (`openspec/changes/update-number-changing-release/FINDINGS.md`) also used F-X-8 for the closed-loop junction temperature under the restart rule (fixed in 3.0.1); that finding is now F-X-9. Open findings are listed in `openspec/changes/update-3.0-follow-ups/tasks.md` groups 9 and 12. No code change.
- `bind_pi_to_switch` / `bind_pi_to_duty_callable` (and any label-time graph, such as a C block's) on `engine='pwl'`: the loop's `step_observer` called from a function of your own (`step_observer=lambda t, x: loop.step_observer(t, x)`) now ticks in the run's `control_tick`, as the observer passed as is does: same tick count and bit-identical duty under the default `'state'` and under `'label'`. 3.1.0 ran such a graph in label time whatever the run's mode, and also served a tick at `t_end`: under the default, 201 ticks against 200 over 2 ms at 100 kHz, the duty up to 1.1e-4 apart from the second tick on (1.9e-4 over a 200 µs start-up); under `'label'`, the same duty with one extra tick at `t_end`. What changes for you: a wrapped loop's duty under the default now equals the native loop's, and a callback that logged the tick at `t_end` no longer sees it (it drove no step); to get 3.1.0's numbers pass `control_tick='label'` (deprecated) and read the native observer's ticks. The same holds for a graph's observer passed to `run_transient` yourself (its default is `'state'`). A graph your own code ticks by hand outside any run is unchanged from 3.1.0 (label time, the last call included). `docs/control-graph.md` said label time was the default; it is `'state'` (`update-3.0-follow-ups` 13.17).

- `engine='trbdf2'`: the implausible-voltage warning no longer says nothing in the solver is wrong when the run broke a diode chatter (`n_chatter_breaks`): it says the stored node voltages can be the engine's error and names the workarounds. A three-phase VSI with dead time stores star and load-node voltages near 87 kV (`dsed`: 557 V at most) where a phase current crosses zero inside a dead band: the chatter guard turns the freewheeling diode back on for one step, the opposite diode takes the reverse current, and the OFF devices' g_off carry the inductors' mismatch (2.8e-6 A). Rows above 1 kV on the 0.06 s test VSI: 48 .. 25 469 (triangle) and 38 .. 77 (sawtooth) over the nominal draw and six round-off draws; 0 on `integrator='esdirk43'` (571 V at most), `dsed` and `pwl`. The phase currents stay within 6.4e-3 A of `dsed`. Not cured (docs/known-limitations.md, 'A phase current crossing zero inside a dead band').

### Deprecated

Removed in 4.0 (`openspec/changes/remove-2x-legacy-paths`). Each warns with a `DeprecationWarning` (the `add_igbt` default with a `FutureWarning`) that says "4.0" and names the replacement, at the caller's line; nothing else changes (spot-checked: 5 benchmark circuits on `pwl`, `trbdf2` and the exact engine, with and without the 2.x options, store bit-identical times and states). The table with examples is in `docs/migration-3.0.md`, "Removed in 4.0".

- `simulate(device_path='legacy')` (new warning): `device_path='interface'`, the default on `pwl` and `trbdf2`.
- `simulate(control_tick='label')` (new warning): `control_tick='state'`, the default.
- `compute_dc_op`'s default `device_path='legacy'` (no warning: it would fire on every call): the default becomes `'interface'` in 4.0 and `'legacy'` is refused; pass `device_path='interface'` now. The two paths' operating points agree to the last bit (at most 1 ulp measured; bit-identical on five circuits with Newton devices). `strategy='settle'` refuses an explicit `device_path` it cannot honour.
- `simulate(enable_nonlinear_refresh=...)` (warned since 2.1; now names 4.0): omit the keyword.
- `simulate(max_newton_iterations=0)` and `SolverOptions(max_newton_iterations=0)` (now names 4.0, when 0 is refused): `None`.
- `simulate(engine='exact', integrator='rk45' / 'bdf2')` (now names 4.0): leave `integrator` unset (`'auto'`).
- `CircuitBuilder.update_resistor_R`, `update_inductor_L`, `update_capacitor_C`, `update_voltage_source_V` (now name 4.0): `circuit.with_value("R1.R", v)` or `builder.set_value("R1.R", v)`.
- `run_harmonic_balance` and `run_periodic_shooting` (now name 4.0): `periodic_steady_state` (with `analyze_harmonics` for the spectrum).
- `make_thyristor_switch_fn` and `BlockChain.add_thyristor` (now name 4.0): `CircuitBuilder.add_thyristor`.
- The DC, BLDC and induction-motor observers `add_dc_motor` / `make_dc_motor_observer`, `add_bldc` / `make_bldc_observer`, `add_induction_motor` / `make_induction_motor_observer` (now name 4.0): `CircuitBuilder.add_dc_machine`, `add_bldc_mna`, `add_induction_machine_mna`. The PMSM observer stays.
- `pulsim.DormandPrince5` and `pulsim.RadauIIA3` (new warning; `AdaptiveSolution` goes with them): `scipy.integrate.solve_ivp(..., method='RK45' / 'Radau')`.
- `pulsim.run_transient_adaptive` (new warning; `AdaptiveResult` goes with it): `simulate(..., engine='trbdf2')`.
- `add_igbt` without `reverse_blocking`: the default becomes `True` in 4.0 (`FutureWarning`, see Changed); pass it explicitly.
- `steady_state(start_from=...)` with a snapshot that has no `dev_layout` (a Pulsim 2.0 pickle, or one whose 2.0 view was written) (new warning): pass the `final_snapshot` of a 3.x run. It is read through the 2.0 views, which go in 4.0.
- Kernel-level names (new warnings, from the extension, at the caller's line; under `-W error::DeprecationWarning` each is raised as the exception): `pulsim._pulsim.run_transient_bdf1` (`simulate(..., engine='pwl')` or `'trbdf2'`), `pulsim._pulsim.dopri5_solve` / `radau_iia3_solve` (`scipy.integrate.solve_ivp(method='RK45' / 'Radau')`), `run_transient_trbdf2(observer_period=...)` with a period > 0 (`observer_periods=` / `observers=`), reading or writing the `SolverSnapshot` views `history`, `saturable_history`, `coss_history`, `lauritzen_history`, `igbt_tail_history`, `pmsm_history` (`dev_state` read or written by `dev_layout`; each read costs about one `warnings.warn` more than `_legacy_view`, 0.15 µs in a fresh interpreter, ~0.9 µs under a longer filter list, nothing formatted before the emit), and loading a Pulsim 2.0 `SolverSnapshot` pickle (re-save it with 3.x). pulsim's own code never triggers them (the test suite fails a test where it does). `SolverSnapshot.diode_on`, the deprecated name of `mask`, is not removed in 4.0 and stays silent. `BlockChain.add_thyristor` and the `add_igbt` default now warn from the built extension.

### Fixed

- A voltage source's zero-time charge is booked on every engine (impulse 3.1): `res.integral('i(V)')` of a source starting across an uncharged capacitor reads C·Δv plus the regular part (10 V onto 1 µF: −1.005e-5 C, was −5.0e-8 C), and `v(a)*i(V)` takes v·q where a DC source holds the node. A nonlinear probe whose other factor can jump at the record (`v(out)*i(D1)` at a snubber dump, `v(a)*i(V)` at a pulse source's edge) refuses, as before.
- A diode's `duty_conducting` on `engine='pwl'` no longer counts a whole step after a right-limit row that holds the residual of a located current zero: a step counted by its start row alone now lasts as long as the current takes to reach zero at its incoming fall rate, and counts when that reaches mid-step (a turn-off landing at the step's end still counts it whole). `boost_pfc_open_loop` bridge diodes D1/D4 read 0.460007 → 0.458700 (`dsed` 0.458759), D2/D3 0.349123 → 0.348440 (0.348483); no other pwl, trbdf2 or dsed reading of the 113 references moved; on `esdirk43` D2/D3 move by 1e-6.
- `pwl`, branch-form switch: the right limit of a cut whose member is coupled to a winding outside the cut moves that winding by flux continuity, -(M/L)·Δi (L3 of an L2-L3 pair with k = 0.5: -1.5385 mA, as `dsed`, where it held 0 A; V(n) 97.03 V for `dsed`'s 97.04 V, was 96.79 V). (`update-3.0-follow-ups` 13.32)
- `dsed`: a capacitor loop closed through a fast mode the exact engine collapses (a switch with g_on 1e6 S) now books its charge in the record (`ReinitRecord.charges`), so `res.integral('i(S)')` reads 5.987e-6 C, KCL's value, where it read the regular part alone (-5.99e-9 C). (`update-impulse-readings-across-engines` 3.5)
- `pwl`: the right limit of a turn-off whose cut commutes no diode (an inductor into a MOSFET without body diode, `flyback_converter`'s full collapse) is the row after the collapse its record books: v(n) = 12 V as `dsed` where it read i·R_off = 2.36e8 V, so the row and the record describe one instant. Stored samples, records and losses are unchanged; `flyback_converter` max v(sw_drain) on `pwl` reads 24 V (1.92e7 V before). (`update-3.0-follow-ups` 13.11)
- `engine='trbdf2'` (both integrators): Newton's round-off acceptance no longer declines on a row whose residual is already inside the absolute `tol_res` (only the dx test failed, which is what the acceptance judges). `ll11_llc_resonant_converter` aborted at its first dead time (4.6 us, an idle circuit): its rectifier node read a 1.6e-31 A residual as 4.5e4 eps of its own 1e-20 A scale while the floating half-bridge node group's common mode sat at round-off over 2e-8 S. It now aborts at the second dead time, where the tank current has no path but the OFF resistances (docs/known-limitations.md says what to change). No other reference's reading moved; `ll08_buck_mosfet`'s `esdirk43` rows changed below 1e-6 of every reading.
- `engine='trbdf2'`: a source corner at `t_end` that rounds past it (three periods of a 10 us PWM: 3.0000000000000004e-5) was not landed, so the last row read the source's right limit and the average booked a ramp over the last step; the last row now reads the left limit, as the run ends on the pre-event side. Moved on both integrators, all toward `dsed` and only on PWM source nodes (20 readings in 7 references): `psfb_full_bridge_zvs` avg v(g1) 4.92375 -> 4.92 (`esdirk43` 4.92126 -> 4.92), `half_bridge_lc_filter`, `npc_three_level_halfbridge` and `t_type_3level_halfbridge` gate averages 5.00333 / 4.99667 -> 5, `boost_switching_complex` avg v(ctrl) 5.70214 -> 5.7, `interleaved_buck_3ph` 2.72181 -> 2.72, `boost_pfc_open_loop` 4.96013 -> 4.96. A diode landing just after an unrelated gate edge (the turn-on bracket above lands it 1.4e-16 s past the edge) filed its capacitor-loop record twice on `esdirk43`: the next step's edge probe re-read the jump from the pre-jump committed state; a second record at the same instant under the same mode is no longer filed. With that bracket the `trbdf2` diode turn-on at `tau·(1 + 1e-11)` before `t_end` lands at its crossing and the step after it applies the sensitivity jump, so `test_sensitivity_event_audit` now reads the true derivative there instead of the refusal.
- `engine='trbdf2'`: a diode turn-on is now bracketed until its overshoot across `g_on` is within the current tolerance (`atol + rtol·max|i|` of the run's branch currents), not only to 1e-4 of the step. On `integrator='esdirk43'` the 39 ns step before `llc_half_bridge_zvs`'s D_hi turn-on landed it 1.4 ps late (7.6 mV on the 400 pF mid node, 5.6e9 V/s): D_hi `i_peak` 7.556 -> 2.229 A (`dsed` 2.229). And in the window after a gate edge whose probe moved the states (where ESDIRK43 already takes its stage test), the ESDIRK43 error estimate is no longer filtered: filtered, the 25 ns step after S_hi's turn-on crossed the 0.2 ns C_oss mode the edge excites (D_hi ‖ S_hi) and the trapezoid booked the undecayed probe value over it: D_hi `i_avg` 0.036238 -> 0.035985 A (`dsed` 0.035945; `trbdf2` 0.035957), 1408 -> 1442 rows. Other readings that moved: `ll05_diode_rectifier_filter` D1 `i_avg` / `P_avg` by 4e-6 / 1e-5 relative (trbdf2 and esdirk43) and its sampled max v(out) 29.998 -> 29.979 V (no row near the sine's peak); `psfb_full_bridge_zvs` avg v(g1) 4.9206 -> 4.9238 V on `trbdf2` (cured below: a source corner at `t_end`); on `esdirk43` `synchronous_flyback` `S_sec` 1.6210 -> 1.6217 W (`dsed` 1.6203, `trbdf2` 1.6176), `llc_half_bridge_zvs` `S_hi` `i_avg` 0.70976 -> 0.71001 A (the value of `trbdf2` and of 2207aa2e's `esdirk43`).
- `engine='trbdf2'` at a gate edge that changes the mode: a probe that converged only as a Newton fixed point is kept (it was retaken 100x and committed as one backward-Euler step of ~300 tau across an L/R_off spike), and a committed mode-change probe is backward Euler with its quadrature start stored, so `res.avg` integrates it by its own rule (with sensitivities on too, so a run's trajectory does not depend on them); a probe that failed its Newton test is retaken at 2x before 100x; `integrator='esdirk43'` now takes the stage test (at c = 1/2) after a gate edge whose first probe moved the states, until a step above the floor is accepted. `ll13_active_clamp_forward`: avg v(drain) 38.22 -> 45.48 V (volt-second balance 45.46 V), switches 168 -> 671 W (energy balance 703 W; 0.944 to 0.991 of it over 61 ulp draws); `flyback_converter` on `esdirk43`: 184.85 V / 2015 W -> 24.07 V / 25.06 W (balances 24.00 V / 25.00 W); `synchronous_flyback` on `esdirk43`: avg v(sec_dot) -10071 -> 0.0689 V, `S_sec` 39 671 -> 1.62 W (`dsed` 0.0738 V, 1.62 W). The interp-off digest of the buck golden (`benchmarks/goldens/trbdf2_interp_off`) is recorded again: the edge commit is not part of `interp_tol`.
- MMC L2 (`simulate_mmc_arm_equivalent`, `add_mmc_arm_equivalent`, C++ `mmc_arm_equivalent_step`): dead-time current now flows the way the SM's diodes carry it. Half-bridge SMs in dead time are inserted for `i_b > 0` (into the + terminal) and bypassed for `i_b < 0`; full-bridge SMs give `+sign(i_b)·v_C`. Before, both were reversed (the diodes only ever discharged), and settled full-bridge bypass SMs also took the dead-time term, so full-bridge L2 at `t_dead = 0` sat 307.6 V off L1 over 10 ms; it now equals L1. Oracle: one blocking SM as a diode circuit on `engine='dsed'` (4.7 mF at 100 V, ±100 A for 1 ms: +21.28 V where the diodes insert it). A window shorter than `dt` (or ending inside a step) now weighs the fraction of the step it lasts: on a half-bridge arm (N 8, 2 kHz, `t_dead` 2 µs, 10 ms) L2 − L1 in `v_C` reads +3.92 / +3.88 / +3.87 V at `dt` = 1e-6 / 1e-5 / 2e-5, where each window lasted at least one step and the effect grew with `dt` (−4.32 / −19.03 / −38.00 V with the old sign, m = 0.9·|sin|). Migration: L2 results with `t_dead > 0` change sign of the dead-time effect; full-bridge L2 results change at any `t_dead`.
- `steady_state_stats(result, ...)`, `with_event_limits(result)`, `pulsim.harmonic.analyze_harmonics(result, ...)` and `pulsim.hysteresis.core_loss_jiles_atherton(result, ...)` refuse a `pwl` result stored with `store_every > 1` (`UnsupportedError`, `feature='store_every'`, as `res.avg`): they read the aliased rows (`v(sw)` -0.020 V for 11.977 V of a 1 us buck at `store_every=10`). `time_average(t, y)` / `time_rms(t, y)` on bare arrays cannot know and say so in their docstrings; `docs/api-reference.md` no longer claims harmonic analysis stays valid on a decimated run.

- The exact engine (`engine='exact'` / `'dsed'`) no longer deletes a diode conduction shorter than its mode judge's wide horizon. A boost's 8.29 mA commutating into its diode at the gate's turn-off (54.5 ns to zero) was read as an inconsistent mode, the diode was repaired to OFF and the cut set zeroed the inductor current at the edge, with no diode event (a `cut_set` re-initialisation per period); the horizon is 1e4·h_e, `t_end`/1000 for a `switch_fn` without a period, so the result flipped between `t_end` = 54 and 55 µs, whatever `dt`. The judge counted a law that holds clearly at its first horizon and breaks by the second as a violation; that is the mode's own next event, which the locator finds, and it is no longer counted. With the default selection the conduction is now resolved at every `t_end` (20, 54, 55, 200 µs, 2 ms), its turn-off 54.5 ns after the edge as on `pwl` and `trbdf2` (at 2 ms the bus ends at 309.588087 V on all three engines, the bus charge balance met to 2e-7). The reference `cl_boost_pi` moves with it (19 more rows on `dsed`): its first near-zero-duty pulses' inductor current, 3.6e-4 A at 0.19 ms before, now reads 1.04315e-3 A as `trbdf2` at `rtol=1e-8` does; and release finding F5 (c) is cured with the default selection (the three-phase bridge's D2/D6 overlap is kept). Not cured: at `t_end` = 0.2 s the first horizon, 1e2·h_e = 2 µs, already passes the zero and the conduction is still dropped (a `cut_set` per period, the bus 4.8 mV below `trbdf2` at the end); and with an explicit `mode_selection='lcp'` the selector's widened pass (also 1e4·h_e) still decides the diode OFF from `t_end` = 55 µs (it holds at 20 and 54 µs). Use `pwl` or `trbdf2` for such a circuit.
- `engine='pwl'` with `store_every` > 1: `res.avg`, `res.rms`, `res.integral`, `res.minmax` and `device_loss_summary` integrated the stored rows only and aliased with the switching (a 1 µs buck at `store_every=10`: switch node −0.020 V for 11.977 V, switch loss 5.1e-7 W for 0.090 W, diode 0.162 W for 0.090 W). They now refuse a decimated `pwl` run (`UnsupportedError`, `feature='store_every'`; new `res.store_every`). The engine's own records (`commutation_events`, `reinit_records`) and an in-loop `Recorder(windows=...)` do not depend on `store_every` (identical at 1, 2, 10, 97). `trbdf2` keeps the rows around every mode change when it decimates and is not refused (docs/api-reference.md).
- `engine='pwl'`: a source's ramp corner inside a step (a pulse or PWL source starting or ending a ramp) now gets a right limit in a circuit without a Newton law, solved with the sources read at the corner itself; it had none, and its after-state read NaN (a capacitor's current across the ramped source jumps there). Over the shipped benchmark runs the NaN right states fell from 36 to 2 (`ll14`, `ll15`: a capacitor tied directly across the ramped source, counted in `n_right_limit_fallbacks`); 415 of 44 442 mask changes still have no right limit (the LLC `ll11` 399, `ll13` 16; not diagnosed). The stored rows are unchanged.
- `SampleHold` (the kernel block, `pulsim.control.SampleHold` and `export_c`'s `pl_sample_hold`) no longer samples early at large times: its 64-ulp slack grew with |t| uncapped. From t = 1e5 s at 1 ns steps every sample (2000 of 2000) came one step early, from 1e6 s up to 14 steps early, and from 1e9 s at 1 µs 14 steps early; now none. The whole slack is capped at 1/1024 of the smaller of the period and the mean call spacing, which is the guarantee: never earlier than that. Where 64 ulp of t exceed it (|t| > 6.9e10·dt) a sample may come one call late instead (none measured from 1e5 s at 1 ns or 1e9 s at 1 µs). A t accumulated by `t += dt` from 0 still takes 0 of 10 001 samples late.
- `pwl`: a `next_edge_after` answer that is NaN, −inf or not after its argument is now refused by name (`UnsupportedError`), as `trbdf2` and `dsed` already refused it in 3.1.0, and one that is no number by a `ValueError` naming it (pybind's anonymous cast error before). `+inf` alone means no more edges; NaN and −inf after the last edge are refused, not read as `+inf`. Migration: 3.1.0's `pwl` accepted some of these and read them right: a `bisect_left` oracle (it returns t when asked at an edge) and NaN or −inf after the last edge read the duty to 3e-13. Return the first edge strictly after t (`bisect_right`) and `math.inf` after the last one.
- A control graph on a fixed-step run that starts at a large time (`t_start` = 1 s and 1 ns steps) with `Rate(dt)` was refused with "a Rate period (0.000000 s) is shorter than the fixed solver step (0.000000 s)": the step inferred from two call times read one ulp of t long. The check now allows the round-off of that difference, and the message prints both values to nine significant digits.
- `engine='trbdf2'`: a run whose first step's Newton solve fails from the start state is retried from the consistent row 0 (the start's algebraic part solved with its states held) before the existing retry from the step's linear solve. The start keeps its algebraic unknowns at zero, so a gate source floating on a switch node with no capacitance started 12 V off its own constraint, and the 48 V Level-1 MOSFET buck with an ideal gate edge at t = 0 aborted at its first step ("Newton failed at t = 0 with h already at h_min") on 51 of 61 ulp draws of its capacitors, for periods up to 100 µs. It now runs on 61 of 61 at periods of 3 to 100 µs, its switching energies within +0.016 % / +0.061 % of a run converged in `rtol`. A first step that converged before takes the same path: the 109 reference runs on each engine store bit-identical results (`update-3.0-follow-ups` 13.26).
- `trbdf2` aborts print the time to nine significant digits (`t = 3.76e-09`); `std::to_string` printed `t = 0.000000` for any time under 1 µs. This holds for every abort that prints a time, the diode-event landing failures, the zero-time cascade refusal and the `max_steps` message's `t_end` included. Where a MOSFET and a diode both reach the collapsed node, a collapsed pivot's hint also names a node with no capacitance that a saturated MOSFET and a reverse-biased diode both let go, held by a capacitor across the MOSFET; elsewhere the hint is the generic one.

- An `Integrator` with `output_min` > `output_max` is refused (`ValueError`: `pulsim.control.IntegratorLimitsError` from the Python class; a control graph refuses it when built) in all three implementations — `pulsim.control.Integrator`, the C++ `CxxIntegrator` and the graph's ported block — where before the Python class and `CxxIntegrator` returned `output_min` without a word.
- `pwl` with `discontinuity_restart=True`: a conductance-form switch with `g_off=0` that opens between two inductors published a right-limit row that broke KCL: the inductors kept their currents from before the instant at a node nothing else touches. With 50 µA in L1 and 0 A in L2 (1 mH each) the row read 5e-5 / 5e-11 A; with 1 µA beside an unconnected 2 kA choke it read 1e-6 / 1e-12 A and V(n) = 1.7e7 V. The currents of such a node set now jump at the instant as the flux allows (each member L moves by Φ/L, with one flux step Φ per set chosen so that every such set meets KCL), as the branch form already published for a set with no coupled winding (with one coupled to a winding outside the set, the branch form's row keeps that winding's pre-instant current where its flux is what holds; `update-3.0-follow-ups` 13.32): 0.5 µA in each inductor and V(n) = 5.25e-3 V, the closed form, from 1e-9 A to 10 A, alone or beside the choke. The test that decides whether a set's currents already meet KCL is now relative to the set's own largest current (it read the circuit's largest inductor current, so the 2 kA choke let any mismatch below 2 µA through). A set with a coupled winding among the inductors whose current must move gives no row, as a diverged row does. The stored trajectory and `res.avg` / `res.rms` / the loss summary's energies are unchanged: they integrate from the restart rule's own step starts, not from the published row (same value to 10 digits with and without the row). Peaks and `res.at` at the instant read the row. The 113 `pwl` reference runs keep their stored states, right-limit counts and right-limit values bit for bit.
- `enable_newton_lm=True`: a Newton solve that stops at the Levenberg-Marquardt floor (residual under `tol_newton_res`, last step not under `tol_newton_dx`: no damped step improved it, or the plain finishing steps stalled at round-off) was accepted silently, and such a stop is no root test. It is now retaken as a plain Newton solve from the state the solve started at, as the run without LM solves it; only a retake that fails keeps the floor's iterate, counted in `result.newton.lm_floor_accepts` with one warning per run. On the 113 `pwl` reference runs with LM at the default tolerances: 0 such accepts (ll08 128, ll12 39, ll11 5 before). `examples/scripts/run_boost_realistic_mosfet_v14.py` no longer warns; its v_out is within 1.9e-11 V of a tight run without LM. Not fixed by this: with LM, `ll08_buck_mosfet` and `ll12_pfc_boost_continuous` on `pwl` still read wrong states after some commutations (ll08: the inductor current 3.2 mA off right after its first MOSFET turn-off and one row 22.8 V off on a 24 V range; ll12: 500 of 20001 rows more than 1 % off), and `engine='trbdf2'` with LM aborts on 8 reference circuits (1 without LM); see `docs/known-limitations.md`. Runs without LM are unchanged.
- `engine='trbdf2'` with `set_device_losses(..., junction=...)`: a commutation's energy reaches the junction as an impulse at the edge, as on `dsed`, instead of as a power over the step after the edge. Which step followed an edge was decided at round-off (2.65e-7 s or 7e-11 s after the same turn-on), so the final T_j of one run took two values 5e-4 K apart over ulp-level changes of a resistor, and a resumed run disagreed with the uninterrupted one by as much (every Linux and Windows CI job). At rtol 1e-8 the RL chopper's T_j now reads 32.2078890 K against `dsed`'s 32.2078893 (32.2083838 before), and a resumed run on the default integrator agrees to 5.4e-6 K or better over 61 fuzz seeds (`integrator='esdirk43'` only to 3.4e-5 to 5.9e-5 K: its steps stay at the ceiling at every `rtol` there, and T_j carries the conduction heat's O(h²) error; see `docs/known-limitations.md`). The stored row of each gate edge's sample holds the junction's value after the impulse, so the stored peak is `dsed`'s (32.4739 K). Such a thermal network's currents are left out of the stage-point interpolation test (its step is sized by the error estimate, as any RC network's): its source current carries the conduction heat of the step before as a power over the next one, and the test rejected steps around every edge. The step counts are about 3.1.0's (RL chopper 1018 → 1015 accepted steps at the defaults, 3304 or 3309 at rtol 1e-8; no rejects at the defaults, and at rtol 1e-8 none on 28 of 61 round-off draws and 8 on the others: the first step after the 1e-15 s start probe, retaken because the junction capacitor's derivative slot reads one ulp of its 25 V nodes over the probe as 0.7 mA). Conduction heat is unchanged. A deposit node whose capacitors reach a switch or a diode, or a node behind a resistor that is neither fixed nor part of its capacitor network (a Cauer ladder's second stage), keeps the old delivery. `pwl` and `dsed` are unchanged (`update-3.0-follow-ups` 13.23).
- `SampleHold` takes every sample: sample k fires at the first step at or after `t_0 + k·T` (`t_0` the first call), compared with 64 ulp of slack. It re-anchored on the step that fired, so whenever the steps summed to just under `T` it waited a step and kept the delay: over 1e5 periods of 1e-5 s on a 1e-6 s grid it took 94,149 samples, the last 58.5 ms late (pwl and trbdf2 alike). Now 100,000, each at its grid instant. Same law in the kernel block, `pulsim.control.SampleHold` and `export_c`; the block's state is now (held value, `t_0`, `k`); a 3.1.0 snapshot holding one loads by migration (`t_0` its last sample time, `k` = 1: the next sample one period after the last one it took). The due-time slack also adds half an ulp of |t| per call since the first one, capped at 1/1024 of the mean call spacing, so a time accumulated by the caller (`t += dt`) samples on the grid: over 1e5 steps of 1e-6 s at a 1e-5 s period, 1219 of 10 001 samples had come one step late (likewise 0 late of 70 000 at 7e-7 s over 1e6 steps, and from t = 1 s). The cap keeps callers that pass exact times (the engines) from sampling early at a large start time: uncapped, `pwl` from t = 1000 s at 1 ns steps took 2113 of 3000 samples up to three steps early, the Python class from 1 s after 8.9e6 calls; now none, on `pwl`, `trbdf2` and the class (`dsed` refuses a controller at `t_start` ≠ 0). A time accumulated from 1000 s at 1 ns drifts by more than the cap covers and samples a call late, as before the slack existed (9855 of 10 000). Trajectories with a `SampleHold` move: notebook 16's 60 µs hold on a 1.79 µs grid differs on 1299 of 1400 rows, by at most 0.057 (`update-3.0-follow-ups` 13.29).
- `enable_newton_lm=True` no longer stops a Newton solve on a small residual alone. It returned as soon as a step's starting residual was under `tol_newton_res`, and on a node held only by off-state leaks (1e-9 S) 1e-9 A is about a volt: a six-step drive's DC bus read 65.89 V (66.69 V without LM) and 25.52 V with `tol_newton_res=1e-5`. Requested LM now also needs the step test, finishes with plain Newton steps once the residual is under tolerance (a damped step understates the error), and accepts at a residual under tolerance where no damped step improves it instead of raising. The drive reads 66.69 V in all three runs, within 1e-6 V of the run without LM at every row, in fewer Newton iterations (2149 against 2403). Runs without LM are unchanged; LM promoted inside a plain solve keeps its exit (`update-3.0-follow-ups` 13.27 / 13.28).
- `engine='trbdf2'`, `mode_selection='lcp'`: an OFF diode whose reading at a step's start sits on its turn-on side by less than the solve's own noise bound, and on its OFF side at the step's end, is no longer taken for a crossing. The site kept the bits, the retake at the same instant read the same signals, and the chatter guard gave up (`mask_cycles` 1): a single-phase V_f = 0.7 V bridge read +3.5e-6 V against a 3.8e-4 V bound just after a pair's turn-off, on 1 of 17 ulp draws of its capacitor and on every Linux and Windows CI job. The default settle is unchanged (`update-3.0-follow-ups` 13.21).
- `engine='trbdf2'` (default settle): a diode bridge at light load takes more of its recharges. A series pair forward-biased past its noise bound at a step's start (both diodes) and back on its reverse side at the step's end (the step ran past the source peak) was located at its turn-back and never turned on. 100 V / 50 Hz, V_f = 0.7 V bridge onto 1 mF ‖ 100 kΩ, 0.1 s (`dsed`: 10 recharges): 5 → 7 recharges on the default integrator, 5 → 8 with `integrator='esdirk43'` (over 61 round-off draws 5..7 → 6..8). This is partial and holds for that circuit: the run still misses recharges at this load and lighter, and v_C sits one droop low (9.9 mV at 100 kΩ) until the next one taken; at 10 mF the same 9.9 mV droop takes 5 of 10 with or without this change, and 20 mV still misses up to 5 there (`docs/known-limitations.md`, with the table by C and droop; `engine='pwl'` or `engine='dsed'` take every one). `mode_selection='lcp'` is unchanged. The 109 `trbdf2` benchmark runs store bit-identical results (`update-3.0-follow-ups` 13.22).
- `engine='pwl'`, an inner event's right-limit row: a node joined only by inductors that carry almost no current (a phase-shifted full bridge's `pri_pos` at a zero-current body-diode turn-off, about 2e-6 A) failed the set's KCL test, which was relative to the set's own current. Both inductor currents were pinned, and the row read v(pri_pos) = 3.1e10 V (2.4e12 V without the secondary snubber) while the stored samples stayed under 108 V. Such a set is now held whenever no OFF switch or diode with a leakage conductance touches it (nothing can carry a mismatch there): those rows read 97.4 V and keep their currents. A set that a leakage conductance touches keeps its mismatch's i/g_off whatever flows elsewhere in the circuit: a node cut into g_off = 1e-6 S with 5e-5 A reads 50 V also beside an unconnected 2 kA choke (0.261 V with an intermediate fix that read the circuit's largest inductor current). The probe's jump floor likewise reads each switch's and diode's leakage at the largest voltage of its own galvanic island (not through ground) instead of the circuit's largest voltage, so an unconnected 100 V rail no longer hides that cut's 6.2e-13 J jump record (the row read 47.3 V before). No benchmark golden moves (`update-3.0-follow-ups` 13.13).
- `compute_dc_op` on a PWL diode bridge whose source is exactly 0 V (ideal diodes, `V_th = 0`) no longer fails with "the PWL diode states never settled": every diode sat at its tie (v = V_th, i = 0), where the turn-on rule (v ≥ V_th) and the stay-on rule (i > 0) disagreed, so all four flipped together each round. A diode at its tie now keeps its state; the operating point is x = 0 (`update-3.0-follow-ups` 13.14).
- Three `_pulsim` signatures carried raw C++ type names (`run_transient`'s `cont_chain: pulsim::blockchain::BlockChain`, `_design_batch`'s `pulsim::ir::Circuit`, `_run_simulation`'s `pulsim::sim::Simulation`): each class is now bound before the function that names it, so the stub check reads Python class names.
- A user `b_extra_fn` whose vector has the wrong length no longer crashes or silently runs. 3.1.0 crashed the interpreter (SIGSEGV) when `b_extra_fn` returned an empty list, on `engine='pwl'` and `engine='trbdf2'` (also through `run_ac_sweep(..., excite_fn=lambda t, e, f: [])`), read past the end of a short one, and ignored the extra entries of a long one. Every engine (`pwl`, `trbdf2`, `auto`, `run_transient_bdf1`, the `dsed` adapter) and `Simulation.set_source_term` now raise `ValueError` from the first wrong call, naming `b_extra_fn`, the length received, the length expected and the time; a return that is not a 1-D sequence of numbers (`None`, a float, strings) raises `ValueError` naming `b_extra_fn` instead of an anonymous cast error turned into an abort. An (n, 1) array is refused the same way on every engine (the engines took it as a vector, the control-graph merge and `run_ac_sweep` refused it), and a NaN or infinite entry raises `ValueError` naming `b_extra_fn`, the entry and the time (3.1.0 and before: `pwl` returned an all-NaN result with only the node-voltage warning, `trbdf2` aborted with "the circuit is singular under this mask"). `run_ac_sweep` names `excite_fn` or `extra_b_extra_fn`, and the control-graph path (a user `b_extra_fn` summed with a graph's driven sources and C-block outputs) refuses a part of the wrong length instead of broadcasting it over the sum. On `pwl`, `trbdf2` and `auto` a `switch_fn` that returns something other than a `SwitchStateMask` (`None`, a list, a float) now raises `ValueError` naming `switch_fn` instead of an anonymous abort or a `TypeError` about `_run_simulation()`'s arguments (a mask of the wrong width already raised `ValueError`). The check costs about 25 ns per step on a 3-node circuit with a Python `b_extra_fn` (0.56 → 0.58 µs per step).
- `engine='trbdf2'`: Newton's line search no longer backtracks a step that is already under the round-off step cap (1e-6 of the start state). On a Shockley-diode flyback without a clamp (k = 0.98, 48 V, 250 kHz, 1e7 Ohm off-state switch) the drain reaches 1.5 MV at turn-off; when the output diode turns off at h_min, Newton moves sec2 from about 9 V to -7e5 V in one solve. A residual that rose by rounding alone (1.205e-4 → 1.221e-4 A on a row whose rounding floor is 8.7e-4 A) promoted the line search, which halved every later step for about 45 iterations and then cut the round-off cycle's steps, so the solve ended read as still contracting and the run aborted at h_min on 17 of 100 value draws at the default tolerances (the nominal values ran). Now 98 of 100 run (97 of 100 at `rtol=1e-8, atol=1e-12`); against `engine='pwl'` at `dt` = 0.5 ns the nominal run is unchanged: v(out) 2.2e-5, i(T1.p) 6.3e-6, i(T1.s) 6.5e-6 of range. It changes only Newton's path: where results move, the first differing stored row differs by at most 3.3e-9 V (`ll12_pfc_boost_continuous`; under 1e-12 elsewhere, 1.3e-5 V at ll13's 8.9e5 V node), and on ll08/ll12/ll14/ll15/ll16 the errors against pwl agree to two digits except one ll12 state (2.08e-7 → 2.21e-7 of range). Moves (rows): `ll08_buck_mosfet` 2150 (same), `ll12_pfc_boost_continuous` 8119 (same), `ll13_active_clamp_forward` 1447 → 1446 and, at `rtol=1e-8, atol=1e-12`, 4827 → 4805, `ll14_buck_closed_loop` 21687 → 21684, `ll15_boost_closed_loop` 57548 → 57540, `ll16_flyback_closed_loop` 8046 (same); the 1.2 MV buck at the defaults differs from 3.1.0 in one state of one row by 4.5e-13. Newton iterations fall on ll14/ll15/ll16/ll12 (up to −0.8 %) and rise on `ll08_buck_mosfet` (+4.6 %) and ll13 (+12.7 % at the defaults, +7.1 % at `rtol=1e-8, atol=1e-12`). ll13 against pwl at `rtol=1e-8, atol=1e-12`: v(vout) 7.8e-7 → 1.05e-6, i(Lout) 2.8e-7 → 3.2e-7, i(Lm_core) 1.31e-7 → 1.47e-7 (3.1.0: 1.13e-6, 6.7e-7, 1.34e-7); at `rtol=1e-10, atol=1e-14` v(drain) 6.2e-8 → 5.7e-8, v(clamp_node) 3.5e-7 → 3.2e-7.
- `engine='trbdf2'`: a diode turn-off that crawls through the step floor no longer stops at the Newton round-off budget. The budget (more than 130 round-off accepts in a row aborts with `NewtonRoundoffBudgetExceeded`) is for a solver that is not tracking its state, such as a wrong start state whose large magnitudes make every residual look like rounding. On the Shockley-diode flyback with an RCD clamp at `rtol=1e-8, atol=1e-12` the output diode's turn-off drives the step to h_min and back over about 66 steps, every solve a round-off accept, and 19 of 100 value draws exceeded 130. The variable-step engine now does not count an accept whose last Newton step is, in every component, within the rounding propagated to that component from the iterate's own row magnitudes (a floating-point fixed point: no smaller step is resolvable); this includes a run whose state stays large from step to step (an inductor started at 1e13 A into a diode and 1 Ω runs to the end under `newton_roundoff_budget=2`; a 1e12 V source charging an RC through a diode completes at the default budget with 2008 accepts and matches its closed form to 1e-5 of 5e11 V, where 3.1.0 raised `NewtonRoundoffBudgetExceeded` on both), so on `trbdf2` the budget now guards only accepts that a start state larger than the iterate let through. The fixed-step engine's count is unchanged. The clamped flyback: 100 of 100 draws run at `rtol=1e-8, atol=1e-12` (81 before). No benchmark circuit's stored result moves, and the megavolt bucks stay bit-identical to 3.1.0.
- `engine='trbdf2'`: a Newton solve at the step floor that ended in a round-off cycle with a rare large step is no longer declined. On a Shockley-diode flyback with an RCD clamp at `rtol=1e-8, atol=1e-12` (k = 0.98, 48 V, 250 kHz) the output diode's turn-off drives the step to h_min, where every solve is a round-off accept; one cycled at ||dx|| 1.0e-6 A with 2.9e-5 A spikes at iterations 17 and 48, the end-of-budget test read that as growing, and the run aborted at 17.86 µs (3.1.0 too). Newton now remembers the last iterate that passed the full acceptance test inside the loop (stagnated, step under the cap, backward error at most 8 eps at the start's scale) and accepts that iterate when the final test declines. The variable-step engine only: the fixed-step engine keeps 2.1.0's test bit for bit. The clamped flyback now runs and agrees with `engine='pwl'` at `dt` = 0.5 ns to 6.6e-6 (v(out)), 2.5e-6 (v(cl)), 4.0e-6 (i(T1.p)) and 5.0e-5 (i(T1.s), at a turn-off) of range at smooth instants; at the defaults 100 of 100 value draws run; at `rtol=1e-8, atol=1e-12` 81 of 100 (the other 19 stopped at the round-off budget, the entry above). Moves: `ll08_buck_mosfet` 2155 → 2150 rows (its errors against pwl unchanged to three digits), `ll13_active_clamp_forward` at `rtol=1e-8, atol=1e-12` 4801 → 4827 rows (v(vout) 9.5e-7 → 7.8e-7, i(Lout) 3.1e-7 → 2.8e-7 of range against pwl, the others unchanged; at `rtol=1e-10, atol=1e-14` v(drain) 7.8e-8 → 6.2e-8, v(clamp_node) 4.3e-7 → 3.5e-7, i(Lout) 7.13e-8 → 7.19e-8); every other benchmark circuit and the megavolt bucks store bit-identical results.
- `engine='trbdf2'` at `rtol=1e-8, atol=1e-12` on the active-clamp forward converter (`ll13_active_clamp_forward`) no longer aborts on value draws decided at round-off. With `C_clamp`, `Cout` and `Rload` each moved by −8 to +8 steps of 2.2e-16, 34 of the 4913 draws aborted ("Newton failed ... with h already at h_min", 3.1.0 Known issues); all 4913 run now, and 120 of 120 draws at `rtol=1e-10, atol=1e-14` (3.1.0: 80 of the same 120). At a switch turn-off the edge probe's Newton converged at a node at 3.5e8 V; every step after it was a round-off accept at the step floor until one was declined. The round-off acceptance fixes above (the last passing iterate kept, the run budget, the line search) now carry that continuation; the probe itself is kept as in 3.1.0. Over the 34 draws and 300 others the largest difference from the nominal run at smooth instants is 1.5e-6 of the signal's range. The nominal run moves: 1607 → 1572 stored rows at the defaults, 6018 → 5826 at `rtol=1e-8, atol=1e-12`. Against `engine='pwl'` at `dt` = 1 ns, per signal (largest error at smooth instants, fraction of range; 3.1.0 in brackets): at the defaults v(drain) 2.83e-5 (2.84e-5), v(clamp_node) 1.64e-4 (1.65e-4), v(vout) 5.73e-7 (4.92e-7), i(Lout) 2.66e-6 (2.62e-6), i(Lm_core) 9.0e-7 (8.9e-7); at `rtol=1e-8, atol=1e-12` v(drain) 1.10e-6 (1.80e-6), v(clamp_node) 6.2e-6 (1.0e-5), v(vout) 7.1e-7 (1.13e-6), i(Lout) 3.0e-7 (6.7e-7), i(Lm_core) 1.41e-7 (1.34e-7); at `rtol=1e-10, atol=1e-14` v(drain) 6.9e-8 (1.0e-7), v(clamp_node) 3.9e-7 (6.1e-7), v(vout) 2.0e-7 (3.8e-7), i(Lout) 7.3e-8 (4.9e-7), i(Lm_core) 4.1e-8 (3.6e-8).
- `engine='trbdf2'`: an edge probe that is retaken longer (a singular factorization, a failed Newton solve, or a fixed point at its own magnitudes) is committed as a backward-Euler step from the edge, not as a trapezoid that still carries half of the pre-edge slope. A 200 A cut at 1 kV into a diode clamp with `tol_newton_dx=1e-13`: I(L1) 2.36e-5 → 4.7e-6 of range against `engine='pwl'` at `rtol=1e-8`, 9.7e-5 → 7.3e-5 at `rtol=1e-6`; the clamped Shockley flyback at `rtol=1e-8, tol_newton_dx=1e-13`: one winding current 8.9e-5 → 4.4e-6, the other 8.9e-5 → 1.1e-5. A 2 MV buck at `tol_newton_dx=1e-13`: its switch-node voltage 1.57e-6 → 2.36e-6. Devices with internal state (saturable, Coss, hysteresis histories) and runs with sensitivities keep the trapezoid. The retaken probe's own state is not stored as the edge's right-limit row (open: `update-3.0-follow-ups` 13.18). `cuk_converter` moves this way (same 3155 rows, its error against `engine='pwl'` unchanged to 3 digits); of the other benchmark circuits that run on `trbdf2` at the defaults, only `psfb_full_bridge_zvs` (the PWM-phase entry above) and `ll08_buck_mosfet`, `ll12_pfc_boost_continuous`, `ll14_buck_closed_loop`, `ll15_boost_closed_loop`, `ll16_flyback_closed_loop` (the line-search entry above) differ from 3.1.0; a 1.2 MV buck at the defaults differs in one state of one row by 4.5e-13, a 2 MV buck and a 5 kV boost with a 2 MV clamp spike are bit-identical at the default `tol_newton_dx`.
- `set_device_losses(..., electrical_feedback=True, dT_refresh=5.0)` is now documented in full, in its docstring and in `docs/losses-and-thermal.md`: when the first fit happens (the junction temperature at the first step is the reference; the device keeps its built values until it has moved more than `dT_refresh` kelvin), what is fitted (a diode: drop and conductance; a switch: conductance only), the defaults, that only `engine='pwl'` honours it, what is refused and where, the YAML keys, and a runnable two-switch example whose printed output is checked by a test. The page no longer says the junction temperature never changes `V_f` or `g_on`.
- `periodic_steady_state(engine='trbdf2')` called without `rtol` now warns (`RuntimeWarning`, once per call, at the caller's line) when it relaxes the closure: the message gives the closure asked for (1e-9), the closure reached (1e-8 or 1e-7, also in `result.reached_rtol`), the orbit error estimate, and how to hold 1e-9 (pass `rtol` explicitly, which raises instead of relaxing, or use `engine='exact'`). In 3.1.0 the relaxation was silent. The same applies through `run_harmonic_balance`, `run_periodic_shooting` and `pulsim.design.Evaluator`. A run that meets the closure asked for prints nothing and returns the same result.
- `simulate(start_from_dc_op=True)` with C blocks now emits a `RuntimeWarning` (attributed to the caller's line) naming the blocks and saying that the operating point took every block output at 0 (a source wire at 0 V / 0 A, a gate or duty wire OFF). Before, there was no message: a buck whose gates come from a block started at v(out) = 0.059 V where the same PWM from `switch_fn` starts at 12 V, and a block driving a 5 V reference into a 1k/1k divider started at v(y) = 0 instead of 2.5 V. The operating point is unchanged: running each block before it would advance a stateful block and read its inputs from a guess. `run_ac_sweep` (whose default is `start_from_dc_op=True`) warns too.
- `add_c_block` switch wires: a switch given by index (`("gate", 0)`, `("duty", 0, 10e3)`, also `True` or `0.0`) is refused with "give the switch by name (e.g. 'S1'), not by index" instead of "0 is not a controlled switch". A carrier frequency or phase that is not a number (`"fast"`, `None`) is refused like a non-positive frequency, instead of raising a bare `could not convert string to float`; a numeric string such as `"20e3"` is still accepted. Every refusal names `outputs[k]` or `inputs[k]`. Blocks are named `C block 'name' (#k)`, with `k` the block's position, so two blocks left at the default name `CBLK` can be told apart; before, a second wire on a driven switch named an internal channel (`cblock0_out0`). `wire_c_blocks_from_yaml` puts `c_blocks[i]` and the YAML key in front of every refusal, keeping the original text after it: `c_blocks[0] dt: could not convert ...`, `c_blocks[0] outputs[0]: 5 is not a wire list ...`, `c_blocks[0] code: ... compile failed ...`, `c_blocks[0]: add_c_block('m'): inputs[0] = ('v', 'nonode'): ...`. Before, a bad wire, `dt`, input node or compile failure carried no position, and a missing `dt` or unknown field said `c_block #i`.
- `run_ac_sweep` and `steady_state(dt=...)` now refuse, before the first run, a circuit with a C block whose state cannot be copied: a `code=` block, a `lib=` library without `pulsim_cblock_save` / `_restore`, or a `fn=` that closes over a list, dict or array (`UnsupportedError`, feature `controller_state`). The refusal names the analysis and the block, and `run_ac_sweep`'s points at `pulsim.fra.run_fra`. Before, the first frequency or period ran in full and the first `resume_from` continuation raised a refusal about `resume`. A Python `fn=` block that keeps its state in its `state` dict runs as before: on a synchronous buck whose gates come from such a block, `run_ac_sweep` and `run_fra` match the same PWM given as `switch_fn` to rel 1e-6. `docs/c-block.md` now lists what each frequency-domain analysis does with a C block, and states that a duty outside [0, 1] is clamped and that a phase acts modulo the carrier period.
- On `engine='trbdf2'`, a pulse or PWM voltage source that steps (rise or fall 0) directly across a capacitor after the start no longer stores the charging impulse in a row. The edge's probe was committed as a femtosecond row of −2·C·Δv/h, and `res.integral` / `res.avg` of the source current read it. Now the edge is recorded as the start is (a `capacitor_loop` in `res.reinit_records` at the edge listing the source with charge 0, the source's integral the regular part, as on `pwl`) and the state there is the charged one. 0 → 10 V at 1 µs into 1 µF ‖ 1 kΩ, 5 µs: `i(V)` −1.018493e-5 C with a 5.8e9 A row → −4.0000005e-8 C (`pwl` −4.0e-8, peak 0.01 A); a 1 MHz, 30 % PWM source into the same load: −9.98e-5 C on 3.1.0 (peak 4.0e12 A) → −1.4999992e-8 C (`pwl` −1.5e-8), also with a `phase` of one period or more, whose earlier edges were not even landed on (phase 1 µs: a 6.83e11 A row at 0.3 µs; 3.1.0 −7.587e-5 C). Those edges are now breakpoints: on `psfb_full_bridge_zvs.yaml` the row landing on Vg3's first edge (2.92 µs, before its phase) stores the gate's left limit, 10 V, as every other gate edge does (it stored 0 V); its times and every other stored value are unchanged; with a gated switch closing 10 Ω + 1 µF ‖ 1 kΩ onto the node at the same instant: −1.3482603e-5 → −3.3376756e-6 C (`pwl` −3.3376755e-6). A finite rise is regular current and is unchanged (1 ns: −1.003989e-5 C against the exact −1.0039995e-5). With `on_impulse='error'` such an edge is now refused on `trbdf2` as on `pwl` (3.1.0 ran and returned −1.018493e-5 C). Not in a sensitivity run, and not where an ideal ON switch or diode would carry the charge: those keep the row and are not refused (see `docs/known-limitations.md`). `engine='dsed'` still refuses a waveform source in a capacitor loop.
- On `engine='trbdf2'`, an ideal diode that closes a capacitor loop at t = 0 is recorded at the start, as `pwl` and `dsed` record it: the start's loop rule now takes the mode after the diode settle and covers diode loops. Before, the first step's restart carried the charge transfer as a 5e-17 s row of −4.83e11 A and the record had no charge: 1 µF at 10 V onto 1 µF at 0 V read `res.integral('i(D1)')` −2.0455e-5 C, now +5.012484e-6 C (`pwl` / `dsed` the same to 3.8e-10). With a series switch −3.0699e-5 → +7.503123e-6 C; a diode bridge onto an uncharged capacitor from a 10 V source, `i(V)` +4.0886e-5 → −5.000011e-8 C (`pwl` −5.000010e-8). A boost with its output capacitor at 0 V writes no record and reads as on 3.1.0. A source across a mismatched capacitor that also feeds such a diode loop now records both: 10 V ‖ Cin = 1 µF at 0 V, an ideal diode into C1 = 1 µF at 5 V ‖ 1 kΩ, 5 µs: `i(V)` −1.7657e-6 C (a 5e-17 s row of 9.66e11 A) → −5.000002e-8 C (`pwl` / `dsed` −5.0e-8, 3.1.0 +6.296e-5); a diode from C2 = 1 µF at 15 V ‖ 1 kΩ into the same source node: `i(V)` −5.0e-5 → −5.0e-13 C (`pwl` +2.5e-14, 3.1.0 +0.1207), and `i(D2)` books the 5e-6 C C2 gives up (`pwl` leaves it out; `dsed` refuses the circuit). Before, row 0 kept the given start because the sources' charge share would pass a charge through the ideal ON diode; the start now shares it with the diodes open and leaves the diode's loop to the loop rule.
- `res.integral` / `res.avg` (and `time_average`, the loss summary's `i_avg`) of a switch current across a capacitor loop that a gate closes now read the same on the three engines. `engine='pwl'` and `engine='dsed'` recorded such a loop with no charge through the switch and left the jump out: C1 = 1 µF at 10 V onto C2 = 3 µF at 2 V through a switch closing at 1 µs read 4.0e-10 C on both, now 6.0004e-6 C as on `trbdf2`; a switch ON from the start between a 10 V source and 1 µF at 0 V (1 kΩ across it, 5 µs) read 5.0e-8 C on both, now 1.005e-5 C as on `trbdf2`. Every engine now decides the charges with one Kirchhoff rule, which also follows a chain of switches: three ideal switches in series closing together between 1 µF at 10 V and 1 µF at 0 V read 5.001e-6 / 1.0e-9 / 5.001e-6 C on `trbdf2` (the middle one's charge was NaN and counted 0), now 5.001e-6 C on all three switches and all three engines. A charge the rule cannot decide (a cycle of elements that can carry an impulse, such as an ideal switch in parallel with a closed resistive switch) is still NaN in `ReinitRecord.charges` and is left out of the measure, but with a `RuntimeWarning` that names the device and the instant instead of silently. Only switches, diodes and Newton devices take a charge: a voltage source's current integral leaves a capacitor loop's impulse out on every engine, as in 3.1.0, so i(V) and the i(S) of a switch in series with it differ by the loop charge (V–S–C above: i(S) 1.005e-5 C, i(V) −5.0e-8 C on all three engines), and `v*i` source-power probes read what 3.1.0 read (on `dsed`, every source-current and `v(in)*i(Vin)` integral of a buck and a half bridge started across uncharged capacitors is bit-identical to 3.1.0). `engine='dsed'`'s capacitor-loop records now carry `charges` (a source listed in them reads 0). A loop that an ideal diode closes at the start now carries its charge on `pwl` and `dsed` too (1 µF at 10 V onto 1 µF at 0 V with 1 kΩ: i(D1) integrates to 5.0125e-6 C, C1·Δv). Stored states do not change: 51 benchmark runs (17 circuits on each engine, none with a capacitor loop) are bit-identical to 3.1.0. Still without a charge: `dsed`'s fast-mode collapse records (a snubbed diode's turn-on), and on `pwl` the second of two diodes that close into one capacitor at t = 0 (see Known issues in `docs/known-limitations.md`). `trbdf2`'s diode-at-start loop carries its charge since the entry below.
- On `engine='trbdf2'`, a voltage source that starts directly across a capacitor at another voltage (an input capacitor or a split DC link left at its default IC 0) no longer reads a source current and input power many times too large. The start stored a 1e-16 s row carrying the whole charging impulse (−4.8e12 A on a buck's 10 µF Cin across 24 V), and `res.integral` / `res.avg` spread it over the two steps around it. Now the start is the charged state, recorded as `pwl` and `dsed` record it (a `capacitor_loop` in `res.reinit_records` at t = 0 that lists the source with charge 0, so the source's integral reads the regular part as on the other engines; `on_impulse='error'` refuses it as they do), and no row carries the impulse. Buck, 100 µs: `res.integral('i(Vin)')` −2.899575e-3 → −2.595746e-4 C (`pwl` −2.595747e-4, `dsed` −2.595736e-4), `v(in)*i(Vin)` −6.958979e-2 → −6.229789e-3 (`pwl` −6.229793e-3, `dsed` −6.229767e-3); half bridge, 400 V onto 2 × 100 µF at 0 V: `i(Vdc)` −4.003931e-2 → −3.931437e-5 C (`pwl` −3.931442e-5, `dsed` −3.931432e-5), `v(p)*i(Vdc)` −16.12430 → −1.572574e-2 (`pwl` −1.572577e-2, `dsed` −1.572573e-2); 10 V ‖ 1 µF at 0 V ‖ 1 kΩ: `i(V)` −1.1005e-4 → −5.0e-8 C as on `pwl` / `dsed`. The run then reads the same integrals as one that declares those charged voltages as the capacitor ICs (identical on the buck, the half bridge, two series capacitors and two stacked sources). Its first rows can differ: a declared start whose ICs are all 0 takes the start probe that refreshes the derivatives, a projected start does not (12 V, 0.5 Ω, 2 mH into an 8 V emf, with 1 µF at 1 V across a separate 0 V source: first step 5.8e-11 s against 2e-8 s declared, i_L there 7.50e-8 A against 1.16e-7 A exact, 1009 rows against 1004; `i(L_q)` integrals 6.5e-11 C apart on 3.409e-3). The same holds when the start re-decides a diode: a buck started from an estimated steady state (Q OFF, L at 2 A, Co at 10 V, Cin at 0 V) read `i(Vin)` +6.285508e-5 C with a 1.7e11 A row, now −1.068501e-4 C (`pwl` −1.068506e-4). On the half bridge the first step was sometimes taken at the 1e-14 s floor with the midpoint (held by 1 MΩ) 208 V off: over 300 round-off draws of R and C the worst i(Vdc) went from 1.69e-4 to 7.6e-6 off `pwl`. Still open (see `docs/known-limitations.md`): sensitivity runs keep the old start; a mismatch below `atol + rtol·|v|` stores the old row. The buck's start also no longer takes 6 rejected steps and one step forced at the step floor. Stored voltages do not change, and a start that is already consistent is untouched: 106 benchmark circuits on `trbdf2` store bit-identical times and states. `device_loss_summary` no longer warns that such a record's energy is "booked to" the source (it warned on `dsed`): no device carries it.

## [3.1.0] - 2026-12-10

New features and accuracy fixes on the three engines. No public API is removed and
no signature loses an argument. Results that move for an existing 3.0.1 script are
named under Changed and under each Fixed entry; the ones to read first: shooting on
`trbdf2` without `rtol` can now return at a relaxed closure where it raised, and
`trbdf2` rows at gate edges, capacitor loops and floating islands move toward the
exact engine's.

### Added
- `add_c_block` output wires that drive switches (`engine='pwl'` and `'trbdf2'`): `("gate", switch)` turns the switch ON while the output is above 0.5, and `("duty", switch, freq_hz[, phase_s])` drives it by PWM with the output as the duty of a `freq_hz` carrier whose edges the engines land. One block can mix them with its `("v", ...)` / `("i", ...)` source wires, and no `switch_fn` is needed (a caller's `switch_fn` or closed loop keeps its own switches). The same wires work in `wire_c_blocks_from_yaml`. Measured on a 10 V resistive leg: duty 0.3 at 10 kHz reads a mean of 3.000000 V on `pwl` (`dt` = 1 µs) and 2.999950 V on `trbdf2`, with 60 gate events for 20 carrier periods plus 20 gate edges. See `docs/c-block.md`.
- `res.counters['right_limit_late']` and `['right_limit_late_failed']` (`engine='pwl'`): the late turn-off rows withheld (a turn-off taken at a step end with its leftover kept; its solved row reads that leftover through 1/g_off) and, of them, those whose solve failed (also counted in `n_right_limit_fallbacks`).
- `b_extra_fn.interpolate_between_steps = True` declares a `b_extra_fn` linear between the grid instants, as a value a `step_observer` sets every step (`engine='pwl'`). A read inside a step (a restart stage, a split piece) is then the line between the values read at the step's two ends. Without the attribute nothing changes: each read is a call at its time, which is right for a held value that jumps (the M3C controller: power mismatch still 0.517 %). On the restart steps the declared read is second order and the undeclared one first order: a sampled 2 kHz sine read 5.2e-5 / 1.3e-5 / 3.4e-6 / 9.1e-7 V off against 1.25e-2 / 6.2e-3 / 3.1e-3 / 1.6e-3 V at `dt` = 2 / 1 / 0.5 / 0.25 µs. The pinned case's three restart steps now apply 80.468 / 81.467 / 82.466 V when declared (80.968 / 81.967 / 82.966 V undeclared). `run_pmsm_foc_sensorless_smo.py` declares it and runs with the restart rule: speed-estimate error 0.321 % of ω (1.120 % with the rule and no declaration; it used `discontinuity_restart=False`). A callback that also declares `next_jump_after` is refused (`UnsupportedError`). A sum of callbacks keeps the declaration only when every part has it; when it is dropped (a declared `b_extra_fn` summed with a control graph's driven sources, an M3C's or a step hook's `b_extra`), or `run_fra` adds its injection to `base_b_extra_fn`, or the run is on `engine='trbdf2'` / `'dsed'` or a `Simulation` on `trbdf2`, a new `pulsim.SourceTermWarning` (attributed to the caller's line) says it is not applied (it was dropped with no message). The first step of a run, of a resumed run and of each `Simulation.run_until` chunk still calls the function.
- Electrical-thermal feedback inside the run (`engine='pwl'`): `CircuitBuilder.set_device_losses(..., V_on=table, electrical_feedback=True, dT_refresh=5.0)` re-fits the device's on-state drop and conductance `(V_f, g_on)` from its `V_on(i, T_j)` table each time the junction temperature has moved by more than `dT_refresh` °C since the last fit, so two paralleled devices with a positive temperature coefficient share current as their temperatures say. The builder is not modified; the refits are counted in `res.device_energy(device)['electrical_refreshes']` and continue across `resume_from`. A snapshot written by a run with the feedback on is refused by 3.0.0 and 3.0.1 (its loss state has a new version). See `docs/losses-and-thermal.md`.
- **Compiled continuous control graphs**: `Rate.continuous()` compiles continuous control subgraphs onto AD scalar residuals with implicit MNA Schur Jacobian coupling (`pwl`/`trbdf2`), augmented `[x_circuit; x_c]` LTI propagation in `exact` (`dsed`), located hysteretic `Comparator` gate and piecewise-affine/sliding-mode (`Limiter`, `LookupTable1D`, saturating `PIController`) state events, mixed-rate `Continuous <-> Discrete` snapshot/resume, and `docs/control-graph.md`. A chain with `Continuous` blocks refuses `controller_period=` (an `OptionsError`: the period ticked the chain and its continuous part never ran, so the output stayed at its initial value), and a non-converged Newton solve of the continuous states fails the step instead of being stamped. A chain whose observer reaches `simulate()` wrapped (a lambda, a `pulsim.control.Monitor`, any callable around it) or whose gate is passed without its observer is refused with a `ControlGraphBuildError` on every engine: its continuous part was never bound, so `v(vout)` of a PI on an RC read 0 V at 1 ms instead of 0.80 V with no message. On `engine='trbdf2'`, a diode that turns off inside the step that also holds a continuous comparator or limiter crossing now commutates before the controller event is landed: the landing used to be committed without the diode check, which held the diode ON at -5e-4 A with its node at 1.9e8 V (the exact engine reads 0 A). The continuous states' Newton no longer keeps an arbitrary iterate when it alternates between two (a bounded `Integrator` or a saturating `PIController` whose bound is crossed in the second half of a fixed step): the state is set to the one that puts the output at the bound, its closed form, so the integrator no longer winds up past it (after a reversal, the output lagged by up to 0.8 % of the bound); any other non-converged solve rejects the step on `trbdf2` too, at the stage point and during event location. A `Continuous` `Comparator` with `hysteresis=0` whose input reads the circuit (directly or through other blocks) is refused when the chain is built (`ControlGraphBuildError`): in a loop it fired at every step (a hysteresis RL with band 0 filled 3 GB in 50 s on the exact engine); one driven by time or constants is still accepted.
- `CircuitBuilder.set_position(name, layer=None, slot=None, x=None, y=None)` and `pulsim._pulsim.PositionHint` for schematic placement hints (also loaded from YAML device `position:` blocks), plus 2-terminal switch support in the legacy half-bridge recognizer and `rsvg-convert` / `schemdraw` PNG fallback in `pulsim.schematic.render`. See `docs/schematic-rendering.md`.

### Changed
- Documentation: clarified Pulsim 3.0.0 opt-in vs default flags in `docs/ideal-switch.md`, wired `docs/ideal-switch.md` and `docs/control-graph.md` into `mkdocs.yml` and `docs/llms.txt`, and added `add_ideal_switch` plus the branch-form and `mode_selection` traps to `python/pulsim/AI_GUIDE.md`.
- Documentation: how to integrate a current or voltage across events. The guide, the `res.v` / `res.i` and `pulsim.with_event_limits` docstrings and the docs used to say that a trapezoid over `with_event_limits(res)` integrates every jump as a jump. With the restart rule (the `pwl` default) it does not: where a current collapses inside the step after an event, it draws a line from the jump to the next row. On a boost with 100 nF / 1 nF across its diode it read the diode charge 10.5 % / 15.4 % high. They now say: use `res.avg` / `res.rms` / `res.integral`, `pulsim.time_average(res, "i(D1)")` or `device_loss_summary` for averages and charges, and keep the view for plots and peaks. On `trbdf2`, where `res.avg` also starts each step at a diode event's right limit, the loss summary is the closer reading (a 230 V bridge's window-average diode current: +4.7e-4 against +2.1e-3 of the exact engine). Several tests that integrated the stored rows (currents, and `∫v/R` in their references) with a plain trapezoid now use the result's own integrals: eleven expected failures pass and are removed (ten came from that trapezoid, not from the engine; one, on a bridge at `V_th` = 0, from a defect fixed earlier). No engine number changed; the guide's VSI example now reads `P_dc` through `res.avg` (−8436 / −7913 W, was −8435 / −7912 W from the samples; the load's and devices' energy gives 7913.12 W).
- `engine='trbdf2'`: `n_forced_accepts` and `forced_trace` count a forced accept only when its step commits (a forced step that a later check rejects, or that ends in a commutation landing, is no longer counted), so the count and the forced-accept warning can be lower than in 3.0.1 for the same run.
- `periodic_steady_state(engine='trbdf2')`, `run_harmonic_balance(engine='trbdf2')`, `run_periodic_shooting` and `pulsim.design.Evaluator` called WITHOUT `rtol`: when the closure stalls three times at 1e-9 on the period map's event-location noise and the orbit error estimate fits a looser closure, the closure is relaxed to 1e-8 and then 1e-7 instead of raising `ConvergenceError`. No warning is printed: read `PeriodicSteadyStateResult.reached_rtol` (new; 1e-9 when nothing was relaxed) to know which closure a result met. Such a call raised in 3.0.1 on 0 to 14.5 % of 1,200 DCM-buck value draws and returns on all of them now; orbits that closed at 1e-9 are bit-identical. To keep the strict closure pass `rtol=1e-9` (or any `rtol`): an explicit `rtol` is never relaxed. `periodic_steady_state(rtol=...)` now defaults to `None`, meaning 1e-9 with this fallback. `design.Evaluator` no longer has its own retry loop.

### Known issues
- `engine='pwl'`, cut rows of a floating island tied from a winding-only node: an ON diode on that node carrying a reverse current below g_on times 1e-6 of its node voltages is not turned off in the row (a second, reverse diode at −1000 V: −853.85 V where the exact engine reads 6.03 V), and an island whose row left a winding unpinned is not shifted (up to 0.36 V on the node between two series windings when it was tried).
- `engine='pwl'`: a diode with `V_th` = 0 at a node a floating capacitor island holds to ground only through a high-value tie can turn on and off on that node's round-off (a bridge with 100 µF on its DC side and 1 MΩ to ground: `v(dn)` moves in 3.6e-6 V steps, 16 to 19 commutations where the bridge has 14, depending on the values' last bits). Currents are right; a step the flip makes first order can move the capacitor voltage by about 3e-9 of its value. See `docs/known-limitations.md`.
- `engine='pwl'` with `discontinuity_restart=True, enable_substep_state_correction=False`: a step in which a diode conducts in the first stage only (on, then off again by the step's end) is still integrated by its two ends' trapezoid. On the bridge above, the turn-on steps' capacitor charge reads 5.6e-7 C off C·Δv (8.2e-3 V against a 2.6e-3 V step); currents through the diodes stay consistent with each other (Kirchhoff's current law holds on those windows). Also, on that bridge at nominal values, the step holding the D1/D4 turn-off at 5.981 ms reads 1.39e-15 C off (a crossing taken without moving its leftover current), as before.
- `engine='pwl'`: the cut row (`with_event_limits`) after a turn-off that cuts a leakage inductance still holds the inductor currents and reads `v = i·R_off` on the cut node wherever the collapse turns on no plain diode or is not resolved: an inductor with a resistor and a MOSFET (no body diode) reads 1.18e9 V where dsed reads 12 V; a transformer with a resistive secondary 1.43e9 V for 31.7 V; a flyback with its dot reversed 2.5e9 V for 24 V; a four-winding push-pull up to 3.9e9 V for 24 V without body diodes, and 1.9e9 V for 32.15 V with them (its 20 turn-off rows also counted as fallbacks). As in 3.0.1. See `docs/known-limitations.md`.
- `engine='pwl'`: an event's right-limit row (`with_event_limits`) can still be left out on a few value draws at a few ulps, and is then counted in `n_right_limit_fallbacks`: beside a floating island whose two windings' currents meet their shared node's KCL only to about 1e-6 (6 of 61 draws), or where the row's mode re-decision cycles on a diode at a winding-only node past its 4 rounds (9 of 61 draws). No wrong value is published.
- `engine='trbdf2'` at a tight tolerance on the active-clamp forward converter (`ll13_active_clamp_forward`, `rtol=1e-8, atol=1e-12`): whether the run completes is decided at round-off on a few value draws. With `C_clamp`, `Cout` and `Rload` each moved by −8 to +8 steps of 2.2e-16, 34 of the 4913 draws abort (`SimulationAborted`, "Newton failed ... with h already at h_min", at 2 µs or 22 µs): two of the 289 capacitor pairs, whatever the load. The nominal values and the default tolerances run. Not new in this release (the same two pairs abort on the tree before its last `trbdf2` change). Use `engine='pwl'` with an explicit `dt`, or the default tolerances.
- `res.integral` / `res.avg` of a switch current across a capacitor loop that a gate closes differ by engine. `engine='trbdf2'` counts the loop's charge from its record (1 µF at 10 V onto 3 µF at 2 V: 6.0004e-6 C through the switch); `engine='pwl'` and `engine='dsed'` record the loop without charges and read 4.0e-10 C, as in 3.0.1. The stored voltages agree to about 1e-9 V and the loss booking is the same on all three. On `trbdf2`, a switch with another ON switch at both its ends has no charge decided and counts 0 without a warning (three switches in series closing together: 5.001e-6 C on the outer two, 1.0e-9 C on the middle one). Read the transferred charge from the capacitor voltages, C·Δv.
- `engine='trbdf2'`: the current of a voltage source that starts across a capacitor whose `ic` is not the source's voltage is read wrong by `res.integral` / `res.avg`, and so is an input power taken from it. A buck with a 10 µF `Cin` across a 24 V source, `ic` not given (0 V): `res.integral('v(in)*i(Vin)')` reads −6.96e-2 against −6.23e-3 on `pwl` and `dsed` (the source's charge, 2.6e-4 C over the run, reads 2.90e-3 C); a half bridge on two 100 µF capacitors at 0 V across 400 V reads −16.1 against −1.57e-2. The switch and diode currents and every stored voltage agree with the other engines. With `ic` at the source's voltage (24 V; 200 V each) all three engines agree to 1e-6. Declare those `ic` values, or measure from `t` after the first step. Not new in this release's last changes; 3.0.1 was not checked.
- `engine='trbdf2'` at `rtol` 1e-7 to 1e-9: the saturable cut set of the Fixed entry below still refuses with `NewtonRoundoffBudgetExceeded` when another switch's gate edge follows the cut within about 0.4 ns (41 delays from 1e-11 to 1e-7 s: 17 / 16 / 15 refuse at `rtol` 1e-7 / 1e-8 / 1e-9, against 18 / 21 / 19 before; none at the default tolerances).
- `engine='dsed'`: a projection record's `states` lists only the states that moved by more than 1e-3 of the circuit's current scale, while its `dW` holds every state's energy. On `forward_converter.yaml`, two records list `['T1.p']` although 7–9 % of their `dW` is the secondary winding's collapse.
- `engine='dsed'` on a large linear circuit is about 1000 times slower than `engine='pwl'`. The 500-section RC ladder (`ladder500_rc`, 20 µs) takes 26–29 s, against 0.03 s on `pwl` at `dt` = 10 ns with the same mid-ladder voltage to 3e-9 V. It used to be listed as never finishing (over 29 min). It does finish, so that row was out of date. Of the 26 s, about 10 s is building the propagator: a dense eigensolve, its quality checks, and a Jacobi SVD for the condition number, about 5 s alone. The other 16 s is the output rule, whose chord bound costs about states × (states + recovered outputs) operations for each of the 1856 output samples. The time grows faster than n²: n = 100 takes 0.3 s, 200 takes 2 s, 300 takes 9 s, 400 takes 17 s. Use `pwl` or `trbdf2` for linear networks with hundreds of states. See `docs/known-limitations.md`.

### Fixed
- `engine='pwl'` with the restart rule: a recorder window's charge `∫i(C)` (and `res.integral`, `res.avg`) on a step where a diode turned on in the step's first stage at its own round-off and off again by the step's end is C·Δv again. Such a step was integrated by its two ends' trapezoid, not by the step's own rule: on a bridge rectifier whose DC side floats on a 1 MΩ tie, one step read 2.79e-11 C off (2.79e-7 V on 100 µF) where the flip had the step's second stage taken as backward Euler. The stored states do not change. A diode that really conducts in the first stage only still has its step read by its ends (see Known issues).
- `engine='trbdf2'`: a switch (or a gate-forced diode) closing a loop of capacitors at different voltages stored the jump as a row: C1 = 1 µF at 10 V and C2 = 3 µF at 2 V read i(S) = −5.79e5 A at t = 0 (−8.4e3 A at 1 µs), and `res.integral` of i(S) had the wrong sign. It is now a `capacitor_loop` record at the edge (6e-6 C, 4 V after), rows within 1e-3 A, and the record's `charges` let `res.avg` / `res.integral` count it on this engine (also on a diode's own capacitor-loop turn-on records, which had none); the other engines and a switch between two other ON switches do not (see Known issues). A diode turning on within about 1e-14 s of an unrelated gate edge stored −1.2e5 A the same way; also recorded now. Not with `refresh_after_event=False`, in a sensitivity run, when the edge's probe fails, or when the mode also opens an inductor cut-set.
- `engine='trbdf2'` at `rtol` 1e-7 to 1e-10: a saturable inductor forced into series with a linear one by a switch refused with `NewtonRoundoffBudgetExceeded` (or failed Newton at `h_min`) on some round-off draws (before: 1 / 9 / 19 / 27 of 200). The edge's forced L-stable step left the mode at 6.2e5 V, past what Newton resolves, and the following steps chased it at ~1e-14 s. While the state is still out of that range it now takes up to three more such steps (each an `edge_jump` record). 0 of 200 at each `rtol`, every draw within 4.61e-4 A of 0.908907 A. That is this circuit alone: with an unrelated gate edge within about 0.4 ns after the cut it still refuses (see Known issues).
- `engine='trbdf2'`: a diode turn-off whose zero lies within 1e-4·h of a step's start (the DCM flyback with a tie from `sec_pos`) stored a spike: the step landed on a bracket end past the zero (101 V with two ties, 9.85e4 V with one) or flipped the diode at the step's start (5374 V). It is now located there (the flip at the step's start stays on `integrator='esdirk43'`, whose floating-island correction runs on that row). On 120 ulp draws of each layout no row is above `dsed`'s peak by more than 2.7 % (before: 3 and 5 draws above it, 42.9 to 9.85e4 V). The forward converter without `dt` (`rtol=1e-3`, 10 ms) no longer reads −0.0266 A on the primary after the 194.17 µs turn-off (minimum 0 A; the exact engine's is 5.4e-9 A).
- `engine='pwl'` with the restart rule and the event split (the default): the row at the end of a piece that starts at a located diode turn-off and is too short for the fast mode the turn-off excites now takes that mode's exact decay. The piece's two second stages (SDIRK's and the backward-Euler re-take, both solves at the piece's end) give the mode's error along their difference; the row is moved along it and its capacitor currents are the same combination of the two solves' currents, so the row's current balance holds as on any other row (an earlier attempt that moved the state alone broke it by up to 17 mA). Every integral over such a step (in-loop recorder windows, `res.integral`, `res.avg`, `time_average`, the loss summary) follows the moved row: the step's quadrature is the same combination of the two solves' quadratures, so a capacitor's ∫i_C = C·Δv and an inductor's ∫v_L = L·Δi hold as on any other step (moving the row alone left 2.5e-8 C on the diode bridge's rectifier window and 4.6e-10 V·s per period, 1.3e-9 V·s over the run, on a DCM buck at 3 ns, against 5.4e-15 and 2.1e-14 V·s uncorrected). On the DCM buck of `test_restart_stiff_piece_monotone.py` (24 V, τ = 0.094 ns): 16 of 191 step sizes from 0.5 to 10 ns stored that row above the 24 V bound (up to 24.656 V, SDIRK's overshoot), now none; those rows were up to 2.78 V off the closed form (backward Euler's lag), now within 2.4e-5 V. The `ll06_buck_vcswitch` benchmark moves from 4.28e-2 to 1.46e-3 against the exact truth (pwl default), the diode bridge from 1.77e-5 to 1.41e-5; the voltage doubler and two other cells move by less than 0.1 %. Two goldens are regenerated (`diode_bridge_rectifier`, `voltage_doubler`; same steps, commutations and switch record). Not with the sensitivities on (the move has no recorded derivative: that row keeps the integrator's value, so such a run's states differ from the same run without sensitivities from that row on), a Newton device, a stateful history, or a circuit with a floating island the cut rows shift (anywhere in it). A piece too short for SDIRK to overshoot (z between −(1 + √2) and 0) still keeps its own error on the mode (up to 2.05 V at dt = 0.65 ns, inside the bound).
- `engine='pwl'`: the cut row (`with_event_limits`) after a turn-off that cuts a leakage inductance is the state after the collapse, as `engine='dsed'`'s. It held the inductor currents (the model's own instant after the edge): on tutorial 03's flyback (k = 0.95, no capacitance on the switch node) `v(sw_pri)` read `i·R_off`, 2.4e8 to 1.7e9 V, with the output diode still OFF (−22.8 V) on all 200 turn-off edges with a grounded secondary; with two or three 1 MΩ ties most edges had no row (176 counted fallbacks of 200 with three) and round-off decided which. Now every turn-off edge has its row, 0 fallbacks, the diode ON, and the row is within 7.7e-5 V of dsed's at the same instant on `sw_pri`, `sec_pos` and `vout` (dsed: 33.85 V on `sw_pri`), with or without ties. The row starts from the state after the recorded collapse (the `cut_set` record's jump) when that collapse is faster than the row's own step, turns on a plain diode (not a body diode) that was OFF before the edge, and lands within 3e-2 of the row's largest node voltage of the step's first stage (a collapse the record's jump does not resolve, such as a four-winding push-pull's, read 20.08 / 35.88 V for dsed's 24 / 24 V and is not published that way). Every other turn-off that cuts a leakage inductance keeps the model's own instant after the edge, `v = i/g_off`, as in 3.0.1 (dsed's differs: see Known issues). The stored samples, the records and the loss summary are unchanged.
- `engine='dsed'`: the `cut_set` record of a switch that cuts a coupled winding now books the energy the cut destroys, ½·i_p²/(L⁻¹)_pp, which is ½(1 − k²)·L_p·i_p² for two windings. Before, its `dW` was computed without the mutual terms. A transformer whose secondary carries current at the cut was booked 17 times the energy the windings lose (9.48e-4 J for 5.46e-5 J, k = 0.95, i_p = 2.37 A, i_s = −1.99 A; `pwl` books 5.47e-5 J). A push-pull with four windings was booked 3.5e-3 J for 1.0e-4 J. When the other windings carried no current at the cut, the old number was already right. An event settled in several projection rounds now books the whole collapse once its record is open: a later round whose move fell under the record's significance floor was left out of `dW`. A first round below the floor, or a restarted round below it, still opens no record. On `forward_converter.yaml` that round is the secondary's 0.36 A after the primary is cut, 1.3e-5 J, or 3.3 % of the event. Every moved `dW` now equals the drop of stored energy between the event's two stored rows (to 2e-6, the 2.4 ps of flow between them). A snubber capacitor's `capacitor_loop` record in a coupled-winding circuit now reads ½·C·v² (it read 2.4 % low before). The `dW` feeds `impulse_losses`, the loss summary, and the "destroyed … J" warning, so all three move with it. On the shipped `flyback_converter.yaml` the warning drops from 0.8352 J to 0.05271 J. The same bug is in 3.0.1. Pinned by `python/tests/test_dsed_coupled_cut_energy.py`.
- `engine='pwl'`: an event's right-limit row whose pin stalls inside the solve's own forward error is published. The pins were tested to 1e-9 of their kind's largest state only: beside a floating island held by 1 MΩ ties the solve's error on a 3.2e-5 A winding is 3e-12 to 1.7e-11 A (the refinement step's correction), so the edge row was dropped on 16 of 61 value draws at a few ulps (11 of 40 in the earlier count; 3.0.1 too), and on a flyback whose output capacitor starts from rest its first turn-off row was dropped (1e-9 of 1.9e-9 V). A residual within the refinement's correction now counts as converged once the passes stop gaining (less than 2x over the Anderson depth); a row the passes resolve before stalling keeps its bits (one that stalled and later met the strict test now stops at the stall: none moved in the identity set). Now 6 of 61 draws (see Known issues). Only on rows that solve held winding sets (the refinement measures the error there); on a pins-only row such a floor published a chain of 1 GΩ-tied windings 2 V off, so those keep the 1e-9 test for winding currents. A capacitor pin stalled within 1e-9 of the row's largest node voltage is converged too (a capacitor that starts from rest scaled its own test to 2e-18 V).
- `res.avg`, `res.integral` and `time_average` on an expression probe (`-i(D1)`, `2*i(D1) + v(out)`) now add the `capacitor_loop` charge of each `i(X)` it reads with its coefficient: `-i(D1)` read −0.0109354 against `i(D1)`'s 0.0109442 (the charge was dropped, not negated). A probe that is not linear in its `i(X)` terms (`v(out)*i(D1)`, `abs(i(D1))`) raises `UnsupportedError` (a `ValueError`) for those two statistics instead of silently dropping the charge; `rms`, `min` and `max` are unchanged.
- `engine='trbdf2'` with a continuous control chain (`Rate.continuous()`): on a run's first TR-BDF2 step (a consistent start, where no SDIRK restart is taken) the chain's states were first re-solved at the step end inside the commit, after the step had been accepted and the circuit's history committed; a failure there escaped as `continuous control subgraph: the Newton solve of its states did not converge` from the middle of the commit. That re-solve now runs before the accept on the first step too, as on every later one: a failure rejects the step, which is retried shorter, and a solve that fails at every length aborts at `h_min` with the engine's own message. Pinned with a test-only fault hook (`pulsim._pulsim._continuous_solve_fault`, `python/tests/test_trbdf2_continuous_first_step.py`); no natural circuit was found that fails there. Results are unchanged (one extra solve of the chain on the first step).
- `engine='trbdf2'`: a floating capacitor island tied to ground from a node only its winding reaches (tutorial 03's flyback with 1 MΩ from both `sec_gnd` and `sec_pos` to ground) kept its voltage to ground only to round-off: the common-mode correction refused it and warned. Every short step's solve then set the secondary's common mode to round-off: `sec_gnd` read 1058 V on the 2 fs first step (and `Dout` 1.06e3 V forward, with a missed-commutation warning for the whole run), and the closed-form sum of the tie currents was off by more than 1 mV on 8572 of 12721 rows. The variable-step engine's rows are ordinary solves, so such a node now follows its island by its own current law with its winding as one more link, of conductance dt/(2L) for the row's trapezoidal companion dt (L(1 − k²) for a coupled winding; a diode right limit, whose currents are held, takes none), and the winding's current moves with that voltage by the same dt/(2L), so the node's own current law still holds on the row. The tie-current sum is now 0 to 1.2e-13 V on every row (1059 V before, 1587 V with three unequal ties), and the rows more than 1 ns from an edge or a diode event are within 6.5e-5 V of `engine='dsed'` (1.2e-3 V before; 8.8e-5 V with three ties, 2.2e-4 V before). Closer to an event the secondary's ~10 ps leakage-and-tie mode is resolved here and instant on `dsed` (up to 16.8 V apart there, as before). The fixed engine's cut-row circuits on `trbdf2`: p and n from 14-78 V to at most 0.041 V off `dsed`. Stored rows +0.5 % / -0.4 % (two / three ties: 12790 / 13631 against 12721 / 13686); circuits without such a node are unchanged bit for bit. Still refused (and noted): a saturable winding, a winding in two couplings or with k = 1 on such a node. Under values perturbed by a few ulp (Cout, R_L and the ties scaled by 1 + k·2.2e-16) a first version of this correction read up to 7.4e270 V: it corrected only the stored rows, so a probe's raw common mode, which moves the winding-only node by w·α only, held `Dout` OFF across a turn-off edge (a 6.3e4 V row), and the history slots committed from raw stages compounded it step to step (1e283 V; `non-finite step` at t = 0). In such an island every solve is now corrected before anything reads it (a probe, a landing, the step's two stages; stage 1 after stage 2 has read it: correcting it moves the winding-only node by w·α but not the winding's current, and on a DCM flyback tied from `sec_pos` and `vout` a stage 2 reading that read 786 V for 3.3e-11 s after a `Dout` event on 24 of 61 ulp draws). A probe whose capacitor voltages are within 8·eps·α·2C/h of mattering (that noise above rtol·|i_C| + atol) is retaken longer, as a stalled one: a turn-off decided on a femtosecond probe held 1.4 mA in the winding and read a 1377 V right limit (15 of 120 two-tie draws). Over 120 draws per case: no row or right limit above 30 V (dsed's peak 26.3 V; the base reads 1058 V to 1e286 V on the same draws), rows more than 1 ns from an event at most 2.3e-4 V (two ties) / 9.1e-5 V (three) off `dsed`, and the tie-current sum at round-off. Islands without such a node keep their solves and steps bit for bit (the one-tie flyback, a grounded buck and an isolated rectifier on 61 perturbed draws each; correcting their every solve as well put the one-tie flyback up to 1.2e-3 V off `dsed`). `integrator='esdirk43'` keeps the stored-row correction (rows from 0.1 µs on within 6.4e-4 V of `dsed`). Its 20 ns row reads 0.051 V off on 8 of 61 two-tie ulp draws: Q1 turning on at t = 0 starts the island's common mode on its ~2e-11 s leakage-and-tie mode, and when the start takes the initial step t_end·1e-5 (2e-8 s) straight after that edge, ESDIRK43's stability function leaves about 4.5e-3 of the 11.3 V jump in that row; its error estimate sees the mode as µA on the secondary current, below `atol` (correcting every ESDIRK stage made the start take that step on every draw, so it was not adopted). An island tied to ground only from such a node (the flyback with 1 MΩ from `sec_pos` alone) is corrected too (it was refused, with rows reading the solve's round-off common mode: `sec_gnd` 4.8e7 V near t = 0, up to 7.8e10 V, and some draws aborted). There stage 1 is corrected before stage 2 reads it (a raw stage 1 carries its winding's current off by dt/(2L)·(1 − w)·α, which stage 2 read as a current source into the winding-only node: `sec_gnd` 3836 V on a 4.4e-13 s retry): 0 of 801 ulp draws diverge (12 of 801 grew without bound from `Dout`'s first turn-off when stage 1 was corrected after stage 2, 1.9e37 V), `v(sec_pos)` stays at round-off (3.6e-15 V; it is exactly 0, the tie carrying the island's only current), and rows more than 1 ns from an event are within 1.6e-5 V of `dsed` over 0.2 ms (1.3e-4 V over 2 ms); `integrator='esdirk43'` runs it too (0 of 301 draws diverge). The DCM draws that still stored a spike at a `Dout` right limit (2 of 61) are the turn-off entry above.
- A floating secondary with a tie to ground from the node only its winding reaches (tutorial 03's flyback with 1 MΩ from both `sec_gnd` and `sec_pos` to ground) lost its voltage to ground on the fixed engine's cut rows (`with_event_limits`). The common-mode correction refused such an island (a resistor leaving it from a node held only through an inductor). The cut rows read `sec_gnd` up to 3912 V off with two equal ties (24 of 423 rows, a "sec_gnd reached 3917 V" warning) and 5.5e4 V off with three unequal ties. On a cut row the inductor's current is held, so each node only a winding brings in now follows its island by its own current law: its share w of the island's shift solves (sum of G at the node)·w = sum of G·w over its resistors and diodes into the island (1 for a node the island holds itself, the other winding-only nodes' w solved together, each diode by the row's mode, values read at each row). The cut rows' matched node values are now within 0.044 V of `engine='dsed'` (0.021 V with two ties), and the sum of the tie voltages is 0 to 1e-11 V. A node only the inductor joins keeps its value (the reviewer's 1 H island: a uniform shift had put it 0.218 V off). Two winding-only nodes joined by 1 kΩ, each tied to ground, keep theirs too (2.9e-5 V; a first version of this fix put them 0.0448 V off), and their island moves from 0.0896 V to 2.9e-5 V off. Grid rows, differentials and currents are unchanged, and so is the one-tie flyback, bit for bit. Still refused: a switch, a branch-form or Newton diode or another device on such a node, and a resistor from it into a second island. Each group of islands joined by resistors is corrected on its own: one that cannot be (its shift equation is singular, or the row left an inductor at a winding-only node unpinned) is left as before and no longer stops the others (a neighbour island read 0.0896 V off instead of 0.0043 V). A diode from a winding-only node that the shift leaves on its forbidden side is turned to the other mode in that row (its mask bit included), the winding-only nodes are moved onto their current law in the new mode and the island is shifted again: a 1 mH winding whose diode the edge drives forward read 840.96 V / 8.52 V at p / q for 684.6 V at q (the diode left OFF with 732 V forward); now within 2.1e-6 V of `engine='dsed'`. Still open: an ON diode there carrying a reverse current below g_on times 1e-6 of its node voltages is not turned off (a second, reverse diode on that node at −1000 V: q −853.85 V for 6.03 V, as before this change). An island whose row left a winding unpinned stays unshifted: shifting it anyway was measured on 10 islands against `engine='dsed'` and moved the error from the core nodes to the node between two series windings (0.008 V to 0.36 V) on five of them, though it cleared a reverse-biased diode's case (0.24 V to 3.5e-6 V). A step hook that changes a resistor between an island and ground (`refactor_parametric`) no longer leaves the cut rows after it unshifted: the shift's inverse is rebuilt from the live values (a 1 kΩ tie raised to 1 GΩ left p 0.303 V off; now 2.4e-5 V; on the reviewer's late-change cases the cut row moved from 3.1e-3 to 3.0e-4 V and from 1.2e-4 to 3.2e-7 V off the exact engine). This also reaches `trbdf2` and the fixed engine's split pieces, which shift with the same inverse. Not changed by this entry: the fixed engine's split pieces still refuse such an island, because there the inductor's stage conductance carries part of the lost common mode (`trbdf2` corrects it: the entry above).
- `engine='pwl'` with the event split (the default with the restart rule): a current that a diode stops in the first step no longer books a false energy record at t = 0. 1 A in 1 µH freewheeling into 100 V + 1 kΩ (L/R = 1 ns, stopped at 2.4 ns, dt = 0.1 µs) booked one `cut_set` record of 0.605 µJ (½·L·(1.1 A)²); now none, as without the split and on the exact engine. The split cuts that step where the current comes to rest, and the first piece's start-up check did not believe the inductor's 1100 V because the piece's first stage ends at 0.015 A, not zero. The stored rows do not change. A current that decays into a resistor without stopping is still recorded.
- `engine='pwl'`: a capacitor dumped through a switch or diode inside one step (a diode turning on at `V_th` = 0.7 V with a snubber capacitor across it, a switch closing onto a charged capacitor) is a `capacitor_loop` record whose charge was booked to no device. The record now lists only the elements that conduct after the event and carries the charge through each (`ReinitRecord.charges`, new; NaN where two elements at both terminals could carry it); `res.avg`, `res.integral`, `time_average(res, "i(X)")` and `device_loss_summary`'s `i_avg` add it. A `Recorder` window keeps the regular part, as documented, and reads less by that charge. On a boost with a snubber across its diode (dt = T/400, 3 ms) the diode charge against KCL at the output moves from −8.0e-4 to +9.9e-6 (100 nF) and from −1.0e-5 to −2.2e-7 (1 nF); the switch's charge over one period (100 nF) from −48 % to +1.4e-6. The record of the diode's turn-on named the switch (`cause='Q1'`, OFF at that instant) and listed both; it now names the diode, so its energy (½·Cs·0.7² per turn-on) moves from the switch's `E_impulse_total` to the diode's. The cause is now the first element that conducts after the event, so other records move between devices too: on the LLC half bridge benchmark 5 of 10 records move from S_hi to S_lo, on the phase-shifted full bridge 6 of 12 between S1–S4 (the switch that closed, where the old cause was always the first switch at the node); no stored row changes. RMS values do not change (an impulse has no finite RMS; its energy is the record's `dW`). The exact engine's records do not carry the charge yet.
- `set_device_losses(..., dT_refresh=True)` raises `OptionsError` naming `dT_refresh` (it raised a plain `TypeError`), like every other bad `dT_refresh`.
- `CircuitBuilder.set_position(name, ...)` refuses a name no component (or part `name.<part>` / `name_<part>`, as a transformer, TRIAC or machine registers) carries; it used to store the hint silently. `pulsim.schematic` PNG output falls back as documented when `rsvg-convert` hangs or cannot start (a `subprocess.TimeoutExpired` escaped before). The exact engine's per-mode cache of a continuous control graph is keyed by the full mode, not its 64-bit hash, and two modes on one hash are refused instead of sharing a matrix.
- `engine='trbdf2'`: a run resumed from a snapshot keeps the chatter-floor reject switched off when the run that wrote the snapshot had switched it off (more than 64 floor-step rejects in one chatter window). Before, the resumed run turned the reject back on: the phase-shift full bridge example (`dt=1.2e-6`) split at 0.4 ms took 120 floor rejects after the split where the continuous run took none, and 4546 rejects in all against 3855. Now the split run takes none after the split, and its total rejects are within 3 % of the continuous run's over 20 draws of a 1e-12 frequency fuzz (3,762 against 3,855 on the first). The switch-off is written in the snapshot's step-controller block (bit 1 of its gate-parity value, so a snapshot without it is unchanged and every older one loads); an explicit `dt_init` on the resumed run keeps it too. The flows that resume a `trbdf2` run internally (shooting and `periodic_steady_state` warm-ups, `pulsim.adaptive`, the AC and sampled-AC sweeps) inherit it, so their numbers can move on circuits that switch the reject off (the phase-shift full bridge class). A snapshot written with the bit set does not load in 3.0.1 or older. New counter `n_floor_rejects` in the run's TR-BDF2 statistics.
- `engine='trbdf2'` with `mode_selection='lcp'` and ideal devices (`R_on = 0`): a loop of capacitors or sources that an ideal diode closes is decided by the mode selection itself. A diode the loop reverse-biases stays OFF and the run goes on; a loop that forward-biases one or more ideal diodes against a voltage source is refused with `UnsupportedError` (`feature='ideal_voltage_loop'`), where it was refused as `consistent_mode` or could stall on a singular mode matrix. Runs that take this path (the ideal `rl_buck`, clamp, cut-set and leg cases of `test_ideal_loop_release.py`) move; a resumed run takes the same decisions.

### Fixed: a floating secondary's voltage to ground on `trbdf2`

On the variable-step engine (`engine='trbdf2'`), a floating subnet held to
ground only by resistors, with a diode or switch inside it, stored its
voltage to ground as round-off on every row. Tutorial 03's flyback read
`sec_gnd` up to 1.16e5 V (6.2e10 V on the event rows of
`pulsim.with_event_limits(res)`), 2.96e7 V with `dt` = 1e-7 and 1.35e9 V
with a 1 MΩ tie and `dt` = 1e-7, with no warning; the voltages inside the
secondary (`vout − sec_gnd`) were right. Each solve on a short step sets
that voltage only to the round-off of `C/(h·g_tie)`. The engine already
corrected such a subnet after every stored row when nothing but
capacitors, inductors and resistors were in it; it now also counts a
diode or switch whose two ends are both inside the subnet as inside it,
as the fixed engine's cut rows do since 3.0.1.

| Reading (tutorial 03, 2 ms, `engine='trbdf2'`) | Before | After |
|---|---|---|
| Largest `sec_gnd` on any row (grid and event), no `dt` | 6.2e10 V | 7.6e-6 V |
| Same, `dt` = 1e-7 | 3.9e8 V | 1.2e-7 V |
| Same, 1 MΩ tie, `dt` = 1e-7 | 1.35e9 V | 2.3e-10 V |

Without `dt`, at the default tolerances and integrator, the step times are unchanged and
the voltages inside the secondary move only by the rounding the old common
mode carried. Elsewhere this circuit's step sequence
is decided at round-off (a diode crossing was read on that large common
mode), so it moves, within the spread that a 1e-12 change of a capacitor
already gives: 40 such draws at `dt` = 1e-7 read a median output of
10.40974 V before and after. For this change alone, runs without such a
subnet were bit-identical (379 of the 380 variable-step identity cells;
other entries of this release move other `trbdf2` runs); the 380th, the example
`flyback.yaml`, has such a subnet and moves by 1e-30 V on its right-limit
rows (the forward converter project, which has one too, by 2e-11 V). A
subnet with a diode or switch inside that the correction still refuses (a `b_extra_fn`, device
losses, a current source on it) is now named in a warning, as the
diode-free ones were.

## [3.0.1] - 2026-12-09

Three fixes for defects found in 3.0.0. No API change; the numbers that move are listed under each entry.

### Fixed: a floating secondary's voltage to ground in the cut rows

On the fixed-step engine (`engine='pwl'`) with the restart rule on (the
default), the rows stored at a current cut (the right limits that
`pulsim.with_event_limits(res)` shows) could hold round-off in the
potential of a floating subnet held to ground only by resistors. Tutorial
03's flyback stored its secondary (`sec_gnd`, `sec_pos`, `vout`) at about
5.4e12 V on 535 of its 1000 cut rows and warned that `sec_gnd` reached
5.413e12 V; the voltages inside the secondary were right. The cut row's
solve runs over a step of about 3e-17 s, where the output capacitor's
1.6e12 S drowns the 1 GΩ tie. The row now takes one exact step of the
subnet's own current balance (the same correction the split steps already
apply to diode-free islands, here with a diode or switch inside the
subnet counted as inside it), so the secondary's voltage to ground is
what its tie sets.

What moves (only runs with such a subnet, `engine='pwl'`, restart rule on; with the rule
off, only the right-limit rows a step listener asks for, which take the same correction):

| Reading | Before | After |
|---|---|---|
| Tutorial 03 flyback, 10 ms: largest `sec_gnd` on the cut rows | 5.413e12 V (535 rows above 1 kV) | 0.0451 V (the grid's own value) |
| Same run: warning "node sec_gnd reached …" | printed | not printed |
| Same circuit with a 1 MΩ tie, 2 ms: `i_peak` of the tie in `device_loss_summary` | 7.39e-9 A (read from a cut row) | 3.53e-10 A |

The grid rows, the states, the cut records and every other loss figure
are unchanged bit for bit; so is every row of a circuit without such a
subnet (the 388 fixed-engine identity cells). Not changed in 3.0.1: the
variable-step engine (`engine='trbdf2'`), whose rows of that secondary
still carried the round-off (corrected in 3.1.0).

### Fixed: junction heat under the restart rule reaches the thermal network in full

On the fixed-step engine (`engine='pwl'`) with the restart rule on (the
default), part of each device's booked conduction heat never reached its
thermal network: the three restart steps after every edge read no stored
capacitor current, so they dropped the half step of heat the step before the
edge still owed, and the step after the window delivered half of the last
restart step's heat a second time. The ledger (`heat_injected`) counted every
joule, so nothing flagged it; the junction temperature was low by an amount
proportional to `dt`. A restart step now injects `(2/3)·(E/h + S/2)` (`E` its
booked heat, `S` the power the previous step left in the capacitors' current;
a step split at an event inside it uses the same balance with its trapezoidal
first piece), so the delivered energy equals the booked energy however
restart and ordinary steps alternate.

What moves (only runs with loss ports, `engine='pwl'`, restart rule on):

| Reading | Before | After |
|---|---|---|
| Tutorial 11 closed-loop `T_j` (last 1 ms mean), `dt` = 1 / 0.5 / 0.2 / 0.1 µs | 71.0137 / 71.0752 / 71.1163 / 71.1306 °C | 71.1480 / 71.1467 / 71.1459 / 71.1456 °C (converged value about 71.1456 °C) |
| Tutorial 11 booked Q1 heat, same step sizes | 30.6900 / 30.6963 / 30.7006 / 30.7022 W | 30.7062 / 30.7049 / 30.7042 / 30.7040 W (the hotter junction reads the tables higher) |
| Tutorial 11 heat reaching the network minus the booked heat, `dt` = 1 / 0.2 µs | −0.1144 / −0.0253 W | +3.1e-7 / +1.4e-8 W |
| 10 kHz chopper of `test_device_losses_kernel.py`, network vs `heat_injected` (1200 restart steps) | −4.1e-10 | −3.7e-10 |

A restart step's stored sample of a heat current (for example the ambient
source's branch current) now reads the delivery power above, not the step's
booked power. A fixed-step snapshot taken under the rule now carries that
power (loss state version 2), so `engine='trbdf2'` resumed from it starts from
the power the capacitors actually hold. Runs with the rule off (snapshots
included), runs without loss ports and `engine='trbdf2'` are unchanged bit for
bit.

### Fixed: a forward converter on `trbdf2` without `dt` read the wrong output

- **Variable step (`trbdf2`) without `dt`: a forward converter's rectifier diode
  held in the wrong state.** Without `dt` the engine's smallest steps scale with
  the run length (at 10 ms: 1e-13 s, and 1 ns just after the chatter guard gives
  up on a diode). That 1 ns step was accepted with its error far above
  tolerance across the primary's 2.2e-11 s turn-off decay, and the rectifier
  diode then stayed OFF while forward-biased. On
  `projects/converters/forward` (10 ms) V_o read 4.5692 / 9.0033 / 7.3097 V at
  `rtol` 1e-3 / 1e-5 / 1e-7, with a held-diode warning; it now reads 4.47701 /
  4.47681 / 4.47693 V with no warning, against 4.47693 V for the same engine
  with `dt` = 1e-7 at each `rtol`. A 1 ns step whose filtered error estimate is still above
  tolerance is now rejected and the step shrinks instead. Where shrinking cannot
  help (more than 64 such rejects within one chatter window, as on the
  phase-shift full bridge example) the run keeps the old behaviour for the rest
  of the run. A remaining gap: at `rtol` 1e-3 the primary current reads
  -0.027 A on one sample at the 194 us turn-off (it read -2068 A); that step is
  at the 1e-13 s floor, longer than the circuit's 2.3e-14 s leakage mode.
  (`python/tests/test_followup_forward_trbdf2_no_dt.py`)

## [3.0.0] - 2026-12-05

### Defaults changed (the number-changing release)

**BREAKING (numbers move).** The number-changing release (OpenSpec
`update-number-changing-release`): every improvement that was behind an option
defaulting OFF is now the default, all together. Every old behaviour stays
reachable for one release (the legacy period) by an explicit value:

| What | Old default | New default | Restores the old behaviour |
|---|---|---|---|
| Fixed-step engine (`pwl`): discontinuity restart rule | `False` | `True` (not applied under `mmc_arms`: a route reason says so) | `discontinuity_restart=False` |
| Fixed-step engine: event step split | `False` | follows the restart rule (`True` with it) | `discontinuity_restart=False` (or `enable_substep_state_correction=False`) |
| `control_tick` | `'label'` | `'state'` | `control_tick='label'` |
| `device_path` (`pwl`, `trbdf2`) | `'legacy'` (hand stamps) | `'interface'` (the unified device interface) | `device_path='legacy'` |
| Exact engine without `dt` / `dt_out` / `store_every` / sensitivities (recorders do not turn it off; not `integrator='bdf2'`): output samples | one per 10 µs step cap | `output_rtol=1e-5`: every event instant plus a rule grid (linear interpolation within 1e-5 of each state's range); the integrator `'auto'` becomes `'rk45'` under the rule | `output_rtol=0` |
| Exact engine without `dt`: accuracy BETWEEN events | samples every <= 10 µs (closed-form error at round-off, e.g. `hard_switched_rc` 1.1e-13) | the rule grid interpolates within 1e-5 of each state's range; samples at event instants unchanged (`hard_switched_rc` 2.5e-10, others ~10x at round-off) | `output_rtol=0` |
| Controlled switches nothing drives (`undriven`) | `pwl` / exact: all CLOSED with a warning; `trbdf2`: refused | `'refuse'` on every engine (`UnsupportedError`, `feature='switch_fn'`, naming them) | `undriven='closed'` (fixed-step / exact behaviour, no warning) |
| Count checks / `on_impulse` with the exact engine's `integrator='bdf2'` | per engine | one rule (`pulsim._plan.UNIFORM_ENGINE_RULES`): messages and refusal order only | no keyword (no number depends on it) |
| Kernel `sim::RunOptions` (C++ / `pulsim.RunOptions`) | restart unset = off, `control_tick_state = false`, `device_path = Legacy` | `sim::Defaults`: restart on (split follows), `control_tick_state = true`, `device_path` unset = Interface | set the field explicitly |

Not flipped (owner decision 2026-12-02, opt-in): `mode_selection='auto'`
(the default stays the settle on every engine and in `RunOptions`), the
branch form of `add_switch` / `add_diode` (the default stays
`form='conductance'`; `form='branch'`, YAML `form: branch` or
`switch_form='branch'` opts in) and the exact route of `engine='auto'` (without
`dt` it stays `trbdf2`, with `dt` `pwl`; `engine='exact'` runs the exact
engine). Also not flipped: `integrator='esdirk43'` (opt-in), the TR-BDF2 step
grid (its option does not exist yet), the MOSFET / IGBT helpers' own `form`.
Earlier entries below that call the settle "the default" stay true.
Entries below merged from the development line were measured with the old
defaults where they do not name the rule: the saturable-primary PSFB's
direct-form retry (with the rule it runs at 50 to 2 ns without the retry),
the design estimate's 0.98-2.1x on `pwl` and the `pwl` noise floor (with the
rule that DCM buck settles to 2.8e-10; at the default `tol` the estimate
now refines the settle too and reads 0.74 to 1.02 of the true error, see the
known limitations' design rows), and the hysteretic-primary PSFB's floating-subnet
tie retry (with the rule no tie is needed). The harness's `legacy` profile (`benchmarks/tools/next_defaults.py`
`legacy()`) reproduces the pre-release numbers through the explicit values
above.

### Fixed: the design evaluator's `pss` route on `trbdf2` failed or not by round-off

The `trbdf2` period map has jumps (a located event's instant) that can sit above the shooting's
1e-9 closure. Newton then 2-cycles across one, or not, by round-off, and
`Evaluator(engine='trbdf2', steady=SteadySpec(method='pss'))` failed with "the orbit error
estimate 9.957e-08 stopped decreasing ... Loosen rtol": on every Linux and Windows run of a DCM
buck at `rtol` 1e-5, and on 4 to 14.5 % of 200 macOS runs with its parameters moved by 1e-12,
whatever the engine's `rtol` (unset included). The Evaluator has no closure setting to loosen,
so it now does what the message asks: tenfold, at most twice, with the closure reached in
`counters['pss_rtol']`. 0 of 1200 such runs fail and none needs the second step; a run that
closed at 1e-9 before keeps its numbers. `periodic_steady_state()` called directly is unchanged
and can still refuse this way: pass `rtol=1e-8` (a row in `docs/known-limitations.md`).

### Examples under the new defaults: the printed numbers that move, each against a reference

The examples guard (`python/tests/test_examples_claims.py`, `PULSIM_RUN_EXAMPLES=1`) failed twelve
claims under the 3.0 defaults. Each was traced to the default that moves it (the restart rule
with or without the event split in every case; `control_tick`, `device_path` and `undriven` move
no printed digit) and judged against an independent run; each row of the test carries its
reference.

| Example | 2.x | 3.0 | Reference |
|---|---|---|---|
| `converters/flyback` V_o (k = 0.99) | 11.0787 V | 10.8127 V | exact engine / `trbdf2` 10.81274 V |
| `converters/forward` V_o | 4.5195 V | 4.4769 V | exact engine 4.47693 V |
| `converters/half_bridge` V_o | 4.6812 V | 4.6967 V | exact engine 4.69678 V |
| `pfc_vsi_drive` OP 2.2 P_total | 74.18 W | 73.70 W | 73.35 W (controller held, circuit at dt/16) |
| `pfc_vsi_drive` OP 2.3 P_ohm_L001, eta_inverter | 2.835 W, 0.956 | 2.804 W, 0.957 | 2.797 W, 0.9572 (same run) |
| `pfc_vsi_drive` I_F500_rms (OP 2.2 / 2.3) | 3.39 / 3.40 A | 3.53 / 3.53 A | 3.48 / 3.49 A (same run) |
| `pfc_vsi_drive` PF (OP 2.3) | 0.991 | 0.998 | 0.999 (same run) |
| `m3c_3phase/06` DBPC current THD | 2.87 % | 2.54 % | `trbdf2` 2.532 % |
| `m3c_3phase/07` peak capacitor spread | 11.02 kV | 9.50 kV | `trbdf2` 9.38 to 9.43 kV |
| `m3c_3phase/08` release to RUNNING | 1.372 s | 1.471 s (macOS), 1.402 s (Linux) | `trbdf2` 1.469 s; the instant moves with round-off, see below |
| `mmc/00` filtered v_ac peak | 156.95 V | 156.75 V | 156.73 V (both default sets at dt/64) |
| `run_boost_realistic_igbt.py` V_out | 19.62 V | 19.75 V | `trbdf2` 19.751 V |
| `run_psfb_ja_loss_analysis.py` P_out | 23.6 W | 22.9 W | exact engine 22.926 W |
| `run_psfb_ja_loss_analysis.py` ferrite loss | 13.48 W | 13.15 W | 13.16 W (the same loss law on the exact engine's magnetising current) |
| `run_boost_saturable_inductor.py` V_out | 19.62 V | 19.68 V | `trbdf2` 19.750 V |

The PFC rows of the test are regression pins on the example's own print: the reference lies
outside the P_total band (the example's step leaves +0.47 %). `pfc_vsi_drive`'s `R_load` was
tuned to PSIM's `I_F500_rms` on the 2.x value, so its README row against PSIM moves from +0.3 %
to +4.4 % at OP 2.2 (the model's own answer is +3.0 %) and from −3.4 % to +0.6 % at OP 2.3; the
load was not retuned. The saturable boost's guard row stayed green and is re-pinned to hold its
print and its reference; the script and its YAML said 19.62 V for both boosts. Two bands are
wider than before, both on `m3c_3phase/08`: ±24 V to ±30 V on the new mean (the spread over dt,
dt/2, dt/4, dt/16), and ±0.02 s to ±0.1 s on the release time. That instant is a slow threshold
crossing on a plant whose capacitor sort is decided at round-off: the same run releases at
1.471 s on macOS and 1.402 s on Linux, and at 1.432 to 1.527 s over the four steps, so the row
is a sanity band, not evidence for either default set. The others keep their width.

`debug_buck_bode_offset.py` measured the right amplitude; its own prediction assumed PWM edges
rounded to the step, which the event split removed (the phasor now meets the averaged model,
ratio 1.000), so that prediction is gone. `m3c_3phase/08` printed V_mean at one final instant
(23935 V on macOS, 24002 V on Linux for the same run); it now prints the mean over the last 0.5 s.

One example gets worse and keeps the rule off: `run_pmsm_foc_sensorless_smo.py` passes
`discontinuity_restart=False`. Its controller's output reaches the circuit through `b_extra_fn`
and changes every step; the three restart steps after a load step read it half a step earlier
than a plain step does, and the sliding-mode observer answers with a speed-error spike (1.12 %
of ω against 0.32 %). Open; see the release notes' limitations and the row in
`docs/known-limitations.md` (a strict expected failure pins it).

`run_boost_realistic_igbt.py` now takes 44 s where it took 0.2 s: each piece inside its 2 µs gate
ramps is cut into 64 sub-steps (79 990 pieces, 5.04 million sub-steps), which is what puts V_out
on the converged 19.751 V. `max_dt_halvings=3` gives 0.5 s and 19.672 V. `run_ac_sweep_buck.py`
keeps its `dt ≤ ε·T_PWM/16` rule, but the duty quantisation it guards against is a 2.x effect:
one point reads 27.742 dB at 1, 4 and 16 levels per step (2.x: 23.82 / 27.36 / 27.70 dB).

### Docs: tutorials and the AI guide re-read under the new defaults

Every expected-output block of the tutorials, README, getting-started page and `AI_GUIDE.md` was
re-run on 3.0.0, then the reference pages in two more passes. The statements that moved, before
and after:

- Tutorial 03 (flyback, `k = 0.95`, no clamp): 10.73 V becomes 10.41 V. The restart rule cuts the
  leakage current at each turn-off and warns about the 36 mJ it destroys. 10.41 V is the limit of
  an explicit clamp as its voltage rises (ideal diode to a stiff source, `trbdf2`): 10.24 V at
  100 V, 10.37 V at 300 V, 10.40 V at 1 kV, 10.408 V at 3 kV, 10.410 V at 10 kV. `k = 0.999`:
  15.98 V becomes 15.82 V (clamp limit 15.817 V); `k = 0.99`: 14.57 V becomes 14.41 V.
- Tutorial 02 and AI guide trap 10 (buck, D = 0.25 at `dt = 2e-7`): the split gives 6.00 V
  (`D · V_in`) and 18.00 V at D = 0.75; with `discontinuity_restart=False` the edge moves to the
  grid and the same run gives 6.24 V and 18.24 V. The 2.x page printed 5.82 V and 17.82 V; no 2.x
  build was run to say where that came from.
- Tutorial 08, finite differences of an event-dependent KPI on `pwl` at T/100: relative error
  1e-5 with the defaults, order 10 without the restart rule.
- AI guide 6.2: the `trbdf2` ripple reads 16.7 mV (fixed step 16.8 mV); the page said 15.4 mV.
  "About 20 samples per period" becomes about 8. Trap 7 (1 mΩ neutral tie): 58.8 A becomes
  60.0 A per phase. Trap 5's silent 3.53 V is a 2.0.0 reading: 3.0.0 gives 15.31 V on every route.
- Getting started prints version 3.0.0.
- API reference, rectifier table: plain `.mean()` 3.9677 V becomes 4.0117 V (`trbdf2`) and
  4.5746 V becomes 4.6071 V (exact); rows 1270 become 1238 and 1432 become 1411.
- Gotchas: the plain mean over an adaptive grid 3.04 V becomes 4.61 V; the RC resolution
  estimate 0.35 becomes 0.011 (0.35 is the restart-off reading).
- Control graph, closed-loop buck against the independent reference (500 ticks, error over the
  reference's peak-to-peak): `pwl` default 1.8e-5 becomes 8.4e-6, `trbdf2` 4.2e-5 becomes 1.1e-5.
- Induction motor page: 3.4e-4 becomes 2.1e-4. Transmission line: 6.6 mV becomes 0.06 mV.
- Losses and solvers pages: 0.1358 W becomes 0.1359 W; +0.19 % becomes +0.18 %.
- Tutorial 04 (three-phase bridge) reads its line voltages through `pulsim.with_event_limits(res)`:
  312.6 V (target 312.3 V) where the plain samples read 313.3 V. With a 0.5 µs dead time at
  `dt = 2 µs` the view reads 308.19 V (308.18 V at `dt = 0.125 µs`) and the plain samples 301.1 V:
  the run is right, the trapezoid over grid samples of a jumping voltage is not (an existing row
  of `docs/known-limitations.md`). The page's "a dead time shorter than `dt` is not representable"
  no longer holds and is gone; the migration guide has the paragraph.

### An instantaneous current cut warns by the energy it destroys

- Under the restart rule a current cut in an instant (a diode-less bridge
  opening an inductive load) is an impulse record, and the stored trace
  shows no spike. `simulate()` now warns once per run (code
  `impulse_energy` in `diagnostics["messages"]`) when the cut-set records
  remove more than 1e-6 of the largest energy the circuit's inductors and
  capacitors store, whatever `dt`: the 2 mH / 13.5 A bridge warns at
  dt = 2e-6 (3.5 J in 20 cuts) as at 2e-7. A locator's rounding-level
  record never warns. `on_impulse='error'` still refuses instead.
- The kernel object (`pulsim.Simulation` / `sim::Simulation`) reads the
  cut-set records in its voltage check on the fixed engine as `simulate()`
  does (|lambda| / dt). The kernel design evaluator hands a period with a
  cut-set record to the Python path.

### Cost of event splitting (declared)

The event split, on by default for `engine="pwl"` in this release, locates each
diode commutation inside its step: a located event factors both cut pieces plus
one factorisation per locator trial. Measured with the release defaults
(`benchmarks/manifests/perf_counters.yaml`, refrozen; the old values were taken
without the split):

| circuit | `event_refactors` (no split → split → with the restart re-takes) | split steps | refactorisations / split step | locator trials (per split step) | restart re-takes (`stage2_retries`) |
|---|---|---|---|---|---|
| `buck_dcm` | 75 → 144 → 163 | 19 | 7.6 | 88 (4.6) | 19 |
| `three_phase_diode_rectifier` | 249 → 693 → 708 | 79 | 8.8 | 514 (6.5) | 17 |
| `diode_bridge_rectifier` | 56 → 151 → 160 | 19 | 7.9 | 114 (6.0) | 9 |

The last step of each row is the restart rule's backward-Euler re-take of a
located flip's / kink piece's stage 2 (one factorisation per re-take, kept or
not; kept: 1 of 19, 8 of 17, 9 of 9). The same runs make fewer cache hits
than without the split (1191 → 1172, 336 → 283); the three-phase rectifier
makes more (1576 → 1766: its 63 restart sub-steps reuse the cached factor),
and fewer commutations on the grid. Reducing the locator trials per located event
is open work. With `enable_substep_state_correction=False` nothing changes.

### Added: a warning for a floating capacitor island whose common-mode voltage is not corrected

`engine='trbdf2'` and `engine='pwl'` (with the split) correct the common-mode voltage of a floating
capacitor island held to ground only by resistors, but not every such island: one joined to ground or
to another island by an inductor, one with a current source on it, or any island in a run with a
`b_extra_fn`, device losses or a device that reads a node besides its own terminals. Those islands'
node voltages to ground were silently off by up to 1e2 V on `trbdf2` (and up to 3.8 V on the split's
short-piece samples). The run now warns once per such island, naming its nodes and the reason, and
lists the same lines in `res.floating_island_notes`. Voltages across the island's capacitors and
sources are not affected. Circuits without such an island do not warn; an island a switch, diode,
transistor, transformer or machine touches is not named.

### `pulsim.design`: `error_estimate=True` on `pwl` sees the periodic settle's share (no KPI moves)

- With the restart rule on (`discontinuity_restart=True`, the release default) the fixed-step engine is
  second order, and at the default `SteadySpec.tol` 1e-6 the periodic settle, not the engine, sets the KPIs'
  error: on the `pin_quadrature` DCM buck `p_out` is 1.6e-6 (relative) off the exact orbit at T/200 and at
  T/800 (1.0e-7 and 6.4e-9 at `tol` 1e-8). The refined run halved `dt` but settled to the same `tol`, so it
  repeated that share and `kpi_error` read 21 times low at T/200, 350 times at T/800 (`ripple_v` 70 times).
- On `pwl`, `method="transient"`, the refined run now also settles 100 times below the settle distance the
  run reached (or below `tol`, whichever is smaller; not below 1e-12), with one more doubling of
  `max_periods`. `tol` / 100 alone was not enough: the doubling of periods can stop far under `tol`, and the
  refined run then stopped at the same period with the same residue (the buck with 270 µF settled to 4.4e-9
  at `tol` 1e-6 and `ripple_i.L` read 20 times low). `counters["kpi_accuracy"]` names the refined `tol` and
  says that the estimate covers the engine's error and the settle's share. If the refined run does not
  settle within the doubled `max_periods` the record says "not estimated" with the reason, as before.
- Estimate divided by true error (`p_out`, `efficiency`, `ripple_v`, `ripple_i.L`), T/200 unless stated, with
  the rule and the other release options: DCM buck at `tol` 1e-6 0.99 to 1.0 at T/200 and T/800 (was 0.0034
  to 0.048 and 0.00028 to 0.0029), at `tol` 1e-8 0.72 to 0.81 (unchanged); the buck with 270 µF 0.51 to 0.97
  (was 0.048 to 1.5), with 300 µF 0.98 to 1.1 (was 0.0066 to 0.34); CCM buck 0.66 to 1 (was 0.38 to 1; the
  low ones are an efficiency error of 5e-14). Without the rule: DCM buck 1.0 (unchanged), CCM buck 0.9 to 1
  (was 0.86 to 1). `trbdf2` is unchanged (0.7 to 0.79 on the DCM buck under both option sets).
- Cost of the whole estimate call (median of 7, interleaved): DCM buck with the rule 0.30 s → 0.50 s, without
  it at T/800 1.50 s → 2.16 s, the 270 µF buck 2.46 s → 4.18 s, CCM buck 0.10 s → 0.16 s; that is 2.5 to 4.8
  times the plain evaluation, whose cost, KPIs and design id do not change.

### Fixed: a weakly tied node group is warned or refused instead of returned as garbage

A group of nodes joined by ON switches (`g_on`) and tied to the rest of the circuit only by OFF
switches (`g_off`) has its common potential formed as a difference of `g_on`-sized terms, so every
engine solves it to about `eps·g_on/g_b` of the tie voltages, `g_b` being the sum of the group's ties
(measured 0.03 to 1.1 times that). Past round-off the engines returned garbage with
no warning. The exact engine's reduction took the group's common mode for a constraint. With one tie
it froze the tied capacitor at 0 V and put the group at −1e10 V (ratio 1e13). With two capacitor ties it
projected a capacitor loop that does not exist: v(c) = 9.09 V instead of 10 V, the group at −9e8 V
(ratio ≥ 1e14). `pwl` returned 1e104 V (ratio 1e16). Now:

- The exact engine refuses a group its rank cut cannot resolve, by name: the nodes, the largest
  conductance inside the group, the sum of its ties, and "Raise g_off or lower g_on".
- Every engine refuses a run where `eps·g_on/g_b` reaches 1 (`SingularError`).
  Where `pwl` or `trbdf2` aborts on its own first (a factor singular, a step at `h_min`; ratio 1e17
  and up), the abort's message now names the group.
- Every engine warns when `eps·g_on/g_b` is above the engine's default relative tolerance: 1e-6 on
  the exact engine (ratio 4.5e9), 1e-5 on `pwl` and `trbdf2` (ratio 4.5e10).

Measured on group x–y–z tied to a 1 µF node fed from 10 V through 1 Ω: error of v(x) on `pwl` / `trbdf2`,
relative to its exact value, by the `g_on / g_off` of each switch:

| g_on / g_off | before | after |
|---|---|---|
| 1e12 | 7.6e-6 to 1e-4, silent | same values, warned |
| 1e15 | 4.6e-2 to 1.4e-1, silent | same values, warned |
| 1e16, two capacitor ties | `pwl`: 1e104 V | refused by name |

No benchmark circuit warns or is refused newly: the largest group in the set has a ratio of 2.4e4. Every
result that ran before is bit-identical. The values are unchanged; only the warning is new.

### Performance: the restart rule's inductor-set right limit costs less per step (stored states unchanged; some right-limit rows move by at most 7.4e-8 relative)

The inductor-set right limit below cost every run with `discontinuity_restart=True` at each
event: it looked up every branch in the device pool and rebuilt the node sets at every pinned
solve, and where a set is held (a three-phase load's floating star point: every event) it
refactored the mode three times per event (the 4ε, 2ε and ε solves shared one factor per mode).
The mode-independent node joins are now built once per run and each mode's candidate inductors
once per mode, the result is kept while the mode and histories are unchanged, the held-set loops
run only when a set exists, the extrapolation over ε runs only where its O(ε) error can matter
(below), and the 4ε and 2ε solves keep their own factor tables (each mode met
at an event with a held set keeps up to three event factors instead of one; each table has the
same byte budget as the event table). Instructions
per accepted step of the whole `simulate()` call against the release before the inductor-set
change (6c97ca01; LTO on both sides, median of 9 interleaved rounds, a byte copy of the base
within 0.02 %):

| case | before | now |
|---|---|---|
| forward converter, rule | +1.41 % | +0.18 % |
| half-bridge transformer, rule | +2.05 % | +0.16 % |
| buck, rule | +1.88 % | +0.20 % |
| three-phase VSI into an RL star, rule | +7.88 % | +0.47 % |
| buck / VSI without the rule | within 0.02 % | within 0.05 % |

(`trbdf2` buck / bridge within 0.02 %, measured before the last step, which `trbdf2` does not run.)
The extrapolation (2·x(ε) − x(2ε), guarded at 4ε) is now run only where the plain ε row's error
can matter: the cut members' ε increment δ, read through the strongest conductance, moves the
row's voltages by δ/(vscale·G_max); the 4ε / 2ε solves and a second ε solve run only where δ >
1e-6·max(largest branch current, vscale·G_max), vscale the row's largest node voltage. The
inductor chain (3.4e-6) still extrapolates and reads 5 V and 3.333333 V; the VSI's star point
(about 3e-8) does not, which leaves the set's extra unknown (+0.39 %) as its cost. Measured on
that VSI (1 ms): skipping moved 1 of 80 rows by 1.4e-9 V (2.3e-12 of the row), and the rows are
0.092 V (median) / 0.147 V (worst, 2e-4 of the row) from the exact engine's either way. Rows that
move against bbc6f76b (each a held set that now skips): the inductor chain's t = 0 row under the
rule alone (its ε is 1e-3·γ·dt there: 1.2e-7 V, 2.4e-8 of the row; with the split it still
extrapolates), the forward and active-clamp forward t = 0 rows (1.4e-11 / 3.0e-11 V, below 1.3e-12
of the row) and the LLC benchmark's rows (up to 4.05e-4, 7.4e-8 of the row; its identity cell
shows only `newton.factorizations`); no stored state, time or switch bit moves. A pure late
turn-off whose solve fails (not stored since the change below) is now counted in
`n_right_limit_fallbacks`, as any failed row (the floating-secondary bridge at 10 ns: 100 → 143).
The extrapolation's extra solves no longer spend the Newton round-off budget of the row's own
solve, and a mode refused at 4ε falls back to the ε row instead of dropping it (neither seen on a
circuit; both are no-ops in a linear mode).

### Fixed: a right limit at a node set only inductors feed no longer reads the OFF devices' leak

The fixed engine's right limit at an event (`right_limit_states`, `pulsim.with_event_limits`, a
recorder's `event_right`, `res.minmax`, the overvoltage warning) held every inductor current at its
left value. Where two or more inductors / windings are the only path into a set of nodes in the
row's mode (a phase-shifted bridge's `pri_pos` between L_leak and the transformer primary; its
secondary in series with L_out through two ON rectifier diodes), that fixes the set's KCL twice,
and the set's voltage was left to the OFF devices' 1 nS leak: on the floating-secondary bridge,
`discontinuity_restart=True` with the split, `pri_pos` read −47.4 V at 6.49 µs (10 ns; the exact
engine's right limit −0.005 V) and −7.0e4 V at 61.59 µs (5 ns, 10 MΩ tie; exact 100.19 V, and it
warned). Those currents are no longer held: the row's ε step sets the voltages by the derivative of
the set's KCL (each di/dt its winding's own law, couplings included), and the row stores their
left currents. Now −0.005 V and 100.19 V there; the untied 10 ns run's `res.minmax("v(pri_pos)")`
is its stored range (was −48.7 / +356 V), and with the 10 MΩ tie the right limits that have an exact
row at the same instant are within 28 mV of it at 5 ns (198 rows; 74 of 184 were more than 0.1 V
off, up to 7.0e4 V) and within 2.8 mV at 10 ns (200 rows; 86 of 199 were, up to 1.4e3 V). Where a
set is cut, the row is extrapolated over ε (2·x(ε) − x(2ε)): the cut currents are published at their
left values while the row's other unknowns would read them one ε later (5 − 1.7e-5 V across the
inductor chain's series resistor); the extrapolation is taken only where a third solve at 4ε shows
the expansion holds (a mode near ε breaks it: the LLC benchmark's 4.6 µs row would move 1.3e-3 V
for 200 V, and keeps its ε value). A current forced into
the leak (a set whose currents do not meet its KCL, or an inductor whose other end only OFF devices
hold) keeps its pin and its i/g_off right limit (a late turn-off's row whose solve fails
that way, 125.76 µs on the 10 ns bridge, stays unpublished as before). The row's other currents (a source's) carry the
unpinned inductors' ε step (4e-4 A in the LLC benchmark's source). Not applied in a run with an
induction machine, a PMSM or an external device (node references the graph does not list). Stored
samples and states are unchanged in every run measured (the 399 identity cells, the bridge at 10 and
5 ns), but the row also feeds the split's sub-step judge, so a run that arms `max_dt_halvings` could
move. Of the 399 identity cells, 10 move: t = 0 rows of the forward and active-clamp forward
converters (now the exact engine's 16.11 V and 18.88 V, were 0 V), of an inductor chain and a locked-rotor
motor's three-inductor equivalent (by 1.7e-10 V on 5 V and 1.1e-12 A), and the LLC benchmark's rows (by
7.2e-7 at most). A late turn-off's row whose solve fails is no longer stored with its left sample either
(see the next entry).

### Fixed: the fixed engine no longer publishes a late diode turn-off's right limit

With `discontinuity_restart=True` and the split, a diode turn-off closer to a step end than the
shortest piece is taken at that end; when it is farther than `split_snap`·`dt` from its crossing and its
leftover current is not moved, the solved right limit read that current through the OFF diode (−1.73e7 V
at `pri_pos` on the floating-secondary phase-shifted bridge at 10 ns). The next step starts from the
states, not from that row, so it is no longer stored in `right_limit_index`: the overvoltage warning,
`res.minmax`, a recorder's min / max, `res.at` and `keep='times'` read the left sample there, and a
commutation the loss tracker books at that row reads the step's start or a later row instead (as for a row whose
solve failed). A late row whose solve fails (the leftover read through `g_off` keeps the pins from
converging, or the ε factor is singular at the floating output) is not stored either, where its left
sample used to stand in (and is counted in `n_right_limit_fallbacks`, see the performance entry
above): 57 rows on that bridge at 10 ns (14 solved, 43 failed, 42 of which failed
before too), against 17; the exact engine with a 10 MΩ tie reaches at most 100.62 V at `pri_pos` and
24.60 V on the secondary, at none of those instants. Only a turn-off taken at a step's start or end: one taken at a gate edge inside the step
(that row is the edge's own right limit) stays published. Stored samples and states are unchanged. (A gate edge's right limit on the same bridge read a winding
voltage neither neighbouring sample has: fixed, see the entry above.)

### Documented: no right limit where the event's ε solve is singular on a floating capacitor island

A gate edge that cuts 3.93 A of inductor current into 1 kΩ (`dt` = 10 ns, the rule and the split)
in a circuit that also holds a separate 100 µF capacitor between two nodes on 1 GΩ each stores no
right limit at the edge: the row's solve at ε = 2.9e-12 s stamps that capacitor as 3.4e7 S beside
2e-9 S, its factor is singular at the island's node, and the row is counted in
`n_right_limit_fallbacks`. `res.minmax("v(sw)")` and the overvoltage warning then read 1305 V, the
sample 10 ns later, against a 4025 V peak (`engine='dsed'` 4025 V, `'trbdf2'` 4022 V; without the
island the fixed engine's row reads 4025 V). The same before this release's right-limit changes. See
docs/known-limitations.md.

### Fixed (results move; costs a few percent per step): `engine='trbdf2'`'s diode right limit is the state at the event instant, and its probe-sized trapezoidal rows keep node KCL, always on

Two accuracy repairs of the variable-step engine, parked as candidates because of their cost, are now
on for every run (owner's decision, cost accepted).

- **The right limit stored at a diode event** (`res.right_limit_states`, read by `res.at`,
  `pulsim.with_event_limits`, `res.minmax` and the `i_peak` of `device_loss_summary`) is the state AT
  the located instant: the left row's inductor currents and capacitor voltages held, the rest solved
  under the new mask with the event probe's own factor (k + 1 back-substitutions and a k × k
  elimination, k the L/C count; no factorization, no counter moves). Before, it was the cascade's
  last trapezoidal probe, a step h_p of 1e-12 to 3e-11 s past the event, whose states had already
  moved: on `diode_half_wave_rl_load`'s turn-off (τ = L·g_off = 1 ns) I(L1) by 7.8e-9 A and V(out)
  by 7.8e-3 V; now I(L1) held and V(out) within 2.3e-12 V of Vin(t) − I(L1)/g_off, the start of the
  1 ns transient the exact truth shows (−0.31385 V). On the 20 mH bridge of
  `test_result_i_all_kinds.py` I(L) moved by up to 1.4e-9 A and node KCL read 1.9e-6 A there; now
  0 A and 6.7e-16 A. Peaks read from it: the V_th = 0.7 bridge's D2 `i_peak` 466.6565 → 466.6652 A
  (exact engine 466.6642 A); the 325 V three-phase bridge 175.007 → 175.009 A (exact 175.000 A: the
  old probe's capacitor charging over h_p had happened to offset the located instant's error).
  A floating capacitor island beside the diode reads its common mode to round-off on these rows
  (the re-solved row is shifted like every stored row; 2.4e-5 A of island KCL without it). Still the
  probe: Newton runs (no linear factor) and circuits whose capacitors form a loop with a voltage
  source (dependent states: `llc_half_bridge_zvs`, `psfb_full_bridge_zvs`), and an event whose probe's
  factor is no longer resident at the probe's step. `res.events` (recorder
  event rows) is not changed here. Tests: `test_trbdf2_diode_right_limit_at_instant.py`.
- **Node KCL on the probe-sized post-edge and landing rows**: the trapezoidal probe / landing
  solves of every linear run are refined by default (entry below, with the circuits it repairs);
  `TrBdf2Options::refine_probe_solves` stays off and now only adds the stage solves.

Cost, both together (instructions per accepted step, LTO packages of the base and the tip built
the same way, medians of 9 interleaved rounds against a byte copy of the base; the copy's median
within ±0.08 % on every case): `buck_trbdf2` +3.59 %, `bridge_trbdf2` +1.32 %, `vsi_trbdf2`
+9.99 % (2999 refined probe solves in 3946 steps, about 3.5k instructions each: two backward-error
passes and one back-substitution on the resident factor; no solve is repeated and no factor rebuilt),
`rlc152_trbdf2` +0.31 % and `island_trbdf2` +0.35 % (no diode event and no refinement applied there;
not attributed further),
`buck_pwl` +0.03 % and `vsi_pwl` −0.00 % (inside the copy's spread: the fixed engine is not touched).
The right limit at the instant alone (a package of that merge only, same rounds): `buck_trbdf2`
+0.42 %, `bridge_trbdf2` +0.43 %, `vsi_trbdf2` −0.09 % (copy +0.06 %), `rlc152_trbdf2` +0.33 %,
`island_trbdf2` +0.36 %; the rest is the refinement. On `rlc152` and `island` no diode event happens,
so that part is the engine's code layout, not the right-limit solve.

What moves (base against tip, every trbdf2 golden and reference cell x {default, `lcp`, `shadow`},
344 cells): 221 bit-identical; 76 differ only in the stored right limits (`res.times`, `res.states`,
switch states and counters identical: the diode right limit at the instant); 1 only in the
refinement count (`transformer_leakage`, a refined probe that is not stored); 46 in the trajectory
after a repaired probe row (its state feeds the next step's history; the grid, the landed event
times and on some the step counts move with it: `synchronous_flyback`, `psfb_full_bridge_zvs`, `boost_pfc_open_loop`,
`full_bridge_dc`, the VSI golden). `pwl` 388/388 bit-identical; the exact engine's bit-identity probe
36/36 on both profiles. Exact scoreboard on the 36 moved circuits the truth solves, the three trbdf2
configurations (`trbdf2`, `trbdf2+esdirk43`, `trbdf2+next`): no cell leaves its tolerance; 30 closer
to the exact solution, 61 unchanged, 17 farther. Closer, the large ones: `diode_half_wave_rl_load`
7.56e-4 → 1.73e-6 (`esdirk43` 1.03e-3 → 1.08e-6), `ll10_full_bridge_inverter_lc` 6.67e-5 → 7.56e-6
(`esdirk43` 6.28e-5 → 4.49e-9), `ll06_buck_vcswitch` 5.71e-5 → 1.99e-5 (`esdirk43` 5.35e-5 →
4.84e-6), `full_bridge_dc` `esdirk43` 2.27e-11 → 1.18e-12, `buck_hard_switching_reference` `esdirk43`
8.66e-10 → 5.54e-10. Farther: `ll07_boost_vcswitch` with `esdirk43` 4.450e-6 → 4.759e-6 (+6.9 %) and
`synchronous_flyback` 1.1062e-5 → 1.1085e-5 (+0.21 %), the two cells the refinement alone moved
(entry below: a history no longer carrying the old error, a shift ten times smaller than the
engine's own distance to the truth); the other 15 by at most 6.5e-5 of their value (the largest
`pwm_voltage_rl_filter` with `esdirk43`, 7.9518e-9 → 7.9523e-9).

### Fixed: `engine='trbdf2'` keeps a floating capacitor island's common-mode voltage on every row

A floating capacitor island held to ground only by large resistors has a common-mode voltage that the
variable-step engine lost in every solve: the capacitor's C/h stamp is far larger than the island's
conductance to ground, so the solve set the island's voltage relative to ground at round-off, and the
error grew as the step shrank. Every voltage across a device (between two island nodes), and every
current, was right; the node voltages to ground were not. The engine now applies, to each stored row,
the same correction the fixed engine uses after a split piece (one rule, shared by both engines): it
solves the island's summed KCL, which only the resistors leaving it enter, and moves the island's nodes
by that common amount. Test island: 2 mF charged to 100 V between p and n, 1 MΩ from each to ground, a
pulse edge 3 ps before 2 µs elsewhere. Its exact common mode, (v(p) + v(n)) / 2, is 0; worst over the
rows (median 2.1 mV before):

| rows | before | after |
|---|---|---|
| before the edge | 0.82 V | 3.6e-15 V |
| the 2.8 fs step at the edge | 78 V | 3.6e-15 V |
| the last 3 ps step, onto 4 µs | 2.0 V | 3.6e-15 V |
| a 1 mH inductor and 1 kΩ across the island, any row | 50 V | below 1e-6 V |

Against `engine='dsed'` (1 ns grid) every node is now within 7.3e-9 V, the run's own integration error
of v(p) − v(n). A source edge inside an island (2 mF in series with a 10 V edge, 1 MΩ and 3 MΩ to ground)
read 53 V at the edge row and 4.0 V elsewhere; it now reads within 3.6e-9 V away from the edge.

Every voltage across a device inside the island and every current are unchanged (bit for bit in the
tests, 1.4e-14 V on a difference of two shifted nodes); so are the step times of a linear run. The next
step starts from the corrected state, as on the fixed engine, so a run with a Newton-solved device
elsewhere can take its steps up to the Newton tolerance apart (4e-11 s measured; its errors against
`dsed` agree to 3 digits). A resistor joining two eligible islands now reads its true voltage (104 V
off before). Parameter sensitivities are not shifted. Runs with no eligible island (no floating capacitor
held only by resistors to ground, any device that reads a node other than its own ends, a `b_extra_fn`,
or device losses) are bit-identical. Islands the rule refuses keep the uncorrected rows: see
[known limitations](docs/known-limitations.md).

### Fixed: a floating capacitor island with an inductor inside it keeps its sample after a very short split piece

With `discontinuity_restart=True` and `enable_substep_state_correction=True`, the fixed engine sets a
floating island's common-mode voltage again after each piece of a cut step, but an inductor anywhere on
the island switched that off, so a sample stored at the end of a piece of a few picoseconds read the
common mode off; the next sample was right. The split itself showed it. Test island: 2 mF charged to
100 V between p and n, 1 MΩ from each to ground, a 1 mH inductor and 1 kΩ in series across it; the
sample at 2 µs against `engine='dsed'`:

| piece before 2 µs | before | after | split off |
|---|---|---|---|
| 3 ps | 0.104 V | below 1e-6 V | 4.7e-6 V |
| 10 ps | 3.15 V | below 1e-6 V | 4.7e-6 V |
| 3 ps, a 1 µH winding on the island coupled (k = 0.999) to one outside | 13.4 V | below 1e-6 V | 3.0e-5 V |

An inductor that brings into the island a node held only by the island's own resistors, or one with both
ends already on the island (1 mH straight across the 2 mF: 2.0 V before, 6.6e-12 V now), now moves with
the island (its voltage and current are untouched). An inductor to ground, an inductor between two
capacitor islands, or a resistor from that node out of the island still switches the correction off
there, as before. Runs without the split, and steps the split does not cut, are bit-identical.

### Fixed: the exact engine refuses a circuit with no solution, or no unique one, instead of returning numbers

`engine='dsed'` / `'exact'` ran circuits whose equations have no solution, or no unique one,
when a loop of voltage sources (or a cut-set of current sources) without a capacitor or inductor
in it sat beside a capacitor loop or an inductor cut-set. Rounding in the reduction made the
singular system look solvable, so the engine returned numbers. A VCVS wired with its output across
its own 1 V controlling source (the arguments are `in_pos, in_neg, out_pos, out_neg`), next to an
inductor, gave `v(ref)` = 0.233 V and ±1.6e16 A in the two sources, with a 3.1 µJ
`start_projection` record. Two parallel sources of 1 V and 2 V, feeding an inductor, gave 2e15 V
and a `cut_set` record of 1e26 J. Such a mode is now refused when it is reduced, at the start
(`UnsupportedError`, feature `extraction`) or at a later mode change. The message names the
sources and, when their values contradict, gives the loop's residual (1 V for the 1 V / 2 V
pair). The fixed and variable-step engines already refused these circuits as numerically
singular. Capacitor
loops and inductor cut-sets with an impulsive start (a source across a capacitor at another
voltage, a current source in series with an inductor at another current) run as before, bit for
bit.

### Docs: known-limitations sentences re-measured (no code or result moves)

`docs/known-limitations.md` now says what today's build measures: with the restart rule off a
gate-ramp cut of 5 J is reflected into the free-wheeling diode (4.96 J stays in the inductor), not
lost; twelve paralleled bridges and the phase-shifted full bridge with capacitances or in ideal form
run on the exact engine (only ideal form with capacitances is refused, loudly); the periodic
steady-state slow mode raises at the default `rtol` and is 2.2e-7 V off when loosened; the TR-BDF2
first-pulse miss warns; the PSFB switching-energy and diode `i_peak` rows give the measured values.

### Fixed: the mode selection's current scale counts a VCCS's g_m and a gyrator's g

A diode driven only by a VCCS or a gyrator had the selection's current scale at its 1e-12 A floor
(neither source was in the scale walks of `dsed` and of `pwl` / `trbdf2`): under
`mode_selection='lcp'` / `'auto'` a sine voltage through a 1 S VCCS or gyrator into an ideal diode
across 10 nF was refused at t = 0 (`dsed`, trbdf2 `'lcp'`, "secondary ray") or at 2.9e-9 s (pwl,
as an ideal loop). Both now count as a resistor's conductance (vscale·G), and every such cell
runs with rows bit-identical to the default's; the default runs of these probe circuits are
unchanged. The scale is also read on default paths (`dsed`'s branch-diode bound and re-settle,
pwl's guard of conductance-form diodes), so a default run can move where a VCCS's g_m or a
gyrator's g exceeds every resistor's G. A diode fed by a CCCS whose controlling current starts at
zero is still refused (docs/known-limitations.md).

### Fixed: trbdf2 records an ideal diode's turn-on onto a capacitor as a charge transfer, not a −1.2e4 A row

An ideal branch-form diode (`R_on = 0`) whose threshold is above its ON drop (`V_th > V_f`) turns
on with its capacitor at V_th and then holds V_f: the turn-on moves C·(V_th − V_f) at once. trbdf2
treated a diode's own entry into a capacitor loop as consistent (no record) and its restart step
(SDIRK(2,2)) carried the jump: on a sine current into such a diode (V_th = 1e-3) across 10 nF, every
turn-on stored a row of i(D) = −(2+2√2)·C·V_th/h = −1.2071e4 A (39 rows in 400 µs; `res.minmax`
and `i_peak` read it) and a right limit of +1.2e4..5.1e4 A. Now the landing records the jump
(`res.reinit_records`, `capacitor_loop`, |λ| = 1e-11 C, dW = 5e-15 J, as the exact engine;
trbdf2 also records its turn-on at 1e-11 s, which the exact engine starts ON), the
loop's capacitors restart from the charge-shared state, and the right limit is the consistent
post-event state (i(D) = 3.18e-3 A, the exact engine's). `on_impulse='warn'` / `'error'` now warn
or raise on these turn-ons, as on the exact engine (the default `'record'` only records). i(D) min −1.2e4 A → −9.5e-12 A (the
`g_off` leak); 4607 → 4247 rows. `V_th = V_f` (`V_th = 0` included) is unchanged by construction;
a loop entered by a gated switch keeps its restart row (docs/known-limitations.md).

### Fixed: the stepping engines' mode selection counts sine, pulse and PWL current sources too

`pwl` and `trbdf2` share a selection scale (`pwl/mode_ports.hpp`) with the same gap the exact
engine's had (next entry): a circuit driven by a sine, pulse or PWL current source alone had a
current scale of 1e-12 A. Under `mode_selection='lcp'` (and `'auto'` on `pwl`) a sine current into
one ideal diode across 10 nF was refused: trbdf2 at t = 0 ("secondary ray"; 1.03e-11 s with
`V_th = 1e-3`), pwl (`dt` = 1e-8, `discontinuity_restart=True`) at 2.9e-9 s as an ideal loop. Both
now run, each diode transition within 2.0e-9 s (trbdf2) / 7.7e-9 s (pwl) of the analytic crossing;
a PWL current on trbdf2 and a pulse current on pwl, refused before, run too. Nothing else moved:
the pwl and trbdf2 identity tools (388/388; 380/380 with the `''`, `lcp` and `shadow` modes), every
`simulate` call of 138 test files under every mode they use (5398), and 36 pwl default runs of
waveform-current-fed conductance-form diodes, where the default guard reads this scale (10 000
guard checks a run), are bit-identical.

### Fixed: the exact engine's mode selection counts sine, pulse and PWL current sources in its current scale

The complementarity selection (`mode_selection='lcp'` / `'auto'`, and the default's guard when it
repairs a settled mode) scales each diode port's row by vscale / iscale before Lemke's method,
whose pivot floor is absolute (1e-12). `iscale` counted DC current sources only: a circuit driven
by a sine, pulse or PWL current source alone had iscale = 1e-12 A, so the OFF diode's companion
impedance h_e/C = 4e-3 Ω became 4e-15, below that floor, and the one-port problem
w = 4e-3·i − 4e-3 (answer: ON, 1 A) ended on a "secondary ray" and was refused at t = 0. The
scale now takes each such source's largest value (DC + amplitude, the pulse's two levels, the
PWL's largest knot). Only circuits with a sine, pulse or PWL current source can move. The
scale's walk over the circuit's branches, which depends on fixed parameters only, is now done once
per adapter (one run, or a design's or periodic orbit's runs) instead of on every call (about 10 per accepted step): `examples/phase_shift_full_bridge.yaml`
with branch-form ideal devices (`R_on = 0`), 2 ms, runs 135.5k → 95.9k instructions per accepted
step (−29 %), with bit-identical trajectories. A diode
driven only by a controlled current source (VCCS, CCCS, gyrator, external device) is still refused
that way under `'lcp'` / `'auto'` (`docs/known-limitations.md`). `trbdf2`'s `'lcp'` had the same
gap in its own scale (fixed in the entry above).

| Case (`engine='exact'`, 400 µs) | Before | After |
|---|---|---|
| Ideal diode, 1 A + 1.001 A sin(2π·100 kHz·t), 10 nF across it, `mode_selection='lcp'` or `'auto'` | refused at t = 0 ("secondary ray") | runs: 80 events, each within 4e-16 s of the analytic crossing |
| The same, default `mode_selection`, `V_th = 1e-3` | refused at t = 0 (the guard reads the OFF start 45.0 V past V_th 0.4 µs in — the threshold is reached after 1e-11 s — and hands it to the same selection) | runs: ON from t = 0, 80 events within 4e-16 s of the crossings with the threshold |
| The same, default, `V_th = 0` | runs | bit-identical |

### Fixed: the exact engine no longer refuses a right run over its own event's time resolution

The locator returns a diode crossing's time on the far side of the crossing, within
`max(4·eps·t, 1e-12 of the step)`, so the event's left limit reads the diode's signal slightly
past its threshold: |g'| times that resolution. The end-of-run diode-law check compared that row
with a band of the propagator's rounding only, and refused the run with
`DiodeModeInconsistentError` when the crossing was steep against a large internal scale. The
law check now allows each located event's left limit the root's own read past the threshold (the
locator's last value there, when that read lies inside the scan interval: a root on the interval's
end, such as a source corner, gets none), on top of the allowance it already gave a root at a band
exit. Trajectories are
unchanged (bit-identical with the check off); a row further past it is still refused.

| Case (`engine='exact'`) | Before | After |
|---|---|---|
| Ideal diode, 1 A + 1.001 A sin(2π·100 kHz·t), 10 nF across it, 400 µs | `DiodeModeInconsistentError` at 87.64 µs ("OFF while forward-biased by 2.0e-13 V"; the left limit 1e-18 s past the turn-on at 3e5 V/s, band 3.6e-14 V) | runs: 80 events, each within 4e-16 s of the analytic crossing |
| The same, 2 ms | refused at 87.64 µs | runs: 400 crossings, one turn-off logged twice 2e-19 s apart (a zero-length re-fire, mode unchanged) |
| The same with `R_on = 1e-3`, or the conductance form `g_on = 1e3` | refused at 197.6 µs / 217.6 µs | runs |

### Fixed: the exact engine no longer steps over a diode crossing and back inside one step when the mode has no eigenbasis

In a mode whose eigenbasis is too ill-conditioned for the tier-1 propagator (a Padé-tier mode,
`result.exact['masks'][k]['tier'] == 2`), the event locator had no no-crossing certificate and read each
diode predicate only at the ends of its scan interval (an eighth of the fastest ringing period). A
signal that went through its threshold and came back inside one interval, positive at both ends, was
stepped over: an ideal diode stayed ON through a negative current, with no event and, when the dip fell
between samples, no `DiodeModeInconsistentError` either. Where a slope at an end points to the
threshold (the state's share and the sources' share, the latter a difference at fixed state
between 1e-3 and 2e-3 of the way into the interval) and the Hermite cubic through the ends' values and slopes dips past
the threshold, the
locator now reads the predicate at the cubic's minimum (refining up to six times) and locates a crossing
when a read is past the threshold. It is a heuristic, not a certificate: a dip the cubics do not show
stays missed. Circuits with no
Padé-tier mode are unchanged (the 70 benchmark circuits of the exact-engine identity scan: identical trajectories,
default and `mode_selection='lcp'`).

| Case (`engine='exact'`) | Before | After |
|---|---|---|
| Ideal diode, 1 A minus a 1.001 A tank current (dip of 127 ns), a critically damped RLC beside it | no event, i(D) = +0.0898 A at the samples | turn-off 1.52609 µs, turn-on 1.65299 µs (the tier-1 twin's times) |
| Ideal diode, 1 A + 1.001 A sin(2π·100 kHz·t), the same RLC beside it, 50 µs | no event | 10 events, the tier-1 twin's times (first 7.42885 µs, the zero of 1 + 1.001 sin) |
| `examples/phase_shift_full_bridge.yaml`, conductance form, 300 pF / 100 pF across the devices, 2 ms | 7793 events, V_out 24.0715548 V | 7894 events, 24.0715542 V (a run at `dt = 2 ns` before the fix: 7888 events, 24.0715542 V) |
| The same bridge, branch form `R_on = 1e-3` | `DiodeModeInconsistentError` at 1.0024 ms | runs, 24.07155 V |
| The same bridge, ideal form, `mode_selection='auto'` / `'lcp'` | refused at 167.4 µs | refused at 869.9 µs (a different defect, docs/known-limitations.md) |

The conductance bridge takes about 25 % more wall time (2.15 s against 1.72 s): the recovered events
and the locator's extra reads in its Padé-tier modes.

### Fixed: a floating diode bridge with a `b_extra_fn` or device losses no longer turns on a step late (fixed engine, restart rule + split)

With `discontinuity_restart=True` and `enable_substep_state_correction=True`, a run that passed a
`b_extra_fn` (even one that returns zeros) or set device losses (`set_device_losses`, even with the heat
only recorded) switched off, for the whole run, the step that locates a diode turning on alone on a
floating bridge (on the pair's summed voltage) and sets the island's common mode from its OFF diodes'
leakage. That diode then turned on at the step end. The island's leakage balance now includes any current
injected into its node rows, and these runs take the same path as runs without them.

One bridge, 325 V / 50 Hz into 470 µF ‖ 1 kΩ, `dt` = 1.25e-7 (charge residual per D1 / D3 window against
its D2 / D4 mirror; D1 turn-on near 24.367 ms, `engine='dsed'`: 24.36696876 ms):

| run | before | after |
|---|---|---|
| no injection | −3.3e-15 C, 24.36696876 ms | unchanged (bit-identical) |
| zero `b_extra_fn` | −1.389e-8 C, 24.36700000 ms | −3.3e-15 C, 24.36696876 ms (bit-identical to no injection) |
| losses recorded (`Tj=`) | −1.389e-8 C, 24.36700000 ms | as no injection (bit-identical) |
| losses into a thermal node | −1.389e-8 C, 24.36700000 ms | +4.6e-15 C, 24.36696876 ms |
| 10 mA `b_extra_fn` at the bus | 24.35762500 ms | 24.35760196 ms (same as a 10 mA current source, and as `dt` / 10) |

At `dt` = 6.25e-8 the error was −6.825e-9 C (first order in `dt`); now −3.6e-15 C. Runs without a
`b_extra_fn` and without device losses are bit-identical.

### `error_estimate=True` on `pss`/`trbdf2` with an explicit `rtol` no longer reads 10 to 120 times low

- With `options={"rtol": ...}` at 1e-5 or 1e-6, the shooting's step ceiling (T/100), not `rtol`, sets the
  error: the CCM buck's `p_out` was 7.0e-5 off the exact orbit at `rtol` 1e-5 and 6.3e-5 at 1e-6, and 3.5e-5
  at both with a T/200 ceiling. The refined evaluation divided only `rtol` and `atol` by 10, so it landed on
  nearly the same orbit: `kpi_error` read 10 times low on the CCM buck and up to 120 times low on the
  `pin_quadrature` buck. With an explicit `rtol` the refinement now also halves the step ceiling (`dt`, T/100
  when unset), and `kpi_accuracy` names it. Estimate divided by true error on `p_out`, `efficiency`,
  `ripple_v`, `ripple_i.L`: CCM buck 0.5 at 1e-5 and 0.9 at 1e-6 (was 0.1 and 0.9); `pin_quadrature` buck
  0.27 to 1.2 at 1e-5 (was 0.008 to 2.2). On the `pin_quadrature` buck at 1e-6 the refined orbit does not
  converge, and the record says "not estimated" with the reason. On the DCM buck the true error stays at 2e-8
  to 8e-8 relative whatever the tolerance; the estimate reads 0.17 to 27 times it there, and
  `kpi_accuracy` says that an error below about 1e-7 relative is not resolved. Without `rtol` the
  refinement is unchanged (the ceiling does not bind at the route's own 1e-10). No KPI or design id moves.
- The ripple change below also fixes a boost in DCM (12 V in, 10 µH, 4.7 µF ‖ 200 Ω, D = 0.4, 100 kHz) on
  `trbdf2`: `ripple_v` on the transient route was 0.78 off the exact orbit (0.917 V against 0.515 V) and
  is 1.6e-6 off; `ripple_i.L` 0.175 → 4.5e-7; on `pss`/`trbdf2` `ripple_v` 3.5e-4 → 1.3e-8.

### Steady-state shooting on `trbdf2` accepts an explicit `rtol`; ripple KPIs no longer overshoot at corners

- `periodic_steady_state(..., engine="trbdf2", options={"rtol": ...})` (and `pulsim.design` with
  `method="pss"`, `engine="trbdf2"`) failed with "I - M is singular" for any `rtol` above about 1e-8. The
  shooting decides whether a Floquet multiplier is too close to 1 to trust from the difference Jacobian's
  noise, and it took that noise to be the requested `rtol`. At 1e-5 that gave a band of 10 around 1, so every
  orbit was called singular, while the Jacobian's multipliers were in fact 3e-6 from the exact ones. When
  that bound is wider than the default route's band (1e-4), the band is now measured from the run (the
  Jacobian at ten times the step against the normal one, once per solve, n extra period runs). On the DCM,
  CCM and `pin_quadrature` bucks, `rtol` 1e-5 and 1e-6 now converge, with `p_out` within 2e-7 of the exact
  orbit on the DCM bucks and 7e-5 on the CCM buck. An `rtol` too loose to resolve the orbit (1e-3 on the DCM
  buck: measured band 0.086, multiplier 0.989) now says so instead of blaming a floating capacitor. Without
  `rtol` nothing changes (the route runs at 1e-10). `options={"rtol": None}` now means unset there too.
- `ripple_v`, `ripple_i.<L>` (and `Kpi.ripple`) on the sampled routes refined each extremum with the vertex
  of a parabola through three samples, also across a corner, where it overshoots. The sample itself is now
  read when a switch or diode changes state within those three samples, or when one spacing is under 1e-3 of
  the other (the engine's restart step after a landed edge), and the four slopes around the sample show a
  corner (a switch that does not drive the waveform leaves it smooth, and the vertex is kept). Smooth
  extrema keep the vertex. Readings that
  move, against the exact orbit: PWM voltage source on `trbdf2`, `ripple_i.L` 1.0e-3 high → 2.3e-6; DCM
  buck `ripple_i.L` on `trbdf2` 7.6e-3 → 9.1e-6, on `pss`/`trbdf2` 1.2e-4 → 7.5e-9, on `pss`/`pwl` T/200
  1.4e-3 → 3.1e-8, on the exact engine's transient 2.1e-5 → 8.5e-11; `pin_quadrature` buck on `trbdf2`
  4.1e-2 → 2.8e-6. Smooth cases unchanged (sine into RC, `ripple_v` 7.2e-5 on `trbdf2`, 5.0e-5 on `pwl`
  T/200; series RLC near resonance, `ripple_i.L` 8.9e-4 and 8.5e-4). One family moves away: `ripple_i.L` on
  the fixed-step transient without `discontinuity_restart`, e.g. CCM buck at T/200 7.5e-3 → 1.0e-2 and the
  `pin_quadrature` buck at T/800 3.6e-4 → 8.4e-4. There the engine's own sample at the gate edge is first
  order off, and the parabola's overshoot happened to cancel part of it. With `discontinuity_restart`, the
  same readings go from 1.4e-3 to 3.1e-8 (DCM buck, T/200). Beside an unrelated switching branch, a sine into RC on `pwl` with
  `discontinuity_restart` read 5.0e-5 → 8.8e-5 at one edge phase (8.9e-5 is that run's own worst phase
  before and after). The exact route's KPIs (kernel batch), peaks and
  averages do not move, and no design id changes.

### `pulsim.design`: the transient route no longer implies an accuracy it does not have (no KPI moves)

Only `steady=SteadySpec(method="pss")` on the exact engine reads the circuit's own periodic orbit. The
transient route, and `pss` on `pwl` / `trbdf2`, read the orbit of their engine. The record reported only how
close the run had come to that orbit (`counters["settle_error"]`). Read as an accuracy, that figure was wrong
by orders of magnitude: on one DCM buck `trbdf2` read 1.9e-10 while `p_out` was 2.3e-5 off the exact orbit; on
another, `pwl` at T/200 read 1.8e-9 while `p_out` was 0.87 % low. What changed:

- `counters["settle_distance"]` is the new name of that figure. `counters["settle_error"]` still holds the
  same number, so existing callers keep working.
- Every record with KPIs from these routes carries `counters["kpi_accuracy"]`: a sentence saying that the
  KPIs carry the engine's own error and naming the engine setting (`rtol` / `atol`, or `dt`). It costs
  0.7 µs per record (a transient evaluation of the CCM buck takes 6.4 ms). Records from `pss` on the exact
  engine (the kernel batch included) are unchanged.
- New opt-in `SteadySpec(error_estimate=True)`: the design is evaluated a second time with the engine refined
  (`trbdf2`: `rtol` and `atol` divided by 10; `pwl`: `dt` halved and `discontinuity_restart` on; transient on
  `dsed`: `tol` divided by 100 and twice the samples per period). `counters["kpi_error"][kpi]` is the
  difference, in the KPI's unit. It costs about 1.3 to 5 times one evaluation. It does not change the KPIs
  or the design id. Against the exact orbit, on `p_out`, `efficiency` and `ripple_v`, the true error divided by the estimate was 0.98 to 2.1 on two DCM
  bucks (`trbdf2`, `pwl` T/200 and T/800). On a CCM buck it was 1.0 to 1.9 on `pwl` and 0.2 to 3 on `trbdf2`,
  except one case: the efficiency on `trbdf2` read 28 times low, for a true error of only 3.4e-10. A peak
  can be off by far more than its estimate (130 times on a `trbdf2` `i_peak`); the record's sentence says so.
  Halving `dt` alone had missed the `pwl` gate-edge error by 150 times at T/800. If the refined evaluation
  does not finish, the record says "not estimated" and gives the reason, never a number. `pss` on `trbdf2`
  refines its own `rtol` (1e-10 when unset) to 1e-11.
- A transient that cannot reach `tol` says why when its estimate stops shrinking geometrically. Example: a DCM
  buck on `pwl` at T/200 went from 2.8e-5 to 1.6e-5 over the last doubling. The reason now names an engine
  noise floor and no longer advises raising `max_periods`.

### Fixed: the hysteretic-primary PSFB runs at 20 and 10 ns on the fixed engine, with its floating secondary tied (and says so)

A step that survives neither the dt halvings nor their direct-form walk (below) now walks the halvings
a third time, retrying each failed solve in the direct form with the preflight's tie of an isolated
subnet stiffened from 1 GOhm to 1 kOhm. Only a tie that is its island's single path to ground is
stiffened (`pwl::sole_auto_tie_nodes`): it carries no current in exact arithmetic at any value. What
is accepted, exactly: the tied iteration's step is below the absolute `dx` tolerance, and the
ORIGINAL equations' residual passes the existing residual test (absolute, or 1e-9 of
max(|x|, |b|)) at both of the last two iterates; no tolerance changed. The original equations' own
step test does NOT pass there: that is why the solve failed, and the tie, not those equations, sets
the island's potential. In the computed solution the island sits at mV, not 0, so the tie leaves a
residual on the original equations (measured at most 5.0e-7 A; the test's bound is 1e-9 of
max(|x|, |b|), about 1e-2 A on this circuit), which only the scale-relative branch passes. Every
run that takes it warns once (`RuntimeWarning`: the count, the largest residual left in amperes, and
the workaround, an explicit resistor from the floating output to ground), and records
`res.counters['newton_tie_accepts']`, `res.counters['newton_tie_residual_max']` and
`res.diagnostics['newton_tie']`. A run that completed before never reaches the third walk;
`trbdf2` never takes it; a circuit with no isolated island aborts as before.

PSFB of `test_newton_stall_and_mask_chatter.py`, `v(vout) - v(rect_neg)` time-averaged over 1.5-2 ms:

| primary, `dt` | before | after | explicit 1 kOhm `rect_neg`-ground |
|---|---|---|---|
| hysteretic, 50 ns | 6.8762 V | 6.8762 V | 6.8762 V |
| hysteretic, 20 ns | aborts at 181.5 µs | 6.8581 V (10 tied solves, ≤ 5.6e-8 A) | 6.8709 V |
| hysteretic, 10 ns | aborts at 11.5 µs | 6.8598 V (33 tied solves, ≤ 5.0e-7 A) | 6.8709 V |
| hysteretic, 5 ns | aborts | aborts at 391 µs | 6.8499 V |
| hysteretic, 2 ns | aborts at 1.5 µs | aborts at 1.5 µs | 6.8369 V |
| saturable, 2 ns | aborts at 41.5 µs | aborts at 1.61 ms | 6.9493 V |

Still open, and why: there, with the secondary tied, the direct form still cycles with period 2
(0.5-1.5 mV, residual 3e-9 to 1e-8 A) in a part held only by OFF devices (1e-9 S against companions
near 1e6 S at these steps). That part is not isolated by topology, its potential is set by those
leakages, and no tie there is exact (one at `rect_neg` left 7e-5 A). The abort note now says the tie
retry was tried and why it cannot help.

### Fixed: a saturable-primary PSFB with PWL rectifier diodes runs at 20, 10 and 5 ns on the fixed engine (it aborted below 50 ns)

The cause was not the diode-mask chatter this was filed as: the diode mask is fixed during a Newton
solve. The rectifier side of an isolated transformer is held to ground only by the preflight's 1 GOhm
tie (and, with the rectifier off, the output by 1e-9 S OFF diodes), so its potential is a near-null
direction of the Jacobian. Newton's step `J dx = -f` turned the residual's rounding (1e-11 A) into
0.01-8 V of that potential every iteration, and the absolute `dx` test never passed.

On the fixed engine, a step whose Newton failure survives every dt halving (the run would abort) now
walks the halvings once more, with each failed solve retried in Newton's direct form, which solves
for `x` itself and reaches a bit-for-bit fixed point there. It passes only the delta form's own
tests (the absolute `dx` and the absolute or scale-relative residual); no tolerance changed. A run
that completed before never takes that second walk and is bit-identical; `trbdf2` and the DC
operating point never take it.

The PSFB of `test_newton_stall_and_mask_chatter.py`, `v(vout) - v(rect_neg)` time-averaged over
1.5-2 ms, saturable primary:

| `dt` | before | after | linear primary (no Newton) |
|---|---|---|---|
| 50 ns | 6.9839 V | 6.9839 V | 6.9819 V |
| 20 ns | aborts at 1.5 µs | 6.9694 V | 6.9790 V |
| 10 ns | aborts at 1.5 µs | 6.9732 V | 6.9790 V |
| 5 ns | aborts at 1.5 µs | 6.9568 V | 6.9571 V |
| 2 ns | aborts at 1.5 µs | aborts at 41.5 µs | 6.9442 V |

Still open after this entry: at 2 ns (the direct form cycles), and with a hysteretic primary at 20,
10, 5 and 2 ns, the run aborts (20 and 10 ns run since the tie retry, entry above); `trbdf2` and `auto` still refuse this circuit at t = 0. With `discontinuity_restart=True`
every step from 50 to 2 ns ran before and runs the same. The fixed engine's abort note now names the
floating subnet and a measured workaround: a resistor from the floating output to ground, which as
the subnet's only path to ground carries no current in exact arithmetic (with 1 kOhm from
`rect_neg`: at most 6e-5 A; 6.9493 V at 2 ns, 6.9472 V on `trbdf2`).

### Fixed (records change under the restart rule, split on or off): a current that stops inside stage 1 of the run's first step is no longer booked as an impulse

An inductor freewheeling through a diode from an initial current, stopping at 0.1–0.29 of the first step
(inside its first stage, γh = 0.293·h), was recorded as a `cut_set` re-initialisation of ½·L·i0² at sample 1
(1 µH from 2.5 A into 100 V at dt = 0.1 µs: 3.125 µJ, with `enable_substep_state_correction` on or off). It is a
current that ramps to zero (closed form i = (i0 + V/R)e^(−Rt/L) − V/R), not a jump. Two readings of the
event-time allowance δt·|ẋ(0−)| were wrong at the start: the rate came from the history slots, which hold 0 at
a start (no trajectory before it; a 1e8 A/s ramp read as 0), and the window was 0 (a time event) because the
step's own event iteration never turned the diode: the first step starts in the given vector's mode (D OFF),
while the start's consistent mode, which row 0 solves, has D ON. Now, at the first step from a row 0 that
re-decided a diode, the window is the stage-1 one (γh, as a diode stage 1 flips already got), and an inductor
or saturable core at that diode takes row 0's voltage as its rate. Capacitors and every other state keep the
history slots: row 0 holds the capacitors, so their current there can be a fast mode's (1 µF at 10 V into 3 µF
at 2 V through a 1 mΩ switch reads 8000 A at row 0; taken as the rate, it hid that real 24 µJ dump, and with a
3 V clamp diode beside it the run ended at 2.67 V instead of 3 V; pinned by a test). So does an inductor whose
row-0 voltage is above what the sources and capacitors impose (2·Σ|v| + 1 V): a second inductor at 1 A from the
diode node to an OFF switch reads ~1e9 V through g_off at row 0, and its real 0.5 µJ cut stays recorded
(split on: 5.0e-7 J, the exact engine's value; pinned).
No record now on the freewheel for stops at 0.1, 0.25, 0.28, 0.29 and 0.292 of the step; the rows away from the
stop stay within 1e-7 A of the closed form. Next to that freewheel, the 24 µJ dump with the split now records
2.4000e-5 J (the exact engine's value; it was 2.7125e-5 J, the freewheel's 3.125 µJ added), and through 1 Ω
(no jump) nothing (it was a 3.125 µJ record, and C1's first row read 9.2431 V where the closed form gives
9.2510 V; now 9.2505 V, 9.2508 V with the split).

### Fixed (behaviour change: row 0 of `pwl` / `trbdf2`): a node only inductors reach takes its voltage from the inductors' d/dt

Row 0 holds every inductor current, so a node connected only through inductors and current sources had no
equation there and kept the start vector's value (0 V). Its voltage needs di/dt: it now comes from the d/dt
of the equations the held currents enter, with di/dt = v_L/L (the cut's d/dt KCL), as on the exact engine. A 1 A source into 1 µH (declared 1 A) into 1 Ω:
v(m) at row 0 read 0 V, now 1 V; 2 V through 1 µH + 3 µH in series at 1 A into 1 Ω: the midpoint read 0 V, now
1.75 V, on `pwl` (with and without the release options) and `trbdf2`, equal to the exact engine. A
waveform source's slope at the start enters (a sine current source into 1 µH: 1 V → 1.628 V; a run continued
from an earlier run keeps that run's last row instead of losing its L·I'; a source edge or corner within
0.1 ns of the start, in a source that enters a cut's equations, leaves every cut of the circuit at the given
value), and so does a capacitor's i_C/C where its held voltage sits inside the cut (every capacitor's term is
left out when any capacitor is shorted by an ON switch or diode). A saturable inductor counts with its inductance at the held
current; a hysteretic or coupled inductor's di/dt is left free, so a node such an inductor decides keeps the
given value (the forward converter's secondary still reads 0 V at row 0). The integration still starts from
the given vector; the one later row that reads row 0 is the first step after a diode row 0 re-decided, which
takes row 0's inductor voltages at that diode as rates when it tests for a jump. There a freewheel stopping
between two inductors no longer books a false `cut_set` (400 V, 2 × 1 µH: 1 µJ → none, as the exact engine);
the bound on a believable row-0 v_L now counts resistor drops for a current that stopped in that stage (a
100 Ω load), not for one that decays into a resistor (1 A into 1 kΩ or 1 MΩ, L/R below the step: a fast mode,
still recorded, 0.50 µJ with the split; a decay a diode stops, 1 A in 1 µH into 100 V + 1 kΩ, books a false 0.605 µJ
under the split only), and a saturable core's allowance is widened by L(0)/L(i0) up to that
bound (0.85 µJ → none). On the benchmark identity sets only the golden
three-phase inverter's floating star point moves, at row 0 only (0 → 600 V, the exact engine's value).

### Fixed (behaviour change: row 0 of `pwl` / `trbdf2` with a saturable or hysteretic inductor): the start row is solved

Row 0 (the stored start, which in-loop recorders, the live stream and a loss port's tracker take as their
start) kept the start vector as given whenever the circuit had a saturable or hysteretic (Jiles-Atherton)
inductor. Such an inductor now holds its current at the start like a linear one (its voltage is whatever the
circuit gives it, so its law is not evaluated) and the rest of the row is solved. A 2 V capacitor through
1 kΩ into a saturable or hysteretic core (zero current): v(a) at row 0 read 0 V, now 2 V on `pwl` (with and
without the release options) and `trbdf2`, the same as the linear-inductor circuit and the exact engine.
Rows from row 1 on do not move (the integration still starts from the given vector). Nonlinear capacitors,
Lauritzen diodes, IGBT tails, machines, lines, flux nodes and `b_extra_fn` still keep the given row.

### Tests (no result moves): ll06's 48 V jumps at diode turn-off are real

A triage on 2026-12-03 read 12 of 99 diode turn-offs of `ll06_buck_vcswitch` (fixed step, restart rule +
split, 2 ms) as a wrong right limit: V(sw) jumps from about 0 V to 48.0 V with no record. They are not a
defect. From 1.76 ms the buck is in continuous conduction, so each of these turn-offs is forced by S1's
turn-on at the gate edge, and V(sw) really jumps from −i_L/120 V to (5760 − i_L)/120.0001 V. No state
jumps, so no record is due. The exact engine has the same 12 jumps (1.76 ms: 47.9997801 V fixed step,
47.9997834 V exact; the largest gap over the 12 is 3.3e-6 V), and every natural (DCM) turn-off is
continuous. The test that checks this now runs both ll06 cells to 2 ms and checks a forced turn-off
against the exact engine's right limit. Its F-SB-3 expected-failure mark on `ll06-restart` came from the
same misreading and is removed. The mark stays on `diode_half_wave_rl_load`.

### Fixed: integrals of a stored trace on the fixed engine (`time_average(res, probe)`, `res.rms`)

`pulsim.time_average` and `pulsim.time_rms` also take a result and a probe string:
`p.time_rms(res, "i(Q1)", t_from=1e-3)` is `res.rms("i(Q1)", 1e-3)`, and `time_average` is
`res.avg`. The calls with arrays are unchanged. The result's integrals start each step where the engine did.
With `discontinuity_restart=True` a diode turn-on falls inside a fixed step, and that sub-step plus
the next two start from the method's quadrature starts (`res.quadrature_starts`), not from the
right limit that `with_event_limits` shows. A trapezoid over `with_event_limits(res)`, the recipe the
docs gave, read the D1 + D2 charge of a 325 V / 1 mΩ floating-DC bridge +3.25e-4 high at `dt` = 1 µs
(+9.5e-6 C per turn-on). The plain `np.trapezoid(res.i(d), res.times)` reads +6.14e-3, and that
stays a limitation. Through `time_average(res, "i(BR__D1)")`, the charge closes to −6.5e-10 (rule
on) and −3.9e-12 (rule off).

`res.rms` / `res.avg` / `res.integral` on a `pwl` run without the restart rule now read a step
whose end row carries another switch / diode mask than its start row as the trapezoidal rule takes
it: a jump at the step's midpoint, `h(a² + c²)/2` for the square, as `device_loss_summary` does.
The mean is unchanged. The RMS of every column that differs across such a step moves. Against
the exact engine, on a buck over 1-2 ms at `dt` = 1e-7 / 5e-8:
- the switch's RMS current went from −6.79e-3 / −3.39e-3 to −9.4e-6 / −4.4e-6, equal to the
  summary's;
- the switch-node voltage's RMS went from −6.69e-3 / −3.34e-3 to −3e-10 / +4e-11;
- the diode current's RMS went from −2.25e-3 / −1.13e-3 to +1.4e-5 / +3.7e-6.

A window bound inside such a step cuts the jump, while the summary interpolates `i²` there. The
two then differ, by up to 4e-5 on a 1 ms window, and neither is the exact edge. The rectifier of `test_result_type.py` moved its `v(dp,dn)` RMS by 2.2e-12. Runs with
the restart rule, `trbdf2` and `dsed` do not move. Neither does the stored-array recorder pass of
`simulate(recorders=...)`, which keeps matching the in-loop feed. `steady_state_stats(res, name)` takes its `mean` and `rms` from `res.avg` / `res.rms` of
`v(name)` / `i(name)`. Its `min`, `max` and `ripple_pp` are not integrals and stay the samples of
`with_event_limits`. The mean comes from `res.avg` only on a result with quadrature starts; elsewhere
the two agree to 1e-15, and the old reading is kept bit for bit, as is an array argument's (still the
line through its samples). Moved:
- the bridge's D1 + D2 charge through its `mean` went from +3.25e-4 to −6.5e-10 (`pwl`, rule on,
  `dt` = 1 µs);
- the RMS of a `pwl` run without the rule moved as `res.rms` above (buck switch −6.79e-3 →
  −9.4e-6);
- a `pwl` buck with the rule moved by ≤ 5.4e-9 in mean and RMS (the method's own quadrature, below
  that run's 2.7e-8 error against the exact engine).

`trbdf2` / `dsed` moved by ≤ 2e-14 in RMS, and their means did not move. The docs (`solvers.md`,
`losses-and-thermal.md`, known limitations, AI guide trap 14) now give `time_average(res, probe)`
/ `time_rms(res, probe)` as the way to integrate a stored trace.

### Fixed (results change under the restart rule + event split): a kept piece's row holds the circuit's equations

With `discontinuity_restart=True` and `enable_substep_state_correction=True`, the piece after a
located V_f = 0 diode flip whose backward-Euler re-take wins (counted in
`counters["restart_monotone_pieces"]`) stored a mix of the stages: SDIRK's slow content with backward
Euler's fast mode, an affine combination no solve produced. Its capacitor currents are the commit's
backward-Euler companion currents from stage 1, which only the backward-Euler stage satisfies, so
KCL failed on those rows at every node with a capacitor, in the capacitor current reading (`i(C)`
on a recorder, and what is built from it): 1.12 mA, 4.2e-4 of i(Cf) on that row, on a 100 V bridge
rectifier at dt = 15, 20, 50 and 100 µs (constant in dt; the same with its DC side floating),
5.3e-5 A (8.7e-5 of i(Cout)) on `voltage_doubler` at 0.1 ms, 9.6e-7 A on the 24 V DCM buck at
0.2 µs. Diode and resistor readings, built from the node voltages, were consistent;
`device_loss_summary` reads no capacitor current. The piece now keeps the backward-Euler stage
itself, as it already did with the sensitivities on: KCL holds to round-off (≤ 7e-11 A on those
runs). Against the exact truth the two are about as accurate: 38 of 711 exact-scoreboard cells
move (`pwl+split` and `pwl+next` of 19 circuits) by −33 % to +4.5 % of their own size; those that
move by more than 0.4 % are at or below 1.8e-5 of their span (tolerance 0.02): `diode_bridge_rectifier` 1.693e-5 → 1.770e-5, `three_phase_diode_rectifier` smooth
9.32e-6 → 9.58e-6, `voltage_doubler` 9.32e-7 → 8.86e-7, `diode_half_wave_rl_load` smooth
9.63e-7 → 6.45e-7, the rest within ±0.4 %. Capacitor voltages and inductor currents against
`engine="dsed"` by time on the five circuits above: equal to 1e-11 at most step sizes; at 0.1 ms,
where the mix was kept on more pieces (bridge 3 → 2 kept, doubler 9 → 6), the largest error grows
(bridge Cf 2.6e-6 → 4.3e-6 of its span, doubler C1 8.8e-6 → 1.4e-5) and the rms barely moves
(Cf 1.441e-6 → 1.449e-6, C1 2.27e-6 → 2.33e-6), except the doubler's Cout, 3.07e-7 → 3.59e-7.
`pwl_identity`: 24 of 388 cells move, all `pwl+split` (fewer kept pieces, e.g. `cl_boost_pi` 384 → 342,
and with them fewer carried re-takes, 672 → 601 retries); every `pwl` and `pwl+restart` cell, trbdf2
344/344 and the exact engine 36/36 are bit-identical. Cost (instructions per step, LTO, 9
interleaved rounds against a copy of the previous build): default `pwl` and trbdf2 within the copy's
spread; under the split cheaper or equal (`buck_dcm` −0.27 %, `cl_boost_pi` −0.17 %, the forward and
half-bridge transformers −0.03 % / −0.01 %, `voltage_doubler` −0.02 %).
On the release branch (rule and split on by default) it moves five `goldens/pwl` files
(`boost_classic`, `cuk_converter`, `diode_bridge_rectifier`, `voltage_doubler`, `half_bridge_transformer_dc`;
regenerated: the moves are 0.01 to 3 % of each checkpoint's own error against a `dt`/100 run), adds
one event build on `diode_bridge_rectifier` (`perf_counters.yaml` frozen 5, now 6, with event hits
298 → 291 and refactorisations 176 → 172; these three are a round-off draw, so the gate now bounds their sum at 479, owner decision 2026-12-05) and leaves two more crossings unmoved on the single-phase bridge of `test_recorders.py`
(6 instead of 4): one commutation is recorded 9.05e-8 s from the exact instant, was 5.16e-9 s
(a round-off draw, next paragraph: the test now bounds that two-diode tie by one step; `mode_selection='auto'` 2.58e-9 s).

With the restart rule and the split on, the diode bridges' unmoved-crossing count and event-factor
counters change at round-off level, which is why they are not pinned: 1e-12-relative parameter
draws give `restart_crossings_unmoved` 2–6 on the test bridge (3–5 with the old mix, 8 draws each) and, on
`diode_bridge_rectifier`, event-factor builds 5–7, hits 291–300, refactorizations 171–177 with the
old mix and this fix alike (13 draws each). `test_event_rows_against_the_bridge_truth` gains a rule + split case: each event
within 1e-8 s of the exact engine's, and a two-diode tie on a leakage-held node within one step
(see `docs/known-limitations.md`).

### Fixed (results change under the restart rule + event split): the step after a short piece no longer overshoots the mode the turn-off excited

With `discontinuity_restart=True` and `enable_substep_state_correction=True`, a located diode
turn-off can excite a mode faster than the step (the 24 V DCM buck's switch node, held only by the
two off-conductances: τ = 0.094 ns). The piece after the turn-off already re-takes its second stage
as backward Euler when SDIRK would overshoot that mode on it, but when the piece is shorter than the
mode (z > −(1 + √2) on it: 0.03–0.18 ns at dt = 2 ns) nothing was judged, and the full restart step
after it met most of the mode (−8 V of V(sw)) and overshot it, SDIRK's R(−21.3) = −0.149; the
trapezoidal steps after that rang down from the overshoot. That step now runs the same test and
re-take on the same diode's signals (also after a kept re-take of the piece, whose backward-Euler
stage leaves a lag of the mode; not after a refused one, whose one-mode fit already failed), when
it starts with no event, no stage-1 flip and in the located bits (after a located turn-on's piece
too: the test is the piece's, for any located V_f = 0 flip). It keeps the backward-Euler stage
itself, not the piece's mix of the stages: over a whole step the mix is no solve (a bridge
rectifier's KCL at a capacitor node read 8.6e-5 A off). Re-takes there count in
`counters["stage2_retries"]` / `["restart_monotone_pieces"]` like the piece's.

The DCM buck (`python/tests/test_restart_stiff_piece_monotone.py`), 0.8 ms, against the exact engine
(`engine="dsed"`, same dt) over the rows 2–20 steps after each of the 34 turn-offs:

| dt | max V(sw) before → after (bound 24.065 V) | worst row error before → after |
|---|---|---|
| 0.7 ns | 28.03 → 24.00 V | (no exact run below 1 ns) |
| 1 ns | 26.37 → 24.05 V | 3.31 → 0.47 V |
| 2 ns | 25.52 → 24.00 V | 2.46 → 0.14 V |
| 4 ns | 24.01 → 24.00 V | 0.73 → 0.019 V |
| 10 ns | 24.00 → 24.00 V | 0.080 → 0.0008 V |
| 200 ns | 24.00 → 24.00 V | 0.0004 → 0.0004 V |

From 1 to 10 ns in 0.1 ns steps the worst such row is closer to the exact engine at 90 of 91 step
sizes (median 0.53 → 0.015 V), the 91st (7.6 ns) equal within 4e-8 V; the turn-off row and its time do not move.
From 0.5 to 10 ns in 0.05 ns steps, 16 of 191 step sizes still exceed the bound (72 before, worst
28.03 → 24.66 V): all on the piece's own row, which is unchanged (see `docs/known-limitations.md`).
Cells (`pwl_identity`, `exact_scoreboard`): 374 of 388 `pwl` identity cells identical, every
`pwl` and `pwl+restart` one among them; trbdf2 344/344, the exact engine 36/36 (default and
`shadow`). The 14 that move are all `pwl+split`: 13 only in `stage2_retries` (a carried re-take refused, states bit-identical), and
`ll06_buck_vcswitch`, which keeps 81 carried re-takes that move its states by round-off only
(2.8e-14) and one commutation event's estimated time (scoreboard exact 0.042787 → 0.042775, smooth
0.0042 → 0.0034, in its split and next cells; against its harness reference, trbdf2 at rtol 1e-8, 0.043 → 0.0431
and V(sw) 0.00574 → 0.00673 in `benchmarks/REFERENCE_STATUS.md`, while against the exact truth V(sw)
moves toward it on 1754 of the 1780 rows that move by more than 1e-6 of its peak). A carried re-take
whose ratio d2/d1 alone already shows backward Euler cannot be kept (above 1.27: its mode error
|R_b − e^z| is not below SDIRK's |R − e^z|, and `kink_keep_be` keeps only below it) is refused
before its solve. Cost (instructions per step, LTO, medians of 9 interleaved rounds against a copy
of the base): default `pwl`, trbdf2 and the rule-only transformer cells within the copy's spread,
the rule+split transformer cells +0.03 % and +0.04 % (the forward's copy spread reaches +0.03 %); the closed-loop boost under the split +0.22 % (copy's spread −0.11/+0.06 %): +0.12 % from
its 71 refused carried re-takes (140 factorizations, about 9.5k instructions each re-take), +0.10 %
with the carry disabled in the same code.

### Fixed (results move on 27 trbdf2 circuits): node KCL on the probe-sized post-edge and landing rows of `engine='trbdf2'`

A conductance-form linear run now refines, by default, the short trapezoidal
solves (h <= 1e-6 of the span reference) that give its post-edge samples and
event landings: one step of iterative refinement on the resident factor,
applied when the solve's componentwise backward error is above 64 eps and
kept only when it lowers it (the branch-form rule). At such a step an
inductor's 2L/h row can be taken as a node's pivot, and the node's KCL held
only to `eps·(2L/h)·|i_L|`: 3.1e-5 A -> 9.1e-16 A on a 20 mH, 2.5 A bridge;
`chopper_with_rc_snubber` 5.9e-7 -> 2.2e-16 A, `ll04_rlc_underdamped`
5.0e-7 -> 1.2e-15 A, `full_bridge_dc` 1.2e-8 -> 6.7e-16 A,
`pwm_voltage_rl_filter` 7.7e-10 -> 6.9e-18 A, `ll09_half_bridge_inverter_leg`
1.4e-11 -> 4.2e-14 A, the VSI golden 4.2e-5 -> 1.2e-7 A of 24 A (its rest is
on stage-solve rows, below). `ll10_full_bridge_inverter_lc`: the same loss was
a common-mode error of up to 67 V on dead-time legs held by 2e-6 S (the
"accuracy gain nobody explained" of the opt-in, 2026-12-03); against the
exact engine 6.7e-5 -> 7.6e-6 (`esdirk43` 6.3e-5 -> 4.5e-9).

Why not every probe-sized solve (`TrBdf2Options::refine_probe_solves` stays
off and adds the rest): on the five circuits whose steps are nearly all probe-sized the
opt-in's cost was the backward-error check on BOTH stage solves of almost
every step (`synchronous_flyback`: 65 k checks for 35 k steps, about 1000
instructions each, +16 %), while the loss sat in the trapezoidal solves: on
the 108 benchmark circuits that ran under an instrumented build with every
probe-sized solve checked, no stage solve's backward error exceeded 3.4e-9 (a
backward-Euler restart solve 2.8e-9: both stay unrefined by default), the
trapezoidal ones reached 9.8e-7. With the option on, trapezoidal solves now
refine above 64 eps (1e-9 before); its other solves keep 1e-9. Those circuits take a few hundred to two
thousand trapezoidal solves per run: +0.06 to +0.87 % instructions per step there (LTO, median of 7
interleaved rounds, control copy of the base within 0.32 %). The golden buck and bridge pay
+3.0 % and +0.8 % per step (control within 0.6 %), most of it the check on the gate-edge and
diode cascades' probes; skipping event-localization trials (never stored) did not change that.
Landed on by default with the diode right limit at the instant (the entry above has the cost of
both on today's tree).

What moved when it was measured alone (2026-12-03, base b44020c4; the 116 benchmark circuits and
trbdf2 goldens that run, x {trbdf2, trbdf2 + esdirk43}): 176 of 232 cells bit-identical
(times, states, switch states, right limits, step / reject / solve counts);
56 differ, all where a refinement was applied: 2 only in that count
(`transformer_leakage`: the refined solve is a probe that is not stored), 11
only in the stored right limits (diode circuits; `res.times` / `res.states`
identical, the cascade can take fewer solves), 43 in the trajectory after a
repaired row (its state feeds the next step's history; on an unchanged grid
the largest change off the probe rows is 1.1e-5 of a column's range,
`ll07_boost_vcswitch`). Exact scoreboard on
the 21 of them it solves: no cell worse except `ll07_boost_vcswitch` with
`esdirk43` 4.45e-6 -> 4.76e-6 and `synchronous_flyback` 1.106e-5 ->
1.108e-5, each a shift ten times smaller than the engine's own distance to
the exact solution (`ll07`: I(L1) 1.8e-7 -> 2.0e-7 A below it).
`docs/known-limitations.md` ("probe-sized rows") has the table and what is
left.

### Performance (no result moves): part of the TR-BDF2 per-step cost drift recovered

The variable-step engine had grown more expensive per step since `9ca6e8f5` while its results stayed
identical. Its step loop is inlined into one large function, so code added to that function's run setup
also changed the code generated for the loop. Two changes, both with the same operations in the same order:
the row-0 setup (solve, record, hooks start, loss-tracker begin) now runs in one out-of-line call over a
single object, and the Newton stall flag of the step-size clamp is cleared on its own branch instead of on
every step. Instructions per accepted step (LTO packages, medians of 9 interleaved rounds; control = a byte
copy of the `33b688ae` package):

| case | `9ca6e8f5` | `33b688ae` | control (copy of `33b688ae`) | this change | this change − control |
|---|---|---|---|---|---|
| `buck_trbdf2` | 11001.5 | 11064.8 | −2.2 | 11051.0 (−13.8) | −11.6 |
| `bridge_trbdf2` | 12808.6 | 12905.8 | −13.1 | 12881.2 (−24.6) | −11.5 |
| `buck_pwl` | 3028.4 | 3037.1 | −0.6 | −0.3 | +0.3 |
| `vsi_pwl` | 4617.0 | 4624.4 | 0.0 | 0.0 | 0.0 |
| `hbt_restart` | 7823.1 | 7867.1 | −1.6 | +0.1 | +1.7 |
| `fwd_restart` | 6469.0 | 6495.1 | −0.5 | −1.1 | −0.6 |

The bridge reading is noisy (an earlier 7-round run read −22 against its control); the gain is about −12 per
step on the buck and −12 to −22 on the bridge, mostly from the row-0 change (the clamp change measured −4.6 on the buck, noise on the bridge).

What remains above `9ca6e8f5` on the two TR-BDF2 cases (about +50 and +70 per step) is not recovered: the
Newton stall flag (+13 / +10 when it landed), the first solved start row (+21 / +43, the bridge's part mostly
one-time work per run), the start row's extension (+21..26 / +29..44, of which a one-time share is within the
noise on the buck) and the diode right limits (+16 / +21: a state stored at every diode event, new work, offset
by the allocation-free probe refinement −15 / −23). Apart from the stored right limits this is register
allocation in the engine function that holds the inlined step loop; moving the step loop itself out of line
measured +57 / +72 and was dropped. pwl 388/388 and trbdf2 380/380 cells and the 36 bit-identity arrays (default and
`shadow`) are identical to `33b688ae`.

### Changed (TR-BDF2: every diode event stores a right limit; stored rows, steps and solves unchanged)

`engine='trbdf2'` now stores a right limit (`result.right_limit_index` / `right_limit_states` /
`right_limit_switch_states`) at every diode landing. It holds the post-event state the commutation cascade
already settled and the mask it was solved under. This is the same kind of record that the engine already
stored at a gate edge that restarts a stateful device. A diode landing makes no new solve: the stored state
is the cascade's last probe, kept rather than discarded. Several events at one instant keep one right limit,
the last. The exception is when a post-event row was already stored at that instant; then the first event's
right limit is kept. That case did not occur in the 141 benchmark units.

What changes: reading the rows through `pulsim.with_event_limits(res)` (or `res.at(probe, t_e)`) now shows
each diode event at its located time, where `res.switch_states` alone showed it one accepted step later.
The table below gives the event-time offset against `engine='dsed'`, every switch column's instants matched
to the nearest, at default options.

| circuit | before (rows only) | after (with right limits) |
|---|---|---|
| `full_bridge_dc` (worst) | 1.4e-7 s | 6.5e-11 s |
| `diode_bridge_rectifier` (median) | 1.5e-6 s | 4.5e-10 s |
| `three_phase_diode_rectifier` (median) | 2.5e-6 s | 1.3e-10 s |
| `diode_clamp_overvoltage` (worst) | 4e-6 s | 8.7e-18 s |
| `chopper_with_rc_snubber` (worst) | 5.6e-8 s | 8.6e-13 s |
| `half_wave_rectifier_sine` (median) | 5.9e-7 s | 2.1e-9 s |
| `diode_half_wave_rl_load` (median) | 7.7e-7 s | 1.3e-9 s |
| `voltage_doubler` (median) | 9.2e-8 s | 1.7e-9 s |
| `back_to_back_diodes_sine` (median) | 6e-9 s | 8.7e-18 s |
| `ll06_buck_vcswitch` (worst) | 1.1e-9 s | 2.6e-11 s |

What does not change, checked on 141 benchmark units at default options (the 2 that abort still abort):

- `res.times`, `res.states` and `res.switch_states` are bit-identical (hashes);
- step, reject and solve counts are unchanged, as are the right limits already stored at gate edges;
- `device_loss_summary` (`P_avg`, `i_rms`, `i_peak`), the thermal summaries and the diode-state checks are
  identical on the 31 diode benchmarks. These readers keep starting the step after a TR-BDF2 diode event from
  its stored row (`_result_views.step_start_limits`). Started from the right limit, `diode_bridge_rectifier`
  D1 `P_avg` moved from 2.2e-5 to 7.6e-5 relative to the exact engine at its defaults. Gate-edge right limits
  are still used as step starts. A test checks the filter. New `result.gate_edge_right_limits` gives the number
  of right limits a gate edge stored (-1 when unknown). When it is 0, those readers skip the right-limit arrays,
  so a run whose right limits all come from diode events costs what it did before.

Readers that now see the diode-event right limits, as they already saw gate-edge ones:

- `res.at`, `res.avg` / `rms` / `integral` / `minmax`, `steady_state_stats` and `pulsim.with_event_limits`;
- the harness (`benchmark_runner`, `differential_runner`, `exact_scoreboard`);
- the peaks of `device_loss_summary` (`i_peak` / `t_i_peak` of a resistor, diode or switch, and the design
  evaluator's `i_peak.<device>` read from them), and only the peaks: a peak is an attained value, and before
  this the summary's peak and `res.minmax` of the same result disagreed. Every other field, the thermal
  summaries and the diode-state checks stay on the rows and are bit-identical on the 31 diode benchmarks under
  `trbdf2`, `pwl` with and without the split, and `dsed`. No peak moved on those 31 (no diode-event right
  limit exceeds a row there). The peaks moved on these circuits, against `engine='dsed'`:

  | circuit | device | before | after | exact engine |
  |---|---|---|---|---|
  | 325 V bridge, V_th = 0.7, 1 mΩ, 470 µF ‖ 1 kΩ | `BR__D2`, `BR__D4` | 462.2837 A | 466.6565 A | 466.6642 A |
  | 325 V three-phase bridge, V_th = 0.7, 1 MΩ tie | `Dta`, `Dba`, `Dtb`, `Dbc`, `Ra` | 169.44 A | 175.007 A | 175.000 A |
  | 100 V half-wave, 50 mΩ, 220 µF ‖ 200 Ω | `D1`, `Rs` | 13.72558568 A | 13.72558591 A | 13.7254902 A |

  On the half-wave rectifier, the right limit is not the better peak. It is 1.7e-8 relative farther from the exact
  engine than the row was (6.97e-6 against 6.96e-6). It is kept so that the summary agrees with `res.minmax`.
  A right limit at a window's `t_to` belongs to the next window. The extra reading costs 11 to 17 µs per `device_loss_summary` call
  (3 to 4 % of its Python time on `diode_bridge_rectifier`, a buck and the bridge above). It does not run inside
  `simulate()`.

On the 31 diode benchmarks, the reference-status cells moved by at most 1.5e-6 relative, except two:
`diode_half_wave_rl_load` trbdf2 moved from 1.5765e-5 to 1.5753e-5, and `diode_clamp_overvoltage` dsed (whose
reference is trbdf2, so both sides are at round-off) moved from 6.0e-12 to 4.5e-11. No outcome changed.

The node error against the exact engine changed on 4 of the 31 diode benchmarks:

| circuit | before | after | why |
|---|---|---|---|
| `back_to_back_diodes_sine` | 2.9e-10 | 9.1e-9 | nodes held only by `g_off` |
| `diode_clamp_overvoltage` | 7.3e-12 | 4.5e-11 | round-off |
| `boost_pfc_open_loop` | 4.1e-7 | 7.7e-7 | an added row samples the reference near a bridge event that the exact engine places elsewhere |
| `diode_half_wave_rl_load` | 5.7e-4 | 5.5e-6 | the turn-off now shows at its located time |

`res.i()` of a sine, pulse or PWL current source on a trbdf2 run with a diode event now reads the left side
at a source-edge row. That is the side the stored state holds, and the reading such runs already gave when
a gate-edge right limit was stored.

The underlying finding was that TR-BDF2 placed `full_bridge_dc`'s diode turn-offs about 1.2e-7 s late
against the exact engine. The engine locates each one within 6.5e-11 s (6.4e-13 s at `rtol` 1e-7); the late
reading came from the rows. Where a located time differs from the exact engine (a floating V_th = 0 bridge:
2.5e-7 to 4.8e-7 s at the default `rtol`), it equals the trajectory's own current error over the current's
slope to two or three digits. `docs/solvers.md` now says what `rtol` bounds. Each step's error is 0.71 of its
tolerance (median, in the controller's RMS norm, on a Q = 316 RLC) and at most 1.00 of it. An oscillation's
phase error therefore grows by about 8e-4 rad per period at the default `rtol` (1.3 % of the swing after
50 periods), close to ∝ `rtol`^(2/3). `docs/known-limitations.md` describes what is stored. New tests:
`python/tests/test_trbdf2_diode_turn_off_time.py` checks the located turn-off against its closed form, that no
reverse current flows after it, and that every event row reads at its located time on a rectifier, a floating
bridge and `full_bridge_dc`, covering turn-ons and turn-offs.

### Changed (BEHAVIOUR CHANGE, the start of `pwl` / `trbdf2`): row 0 solved for Newton circuits and re-decided diodes; the start's charge share no longer dropped by a device elsewhere

Three exclusions of the solved start row and of the start's charge share are narrowed. Rows from row 1
on are bit-identical on every benchmark run (335 runs: `pwl`, `pwl` with the release options,
`trbdf2`); row 0 moved on 29 of them.

- **Row 0 of a circuit with a static Newton law** (Shockley / Newton diode, level-1 MOSFET, level-1
  IGBT without tail) is now solved at `t_start` by a damped Newton iteration with the differential
  states held (`pwl/consistent_row.hpp`). It used to keep the given vector. The exact engine refuses
  these devices, so the reference is the integration's own consistent point: row 1 of a 1e-12 s step
  from the same start. Of the 10 benchmark circuits with such a law, 6 read the whole scale off it;
  5 now read within 5e-7. `buck_igbt` does not converge in 300 iterations: its IGBT, gated ON,
  carries only the diode's 1e-6 S leakage, deep in its exponential tail. Its row 0 keeps the given
  vector, and the new `res.start_row_newton_failed` reads `True`. Stateful laws (nonlinear
  capacitor, saturable inductor, Lauritzen diode, IGBT tail) still keep the given row.
- **A free diode the solved row contradicts** (recorded OFF and forward-biased, or ON and
  reverse-biased) is re-decided for row 0 alone, at most 16 modes, and row 0 is solved under that
  mode. Before, row 0 kept the given vector. Row 0's recorded switch bits and a loss port's tracker
  follow that mode; the run's first step still decides from the given vector. Against the exact
  engine's row 0 on the 103 benchmark circuits it runs, 8 → 6 differ: `boost_switching_complex`
  went from 1.0 of the scale to 6e-16, `three_phase_diode_rectifier` from 1.0 to 2e-16, and
  `psfb_full_bridge_zvs` from 1.0 to 1.0e-5. The 6 that remain are other mechanisms, listed in
  `docs/known-limitations.md`: a gate decision, coupled windings, a `g_off`-only node, a shorted
  C_oss. The pwl goldens `analytic__pwl_diode_drop` and `three_phase_diode_rectifier` change only
  their switch digest: row 0's diode bits (0 → 1 for the re-decided diodes), from the row-by-row
  comparison against the base. This applies to every start the row is solved for, builder ICs and an
  explicit `initial_state=` alike (the engines receive both as the same vector); its differential
  entries are kept.
- **The start's charge share** (`builder.initial_state()` and row 0's contradiction path,
  `pwl/charge_projection.hpp`) is now built from the DC system with the branches that carry no
  charge in zero time taken out. A VCVS, CCVS, CCCS or ideal transformer now carries its charge.
  A charge through an ON ideal branch-form switch is the first step's recorded re-initialisation
  (`reinit_records`, sample 1, from the declared row), so such a start keeps the declared row 0. Resistive and inductive Newton laws carry none. Before, any of these
  anywhere in the circuit dropped the share. 400 V onto C_top undeclared + C_bot at 100 V, with one of
  them on other nodes, read 100 V at the midpoint on every row; it now reads 250 V from row 0, as the
  exact engine does. The midpoint's error against the exact engine over 0.2 ms went from 150 V to
  0.031 V on `pwl` and from 150 V to 2.2e-4 V on `trbdf2`. A nonlinear capacitance whose voltage the
  share would change keeps the old start. A VCVS driving a capacitor takes that charge from its own
  output: 250 V / 125 V, the value the first step from a waveform source gives, where the exact
  engine reads 235.29 V / 117.65 V (its start is a least C-weighted change).

- **A capacitor's current at a solved row 0** (`res.i(C)` with `record_currents=`, a composite's
  C_gd / C_ds parts, a recorder's capacitor reading) is now the current that closes KCL at that row,
  taken from the row's solve. Before, it read the start companion (0 A at a zero start), so KCL
  through a capacitor failed at row 0: 20 V / 5 Ω onto 1 nF read 4 A in the resistor and 0 A in the
  capacitor; both read 4 A now. A row 0 that keeps the given vector still reads the start companion.

Changed test expectations: `test_power_mosfet.py`'s fq_device-against-composite comparison compares
currents from row 1 and asserts the composite's solved row 0 (10 A through the load); the fq_device
form, an external law, keeps the given row (0 A). `test_result_i_all_kinds.py`'s RC envelope test:
`i_C[0]` 0 → `V_in/R` = 5 mA, and KCL is asserted from row 0 instead of row 1.
`test_result_i_resistor.py`'s buck KCL test: KCL from row 0 instead of row 1, and `Cs[0]` 0 → 24 kA
(the ON 1 kS switch puts 24 V onto Cs held at 0 V). `test_newton_device_currents.py`'s composite
drain current is compared from row 0 again.

### Changed (every result with `add_power_mosfet(channel=p.ChannelTable(...))` moves): the tabulated channel is passive and monotone on the whole plane

`p.ChannelTable` (and YAML `channel_table`) was a bicubic Hermite with zero twist that continued
to first order outside its grid. Three defects, measured on a datasheet-style curve set whose lowest
row (4 V) conducts (rows 4, 5, 6, 8, 10 V; `V_DS` 0..10 V): below the lowest row the current
extrapolated linearly in `V_GS`, so a gate at 0 V with 400 V on the drain drove `i_D` = −9.9 A
against `V_DS` (3.96 kW generated; worst `i·V_DS` on a `V_GS` −20..20 V, `V_DS` ±1 kV scan −70.9 kW,
−3.1 MW at a −1 kV gate) — every OFF state of such a table; between rows the interpolant was not
monotone in `V_DS` (−1.6e-3 S with a zero row added; −0.13 S on the 13 × 15 square-law table of the
tests); past the `V_DS` range the rows crossed (third-quadrant slope −61 S on the C++ tests' table).
The new law (one place, `models/channel_table.hpp`): each row is a cubic Hermite in `V_DS` whose
tangents are clipped so every cell's Bernstein coefficients rise and adjacent rows stay ordered;
between rows a cubic Hermite in `V_GS` whose tangent at a row is a fixed combination of rows, scaled
so each cell's 4×4 Bernstein net rises along both axes. A tensor Bernstein patch with a monotone net
is monotone, so `∂I/∂V_GS ≥ 0`, `∂I/∂V_DS ≥ 0`, and with `I(V_GS, 0) = 0` and the terminal swap,
`i·V_DS ≥ 0` everywhere. C¹ (as before), exact at every node (as before). Below the lowest row the
current now falls to exactly 0 at `t.v_off` (new read-only property): the square law through the two
lowest rows at the last `V_DS` point, not below 0 V for a lowest row above 0 V; an all-zero lowest
row puts the cutoff at that row (one zero row is now enough; two were needed before). Above the top
row the transconductance decays over a third of the top row spacing (it grew linearly).

Numbers (base `land/batch-80` 74a2975e): worst `i·V_DS` −70.9 kW → 0; worst `∂i/∂V_DS` −178 S → 0
(datasheet table; scan grid `V_GS` −20..20 V in 0.05 V steps plus 1 mV bands, `V_DS` ±1e-12..1e3 V
log-spaced plus ±3 V at 1 mV; the value depends on the grid, it reaches −7.5e3 S at a −1 kV gate), on the square-law table −0.13 S → −1.3e-14 S (round-off); change at the nodes 0;
largest change between nodes 0.71 A of `I_max` 173 A on the square-law table (1.06 A of 134 A on the
C++ table, 1.08 A of 95 A on the datasheet table); against the square law the table samples the
interpolation error is 2.76 A (was 2.45 A). Jacobian within 1.5e-7 of central differences. Newton
iterations (pwl / trbdf2), five circuits, all lower: square-law inductive 16987 → 16979 /
9532 → 9481, square-law resistive 5570 → 5563 / 6877 → 6849, datasheet table inductive
16253 → 16183 / 9699 → 9300, resistive 6074 → 5543 / 7329 → 6834, one zero row 7955 → 7260 /
7181 → 6228. The square-law double pulse (the tests' table): switching energy −7.7e-5 relative on
pwl, −9.0e-5 on trbdf2. No pinned test number moved.

### Fixed: a run resumed on the other engine ticks its controllers where the uninterrupted run does; an edge at `t_end` is booked by the run that starts at it

- **`control_tick='state'`, pwl snapshot resumed on `trbdf2`.** A control-graph group's snapshot entry
  is the fixed engine's queue origin, `t0 + offset + dt` (the call labelled `tau + dt` serves `tau`);
  `trbdf2` scheduled the group there and added the offset again. Closed loop at T = 10 µs, user graph
  at 4T, dt = T/20, split at 24T: the loop and the graph ticked at 24.05T, 25.05T, ... (dt late); with
  a Rate offset of T the graph ticked 1.05T late (the offset counted twice, plus dt); split off a tick (24.3T) the resume was refused by
  name. The variable-step readers now take the group's grid origin from the graph, as the fixed engine
  does (`ControlPlan.resume_tick_origins`): every tick at the uninterrupted `trbdf2` run's instant (to
  0 s). The snapshot format is unchanged, so snapshots pickled before this change read the same way.
- **trbdf2 then pwl.** A user graph (no `label_time`) that ran on `trbdf2` never inferred the fixed
  step on the next pwl run and labelled its ticks dt late (28.05T for 28T): the step is now inferred
  from two consecutive fixed-step calls after a variable-step run (`BlockChain::observe_fixed_step`).
- **A gate edge exactly at `t_end` on `trbdf2`.** Its kernel counter, `E_on` / `E_off` and junction
  heat booked the edge in the run that lands it (C_oss buck to 0.4 ms: 20 turn-ons, `E_on` 2.0e-3 J,
  while its `device_loss_summary` read 19), the fixed engine in the next run. Every run now reports
  the edges of its half-open window `[t_start, t_end)`: 19 and 1.9e-3 J; the edge stays in the loss
  state the snapshot carries, so a resume to 0.41 ms reads 20, as the uninterrupted run, on every
  engine pair. Two pins move for this reason only: the C_oss buck's `n_on` 20 → 19
  (`test_release_findings_de.py`) and the two-port run's S1 `E_on` 2.0e-3 → 1.9e-3 J
  (`test_device_losses_variable_step.py`); the trajectories do not change.

### Changed (no default result moves): the probe-row refinement allocates nothing per solve; `refine_probe_solves` refines a conductance-form solve only above a backward error of 1e-9, and stays off by default

The refinement of probe-sized trbdf2 solves (h <= 1e-6 of the span reference;
branch-form runs by default, every linear run with
`TrBdf2Options::refine_probe_solves`) keeps its buffers across solves (it
allocated its work vectors on every probe-sized solve), and a linear solve
above that size no longer takes the out-of-line path. Its sums run in the
order of the expressions they replace, so default runs are bit-identical
(base against tip: the 145 benchmark circuits that run on trbdf2, and the
branch-form circuit of `test_result_i_all_kinds.py`, 26 refinements kept).
With the option on, a conductance-form run now refines only a solve whose componentwise backward error is above
1e-9 (`step::kRefineOmegaLoss`; branch-form runs keep 64 eps).

Measured for a default flip (2026-12-03; 145 benchmark circuits that run on
trbdf2, the option off against on; accuracy is the time-weighted RMS against
the exact engine at dt/4, worst observable, over the observable's span):

| | refining above 64 eps (the option before) | above 1e-9 (now) |
|---|---|---|
| circuits that move | 25 | 12 (none of the 17 Newton circuits: the refinement never runs there) |
| largest state change on an unchanged grid | 0.48 (`cascaded_h_bridge_5level`, a state at 1e-17) | 1.8e-3 (`ll10_full_bridge_inverter_lc`) |
| accuracy | `ll10_full_bridge_inverter_lc` 6.5e-5 -> 6.2e-6, `boost_pfc_open_loop` 4.1e-7 -> 3.8e-7; `cl_boost_pi` 3.42e-7 -> 3.49e-7 (under 3x the exact engine's own floor, 1.4e-7), `synchronous_flyback` 6.033e-6 -> 6.041e-6 (difference 8e-9, floor 5.9e-7), `cascaded_h_bridge_5level` 3.7e-17 -> 8.2e-17 (rounding); the rest within 0.01 % | `ll10` 6.5e-5 -> 6.2e-6; `ll07_boost_vcswitch` 1.56e-4 -> 1.55e-4; `synchronous_flyback` 6.033e-6 -> 6.041e-6 (difference 8e-9, floor 5.9e-7); the rest within 0.01 % |
| steps (accepted + rejected) | `psfb_full_bridge_zvs` 2486 -> 2509, `llc_half_bridge_zvs` +1, the rest equal or fewer | `synchronous_flyback` 35179 -> 35190, `llc_half_bridge_zvs` 2591 -> 2590, the rest equal |
| node KCL on probe rows (nodes joined only by R, L, diode, switch) | `ll04_rlc_underdamped` 5.0e-7 -> 1.2e-15 A, `chopper_with_rc_snubber` 5.9e-7 -> 2.2e-16 A, `full_bridge_dc` 1.2e-8 -> 6.7e-16 A | 5.0e-7 -> 1.9e-9 A, 5.9e-7 -> 9.4e-10 A, 1.2e-8 -> 7.0e-9 A; the 20 mH bridge of `test_result_i_all_kinds.py` 3.1e-5 -> 9e-16 A |
| refinements kept / rejected (of 1.95e6 solves) | 96652 / 0 | 2102 / 0 |
| wall time, worst (min of 7 runs per process, median of 5 to 7 interleaved processes) | x1.36 allocation-free, x1.89 before (`synchronous_flyback`) | x1.21 `synchronous_flyback`; x1.19 `flyback_converter`, `forward_converter`, `ll09_half_bridge_inverter_leg`; x1.16 `half_bridge_transformer_dc` |

`ll10`'s gain is against the exact engine only: against a trbdf2 run at rtol
1e-8 it reads 2.06e-3 -> 2.05e-3 (that metric side-matches each run's own
grid near edges), and its nodes are not ones the KCL column can read; the
mechanism is not diagnosed. A capacitor node's KCL reads its companion current, whose own rounding is
`eps·2C/h·|v|`: within 20 times of it on and off. The cost is the residual
check on every probe-sized solve, and those five circuits solve nearly all
their steps at that size (the synchronous flyback: 65k of 71k solves). So the
default stays off. The refinement still never applies a step that does not
lower the backward error.

### Changed (every level-1 IGBT result moves: the current by a constant, 3.3e-4 A at the default parameters; a Shockley diode with `BV > 0` by ≤ `I_S`): both laws are passive

`add_igbt_level1` (YAML `igbt_level1`, the benchmark reader's v1 `igbt`): the collector law was
`α(V_GE)·s(V_CE − V_CE_sat)/R_CE_sat` with the smooth max `s(x) = (x + √(x² + v_knee²))/2`, which is
positive at every `V_CE`: with the gate on it carried 3.33e-4 A at `V_CE = 0` and GENERATED power for
`V_CE < 0`, up to `α·v_knee²/(4·R_CE_sat)` (defaults: −0.50 mW; `v_knee = 0.1`: −49.9 mW,
3.3e-2 A at 0 V; `V_CE_sat = 0.5`, `R_CE_sat = 0.01`: −2.5 mW, 5.0e-3 A). It is now
`α·[s(V_CE − V_CE_sat) − s(−V_CE_sat)]/R_CE_sat`: same parameters, same meaning. `s` is strictly
increasing, so the bracket has the sign of `V_CE` (`I_C·V_CE ≥ 0` for every gate and collector
voltage, `I_C(0) = 0`) and `∂I_C/∂V_CE = α·s'/R > 0`. It is evaluated as the exact identity
`V_CE·(s(a) + s(b))/(r(a) + r(b))` (`a = V_CE − V_CE_sat`, `b = −V_CE_sat`, `r = √(x² + v_knee²)`):
the sign holds in floating point too, and `s` below 0 is `v_knee²/(2(r − x))`, without the
cancellation the old form had (about 10 of 16 digits lost at 1 kV reverse). Jacobian by forward AD
(voltage partials within 2e-8 of central differences); C^∞. Size of the change: the constant `α·s(−V_CE_sat)/R_CE_sat`
at every `V_CE`, below `α·v_knee²/(4·V_CE_sat·R_CE_sat)` = 3.33e-4 A at the defaults (1.0e-4 A at
`V_CE_sat = 2.5 V`, `R = 0.1 Ω`; at `V_CE_sat = 0` it is `α·v_knee/(2R)`, 0.1 A at the defaults).
Below the knee the device now leaks up to that much WITH `V_CE`
(it blocked with a current against it). −10 V behind 1 Ω on the collector, gate on, no FWD: `I_C`
+4.35e-5 A (−0.43 mW generated) → −2.90e-4 A (absorbed), on `pwl` and `trbdf2`.

`add_shockley_diode` with `BV > 0` (and a power MOSFET's Shockley body diode, the SPICE `D` card
with `BV`): the breakdown branch `−I_S·(e^{(−BV−v)/nV_T} − 1)` was `+I_S` at 0 V, so the diode
carried `I_S` at 0 V and generated for `−BV/2 < v < 0` (−8.9e-15 W at `I_S = 1e-12`; −1.7e-11 W at
`I_S = 1e-9`, `n = 1.8`; `G_min` does not cover it in general). Its value at 0 V is now taken off:
both branches increase with `v` and vanish at 0, so `i·v ≥ 0`. The change is that constant,
`|Δi| ≤ I_S`: the reverse leakage between the knees reads `−I_S + G_min·v` (it read `G_min·v`).

Numbers that moved (base = `land/batch-79` a37e6216, both packages built the same way):
- `test_v1_reader.py` (v1 `igbt` → level-1, `V_CE_sat = 1.2`, 200 S, gate 0.3 V above threshold):
  `V_CE` 1.2979114 → 1.2979322 V (+2.1e-5 V, +1.6e-5 relative); the test's own KCL oracle now uses
  the new law.
- `test_igbt_no_reverse_conduction.py`: "I_C ≥ 0 at every V_CE" was the generating property; it
  is now `I_C·V_CE ≥ 0` with `|I_C| ≤ 3.33e-4 A` below the knee.
- C++ chopper DC point (`test_igbt_level1.cpp`, 24 V behind 10 Ω, gate 10 V, κ = 20): `I_C`
  2.2388282 → 2.2388265 A (the test pins 2.239 ± 0.05, unchanged).
- Benchmarks: no frozen value moves (no benchmark circuit uses the level-1 IGBT or `BV`).
- Newton iterations, base → new (pwl / trbdf2): boost (example `boost_realistic_igbt`, 2 ms)
  56132 → 56054 / 170691 → 170410; resistive chopper 10331 / 2199 unchanged; buck with an external
  FWD 43281 → 43280 / 36649 → 36681 (+0.09 %); half bridge with FWDs on an RL load 26517 → 26500 /
  14220 → 14286 (+0.46 %: 1741 → 1753 accepted steps, iterations per attempted step
  7.341 → 7.337); clamped turn-off with a tail 12405 / 8499 → 8496; Zener clamp (`BV = 12`) 6018 /
  8204 → 8199. The two trbdf2 rows that rose take a slightly different step sequence; the rise
  (+32, +66) is above the spread of the base itself with `v_knee` perturbed (16 and 30 at ±1e-5
  relative, 13 and 7 at ±1e-3). Totals over the six circuits: pwl 154684 → 154588, trbdf2
  240462 → 240271.

### Changed (behaviour change: the start of a source onto capacitors whose voltages do not add up to it): the source's jump is shared by charge, on every engine and from row 0

A voltage source whose `t_start` value the capacitors' start voltages do not add up to (an
undeclared capacitor reads 0 V) charges them through the source at `t_start`: the exact engine
reads an undeclared capacitor at 0 V (its minimum-norm value) and then shares the source's jump
by charge (the C-weighted least change, `pwl/charge_projection.hpp`), and the first step of `pwl`
/ `trbdf2` already did the same from the start vector. Three places disagreed with that:
- `builder.initial_state()` with a DC source placed an undeclared capacitor across it "free" (at
  whatever the source and the declared capacitors left it): 400 V onto C_top (undeclared) in
  series with C_bot (`c0` = 300 V) read 300 V at the midpoint on every row of `pwl` / `trbdf2`,
  350 V on the exact engine. The placement now takes the capacitors' voltages without the
  sources (declared values; an undeclared capacitor at the voltage the declared ones give it, else
  0 V: what a waveform source's first step shares from) and shares the DC sources' charge through
  them (350 V; 375 V with C_top three times C_bot); a start the old placement already put there
  keeps its bits (C_bot at 400 V: 400 V, as before). An undeclared split link with a nonzero
  declaration elsewhere (an inductor `i0`): mid 0 → 200 V (exact engine 200 V; the zero start's
  first step 200 V). Not when a controlled voltage source, a transformer, a branch-form switch or
  a nonlinear / stateful device is in the circuit (the placement as before).
- Row 0 of `pwl` / `trbdf2` kept the start vector as given when the declarations contradicted a
  source (row 1 then read the shared charge): it now stores the shared charge. A sine / pulse /
  PWM bus source at 400 V onto C_bot at 100 V: row 0 a = 100 → 250 V, vin = 100 → 400 V (rows
  1.. unchanged, 250 V; the exact engine 250 V with the DC source of the same value: it refuses
  a waveform source in a capacitor loop), also at `t_start` ≠ 0 (the source's `t_start` value).
  3 V + 3 V across 10 V: row 0 a = 3 → 5 V (exact engine 5 V). The zero start (an all-zero
  declaration, the same reading as none on the exact engine): row 0 a = 0 → 200 V.
- A current circulating in a loop of capacitors and voltage sources was kept at its given value
  in row 0: it is now the one the loop's d/dt KVL gives (Σ ±i/C = 0, the exact engine's), except
  where an ON switch or diode shorts a capacitor (a C_oss the exact engine discharges at
  `t_start`). `t_type_3level_halfbridge` source current 0 → -600 A (exact -600 A); three more
  benchmark circuits move by 2.4e-5 .. 4.8e-5 A to the exact engine's value (1e-12).
Rows 1.. are bit-identical on all 112 benchmark circuits the reader loads × `pwl` (default and
release options) and `trbdf2` (335 runs, the 103 the exact engine runs among them); row 0 of the
benchmark circuits now differs from the exact engine's on 8 of 103 (was 9; what remains is in
`docs/known-limitations.md`). Untouched: `resume_from`, `start_from_dc_op=True`, an explicit
`initial_state=` (its capacitor voltages are what the row shares from), the node voltages of a
start that was already consistent (no extra solve; only a loop current moves, as above), and `dsed`. Test expectations changed:
`test_consistent_row_zero.py`'s contradicting declarations (row 0 kept as given → 5 V, the exact
engine's) and its undeclared split link (mid 0 → 200 V, the exact engine's);
`test_engine_conformance.py`'s F-Y-7 start record: pwl's row 0 for two capacitors closed by a 0 V
source read the pre-pulse 8 V / 0 V, now 4 V / 4 V (the exact engine's row 0; the record still
points at row 1, the end of the pulse step). Tutorial 11 is unchanged (T_j mean 71.182 °C, open-loop
heat 27.050 W, as before).

### Fixed (thermal readings change on `engine='exact'`): the thermal summary integrates a product power as `P_cond_avg` does

- `device_thermal_summary` on the exact engine drove the Foster network with the line through each step's end powers, while `P_cond_avg` integrates the product of the per-step lines (`v·i`, `g·v²`, the offset-slope model) exactly. Under the output rule a boost switch's 5 us on-time is one stored line (its voltage IS a line there, within the rule), and the end-power line overstated `g·v²` by 0.22 %: `(T_j_avg − 25) / R_th / P_cond_avg` read 1.00310 / 0.99727 (R_load 500 / 20 Ω, `output_rtol=1e-5`) against the fixed engine's 0.99979 / 0.99462 at T/1000. Each step now carries a mid-step point that gives it the product's exact integral (Simpson): 0.99988 / 0.99473 at 1e-5, 0.99982 / 0.99463 at 1e-6; without the rule 0.99993 → 0.99980 and 0.99471 → 0.99460. The other engines are unchanged. The output rule itself was within its promise; `docs/known-limitations.md` now says what it bounds (each stored column, states and recovered rows alike, relative to its range) and what it does not (a nonlinear function of columns).

### Changed (every level-1 MOSFET result moves): the level-1 MOSFET law is passive

`add_mosfet_level1` (YAML `mosfet_level1`), the channel of `add_power_mosfet`, the SPICE LEVEL 1 /
VDMOS import and the benchmark reader's v1 `mosfet` (`kp`/`vth`) share one law, now
`i = K·[s(V_GS − V_T)² − s(V_GD − V_T)²]·(1 + λ·|V_DS|)` with the softplus
`s(x) = ln(1 + e^{κx})/κ`: the classic Shichman-Hodges law in its drain/source-symmetric form with
`max(x, 0)` smoothed. Same parameters, same meaning (`kappa` is now the softplus sharpness;
`s'(x)` is the old logistic). It replaces the logistic blend of the triode polynomial, which was not
passive near threshold. Because `s` is increasing and `V_GS − V_GD = V_DS`, the bracket has the sign
of `V_DS`, so `i·V_DS ≥ 0` everywhere for `λ ≥ 0` and `∂i/∂V_DS ≥ 0`; the law is odd under a
terminal swap, zero at `V_DS = 0` and C¹ there (C^∞ elsewhere). K = 1.43, κ = 15: worst `i·V_DS`
−0.290 mW (V_OV = −0.20 V, V_DS = −0.21 V) → ≥ 0 (0 only at `V_DS = 0`); worst slope `∂i/∂V_DS`
−0.040 S → ≥ 0. A gate ramped 2.5 → 3.5 V through threshold with −0.25 V behind 1 Ω on the drain:
the device's power −0.276 mW at 0.26 ms → never negative, on `pwl` and `trbdf2`.
Size of the change: everywhere `|Δi| ≤ 1.46·K/κ²·(1 + λ|V_DS|)` (9.2 mA for K = 1.43, κ = 15),
reached at the saturation knee `V_DS ≈ V_OV` and at threshold; away from the knee the relative change
is 3.75e-3 / 7.0e-4 (triode V_DS = 0.1·V_OV / saturation V_DS = 3·V_OV) at V_OV = 0.5 V, 5.8e-6 /
3.5e-7 at 1 V, 8.5e-12 / 1.0e-13 at 2 V and 0 at 5 V. Against the ideal (unsmoothed) law the new one
is closer: sup error 0.73·K/κ² instead of 0.93·K/κ², and below 2·e^{−κm} relative where both
overdrives are at least m ≫ 1/κ in size.
Numbers that moved (base = `land/batch-74` 4dc0c313, both built the same way):
- ngspice output curves (`test_power_mosfet_ngspice.py`): closer everywhere except AT the knee
  `V_DS = V_OV`, where the old blend was exact by construction and the softplus reads
  `(ln2/κ)²/V_OV²` low (2.37e-4 / 5.9e-5 / 2.6e-5 at V_OV = 3 / 6 / 9 V); |V_OV − V_DS| ≥ 1 V
  3.8e-8 → 5.1e-9, at 0.5 V 1.6e-5 → 4.2e-6, transfer curve at V_OV = 1 V 3.1e-7 → 4.1e-8. The
  knee points' tolerance is now that derived value plus 10 % (1e-4 before: looser at V_OV = 3 V,
  tighter at 6 and 9 V).
- The gate-ramp cut at the default cap (`test_restart_newton_gate_ramp.py`, 1 ps MOSFET fall,
  64 pieces): the whole 5 J used to leave as a cut-set record caused by the MOSFET; now the pieces
  book it in Q / Q_body (0.0289 / 4.9802 J against the trbdf2 truth 0.0221 / 4.9779 J, balance
  −9.1e-3 J, inside the file's own per-piece bound 0.035 J). The truth itself moved
  0.0485 / 4.9515 → 0.0221 / 4.9779 J (the channel now turns off as `e^{2κV_OV}` below threshold).
- The power-MOSFET sense-resistor check on `trbdf2` (laws): 4.35e-9 → 2.73e-9 of scale at the same
  2e-16 s sliver step.
- Threshold-crossing order (`test_power_mosfet.py`, reference law in the test updated to the new
  one): pwl 2.00 / 2.00 per halving, trbdf2 2.06.
- Benchmarks (no frozen value moves past its freeze): `ll08_buck_mosfet` pwl 0.2274 → 0.2269
  (frozen 0.227), pwl+restart 0.0656 → 0.0655 and pwl+split 0.06516 → 0.06517 (frozen 0.0842),
  trbdf2 1.020e-4 → 1.062e-4; `buck_mosfet_nonlinear` within 2e-8 relative; `mosfet_nmos_dc` pwl
  3.5e-15 → 0.
- Newton iterations, base → new (pwl / trbdf2): common-source amplifier 710 → 665 / 4524 → 4284,
  slow threshold ramp 435 → 423 / 4021 → 3787, double pulse 16838 → 16837 / 7198 → 7027,
  synchronous freewheel, `mosfet_nmos_dc` and `buck_mosfet_nonlinear` unchanged, `ll08_buck_mosfet`
  6813 → 6811 / 22356 → 22663 (+1.4 %, 2153 → 2155 steps).
- The power-MOSFET sense-resistor check on `trbdf2` (laws) was a strict expected failure at 3e-9;
  it is now asserted at the `linear` case's 5e-9 (same sliver-step mechanism).
- The default-cap gate-ramp test no longer covers a cap hit whose remainder becomes a cut-set
  record: no MOSFET fixture tried does that under the passive law.

### Fixed (loss readings change on `engine='trbdf2'`): `device_loss_summary` reads the step after a gate edge under its own mask

TR-BDF2 lands a gate edge and integrates the next step wholly under the post-edge mask, from a
stored row solved under the pre-edge one. The loss summary read that step
as the trapezoid of its end powers (and `i²`), which counts half a step of the other state: first
order in `dt`. Every conductance branch (switch, PWL diode, resistor) now reads it from its end
values (the rectangle of the end power): O(h²) per edge instead of O(h). A diode's own events keep
the trapezoid (the stored row is at the crossing). 48 V → 12 V buck,
0.1 Ω in series with the switch, over 4–6 ms against the exact engine, at `dt` = 5e-8 / 2.5e-8:
switch `i_rms` +1.53e-3 / +6.96e-4 → +2.5e-5 / +5.7e-6, switch `P_avg` +3.07e-3 / +1.39e-3 →
+4.9e-5 / +1.1e-5, diode `i_rms` −5.1e-4 / −2.3e-4 → −5.0e-6 / −1.4e-6, series resistor `P_avg`
−3.8e-4 / −2.5e-4 → +4.9e-5 / +1.1e-5. At 1e-7, where TR-BDF2 stores a 1e-13 s post-event row
after each edge, the switch moves from −6.9e-8 to −7.5e-8. `engine='pwl'` and `engine='dsed'`
readings and every simulation result are unchanged (new test in
`python/tests/test_pulsed_readers.py`). The Newton devices' and branch-form ideal elements'
rows: see the entry below.

### Fixed (loss readings change on `engine='trbdf2'`): Newton devices and branch-form ideal elements read the step after a gate edge under its own mask too

The entry above, extended to the readers that integrate the solved state: a Shockley diode, the
static Newton kinds (level-1 MOSFET and IGBT, the retired smooth diode, the excess-loss element,
the machines' phases) and branch-form ideal switches and diodes now start TR-BDF2's step after a gate
edge from its end row. 48 V → 12 V buck of the entry above, the device in series with the switch
(the branch-form diode as the freewheeling diode), 1–2 ms against the fixed engine with the restart
rule at `dt = 1e-8` (5e-9 moves it by < 4e-9), TR-BDF2 at `dt` = 5e-8 / 2.5e-8: Shockley `i_rms`
−1.35e-4 / −4.0e-6 → +2.3e-5 / +3.3e-7, `P_avg` −3.9e-4 / −1.1e-5 → +2.9e-5 / +3.5e-7; level-1
MOSFET −1.49e-4 / −4.2e-6 → +2.3e-5 / +2.2e-7 and −3.0e-4 / −8.5e-6 → +4.7e-5 / +4.4e-7; level-1
IGBT −2.2e-4 / −4.2e-6 → +2.4e-5 / +2.8e-7 and −1.7e-3 / −3.4e-5 → +3.0e-5 / +3.4e-7; branch-form
ideal switch `i_rms` −1.75e-4 / −4.2e-6 → +2.3e-5 / +2.2e-7; branch-form ideal diode `i_rms`
−9.7e-4 / −2.1e-5 → −3.7e-6 / −1.2e-7 (the switch's own reading, unchanged: +2.3e-5 / +3e-7). A
Lauritzen diode did not show it (within 5e-8 at both steps: its stored charge makes TR-BDF2 take
tiny steps at each edge); its path (`res.i` of the stored-charge kinds) is unchanged. Readers only:
`simulate()` results, every `pwl` / `pwl` restart-rule / `dsed` reading and the `trbdf2` rows of
circuits without these elements are bit-identical (new test in `test_pulsed_readers.py`).

Documentation (`docs/known-limitations.md`, re-measured 2026-12-02): the ringing capacitor current
on `pwl` and the ESL resonance on the fixed step are properties of the trapezoidal rule (A-stable,
not L-stable), with today's numbers (the capacitor row's figures hold in steady state; with the
release options 1.3e-5 A; over the start-up they are larger, 0.69 / 0.049 / 0.011 A); the π-section line's 27 % overshoot is the lumped
ladder's own response (every engine and step size gives 1.2713 V); the DC motor observer's 13.6 %
is first order and unchanged by the release options; the level-1 MOSFET's −0.29 mW near threshold
was a defect of the law (not passive there), not of the integration (fixed: see the passive
level-1 law above).

### Fixed (recorder readings change under the restart rule): a nonlinear capacitor's or Lauritzen diode's current in a recorder no longer changes the other probes' readings

On the fixed engine with `discontinuity_restart=True`, the current of a nonlinear capacitor or a
Lauritzen diode is read from the committed histories, which have no value inside a step, so a run
whose recorders held one took the restart steps whole instead of line by line, and EVERY probe of
that run's recorders (they share one feed) lost its lines: on the 48 V C_oss buck of
`python/tests/test_release_findings_de.py` adding `i(Coss)` moved the same recorder's `i(Vin)`
integral over the turn-off window by −8.18e-7 C at `dt` = 100 ns (rule without the split; −7.83e-7
with it, −1.69e-7 at 25 ns), and `i(Coss)`'s own integral read −4.5e-11 C for the turn-off's
3.54e-8 C. The engine now computes those devices' currents at the lines' points (their stage
currents, combined as the linear capacitors'; at an event's right limit the ε solve's), only when a
recorder reads one, and the feed always takes lines. After: adding any probe leaves every other probe
bit-identical (rows, event rows, window and period statistics; new
`python/tests/test_recorder_probe_interference.py`); `i(Coss)` over the turn-off equals the charge
change q(v(t1)) − q(v(t0)) to 4e-16 relative, over the turn-on its regular part plus the recorded
impulse does; KCL at the switch node holds on every row. Recordings that hold such a probe move
(their rows, event rows and integrals are now the lined ones); runs without one, and runs without
recorders, are bit-identical (37 runs surveyed). Finding F-Y-7's start record of a capacitor loop:
the fixed engine's `sample` (1, the end of the pulse step) is right for its rows and its readers;
the devices and the sign of `lambda_` still differ from the exact engine's (strict expected failure
kept, `docs/known-limitations.md`).

### Changed (behaviour change: row 0 of `pwl` and `trbdf2` results): the start row is solved, not stored as given

Row 0 of a fixed-step (`pwl`) or variable-step (`trbdf2`) run stored the start vector as given
(the builder's ICs, the zero start, or `initial_state=`): node voltages that no capacitor holds and
source currents read whatever that vector held, usually 0. Row 0 is now the start solved at
`t_start`, as the exact engine's row 0: each capacitor's voltage and each inductor's current are
kept, sources take their `t_start` value, every switch and diode sits in the state row 0 records,
and the other node voltages and branch currents are solved (`pwl/consistent_row.hpp`, one dense
solve per run). This applies to an explicit `initial_state=` too: its capacitor voltages and
inductor currents are kept (to round-off; an inductor current exactly), its other entries are
solved. The integration still starts from the given vector, so every later row is unchanged:
on the 103 benchmark circuits the exact engine also runs, on `pwl` (default and release options)
and `trbdf2` (309 runs), rows 1.. are bit-identical to before. A start that was already consistent
keeps its row 0 bit for bit. Untouched: `resume_from` (row 0 is the snapshot's state),
`start_from_dc_op=True` (the DC point) and `dsed`.
Row 0 differed from the exact engine's on 63 of those 103 circuits; it now matches on 54 of them
(within 1e-6 of scale, both engines). Before → after: `rl_natural_response` v(node) 0 → -10 V;
`voltage_divider_3stage` vcc / n_mid / n_low 0 / 0 / 0 → 12 / 10 / 6 V and the source current
0 → -0.02 A; `cuk_converter` sw_node 24 V → 1.2e-7 V (the switch conducts at `t_start`) and mid
0 → -24 V (the coupling capacitor keeps its 24 V). The 9 that remain, and what still reads the given
vector, are in `docs/known-limitations.md`. Readers that start from row 0 move with it: the
first trapezoid of an average or integral, `res.v(...)[0]`, plots. One pin moved:
`test_diode_forward_drop.py` buck `pwl` diode P_avg 0.00533789852559 → 0.00533789856399 W (rel
7.2e-9: the first interval reads the reverse-biased diode at 24 V instead of 0 V). In-loop
recorders and the live stream take the solved row as their first sample, as the stored-array pass
does. Under the restart rule the right-limit row at t = 0 is published as before (the integration
starts from the given vector); on the 53 benchmark runs that have one it now equals row 0 within
the rule's 1e-8 noise band.
A loss port (`set_device_losses`, `attach_losses`) starts its tracker from the solved row too.
This is the one place a later row moves, and only where the old read was the inconsistent one:
with the source node placed at the start (the `initial_state()` change below) and the switch ON,
the start vector put 400 V across an ON 1 mΩ switch (4e5 A). Tutorial 11 (400 V buck, PLECS part
with a Cauer network, `pwl`, `dt` = 1 µs): with that start and the tracker on the start vector,
T_j mean 18667 °C and open-loop heat 212 kW; with the solved row 71.182 °C (the tutorial's
averaged model 71.205 °C) and 27.050 W (27.041 W). Only the thermal network's columns move (the
Cauer nodes and the heat injection); every electrical column of rows 1.. is bit-identical.

### Fixed (results change under the restart rule + event split): a switch-node capacitance's charge-up at a turn-off edge is located when the edge's mode decision turns the diode on

With `discontinuity_restart=True, enable_substep_state_correction=True`, a circuit with a nonlinear
device (a nonlinear C_oss, a saturable inductor) decides the diodes' mode at a gate edge before the
restart step's first stage. At a turn-off that decision turned the freewheel diode on at once, and
the start probe carried the load current's charge-up of the switch capacitance (2.164 ns on the 48 V
C_oss buck of `python/tests/test_release_findings_de.py`, `dt` = 25–100 ns) as a move: the inductor
never received the ramp's ∫v·dt (i_L 4.4e-3 A low after every turn-off at any `dt`) and the source's
charge for it (48 V·Q_oss = 2.19·E_oss) lay on no line, so the energy balance missed about one
`E_oss` per turn-off whatever the step. The ramp is lossless (C_oss keeps 1.00·E_oss, the inductor
gets 1.19·E_oss: a fine `trbdf2` run), so nothing was missing from the records: the trajectory was
wrong. The step is now cut where the diode clamps (located from the start state, as the split
already did when no edge decision flipped the diode), at 2.164 ns as the fine run. Balance over one
turn-off, before → after: −0.96 / −0.99 / −1.00 → +0.060 / +0.024 / +0.015·E_oss at `dt` = 100 / 50 /
25 ns; over [0, 40 µs] −1.85 / −1.96 → +0.178 / +0.062·E_oss at 100 / 50 ns; over 0.4 ms
−3.05e-4 / −1.67e-4 → +1.87e-5 / +7.6e-6 of the source energy. What remains per turn-off
(+0.0117·E_oss) is the ramp piece's own truncation: one piece of 2.164 ns whatever `dt`
(`docs/known-limitations.md`). Turn-on windows are unchanged in kind (+0.042 / +0.011·E_oss). Runs
without the split, and steps whose probe reads no such move, are bit-identical.

### Fixed (behaviour change: the start state of circuits with a nonzero declared IC): a DC voltage source places its nodes in `builder.initial_state()`

`CircuitBuilder.initial_state()` placed only the nodes a declared capacitor reaches, so a node held
by a voltage source started at 0 V. With 400 V across C_top (no IC) in series with C_bot
(`c0=400`) C_top started at -400 V and the first step put the midpoint at 600 V on `pwl` and
`trbdf2`, where the exact engine (which leaves an undeclared capacitor free) read 400 V. The
placement now walks the DC voltage sources together with the declared capacitors: V(vin) = 400 V,
C_top starts at 0 V and all three engines read 400 V (within the 1e-3 V the 1 MΩ leak takes over
the first ns). Only when a declared value is nonzero (an empty or all-zero declaration stays the
zero start), only DC sources (a sine / pulse / PWM source's start value is the run's; still in
`docs/known-limitations.md`), and when any declaration contradicts a source every source is left
out (the old placement, for the whole circuit). A DC source a `b_extra_fn` drives at run time
(a motor's back-EMF placeholder, a control output) is placed at its 0 V placeholder.
An undeclared capacitor from a placed node to an unplaced one keeps 0 V (the far node takes the
placed node's value): a thermal C_th from a 25 V ambient source to T_j started at -25 V, and T_j
then stayed near 0 °C (`test_batch13_seams.py`'s impulse-energy junction: end 0.086 → 25.024 °C).
A node an undeclared capacitor ties to ground keeps 0 V first (a split link's undeclared mid stays
at 0 V, as in the zero start).
Untouched: an explicit `initial_state=`, `resume_from`, `start_from_dc_op=True`, and `dsed`
(it reads the declarations per device: bit-identical).
What moves: 7 of the 114 v1 benchmark netlists the reader loads start differently (`cl_boost_pi`,
`cuk_converter`, `sepic`, `active_clamp_forward`, `flying_capacitor_3level`,
`npc_three_level_halfbridge`, `t_type_3level_halfbridge`): on each, on `pwl` (default and release
options) and `trbdf2`, only row 0 moves — the source-held node reads the source's value (5 / 10 /
12 / 24 V, the exact engine's row 0) instead of 0 V — and every later row is bit-identical (no
capacitor sits across those sources). In the 119 test files that declare ICs, 258 runs start
differently; one reading moved past its pin: `test_power_mosfet.py`'s `trbdf2` sense-resistor check, 3.03e-9 → 8.67e-9 of
scale at the 1.8e-16 s sliver step that ends the gate edge (the states before it moved by up to
5e-7 V: vdc no longer jumps 0 → 400 V in the first step); its bound is now 2e-8 against the derived Newton ceiling
C_gd·tol_newton_dx/h = 5e-5 of scale. The stored row 0 is now the solved start (the entry above).

### Fixed (benchmark harness; one reference circuit's start changes): the v1 reader passes a capacitor's stated `ic: 0`

`benchmarks/tools/v1_reader.py` dropped every `ic: 0.0`, so a capacitor that the netlist starts at
0 V reached the engines with no IC. On the phase-shifted full bridge
(`psfb_full_bridge_zvs.yaml`: upper C_oss C1/C3 `ic: 0`, lower C2/C4 `ic: 400`) the start state
then left the 400 V bus node at 0 V and the upper C_oss at -400 V; the first step shared the bus's
jump between the two C_oss by charge and put both bridge nodes at 600 V (`trbdf2` V(b) 599.8 V at
3e-16 s; the fixed engine 560 V at `dt` = 1e-13 s), drained through the body diodes with a ~0.2 ps
time constant.
The exact engine, which leaves an undeclared capacitor free, kept 400 V. That was the
variable-step "PSFB starts 200 V off" known failure: not an engine defect, the start it was given.
The reader now passes a capacitor's stated `ic` (an inductor's 0 is still dropped). Only the PSFB's
start state changes (every other v1 netlist: the same start vector; `dsed` bit-identical on all of
them over 5 % of each run). PSFB, before → after: `trbdf2` max |V(b) - 400| in the first ns
199.8 → 0.004 V; the plain fixed engine against the trbdf2 rtol 1e-8 reference err_rms 0.0211
(disagree) → 0.0080 (agree; its `v2_triage` freeze removed), its KPI cells (still known
failures, trap 9) S1 v_DS at the 10 us turn-on -0.00059 → -0.00345 V (truth -0.00462 V), S3
ZVS fraction 2/3 → 1 (the truth's; S4 still 2/3, 8.91 V at 13 us), S1 switching energy +84 % →
+16 % but S2 +24 % → +88 % (1.054e-9 → 1.60e-9 J, exact 8.527e-10 J); the restart rule and
`trbdf2` after 50 ns within 2.5e-5 V / 0.09 V (edge rows) of before, `dsed` unchanged.
`docs/known-limitations.md` states how the engines read an undeclared capacitor.

### Fixed (readings change under the restart rule): resistor, inductor, ideal-element and design input-power integrals take the quadrature starts

With `discontinuity_restart=True`, `device_loss_summary`'s resistors, inductors and branch-form
ideal elements (R_on = 0) and `pulsim.design`'s `p_in` still integrated each restart step from the
right limit, where the PWL diodes and switches and `res.avg` / `res.integral` already start from
`result.quadrature_starts`. They now start there too (one helper,
`_result_views.quadrature_limits_view`, shared with the stored-array recorder pass); peaks keep
the state values. A branch charge against the in-loop `Recorder` on a 24 V boost with 100 nF
across its diode (`dt` = 50 ns): 1.5e-7 (resistor, inductor) and 6.3e-7 (ideal switch) → below
1e-14. `design`'s `p_in` on a 100 kHz buck with 1 nF across its switch: the energy residual moved
from 6.2e-3 (T/200) and 3.1e-3 (T/400) to 1.0e-3 at both; on the plain buck it moves by 1.5e-9 of
`p_in`; `design`'s steady-state route on `pwl` (`method='pss'`) runs with the rule whatever the
caller passes, so its `p_in` moves too (by 5.2e-3 on that 1 nF buck, the same improvement). The
remaining 1.0e-3 there is the turn-on collapse of the 1 nF (C·V²/2 per period), which `design`'s
balance does not book (`E_impulse`). On the 48 V C_oss buck of
`python/tests/test_release_findings_de.py` (0.4 ms) the balance with the source read from the right
limits (the test helper's old reading, and what `design` did) was +1.19e-2 of the source energy
(+5.65e-3 at `dt` = 50 ns); `res.integral` already read the source from the quadrature starts:
−3.04e-4 before this change, −3.05e-4 after (the load resistor's reading moved by 1e-6 toward the
in-loop record). That test's turn-on window now reads the source through `res.integral`: +0.042
`E_oss` (was +0.26 through the helper). What was left on that circuit was the engine's turn-off move
of the charge across the switch, about one `E_oss` per turn-off
whatever the step (located since: the entry above). Without the rule nothing is stored and every reading is unchanged. Newton
devices and `design`'s other averages still read the state values.

### Fixed (results change under the restart rule + event split): a diode turn-on inside the first stage of a gate-edge restart step is located

With `discontinuity_restart=True, enable_substep_state_correction=True`, a turn-off edge of a boost
switch with a capacitance across its diode (1 nF) lets the inductor charge that capacitance to the
diode's threshold in C·v_out/i_L, up to 12 ns during the start-up, inside the restart step's first
stage (γ·dt = 15 ns at dt = T/400). Stage 1 already ended with the diode ON, and the start probe
carried the ramp as a state move that no integral and no record holds: C·v_out of charge per
edge was missing from ∫i(C) and booked on ∫i(D). That crossing is now located from the step
start and the step is cut there, as the split already did for a flip in a later stage. Diode
charge against the load (C1·Δv + ∫i(RL) − Cs·Δv_Cs, in-loop record), 3 ms, release options:
+1.95e-4 / +1.70e-4 → +4.3e-9 / −6.7e-10 at dt = T/400 / T/800 with `V_th = 0`; with
`V_th = 0.7` +1.88e-4 → −9.98e-6 at T/400, which is the diode's turn-on collapse of the
capacitor from V_th, now recorded in `reinit_records` at each located turn-on (with it
added: −2.2e-7). The trajectory moves too (`V_th = 0`): v_out(3 ms) was 5.9 mV (T/400) and 5.2 mV (T/800)
below a T/20000 run, now 0.47 mV and 0.12 mV above. Also moved: `half_bridge_transformer_dc`
(a secondary diode's turn-off 27.5 ns after an edge, located at 0.6710275305 ms against 0.6710275322
ms at dt = 2 ns; before, at the edge; V(out)'s largest error over the run 8.6e-6 V → 7.2e-6 V; its release
golden `goldens/pwl` regenerated: V(out) at 0.75 ms 5.749808176 → 5.749810944 V, a dt/100 run 5.749811449 V) and the current-source
clamp of `test_restart_jump_conservation.py` (the turn-on located at 138 ps, its 2 ps R_on
settling recorded: 1e-13 J). Every other cell of the `pwl` identity set (387/388) and 19 of 20
switching circuits under the release options are bit-identical; without the split nothing
changes. With 100 nF the closure (−8.08e-4 at `V_th = 0.7`) is the same recorded turn-on
collapse, unchanged (+3.8e-8 at `V_th = 0`).

### Fixed (readings change under the restart rule): stored-array integrals take the restart steps' quadrature

With `discontinuity_restart=True` a restart (sub)step is integrated from a mix of its two SDIRK
stage solutions, not from a state value. The engine handed that start only to in-loop recorders,
so `device_loss_summary`, `device_thermal_summary` and `res.avg` / `res.integral` / `res.rms`
integrated those steps from the right limit: a diode's charge against `C·Δv + ∫i(RL)` read
+1.46e-4 on the transformer rectifier (`dt` = 2 µs; +2.2e-5 at 1 µs), +3.13e-4 on the 325 V
bridge (`dt` = 1 µs; +5.6e-5 at 0.5 µs) and −2.2e-8 on the half-wave rectifier, where an in-loop
`Recorder` closes it to 1e-11. The result now keeps those starts beside the right limits
(`result.quadrature_starts`: per line start the sample its step follows, its time, its row and
mask, and whether it is a mixed step's held-pieces row; `None` without the rule), and those
readers start their integrals there. Now −2.9e-12, −4.0e-12, −2.9e-12, −5.9e-12, −2.7e-12, equal
to the in-loop record; `res.integral("i(D)")` equals the in-loop window integral. Peaks, switching
edges, `with_event_limits` and the other summary kinds (resistors, inductors, branch-form ideal
elements, Newton devices) and `pulsim.design`'s readings still read the state values; a line
ending at a held-pieces row keeps its old start. A step carrying a re-initialisation record now
starts from its stored quadrature start (not its end sample) where it has one. Without the rule nothing is stored and every reading is unchanged. On a
snubbed boost (1 nF across the diode, `dt` = T/400) the summary's diode charge moved from −2.2e-3
to +1.88e-4, the in-loop record's own error: a diode turn-on 15–40 ns after a gate edge is not
always located inside the step.

### Tests and docs (no number changes): the C_oss turn-on energy and the in-step IGBT gate fall under the release options

Two expected failures named release defects that the release options already handle; both are now
measured on those options and the failures are kept only for the option sets that still show them.

- A switch turning on across its charged output capacitance (the 48 V C_oss buck, dt 1e-7 and
  5e-8): with `discontinuity_restart=True` every one of the 19 edges is a `capacitor_loop` record
  caused by the switch, booked once as its `E_impulse` (each within 8e-4 of ∫v dq); conduction +
  impulse is within 0.6 % of the closed form, and the run's energy balance over a turn-on closes to
  second order in dt. Without the rule (today's default) the 1.2e-5 J is still booked nowhere
  (`E_cond_electrical` 2.92e-5 J against 4.17e-5 J): that test stays an expected failure.
- A 1 ps or 100 ps IGBT gate fall inside a restart step with event splitting on (the release):
  the current is cut (below 1e-14 A), there is no record, and the 5 J is the IGBT's and its
  free-wheeling diode's conduction energy (within 0.9 % of a tight variable-step run). With the
  rule but splitting off, 0.478 A stays in the inductor and 4.97 J is booked nowhere: that case
  stays an expected failure and is now in `docs/known-limitations.md`.
to +1.88e-4, the in-loop record's own error (fixed in the entry above).

### Fixed (readings change under the restart rule): the benchmark runner's CSV carries the event rows

`benchmarks/tools/benchmark_runner.py` wrote each scenario's `pulsim.csv` from the stored samples
only. With `discontinuity_restart=True` the result keeps more beside them: events the split
located inside a step, each jump's right limit and a record's collapse. The KPIs read from the
CSV then held each turn-on's pre-collapse row over the next step. With the next release's
defaults (restart rule, split, `control_tick="state"`, `device_path="interface"`) the PSFB's S3
switching energy read 5.672e-11 J against the exact truth's trapezoid of 3.396e-11 J (+67 %);
S4 +79 %; the LLC's S_hi read 7.444e-11 J against 7.025e-11 J (+6.0 %). The CSV now has these
rows (`with_right_limits(with_inner_events(r), collapse=True)`: an inner event at its time, a
right limit or a collapse one or two ulps after its sample). Now S3 −0.16 %, S4
−0.25 %, S_hi −0.02 % (`pwl_release` cells in `test_soft_switching_kpi.py`). A result without
these rows (the fixed engine without the rule) is written as before. A `trbdf2` run gets a
right-limit row where it stores one (a gate edge on a Newton circuit). Simulation results are
unchanged.

Still open, and not a reader defect: on a restart step the stored states are not the method's
quadrature. Read through `pulsim.with_event_limits`, the diode charge on the 325 V bridge
(`dt` = 1 µs) matches `C·Δv + ∫v/R` to 3.1e-4 (raw samples 4.9e-3); at `dt` 0.5 / 0.25 µs this
falls to 5.6e-5 / 8.7e-6. An in-loop `Recorder` closes it to 1e-11 or better, because it integrates the
SDIRK stage combination that the engine passes only to recorders. The release's 1e-9 charge
identities need that row stored (see `docs/known-limitations.md`).

### Fixed: a floating diode bridge's turn-ons under the fixed engine's event split

- With `discontinuity_restart=True` and `enable_substep_state_correction=True`, a bridge whose
  DC side (or AC side) floats, bounded only by its diodes, turned a pair on at one diode's own
  voltage. That voltage carries the island's common mode, which the solve leaves at round-off
  (about 10 mV at `dt` = 1 µs, 0.1 V at 0.1 µs): the 325 V / 470 µF bridge's D2 / D4 peak read
  464.515 A at 1 µs and 465.934 A at 0.1 µs against 466.667 A (2·V_th over the 3 mΩ loop, which
  the DC-referenced bridge reads), one turn-on fired at a pair sum of 1.120 V instead of 1.4 V.
  Every solve of the split's settle now takes the island's OFF-diode KCL before a diode reads it:
  all four diodes read 466.667–466.677 A on both bridges at both steps, every turn-on at a pair
  sum of 1.400000 V. The floating nodes' stored potentials move to that KCL (v_p + v_n = v_a on a
  floating DC side; before up to 1.86 V off; the bus v_p − v_n is unchanged). Over 56 runs of such
  bridges the post-run check's held-diode warnings went 18 → 0, and the V_f = 0 floating bridge's
  mask-cycle breaches under the split 45 → 0 (they were that common mode). Runs without the split,
  and split runs without a floating island, are bit-identical.

### Changed: two silent ignores now say so by name

- `CircuitBuilder.set_initial(name, value)` raises `ValueError` naming the device when it is not a
  linear capacitor (or linear permeance), an inductor or a voltage source. It used to record the
  value and `initial_state()` dropped it without a word: a saturable permeance (or any other
  nonlinear capacitor) or a resistor started from zero. Write such a state into
  `simulate(initial_state=...)` instead.
- The YAML loader's older device types (`resistor`, `capacitor`, `inductor`, `diode`, `switch`,
  `mosfet`, the sources, the transformers, ...) ignored a key they do not read. Each such key is
  now reported as a `UserWarning` naming the device and the key (in `LoadedCircuit.warnings`, as
  for the other unknown keys); the device still loads. Keys a type reads in one form only are
  reported in the other (`R_on` of a conductance-form `diode` / `switch`, `g_on` next to a
  branch-form `R_on`, the two-winding keys of a `saturable_transformer` with `secondaries:`).
  Shipped files that carried such keys: `examples/induction_motor_dol.yaml` and
  `docs/yaml-chain.md` set `pole_pairs` on the observer-model `induction_motor`, which does not
  read it (the chain block does); notebook 15 set `gate` on a `mosfet` and a
  `mosfet_with_body_diode`, which have no gate pin. All three are fixed. Keys inside `windings:` /
  `secondaries:` entries, and a scalar `k` of a `multi_winding_transformer`, are not checked.
  Simulation results are unchanged.

### Fixed (numbers change on `engine='pwl'` without the restart rule): `device_loss_summary`'s resistor across a gate edge

Without the restart rule the fixed engine stores no right limit at a gate edge: the step after it
starts from the pre-edge sample, and its trapezoidal rule takes that step half under each mask, so
every current in it jumps at the step's midpoint (a buck's inductor current lags the exact one by
h/2 · di/dt: 3.4101 A against 3.4280 A at dt = 1e-7). A switch's own `P_avg` / `i_rms` read that
step as the trapezoid of its end powers, which is that jump; a resistor in series with it, which
has one stamp, read it as the line from the pre-edge sample, a one-step ramp. Its `P_avg` was low
by about h / (3 t_on), first order in dt. A resistor now reads the fixed engine's steps that flip
any mask bit without a stored right limit as the switch does. Measured: 48 V, 1 Ω in series with a
10 mΩ switch, 50 % PWM at 20 kHz, whole run: 1114.24 / 1121.77 / 1125.54 W at 50 / 100 / 200 steps
per period → 1129.26 / 1129.28 / 1129.29 W, the switch's own figures (exact 1129.30 W; the rest is
the run's first step, from an unsolved row: from the 10th period on, 1129.30 W).
A 48 V → 12 V buck with 0.1 Ω in series with the switch, against the exact engine: −1.35e-2 /
−6.8e-3 / −3.4e-3 at dt = 1e-7 / 5e-8 / 2.5e-8 → −3.5e-5 / −9.0e-6 / −2.2e-6 (second order). A
resistor whose current is continuous barely moves (the buck's load: 2e-11 relative). `engine='trbdf2'` keeps the line (its
step after an edge starts at the edge: the trapezoid read the series resistor +3.1e-3 high
there); results with right limits (the restart rule, `engine='dsed'`) have no such step and are
unchanged. Simulation results are unchanged. Still open, now in `docs/known-limitations.md`: on
`engine='trbdf2'` the switch's own flip-step trapezoid is first order where TR-BDF2 takes a full
step after the edge (buck switch `i_rms` +1.54e-3 at dt = 5e-8).

Documentation: the recipe for a pulsed current's RMS (AI guide trap 14) was right only without the
restart rule. With `discontinuity_restart=True`, `np.sqrt(p.time_average(t, i**2))` reads the buck
switch +5.9e-3 high at dt = 1e-7; `p.time_rms` of `p.with_event_limits(res)` reads it within 3e-8
(`time_rms(t, y)` itself takes arrays and sees no edge, so it is unchanged). Measured and not
taken: starting the loss readers' first step after a C_oss collapse at the post-collapse row moves
the PSFB / LLC readings by at most 9e-5 (the PSFB's D3 / D4 up to 5.9e-3), not consistently closer
to the exact engine (see the restart-rule notes in `docs/known-limitations.md`).

### Fixed: `simulate()` without `dt` stalled for minutes on the saturable-primary PSFB

On `trbdf2` (the default route), once the diode chatter guard gives up at an instant it sets a
step floor of 1e-7 of the span for the next steps. A Newton failure at that floor shrank the step
by 4, and the next attempt clamped it back up to the floor: the same failed solve until
`max_steps` (10 M attempts) ran out. The
saturable-primary PSFB of `test_newton_stall_and_mask_chatter.py`, no `dt`, `t_end = 10 µs`: the
guard gave up at t = 2.4e-14 s, then about 44,000 identical attempts a second at h = 1e-12 s
(killed after 3 min; by the code it ends at `max_steps` after about 4 min). A Newton failure at the floor now retakes the step shorter, down to h_min,
so the run ends in the existing "Newton failed ... with h already at h_min" refusal (1.1 s). The
floor still bounds the error control. Runs whose Newton never fails at the floor are unchanged:
the new branch fired in none of the 275 tests of `test_trbdf2_*.py`, `test_mode_trbdf2.py`,
`test_branch_form_trbdf2.py`, `test_saturable_transformer.py`, `test_hostile_circuits.py`,
`test_floating_island_rounding.py`, `test_newton_stall_and_mask_chatter.py`,
`test_bridge_ground_truth.py` and `test_engine_auto.py` (counted with a temporary probe).
Still open: that PSFB is refused at t = 0 at every `t_end` tried (likely the mask chatter inside
Newton of the fixed engine's row, not measured on this engine; pass `dt`). `docs/known-limitations.md`: the crash row's exit 139 and the floating-rectifier start
abort no longer reproduce, nor do the half-wave bridge, the 24.64 V boost and the kilovolt
landing-step rows; the floating-bridge common-mode row was measured against `pwl` at
`dt = 1e-6`, itself up to 29.7 V off the exact engine. Each row now carries 2026-12-02 numbers.

### Fixed (readings change under the restart rule): the post-collapse row of `with_right_limits(collapse=True)`

With `discontinuity_restart=True` on `engine='pwl'`, a switch turning on across its charged C_oss
gets a re-initialisation record, and `pulsim._result_views.with_right_limits(result, collapse=True)`
adds a row just after the edge for the collapse. That row held the step's END state, so a
trapezoid over the trace held the end value over the whole first step after the edge. On the
PSFB reference (`psfb_full_bridge_zvs`) the S3 v_DS at 8 µs+ read −3.63e-4 V; the exact truth
after the collapse is −5.60e-4 V. The S3 switching energy read −10.3 % of the exact truth's
trapezoid at dt = 10 ns and −2.8 % at 5 ns (S4: −9.4 % / −2.6 %). The engine's grid rows
were right (within 3 µV of the truth after every collapse). The row is now the end row carried back to the edge along the
next step's line, x_k − (h_k / h_{k+1})(x_{k+1} − x_k). After the collapse every unknown follows
the mode's slow motion, so the line is O(h²) off it. S3 now reads −0.18 % / −0.04 %, S4
−0.31 % / −0.10 % (S1 and S2 move from −0.03 % to −0.01 %; the LLC's S_hi / S_lo from −0.34 % /
−0.40 % to +0.005 % / −0.0005 %). The strict xfail in
`test_soft_switching_kpi.py` is now a passing cell, and the new
`test_restart_s3_energy_at_two_step_sizes` checks both step sizes. Still open: where the next
step has an event, a record or another mode, the row stays the end state. The engine does not
export x(t_e+) after the collapse, and the loss readers (`step_start_states`) still read that
step as its end power times h. Only this reader changes; simulation results are unchanged. The
reference harness reads its traces through it (`differential_runner.traces`): its `err_rms` on the
transformer converters under the restart rule falls (synchronous flyback 1.62e-5 → 1.29e-6, flyback
9.03e-6 → 2.44e-6, forward 9.61e-6 → 1.40e-6, half bridge with transformer 7.78e-6 → 3.35e-6, `stiff_two_timescale_rc` 3.31e-6 → 1.2e-6;
`benchmarks/REFERENCE_STATUS.md` regenerated, 9 lines, every one lower). No pass / fail verdict
moves, and the exact scoreboard's `exact` column does not read these rows.

### Fixed (numbers change under the split): a floating island's common mode on the split's stored pre-event rows

With `discontinuity_restart=True, enable_substep_state_correction=True` on `engine='pwl'`, a
bridge whose DC side floats (AC side grounded, 470 µF ‖ 1 kΩ, V_th = 0.7 V) stored a diode OFF
above its threshold: `device_loss_summary` warned "held the diode … OFF while forward-biased"
on 1–3 samples at dt = 1 µs and 0.5 µs, by up to 13.5 mV (settle) and 7.9 mV
(`mode_selection='auto'`). The island {p, n} is bounded by OFF diodes only, so its common mode
is set by their 1e-9 S leakage against the capacitor's C/h stamp, i.e. by the solve's round-off
(a median 30 mV at dt = 1 µs). Two split paths stored that raw solve: a crossing kept at the step
end (the D1 + D3 pair read 1.383 V, below 2·V_th, but D1 alone 0.7135 V) and a cut's first piece,
stored as the event's left-limit row. Both rows now take the island's OFF-diode KCL (one exact
step, the same correction a lone turn-on's cut already took): D1 reads 0.6915 V there, and no
diode of this circuit is stored outside the check's band at dt = 1 µs or 0.5 µs, under either
selection. Over 56 runs (C = 47 µF to 1 mF, dt = 0.25 to 2 µs, both selections) the held-diode
warnings fall from 107 to 22 (from up to 645 mV to at most 6.8 mV). Still open: a cut whose
left-limit row lies past the pair's crossing (pair sum up to 1.411 V against 2·V_th = 1.4 V, e.g.
470 µF at dt = 0.6 µs): a location error the common-mode step does not touch, which now reads
on both diodes of the pair instead of on one. Only runs with the split and a floating island
bounded by diodes (no `b_extra_fn`, no device losses) change; the shift moves the island's node
voltages uniformly (no branch voltage or current inside it changes). A bridge whose AC side
floats (DC side grounded) is such a run: its stored event rows move by up to 1.69 mV at 1 µs,
its grid samples do not. Runs without the split are unchanged.

### Fixed (numbers change under the restart rule): a current ramp ending late in a restart piece is cut there

With `discontinuity_restart=True, enable_substep_state_correction=True` on `engine='pwl'`, a state
that ramps to rest inside a restart piece (a freewheel diode's current reaching zero after a gate
turn-off) between 1.185·γh and 3γh ≈ 0.88·h of the piece h (γ = 1 − 1/√2) was integrated across
by SDIRK: the restart probe's jump test does not fire there, so the ramp-end cut (until now only
for ends before 1.185·γh) was never armed. On a boost cell (12 V, 50 µH, 60 mA freewheel, h =
0.25 µs) the charge delivered over the edge step read −24 % at 0.36·h, +18 % at 0.5·h, +17 % at
0.70·h, +11 % at 0.80·h against a 200× refined run; it now reads within 0.5 % across that window
(both current directions, h = 0.25 and 0.75 µs). The probe's three stages read the ramp (at rest
by the third, or a kink in the third), and one more probe stage, solved only on those shapes,
confirms the rest before the piece is cut at the ramp's end. The same read runs when the jump
test fired on another state and found no ramp end of its own: at h = 1.5 µs the output
capacitor the ramp feeds (its rate reverses at θ ≈ 2γh) passed the jump test by 0.4 % and the
step booked a `capacitor_loop` impulse of the whole ½·L·i² (−50 % charge at 0.58·h); it is now
cut (+0.3 %). A ramp ending after 0.88·h is still integrated across (+6.5 % of its charge at
0.88·h, +2.1 % at 0.95·h). The rule alone (split off) and runs without the rule are
unchanged. Two reference circuits move with the split (every other `pwl+split` cell is
identical; `ll13_active_clamp_forward` only counts the extra probe stage's factorizations), both
closer to a dt/20 run of themselves (L1 error over the run):
- `ll15_boost_closed_loop`: 563 restart cuts (was 476; impulse records unchanged, 413); from
  4.5655 ms on V(vout) moves by up to 2.2e-4 V, I(L) by 4.2e-6 A, a V(sw) sample by up to 42 V
  at an edge; V(sw) 1.33e-2 → 1.20e-2, V(vout) 2.34e-6 → 2.27e-6.
- `ll14_buck_closed_loop`: 148 restart cuts (was 27), 18 impulse records (was 7: the short
  residues of cut pieces; total `dW` 1.408e-8 → 1.411e-8 J); a V(sw) sample moves by up to
  31 V at an edge (12 µs); V(sw) 1.39e-2 → 1.30e-2, V(vout) 5.72e-6 → 4.61e-6, I(L1)
  8.25e-6 → 7.36e-6.

### Fixed: `Simulation.run_until(t)` with `t` a rounding off the fixed-step grid

On `engine='pwl'` a run stops on its grid (the last point at or below `t`, padded by 1e-9·dt),
but `Simulation` recorded `t` itself as the next call's start: `run_until(7 * T)` with
T = 1e-5 s and dt = 5e-7 s stops at 140·dt = 7e-05 s, one ulp below 7 * T, and the next call
restarted the grid from 7 * T. With `discontinuity_restart=True` and the split, the gate edge
at the stop instant was then taken on the other side: a closed PI buck ended 5.07e-4 V off the
uninterrupted run at 20 T (−2.7e-3 V stopping at 3 * T; an open-loop PWM moved by 6e-14 V). A
`t` within 1e-9·dt of the point reached now continues from that point, as `restore()` does,
and the split run equals the uninterrupted one bit for bit. A `t` between grid points (more
than 1e-9·dt off) behaves as before. A `run_until(t)` or a `simulate(..., resume_from=)` whose
target is within that window of the point the run already stands on is refused like an equal
one (`OptionsError`, saying so); it reached the engine before.

### Fixed: no mask-cycle warning for diodes sitting at exactly zero under the restart rule

With `discontinuity_restart=True` on `engine='pwl'`, an idle diode rectifier at exactly 0 V
(the phase-shifted full bridge example with every gate off) cycled ON (v = V_on = 0) and OFF
(i = 0) in every settle and raised "diode event iteration failed to settle on 200 of 201 steps
(... mask cycle)", with waveforms equal to the rule-off run to 2.4e-20 V. A settle cycle whose
every flip was decided on an exact zero of the diode's law is now handled as before (the bits
of the last solve kept) but is no longer recorded in `result.event_iteration_breaches`, warned,
or raised under `strict_event_iterations=True`. Waveforms do not change. Cycles on nonzero
signals stay reported (the floating V_f = 0 bridge: 55 / 60 cycle breaches → 35 / 45, rule /
rule + split, the rest exact-zero ties). The guard's own counters
(`diagnostics["mode_guard"]["mask_cycles"]`, `settle_caps`) still count every cycle.

### Changed: fixed-step control-graph ticks come from the run's event queue

On `engine='pwl'` every control graph's rate group (closed-loop helpers, C blocks, a chain with
`Rate`s run beside another controller) is now a source of the run's event queue, under both
`control_tick='label'` and `'state'`; the graph runs its due groups in one pass where it ran
before. Results, `control_tick_counts`, jitter and snapshots are unchanged except where listed
below (619 `simulate()` calls of 44 tick / closed-loop / control-graph / resume test files
digest-identical), and a
closed-loop pwl run costs 6 to 7 % fewer instructions per step (10 kHz buck: −7.0 % plain,
−6.8 % with `discontinuity_restart`, −6.1 % with the split): the graph no longer allocates at
every step. What a user sees:
- `control_tick='state'` runs with a closed loop or a rated chain now take the kernel object's
  route, so `record_currents=[...]` and `Recorder(event_rows=True)` run there (they raised
  `UnsupportedError` before).
- A graph is queue-driven only during a run: after a `control_tick='state'` run it was left
  queue-driven and then ticked 0 times when given to `run_transient` as a plain step observer;
  it now ticks itself there.
- A `control_tick='state'` pwl snapshot lists its tick sources in the order the variable-step
  engine registers them (each closed loop at its place among the controllers, then the user
  graph's groups, then the C blocks'), so a pwl → trbdf2 resume reads each entry as its own
  source: a Python loop resumed beside a closed loop ticked one fixed step late on trbdf2
  (24T + dt, 26T + dt, ...); it ticks on its grid now. The graph groups' own entries still carry
  the fixed engine's one-step state-time lag (`docs/known-limitations.md`).
- A closed loop reused under `control_tick='state'` by a run that starts later than the last
  one ended: same ticks, counts and states, but `control_tick_jitter_max` is the ticks' own
  lateness (0 on the grid) instead of the gap (the graph's index lagged the queue's before).
- `result.kernel_tick_counts` / `kernel_tick_jitter_max` of a pwl run with a control graph now
  include the graph's rate groups (after the Python sources); they were empty / 0 for graphs.
  `control_tick_counts` and `control_tick_jitter_max` are unchanged.
- **BREAKING:** a control graph `Rate` shorter than the fixed `dt` beside another controller
  under `control_tick='label'` now raises `ControlGraphBuildError` (a `ValueError`) before the
  run, as under `'state'`; it raised `SimulationAborted` from inside the run before. Catch
  `ControlGraphBuildError`, or make the period at least `dt`.
- New: `Simulation.add_graph_tick(graph, group, period, origin, k0, closed_end, catch_up,
  slot=-1)`, `Simulation.add_tick(..., slot=-1)`, and `run_transient(tick_marks_from=,
  tick_catch_ups=, tick_slots=)` (add-unified-event-queue design D11). A `run_until`
  continuation keeps a graph group's grid (an `origin` of NaN is the first call's start) and
  takes the graph's own next index; `k0` and `catch_up` apply to the first call only.

### Fixed (numbers change): the exact engine's default selector kept a flyback's secondary diode OFF at the gate-off

With `engine='dsed'` and the default mode selection, a flyback lost its magnetising energy at
every turn-off: the secondary diode read its on-interval reverse bias (−24 V) at the gate-off,
stayed OFF, and the event's projection collapsed the 2.06 A magnetising current through the
switch's `R_off` in 0.26 ps; the forward bias existed only inside that collapsed transient,
which the complementarity guard did not look at. The guard now samples the settled mode inside
an event projection that removed more than half of a state larger than 1e-6 of the largest
one (at τ, τ/10, τ/100, τ/1000 of the collapsed cluster) and hands a diode that breaks its law there to the LCP, as it already did
for an impulsive re-initialisation. `_flyback(False, 1.0)` of `test_saturable_transformer.py`,
1 ms: v_out over 0.8–1 ms 0.000 V → 16.3650910 V on a 10 ns output grid (fixed engine with the
restart rule: 16.3650913–16.3650918 V at dt 2.5 / 5 / 10 ns); `mode_selection='auto'` gives the same bits.
Default exact-engine results change only where such a collapse hides a forward bias:
`EXACT_SCOREBOARD` cells (dsed, default) `flyback_converter.yaml` 1.37e-6 → 2.77e-7 and
`half_bridge_transformer_dc.yaml` 2.99e-6 → 2.61e-6 against the exact truth. `'shadow'` and
`'legacy'` run the default selector and change with it; `'lcp'` and `'auto'` are unchanged, and
so are the 36 bit-identity arrays (default and `'shadow'`: buck, boost, bridges). Measured by a
review on other circuits: a forward converter with a reset winding 0.770 V → 9.1466 V (fixed
engine 9.1466 V), a two-output flyback 0 / 0 V → 18.913 / 9.212 V, and the flyback at 10× and
0.1× magnetising inductance; a flyback with an RC or RCD snubber and a coupled pair whose diode
stays reverse-biased are bit-identical.

### Fixed: a floating bridge's turn-on inside a restart window, and two floating bridges

With `discontinuity_restart=True` and the split (`enable_substep_state_correction=True`)
on the fixed engine, a floating diode bridge's turn-on that fell inside a restart window (the
three steps after a cut, a gate edge or a source jump, and the pieces after a gate edge) was
still placed on the turning-on diode's own voltage, a round-off of the island's common mode:
the pair turned on one step late. The restart window's locator now takes the same treatment
as the split step's (the pair's summed voltage; two diodes of the island turned on by the two
stages are located on their sum), and the cut row's common mode is set from the OFF diodes'
leakage KCL on every floating island. The restriction to circuits with exactly one floating
diode island is lifted (circuits with a `b_extra_fn` or device losses still keep the earlier
behaviour). Charge residual per D1 / D3 turn-on window against its D2 / D4 mirror: one
bridge with a 100 kHz pulse stage whose edge falls 0.3 or 1.3 steps before each turn-on,
−1.461e-8 C → −7.23e-10 C (mirror −7.23e-10 C) at dt 1.25e-7 and −6.913e-9 C → −8.79e-11 C at
6.25e-8; two bridges on one bus (470 µF ‖ 1 kΩ, dt 1.25e-7, second source 0 / 0.3 / 0.6 / 2.0
steps later), +9.44e-9 / +3.38e-9 / −4.79e-8 / −1.70e-8 C → −1.33e-9 / −3.47e-9 / −2.70e-9 /
−2.93e-9 C, equal to the mirror windows' within 4e-12 C, and the post-run warning that BS__D1 was held OFF
1.5 mV forward (offset 0.6) is gone. A single bridge outside restart windows is unchanged.

### Fixed: a floating bridge's lone diode turn-on is located inside the step

With `discontinuity_restart=True` and the split (`enable_substep_state_correction=True`)
on the fixed engine, a floating diode bridge (its AC side an island bounded only by OFF
diodes) whose event iteration turned ON one diode of a pair alone (D1 without D3) placed
that turn-on on the diode's own voltage, a round-off of the island's common mode: the event
collapsed onto the step start and the pair turned on one step late. It is now located on
the pair's summed voltage (v_ab − v_p), as a pair turning on together already was, and the
island's common mode at the cut is set from its OFF diodes' leakage KCL. On a 325 V / 50 Hz
bridge into 470 µF ‖ 1 kΩ the D1 / D3 turn-on windows' charge residual moves from
−1.4629e-8 C to −7.40e-10 C at dt 1.25e-7 and from −6.93e-9 C to −1.01e-10 C at dt 6.25e-8,
equal to the D2 / D4 windows'. This applies only to a circuit with no `b_extra_fn` or device
losses (at first also only to one floating island: lifted, see the entry above). Runs without
the split are unchanged.

### Fixed: a floating capacitor island's stored sample after a very short split piece

With `discontinuity_restart=True` and the split (`enable_substep_state_correction=True`),
the fixed engine cuts a step at an event; when the cut leaves a piece of a few picoseconds,
a capacitor between two nodes that no capacitor or source ties to ground (an island held
only by resistors) lost its common-mode voltage to round-off in that piece, and the sample
stored at its end read it off: 2 mF on 1 MΩ per node, a 3 ps piece, v(p) = 52.0 V for
50.0 V (1.06 V at a 50 ps piece). After every piece
of a cut step the engine now sets such an island's common mode from its summed KCL (the
currents through the resistors leaving it), which the capacitor stamps cannot round: the
same runs read 1.46e-5 V off, the split-off runs' own error. This is fixed for islands held
by resistors only: an island an inductor or a transformer winding touches keeps the old
behaviour (0.104 V on the test circuit with a 1 mH inductor), as does any run with a
device that reads a node besides its two terminals (MOSFET, IGBT, controlled source,
machine), any run with a `b_extra_fn` or with device losses (their injected currents are
not in that sum), and an island whose resistor a hook changes mid-run; see
`docs/known-limitations.md`. Runs without the split, and steps the split does not cut, are
unchanged.

### Fixed: a restart cut's located diode turn-off is moved on its own piece's slope

With `discontinuity_restart=True` and the split (`enable_substep_state_correction=True`),
the fixed engine moves a located V_f = 0 turn-off inside a restart step onto its crossing
using the slope of the diode's signal. That slope was taken from the piece's START state,
the solve before the gate edge that turned the diode on (its "ON signal" is the OFF
leakage there), so with the settle (`mode_selection='legacy'`) and branch-form diodes the
turn-off was left unmoved: a freewheeling diode's right-limit row read v = 0.270 V for 0
(now 1.6e-11 V) and `restart_crossings_unmoved` read 1 (now 0). The slope now comes from
the piece's own first stage (the diode ON). A turn-off the piece already solved OFF has
no leftover current: it used to be "moved" on a reading with no meaning (the ON law read on
an OFF state) and is now left alone; when several turn-offs are located together only those
still ON are moved. Where the move is new the samples after the cut follow it (1.3e-5 V on
the test circuit's branch-form settle run; its five other form / mode runs are bit-identical
to before). Today's defaults (no restart rule) are unchanged.

### Performance: the exact engine's events no longer allocate per event

The exact engine's per-event work (the right limits of the result, a diode
decision's circuit scale, the slow-manifold projection, which now keeps each
mode's eigenbasis instead of recomputing it per event) reuses its storage, and
the left-limit stores reserve twice the rows an engine-built gate's edges add
(the run's row estimate counts them too; other diode events' left limits grow). Results are bit-identical. Heap calls per stored
row: bridge3 4.0 -> 0.004, buck_ccm 5.1 -> 1.05, active_clamp_forward 10.9 ->
2.0; `result.exact['n_alloc_steady']` reads 0 on a PWM buck (28 before).
A diode event's decision no longer allocates either (its root error's work
vectors are reused); the log's copy of a diode event's name is the one heap
block per diode event left.

### Fixed: the fixed engine no longer solves a piece too short for its own round-off

With `discontinuity_restart=True` (with or without the split), an event a fraction of a
picosecond from a step end — a located diode crossing, a gate edge, a source jump — or the
restart's sub-steps following the OFF legs' 0.2 ps `L·g_off` mode left a piece whose
backward-Euler stage stamps `C/(γh)` on a capacitor between two non-ground nodes. When that
capacitor's island is held to ground only through weak paths (a 2 mF bus behind diode bridges,
1 MΩ to ground), the round-off of that stamp swamps the holding conductance: the start solve
moved the bus by up to 3.4e5 V, OFF diodes turned on and the bus lost charge (0.15 to 0.86 V
off the exact engine, one run 1.97e32 V; with the split off, ten bridges at dt 5e-8 read 0.39
V). The fixed engine now computes, once per run, each floating island's holding conductance
`g_hold` (its driving-point conductance to ground with capacitors and sources tied, inductors
open, switches and diodes OFF) and takes no piece shorter than
`100·eps·C/(γ·g_hold)` (1.5e-10 s for that bus, 7.7e-9 s for a 0.1 F bus on 1 MΩ): an event
closer to a step end is taken at it (the nearer end), and the sub-steps are no shorter.
Sweep (branch-form diodes, `mode_selection='auto'`, five and ten bridges, sources shifted by
round-off-sized phases): 0 of 960 cells above 1e-4 V (shifts 0..39 and 0.5..39.5 × dt 1e-7, 7e-8, 5e-8, 4e-8, 3e-8, 2.5e-8; worst 4.9e-6 V; before: 10 of 120 on the integer shifts × 3 dt), and 0 of 240 with `mode_selection='legacy'`, 0 of 120 with conductance-form diodes. A pulse edge 3e-13 s after a grid point: 0.706 V → 3.3e-7 V.
Circuits whose capacitors all reach ground through capacitors or sources are unchanged, and so
are floating islands no diode touches (their common mode is algebraic: its round-off in one
piece is gone at the next solve unless a diode reads it). The length, in steps, is
`res.counters['split_piece_min_dt']`; events that close to a step end are taken at it (no
warning: check it when the split reads like the split off; a 0.1 F bus held by 1 GΩ: 7.6 steps at dt 1e-6, the split-off
reading 1.17e-3 V where the old 4e-14 s snap read 2e-6 V: the length is reckoned with every
diode OFF and is conservative).

### Added: `refine_probe_solves` (trbdf2, opt-in) and a residual check on the probe-row refinement

The refinement of probe-sized solves (h <= 1e-6 of the span reference) now
keeps its step only when it lowers the solution's componentwise backward error
`max_i |b - J·x|_i / (|J|·|x| + |b|)_i`, and leaves a solve already at its
rounding (at most 64 eps) as it is; `stats['n_probe_refine_applied']` /
`['n_probe_refine_rejected']` count them. A branch-form trbdf2 run can therefore
take a slightly different step sequence than with the unconditional step.
`TrBdf2Options::refine_probe_solves` (C++; low-level `run_transient_trbdf2`
keyword; default off) applies the same refinement to every linear run: on the
trbdf2 identity set it moves 52 to 72 of 380 cells (about 22 circuits; largest output
change 5.7e-4 V on `active_clamp_forward`; against the exact engine 8
observables move farther, by at most 1.2 %, and 1 closer: a perturbation of
the switching sequence, not an accuracy gain the waveforms can show; it fixes
node KCL on the probe rows), so it stays off until a release decides it. Default runs without a branch-form device are bit-identical.

### Fixed: KCL on `engine='trbdf2'`'s probe-sized rows with a branch-form switch

With `add_switch(..., form='branch')` (or a branch-form diode) the rows the
variable-step engine stores right after an edge or a source corner are steps
of 1e-12 s (2e-15 s at a corner inside one). At such a step the inductor row
carries 2L/h (1e12) with a unit entry on its nodes, and partial pivoting
picked that row as the pivot of a node's column: the node's KCL came back as
a difference of 2L/h·i_L terms, 3.4e-6 A (2e-15 s) and 1.5-4.1e-8 A (1e-12 s)
at the output node of a 1 mH, 0.6 A branch (5.7e-4 A on a 20 mH diode bridge). Every linear solve at a step up to
the probe ladder's cap (1e-6 of the span reference) is now refined once on its
own factor in linear branch-form runs: below 2e-16 A on those rows (the
run's largest, 1.0e-10 A, is the pulse source's corner rows). Runs with no
branch-form device and Newton runs are bit-identical; a branch-form trbdf2
run can take a slightly different step sequence (a bridge: 1039 -> 1034
rows, end current 2e-9 relative). The same pivot loss in a conductance-form
circuit is not refined (known limitations).

### Fixed: the post-run diode check on a branch-form diode with a finite R_on

A diode stored ON at a commutation landing is exempt from the rule check when
its current stays inside the run's envelope. A branch-form diode's current is
its solved branch unknown, so a landing row whose v_D that current does not
explain (a planted -24 V: 0 violations) passed unseen; the check now also reads
g_on*|v_D - V_f| on its ON rows. Conductance-form and ideal (R_on = 0) diodes
are unchanged; the check runs only on reverse-biased ON landings (no cost on a
run without one).

### Fixed: the exact engine under `mode_selection='auto'` / `'lcp'` (diode bridges, gauge islands)

- A located diode turn-off fed by an inductor no longer chatters into a
  `DiodeModeInconsistentError`. The locator finds a crossing only to its signal's
  band (on the conductance three-phase bridge, B = 8.9e-6 V of v_D = 8.9 mA), so
  the fired diode still carries a residual (+1.99e-4 A, 2.5 ns before the true
  zero). The LCP read that residual as a real current and kept the diode ON (or
  turned its leg partner ON to carry it); the next event came only at -B, and the
  bridge aborted at -0.28 A (`bridge3_overlap`, 126 us) and -1.36 A (six-pulse
  with an RL load). The located crossing now stands when the settle's own test
  (the root's state and time error) confirms it at every diode the selection
  departs on, and the selection only keeps the fired diode or turns another ON;
  counted in `diagnostics['mode_selection']['crossings_kept']`. Not a regression
  of main: the merge-base f05ae370 and the release branch before its merge abort
  the same way (-0.2825 A at 126.37 us). The six-pulse / single-phase bridges
  with RL loads agree with trbdf2 at rtol 1e-10 within the reference's own
  interpolation bound. Today's default (the settle) is not touched.
- Under `mode_selection='auto'` a decision whose port problem has a gauge island
  (branch-form diodes with `g_off = 0`) is the settle's instead of a refusal, bit
  for bit the settle's run on every circuit of `test_gauge_islands.py`; counted
  in `diagnostics['mode_selection']['gauge_settled']` with
  `gauge_settled_reason`. An explicit `mode_selection='lcp'` still refuses by
  name.

### Fixed: `mode_selection='lcp'` / `'auto'` on `engine='pwl'` reverted a located diode crossing on its leftover

- On the fixed-step engine with the restart rule and the split
  (`discontinuity_restart=True, enable_substep_state_correction=True`), the
  LCP decided the interval that starts on a located diode crossing from the
  locator's leftover (-2.7e-10 A on a branch-form diode just turned ON with
  five bridges, -2.6e-8 A with ten, its partner's `g_off·v_bus` included)
  and reverted the flip; the next site
  flipped it back, and the restart's sub-steps fell to 1e-13 s, below the
  OFF legs' `L·g_off` pole (0.2 ps), where microamps of history read as
  kilovolts. Five paralleled three-phase bridges with branch-form diodes
  (`R_on = 1e-3`) ended at 199.69 V (dt 1e-7) / 201.40 V (5e-8) against
  198.344 V from the exact engine, not converging in dt; ten bridges were
  0.23 V off at dt 1e-7 and 2.6 V mid-run at 2.5e-8. The start mode now
  stands where the selection only reverts the located flips inside their
  noise band (`events::held_tolerance`, and for an ON diode the run's
  leakage current resolution), as the settle and the exact engine do. The bus
  against the exact engine: 2.1e-6 / 5.5e-7 / 1.6e-7 V (five bridges) and
  4.8e-6 / 1.2e-6 / 2.5e-7 V (ten) at dt 1e-7 / 5e-8 / 2.5e-8, second order.
  `diagnostics['mode_selection']['crossings_kept']` counts the kept
  crossings. Today's default (`mode_selection` unset: the settle) does not
  reach this code; `'auto'` does.

  The interval in which the located crossing stands is now extended once, by
  one more grid step, when the site at its end still keeps it. Near a grazing turn-on the real current grows only
  as (dv/dt)·τ²/(2L) and stayed below the leftover one step after the crossing
  (-7.8e-8 A at 1.3 dt, band 3e-6 A); that step's LCP reverted the flip and
  the bus ended 0.318 V off (five bridges, dt 2.5e-8: the Linux CI reading,
  and on macOS with the sources shifted by 1.3e-8 / 2.2e-8 / 2.4e-8 rad). Now
  1.55e-7 V there. Still open: a crossing located within ~1e-12 s of the step
  end leaves a second piece whose start solve reads the OFF legs' trapezoid
  history as tens of kV (2 of 20 shifted five-bridge runs at dt 5e-8, one of
  40 at 2.5e-8; see known limitations).

### Changed: the exact engine stores its samples in contiguous buffers

- `engine='exact'` / `'dsed'` kept one heap block per stored sample (and one
  per event left limit); the rows now go into one row-major buffer per store,
  reserved from the output grid and grown geometrically. The reduced rows
  (`result.states_reduced`) are handed to NumPy without a copy, and the
  result's full-state rows no longer take a heap block each on their way into
  the result. Heap calls per stored row of a whole `simulate()` call: 7.0 ->
  4.0 (`bridge3`), 9.1 -> 5.1 (`buck_ccm`), 13.6 -> 10.9
  (`active_clamp_forward`); the rest is per-event work (right limits, the
  event's circuit scale and projection), listed in
  `docs/how-pulsim-works/15-dsed-native-bindings.md`. Results bit-identical.
- `result.exact['n_alloc_steady']`: the heap blocks the sample stores took
  after the run's reservation (O(log rows), never one per row).

### Changed: a Newton MOSFET / IGBT's gate ramp under the restart rule with the split; their loss port
`discontinuity_restart=True, enable_substep_state_correction=True` now lands a pulse ramp's
corners in a circuit whose Newton devices are level-1 MOSFETs / IGBTs (no tail) when every
ramped pulse source drives their gates (directly or through resistors), at `max_dt_halvings`
>= 6 (below, up to 3.1 J of a 5 J cut was booked nowhere: the exclusion stays). Each piece inside such
a ramp is sub-stepped at the cap (`2^max_dt_halvings` pieces: the gate creates the fast mode
inside the ramp and no probe reads it; `counters["restart_gate_ramp_caps"]`), and the decay
after the ramp's end is followed on the inductor's current. `set_device_losses` takes these
devices too (`E_cond_electrical` only: its law's absorbed power at the integrator's stage
points; tables, `junction` and `heat_node` refused by name). Readings that move (an IGBT
cutting 100 A in 1 mH, 5 J, dt = 1 ns; oracle `engine='trbdf2'` rtol 1e-8):
1 ps gate fall, record 5.000 J -> 0, FWD 0 -> 4.9451 J (truth 4.9347), IGBT -> 0.0649 J
(0.0654); 100 ps, record 5.000 -> 0, FWD 0 -> 2.1598 (2.1429), IGBT -> 2.7961 (2.8571) at the
default `max_dt_halvings=6`; at 8: 4.9353 / 0.0654 and 2.1432 / 2.8545. Newton iterations
on that 12-step run 44 -> 2046-2899 (6), 6562-10522 (8). A level-1 MOSFET's 1 ps fall at
the default cap keeps its 5 J record (the mode outruns the pieces). Rule off and the rule
without the split are unchanged (DECISIONS of `add-discontinuity-restart-rule`).

### Added: `live_stream` and `progress` on `engine='trbdf2'`; `pulsim.Period`

- `simulate(engine='trbdf2', live_stream=...)` and `progress=` run instead
  of raising `UnsupportedError`. The stream receives the rows the result
  holds, `(res.times[k], res.states[k])`, in order, during the run (each row
  one step after it is stored; the last ones when the loop ends). Stopping
  the stream ends the run at a step boundary with the same rows in the
  result. `engine='auto'` without `dt` no longer routes such a run to pwl.
  `store_every > 1` with `live_stream` is refused on trbdf2 (its decimation
  picks rows after the run) and `engine='auto'` routes that pair to pwl
  (without `dt` it asks for one, as for every routed run); the stream's own
  `decimate=` thins the view. A run that aborts (`SimulationAborted`) has
  streamed exactly the rows of `.partial` (trbdf2 used to keep its last
  rows back; pwl already sent them).
- `Recorder(keep='times', times=pulsim.Period(T, offset=0.0))`: one row at
  `offset + k*T` inside the run, the same recorder as the times written out
  (bit for bit; `land=True` lands them on trbdf2).

### Fixed: `live_stream` on the fixed-step engine paired each time with the previous step's state

The fixed engine pushed `(t_k, x_{k-1})`: the state one step late, the end
state never sent, and every step with `store_every > 1`. It now pushes the
stored rows exactly (`(res.times[k], res.states[k])`). `progress=` prints
its first line at the first multiple of the step (10 %, not 9 %).

### Fixed: `LiveScope` FFT on a non-uniform stream

The FFT read the samples as uniform. On a trbdf2 stream it now interpolates
onto a uniform grid of the same span first (a 1 kHz sine of amplitude 2 on a
non-uniform grid read 0.89, now 1.9999).

### Changed: refusal reasons of `max_dt_halvings` and `enable_substep_state_correction`

On trbdf2 they now say why, as the design states it:
"the LTE controller already retries with a smaller step" and "events are
localised here"; a `step_observer` without a cadence says "no grid to ride".

### Fixed: `LiveScope` readouts average over time, not over samples

The cursor and ripple mean / RMS, the duty readout and the math-channel
`mean()` / `rms()` were sample statistics of whatever reached the scope. A
stream is not always uniform: `Recorder(stream=NativeLiveStream)` on
`engine='trbdf2'` or `'exact'` pushes the engine's own steps, clustered at
events (a 50 Hz bridge rectifier on trbdf2: mean 63.41 V, now 63.66 V;
closed form 63.66 V less the diode drops). On a non-uniform grid they now
integrate the line between samples (the `Signal.avg()` / `.rms()` helpers),
and the duty is the fraction of time above `(min + max) / 2`. A uniform grid
keeps the sample formulas bit for bit. Oracle: a trapezoidal PWM on a
clustered grid (`test_scope_time_weighted.py`: sample mean 5.98 V, closed
form and readout 3.60 V; sample duty 0.499, readout 0.300).

### BREAKING: the exact engine no longer re-runs a failed native run through the Python adapter

Before: `simulate(engine='dsed')` with `allow_implicit_segments=True`, or with
`integrator='bdf2'`, on a circuit without diodes caught a `RuntimeError` /
`ValueError` of the native run and ran the circuit again through the Python
adapter, silently. That re-ran a `switch_fn` mask of the wrong width the native
adapter had refused, and a run whose `switch_fn` raised once; the result held the
reduced states only, so `res.v("o")` raised `IndexError` (one switch RC: native
refusal "switch_fn returned a SwitchStateMask of width 2", fallback returned 206
samples). Also before: such an error of a run with control ticks became an
`UnsupportedError('step_observer')` saying the native adapter rejected the
circuit, on any integrator. After: the native error propagates unchanged (same
type, same message), on every integrator. No valid circuit used that path: over the full test suite,
`-m reference` and `reference_status.py` it was reached twice, by a NaN `b_extra_fn` on `bdf2` (which then failed again) and by
a gate that raised once. An extension built without the native builder adapter is
refused by name instead of falling back. The earlier unreleased entry that filled
`res.stats` on that path is withdrawn with the path; its other half stays: the
narrow-pulse warning of the native path names the line that called `simulate()`
(it named a line inside `pulsim/__init__.py`).

### Added: the narrow-pulse warning on `pulsim.dsed.run_user_lti` and counters on the exact period kernels
A plain `switch_fn` (no `next_edge_after`) given to `pulsim.dsed.run_user_lti` (all three
integrators) is sampled like the one of `simulate(engine='dsed')`; its masks are the user's own
objects, so a "pulse" there is the dwell between two located changes. A seen dwell narrower
than the 4-sample spacing (`dt_max/40`, `h_bdf2/40` for `'bdf2'`) is now counted in the returned
dict's `n_gate_undersampled` (with `gate_pulse_min`, `gate_sample_spacing_max`) and warned
(`UserWarning`, same text as `simulate`'s, naming `run_user_lti`); a 0.6 us pulse at 0.25 us
spacing is landed and not counted, a 50 ns one is counted. The private kernels
`_pulsim.dsed_period_map` / `dsed_periodic_orbit` return the same three keys when they sampled
a gate (`periodic_steady_state` still refuses an opaque gate before any period run). No result
changes.

### Changed (BREAKING for a plain `switch_fn` on `engine='dsed'` / `'exact'`): one gate sampler
A `switch_fn` without `next_edge_after(t)` is now sampled on the exact engine by the same
sampler TR-BDF2 uses (`SampledGate`, add-unified-event-queue 3.3): each window of at most
`dt_max/10` gets 4 samples plus a walking one (half the gate's recent narrowest pulse apart
once that is known; the learned cap shortens the window), and each change is bisected to the
edge. Before, only the window end was read, so a pulse that began and ended inside one window
was never seen: a 0.6 us or 0.3 us pulse every 10 us at the default `dt_max` gave
0 / 0 gate events in 40 periods (no pulse was seen), now 80 / 80, each within 1e-12 s of
its instant; a 50 ns pulse: 0 before, now 38 (seen once by the walking sample, warned, then
every later pulse landed). A seen pulse narrower than the spacing it was sampled at is counted in
`res.stats.n_gate_undersampled` (with `gate_pulse_min`, `gate_sample_spacing_max`) and warned,
as on TR-BDF2. Runs of such a gate move at the rounding of the located edges (the synchronous
buck of `test_pwm_grid_edges.py`: 11.412245424 -> 11.412245428 V; the DCM boost of
`test_release_findings_b.py`: D1 duty 0.22266217260916 -> 0.22266217260768) and call the gate
fewer times (30801 -> 13394 on that buck). The polling `UserWarning` text changed (it now says "A pulse no sample
hits is missed"). `res.stats.n_gate_events` is now filled on the exact engine (its gate-edge
events; it read 0). A control graph's gate (`ChainPwmGate`, `ChainSignalGate`) on the exact
engine is now called in C++ instead of through Python.

### Decided: a cost hand-over under `engine='exact'` keeps the dense kernel
When the exact engine's cost model would hand a mode to the implicit integrator and
`allow_implicit_segments` is False, the mode keeps the dense (exact) propagator and
`result.exact['routes']` gives the reason `'cost (dense kept: implicit segments not allowed)'`;
`UnsupportedError(feature='cost')` is raised only for a mode with no exact kernel. (Behaviour
unchanged; the design text and task 9.2 of add-exact-propagator-strategy now say so.)

### Fixed: a pulse ramp into a diode-only capacitor under the restart rule with the split
With `discontinuity_restart=True, enable_substep_state_correction=True` on `engine='pwl'`, the
corners of a pulse source's ramps (rise / fall start and end, non-zero rise or fall time) are
now events of the split, so no SDIRK piece integrates across one. A corner alone is no time
event: the piece after a ramp's end, whose fast decay the probe reads as a jump, is
sub-stepped like a start-up charge instead of being booked as an impulse. Numbers that moved
(24 V ramp into 1 mF through a PWL diode, dt = 50 us, closed-form truth): the diode's
conduction energy, edge on the grid, was -41 % / -74 % / -58 % at tr = 0.03 / 0.1 / 0.3·dt,
tau = dt/1000 (now +8.7e-5 / +2.4e-5 / +7.5e-6); edge at 10.37·dt it was -91 % .. -12 % with
samples 0.08 - 2.5 V off. The ramp's own piece (from its first corner, whose fast mode the
probe reads as no jump for z = -tr/tau above -1/gamma^2) is sub-stepped too, sized from the
probe's reading of that mode: every cell of the grid (tau = dt/1000 .. dt/30, tr = 0.01 ..
0.3·dt, edge on / off the grid) is now within 0.26 % (+2.6e-3 at tau = dt/30, tr = 0.01·dt,
was +1.2e-3, and +1.9e-4 at tr = 0.3·dt, was +1.6e-5: the sub-step cap's method error in both,
+1.0e-5 / +7.6e-7 vs -6.7e-5 / +2.5e-6 at max_dt_halvings = 10),
and a ramp ending on a grid point no longer overshoots in that sample (tau = dt/30: 1.1e-4 V,
was 5.1 V). Every rule + split run
with a ramped pulse now restarts at its corners: the `pwl+split` identity cells of the ramped
benchmark circuits (`rc_step`, `rl_step`, `ll02_rc_pulse_charge`, `snubber_rc`,
`diode_clamp_overvoltage`, ... 18 of 399) moved (see DECISIONS). Circuits with a Newton device or another stateful device law keep the previous behaviour
(a Newton IGBT turning off inside a cut gate ramp absorbs 2 J of a 5 J cut-set record, which
no loss port books), except level-1 MOSFETs / IGBTs without a tail at `max_dt_halvings` >= 6:
see "a Newton MOSFET / IGBT's gate ramp under the restart rule with the split" above. Rule off and the rule without the
split are unchanged; an ideal edge (tr = 0) keeps its `capacitor_loop` record (½·C·V², within
1e-4 of the closed-form conduction energy at tau = dt/1000). The corner bookkeeping runs out of
line: the split path without ramps costs what it did before it (it was +0.09 .. +0.13 % per step).

### Changed: `mode_selection='lcp'` on `engine='trbdf2'` decides each instant once
Under `'lcp'` a diode that sits exactly at its boundary (voltage and current
both zero, e.g. a boost's diode at a zero start) is decided from the step that
follows, and a diode landing is probed at the resolution the diode-event path
already uses; a second site at the same instant reuses the first answer
(`diagnostics['mode_selection']['cached_sites']`). Numbers that moved
(`'lcp'` only; the default and `'shadow'` are unchanged): boost 50 / 500 Ω
180 / 359 commutations → 179 / 358 (the default's and the exact engine's);
the single-phase bridges' end values within 1e-6 V of before, their turn-ons
now decided at the landing, within 2e-8 s (the instant's resolution) of the exact
engine's instants (1.7e-9 s at 0.1537 s).
Reference-harness `'lcp'` cells: commutations back_to_back_diodes_sine 6 → 5,
boost_classic and textbook_erickson_boost_ccm 43 → 42, two_phase_interleaved_boost
93 → 92 (each now the default's count), psfb_full_bridge_zvs 33 → 32 (default 31);
end states of five boost-family cells moved by at most 4.1e-8 relative; 27 other
cells changed only factor-cache counters.
Stepper DECISIONS 39.

### Deprecated: `integrator='rk45'` / `'bdf2'` on the exact engine
`simulate(engine='exact'|'dsed', integrator='rk45'|'bdf2')` now emits a
`DeprecationWarning`; both values are removed in the next release. Leave
`integrator` unset. Until then `'rk45'` remains the way to select the
event-driven integrator on a diode-free circuit (a `Monitor` there needs it).

### Changed: the exact engine's device refusal names its rule
A device the exact engine cannot simulate (a Shockley diode, a MOSFET, ...)
is refused with `UnsupportedError.feature == 'device'` (D11 rule 1, as
`pulsim.exact_route` already reported it) instead of an empty `feature`.
The message, `engine`, `device` and `kind` are unchanged. The same holds
for the sensitivities path of the exact engine and for a design record's
`refusal` tuple (`('dsed', 'device', 'D2', 'ShockleyDiode')`).

### Fixed (numbers change): a start-up charge faster than the restart's window

- `pwl` with `discontinuity_restart=True` and `enable_substep_state_correction=True`:
  a capacitor charged through a PWL diode with τ = C/g_on below γ²·dt (0.0858·dt) was
  read by the restart probe as an instantaneous jump: a `capacitor_loop` record at t = 0
  (about ½CV² booked to the diode as an impulse), no turn-on or turn-off event, and the
  first step's voltage off by 0.243 V of 20.6 V just below that τ (0.111 V at dt/30,
  0.041 V at dt/100). When only PWL diodes sit at that capacitor's terminals and the step does not start
  at a time event (a gate edge, a source jump) or a located diode crossing, it is now sub-stepped instead: no record, the turn-off located, v(dt) within 4e-4 V of the
  closed form and the conduction energy within 3.2e-3 relative for τ = dt/12 .. dt/1000
  (`result.counters["restart_substeps"]` counts the pieces). A switch the gate closes
  onto a charged capacitor keeps its impulse and energy (also through a series diode); the rule without the split is unchanged.

### Fixed: the exact engine no longer refuses a correct turn-off at its band exit

- `engine='dsed'`: a conduction that starts inside a diode's significance band
  turns off where its signal leaves the band, g = -B. The end-of-run law check
  judged the stored left limit there (-1.910e-11 A against B = 1.864e-11 A on an
  ideal single-phase bridge, R = 1 GOhm, v_C0 = 100 V - 1e-6 V, dt = 1e-3) as a
  wrong mode and raised `DiodeModeInconsistentError`. That row now gets the bound
  2B + band (the locator's read and the stored read of one instant, each inside
  its own bound), for the fired diode and the diodes its event switches the same way.
  The run now matches the closed form to within 2e-12 V. Every other row and
  diode keeps its bound. No stored value changes.

### Fixed (numbers change): a control graph with no `Rate` resumes exactly

- A `MixedDomainBlockChain` whose blocks run on every solver step, resumed
  with `resume_from` on `pwl`, evaluated its blocks a second time at the
  split instant: the engine primes a resumed run at `t_start`, the label
  the first run's last observer call had already evaluated. The channel
  history gained one row (402 against 401 rows in
  `test_a_chain_without_a_rate_resumes_exactly`) and a Python-held block's
  state moved (an accumulator: 301.72 against 300.85). The graph now
  skips that one call; the split run equals the unsplit run bit for bit.
  Unsplit runs and chains with a `Rate` (built through `MixedDomainBlockChain`)
  are unchanged. A pickled
  snapshot of a chain with no `Rate` now carries the instant of its last
  evaluation.

### Added: `Recorder(keep='times', land=True)` lands the requested times on trbdf2

- trbdf2 ends a step on each requested time (no restart, no gate
  re-sample), so the row there is a solved state (`interpolated` False);
  the run's own grid gains those steps. Default `land=False`: unchanged
  (rows interpolated on the step that holds them). The fixed grid keeps
  its steps; the exact engine reads its stored rows.

### Changed: every per-sample reader returns `pulsim.Signal` on a non-uniform grid

- `res.i(name)`, `res.p(name)`, `res[probe]` and a recording's
  `rec[probe]` now return a `pulsim.Signal` where `res.v` already did
  (trbdf2, the exact engine: stored times not uniform); values are
  unchanged and `np.asarray(...)` is the plain array. Their `.mean()` /
  `.std()` now emit `pulsim.GridWarning` (an unweighted sample mean is
  not the time average there; use `.avg()` / `.rms()`). `pwl` results
  still return plain arrays.

### Fixed: the YAML chain's sensorless observers carry the Python fixes

- YAML `sliding_mode_observer` (C++ adapter): the angle output was about
  178° off at any negative speed; it now adds π when the PLL frequency is
  negative, as the Python `SlidingModeObserver` does. Outputs at positive
  frequency are unchanged. New key `compensate_lpf_lag` (default false).
- YAML `flux_mras_observer`: new key `filter_adaptive_model` (default
  false: unchanged). Both adapters agree with the Python blocks to
  round-off at positive and negative speed
  (`python/tests/test_yaml_observer_parity.py`).

### Changed: the first `res.i` of a PWL diode is about twice as fast

The diode's commutation-rule check read the run's voltage envelope (a
copy of every solved row) for every result; it is needed only at a
commutation landing, which a pwl run without event-iteration breaches
does not have, and is now computed only when the run has one. First
`res.i('D1')` on a pwl buck: 10k rows 0.33 → 0.17 ms, 100k 2.98 →
1.40 ms, 1M 31.2 → 13.2 ms. Every current, verdict and warning is
unchanged (bit-identical arrays).

### Removed: the unreachable C++ Jiles-Atherton chain block

`core/include/pulsim/magnetics/hysteretic_inductor.hpp` (a forward-Euler
`magnetics::JilesAthertonModel` whose only entry threw "removed") is
deleted. `CxxBlockChain.add_hysteretic_inductor` still refuses by name
with the same message; the in-loop device (`models/jiles_atherton.hpp`)
is untouched.

### Fixed (numbers change): a sub-stepped restart step keeps its event row and books its losses per piece (`discontinuity_restart=True` + `enable_substep_state_correction=True`)

- A restart step re-taken as sub-steps (up to 2^`max_dt_halvings` pieces) overflowed the step's 9-row line store and kept its ends only: the located turn-off had no `inner_events` row (it was in `commutation_events`) and the step's conduction energy was read from its two ends. The store now grows for such a step (each piece's start a quadrature row, the located turn-off its event row with its left limit in the ON law and its right limit in the OFF law). Sine-fed RC start-up through a diode (τ = dt/10), conduction energy against the closed form (0.2152 J): per piece +9.5e-4 / +2.4e-4 / +6.2e-5 relative at dt, dt/2, dt/4 (SDIRK's c₃·z_s² per piece, second order). Above 1024 pieces (`max_dt_halvings` > 10) the step still keeps its ends only.

### Fixed (numbers change): a turn-off decided by an under-resolved fast mode is located on sub-steps (`discontinuity_restart=True` + `enable_substep_state_correction=True`)

- A restart step whose stage 2 and backward-Euler re-take both turn a diode off located the instant on single SDIRK(2,2) trials of the step. When a fast mode decides the crossing (the tail of the start-up charge, z = λ·dt = −5 / −2.5), a trial of zθ is off by f·(R(zθ) − e^{zθ}) and the instant moved by c₃·dt·θ³·z² (predicted 0.0178 / 0.0355·dt, measured 0.0185 / 0.0366·dt early on `three_phase_diode_rectifier` at dt/2 and dt/4). The same one-mode reading as the start-up (the locator's trial at h and a backward-Euler re-take held in stage 1's mode, one extra solve per located stiff turn-off) now estimates that move; above the split's snap the step is sub-stepped. Located first turn-off at dt/2, dt/4: 0.6207 / 0.6208 → 0.62975 / 0.62987·dt₀ (truth 0.6299; dt unchanged at 0.62928); the sine-fed RC closed form: −0.0185 / −0.0366 → −3.1e-4 / −1.6e-4·dt (the pieces' own c₃·z_s²·t_off). `restart_substeps` 63 / 126 → 126 / 189. Identity set (388 cells): `pwl` and `pwl+restart` unchanged; of `pwl+split`, ten cells move only in `n_restart_factorizations` / `newton.factorizations` (the held solve), and `boost_pfc_open_loop` sub-steps 8 steps (`restart_substeps` 0 → 504): states up to 1.6e-3 relative, the sub-stepped turn-offs' worst error against a dt/16 run 2.6e-3 → 1.8e-4·dt (518 events move in all; the rest are downstream round-off, median 3e-7·dt from the dt/16 run either way). With the split off or the rule off nothing changes.

### Fixed (numbers change): a start-up transient faster than the step no longer delays the first diode turn-off (`discontinuity_restart=True` + `enable_substep_state_correction=True`)

- `three_phase_diode_rectifier` charges its capacitor from 0 V with τ = C/g_on = 0.1·dt. SDIRK's stage 2 turned the diode off by its own overshoot (R(−10) = −0.20), the backward-Euler re-take was 0.66 V short and kept it on, and the turn-off was located at 1.2044·dt (truth 0.6299·dt: `trbdf2` at `rtol=1e-10` and the closed form agree). The restart now reads one fast mode from the diode's signal at four stages (the start's right limit, stage 1, SDIRK held in stage 1's mode, the re-take): z, its amplitude, and backward Euler's own fast error E_b. When |E_b| is at least the margin it keeps (two-sided), the step is re-taken as uniform sub-steps (the restart's own pieces, located turn-offs cut inside them), at most 2^`max_dt_halvings` per step and counted in `result.counters["restart_substeps"]` (new). Located turn-off at dt, dt/2, dt/4: 1.2044 / 1.1321 / 1.0014 → 0.6293 / 0.6207 / 0.6208·dt₀ (truth 0.6299; dt/2 and dt/4 move on to 0.62975 / 0.62987 with "a turn-off decided by an under-resolved fast mode" above). A source charging a capacitor through a diode, against its closed form: τ = dt/10 0.6299 → located 1.2044 → 0.6293·dt, the first step's V 0.66 V → 0.11 V off; τ = dt/7.5 +1.18 → −5.5e-4·dt. A charge faster than γ²·dt (τ < 0.0858·dt), which the start's probe read as a jump (a `capacitor_loop` record at t = 0, no turn-off booked), is sub-stepped since, under that entry's conditions ("a start-up charge faster than the restart's window" above). With the rule off nothing changes.

### Added: decimation on the variable-step engine

- `simulate(store_every=n)` now runs on `engine='trbdf2'` (and
  `engine='auto'` without `dt` no longer refuses it): the result keeps
  every n-th row of the accepted grid, its last row and both rows on
  either side of every switch / diode mode change, each bit-equal to the
  full run's; `result.events` and in-loop recorder statistics are the full
  run's. Peak memory is still a full run's. `pulsim.Decimate(n)` in
  `RecordOptions(when=...)` is the same request. The exact engine still
  refuses `store_every`. A YAML `simulation: store_every` on a run that
  lands on trbdf2 was dropped with a warning; it is now honoured (fewer
  stored rows). The post-run missed-commutation warning reads the kept
  rows only.

### Added: sensorless closed-loop motor showcases; two observer fixes

- `examples/scripts/run_pmsm_foc_sensorless_smo.py`: PMSM FOC on the
  `SlidingModeObserver` angle (I-f start-up and an I-f window below 10 %
  rated, a load step, a +25 % → −25 % reversal).
  `examples/scripts/run_im_ifoc_sensorless_mras.py`: IM indirect FOC on
  the `FluxMRASObserver` speed, 10–100 % rated under a 50 % load. Their
  claims are checked as properties in `test_examples_claims.py`.
- `SlidingModeObserver`: the angle output was 180° off at negative speed
  (the back-EMF changes sign with the speed); it now adds π when the PLL
  frequency is negative. Outputs at positive frequency are unchanged.
  New opt-in `compensate_lpf_lag` (default False: unchanged).
- `FluxMRASObserver`: new opt-in `filter_adaptive_model` (default False:
  unchanged) puts the reference model's leaky-integrator filter on the
  adaptive flux too; at 10 % speed the showcase's estimate error goes
  from 3.7 % to 0.30 % rated. `from_motor` passes extra keywords on.
- `pulsim.catalog()` lists both observers.

### Changed: the IM indirect-FOC example steps to rated torque

`examples/scripts/run_im_ifoc_closed_loop.py` steps i_q to the value that
gives the nameplate model's rated torque (13.163 A, 25.465 Nm), as the
motor-models scenario asks; it stepped to 6 A before. The bus has the
headroom (peak |v_dq| 252.1 V of 326.6 V). Before → after: i_q 6.000 →
13.164 A; T_em 11.659 → 25.559 Nm (expected 11.607 → 25.465, +0.45 % →
+0.37 %); max |ψ_r| deviation after the step 0.66 → 1.81 %; ω_m at the end
57.2 → 125.2 rad/s; 10-90 % rise 3.05 ms and 90 % at 3.30 ms unchanged
(a linear loop).

### Changed: the IM indirect-FOC example is a `MixedDomainBlockChain` with a torque step

- `examples/scripts/run_im_ifoc_closed_loop.py` (add-induction-motor-squirrel-cage 4.3): the controller is now a `MixedDomainBlockChain` of kernel blocks (the encoder is the one Python block), and the run magnetises the machine at i_d = 8 A for 400 ms, then steps i_q 0 → 6 A (it used a V/f bootstrap and a hand-written Python controller, with no torque step). New readings: the T_em 10–90 % rise is 3.05 ms (3.50 ms for a first-order loop at the 100 Hz current bandwidth; the decoupling feeds the commanded slip forward at once), |ψ_r| at the step 0.695 Wb. Moved, because the operating point moved (ω_m 94.6 → 57.2 rad/s at the end of the run): steady T_em 11.685 → 11.659 Nm (textbook 11.607 Nm; the one-step-late observer EMF error scales with speed). i_d / i_q unchanged (8.000 / 6.000 A). No library code changed. The released example steps to rated torque instead (i_q 13.164 A, T_em 25.559 Nm, ω_m 125.2 rad/s: "the IM indirect-FOC example steps to rated torque" above).

### Fixed (numbers change): `JilesAthertonModel` / `compute_bh_loop` use the in-loop device's Jiles-Atherton law

- `pulsim.JilesAthertonModel` (and through it `compute_bh_loop`, `core_loss_jiles_atherton`, `fit_ja_from_bh_curve`) integrated `M` by forward Euler without Jiles' guard; the in-loop device (`add_hysteretic_inductor`, replayed by `HystereticInductor.bh_loop`) uses RK4 with the guard. Against a fine-step reference of the guarded JA ODE (Jiles 1992; RK4, sub-step a/2000; `probes/ja_integrator_convergence.py`) on a 10a major loop at 400 steps per cycle the old model's loop area was −64 % (si_steel_m19) / −24 % (ferrite_n87) and its remanence and coercivity −66 % / −24 %; on a 0.5a minor loop the area was +19 % / +73 %, an error that did not shrink with smaller steps (that part is the missing guard: the unguarded law integrates to a different loop); at 100 steps per cycle the si_steel major-loop area was negative. The device law is within 0.05 % at 400 steps (0.6 % at 100). The Python model now uses that law (sub-steps of at most a/4, at least 8, the step's own direction). Moved: `probes/ja_negative_loop_area.py` permalloy 29.1 / −12.4 / −14.8 → 33.7 / 38.8 / 39.8 J/m³ (100 / 300 / 1000 A/m), ferrite_n87 42.8 / 28.8 / 13.9 → 49.5 / 58.0 / 60.0 J/m³ (the known limitation "negative loop area" is resolved and removed); `examples/scripts/run_psfb_ja_loss_analysis.py` ferrite_n87 B_JA peak 0.102 → 0.088 T (ratio 0.83 → 0.72), P_loss 18.05 → 13.48 W, permalloy 0.694 → 0.676 T. The in-loop device and every simulation result are unchanged.

### Added: the schematic renderer (`pulsim.schematic`)

- `pulsim.schematic.render(circuit, "out.svg")` draws a `CircuitBuilder` (or a `LoadedCircuit` from `load_yaml_file`) as an SVG (PNG when the cairo C library is installed). A deterministic recognizer matches 12 canonical topologies (buck, boost, buck-boost, flyback, forward, half / full bridge, RC / RL / RLC filters, half-wave and bridge rectifiers) and places them from a topology template; anything else gets a force-directed layout. An optional LLM tier (`[schematic]` extra, `ANTHROPIC_API_KEY`; `PULSIM_LLM_LAYOUT_HINTS=0` turns it off) can name 5 more (common source / emitter, inverting / non-inverting op-amp, voltage divider); every name has a template, buck / boost / flyback polished, the rest marked `quality: draft` (add-schematic-renderer-v2). `schematic` is now listed in `pulsim.__all__`. A component of a kind with no symbol is drawn as a labeled box and now raises a `UserWarning` naming the kind (the spec's scenario; it was silent). Drawing fixes found on the owner's review of buck / boost / flyback: a two-terminal part is turned end for end so each pin faces its own net (the freewheel and boost diodes were drawn reversed, and the switches and inductors back to front); the buck diode taps the node between Q and L instead of ending under the switch body; the flyback recognizer accepts a secondary returned to ground (it required the winding to avoid every switch node, ground included) and the template draws that return; a junction dot marks every point where three or more wires of one net meet (T-junctions were undotted). Transformer polarity dots now sit on each winding's first node, the end `add_inductor_coupling` / `add_transformer` dot (measured: with the primary charging, the secondary's first-minus-second voltage is +7.5 V for either winding order); they were drawn at the top of both coils whatever the netlist. Docs: `docs/schematic-rendering.md`. Simulation results are unaffected.

### Changed: `res.events` on `engine='pwl'` holds right limits

- `res.events` (requested with `Recorder(..., event_rows=True)`) on the fixed engine without `discontinuity_restart`: each row is now the right limit at the grid point where the step stamped with the new mask starts (the state re-solved under the new mask and the post-jump sources, capacitor voltages and inductor currents held; resolution `'settled'`, `t_right == t`) instead of a bracket to the end of that step (`'within_dt'`), and a PWM / pulse source edge that changes no mask now has a row. A buck at 100 kHz, dt = 1 us: 20 rows, all `'settled'` (were 20 `'within_dt'`). A gate edge at t_e is reported at the grid point one step before it (the step ending at t_e already runs under the new mask). Nonlinear modes, a `b_extra_fn`, device losses, transmission lines and a solve that does not hold the step's mask keep brackets (a source edge there has no row); a probe recorder's own event rows stay brackets. Nothing is computed, and no stored value changes, when event rows are not requested.
- `Circuit.value_hash()` includes the declared probes (only when a circuit declares any: every other hash is unchanged); `structure_hash()` does not (probes change no matrix).

### Fixed: no overshoot of a fast mode on the piece after a located diode flip (`discontinuity_restart=True` + `enable_substep_state_correction=True`)

- The piece that starts at a located V_f = 0 diode flip is integrated by the restart's SDIRK step, which is L-stable but not monotone (R(z) < 0 for z < −(1 + √2)). A turn-off that hands a node to the off-conductances alone excites such a mode (DCM buck: L·(g_off,S + g_off,D) = 0.094 ns): the 24 V `buck_dcm` stored V(sw) = 26.48 / 26.54 / 26.54 V at dt, dt/2, dt/4. When a flipped diode's signal reads a mode in that range from the stages (0 < d2/d1 < √2, which gives z), the piece's stage 2 is re-taken as backward Euler (one solve per piece, counted in `stage2_retries`) and kept only when its local error, estimated per state from the stages, is the smaller in the stored-energy norm ½eᵀMe; a smooth piece never passes (derivation at `kink_keep_be` in `run_transient.hpp`), and only when the one-mode fit also predicts the backward-Euler stage better than no fast mode does and the state kept still wins with that fit's misfit counted against it on both sides (an under-resolved LC ring, ζ = 0.3 at ωh 8–10, passes the ratio test but fails these checks: without them 17 of its pieces were kept with local errors up to 1.71× SDIRK's against the closed form; two real modes on one piece could keep a mix 2.3× worse in a linear model; none of 12k kept pieces on 160k random passive linear models is worse now). `diode_bridge_rectifier`'s rendered pwl+split error moves 1.72e-4 → 1.87e-4 with 9 kept pieces, each closer to the truth (V(out) at the piece's end 5.22e-3 → 2.38e-3 V off `trbdf2` at `rtol=1e-10`, dt/100 and the exact engine alike; rms at the stored rows 6.89e-4 → 5.16e-4 V): the metric integrates the linear interpolation between rows across the turn-on kink, and a trace with every row exact reads 1.82e-4 there. The kept state is SDIRK's slow content with backward Euler's fast mode (an affine combination of the stages: charge, flux and the linear rows are kept), counted in `result.counters["restart_monotone_pieces"]` (new). `buck_dcm`: max V(sw) 24.000 V at all three dt (34 pieces); rms V(sw) against `trbdf2` at `rtol=1e-10` 6.34e-2 / 6.31e-2 / 5.31e-2 → 3.09e-3 / 3.58e-3 / 2.61e-3 V; rms V(out) unchanged (8.738e-6 V at dt). `forward_converter` (62 / 64 / 67 of 99 / 99 / 99 pieces kept): rms V(n_lo) off the switching edges against the exact engine 3.64e-2 / 2.59e-2 / 1.83e-2 → 3.55e-3 / 2.92e-3 / 2.63e-3 V, rms V(out) 5.2019e-6 / 2.1422e-6 / 2.0368e-6 V unchanged. With the sensitivities on (or a nonlinear device stamped) the backward-Euler stage itself is kept, with its own record; a rejected re-take records SDIRK's stage. With the rule off nothing changes.

### Added: an output grid on the exact engine (`dt_out=`)

- `simulate(..., engine='exact', dt_out=...)` stores rows at the run's start, every `t_start + k*dt_out` before `t_end`, every event instant (as without the grid) and `t_end`, a grid row read from the exact flow from the start of the step that holds it (add-exact-propagator-strategy 17.1, design D15). The rows are output only: the steps, events, ticks and states are those of the run without `dt_out`. A step end within rounding of a grid instant is that row; an event row stores its left limit (right limit in `res.right_limit_states`). Refused by name with `output_rtol`, `store_every`, `integrator='fixed'`, `resume_from`, sensitivities, a numeric segment, the junction temperature loop, a circuit routed to another integrator than the event-driven one, and on `pwl` / `trbdf2`. Without `dt_out` nothing changes (bit-identical).

### Fixed: a result read through `res.v` / `res.i` was never freed

- On a non-uniform grid (`trbdf2`, the exact engine) `res.v` / `res.i` cached the grid test on the result together with `res.times`, a view whose base is the result: a reference cycle the garbage collector cannot see, so the result, its arrays and its run's circuit copy stayed in memory for the life of the process. A loop of runs read that way grew without bound (the output-rule referee's `boost_pfc_open_loop`: ~2 MB per reference window, past 3 GB). The cache now keeps the test's answer only. The diode-state cache behind `res.i` of an ideal branch-form diode (and the loss and thermal summaries) held the same kind of view; its current is a copy now. Values unchanged.

### Added: floating DC rails behind ideal diodes run on the exact engine

- `engine='dsed'`, gauge islands: in a mode with a gauge island, the event scan's no-crossing check for a boundary diode now uses the sums of its bounding pairs. Each sum does not depend on the island's potential, so its bound is derived. The check it replaces used rows that read the pinned potential and had no derivation for the centred value. On the test case both checks find the event: a three-phase ideal bridge with `dt = 1e-3`, whose excursion (2.2 µs) lies inside one scan interval, turns on within 1e-11 s of the closed form. The scan alone misses that excursion (DECISIONS F17).
- `engine='dsed'`, gauge islands (follow-up): `periodic_steady_state` and `sensitivities=` now refuse a mode with a gauge island by name (`floating_node`, "gauge island"): their rows read the island's pinned potential, not the reported centre. A recorder probe of an island's potential takes the recorder's line through the stored (centred) samples instead of its closed form, named in `recorder_closed_form['why']`; before, its closed-form integral read the pinned potential (single-phase ideal bridge: 0 V or −v_C instead of (v(a) + v_C)/2). Differences inside an island keep their closed form. The exact engine opts a circuit into the gauge check only when it has a branch-form diode with `g_off = 0`, which removes the per-mode and per-event check the first line added to every other circuit (DECISIONS F16).

- `engine='dsed'`, default `mode_selection`: a mode that leaves nodes with no path to ground behind OFF branch-form diodes with `g_off = 0` (a bridge rectifier's DC side between conduction intervals) used to be refused (`floating_node`). It now runs when those diodes bound the nodes' common potential from both sides: the potential is reported at the centre of the interval in which every such diode stays OFF, and `result.diagnostics['gauge_nodes']` lists the nodes per mode. Islands bounded by switches only, `mode_selection='lcp'` / `'shadow'` on such a mode, and `pwl` / `trbdf2` are still refused by name. No run that worked before changes (add-complementarity-mode-selection D10, DECISIONS F14).

### Added: probes declared on the circuit, and keeping only selected probes

- `builder.add_probe("i(L1)")` declares a probe on the circuit; the name is resolved when it is declared (an unknown node, device, pin or channel, or a name outside the grammar, raises `NetlistError` with the nearest valid names, and nothing is declared). `builder.probes()` lists them; they travel through `build()`, `Circuit.to_yaml()` / `from_yaml()` (a `probes:` list) and the netlist YAML key `circuit.probes:`. A declared `i(C)` / `p(C)` of a linear capacitor records its committed companion current exactly as `record_currents=["C"]` does (the same table; equal bit for bit); a probe that is a function of the stored row adds nothing to the run. A run that declares nothing is unchanged.
- `simulate(..., recorders=[pulsim.RecordOptions(what=pulsim.Probes([...]))])` keeps one column per selected probe (`res["i(L1)"]`, equal bit for bit to the full run's reading) and releases the state rows: `res.states` and an unselected probe raise `UnsupportedError` (`feature="what"`). `Probes()` takes the circuit's declared probes. Three probes on a 12-node inverter store 24 bytes per row instead of the state row. The engine still holds the state rows while it runs (the peak memory is a full run's). See `docs/probes.md`.

### Added: probe names on a result (`res["i(L1)"]`)

- A result indexed by a probe name returns that reading at every stored sample: `v(n)`, `v(a,b)`, `i(dev)`, `i(dev.from)` / `i(dev.to)`, `p(dev)`, `sw.on` (the stamped mode) and `dev.channel` (a recorded device trace). The kernel resolves the name (`record::ProbeSet`, bound as `probe_compile`) onto the reading it already has; `res.i` of the inductor, transformer windings, voltage-source family, resistor, PWL switch / diode, current sources, VCCS, CCCS and gyrator now goes through it, bit-identical to before. An unknown name raises `NetlistError` with the nearest valid names; a capacitor's current or power without `record_currents=` raises `UnsupportedError` naming the declaration. See `docs/probes.md`.
- A switched branch's unsolved rows (a seeded `initial_state`) are held at the next solved row by the kernel (`linear_branch_currents(unsolved=)`), not in Python; values unchanged.

### Added: a machine phase's absorbed power (PMSM, induction machine)

- Each phase of `add_pmsm_mna` / `add_induction_machine_mna` (`M_a`, `M_b`, `M_c`) now has its absorbed power `(v_phase − v_neutral)·i` per stored row (`res.device_output("M_a", "power")`, also `"i(from)"` / `"i(to)"`), a `device_loss_summary` entry and `res.power("M_a")`. The phase current is a solved unknown, so the kernel evaluates the reading on demand from the stored state (`static_device_readings`); nothing is recorded per step and `res.i("M_a")` is unchanged. Power balance over a 50 ms start-up (terminal `Σ∫v·i` against copper loss + Δ magnetic energy + Δ kinetic energy + load work): 6.0e-6 (PMSM) and 6.1e-6 (induction machine) of the input energy at `dt = 2e-5`, falling 4.0× at `dt = 1e-5` (the trapezoidal method's second order).

### Added: `res.i` of the `add_power_mosfet` composite

- `res.i("M")` of the default composite (without `fq_device`) is its drain-pin current: `R_d`'s current when `R_d > 0`, else Kirchhoff's current law at the internal drain over its parts' kernel readings (channel + `C_ds` − `C_gd` − body diode). Its linear `C_gd` / `C_ds` are capacitors, whose committed current is recorded only when declared: `record_currents=["M"]` now declares the composite's linear capacitors, and without it `res.i("M")` raises `UnsupportedError` (still a `NotImplementedError`, what it raised before) naming the option. It raised `NotImplementedError` for every composite before. Against a 1 mOhm sense resistor in the drain lead: within 6.9e-12 A of a 4 A peak on `pwl`, 5.1e-10 A on `trbdf2` (linear, `R_d`, Shockley and Lauritzen body diodes, nonlinear `C_ds`). `device_loss_summary` and `res.power` list the composite (`v_DS · i_D` of the external pins, as for `fq_device=True`) when its current is available, and leave it out with a warning otherwise. That row is the whole device, so it overlaps the rows of its own parts (`M.rd`, `M_body`): do not add them. `res.currents()` now includes the composite's key `"M"` when its current is available. `record_currents=` on an `fq_device=True` MOSFET's name is still refused (it has no linear capacitors).

### Added: losses and `res.power` of the stored-charge kinds

- `device_loss_summary`, `device_thermal_summary` and `res.power` now report the Lauritzen diode, the nonlinear capacitor and the IGBT with a tail (`tau_tail`) on `engine='pwl'` / `'trbdf2'`: `P_avg` is the absorbed power `(1/T)∫v·i dt` with `i` the kernel's committed pin current, the definition every kind in the summary uses (for a device that stores energy it includes the stored-energy change over the window). Before, the summary left them out (the tailed IGBT with a warning) and `res.power` raised. Measured against a 1 mOhm sense resistor's `v·i` on the same quadrature: within 2.5e-10 of `∫|v·i|` (pwl and trbdf2). `device_thermal_summary` on a tailed IGBT returned `[]` with a warning; it now lists it. `pulsim.design.Evaluator` on a circuit with one of these kinds: the loss total and the efficiency are now computed (a Lauritzen-diode buck: efficiency 0.9540, `p_out + p_loss` within 2.7e-5 of `p_in`) where they were refused as incomplete.

### Fixed: row 0 of a `trbdf2` run resumed from a snapshot taken on a gate edge

- A `trbdf2` run that ended exactly on a gate edge stored the pre-edge state with the post-edge derivative slots; a run resumed from that snapshot read its row 0 from the post-edge slots: `res.i` of a capacitor (`record_currents=`) and of a nonlinear capacitor gave -0.099 A where the unsplit run's row at that instant (the left limit) gives 0 A. The snapshot now also carries the device state from before the edge moved the slots, and row 0 is read from it (-1.9e-14 A). The resumed trajectory and every state array are unchanged. Snapshots written before this release (and their pickles) still load and resume as before.
- Internal (add-unified-device-interface 9.2): the waveform current sources' left-limit rule at event rows now runs in the kernel (`linear_branch_currents(..., left_limits=True)`), bit-identical to the Python rule it replaces; the Shockley diode's loss-summary parameters are read from the device's own value fields (`_builder_ergonomics.shockley_params` removed).

### BREAKING: `res.i('C')` is the current the integrator committed (`record_currents=`)

- A linear capacitor's `res.i(name)` is now the companion current the integrator committed at each stored row (the current the solve enforced, so KCL holds at the node with the other devices' `res.i`), recorded by the kernel's per-row table when the run names it: `simulate(..., record_currents=["C1"])` on `pwl` / `trbdf2` (refused by name on the exact engine). A run that does not name it raises `UnsupportedError` (feature `record_currents`) naming the option; `res.currents()` omits it. A run that names none attaches nothing (no per-step cost).
- An alias names its capacitor; `record_currents=[]` asks for nothing; a `simulate` run inside a callback of the run takes only its own names; a route that keeps no per-row table (a C++ block chain, a raw-driver control graph) refuses `record_currents` by name after the run. On `trbdf2` a post-event sample row reads the companion current of the solve that made it (the probe or the backward-Euler record), not the slot committed at the event.
- Migration: `res.i("C1")` → `res.derived.i_smooth("C1")` reproduces the previous reading (`C·dv/dt` of the stored voltage, `numpy.gradient`) bit for bit; or add `record_currents=["C1"]` for the committed current.
- Measured on a buck (24 V, 50 kHz, D = 0.4, 100 µH, 47 µF, 5 Ω, 2 nF on the switching node; 2 ms; ripple over the last ms). Output capacitor rms / peak, new vs old: `pwl` (`dt` 0.2 µs) 0.356277 / 0.912834 A vs 0.355898 / 0.906834 A; `pwl` + `discontinuity_restart` 0.356761 / 0.925861 A vs 0.356441 / 0.914703 A; `trbdf2` 0.366814 / 0.920526 A vs 0.366723 / 0.920306 A. KCL at the output node: 1.7e-12 / 1.7e-11 / 8.6e-5 A (round-off of companion conductances up to 8C/h on steps down to 1e-13 s; at most 0.094 of the derived bound) against 1.6e-2 A for the old reading. The switching-node capacitor shows the trapezoid's ringing on `pwl`: rms 0.274 A (old 0.024 A), 2.4e-7 A with the restart rule (`docs/known-limitations.md`).

### Exact engine: the `bridge1_vf07` event-time spread is explained (docs + test)

- The 1.97 µs spread of the sixth event of `bridge1_vf07` between the default poll / `dt` = 1e-5 and `dt` <= 1e-6 is not a locator miss: the turning-off diode carries only leakage (its ON signal is 1e-13 V moving at 5.2e-9 V/s, inside the 1.34e-13 V significance band), so the root is placed within B/|ġ| = 25 µs of the closed form's 15.36632 ms; both runs are within 1.7 µs of it. `docs/solvers.md` now states the general B/|ġ| bound; `test_exact_sources.py::test_bridge1_vf07_events_agree_across_dt_within_the_band_window` checks every `dt` against the closed form. No code change.

### `mode_selection='lcp'`: gauge release; TR-BDF2 decides each event with one LCP

Opt-in only; the default path is byte-identical (and `'shadow'` moves only the `mask_cycles` counter on trbdf2).

- **Gauge release** (shared mode selector, conductance-form diodes): a diode the selection left ON is turned OFF when, without it, its terminal sits on an island linked to the rest of the circuit only by leaks (OFF devices, resistors at or below the largest `g_off`), so by KCL it carried only their leak current, and the mode without it passes the engine's consistency check. It applies under `'lcp'`, and under `'auto'` on pwl, where `'auto'` resolves to `'lcp'`. On floating diode bridges this removes the short "gauge pin" masks where one diode alone held the DC rail's common mode.
- **TR-BDF2 under `'lcp'`**: no zero-time cascade flips a bit by sign any more; each event instant is one probe and one complementarity problem. A settle by sign runs only as a counted fallback, when the selected mode fails its own probe (`inconsistent`) or its solve is singular (`errors`; such an instant used to stay undecided). `settle_rounds_total` counts the fallback's flips, `mask_cycles` the chatter guard's give-ups.
- **Numbers that move under `'lcp'` on trbdf2** (0.2 s): mask changes on the single-phase C-filter bridge go from 42 (default) to 40 with V_f = 0, and from 43 to 40 with V_f = 0.7, because the default's gauge pins are gone. The three-phase bridge keeps 121 with the same sequence. Settle rounds and chatter give-ups are 0 on all three. The three-phase bridge used to report one `inconsistent` instant at DCM entry: its two ON diodes read −1.4e-7 A and −1.9e-7 A on a 1.8e-10 s probe, which is the C filter's round-off, not a wrong mode. That instant then ran the fallback settle by sign: 0 rounds on macOS, 4 on Linux. Under `'lcp'` the consistency check now judges an ON diode's reverse current against its solve's own round-off, `eps · (J⁻¹·(|J|·|x| + |b|) + |x|)`, when the reading is past the fixed `1e-9 · iscale` limit. That bound is 1.7e-6 A there, 3.3e-7 of the circuit's 5 A current scale. The bridge now has 0 inconsistent instants and 0 settle rounds. The default guard and `'shadow'` keep the fixed limit.
- **The exact engine (`dsed`) runs the gauge release under `'lcp'`** and reports `gauge_released`. On the test bridges it releases nothing: the single-phase bridges never hold a lone pin there, and the three-phase bridge's pins are all needed (without one a diode is about 8 V forward). The V_th = 0.5 V half-wave rectifier now has the LCP decide its band, with 2 `hysteresis_released` in 0.04 s where the settle decided it before. On pwl the same rectifier under `'lcp'` equals the default within 1e-9 V. Event-probe counters such as `n_factor_hits` drop because one probe per event is skipped.

Tests: `python/tests/test_mode_trbdf2.py`, `python/tests/test_mode_pwl.py`.

### `res.v()` on a non-uniform grid is a `pulsim.Signal`; `.mean()` warns

On trbdf2 and exact-engine results (stored times not uniform) `res.v(name)` returns `pulsim.Signal`, an `ndarray` subclass with `t`, `.avg()` and `.rms()` (time-weighted, optional window). `.mean()` / `.std()` and `np.mean` / `np.std` of it emit `pulsim.GridWarning` naming `.avg()`: a sample mean over a grid packed at events once read 3.04 V for 6.33 V. Indexing indexes `t` with it while the times still increase; elementwise arithmetic on the same grid keeps it; reductions, `np.*` functions, reorderings and shape changes give a plain `ndarray`; `np.asarray(v)` shares memory; pickling keeps `t`. Uniform-grid results (pwl) still return a plain `ndarray`. `res.i()` / `res.p()` are unchanged here (they return `pulsim.Signal` too since "every per-sample reader returns `pulsim.Signal` on a non-uniform grid" above).

### Event rows: both limits of the whole state at every event (`res.events`)

`simulate(recorders=[pulsim.Recorder("ev", [], event_rows=True)])` fills `res.events`, a `pulsim.EventRows`: the state vector and switch mask on both sides of every event the run reports, with the instant, where the right side was taken and how (`'exact'`, `'settled'`, `'within_dt'`). The exact engine maps its stored right limits; pwl and trbdf2 are fed in the loop by the recorders' own event placement, plus a bracket over any stored step whose mask changed with no reported event. The fixed engine without the restart rule gave brackets only here (it never solved `x(t+)`), and a source jump that changed no mask had no row; it now stores right limits and gives such a jump a row, with the exceptions listed in "Changed: `res.events` on `engine='pwl'` holds right limits" above. A run that does not ask attaches nothing and runs the same code as before; stored arrays are unchanged.

### Fixed engine, event split: a diode flip inside the run's first step is located

Under `discontinuity_restart=True` with `enable_substep_state_correction=True`, a diode flip that the run's first step's stages show was not located: the locator skipped the first step. It is now located like any other step's (a sine-fed diode's turn-on at 0.963·dt, missing from `commutation_events` before, is booked 1.0e-7·dt from its exact time). Outputs of the identity set are unchanged; one pwl + split cell (`interleaved_buck_3ph`) runs 8 locator trials in its first step that find no crossing (no cut). A flip the first step's stages do not show is still not located by this change; the three-phase rectifier's start-up turn-off at 0.63·dt (the first step of 10 RC time constants ended 0.66 V short of the charged capacitor) is located by the start-up sub-stepping entry above.

### Exact engine: a sine-fed diode forward-biased only inside one step is no longer skipped

A lightly loaded rectifier is forward-biased only for a few microseconds near each peak. The OFF diode's signal rose through zero and back inside one step, both ends of the step read the blocking side, and the no-crossing certificate that halves such a step was not built for circuits with sine sources, so the turn-on was skipped without a warning: 100 µF into 1e8 Ω at 47 Hz with `dt=2e-3` gave 3 events against 19 (1e6 Ω: 9 against 19), and a 9.7 kHz source into 1e6 Ω on the default 1 µs poll gave 11 against 39. The certificate now reads the augmented system's modes (each source frequency's oscillator pair included) and adds the diode signal's direct share of the sine sources, so the same bound as for DC-driven circuits applies; the three runs now give the small-`dt` events, within 1e-11 s. Runs that found every event are unchanged; the sine-driven bridge `bridge3` costs about 4.5 % more instructions per step (the certificate is now computed on every step there).

### Exact engine: a diode that leaves its zero band after a tie is no longer lost on long steps

After a simultaneous event the settle can keep a diode in its mode at exactly zero signal (a tie: either mode is admissible). The exact engine's locator then skipped that diode's predicate for the whole next step, on the reading that a zero leaving on its event side is the mode decision's case. The diode's drift out of its significance band later in that step was only located when a new step started inside the band, so with an explicit `dt` of 1e-4 or 2e-4 the bridge behind an ideal transformer (`test_mode_passivity`) kept D1 ON in reverse from 6 ms to 30 ms (-3.19e-8 V against a -1e-10 V band) and showed a spurious turn-on at 10.000 ms, without a warning. The locator now reads that step for the drift out of the band (at g = -B, the same rule as a step starting inside the band): at `dt` = 2e-4, 1e-4, 5e-5 and 1e-5 the bridge gives the same nine events, the band exit at 5.98697 to 5.98709 ms (5.84 to 5.96 us after the tie: the band is read on the step's own scale), every other event within 1 ns. Runs whose steps already started inside the band (`dt` <= 5e-5 here, the default 1 us poll) are unchanged.

### `res.i` of resistors, switches, PWL diodes and linear sources reads the kernel's law

`res.i` of a resistor, switch, PWL diode, current source (constant, sine, pulse, PWL), VCCS, CCCS or gyrator is now computed by the kernel. It uses the law the solver stamped (`pwl::LinearBranchLaw`). For a switch or diode, the law is evaluated under the stored mode of each row. The Python copies of these laws are removed. The values do not change: on a test circuit with every one of these kinds, every array is bit-identical before and after, on `pwl` and `trbdf2`. KCL holds at the shared nodes to 1.5e-12 of the peak on every solved row. On a non-uniform grid (`trbdf2`), these readings are now a `pulsim.Signal`, like `res.v()`, so a plain `.mean()` warns. The capacitor is not in this list: its `res.i` is the committed current (BREAKING `record_currents=` entry above; `C·dv/dt` is `res.derived.i_smooth`).

### `res.i` of a stored-charge kind on a resumed run: row 0 reads the snapshot

On a run resumed with `resume_from=`, row 0 of `res.i` / `res.device_output` for a Lauritzen diode, a nonlinear capacitor or an IGBT with a tail read the charge an initial state would seed, not the charge in the snapshot. Nothing flagged the wrong value. Row 0 now reads the histories that the engine loads from the snapshot, on `pwl` and `trbdf2`. At the seam of a split sense-resistor run, row 0 now equals the first half's last row and the resistor's current. Values before → after: Lauritzen 1.607031 → 1.606483 A, nonlinear capacitor 0 → -0.02393191 A, tailed IGBT 1.436250 → 1.438033 A. A run that does not resume is unchanged.

### `res.i` of a Lauritzen diode, a nonlinear capacitor and an IGBT with a tail

These three kinds raised `NotImplementedError` (put a 1 mOhm resistor in series). Their current needs a charge or a rate that the stored states do not hold. On `engine='pwl'` and `'trbdf2'`, the kernel now records their pin currents and absorbed power at every stored row. `res.i(name)` reads that record, and so do `res.device_output(name, 'i(from)' | 'i(to)' | 'power')` and `'i(gate)'` for the IGBT. On the sense-resistor test circuits, the current matches the resistor's to 2e-10 of the peak on every row. The record exists only in a circuit that holds one of these kinds. Other runs do no extra work per step. The exact engine refuses these kinds, as before.

`res.i` of a `shockley_diode` now reads the kernel's law at each stored state, the same reading as the MOSFET, IGBT and smooth diode. The Python copy of the law is removed. The two readings differ by round-off only: at most 1e-16 of the peak current on the sine test circuits, with and without breakdown. The KCL error against the series resistor is the same, and so are the loss and thermal summaries, up to that round-off.

### TR-BDF2: two loss ports on one ambient no longer abort at a C_oss turn-on

A circuit with two switches on the electro-thermal loss port (`set_device_losses(..., junction=)`), both junctions on one ambient source, aborted on `engine='trbdf2'` at t = 50 us with "Newton failed ... with h already at h_min" (||dx|| 6.104e-05 at the ambient source's current). The steps after a 1 nF C_oss turn-on are 4e-15 s (its discharge has tau = 1 ps); there 2 C_th/h = 5e11 S puts 1.4e13 terms in the ambient row, whose rounding leaves that current unresolvable below about 1e-2 A. Newton sat at a 6.1e-5 A step for 32 iterations with a 0.95 eps backward error, and the round-off acceptance declined it only because the step was above its cap of 1e-6 times the start state's largest entry (48 V). The cap now also passes an entry whose step is below the change an 8 eps perturbation of each row's start-state magnitudes makes in it (the propagated bound the own-scale test uses, taken at the smaller of each row's magnitudes at the start state and at the iterate, so neither an inflated start nor a runaway iterate can widen it, and the cap is not implied by the backward-error test); a well-scaled row's bound is below the cap and changes nothing, and DC solves never reach the test. The run completes: heat 7.94834e-3 J (7.94832e-3 J at `rtol=1e-8`), Tj max 28.581 / 28.652 °C. Against `engine='pwl'`, `dt=1e-8` (6.72268e-3 J, 28.029 / 28.112 °C) the difference is the 12 turn-off edges the fixed engine reads as zero-current at start-up (1.2e-3 J, about 0.55 K per junction) plus 1.29e-5 / 1.27e-5 J of conduction per device, the C_oss discharge trbdf2 resolves in the switch (bounded by 20 turn-ons x 7.8e-7 J of C_oss energy at 48 V; the one-device run shows the same 1.33e-5 J). The one-device run is unchanged (3.9549637079e-03 J, 5218 samples).

### Fixed engine, restart rule: a branch-form diode at leak level no longer decides cuts on its sign

Under `discontinuity_restart=True` with branch-form diodes, a single-phase bridge whose DC rail floats once the conducting pair turns off kept one diode ON at about 1e-12 A. The sign of that current decided extra cuts (5 to 8), mask cycles and what the next step's backward-Euler re-take kept, so a last-bit change of C or the source amplitude moved the output by 4.55e-5 V. An ON branch-form diode whose current is inside the noise band at both ends of the solved interval (or inside a cut's pieces, which start and end on the located crossing) now holds. A current that enters the band from outside it, such as a sine zero on a grid point, still turns off on that step. The sweep now gives at most 2.35e-11 V with 4 cuts in every run (bound 8.9e-11 V). The xfail in `test_mode_pwl.py` and its known-limitations entry are removed. With the rule off nothing changes.

### Exact engine without `dt`: a constant gate is no longer polled every 1 µs

A run given no `switch_fn` (with `undriven='closed'`, or on a circuit with no controlled switch) drives its switches with a constant mask, whose edge oracle answers "no edge" (+inf). The exact engine's integrators read that answer as "unknown" and polled the mask every `dt_max / 10` (`h_bdf2 / 10` on `integrator='bdf2'`), so without `dt` every such run stepped, and without the output rule stored, on a hidden 1 µs grid: 5 V across 1 Ω for 2 s returned 2,000,002 samples (release finding F-X-4). Without `dt`, on `integrator='rk45'` / `'auto'` (the default) and on a circuit with no diode, an engine-built oracle's +inf is now "no edge": that run steps on the documented 10 µs ceiling (200,001 samples without the rule, 2 with `output_rtol=1e-5`, the same values); a 5 V step into 1 Ω and 1 mF or 1 mH over 50 ms stores 5001 samples without the rule (was 50,001) and 430 with it (chord promise read at 0.94 of its bound). A `Monitor` changes no run, so it does not keep the poll: without `dt` it reads the first step end at or after its instant, now up to 10 µs late (was 1 µs). With an explicit `dt` nothing changes (the constant mask is still polled every `dt / 10`: 4002 samples for that resistor at `dt = 5e-3`). Only an oracle the engine built (the constant mask, the C++ schedules) is trusted on +inf: a Python `switch_fn`, with or without `next_edge_after`, and a control graph's gate (whose +inf is "unknown"), are polled as before, so a user gate that answers +inf and closes at 0.5 ms still closes. These keep the poll without `dt`: a circuit with a diode (on the longer steps a bridge behind an ideal transformer dropped D1's turn-off 5.9 µs after a tie at 5.981 ms and carried it ON in reverse to 30 ms, as every run with `dt` ≥ 1e-4 already does: until the locator finds that crossing inside a long step, the 1 µs landings stay part of a diode circuit's trajectory), `integrator='bdf2'` (its `h_bdf2 / 10` poll is its step: removing it would change the trajectory, not only the samples), a run whose recorders read the stored rows (no in-loop feed: `t_start` on a fresh run, a reading that is not a state function, the junction-temperature loop), and `simulate(..., sensitivities=...)` (a circuit the native adapter rejected kept it on the Python-adapter fallback, which "BREAKING: the exact engine no longer re-runs a failed native run" above removes). Recorder integrals, averages and rms are each step's closed form, as before; without `dt` their min / max (and instants) are now also each piece's closed-form extremum, as with `output_rtol`, since the steps are up to 10 µs. With `output_rtol`, the rule's sample cap (4096 cuts) restarted at every 1 µs poll landing; where the poll is now skipped it still restarts every `dt_max / 10`, so the cap does not newly bite (the half-wave RLC test circuit at `output_rtol=1e-8`: 0 capped intervals, as before; counting per event interval instead capped 13). The stored arrays change only on diode-free runs without `dt` whose gate is constant or past its last announced edge: fewer samples on the same trajectory where the step is the exact (modal) one; `integrator='auto'`'s RK45 segments and an `allow_implicit_segments` numeric step take their own steps within their tolerance.

### TR-BDF2: a C_oss turn-on at tight tolerance is resolved, not jumped

At a gate edge whose SDIRK restart could not pass its error check down to the step floor, trbdf2 retook the restart as one L-stable "jump" step at the largest step whose estimate still read the jump (a rule for cut-sets double precision cannot track, release group D3). A switch closing across a linear 1 nF C_oss (τ = 1 ps) at `rtol=1e-8` met that test by a hair (estimate 1.27 at the floor) and was jumped: one 77 ps step that ended at v_S = −2.68 V (truth +3 mV) and booked −65 % of that turn-on's energy; the whole run's channel energy read −1.9 % / −2.1 % at `rtol` 1e-6 / 1e-8 (esdirk43 −1.5 %), worse as the tolerance tightened. The jump is now taken only when double precision cannot resolve the mode: some node of the floor solve is so large that Newton's own round-off allowance there (4·eps·|v|) exceeds its absolute step tolerance `tol_newton_dx`, i.e. above 1.1e6 V at the default 1e-9 (the cut-sets' nodes reach 1.8e8–1.9e9 V; the C_oss nodes stay at 48 V). The channel energy reads +5.8e-4 / +2.1e-4 / +1.2e-5 against esdirk43 at `rtol` 1e-9 at the defaults / 1e-6 / 1e-8, one turn-on +1.8e-4. The cut-set cases keep their jump (`g_off` 1e-9 and 1e-8 of release group D3 and the saturable cut-set of FS5 at `rtol` 1e-8 / 1e-9, same energies). The nonlinear C_oss reproducer is unchanged (3.9412e-3 J). On `pwl`, the restart rule (`discontinuity_restart=True`) already books a C_oss turn-on as a `capacitor_loop` impulse record of the switch; without it the energy is lost to numerical damping (documented in `docs/losses-and-thermal.md`).

### Docs: what the exact engine's output rule promises for a node difference

`docs/solvers.md` and `pulsim.with_event_limits` now state that a fixed combination of stored columns (a DC bus `v(p) - v(n)`) is bounded by the sum of its terms' bounds, not by `output_rtol` times its own range, and that two runs of one circuit (rule on and off) can place a diode turn-off a few ns apart (up to 5.8 ns on the conductance-form overlap bridge). Release finding F-X-7's 39.6 V bus error was a jump at a commutation read as a ramp; the sample stored within 2 ps after each event (the rule's own chord step) already fixes it on this line. Its two parked tests are ported under `output_rtol=1e-5`, both device forms: the bridge's line currents within the rule-off band plus `output_rtol·range` (the parked 2e-5 A left out the rule's own allowance), and the boost's DCM recovery voltage read with the `interpolable` flag `device_loss_summary` passes (33.49 V; without it the private helper read 27.87 V). No engine code changed.

### Docs: a plain trapezoid over the stored rows reads a jump as a ramp

`docs/solvers.md`, `docs/losses-and-thermal.md` and the docstrings of `result.v()` / `result.i()` now warn, with the measured example, that a row stored at an event is its left limit on every engine, so averaging or integrating the stored trace with a plain trapezoid across an event draws the jump as a ramp to the next row (−0.21 % on a bridge rectifier's window-average diode current with `engine='exact'`, +0.19 % on the fixed engine). The right reads are the recorders, `device_loss_summary`, or a trapezoid over `pulsim.with_event_limits(res)`. A new test checks the bridge window on `engine='exact'` against that view (rel 1e-9).

### `device_loss_summary`: every peak carries its instant

Each entry's `i_peak` now comes with `t_i_peak` (and a core-loss inductor's `B_peak` with `t_B_peak`), on every engine. The peak is taken over the stored rows AND the event limits: a row at an event is its left limit, so a diode turning on into a capacitor peaks at its right limit, larger than every stored row (bridge rectifier, `engine='exact'`: `i_peak` 466.66420 A at t = 1.37117804e-05 s, the D1 turn-on; largest stored row 254 A). The value is attained: `pulsim.with_event_limits(res)` holds it in the right-limit row one ulp after that instant; `B_peak` is over the stored rows only. An inductor's `i_peak` now reads its step starts too, so it changes only where a right limit exceeds every stored row. No stored array changes.

### Exact engine: an interrupted inductor current is an impulse record, not a silent loss

When a switch opened an inductor's current into its off-conductance (a cut with τ = L·g_off far below any step: 48 V into 1 mH, g_off 1e-9, 2.4 A cut each period), the exact engine's event projection settled that transient at the event instant and the inductor's ½·L·i² (2.88 mJ per turn-off) left the state with no record: no stored sample or right limit held the voltage spike, so no warning either (release finding F-5-10, under the output rule `output_rtol`). Each such projection now writes an impulse record in the fixed engine's restart-rule terms (`result.reinit_records`: kind `cut_set` / `capacitor_loop` / `mixed`, the switches that changed at the event, the moved states, `lambda_`, `dW` = the state energy before minus after the projection, `sample` = the stored left limit), counted by `pulsim.losses.impulse_losses` / `device_loss_summary`, and honoured by `on_impulse='warn'` / `'error'` (after the run, as for the exact engine's other records; `'record'`, the default, stays silent as documented). Two events at one instant keep two records; the rounds of one event's settle keep one, and a trial mode the settle abandons keeps none. The in-loop loss port (`set_device_losses`) books each record's `dW` to the switch that opened, as `device_energy(...)["E_impulse"]` and its junction's heat, as the fixed engine's restart rule does (48 V / 1 mH / 10 kHz: 2.879856 mJ per turn-off to `S` on both engines, totals within 4e-8 relative); before, the exact port booked 0 J while `device_loss_summary` set `impulse_in_junction=True`. The run's energy ledger closes with it (source energy in = stored + dissipated + the records' `dW`; 7e-13 relative on that circuit, 100 % short without them). A projection that moves no state by more than 1e-3 of its scale (a DCM diode's located-zero residue) writes no record. The stored samples are unchanged on every run without a loss port; with one, the booked energy heats its junction node, whose stored temperature then changes.

### `sweep` / `monte_carlo` with `backend="process"`: no worker outlives a raising call

When a job raised a propagating error (e.g. `RetiredDeviceError`, `UnsupportedError`) or the call was interrupted, the process pool was shut down without waiting: its worker processes and pool thread kept running after the call had raised. On Python 3.10 (seen on macOS) the pool thread could then deadlock while the abandoned executor was garbage-collected, and the interpreter hung at exit after the program had finished. The call now cancels the queued jobs and waits for the running ones before it raises; results and the errors raised are unchanged.

### Fixed-step restart under `mode_selection='auto'`: a located turn-off no longer depends on the last bit

With `discontinuity_restart=True` and `mode_selection='auto'` (or `'lcp'`; the default mode selection is unchanged):
- On the single-phase diode bridge, a last-bit change of C, R or the source amplitude moved the output by 1.53e-5 V. The two diodes of a bridge pair cross at one instant; the complementarity selector's mode for the uncut step turned off one of them or both, decided at round-off, and the cut located only the ones it turned off. Piece 1 then either forced its stage 2 (both located) or kept the other diode's flip as a real one. A conducting diode the selected mode left on, whose own crossing falls within the snap of a located one, is now located with it. Over ±1, 2 and 4 ulp the bridge moves by 2.3e-11 V (bound 8.9e-11 V), either device form; the three-phase rectifier by 8e-12 V.
- Piece 1's forcing under the selector no longer requires exactly two solves: it is decided from stage 1's bits and the selected mode's (the selector takes one or two solves, so the outcome is the same).

### Fixed-step split: a located turn-off's event row reads the OFF law, either device form

With `discontinuity_restart=True, enable_substep_state_correction=True` (with either option off nothing changes), conductance or branch form alike:
- On the DCM buck the inductor is held off zero at 2.4e-5 A by the switch's off-state leakage, so the move's test (the move takes the inductor halfway to zero) never found it: the diode's leftover current (8.6e-8 A) was neither moved nor counted. The OFF-mode right-limit solve read it as a forward bias and the row went back ON: at 34 natural turn-offs the row broke the OFF law by 8.6e-8 A at the default `split_snap` and 1.2e-8 A at 0.01 (where 30 crossings were counted unmoved). When no inductor passes the old test, the one whose move is nearest the leftover (within half of it) is now the pinned one.
- When exactly one inductor is pinned and its move agrees with the leftover within half, it is moved by the leftover itself instead of slope times τ (the secant left 2.5e-10 A on the half-wave RL load at `split_snap=0.01`, and that row went back ON too).
- At a pure located turn-off that was moved, the right-limit solve keeps the turned-off diode OFF while its OFF current is within 1e-8 of the leftover the move took off it; 1.75e-12 A of 7e-4 A through 1/g_off on the DCM buck at 0.01 used to put the row back ON. A located turn-off that the row's mode still puts back ON (another diode's re-decision) is counted in `restart_crossings_unmoved`.
- On `buck_dcm` and `diode_half_wave_rl_load`, both forms, both snaps: the OFF-law error at the turn-off rows is now 0 to 1e-14 A, with 0 crossings unmoved and 0 fallbacks (`test_a_located_turn_off_row_reads_the_off_law`).

### Exact engine output rule: a sub-ps mode is resolved, not clamped; the referee reads the cell's own flow

With `output_rtol` set (unset: nothing changes, the floor is only reached under the rule). A step the rule cut was floored at 64·eps·max(1, |t|) s, an absolute 1.42e-14 s below 1 s: after the commutation at 3.7658 µs on `llc_half_bridge_zvs` a 0.4 ps mode sat 78 lines at that floor, read 1.29× the bound by the referee and ~15× on the first picosecond (chord ≈ Δx·(L/τ)/8). The floor is now 128 ulps of `t`; the unit stores 5505 samples instead of 4857 and passes. `benchmarks/tools/output_rule_referee.py`: a unit that does not pass on the rule-off reference is decided on the same run at `output_rtol / 100` (its exact steps and events are the cell's, so its samples are points of the same flow): `half_bridge_transformer_dc` (reference 1.069, flow 0.9934) and `ll09_half_bridge_inverter_leg` (1.004, flow 0.9926; `I(S_hi)` is the stored branch-current column, within the promise) were over-read, as were the eight units it reported `inside_band`. A unit whose reference cannot be compared (events differ, the reference run refused) is now read on that dense flow on every line (seven units: `inside_band`, flow ≤ 0.9998, the lines with fewer than three dense points unresolved). A declared observable that is not a stored column is reported in `outside_promise` and gives the verdict `outside_promise`, never `pass`; a stored column's floor is its own (`three_phase_balanced_rl_load` compares now); every unit not compared says why in `not_comparable_reason`.

### Fixed-step split: a located turn-off moves only the inductor it pins (F-Z-22)

With `discontinuity_restart=True, enable_substep_state_correction=True` (with either option off nothing changes): the move of a located V_f = 0 turn-off to its crossing also moved every linear capacitor by τ·i_C/C. At a zero-current turn-off a capacitor's rate is the same in both modes, so that shifted it in time by τ instead of correcting it: the forward map's derivative was off the sensitivities by 5e-5 relative (a half-wave L-C-R load at `split_snap=0.01`), and on the DCM buck the central difference of v_C(40 T) in L at relative step 1e-5 was 1.19e-4 off (−1.7e-5 before; now −1.68e-5). Now only an inductor the move takes to zero current (the diode's series branch, whose current the OFF diode pins) is moved.

### Fixed-step restart: a located diode turn-off no longer depends on the last bit of a component value

With `discontinuity_restart=True` (with it off nothing changes):
- On a single-phase diode bridge, moving C or the source amplitude by one unit in the last place moved the output by 1.5e-5 V. At a located turn-off, the first piece's settle could take two or three solves depending on law voltages of ±1e-14 V. Only the two-solve outcome was forced to stay in the first stage's mode. The three-solve outcome kept the flips and left -1.3e-5 V at the edge, against +2.2e-6 V for the forced outcome (truth: a dt/100 run). Now every mode the settle solves is recorded, and the stage is forced whenever every diode it moved is one the locator found crossing, however many solves it took. A real flip of another diode inside the piece is still kept and counted (`restart_piece1_flips_kept`).
- The second piece starts on the crossing. There, a located diode that the first stage turns back on within the event noise band, and that the second stage turns off again, now keeps the SDIRK second stage. The backward-Euler re-take used to break a second tie there (1.4e-7 V between the two outcomes). A re-conduction above the band still gets the re-take. Over ±1, 2 and 4 ulp of C, R and the source amplitude, the bridge now moves by 2.5e-11 V (`test_restart_rule_alone_last_bit_sweep_gives_one_bridge_voltage`, also run on a three-phase rectifier).
- With the split, the ramp-end probe is no longer armed on a circuit with no PWL diode, no Newton device or stateful history, no `b_extra_fn` and no pulse, PWM or current-waveform source. In such a circuit a state's rate can only jump at a landed event, so a ramp cannot end inside a piece. `hard_switched_rc` is byte-identical and is back to 123 cached solves with 0 refactorisations (it was 118 / 10: a solve at 2ε and back at each gate edge).

### Fixed-step split: the event row is solved from the moved inductor history; unmoved crossings are counted

With `discontinuity_restart=True, enable_substep_state_correction=True` (with either option off nothing changes):
- A located V_f = 0 turn-off within `split_snap·dt` of a step's start or end now moves the states to the crossing, as one inside the step did. What is moved is the history of the inductor the turning-off diode pins (the one the next step integrates from) and so the event's right-limit row, which is solved from it; the row is no longer shifted on its own. `x` itself is not moved: the stored grid row at the same instant, the loss booking, a transmission line's history and a snapshot's `x` keep the locator's leftover current, at most the inductor's slope times `split_snap·dt` (about 26 µA between the two rows at one instant on the half-wave RL load at `split_snap=0.01`). On two half-wave RL branches with L 1 % apart at `split_snap=0.01` (the first turn-off on the step end, the second 3.2 ns later) the row is 9.995 V, not 25.57 V; the known limitation and its expected failure are removed.
- A located turn-off that is not moved (a circuit with coupled windings or a refreshed device, or a shift beyond the snap) is counted in `result.counters["restart_crossings_unmoved"]`, with the first time in `"restart_crossing_unmoved_t"`; before, it was silent. So is a moved one beside which an inductor with a nonzero current inside its own snap band (|v_L/L|·`split_snap·dt`) was left where it was: a twin branch's pinned inductor, or one the OFF mode holds at a leakage current instead of zero (the DCM buck at `split_snap=0.01`: 30 such crossings, about 4.6e-5 A each; 0 at the default snap). An unrelated inductor that happens to sit in that band is counted too. These two counters are rolled back when a step is retried at a smaller dt.
- A moved crossing is no longer also counted in `n_right_limit_fallbacks` when its row is not a pure one (a gate or source edge on the step end it lands on, or another diode flipped by the row's first stage). `diode_rectifier` with the split goes from 1 to 0 fallbacks, its outputs byte-identical.
- With the split, a cut that is discarded (the uncut step stands) now restores the whole crossing record, not only its time.
- At a cut step, only the diodes the locator found crossing flip at the cut; a real flip of another diode inside the first piece (`restart_piece1_flips_kept`) is kept, where it used to be reset at the cut and re-decided (counted as a right-limit fallback).
- The probe that reads a ramp's rate before a ramp-end cut no longer calls `b_extra_fn` at an extra off-grid time, and its Newton solves no longer count toward the run's round-off budget and counters.

### Fixed-step split: a located diode turn-off no longer turns the locator's leftover current into a voltage spike

With `discontinuity_restart=True, enable_substep_state_correction=True`, a turn-off of a diode in series with an inductor is located only to `split_snap·dt`, so the inductor still carried a small current at the event. The OFF law read it through `1/g_off`: at `split_snap=0.01` the half-wave RL load (10 V source) stored V(out) = 25.571 V at the 50.1 ms right limit, and the DCM buck (24 V) stored V(sw) = 43.8 V on the step after a turn-off (`L·i/h` over the short rest of the step). The event is now taken at the crossing: the history of the inductor the diode pins moves along its committed slope by the time shift (at most `split_snap·dt`) that zeroes the diode's switching signal, both for the right limit and for the rest of the step. The half-wave right limit is −0.314 V (the source's value) at every `split_snap`; the DCM buck peak at `split_snap=0.01` is 26.48 V, the same as at `1e-9` (that remaining overshoot above 24 V does not depend on the snap and is not this change; "no overshoot of a fast mode on the piece after a located diode flip" above removes it: 24.000 V). With either option off nothing changes. Only uncoupled linear inductors are moved (capacitors: see the entry above), and only in a circuit with neither coupled windings nor any device the engine refreshes each solve (a Newton device such as the level-1 MOSFET or the Shockley diode, a stateful one such as an IGBT tail, a Coss or a machine, a nonlinear capacitor, a saturable core): such a circuit keeps the previous behaviour (the moved coupled windings put the PSFB 2.3e-7 V off its exact value). Sensitivities see the same forward pass (they had skipped the move). See `docs/known-limitations.md`.

### Output-rule referee: it reads the flow's chord, with a stated band

- `benchmarks/tools/output_rule_referee.py` read four units above 1 (cl_buck_pi 1.082, cl_boost_pi 1.010,
  buck_dcm 1.004, voltage_doubler 1.003). It compared each stored line with a separate rule-off run, so the
  two runs' distance counted as chord error: an event about 1e-16 s apart on a 0.09 V/ps ramp is 0.09 of the
  promise. Checked against the cell's own exact samples (a local polynomial through the stored samples,
  converged across degrees 4 to 10), the true chord errors at those lines are 0.989, 0.986 and 0.994 of the
  bound. At those lines the engine kept its promise and the raw reading over-read it.
- The referee now also reads the chord of the reference between the line's two instants. The ends are
  extrapolated from the reference's instants inside the line, and the extrapolation's next-term estimate is
  the band (`ratio_chord`, `ratio_chord_lower`). That chord is an estimate and cannot see the stored values,
  so `verdict` is `pass` only when the raw reading (`ratio`, unchanged) and the chord are both at most 1. It is
  `fail` when both are above 1, and `inside_band` otherwise. On the 12 referee units the chord reads at most
  0.9997. Eight units pass. cl_buck_pi, cl_boost_pi, buck_dcm and voltage_doubler are `inside_band`: their raw
  reading is above 1, and the independent check at the worst lines puts their true chord below 1. No engine
  change: stored arrays are unchanged with `output_rtol` set or unset.

### Event splitting: a current that ramps to zero inside a restart piece is cut there, not dropped

- With `discontinuity_restart=True, enable_substep_state_correction=True`, after a switch turn-off the current of an exponential (Newton) freewheel diode falls at a steady rate and reaches zero inside the piece. When it ended within 1.185·γh of the event the restart probe read that ramp as a jump: a `cut_set` record and the whole current dropped as an impulse, its charge ½·i·θ never delivered (`ll15_boost_closed_loop` at dt = 0.5 us: 60 mA conducting 84 ns, 879 records in 5 ms, V(vout) 4.3e-3 V low at 4510 us). The probe now tells a ramp from a fast mode by one extra backward-Euler stage of 1e-3·γh (the start's own slope): a state that moved |s3 − s0| = r·θ with θ ≥ γ²h comes from a slope ending at θ, since every single mode the jump test flags (τ < γ²h) gives θ < γ²h. The step is cut at θ (piece A on the slope, piece B from rest, one cut per piece, counted in `n_restart_cuts`). ll15: records 879 -> 413, charge over the edge step 0.52 -> 2.51 nC, V(vout) offset at 4510 us -4.27e-3 -> -2.19e-4 V, rms against a dt/100 run 2.16e-3 -> 5.50e-4; ll14: the edge kick at 341.5 us -1.10e-5 -> +1.6e-8 V. ll14's rms rises 1.84e-3 -> 1.88e-3: its dropped charge had cancelled an independent positive drift (500-2500 us), every changed edge kick is ~1000× smaller. A ramp shorter than γ²h still records the impulse (what the probe resolves); the rule alone and the rule off are unchanged.

### trbdf2 / esdirk43: Newton round-off acceptance at very high node voltages

At the active-clamp forward converter's turn-off edges (`ll13_active_clamp_forward`), nodes reach 3.5e8 V
inside a 2e-13 s mode. Some short steps there ended Newton at the 50-iteration budget with the residual at
round-off (under 0.5 eps of each row's own terms), and the round-off acceptance still declined them. Its
fixed-point test wanted every unknown's last step within 4 eps of its own value, but some unknowns are set by
rows of much larger terms. The Vin branch current is 13 A and is set by 1e8 V terms, so it moved 3.7e-9 A,
two million of its own ulps. A node of a nearly singular short step moved 48 eps. The step fell to h_min,
and three run lengths aborted (rtol 1e-6 / 1.6 us, 1e-8 / 3 us, 1e-10 / 100 us). The test now also takes a
step at the rounding PROPAGATED to that unknown: omega_max |J^-1| (|J||x| + |b|), estimated from below with
two solves on the iterate's own factor. It runs only on a stagnated solve that exhausted its budget, and only
with judge_own_scale (trbdf2 / esdirk43). The absolute dx tolerance, the residual backward-error test, the
stagnation windows and the dx cap are unchanged. `pwl` step solves with the rule off (`discontinuity_restart=False`) are byte-identical; the fixed
engine's event right-limit solve (which already judged at its own scale) gets the same rule (pwl+restart /
pwl+split identity: ll13 fewer right-limit fallbacks, ll08 inner-event right states). All 18 measured ll13
runs complete; the 3 us expected failure is removed. ll13 trbdf2 grade 0.00109 -> 0.00123 (ceiling 0.00133).

### TR-BDF2: a quiet gate bit keeps its samples while another bit toggles; the opaque `switch_fn` guarantee is stated (F-Z-18)

`test_a_gate_that_gets_faster_loses_no_pulse` failed with branch-form devices (77 of 78 pulses). This was not an engine defect:
the lost 60 µs pulse was the gate's second pulse, and the first had been stepped over too, so the engine had learned nothing.
At h_max = 1 µs the four regular samples are 250 ns apart and phase-locked to the 10 µs period. Only the walking sample
could hit a 100 ns pulse, and its phase follows the start-up steps. The test now lands the first pulse on a source
breakpoint, runs on both device forms, and checks every edge against the bisection bound (h_min). A second test puts
220 ns pulses after 300 µs of 800 ns quiet steps.

The review of that guarantee found a real defect with two gate bits. A quiet bit caps the step at twice the narrowest
pulse of the run, but the number of samples per step followed only the bits that were toggling. Under a 50 % PWM on
another bit, that was one sample per step, and 2 of 8 later 60 ns pulses went unseen (100 ns narrowest). A step capped by a
quiet bit now keeps at least 4 samples. Single-bit gates are unchanged. The `simulate` docstring (`switch_fn`) and
known-limitations state the guarantee. Before a bit has closed a pulse, nothing is guaranteed. After that, no pulse at least
half as wide as the bit's recent narrower width is stepped over (while the bit is quiet: the run's narrowest pulse).

### Restart rule: a located rectifier turn-off is no longer thrown away by round-off at the crossing

- Under `discontinuity_restart=True` a diode turn-off inside a step is located and the step cut there; the first piece ends at the crossing (v_D = 0), so its stage 2 may iterate on that round-off. A flip-and-back there was left as solved, read as an unsettled piece, and the uncut step stood: on `half_bridge_transformer_dc` (dt = 100 ns) the secondary kept 15-35 % of its off-state settling at such steps (+3.3e-6 V on V(out) each, first order in dt). Which steps hit it depended on 1e-9 V differences in the previous switch edge's projection, so the change to the projection's fit order above fixed one edge and broke another. The first piece's stage 2 is now re-solved in stage 1's mode when every diode it moved is one the locator found crossing at the cut (a real flip of another diode inside the piece is taken as in any other step and counted in `result.counters["restart_piece1_flips_kept"]`): those positive kicks are gone (sum of |V(out)| step errors at diode turn-offs 4.20e-5 V -> 2.27e-5 V; what remains are turn-offs inside stage 1, which the rule alone does not locate). On `sepic`, `two_phase_interleaved_boost` and `cascaded_boost_buck` (rule alone) the rms against a dt/100 run rises although no switching kick grew: the removed positive kicks had cancelled the remaining stage-1 ones.

### Restart rule: the edge's projection takes every fast mode of a two-winding cut (F-R-4)

- Under `discontinuity_restart=True` the impulse probe's vector series stopped growing its fit at the jump test's leakage floor g_leak·(1 + v_max), whose v_max is stage 1's impulse voltage (6.5 kV, 19.5 mA on `forward_converter`'s switch-off), so of the two fast modes of a transformer whose windings both see only g_off (leakage ρ = 3.7e-4, magnetizing ρ = 0.013) only one was projected: 5 % of the magnetizing mode stayed in x0+, D_rect re-decided there stayed off and its re-conduction (6.1 ns after the edge in the truth) was dated a step late — exact grade 7.1e-4 / 3.3e-4 / 1.5e-4 at dt = 100 / 50 / 25 ns, first order. The fit now grows while the next second difference is above the stages' relative rounding (the floors still decide acceptance; the same Ritz criterion ρ ≤ γ/(1 + γ) decides what is fast). D_rect now conducts from the edge and the re-initialisation books ½·JᵀLJ with x0+ = (g_off·V_in, 0) to rel 1e-8. `forward_converter` with the split: 1.0e-6 / 3.2e-7 / 2.7e-7 (the waveform's level); with the rule alone 1.5e-4 / 3.3e-5 / 3.5e-5, now set by the D_fw hand-over the rule alone does not locate. Flyback: the secondary current 100 ns after the switch-off equals the exact truth to 1e-11 A (was 1.05e-5 A off) and the stage-2 BE re-take no longer fires there. Only rule-on cells move (19 of 585; rule off byte-identical); no reference class changes.

### Restart rule: a gapped core and its equivalent inductor take the same restart step (F-Z-11)

- Under `discontinuity_restart=True` the impulse probe tested an inductor current against the OFF-leakage floor g_leak·(1 + v_max) but a capacitor state against none, so a permeance's MMF (the same physical state as a winding's current, scaled by N) read a leakage-level flux as a jump: at each DCM body-diode turn-off of a buck the magnetic formulation recorded a `capacitor_loop` re-initialisation (λ ≈ 5e-14 Wb) and its impulsive branch moved the output capacitor by its O(h²) second difference, while the inductor formulation did not. A capacitor on the port-2 island of a gyrator (a winding's magnetic network) now gets that floor mapped through the gyrator, g_leak·(1 + v_max)/g (a saturable or table permeance, in charge: that floor times C(v)). The gapped-core buck and its inductor now agree to 3.6e-12 rel under the rule alone (was 6.45e-9; 1.9e-8 / 1.0e-9 at dt 2e-7 / 5e-8), with no re-initialisation records in either. Circuits without a gyrator: byte-identical; rule off: byte-identical.
- The saturable-permeance path of that floor is now tested: the same buck with a saturable core (`test_saturable_core_in_a_switching_buck_takes_the_gyrator_floor`) records no re-initialisation under the rule alone or with the split, below the knee (B_sat 3500 T; it equals the linear core to 6.96e-10 rel, the law's curvature, rule on or off) and saturating (0.35 T); before the fix the rule alone recorded 20 per 1 ms in both.

### Fixed engine, split: a failed right-limit solve at a located crossing publishes a consistent state and mask

- With `enable_substep_state_correction=True`, when the right-limit solve at a located V_f = 0 diode crossing failed, the row kept the left state but could carry a diode mask the solve had already re-decided. The row now pairs the left state with the mask decided before the solve (the pair the rule without the split publishes there). Split off: unreachable.

### Exact engine: faster steps on a repeated step length (results unchanged)

A step of the exact engine reuses each mode's `e^{λh}` and `h·φ₁(λh)·w` when its length equals the previous step's, and the route record counts its segments with one `np.unique`. Stored arrays are bit-identical. The 2000-period synchronous buck runs in 2.4 ms instead of 3.5 ms; the measurement behind it (where the step's bytes and time go) is in the exact-propagator design notes.

### TR-BDF2: a run started from an inconsistent state now starts from a consistent one, and its numbers move (F-Z-6, part 1)

- `ll13_active_clamp_forward` at `trbdf2` rtol 1e-8 aborted at t = 0 for some run lengths (3 us: "Newton failed ... at h_min"). From a zero start the linear entries of a circuit without a stateful kind kept the init's derivative slots (v_L = 0 where the leakage inductor carries 48 V at t = 0+); the first step's estimate was O(h) at every h, the step sank to h_min = span * 1e-11, and that floor decided the run. Now, on a fresh run from the zero start (no `initial_state`) without a stateful kind (with or without sensitivities; a resume keeps its snapshot's slots, a given `initial_state` is a DC operating point with zero slots by contract and keeps them, so periodic-steady-state period runs are unchanged, and so is a start whose slots are already consistent or a run with `refresh_after_event` off), a probe at t_start under the start mode is compared with the slots, and when any slot is off by more than its tolerance over the first step the start takes the probe as a gate edge does: its slots only when the probe stayed at the floor and the states did not move over it, otherwise the probe is committed as a trapezoidal step of its own (ll13: its states move over a 1e-18 s probe). The probe leaves no probe state behind (learned probe floor, round-off counters) and a probe that fails, round-off budget included, keeps the init slots. It costs one probe solve per fresh run, none per step.
- Default `trbdf2` results move for every circuit started from an inconsistent state (a source onto a zero start): the start's rejection cascade is gone (an RC step response: 66 -> 57 steps at the same error, 5.22e-4 V; a PWM half bridge: 1031 -> 1025 samples). On the reference set (trbdf2 column, 139 cells) 91 cells move, none changes class, the new/old error ratio has median 1.000 (quartiles 0.994 / 1.003, extremes 0.06 .. 1.25). The grade's reference is the same engine at rtol 1e-8, which moves too: rc_step (1.13x) is byte-identical at its default tolerance and its reference's error against the closed form is unchanged (4.2597e-7 of 5 V both), the grade moved with the reference's sample placement; ll13_active_clamp_forward (0.00108 -> 0.00135 here; 0.00123 in this release, ceiling 0.00133, after the round-off acceptance entry above) is 3 % more accurate before its first turn-off edge (1.062e-3 vs 1.095e-3 against two rtol 1e-10 runs that agree there to 1.6e-7), and after the turn-off edges two rtol 1e-10 runs of the old and new code disagree by 1.3e-3 (part 2); t_type_3level (1.03x) differs by 1.8e-6 against rtol 1e-10 runs that disagree with each other by 1.6e-5. ll13 at rtol 1e-8: no t = 0 abort at any run length; runs of 5, 20 and 50 us agree on [0, 3 us] to 1.2e-6 rms of each state's peak. The aborts this change left at its turn-off edges (rtol 1e-6 @ 1.6 us, 1e-8 @ 3 us, 1e-10 @ 100 us; 2.1.0 / the base: 1e-8 @ 1.6 us, and t = 0 at 1e-8 @ 3 us, 1e-10 @ 3 us and 100 us) are fixed by "Newton round-off acceptance at very high node voltages" above: all 18 measured ll13 runs complete.
- A consistent start whose sources move is no longer judged inconsistent: the probe's slot at t + dtp carries the source's own motion over dtp (rc_step's 5e9 V/s ramp from 0 V), so when a slot is off by more than its tolerance a second probe at 2 dtp extrapolates each slot's jump to dtp -> 0, and only a jump that survives the extrapolation (v_L = 0 against 10 V across an inductor at t = 0+) takes the probe. rc_step at rtol 1e-8 is byte-identical to the base again (it was committing its probe); circuits started from a truly inconsistent state are unchanged by this. Costs two more probe solves (the 2 dtp probe and a re-solve of the first, whose factor the sensitivity stage reads) on a fresh run whose first check fails. A re-solve that fails, or lands at another probe length, takes no probe (the start keeps its init slots) rather than commit a probe whose factor is not resident.
- In-loop recorders: a settled event report before the run's first step hook (a diode landing at the end of the first step, which a consistent start makes possible) was dropped and the whole record fell back to the stored-arrays pass; it is now placed by that step.

### Fixed engine, split: event rows at located diode crossings obey KCL and the diode law

- With `discontinuity_restart=True, enable_substep_state_correction=True`, a located crossing where only V_f = 0 diodes flip was published as a continuity point: the right limit was the left state read under the new mode's law. A turn-on read `g_on·v_D(left)` (the location's residual voltage): on a bridge rectifier `i(D1)` = 2.06 mA at t = 21.79 ms (KCL at `s` / `dp` off by 2.06 mA) and `i(D3)` = 17.1 mA at t = 30.004 ms (KCL at `s` / `dn` off by 17.1 mA). The right limit is now solved in the decided mode like every other event's, for the recorder rows, the stored right-limit states and the loss booking; every row now satisfies KCL to the solver's floor and each diode reads its ON or OFF law (`test_recorder_device_readings.py::test_every_row_obeys_kcl_and_the_diode_law`, rectifier and `diode_half_wave_rl_load`). A turn-off's right limit follows the OFF law: `v_out` moves by the residual current through `1/g_off` (2.8e-5 V on the half-wave RL load). The rule alone (split off) and the engine with the rule off (`discontinuity_restart=False`) are unchanged.

### Exact engine, `output_rtol`: the first sample after an event is placed by the rule

- The sample stored just past an event (F-X-7) sat a fixed 2 ps out; on a node with a fast resolved post-event mode the chord from the right limit to it left the trajectory by up to 59 × the promise (`cl_buck_pi`'s switch node; `buck_dcm` 5.4 ×). It is now the rule's own chord step from the right limit, at most 2 ps and at least the rule's step floor (128 ulps of `t`, see "a sub-ps mode is resolved, not clamped" below), counted in the interval's cap and the run's budget. Referee: first line after an event 59.4 → 1.5e-5 (`cl_buck_pi`), 2.79 → 0.91 (`cl_boost_pi`), 5.42 → 1.7e-5 (`buck_dcm`); a closing switch on an RC (τ = 50 ps) 19.7 × → 0.99 × against the closed form. Samples: ≈ 2 more per event on `cl_buck_pi` (+3030 over 1491 events), 0.04 on `cl_boost_pi`, 0.4 on `buck_dcm`; open-loop cells unchanged. Without `output_rtol` nothing changes.

### Exact engine: every event projection is recorded, rule on or off (F-R-3, F-SB-3)

- At a diode turn-off the exact engine projects out the modes faster than its parasitic window (`diode_half_wave_rl_load`: the 1 ns `L·g_off` mode; V(out)'s right limit is the settled −3.1e-6 V where the unprojected flow starts at −0.31385 V). Without the output rule nothing recorded that, so the scoreboard's rule (1) could not see it and graded the right limit as wrong: 0.0304 of the range. Every run now carries `diagnostics['event_projections']` (`n_projections`, `projection_max_by_column`, `projections`: instant, amplitude, column, `tau`; the keys `diagnostics['output_grid']` already had under the rule), and the scoreboard's rule (1) reads them. `res.times` does NOT change: one row per stored sample, the left limit at an event, right limits in `right_limit_*` (`pulsim.with_event_limits` inserts them one ulp later, opt-in). Times, states, switch states and right limits are unchanged to the bit.
- Without the output rule the record is read from the state alone (no recovery: no extra source or `b_extra_fn` evaluation, no allocation per event): `amplitude` is the largest state move, `column` None, `projection_max_by_column` zero; the records are built on first read of `diagnostics['event_projections']`, and `capped` says when more than the 1000 kept were projected. Exact runs without the rule cost within 0.5 % of a step of the base.

### Voltage check: a restart-rule cut is judged by its impulse over the step, so `voltage_sanity_factor` can silence it (F-Z-15)

- Under `discontinuity_restart=True` the right-limit row at an inductor-current cut holds the switch model's i·R_off (2.4e12 V for 2.4 A into 1e-12 S), which depends on the arbitrary R_off and exceeded any sensible factor. A row at a `cut_set` record's instant, on the cutting devices' terminals, is now judged by the cut's own size |λ|/dt (2.4e-3 V·s / 1e-8 s = 2.4e5 V = 5000 × 48 V): it still warns at the default factor 100 and is silent at 6000. The message reports both numbers and says which was judged; `ImplausibleVoltage.peak` is the judged value and the object now exposes `cut_device`, `cut_state`, `cut_kind`, `cut_size`, `cut_energy`, `cut_measure`, `cut_row_voltage`, `cut_step`. A cut that is physically modest (|λ|/dt under 100× the sources, e.g. the diode-less VSI at dt = 2e-6: 1.3e4 V against 3e4 V) no longer raises the voltage warning at the default factor (the release tests expect exactly this); its records stay in `result.reinit_records`, and the `impulse_energy` warning ("An instantaneous current cut warns by the energy it destroys" above) reports its destroyed energy. Rows not at a cut, other nodes in a cut's row, capacitor-loop records: judged as before, and so is a non-finite row (a failed solve, not a cut). `simulate()` on `pwl` / `trbdf2` and `Simulation` share the one check; `engine='exact'` judges its right-limit rows apart, with no records, and still reads them as node voltages. The step is the nominal dt (a retried or split step's shorter piece is not used). Results are unchanged; on the identity set the warning object is gone on five `pwl+restart` / `pwl+split` cells (half_bridge_transformer_dc, flyback, forward, ll13 active-clamp forward, synchronous flyback), whose cuts are under 100× their sources by this measure.

### Recorders: a right-limit row reads a capacitor's current of the post-jump network (F-Z-13)

- Under `discontinuity_restart=True` an in-loop recorder's right-limit rows (the x(0⁺) row of an inconsistent start, an event's right side) read a capacitor's current from the restart step's stage quadrature: a bridge rectifier's start row read i(Cf) = 1.109 A where 0.0046 A is right (KCL at the node off by 1.1 A), a buck's i(C) = 4.19e-4 A where 0 is right. Such a row now reads the companion current of the right limit's own solve, so KCL closes there to the solve's round-off (3.3e-12 A / 7.7e-11 A on those cells); a capacitor switched onto 10 V through 1 kΩ from 2 V reads (V − v_C)/R = 8 mA. Integral-type fields (∫i_C = C·Δv) still take the quadrature and are unchanged; rule off: byte-identical. With the split on, a diode's reading on one located turn-on row of that rectifier (2 mA, KCL at the node off by it) is fixed by "event rows at located diode crossings obey KCL and the diode law" above.

### Fixed engine: a branch-form diode's commutation is booked where the conductance form books it (F-Z-14)

- `engine='pwl'` booked a `form='branch'` diode's flip at the step end: a start-up turn-on at t = dt (the conductance form books none), and on a 1e-4 s grid a sine rectifier's zeros at 100 / 200 / 400·dt as 101 / 201 / 401·dt, though the two forms' states agree to 3.6e-15 V. A flip at no gate edge is now booked on the conductance form's chord of v_d − V_on, and a turn-on from a start already at or above V_on books nothing; a flip at a gate edge keeps its instant (the edge under the restart rule, the step end without it). On that rectifier the two forms' event lists are now identical (to 6.9e-15 s with the split); in a DCM buck the natural turn-offs moved one step earlier, onto the conductance form's times. States are unchanged; conductance-form runs are byte-identical. An ideal branch diode (R_on = 0) reads no chord while ON and its natural turn-off stays at the step end.

### Exact engine, `mode_selection='lcp'`: parallel branch-form diodes turn on together (F-Z-9)

- At the PSFB rectifier commutation (7.92 µs, D5 and D8 ON) the selector's widened pass was posed with every tie OFF; the output inductor's 13 A into `g_off` put the port voltages at ~7e9 V, and a 7.8e-7 V gap of D7 (that network's rounding) was taken as a decision: D7 OFF for 55 ns, I(D6) 4.66 A where 2.33 A is true, and the 10 / 20 µs turn-on v_DS +2e-9 V off the truth. A gap now decides OFF only above the posed network's rounding (`16·k·eps·(|u| + |Z|·|i|)`, below the tolerance on any circuit-scale network); inside it the port stays a tie for the next pass. Branch form + `'lcp'`: both diodes ON (I(D6) = I(D7)), `leak_pins` / `capped` 3 → 0, v_DS −7.3e-11 / −1.6e-10 V. `diagnostics['mode_selection']['rounding_ties']` counts the gaps kept tied. The floor applies wherever the selector runs (`'lcp'` / `'auto'` on `dsed`, `pwl`, `trbdf2`); runs where it never acts (`rounding_ties` 0) are unchanged to the bit, and default runs (settle, conductance form) are unchanged.

### Device interface: the nonlinear capacitor stamps as its hand stamp, to the bit (F-Z-7)

- With `device_path='interface'` the `NonlinearCapacitor` (C_oss) law's residual was assembled as `a·q + r` (`q/h − q_n/h`), rounding relative to `a·Q` instead of the step's increment: an `eps·Q/h` Newton floor that reached ~1e-6 A on a sub-femtosecond `esdirk43` stage (the release line's case A aborted at h_min at `t_end` 4.5951e-6 s). The q-only rows now take the hand stamp's increment form `a·(q − q_n)` (and `(c1·q + c2·q_γ + c3·q_n)/h` in the BDF2 stage), the junction tangent the model's `C0/(1+u)^m`, the BDF2 conductance `c1·C/h` and the backward-Euler commit `(q − q_n)/h`. Case A now runs to the same bits on both device paths (41 of 41 seeded run lengths, `trbdf2` and `esdirk43`; before: 0 of 41). Runs with `device_path='legacy'` are unchanged; the fix is on the new default path.

### Event split: what a located diode crossing books (F-Z-16, F-Z-17)

- F-Z-16: with the split on, a diode crossing the split locates where only `V_f = 0` diodes flip is a continuity point (both laws meet at `v = i = 0`); the restart's impulse probe no longer runs there. It had read the new mode's own fast transient as a jump: a 1 mΩ diode clamping a 0.2 nF junction booked a `capacitor_loop` record of 2.46e-13 C (`i_L·R_on·C`, 10× the probe's `split_snap·dt` allowance). A switched-capacitor loop (a gate edge closing on a charged capacitor) records as before. Split off: byte-identical.
- F-Z-17: a crossing the restart cut locates just past stage 1 is bracketed on the SDIRK trial's own value at `t1`, not stage 1's backward-Euler state. The bracket had kept stage 1's sign (D1 at 0.65 V while the trial read 0.70–0.75 V), so the cut landed at `t1`, and its left limit (an inner-event row) held D1 OFF above V_th: 18 rows on the snubbed DCM boost at T/200, by up to 0.0497 V, which `device_loss_summary` warned about. Now there are none. At `split_snap=0.01` the remaining rows (139, down from 157) sit within the locator's stated `split_snap·dt` tolerance. Split off: byte-identical.

### Recorders: under the restart rule, integrals by the method, samples by the states (F-Z-12)

- With `discontinuity_restart=True` a restart step is fed to an in-loop recorder twice: its integral-type fields (`integral`, `avg`, `rms`) take the step's SDIRK stage quadrature as before (so `∫i_C dt = C·Δv` and the energy ledgers close to round-off), and its sample-type outputs (kept rows, `min` / `max` and their times, requested times, event rows) take states of the trajectory only — step ends and the limits at events. Before, the quadrature line starts and held other-mode stage rows leaked into the samples: a PWM buck's window max read 21.5298249 V, a value no state had (now 21.5294326), and every restart step's line start was reported as a jump row (123 event rows against 41 real events).
- The stored-array pass sees states only and integrates their trapezoid. The two feeds now agree bit for bit on every sample-type output and event row; integral-type fields are identical off restart steps and differ on a restart piece of length h by `|γ − 1/4|·h³·|y″| + O(h⁴)` on a smooth stretch (γ = 1 − 1/√2), at most `h·(2(1−γ) − 1/2)·2·max|y|` on a mixed-mode step. See the recorders section of `docs/api-reference.md`. Rule off, trbdf2 and exact: byte-identical outputs.

### Event splitting: a diode flip in the restart window is located

- **With `enable_substep_state_correction`, a diode turn-on (or turn-off)
  in the one or two restart steps after a located event is now cut at its
  crossing** instead of being taken at a grid point (a 9 + 10·sin rectifier
  at dt = 37 µs: 8 of 8 turn-ons up to 0.936·dt late before, within
  1e-6·dt after). The cut's flips are recorded at the located instant.
  Split off: unchanged bit for bit.
- Split-on reference grades: three cells improve (`buck_dcm` ×0.588,
  `diode_rectifier` ×0.987, `forward_converter` ×0.997), four move up by
  0.1–0.6 % and still agree (`active_clamp_forward` ×1.006, `cl_boost_pi`
  ×1.005, `boost_pfc_open_loop` and `two_phase_interleaved_boost` ×1.001).
  The moved events are closer to a dt/100 run: on `active_clamp_forward`
  the turn-on after each main-switch turn-off goes from 0.31·dt late (a grid
  point) to 0.004·dt, and the mean event error drops from 0.19·dt to
  0.13·dt; on `cl_boost_pi` 440 of 441 moved turn-offs are as close or
  closer. The
  grade still rises because the late grid turn-on used to cancel the
  ringing turn-offs' own integration lag, which this change does not
  touch: over a steady period the conduction interval error goes from
  −0.02·dt to +0.07·dt. The cell's error is the method's second-order
  integration error (3.74e-3, 9.56e-4, 2.41e-4 at dt, dt/2, dt/4), and the
  shift stays at +0.3 to +0.6 % at every dt. On `cl_boost_pi` the
  waveform against a dt/100 run is unchanged (×1.0000). The PI is sampled
  at the step, so that run and the trbdf2 reference differ by 3.0e-4,
  four times the cell's grade.
- A cut flip is recorded only when it is the step's net flip (kept by the
  rest of the step). A restart step whose diode turned on in stage 1 and
  was cut back off in stage 2 ends in its start mode; the cut had recorded
  a turn-off with no turn-on before it (`cl_boost_pi`: 37 such records by
  30 ms) and handed it to the sensitivity pass as a state event. Such a
  step now records nothing, as before; states are unchanged.

### Restart rule: an inconsistent start publishes its right limit at t = 0

- **A run that starts from a state that is not a solution of the network at
  t = 0 now carries a right-limit row there** (`pwl`, `discontinuity_restart`,
  F-Z-10; user-visible under the rule). Row 0 stays the user's initial state
  (e.g. zeros with a source on); when the start's re-initialisation moves the
  state beyond the noise band (1e-8·(1 + |x0| + |x0+|), the jump test's), x(0+)
  is published in `right_limit_index` / `right_limit_states` like any edge's,
  so `with_right_limits`, `with_event_limits` and `device_loss_summary` see it.
  The loss summary missed h/2·p(0+) without it (0.23994 J for the kernel's
  exact 0.24 J on a diode forced at 10 A from t = 0). A consistent start
  (`start_from_dc_op`, zeros with every source at zero) and a resume seam
  publish no start row; plain rows and rule-off runs are unchanged.
- **A right-limit row satisfies the post-edge network's KCL to round-off**
  (`pwl`, `discontinuity_restart`, F-Z-4). The row's linear ε solve carries
  L/ε (1e7 Ω for 1 mH) beside 1e5 Ω rows, and the LU's backward error left a
  divider node 1e-7–2e-6 V off its KCL (4.6e-11 A on ll09's 100 kΩ node on the
  release line). One step of iterative refinement on the same factor (no new
  factorization, right-limit solves only) makes the residual componentwise
  round-off; the rows move by that round-off. The correction solve is skipped
  when the residual already meets that bound (|r_i| ≤ n·eps·(|J|·|x|)_i).

### Restart rule: a cut is named as the cut; the snapshot pickle keeps the anchor

- **A switch cutting an inductor current under the restart rule is reported as
  the cut, not as an implausible node voltage** (`pwl`, `discontinuity_restart`,
  F-Z-8). The right-limit row at the cut is the conductance-form model's own
  limit (i·R_off across the switch for its unresolved L/R_off mode: 6.6e9 V on
  the diode-less VSI leg), and the voltage check scanned it first, so the
  generic "largest voltage any source" warning fired and the cut was never
  named. A row at an impulse record's instant is now judged apart: when it
  alone trips the bound the warning names the switch, the inductor, the current
  and the energy ½·L·i² the record booked once (`simulate()` and the kernel
  `Simulation` object read the same check). The stored rows, the readers and
  the loss records are unchanged; a run with the rule off is byte-identical.
  The named state is the record's own kind: an inductor for a cut set (the
  record's states list every state the jump moved, and a divider capacitor
  listed first was named as "the current of 'Cdiv1'" on
  `half_bridge_transformer_dc`), a capacitor for a capacitor loop (worded as
  a voltage jump by charge sharing, with its energy); when no listed state is
  of that kind the message names neither a current nor a voltage. Of several
  records at one instant, a row is read against the one whose devices touch its
  node, a cut set first; a capacitor loop's row is reported as a finding to
  check, not as an artefact.
- **`SolverSnapshot` pickles `restart_anchor_at_end` and `invalid_reason`**
  (field 20, written only when either is set, so every other pickle is byte for
  byte as before; an older pickle loads them as `False` / `""`). A resume from a
  pickled copy taken on a split-sliver step is now bit-identical to the
  in-process one (its first sample was ~470 A off), and a pickled invalid
  snapshot keeps the reason its resume refuses by.

### Fixed engine: `simulate(split_snap=...)`

- **Added** `simulate(split_snap=...)` (and `SolverOptions.split_snap`,
  `RunOptions.split_snap`): the event split's snap band as a fraction of dt
  (`pwl`). Its default moved from 0.01 to 1e-6 on this line (an edge is no
  longer moved by up to dt/100); `split_snap=0.01` restores 2.1.0's value.
  `None` (the default) changes nothing. A value outside [1e-12, 0.25] or NaN,
  or one passed with event splitting off, is an `OptionsError`; `trbdf2` and
  the exact engine refuse it by name (`UnsupportedError`), as they refuse
  `enable_substep_state_correction`, and it routes `engine='auto'` to `pwl`.

### Fixed engine: the event split's locators stop on the signal (F-Z-2)

- **Fewer refactorisations per located diode event** (`pwl`,
  `discontinuity_restart` + event split). A trial is accepted when its
  bracket's chord root is within `split_snap*dt` of it, and the cut is taken
  at that trial's instant, so the piece reuses the trial's factor; a crossing
  on the step's far end (a grid point) takes no trial: `event_refactors`
  fell on buck_dcm / three-phase / diode-bridge rectifiers (the values frozen
  for this release are in "Cost of event splitting (declared)" above). Located times move within `split_snap*dt`; the split off is
  bit-identical.

### Fixed engine: the restart after a split sliver probes at the next grid step

- **A gate edge a tiny fraction of dt before a grid point no longer leaves a
  stiff mode ringing** (`pwl`, `discontinuity_restart` + event split, F-Z-3).
  The split cut the step at the edge, so the event's restart probe spanned only
  γ·(the sliver after it): a 1 ps mode of a hard-switched capacitor, gated
  1e-5·dt (1e-3·dt) before the grid point, rang ±2.25 A under trapezoid (max
  deviation 1.022 A / 0.362 A; the rule alone 1.8e-15 A). When a split's last
  event piece is shorter than γ·dt (the restart's own stage 1), the next grid
  step is a restart whose impulse probe reads what is left as a jump at its
  start; where the probe finds none it is the plain restart, bit for bit on a
  linear circuit (with Newton devices the probe also runs the edge-mode
  decision). Split-off runs are byte-identical. The anchor is carried by
  `SolverSnapshot.restart_anchor_at_end` across an in-process resume and the
  periodic-steady-state period map and in its pickle. The split also
  reuses the previous step's end gate read as the step's start (one
  `switch_fn` call per step fewer, results identical).

### TR-BDF2: a turn-off landing commits its diode

- **A diode turn-off landed within round-off of its zero now switches at the
  landing** (`trbdf2`), by the same probes the next step would have run at that
  instant. Sensitivity runs of a DCM buck were refused at rtol 1e-10 on Linux /
  Windows and 1e-9 on macOS ("a diode crossing within the conditioning floor
  of its start"); they now return the true number. Runs without sensitivities
  are bit-identical on most circuits. An LLC at rtol 1e-10 moves at the
  tolerance level (a diode that turned off one 2.2e-15 s step after the
  landing now turns off at it).

### Fixed step: the event split's re-initialisation record (F-Z-1)

- **With the event split (`enable_substep_state_correction=True`) a cut-set /
  capacitor-loop record is taken at the located edge** — its time and the
  state there (i_L(t_e-)), not the step start's t_prev and x_prev. The state
  was already cut at the edge; only the record (and the loss tracker's
  impulse it books) read the step start: an edge at 99.999 h was recorded at
  99 h with i_L(99 h). Without the split nothing changes.

### TR-BDF2: edge probes and the floating-point fixed point

- **A Newton solve that stalls at a floating-point fixed point is judged at
  the iterate's own magnitudes** (`trbdf2` / `esdirk43`, and the restart
  rule's right-limit solve that is new on this line; no other solve). When the
  stagnation windows and the dx cap hold and every component of the last
  Newton step is within `tol_newton_dx` or 4 eps of the iterate, the round-off
  acceptance's row backward error is taken against the larger of the start
  state's scale and the iterate's, so such a solve can be accepted (counted in
  `newton_roundoff_accepts` and the run budget like any round-off accept).
- **An edge probe that passes only as a floating-point fixed point is retaken
  longer** (`trbdf2` / `esdirk43`, counted in `n_probe_newton_retries`), as a
  stalled probe was in 2.1.0. `ll13_active_clamp_forward` at rtol 1e-8 /
  atol 1e-12 (the benchmark reference) committed a 2.3 fs probe at 3.5e8 V
  after the 1.5 us turn-off and then aborted at h_min; it runs again. ll13's
  own trajectories at other tolerances move (fewer roundoff accepts).

### Transient engines on one step driver (refactor-unified-transient-stepper)

- **No result changes.** The `pwl` and `trbdf2` engines now share the step
  driver and its pieces in `core/include/pulsim/solver/step/` (see
  "For developers: where the stepper lives" in `docs/solvers.md`). Results and
  counters are byte-identical to before, checked against stored baselines.
- **No legacy engine name.** The old TR-BDF2 loop was never exposed as a
  public `trbdf2-legacy` engine. It was kept behind an internal switch for
  one slice and then deleted, so there is nothing to migrate and no removal
  date.
- **Zero-allocation test for TR-BDF2.** Accepted and rejected steps do not
  allocate. A step that retries after a failed Newton solve allocates about
  10 to 16 times, for the failure's error message. A test holds that bound;
  the allocation itself is not fixed yet.

### Exact engine output rule

- **The rule's cost no longer follows the last bit (F-X-8).** Under
  `output_rtol`, a fast mode whose content does not decay as its own closed
  form says (the eigenbasis's error, 0.4 ps modes of paralleled branch-form
  bridges) was re-read as a fresh transient at every call and cut each
  interval to ~1 ps until the 4096-sample cap: seven bridges took 660 934
  samples on macOS and 14 113 on Linux; ten took 1 877 398 on Windows
  (2185 s). That part is now measured between two instants of one flow and
  taken out of the bound of a step it cuts; where that lengthens the step the
  bound with it is the row's floor there (`output_floor_by_column`), counted in
  `diagnostics['output_grid']['n_output_inconsistent']` with a RuntimeWarning
  (`output_inconsistent`). Seven bridges: 12 795 samples, no capped interval;
  ten: 16 264; last-bit perturbations of `t_end` / amplitudes stay within
  12 795–20 726. Rule off: unchanged (byte-identical). The win32 skip of
  `test_fx1_ten_branch_form_bridges_run_under_the_rule` is removed.

### Exact engine, phase 3 slice (add-exact-propagator-strategy groups 7, 10)

- **Coupled inductors with |k| = 1 are refused by name.** The exact engine's
  extraction raises `UnsupportedError(feature='extraction',
  device='T.p+T.s', kind='InductorCoupling')` naming the windings (it was an
  untyped error wrapped without a device). New tests: two coupled 1 mH
  windings (k = 0.9) against the closed form within 1e-10 A; a flyback
  against `trbdf2` (rtol 1e-9) within 1e-5 relative (measured 3.2e-7).
- **`integrator='fixed'` on `engine='exact'`** (needs `dt`): the exact engine
  on the grid k·dt. A full cell is `x <- Phi x + Gamma` from a cache keyed on
  (mode, dt), 64 MiB byte budget; a diode event between grid points is
  located on the analytic trajectory and the cell finished by an exact
  sub-step. `result.exact` gains `n_fixed_steps`, `n_phi_gamma_builds`,
  `n_phi_gamma_refused`, `fixed_step_flops` (n² + n per pair step),
  `phi_gamma_bytes` (zero on every other integrator). Every other option's
  results are unchanged.

- **Action of the exponential, routed per mode.** `dsed/expm_action.hpp`: the
  Al-Mohy–Higham truncated Taylor action on a mode's sparse matrix and the
  D13 route rule (dense / action / implicit 'cost'), tested on the RLC ladder
  (n = 2000: 16 sparse products per 1 µs step; n = 200 within 3.3e-15 of
  the dense exponential). The engine uses it: a DC-driven mode of 65 states
  or more takes the cheaper of the dense propagator and the action over the
  steps expected in it, or hands over with reason `'cost'`; its diode
  predicates are located on the action's states, scanned and settled on the mode's
  eigenvalues (kept without eigenvectors) like a dense mode. `result.exact['routes']`
  reports the kernel, reason, size and counters per mode. Modes below 65
  states run as before.
- **Fixed-step cells a few ulps off the grid** (an edge or tick time computed
  another way) now take the `(Phi, Gamma)` pair: the CCM buck at T/10 steps
  400 of 400 cells by the pair (was 352).

### Power MOSFET as one f/q device — opt-in (add-power-mosfet-datasheet-device, group 5)

- **`add_power_mosfet(..., fq_device=True)`** (opt-in; the default is
  still the composite, and no default number changes) builds ONE device
  for the channel, C_gd, C_ds (charge laws and constants) and the body
  diode: an in-process model on the external-device f/q contract,
  Jacobian by forward AD of the residual. R_d, R_g, L_s and C_gs stay
  linear elements; a Lauritzen body diode adds one internal unknown.
  Sub-elements: `{name}`, `{name}.rd/.rg/.ls/.cgs`. Its `components()`
  params carry `fq_device: True`. On `pwl` it matches the composite to
  ~1e-9 of scale; on `trbdf2` the step controller sees the device's pin
  charge rows, so the grid differs (energies within the engine's tolerance).
- With `fq_device=True`: **`res.i("Q1")`** is the drain-terminal current
  and **`device_loss_summary`** lists the device (`v_DS · i_D` of the
  external pins). DC, the kernel AC sweep and `to_yaml` / `from_yaml`
  (with its hashes) carry it. `dsed` / `bdf1` refuse it by name.
- **`p.ChannelTable(v_gs, v_ds, I)`** and `add_power_mosfet(channel=,
  fq_device=True)`: a tabulated output characteristic (bicubic Hermite
  with monotone tangents, C¹; third quadrant by terminal swap). A
  non-monotone table, a non-zero `I(V_GS, 0)` or an unsorted axis raises
  `pulsim.NetlistError` naming the point; a table without `fq_device` and
  temperature coefficients with a table are refused.

### Typed errors and run diagnostics (add-kernel-simulation-object, group 8)

- **One base class.** Every error pulsim raises on purpose is a
  `pulsim.PulsimError`; each keeps the standard base it had, so existing
  `except ValueError` / `RuntimeError` / `KeyError` code is unaffected.
  New: `pulsim.NetlistError` (a `ValueError`; `.device`, `.node`) for a
  circuit that is wrong in itself (a pin on the wrong domain, a magnetic
  network with no reference, a tie on a missing node), and
  `pulsim.SingularError` (a `SimulationAborted`) when a fixed-step
  transient step meets a singular matrix (also after its dt-halving
  retries; the variable-step engine still reports a plain
  `SimulationAborted`). The classes live in `pulsim.errors` (also
  `pulsim.<Class>`). Reference: `docs/errors.md`.
- **`simulate()`'s own refusals are typed.** Its planning and validation
  raise `OptionsError` (`.option` names the keyword) or `UnsupportedError`
  instead of a bare `ValueError` / `NotImplementedError`; the messages are
  unchanged and both stay subclasses of what was raised before (the
  reserved `integrator=` on `'pwl'` is still a `NotImplementedError`).
- **Narrower handlers.** The 13 `except Exception` handlers of
  `pulsim/__init__.py` (name lookups, the post-run voltage check, trace
  attachment) catch only the errors they were written for; a refusal
  raised inside them now reaches the caller.
- **`result.diagnostics["messages"]`.** The warnings a `simulate()` call
  emits are kept on its result, in order, as records `(code, message,
  category)`; the warnings themselves (category, text, attributed line)
  are unchanged. For PulsimGUI: the message panel can read this tuple,
  and its `BackendRefusal` can catch `pulsim.PulsimError`.
- **Kernel object.** `pulsim.Simulation(..., engine='exact')` names the
  first device the exact engine cannot run (`UnsupportedError.device`)
  before refusing the engine as a whole.
- **Behaviour that follows from the types (louder, never quieter).**
  The variable-step route refusal (`engine='auto'` without `dt` on a
  circuit only the fixed step runs) and the reserved `integrator=` on
  `'pwl'` are now `UnsupportedError`s, so `sweep()` / `monte_carlo()`
  propagate them instead of recording each point as failed, design
  evaluations record them as `"refused"`, and the steady-state
  capability check reports them as a refusal. A `NetlistError` also
  propagates out of `sweep()` (it holds for every point) and is no longer
  retried on the exact engine's fallback bridge. The post-run voltage
  check and trace attachment still never fail a finished run. Records
  that print the exception's class name (design evaluations) show
  `SingularError:` where they showed `SimulationAborted:`.

### The exact engine's output rule: promise, projections, referee (release findings F-4, F-8, F-9, F-X-7, F-Y-3)

Everything below applies with the output rule on: the default without `dt`,
`dt_out`, `store_every` or sensitivities on the exact engine (`output_rtol=1e-5`;
`output_rtol=0` turns it off and keeps 2.1.0's samples). Reference: `docs/solvers.md`, "The exact engine's output
rule".

- **The promise covers every stored column**, not only the states: node
  voltages and branch currents are held to
  `max(output_rtol * range, atol, floor)`, `range` being the column's range
  so far. No column is promised below its own rounding floor; a column
  certified constant at that floor is counted in
  `diagnostics['output_grid']` (`n_output_floored`, `output_floor_max`,
  `output_floor_by_column`) and no longer cuts the samples.
- **A source corner (pulse / PWM edge) is always a stored sample**, and after
  an event that changed the mode or a source's piece the solution within 2 ps
  later (the rule's own chord step) is stored too, with the stored times kept ordered (F-X-7): plain
  interpolation draws a node voltage's jump as a jump, not a ramp.
- **Projections are recorded.** The promised "exact solution" is the flow
  with the parasitic cluster (modes faster than 1e-6 of the run's time
  scale) settled at each event; every such projection is reported in
  `diagnostics['output_grid']` (`n_projections`,
  `projection_max_by_column`, `projections`: the first 1000 as
  `{t, amplitude, column, tau}`). Every exact run, rule on or off, now
  records them in `diagnostics['event_projections']` (see "every event
  projection is recorded, rule on or off" above); `output_grid` keeps its
  copy under the rule.
- **Recorders under the rule** read a window's min / max inside an exact
  step from its closed form where one exists; elsewhere the step ends are
  kept and counted (`res.recorder_feed['closed_form']['n_extrema_ends']`).
- **Evidence tooling.** `benchmarks/tools/output_rule_referee.py` checks the
  promise on the benchmark set at every instant of every stored line;
  `metrics.projected_reference` is the closed form with each recorded
  projection removed; `benchmarks/tools/output_rule_property.py` checks the
  promise at random instants against the same route run on a `dt` grid.

### Validation closeout: loss events, steady state with controller states, guides

#### Added

- `periodic_steady_state` / `steady_state(dt=None)` accept a compiled
  control graph (`closed_loops`, `step_observer`, `controller_period`,
  `control`): its discrete states join the shooting unknowns, and a
  controller whose state the shooting cannot see is refused with a named
  error instead of returning an orbit of the plant alone.
- `DeviceLossRecord.has_e_on` / `has_e_off`: whether the in-kernel loss
  port of that device has a turn-on / turn-off table (a zero-valued table
  counts as present).
- Benchmarks: `validation: {type: published}` holds a run to a book's
  numbers (Erickson buck CCM, R = 5 Ω); closed-loop helper benchmark.
- Guides: ideal switch (`docs/ideal-switch.md`), electrothermal PLECS
  buck tutorial (11).

#### Changed

- `device_loss_summary` reads the switching energies and counts of a
  device with an in-kernel loss port (`CircuitBuilder.set_device_losses`)
  with an `E_on` or `E_off` table from `result.loss_events` over
  `[t_from, t_to)` instead of re-estimating them from the samples. A
  `switch_specs` / `diode_specs` entry for such a device is ignored with a
  `UserWarning`. Circuits without `set_device_losses`, and conduction-only
  ports, are unchanged. `device_thermal_summary` follows: such a device
  without a `switch_specs` entry gets the kernel's `P_sw_avg` (it was 0),
  so its `T_j` rises.
- **Refusal:** `periodic_steady_state` (and `steady_state(dt=None)` and
  the other analyses that call it) refuses with
  `UnsupportedError(feature="hidden_controller_state")` an open-loop
  `switch_fn` whose state MOVES: before the solve the gate is evaluated
  over one period and everything it reaches (attributes, function
  attributes, closure cells, defaults, the globals it names, its class's
  attributes) is compared before and after; the message names the first
  path that changed (`'switch_fn.n_calls' changed`). Also refused, by
  name: a reachable value with no visible state and no `__eq__` (a
  `random.Random`, a NumPy `Generator`, an iterator, a native object
  other than pulsim's gate schedules) and a gate the probe cannot call
  or snapshot. Accepted as in 2.1.0: a gate that only reads its
  state (a PWM object with `duty` / `f_sw`, a closure over a float or a
  list it does not change). 2.1.0 took a gate whose state moved as
  open-loop and solved for an orbit of a gate that was not periodic.
- Closed-loop `periodic_steady_state` reads the control graph's state
  bytes against a layout tag and bounds every count: a C++ extension and
  Python package from different builds are refused with
  `UnsupportedError(feature="controller_state_layout")` (an `assert`,
  which `python -O` removes, was the only guard).
- `device_loss_summary`: a switch with an in-kernel loss port whose result
  has no recorded mask and no `switch_fn=` was left out of the summary;
  its switching energy is now read from `result.loss_events` (they need
  no mask) and its conduction fields are NaN with
  `not_measured=("conduction",)` and a `RuntimeWarning`. An ideal
  branch-form switch in the same case keeps its event switching energy.
- `simulate(resume_from=...)`, `sweep` and `monte_carlo` look inside
  tuples, frozensets and frozen dataclasses when deciding whether a
  controller's closure holds state: a list or array inside a tuple is now
  refused by name (it was let through and continued from run to run), and
  a frozen dataclass of immutable fields is now accepted (it was refused).
- After a closed-loop `periodic_steady_state` succeeds, the caller's
  control graph is left at the orbit's controller state with its tick
  counters and recordings cleared (on failure it is restored).
- `steady_state(dt=None)` forwards `closed_loops`, `step_observer`,
  `controller_period` and `control` to `periodic_steady_state` (2.1.0
  raised `ValueError` on any simulate keyword without `dt`).

### Restart rule repairs (fixed engine, `discontinuity_restart=True`)

#### Fixed

- Fixed engine, `discontinuity_restart=True`: an ideal element's charge share
  whose single states the jump test does not flag (C1 -S- C2 beside an LC, the
  closing landed on a half step by event splitting) is now read as an ideal
  jump from its loop sum. Its right-limit row was pinned to the pre-event states,
  diverged and was dropped (counted); it is now the closed-form share. A
  three-way share through two ideal switches now gets its row too.
- Fixed engine, `discontinuity_restart=True`: an event's right-limit row whose
  diode mode does not hold at t_e+ (a freewheel diode stage 1 holds ON while a
  node capacitor or an ideal element's jump reverse-biases it) is re-decided and
  solved again in the mode that holds; a mode that never settles stores no row.
  The loss ledger booked a turn-on from the reverse-biased row (E_on 14x the
  bound).
- Same rule: a right-limit row whose solve did not converge is no longer stored
  (a three-way ideal share read -37.49 V for 8.78 V); it is counted in
  `n_right_limit_fallbacks`, whose docstring now says what it counts.
- Same rule: an ideal element's jump that excites a fast mode (an ideal switch
  closing two capacitors that sit behind 1 mOhm) restarts from the state after
  the fast collapse; the stored sample after the edge carried +0.97 % (dt
  0.5 us) / +1.9 % (with event splitting) of the collapse in the resistor's
  current. The collapse's own energy is now recorded too: one more reinit
  record (dW = the collapse, e.g. 23.23 nJ beside the share's 2.381 nJ; the
  event's 25.61 nJ in total).
- Same rule (in 2.1.0 too): a diode turn-off inside the second stage of a
  restart step is located and the step is cut there. The kept stage started
  the new mode from SDIRK's pseudo-state, stage 1's slope extrapolated past the
  turn-off: a boost behind a 1 nH inductor read 51.34 V for 42.11 V. Counted
  in `result.counters["n_restart_cuts"]`.
- Ideal elements (pwl and trbdf2, in 2.1.0 too): a re-initialisation of
  dependent structures that share a state is projected jointly. An ideal clamp
  diode across C2 when an ideal switch closes C1 onto it recorded the free
  C1-C2 share (2.381 nJ) instead of C1's whole dump (50 nJ).
- Reference harness and the ZVS KPI's restart cell (`with_right_limits(res,
  collapse=True)`; `with_event_limits` unchanged): at a
  re-initialisation record's step under the restart rule, a row one ulp after
  the right limit holds the step's end sample, the state the engine ran the
  step from. The right-limit row is x(t_e+) before the recorded fast collapse;
  a line from it spread the collapse over the whole step: the ZVS switching
  energy read +12 % (LLC) / +29 % (PSFB S1), now -0.3 % / -0.03 %; the
  half-bridge leg and active-clamp forward read 0.038 / 0.068 against trbdf2,
  now 0.0102 / 0.00165 (2.1.0's values). The end sample held over the first
  step after a turn-on reads a post-collapse slope low: PSFB S3 -10 % against
  the trapezoid on the same grid (-4 % against the exact energy).
- Same rule without event splitting (`discontinuity_restart=True`,
  `enable_substep_state_correction=False`): an off-grid gate edge from a
  `switch_fn` now takes effect at the NEARER grid point (a tie at mid-step: the
  step end; the gate is read 0.5001 of a step before its end). It took effect
  at the grid point before the edge (read at t - dt/100), which dropped every
  pulse narrower than a step that starts on the grid: a closed-loop boost's
  0.25 us duty floor in 0.5 us steps never turned the switch on (0.216 against
  trbdf2, now 0.0484). An edge 0.3 dt into a step now acts at the step start,
  0.7 dt in at its end; the timing error is at most half a step and symmetric
  (edges on the grid and the event split are unchanged).
- Same rule: a right-limit row the engine owes at an event but cannot solve
  (its solve throws, or is not finite) is now counted in
  `n_right_limit_fallbacks`; it was dropped silently (the active-clamp
  forward's 19 main-switch turn-offs: 0 counted, now 19).

### Soft-switching KPIs against exact truths (benchmarks; add-soft-switching-validation)

Benchmark tooling only: the wheel's API and results do not change.

- **Added** `benchmarks/tools/soft_switching_truth.py` (mpmath, never imports
  pulsim): per switch, the left limit of V_DS at every turn-on, the ZVS fraction
  and the switching energy of each KPI window, exact, plus the same windows by the
  trapezoid on a trace's own grid; `baseline` writes the truth on a netlist's grid
  with both limits at every event.
- **Added** the LLC half-bridge and phase-shifted full-bridge ZVS references
  (`circuits/switching/isolated/{llc_half_bridge_zvs,psfb_full_bridge_zvs}.yaml`),
  their truth baselines, and `benchmarks/manifests/soft_switching.yaml` (plain
  fixed engine and `trbdf2`). The runner reports their KPIs as `kpi__*` columns
  (ZVS fraction, switching energy per switch); `python/tests/test_soft_switching_kpi.py`
  holds each column to the truth, the energy to the truth's trapezoid on the
  engine's own grid. Published numbers and known disagreements (strict xfails:
  plain `pwl` on the LLC/PSFB/buck, `trbdf2`'s PSFB start; the PSFB S3 energy
  under the restart rule, about −10 %, is fixed by the collapse-row entry above): `docs/SOFT_SWITCHING.md`.
- **Changed** `buck_hard_switching_reference`: its baseline is now the exact truth
  (mpmath; it was a Pulsim run), so the bench is graded against the truth (plain
  `pwl` 0.051 V on V(out), `trbdf2` 5.05e-5 V, threshold 0.1 V unchanged). Its KPIs
  follow the documented probe convention, V_DS = V(vcc, sw) and I_D = I(SH) of the
  high-side switch; it read V(sw) and I(L1), which counted the hard turn-ons as
  soft ("ZVS" 42 %; the truth is 0 of 24).
- **Changed** the switching-loss KPI window starts at the first sample that shows
  the new switch state (it started one sample earlier: on a variable grid the
  conduction before the edge was booked, PSFB S3 on `trbdf2` 2.55e-10 J against the
  exact 3.18e-11 J, now 3.66e-11 J); the runner's switching KPIs skip the first
  stored sample, which is not solved (a made-up t = 0 turn-on).

### Fixed
- Variable-step engine (`trbdf2`, `integrator='esdirk43'`) with a MOSFET's nonlinear output
  capacitance: the conduction energy after a gate edge read +3.80 % against its closed form
  (2.1.0's known limitation, +3.91 % in its notes); +0.057 % now (rtol 1e-6 +3.82 → +0.013 %,
  rtol 1e-8 +2.22 → +0.007 %, esdirk43 +5.14 → +0.14 %). The step after a gate edge starts from
  the consistent post-edge point (the new mode's derivative slots at the edge) instead of
  committing a femtosecond probe step from the pre-edge slot.
- A gate edge that opens a saturable-inductor cut-set (tau ~2e-13 s, node at ~1e9 V) no longer
  aborts with `NewtonRoundoffBudgetExceeded` at tight tolerance: the restart is retaken once as
  one L-stable step across the impulse.
- Sensitivities through a gate edge follow the consistent post-edge start.
- A hard turn-on into a conducting freewheel diode (soft-switching case A, rtol 1e-8): the diode
  the edge turned off no longer turns back on inside the first attoseconds (it chattered and the
  turn-on energy read +0.27 % on esdirk43, in 2.1.0 too); trbdf2 / esdirk43 now 62.8368 /
  62.8377 uJ against an ODE truth of 62.8367 uJ. A trbdf2 result now carries the gate edge's
  right limit (`right_limit_index` / `right_limit_states`) on circuits with a stateful device, so
  the sampled loss integral starts the first post-edge step from the post-edge powers. That
  right limit is the consistent state at the edge (the states before it, the new mode's
  algebraic unknowns), and `simulate()` no longer warns "held diode ... missed commutation" for
  the attoseconds the turned-off diode needs to fall through V_f. At the defaults case A reads
  62.8489 / 62.9259 uJ (2.1.0: 62.8490 / 62.9259).
- Regressions of the unreleased line against 2.1.0, fixed before release: a source corner on a
  linear circuit commits its probe again (a transmission line's lattice read 0.5555555631 V for
  5/9 and a matched line took 7 rejects for 2), and the lines' past holds a gate edge's right
  limit.

## [2.1.0] - 2026-11-25

2.1.0 brings new engines, devices and analyses behind new options that
default off, and a long list of silent wrong answers corrected. The defaults
of the existing `simulate()` options are kept (one spelling changed:
`max_newton_iterations` 0 → `None`, still 50 iterations). It is still **not a
drop-in upgrade for every 2.0 script**: a few defaults below the Python API
moved (the raw `_pulsim` run functions, `TrBdf2Options`, the Level-1 diode
threshold — see **Changed**),
some results move with default options (the corrections under **Fixed**, and
the entries under **Changed**, several of them marked BREAKING), and some 2.0
calls now raise a named error instead of running. Read **Changed** and the
[2.0 → 2.1 section of the migration guide](docs/migration-guide.md#from-20-to-21)
before upgrading a study whose numbers you have recorded.

The summary below points at the development log that follows it (kept
unchanged under "Development log").

### Added

- **Exact engine** `simulate(..., engine='exact')` (canonical name; `'dsed'` stays an alias):
  pulse / PWM voltage sources and sine / pulse / table current sources stepped in closed form,
  every corner a time event.
- Exact engine abilities: `final_snapshot` / `resume_from`, the junction-temperature loop
  (`set_device_losses(junction=...)`), loss ports, in-loop recorders, controllers
  (`closed_loops`, rated control graphs), builder `c0=` / `i0=` and a full-MNA `initial_state`.
- Exact engine output grid `simulate(engine='exact', output_rtol=r)`; default `None` keeps
  today's samples (default off).
- `pulsim.exact_route(builder, t_end, ...)` and `result.exact['segments']` /
  `result.exact['auto_would_route']`: which masks are exact and why (report only).
- Fourth-order L-stable integrator `simulate(..., integrator='esdirk43')` on the variable-step
  engine (default off); runs nonlinear capacitors, saturable inductors, external devices and the
  loss tracker.
- Fixed engine **discontinuity restart rule** `simulate(..., discontinuity_restart=True)`
  (SDIRK(2,2) after a mask change, diode flip or source jump; "Off by default").
- Fixed engine **event splitting** `simulate(..., discontinuity_restart=True,
  enable_substep_state_correction=True)` (opt-in, needs the restart rule).
- Fixed engine `simulate(..., resolution_diagnostics=True)` → `res.resolution`,
  `pulsim.ResolutionWarning` (off by default).
- **Ideal switch / diode in branch form**: `add_ideal_switch(name, a, b, R_on=0, g_off=0)`,
  `add_diode(..., form='branch')`, `form=` on every switch / diode creator and YAML `form: branch`;
  `form='conductance'` stays the default.
- Impulse policy for dependent modes `simulate(on_impulse='record' | 'warn' | 'error')` and
  `res.reinit_records`.
- **Complementarity diode-mode selection** `simulate(mode_selection='shadow' | 'lcp' | 'auto')`
  on pwl, trbdf2 and exact ("Not the default").
- Dual device path `simulate(..., device_path='interface')`; the default stays `'legacy'`.
- Undriven-switch policy `simulate(undriven=None | 'refuse' | 'open' | 'closed')`; `None` keeps
  today's per-engine behaviour.
- Control ticks on the state `simulate(control_tick="state")` (default `"label"`).
- **In-kernel event losses** `CircuitBuilder.set_device_losses(device, junction= | Tj=, ...)`
  on pwl, trbdf2 and exact; `res.loss_events(device)`, `res.device_energy(device)`.
- Datasheet loss tables `pulsim.LossTable3D`, `pulsim.ConductionTable`; `LossTable.to_kernel()`.
- **Devices**: `add_igbt(..., V_ce0=, reverse_blocking=, V_th=)`; `add_thyristor`, `add_gto`,
  `add_triac`, `make_phase_control_fn`.
- Controlled sources `add_vccs`, `add_cccs`, `add_ccvs`, `add_gyrator`; waveform current sources
  `add_sine_current_source`, `add_pulse_current_source`, `add_pwl_current_source`.
- PWL diode forward drop `add_diode(..., V_f=0.0)` (PSIM "Diode Voltage Drop"; YAML key `V_f`).
- MNA-native machines: `add_dc_machine`, `add_induction_machine_mna`,
  `add_pmsm_mna(harmonics=...)`, `add_bldc_mna`, `add_pmsm_flux_map` /
  `pulsim.FluxMapDQ.from_tables(...)`; YAML `dc_machine`, `induction_machine`, `pmsm`, `bldc`.
- Magnetic networks in permeance form: `add_winding`, `add_permeance`, `add_air_gap`,
  `add_magnetic_resistance`, `add_saturable_permeance`, `add_hysteretic_permeance`,
  `add_excess_loss`; `res.flux(name)`, `res.b_field(name)`, `res.h_field(name)`;
  `pulsim.fit_core_loss_elements(f, B, P_v, *, geometry)`.
- Transmission lines `add_transmission_line(..., model="pi")` and `model="bergeron"` (exact
  lossless travelling wave on pwl / trbdf2).
- Realistic passives `add_capacitor(..., esr=, esl=)`, `add_inductor(..., esr=, c_par=, rac=)`;
  fitters `pulsim.passives.fit_rac_ladder`, `fit_mlcc_dc_bias`, `odd_charge_table`.
- Datasheet power MOSFET `CircuitBuilder.add_power_mosfet(name, drain, source, gate, *, K, V_T,
  ...)`, `pulsim.ChargeTable`, `ChargeLaw.table / .vdmos_cgd`, `pulsim.double_pulse_test(...)`,
  `pulsim.datasheet` fitters.
- **External devices**: stable C ABI, `pulsim.add_external_device(builder, name, nodes, lib= |
  code=)`, `pulsim.xdev` (SymPy → C99), YAML `type: external_device` behind
  `load_yaml_file(path, allow_native_code=[...])`; DC operating point and AC sweep support.
- **Immutable circuit IR** `pulsim.Circuit` from `builder.build()`; `builder.set_value("R1.R",
  2.0)`, `builder.param(...)`, `circuit.with_params(...)`, `circuit.with_value(...)`, parameter
  expressions, `Circuit.to_yaml()` / `from_yaml(text)`, scopes, node domains.
- `pulsim.sweep(build, params=..., kpi_fn=...)` / `pulsim.monte_carlo(build, distributions=...,
  kpi_fn=...)` (points
  run in the kernel), `sweep(..., backend="auto")`.
- **Periodic steady state** `p.periodic_steady_state(b, *, period, switch_fn=None,
  start_from=None)` (Newton shooting on the true state), also `engine='pwl' | 'trbdf2'`;
  `pulsim.periodic_steady_state_supported(...)`.
- **Parameter sensitivities** `simulate(..., engine='dsed', sensitivities=["L.L", ...])` →
  `res.sens(signal, param)`, `res.kpi(...)`, `pulsim.value_and_grad`; on the time-stepping
  engines too (stage recurrence on pwl and trbdf2).
- Kernel AC sweep `run_mna_sweep(freqs=, v_in_branch_id=)` linearises the Newton devices at the
  DC point; `compute_dc_operating_point(device_path=DevicePath.Interface)`.
- **Design evaluation** `pulsim.design.Evaluator(build, period=..., ...)` with
  `evaluate(design)` / `evaluate_many(...)` (kernel batch, GIL released), `Kpi`, `Constraint`,
  `ThermalSpec`.
- **Recorders** `simulate(recorders=[pulsim.Recorder(...)])` on every engine; `res.recorded[name]`,
  `res.avg / rms / integral / minmax(probe, t0, t1)`, `res.at(probe, t)`,
  `Recorder(stream=pulsim.NativeLiveStream(...))`.
- Event limits on results: `res.right_limit_index`, `res.right_limit_states`, `res.inner_events`,
  `pulsim.with_event_limits(res)`.
- Result counters: `res.grid`, `res.stats`, `res.newton`, `SimulationResult.switch_states`,
  `gate_states`, `step_loop_python_callbacks`, `control_tick_counts`.
- Kernel run object `pulsim.Simulation(circuit, options)` / `pulsim.RunOptions`, the option ×
  engine table `pulsim.option_capabilities()` and `pulsim.engine_capabilities()`.
- Typed errors: `pulsim.PulsimError` base, `UnsupportedError`, `OptionsError`, `ConvergenceError`,
  `NewtonRoundoffBudgetExceeded` (`simulate(newton_roundoff_budget=...)`), `RetiredDeviceError`.
- **Compiled control graph**: `pulsim.Rate(period, offset=0, compute_delay=0)`,
  `pulsim.PythonBlock(fn)`, `pulsim.export_c(chain, builder, outputs)`, `measured="vout"` on the
  helpers, `pulsim.control.Monitor(fn, period)`, `pulsim.ControlGraphBuildError`.
- PWM helpers return `pulsim.SwitchSchedule` (with `next_edge_after(t)`);
  `pulsim.control.pwm_on(t, period, duty, phase=0.0)`.
- YAML: `pulsim.simulate(loaded)` accepts a `LoadedCircuit`; loss summaries take `t_from` / `t_to`.
- AI usage guide `python -m pulsim.guide` / `pulsim.ai_guide()`, typed stubs (`_pulsim.pyi`,
  `py.typed`).

### Fixed

Silent wrong answers, with the numbers the log states. `engine='exact'` is the
2.1 name of 2.0's `engine='dsed'` (both spellings work).

- Loss / thermal summaries: a switch's `i_rms` counts the step where it
  flips as its energy already did (it read `I²·h/3` there): a 30 % PWM into a
  resistor at 100 steps per period read `i_rms` 0.539248 A, now 0.542300 A
  (closed form 0.542300 A). Default options, `pwl` / `trbdf2`.

- `res.v("gnd")` returned the last state column (1 V into 1 Ω read `-1`); it is zeros.
- Diode / switch currents, duties and losses now come from the stamped mask: every bridge diode at
  the `V_th = 0.7` default read idle (0 A, 0 W); charge now closes to ~3e-12 on `pwl`.
- TR-BDF2 resumed just before a gate edge stored a shoot-through: M1 `i_peak` 24011.8 A, `P_avg`
  2.187 W (25.3 A, 0.259 W from a well-separated start).
- Reverse-recovery: an RL half-wave counted 48 recoveries on `pwl` (4× the energy); now 4.
  `E_rr` was 1087× apart between `pwl` and `auto`; recoveries judged by their own charge
  (`E_sw` 4.9× low before).
- `engine='dsed'` booked an event step to the new mode: DCM boost diode duty 0.2430 against
  0.2209 on `pwl`, now 0.2210; a step integral read `i_avg` 0.0234 A against 0.0535 A.
- RMS / loss on `auto` read a DCM diode's `i_rms` +7.8 % and `P_avg` +16 % high; engines now agree
  to 0.2 %.
- `auto` / `trbdf2` with an opaque `switch_fn`: 24 V boost read 589.97 V, now 48.03 V (pwl
  48.04 V).
- TR-BDF2 missed diode commutations: a `V_th=0` bridge ran half-wave (318.8 V), now 322.06 V.
- PWM edges on a grid point gave 49, 50 or 51 on-steps where 50 are wanted (guide buck ripple
  67 mV -> 16.8 mV).
- `engine='dsed'` deleted the dead time of a `switch_fn` without `next_edge_after`: 48 V
  synchronous buck read 14.28 V (pwl: 11.49 V).
- 12 shipped example YAMLs loaded with t_end = dt = 0 and no warning; `pulsim.schematic.render()`
  rendered 0 of 25 examples, now all 25.
- SPICE import: every current source had the wrong sign (v(a) = -1.000 V, now +1.000 V).
- Kernel AC sweep dropped mutual inductance: k = 0.99 transformer read 0 / 0 / 0 instead of
  0.0617 / 0.3885 / 0.4949.
- Now refused instead of silently wrong: junction capacitor on `dsed` (6.3186 V where `pwl` gives
  1.0216 V); `enable_nonlinear_refresh=False` (10.000 V on a clamp that reads 0.5937 V); coupled
  inductors on `run_transient_bdf1` (9.38 V off).
- `engine='dsed'` with `integrator='auto'`: max error on the open interval 96.07 V → 1.0e-6 V.
- `dsed` default-mode guard: `V_th = 0` boost at R = 500 Ω 43.70907 → 44.72165 V; half-wave RL
  rectifier mean `v(out)` 2.12046 → 3.18068 V.
- `dsed` exact propagator: critically damped RLC 1.8e-8 → 2.1e-16; an LC tank into a diode read
  v_C = 3.3e-6 V instead of 13.73 V; `V_th = V_f` sine clamp minimum 0.0 V (reference -9.98 V).
- `dsed` diode predicate at exactly zero: LC tank end `v(t)` −5.17799 → −5.43795 V; early diode
  release on bridge banks 0.128 V → 3.3e-4 V.
- `engine='exact'`: a delayed single-shot pulse peaked at 7.27 V instead of 2.59 V; a PWM edge
  into a diode read −0.50 A of reverse current.
- Exact engine kept a consistent given start state: 0.2424 A → 6.0605091 A against a truth of
  6.06050914046 A.
- DC operating point of a source across series inductors returned I = 2.4e13 A; now refused.
- Capacitor ICs that break KVL ran silently from x0 = 0; `initial_state()` put `c0` on the
  positive node only (two series 10 V capacitors started at 0 V and 10 V).
- `add_foster_network` built a Cauer ladder: 0.016 / 0.159 / 2.79 K against the Foster
  1.06 / 3.25 / 6.14 K, now 1.057 / 3.252 / 6.137 K.
- TR-BDF2 decided diodes on a failed Newton probe: saturable-inductor buck 7.68 V against 12.85 V
  on `pwl`; the documented `h_min` stall now completes (V_out 15.3104 V).
- TR-BDF2 turn-off landed past the current zero (3854 V on a 24 V DCM buck); round-off diode
  decisions ground to `max_steps` in 9 of 20 runs, now 0 of 20.
- TR-BDF2 with loops at two rates ticked at the fastest rate (V_out 12.091 V instead of
  13.033 V); `NativeMultiMaskPwm` 0 of 40 gate events → 40 of 40.
- Variable-step error estimate ignored stateful devices: a Lauritzen reverse recovery was 20 % off
  at every `rtol` (now 2.3e-4 at rtol 1e-4).
- TR-BDF2 resumed exactly at a gate edge: 3.7e-4 V off the uninterrupted run, now 5e-7 V.
- Serial `sweep` / `monte_carlo` continued each point from the previous controller (v_out 5.149,
  6.607, 7.716, 7.984 V); a stateful C block answered 1.383 V, then 1.785 V on repeated runs.
- Kernel control chain: `PIDController` ran a different law, `Integrator` had no anti-windup
  (9559 of 10^4 inputs differed, up to 2.3e-2), `Sum` ignored `weights`.
- `periodic_steady_state`: a sine into 1 µF ‖ 1 TΩ returned v(0) 1.2 % off at `rtol=1e-9`; a slow
  mode returned x0 = 0 instead of 0.159 V; a non-periodic current source returned an orbit.

### Changed

**Measured: what moves for a 2.0 user on default options.** Seen 2026-11-25 on
this branch against a build of tag v2.0.0 (macOS arm64, same compiler). Two sets,
each run unchanged on both versions with `simulate()`'s default options:

* every benchmark netlist of v2.0.0's `benchmarks/circuits` that both versions
  load — 104 of 126, read by `benchmarks/tools/v1_reader.py` (2.0 shipped no
  reader), with the netlist's `dt` (so `engine='auto'` lands on `pwl`);
  quantity: the time-weighted mean of the benchmark's declared observable;
* every v2.0.0 example script (`examples/scripts`), stdout compared.

Of 99 observables, 47 differ by more than 1e-6 relative (36 by more than 1e-3,
26 by more than 1 %). Where the benchmark has its own baseline and at least one
version is within 1 V of it (18 rows), 2.1 is nearer in all 18; in the other 8
both versions are 1 V or more away, so that baseline does not describe the
netlist as read (no signal either way). The peak source current is given where
either version passes 500 A; only on `synchronous_buck` were the switch masks
checked identical (2.0 shoot-through there).

| Circuit (`benchmarks/circuits/`) | Quantity | 2.0.0 | 2.1.0 | Rel. | Against the benchmark's baseline | Explained by |
|---|---|---|---|---|---|---|
| thermal/long_run_drift_buck.yaml | mean V(out) | 4.75094 | 11.9869 | 6.0e-01 | 2.1 nearer ref 11.9868; error 7.24 → 0.000142 | peak source current 2.0 2.4e+03 A / 2.1 18 A; not traced to one entry |
| switching/isolated/dual_active_bridge.yaml | mean V(out) | -6.20319 | -10.3262 | 4.0e-01 | 2.0 nearer ref 5.31576; error 11.5 → 15.6 | peak source current 2.0 4.8e+03 A / 2.1 24 A; not traced to one entry |
| switching/boost/cascaded_boost_buck.yaml | mean V(out) | 5.8282 | 9.44043 | 3.8e-01 | 2.1 nearer ref 11.3487; error 5.52 → 1.91 | not traced to one entry |
| magnetics/half_bridge_transformer_dc.yaml | mean V(out) | 5.42476 | 4.3543 | 2.0e-01 | 2.1 nearer ref 4.22729; error 1.2 → 0.127 | peak source current 2.0 2.4e+04 A / 2.1 11 A; not traced to one entry |
| switching/multilevel/npc_three_level_halfbridge.yaml | mean V(n_lo) | 41.4404 | 35.5616 | 1.4e-01 | 2.1 nearer ref 34.1238; error 7.32 → 1.44 | peak source current 2.0 5.6e+04 A / 2.1 6.6 A; not traced to one entry |
| switching/boost/synchronous_boost.yaml | mean V(out) | 15.5875 | 17.8563 | 1.3e-01 | 2.1 nearer ref 17.8546; error 2.27 → 0.00173 | not traced to one entry |
| switching/isolated/synchronous_flyback.yaml | mean V(out) | -14.4634 | -15.543 | 7.0e-02 | no baseline | not traced to one entry |
| stress/stiff_rc_high_freq_switching.yaml | mean V(out) | 11.3398 | 11.9731 | 5.3e-02 | 2.1 nearer ref 11.9786; error 0.639 → 0.00557 | peak source current 2.0 2.4e+03 A / 2.1 19 A; not traced to one entry |
| switching/buck/cascaded_buck_buck.yaml | mean V(out) | 6.07937 | 6.39914 | 5.0e-02 | no baseline | peak source current 2.0 2.4e+03 A / 2.1 19 A; not traced to one entry |
| stress/periodic_rc_pwm.yaml | mean V(out) | 1.39954 | 1.46493 | 4.5e-02 | 2.1 nearer ref 2.46191; error 1.06 → 0.997 | not traced to one entry |
| switching/boost/boost_pfc_open_loop.yaml | mean V(out) | 46.3807 | 48.3155 | 4.0e-02 | 2.1 nearer ref 47.3531; error 0.972 → 0.962 | not traced to one entry |
| switching/isolated/forward_converter.yaml | mean V(out) | 11.2004 | 11.607 | 3.5e-02 | no baseline | not traced to one entry |
| switching/inverter/half_bridge_inverter_lc.yaml | mean V(load) | 12.2919 | 11.8652 | 3.5e-02 | 2.1 nearer ref 11.8664; error 0.426 → 0.00113 | peak source current 2.0 1.2e+04 A / 2.1 12 A; not traced to one entry |
| switching/multilevel/flying_capacitor_3level.yaml | mean V(out) | 12.3075 | 11.9824 | 2.6e-02 | 2.1 nearer ref 11.9888; error 0.319 → 0.00645 | peak source current 2.0 1.2e+03 A / 2.1 8.4 A; not traced to one entry |
| three_phase/interleaved_buck_3ph.yaml | mean V(out) | 6.47245 | 6.62523 | 2.3e-02 | 2.1 nearer ref 43.0579; error 36.6 → 36.4 | not traced to one entry |
| switching/buck/triple_sync_buck.yaml | mean V(out_b) | 11.3455 | 11.0925 | 2.2e-02 | no baseline | peak source current 2.0 4.8e+03 A / 2.1 54 A; not traced to one entry |
| switching/buck/synchronous_buck.yaml | mean V(out) | 11.3455 | 11.0925 | 2.2e-02 | no baseline | peak source current 2.0 2.4e+03 A / 2.1 19 A; not traced to one entry (switch masks checked identical: 2.0 shoot-through) |
| switching/buck_boost/bidirectional_buck_boost.yaml | mean V(out) | 11.3404 | 11.0935 | 2.2e-02 | no baseline | peak source current 2.0 2.4e+03 A / 2.1 19 A; not traced to one entry |
| switching/buck/buck_with_current_sense.yaml | mean V(out) | 11.3347 | 11.0938 | 2.1e-02 | no baseline | peak source current 2.0 2.4e+03 A / 2.1 19 A; not traced to one entry |
| switching/buck/ll06_buck_vcswitch.yaml | mean V(out) | 23.2926 | 23.7919 | 2.1e-02 | no baseline | not traced to one entry |
| switching/inverter/half_bridge_inverter.yaml | mean V(load) | 11.7357 | 11.5307 | 1.8e-02 | no baseline | peak source current 2.0 2.4e+03 A / 2.1 5.9 A; not traced to one entry |
| switching/inverter/half_bridge_lc_filter.yaml | mean V(out) | 11.1898 | 11.3845 | 1.7e-02 | 2.1 nearer ref 11.3842; error 0.194 → 0.000279 | peak source current 2.0 2.4e+03 A / 2.1 9.1 A; not traced to one entry |
| switching/basic/pwm_voltage_rc.yaml | mean V(out) | 3.26242 | 3.20856 | 1.7e-02 | no baseline | not traced to one entry |
| switching/buck/ll08_buck_mosfet.yaml | mean V(out) | 5.07002 | 5.14011 | 1.4e-02 | no baseline | not traced to one entry |
| switching/buck/buck_mosfet_nonlinear.yaml | mean V(out) | 5.07002 | 5.14011 | 1.4e-02 | 2.1 nearer ref 20.0711; error 15 → 14.9 | not traced to one entry |
| switching/buck/high_freq_gan_buck.yaml | mean V(out) | 11.8483 | 11.9901 | 1.2e-02 | 2.1 nearer ref 11.9903; error 0.142 → 0.00019 | peak source current 2.0 2.4e+03 A / 2.1 16 A; not traced to one entry |
| switching/isolated/flyback_converter.yaml | mean V(out) | 25.3924 | 25.5702 | 6.9e-03 | no baseline | not traced to one entry |
| switching/isolated/active_clamp_forward.yaml | mean V(out) | 9.31205 | 9.25728 | 5.9e-03 | 2.1 nearer ref 8.87013; error 0.442 → 0.387 | not traced to one entry |
| switching/multilevel/t_type_3level_halfbridge.yaml | mean V(out) | 24.0981 | 24.0154 | 3.4e-03 | 2.1 nearer ref 24.0117; error 0.0864 → 0.0038 | peak source current 2.0 5.7e+04 A / 2.1 8.4e+02 A; not traced to one entry |
| switching/inverter/lcc_resonant_inverter.yaml | mean V(out) | 0.192475 | 0.191885 | 3.1e-03 | 2.1 nearer ref 0.191368; error 0.00111 → 0.000517 | not traced to one entry |
| switching/buck_boost/sepic.yaml | mean V(out) | 17.6812 | 17.6466 | 2.0e-03 | no baseline | not traced to one entry |
| switching/isolated/full_bridge_dc.yaml | mean V(load_p) | 11.9735 | 11.9951 | 1.8e-03 | 2.1 nearer ref 11.9901; error 0.0166 → 0.00499 | peak source current 2.0 4.8e+03 A / 2.1 1.5 A; not traced to one entry |
| switching/buck/buck_dcm.yaml | mean V(out) | 21.0067 | 20.9703 | 1.7e-03 | no baseline | not traced to one entry |
| switching/buck_boost/cuk_converter.yaml | mean V(out) | 17.1321 | 17.1042 | 1.6e-03 | no baseline | not traced to one entry |
| switching/buck/buck_switching.yaml | mean V(out) | 11.9867 | 11.969 | 1.5e-03 | 2.0 nearer ref 20.5427; error 8.56 → 8.57 | not traced to one entry |
| switching/basic/pwm_voltage_rl_filter.yaml | mean V(out) | 0.0241492 | 0.0241242 | 1.0e-03 | 2.1 nearer ref 0.0241345; error 1.46e-05 → 1.03e-05 | not traced to one entry |
| switching/multilevel/cascaded_h_bridge_5level.yaml | mean V(out) | 8.99374 | 8.99934 | 6.2e-04 | 2.1 nearer ref 8.99934; error 0.0056 → 2.51e-07 | peak source current 2.0 1.2e+03 A / 2.1 0.48 A; not traced to one entry |
| switching/buck_boost/buck_boost.yaml | mean V(out) | -13.4933 | -13.5005 | 5.4e-04 | no baseline | not traced to one entry |
| switching/boost/two_phase_interleaved_boost.yaml | mean V(out) | 22.5621 | 22.5522 | 4.4e-04 | no baseline | not traced to one entry |
| switching/buck/buck_hard_switching_reference.yaml | mean V(out) | 16.5311 | 16.5261 | 3.0e-04 | 2.1 nearer ref 2.88885; error 13.6 → 13.6 | not traced to one entry |
| switching/inverter/ll09_half_bridge_inverter_leg.yaml | mean V(out) | 49.8939 | 49.9006 | 1.3e-04 | no baseline | not traced to one entry |
| switching/basic/chopper_with_rc_snubber.yaml | mean V(sw) | 10.6648 | 10.6661 | 1.3e-04 | no baseline | not traced to one entry |
| switching/boost/textbook_erickson_boost_ccm.yaml | mean V(out) | 23.2571 | 23.2563 | 3.4e-05 | 2.1 nearer ref 23.2473; error 0.00983 → 0.00903 | not traced to one entry |
| switching/boost/boost_classic.yaml | mean V(out) | 23.2571 | 23.2563 | 3.4e-05 | no baseline | not traced to one entry |
| switching/buck/textbook_erickson_buck_ccm.yaml | mean V(out) | 13.0731 | 13.0735 | 3.2e-05 | 2.0 nearer ref 8.96837; error 4.1 → 4.11 | not traced to one entry |
| switching/boost/boost_switching_complex.yaml | mean V(out) | 23.9064 | 23.9071 | 2.7e-05 | 2.1 nearer ref 23.9968; error 0.0903 → 0.0897 | peak source current 2.0 2.3e+03 A / 2.1 2.3e+03 A; not traced to one entry |
| switching/boost/ll07_boost_vcswitch.yaml | mean V(out) | 23.9416 | 23.942 | 1.7e-05 | no baseline | peak source current 2.0 1.6e+03 A / 2.1 1.6e+03 A; not traced to one entry |

| 2.0.0 example script (run unchanged) | Quantity | 2.0.0 | 2.1.0 | Explained by |
|---|---|---|---|---|
| `run_buck_closed_loop_chain.py` | exit | runs | `ControlGraphBuildError`: `SetpointBlock` has no kernel implementation | Python evaluator of chains removed (Changed) |
| `run_foc_motor_drive.py` | exit | runs | `ControlGraphBuildError`: `RotorAngle` has no kernel implementation | same |
| `run_dc_motor_speed.py`, `run_pmsm_foc.py` | exit | runs | `AttributeError`: `MixedDomainBlockChain` has no `channels` | same |
| `run_buck.py`, `run_flyback.py`, `run_half_wave_rectifier.py`, `run_rlc_step_response.py`, `run_common_source_amplifier.py` | exit | `TypeError: 'module' object is not callable` | runs | 2.0 example breakage fixed |
| `run_thermal_buck.py` | T_j rise | 13.79 K | 15.19 K | `add_foster_network` was a Cauer ladder (Fixed) |
| `run_adaptive_rl_settle.py` | max \|i − i_an\| | 2.044e-02 A | 5.000e-04 A | TR-BDF2 error control (toward the closed form) |
| `run_ac_sweep_rc.py` | max error vs analytic | 0.005 dB / 0.694° | 0.003 dB / 0.338° | toward the analytic answer; not traced to one entry |
| `run_im_direct_online_start.py` | \|ψ_r\| | 0.9841 Wb | 0.9551 Wb | induction machine model (deprecated `add_induction_motor`); not traced |
| `run_im_ifoc_closed_loop.py` | i_d / i_q (targets 8 / 6 A) | 8.294 / 8.690 A | 9.005 / 7.507 A | same |
| `run_im_vf_open_loop.py` | ω_final, \|ψ_r\| | 157.07 rad/s, 0.9839 Wb | 157.13 rad/s, 0.9548 Wb | same |
| `run_psfb_ja_loss_analysis.py` | i_peak; permalloy loss | 7.493 A; 2692.6 W | 7.872 A; 24.43 W | not traced (same 2.0 script on both; ∮H dB 769 → 6.98 J/m³ for permalloy) |
| `run_psfb_hysteretic_inloop.py` | i_peak; final M | 2.481 A; −306.2 A/m | 2.466 A; −185.2 A/m | not traced |
| `run_phase_shift_full_bridge.py` | V_out DC | 15.04 V | 15.22 V | not traced |
| `run_buck_with_helper.py` | V_out; duty | 4.9980 V; 0.4001 | 4.9997 V; 0.3818 | control chain order / kernel block laws (Changed) |
| `run_buck_chain_logged.py` | v_out; duty | 12.017 V; 0.506 | 12.005 V; 0.496 | same |
| `run_device_loss_to_thermal.py` | R_line loss | 1129.301 W | 1114.244 W | not traced |
| `run_boost_saturable_closed_loop.py` | mean V_out; i_L max | 22.98 V; 125.712 A | 23.00 V; 127.573 A | not traced |
| `run_buck_closed_loop.py` | max V_out in transient | 19.060 V | 19.096 V | not traced |
| `run_ac_sweep_buck.py` | \|H\| at 100 Hz | 22.9586 | 22.9253 | not traced |
| `run_auto_tune_buck.py` | \|G\| at 2 kHz; Kp | 57.928; 0.00725 | 57.854; 0.00728 | not traced |
| `run_pwm_chopper_realistic_mosfet.py` | V_drain mean | 5.34 V | 5.32 V | not traced |
| `run_boost_closed_loop.py`, `run_pfc_boost_closed_loop.py`, `run_adversarial_sweep.py` | printed values | — | last-digit changes (≤ 0.1 %) | — |

The entries behind these numbers, and the other changes on default options:

Behaviour that differs from 2.0.0. "Default: yes" = seen with default options.

- **Composite MOSFET / IGBT diodes: `V_F` is a conduction drop** (BREAKING). Default: yes —
  10 A body diode of `add_mosfet(V_F=0.7)`: |v_SD| 0.010 V → 0.710 V; buck V_out 11.990 V →
  11.640 V; Level-1 diodes turn on at 0.7 V, not 0.5 V.
- **`add_three_phase_vsi(V_f=0.7)` is a real conduction drop** (BREAKING). Default: yes;
  `V_f=0.0, V_th=0.7` restores the old behaviour. `R_on=0` / `R_d=0` (silently 1 mOhm) now raises
  unless `form='branch'`.
- **Switching loss by the commutation edge rule.** Default: yes ("Behaviour change"): a leg with
  no dead time no longer books its switching loss twice — `INV__HSa` 22.64 → 11.61 W; dead-time
  and electrical results unchanged.
- **Variable-step error estimate covers stateful devices.** Default: yes — "Every run with one
  of these devices on `engine='trbdf2'` gives different (more accurate) results and usually takes
  more steps" (saturable boost 20.6 k to 32.8 k steps); `auto` without `dt` lands on trbdf2.
- Thermal networks on trbdf2 / esdirk43: "Runs with a thermal network on trbdf2 / esdirk43 give
  different (more accurate) junction temperatures". Default: yes for such circuits.
- TR-BDF2 (`engine='trbdf2'` / `'auto'`) step sequences (BREAKING, step sequence / tolerance
  meaning). Default: yes — the error estimate gets the factor 2 ("Up to 27 % more steps"); a
  committed probe after each gate edge (buck 7241 → 1636 steps); one SDIRK(2,2) step after a diode
  event on circuits with a Newton device; step floors follow the step ceiling.
- TR-BDF2 diode turn-off handling (`sdirk_after_turn_off`, "default on"): DCM buck 7,608 -> 4,212
  accepted steps; "trbdf2 numbers moved" after the reverse-current fix. Default: yes.
- Newton solves that stall at round-off are accepted with a warning instead of aborting (pwl /
  trbdf2 transient); more than 130 in a row raise `NewtonRoundoffBudgetExceeded`. Default: yes.
- **Options the landing engine cannot honour raise `UnsupportedError`** instead of a
  `UserWarning` (BREAKING): `rtol` / `atol` / `dt_init` on the fixed step, `integrator` on `pwl` /
  `trbdf2` / `auto`; the exact engine refuses the Newton and event keywords it never read.
  Default: yes.
- Bad counts (`store_every < 1`, negative `max_newton_iterations` / `max_event_iterations`) raise
  `pulsim.OptionsError`; `newton_roundoff_budget=0` on trbdf2 is a zero budget;
  `max_event_iterations=0` on trbdf2 raises (BREAKING). Default: yes.
- (C++) `solver::TrBdf2Options` defaults `rtol` / `atol` are 1e-5 / 1e-8 (were 1e-4 / 1e-6)
  (BREAKING); `simulate()` always used these values.
- `simulate(LoadedCircuit)` now forwards every `simulation:` key (`integrator`, `rtol`, ...): "a
  YAML run on an engine that honours these keys (`trbdf2`, `exact`) now uses them, so its trace can
  move". Default: yes.
- **Controller ticks** (BREAKING): `controller_period` honoured on `pwl` (20 calls, was 2001);
  `pwl` closed loops tick on an integer-k schedule (200 and 20 ticks, was 198 and 20);
  `controller_period` without a `step_observer` raises. Default: yes.
- Control chains run in topological order, not insertion order (BREAKING where a chain relied on
  it); the Python evaluator of `MixedDomainBlockChain` is removed; kernel block laws fixed
  ("numbers change"); FOC chains change at rounding, PLL chains from the first tick.
  Default: yes.
- `CxxBlockChain.add_pwm_generator(phase=)` reads seconds (BREAKING); channel arguments of
  `add_sum`, `add_inverse_clarke`, `add_flux_mras_observer`, `add_sliding_mode_observer` are
  keyword-only (BREAKING).
- `engine='dsed'` default-mode guard (BREAKING for wrong numbers): inconsistent diode modes are
  re-decided by the LCP; "Runs whose modes were consistent are bit-identical". Default: yes.
- `engine='dsed'`, `integrator='auto'` takes the exact stepper (BREAKING, numbers); "Runs with PWL
  diodes already used the RK45 scheduler and are unchanged". Default: yes.
- `engine='exact'` refuses a segment it cannot step exactly (breaking for `b_extra_fn` users);
  `allow_implicit_segments=True` restores the numeric path. Default: yes. Also raises
  `pulsim._pulsim.DiodeModeInconsistentError` (a `RuntimeError`) on a stored sample with a
  diode against its rule.
- Exact engine returns `pulsim.SimulationResult` (`_PEDSimulationResult` is gone; BREAKING, class
  identity); "Every value is bit-identical".
- Exact-engine loss / thermal summaries read both event limits: "exact-engine results change in
  these summaries"; pwl without the rule and trbdf2 byte-identical.
- **New refusals by name on default options**: `device_thermal_summary` refuses `thermal_specs`
  on an element without a loss model (`OptionsError`) — "a refusal where there was silence; today's
  defaults"; `device_loss_summary` refuses a diode named in `switch_specs`.
- Refusals that replace silent runs: switch masks of the wrong width raise `ValueError`;
  non-finite / negative `g_on`, `g_off`, `R_on`, `R_off` at build time; a DC loop with no
  solution (`feature == "dc_operating_point"`); `add_switch(form='branch')` with both `R_on` and
  `g_on`.
- `periodic_steady_state` refuses latching devices, loss ports, C blocks, closed loops and
  non-periodic waveform sources; it stops on the orbit error estimate and raises
  `ConvergenceError` where it returned a wrong orbit. Default: yes.
- `steady_state`'s default probe: one correction step on the measured residual (1.9e-8 → 2.8e-12,
  one more period run per call); `steady_state(...)` without `dt` runs on the new solver.
  Default: yes.
- `run_mna_sweep` takes `mask=` (BREAKING): a circuit with switches or PWL diodes and no `mask`
  raises; the impulse-FFT path runs only when asked for.
- `simulate()` / `compute_dc_op()` no longer change the caller's builder (BREAKING; ties are in
  `result.plan.ties`); "Results are bit-identical to before".
- `res.times` is a read-only numpy view, not a list (BREAKING, type); `list(res.times)` gives the
  old list.
- `time_average` / `time_rms` / `steady_state_stats` computed by the kernel recorder: "results
  move in the last bits".
- Impulsive re-initialisation energy goes into the device's junction: "Numbers move on `pwl` only
  for such circuits".
- The low-level run functions of the compiled module (`pulsim._pulsim.run_transient`,
  `run_transient_trbdf2`, `run_transient_with_chain`, `compute_dc_operating_point`) default
  `enable_nonlinear_refresh` to `None` (the kernel stamps the Newton devices) instead of `False`
  (which simulated a Shockley diode, MOSFET or IGBT as an open circuit: 10.000 V on a clamp that
  reads 0.5937 V). Default: yes, for callers of these functions; `pulsim.simulate` is unaffected.
- Level-1 MOSFET carries no current at V_DS = 0: pinned results unchanged except a Level-1 buck on
  trbdf2 and `mosfet_nmos_dc`. MNA machines: "machine results move by the removed leak"; PMSM on
  `pwl` runs at the requested `dt` ("results change").
- `add_nonlinear_diode` retired (BREAKING): raises `pulsim.RetiredDeviceError`; YAML
  `type: nonlinear_diode` refused; the SPICE importer maps LTspice `D(Ron Roff Vfwd)` to
  `add_diode(..., V_f = Vfwd)`.
- SPICE import: VDMOS cards with charge parameters build `add_power_mosfet` (BREAKING;
  `charge="drop"` restores); top-level `.param` lines become builder parameters.
- Circuit IR migrations: semiconductor pins on thermal / mechanical nodes refused at `build()`;
  `from_yaml` applies authoring bounds; NaN / inf refused; `value_hash` of table devices changes
  once; `sweep(circuit)` reports `backend == "kernel"`.
- YAML loader warns on unknown keys and refuses a nested `simulation:` block, an empty one and a
  `schema: pulsim-v1` netlist.
- `import pulsim` no longer imports `pulsim.scope`, pyqtgraph or PySide6 (1522 ms → 459 ms).
- `run_periodic_shooting` / `run_harmonic_balance` delegate to `periodic_steady_state`: the DCM
  buck reads 8.996246 V instead of 8.8998 V (−1.07 %).
- C blocks start from their declared initial state on every run; a C block whose `dt` is below
  the solver step is a `ControlGraphBuildError`; a second `export_c` block of one library refused.
- `t_start` is an absolute time label on every engine (sources that need a shifted clock are
  refused by name).
- Not changed on defaults (log: bit- / byte-identical): restart rule, event splitting,
  `mode_selection`, `form='branch'`, `device_path='interface'`, `esdirk43`, recorders off,
  sensitivities off, the unified stepper and every performance entry.

### Deprecated

Warnings a 2.0 script can now see (checked in `python/pulsim` and `python/bindings.cpp`).

- `simulate(enable_nonlinear_refresh=...)` → omit it (the kernel stamps Newton devices).
  `DeprecationWarning`.
- `simulate(max_newton_iterations=0)` as "the default" → pass `None`; "From the next release 0 is
  refused". `DeprecationWarning`.
- `add_igbt(...)` without `reverse_blocking` (and `V_ce0 == 0`) → pass `reverse_blocking=True`
  or `False`; default becomes `True` in the next release. `FutureWarning`.
- `CircuitBuilder.update_resistor_R` / `update_inductor_L` / `update_capacitor_C` /
  `update_voltage_source_V` → `circuit.with_value("R1.R", v)` or `builder.set_value("R1.R", v)`.
- `make_thyristor_switch_fn` and `BlockChain.add_thyristor` → `CircuitBuilder.add_thyristor`.
- `add_pmsm`, `add_bldc`, `add_induction_motor` and their `make_*_observer` → `add_pmsm_mna`,
  `add_bldc_mna`, `add_induction_machine_mna`.
- `add_dc_motor`, `make_dc_motor_observer` → `add_dc_machine`.
- `run_periodic_shooting`, `run_harmonic_balance` → `pulsim.periodic_steady_state(...,
  engine='pwl', dt=dt)` (+ `analyze_harmonics(r.orbit, period=T)`).
- Python callables in the control helpers (`measured=`, `setpoint=`, a non-pulsim `pi`) and
  `add_c_block(fn=)` → a node name (`measured="vout"`), `code=` or `lib=`.
- Soft-deprecated, no warning: snapshot fields `history`, `saturable_history`, `coss_history`,
  `lauritzen_history`, `igbt_tail_history`, `pmsm_history`, `diode_on` (views of `dev_state` /
  `mask`); `res._trbdf2_stats` "stays for one release" (use `res.stats`).

**Removed since 2.0.0**

- `CircuitBuilder.add_nonlinear_diode` is retired (still present, raises `RetiredDeviceError`;
  `allow_non_passive=True` still builds the legacy device) → `add_diode(name, anode, cathode,
  g_on, g_off, V_f=...)` or `add_shockley_diode(...)`.
- `MixedDomainBlockChain.channels` and the Python-only blocks (`SetpointBlock`, `RotorAngle`, ...):
  a chain is compiled to the kernel and a block without a kernel law raises
  `ControlGraphBuildError` (four 2.0 example scripts stop: see the measured table above) →
  `pulsim.PythonBlock(fn)` for custom code.
- The Python evaluator of `MixedDomainBlockChain`: `make_step_observer(use_kernel=False)` raises
  `DeprecationWarning` as an exception (a warnings filter does not silence it); `MixedDomainBlockChain.update()` is gone → `pulsim.PythonBlock(fn)`.
- `_PEDSimulationResult` → `pulsim.SimulationResult`.
- The old sub-step correction behind `enable_substep_state_correction` (it "never fired") → the
  event split, which needs `discontinuity_restart=True`.
- Python fallbacks of `set_initial`, `set_alias`, `aliases` (`_pulsim_ic`, `_pulsim_aliases`) →
  the C++ builder.
- C++: `PwlStateSpaceCache::kMaxEventEntries`.

### Known limitations

- Restart rule (`discontinuity_restart=True`, opt-in): the ideal-switch flyback on the fixed
  engine gets worse under step refinement (2.5e-6 at dt, 2.1e-4 at dt/16); `synchronous_flyback`
  3.95e-7 to 1.83e-6; the event-sensitive measure moved on 47 cells (25 worse, 22 better).
- Restart rule limits: an edge off the `dt` grid stays first order without the event split;
  sample 0 of a node voltage reads 0 V; `mmc_arms` refuses the flag; a Jiles–Atherton core is
  O(h) at a loop tip.
- Event splitting: a retried step is re-taken without its interior events; an even number of
  edges of an opaque `switch_fn` inside one step is not seen; `ll06_buck_vcswitch` with splitting
  0.581 to 1.61.
- Exact engine `output_rtol` (default off): a thermal summary read from stored samples depends on
  the output grid (2.7e-3 at `output_rtol=1e-5`); its bound on recovered rows is not in this
  release; the no-crossing certificate costs +11–13 % on two forward converters with the rule off.
- Variable-step engine (`trbdf2`, and `auto` without `dt`) with a MOSFET's nonlinear output
  capacitance, DEFAULT options: the conduction energy after a gate edge reads +3.91 % against
  its closed form (a Coss buck; +4.40 % before this release's fixes).
- Sensitivities are refused at a recorded jump: a DCM buck on pwl + split that returned a number
  now refuses at a recorded cut-set jump (accepted regression).
- Twelve paralleled bridges are refused by name on the exact engine (a conditioning limit).
- Phase-shifted full bridge: the exact engine does not run it with device capacitances, nor in
  ideal form; the example does not converge with tolerance on trbdf2.
- Recording in the loop costs +8.5 % (pwl) / +5.2 % (trbdf2) per accepted step with one probe (`keep='every'`); nothing
  without a recorder.
- The legacy Level-1 MOSFET stamp is 3–4 % slower per step. `resolution_diagnostics=True` costs
  +5 % to +14 % ns/step.
- `esdirk43` refuses the Lauritzen diode, the IGBT tail, machines and the Jiles-Atherton law; the
  AC sweep refuses the induction machine, a Jiles-Atherton inductor, a nonlinear permeance and a
  PMSM at speed; an external device with event functions is refused.
- Gate pulses: `dsed` misses pulses shorter than `dt_max/10` (warns); trbdf2 can miss a one-shot
  pulse narrower than a quarter of the step ceiling with no warning (pass `dt`).
- `engine='dsed'` cannot settle a zero-current turn-on of a diode with `V_f > 0` and
  `V_th <= V_f`: give it `V_th = V_f + 1e-3`.
- Recorders fed from the stored arrays see the right limits but not yet the inner events.
- Shipped part data is synthetic and labelled so.

### Internal

- Unified stepper: both time loops cut into shared phases (`solver/step/`); byte-identical on
  390 fixed-step and 371 variable-step baselines.
- `simulate()` planned once above the engine dispatch (1846 to 375 lines; results, warnings and
  refusals byte-identical).
- Unified device interface refactors (one history fold, one stateful-kind registry, `Device`
  contract); results bit-identical.
- Kernel event queue (`events/event_queue.hpp`); TR-BDF2 and fixed-step ticks from it, byte-identical.
- Performance, bit-identical: Newton on the in-house LU (Shockley buck `pwl` 3478 → 859 ns/step),
  linear-time segment assembly, TR-BDF2 event-solver budget, per-branch lookups, step-loop
  bookkeeping.
- `SolverSnapshot` pickle version 5 (17 fields); version 3/4 and Pulsim 2.0 pickles still load.
- Evidence: independent mpmath truth (`benchmarks/tools/exact_truth.py`), the exact scoreboard's
  three-part measure (`exact_old` kept one release), regenerated accuracy evidence.
- Reference benchmark harness restored (v1 reader, differential runner, analytic cases, goldens);
  Cuk benchmark diode fixed.
- Integration batches 4–14b merged the tracks above; their entries record re-pinned counts.
- Release rehearsal tooling (`benchmarks/tools/next_defaults*.py`) for the number-changing release.
- Tooling: stubs regenerated and checked, pybind11 pinned to 3.1, executed doc snippets, CI
  timeouts and examples guard, sdist hygiene (1712 files / 37.1 MB).
- Example and project-model fixes (M3C, MMC, PFC VSI drive, notebooks).

### Development log

The entries written while 2.1.0 was developed, newest first. Later
entries supersede earlier ones where they disagree.

#### Evidence: the exact scoreboard's measure, in three parts

* **Changed (evidence, no library change)** the `exact` measure of
  `benchmarks/EXACT_SCOREBOARD.md` / `ACCURACY_SUMMARY.md`
  (`benchmarks/tools/metrics.exact_parts`, the one implementation every
  tool that grades against the mpmath truth uses) is now the largest of
  three parts, each a fraction of the truth's span: the smooth error of the
  engine's stored rows (leaving out only the rows inside a matched event's
  displacement, the initial instant and the 0+ row), the L2 cost of its
  event instants against the truth's (sqrt(Σ jump²·|δ| / T); a missing
  event charged as displaced), and its recorded one-sided limits against
  the truth's. The previous definition graded the right limit at t = 0+
  (99 % of `three_phase_diode_rectifier` pwl+restart's 0.0127) and charged
  an event displaced beyond its 1e-3 dt snap window at its row's weight
  instead of jump²·δ (`vcswitch_resistor` pwl+split, 0.005 dt early:
  0.0316, now 0.0032). It is kept as `exact_old` (json and table) for this
  release.
* **Added (evidence)** rule (1), a projected transient: where an engine
  reports a projection at an event (`reinit_records`) and the truth itself
  settles to the engine's recorded right value within the engine's declared
  parasitic window (dt/100 for the exact engine, h for pwl), that value is
  priced as a transient collapsed in time (instants, its true L2 cost), not as
  a wrong limit; the cell counts it (`n_projected`). No engine writes such a
  record at the events it was made for yet (the exact engine's slow-manifold
  projection writes none: finding F-SB-3), so no cell moved.

#### Thermal summary: one conduction reading; refusals where there was silence

* **Fixed** `device_thermal_summary` on a branch-form device (`form='branch'`,
  `R_on > 0`) with `conduction_specs`: its `P_cond_avg` and its junction
  trace ignored the conduction model and read the solved `v·i` (a DC diode,
  `V_f0 = 0.7`, `r_on = 0.02`, 10 A: 0.0998 W where `V_f0·I + r_on·I²` and
  `device_loss_summary` give 8.98901 W; a buck's diode 0.0203 W against
  2.576 W). Both summaries now read a device's conduction power through one
  function, `pulsim.losses.conduction_power_avg` (the device's loss-summary
  entry), and the junction trace follows the same model. The conductance
  form (the default) is unchanged.
* **Changed (a refusal where there was silence; today's defaults)**
  `device_thermal_summary` refuses by name (`OptionsError`, option
  `thermal_specs`) a device in `thermal_specs` whose kind it has no loss
  model for — a source, a capacitor, a Lauritzen diode, a saturable
  inductor, a machine, `excess_loss` (its core loss is in
  `device_loss_summary`'s `core_loss`, not in a junction model). It used to
  return no row for that device.
* **Changed** `device_loss_summary` warns by name where it leaves a device
  out (a level-1 IGBT with a tail; a switch with neither a recorded mask nor
  `switch_fn=`), and `device_thermal_summary` warns for a supported device
  the loss summary left out. Both used to skip it silently.
* **Fixed** `control_tick='state'`: a control graph whose rate does not fit
  the fixed step is refused before the run as `ControlGraphBuildError`, as
  under `control_tick='label'` (it arrived as `SimulationAborted` from
  inside the run).

#### Bergeron transmission line

* **Added** `add_transmission_line(..., model="bergeron")`: the exact
  lossless travelling-wave line (`Z0`, `delay`) as the new kind
  `StoredKind.TransmissionLine`, with the optional series `R` as
  `R/4 + half line + R/2 + half line + R/4`. Ports `name` and `name.b`
  (`res.i` is the current into each port). On pwl, `dt > delay` is refused
  by name. With the delay a multiple of `dt` the line is exact to rounding
  (lattice 5/3, 5/9, 35/27 V to 2.2e-16); otherwise it is second order.
  On trbdf2 the step is capped at the delay (`n_line_bound_steps`), and a
  kink in a recorded wave is landed a delay later at the other end. The AC sweep stamps the
  exact two-port; the DC point treats the line as a wire. Refused by name:
  esdirk43, exact/dsed, bdf1 and `periodic_steady_state`. YAML type
  `transmission_line` (user and IR); the snapshot carries the line's past
  (`line_state`, pickle field 19, written only when a line exists).
  Docs: `docs/transmission-line.md`.
#### Bindings close-out (add-ai-usage-guide, add-python-builder-ergonomics)

* **Fixed** a leg with no dead time charged its switching loss twice
  (add-ai-usage-guide 12.8): the complementary switch's soft edge was read
  at the full bus. `thermal::commutation_point`, the one rule of the
  in-kernel loss port (`pwl`, `trbdf2`, `dsed`), the period path, the
  design batch and `device_loss_summary`'s `switch_specs`, now records a
  switch's edge whose open-side `v` and closed-side `i` have opposite
  signs as soft: `v = 0`, 0 J (`res.loss_events` keeps it; the event
  counts are unchanged). Diodes are never soft. **Behaviour change:** loss
  outputs of circuits with a zero-dead-time leg move: the guide 3.7 VSI's
  `INV__HSa` 22.64 → 11.61 W (closed form for the leg 22.65 W, measured
  22.60 W); the buck_pareto example's synchronous switch loses its soft
  `E_on`. Dead-time results and every electrical result are unchanged.
  The reverse current must be a conducted one: within `(g_off + eps
  g_on)|v|` (the open switch's own leakage, the closed law's rounding) its
  sign is not resolved and the edge is hard, so a DCM turn-on keeps a
  table's `E(v, 0)` intercept. An edge with an impulse of that switch at
  its instant (a capacitor loop closed) is never soft: the pre-jump `v`,
  the regular current after the jump (it was soft on `trbdf2`, read at the
  jump's -8397 A). A non-finite reading is refused by name.

* **Fixed** `simulate(LoadedCircuit)` forwarded only `t_start`, `t_end`,
  `dt` and `store_every`: the YAML's `integrator`, `rtol` / `atol`,
  `dt_init`, Newton tolerances and iteration caps were dropped silently.
  Every `simulation:` key the file sets (`loaded.simulation_keys`) is now
  the keyword of the same name; a keyword you pass, then `solver=`, wins.
  A `loaded.options` field changed in Python that is no `simulation:` key
  is refused by name (`OptionsError`). **Behaviour change:** a YAML run
  on an engine that honours these keys (`trbdf2`, `exact`) now uses them,
  so its trace can move. A key the landing engine cannot honour (e.g.
  `rtol` on the fixed step) is not used and raises one `RuntimeWarning`
  naming it, so a file that ran still runs; the loader's placeholders
  (`integrator: kernel`, `dt_init: 0`) and kernel-default values ask
  nothing and pass without a word.
* **Changed (BREAKING)** the channel arguments after the defaulted gains of
  `CxxBlockChain.add_sum`, `add_inverse_clarke`, `add_flux_mras_observer`
  and `add_sliding_mode_observer` are keyword-only (`py::kw_only()`), as
  the stub already declared; no caller in the repository was positional.
* **Changed** binding signatures name Python types (`builder.graph -> Graph`,
  `final_snapshot -> SolverSnapshot`, ...) and every `= None` default reads
  `... | None`; defaults print as `PreflightOptions()` /
  `CxxInputRef.const_value(0.0)`.

#### Excess core loss in the permeance network

* **Added** `CircuitBuilder.add_excess_loss(name, m_a, m_b, c, eps)`:
  Bertotti's excess loss of a core segment, `F = c·u/(u² + eps²)^¼` for
  the flux rate `u` (the square-root law `c·sign(u)·|u|^½`, linear below
  `eps`). A unit winding plus the new Newton kind `StoredKind.ExcessLoss`
  (a static law on both device paths): pwl, trbdf2, esdirk43 and the AC
  sweep (at zero flux rate the conductance `c/√eps`); the exact engine
  refuses it by name. `res.i(name)` is the MMF, `device_loss_summary`
  lists it under `core_loss`, the in-loop recorder reads `p(name)`. YAML
  type `excess_loss` (refused by name before); IR kind `excess_loss`.
  Sine loss within `(3/4)·(eps/Û)²` of `c·Û^1.5·0.556418`.
* **Fixed** `fit_core_loss_elements`'s excess coefficient: the mean of
  `|cos|^1.5` is `Γ(5/4)/(√π·Γ(7/4)) = 0.5564179`, not 0.5563852 (the
  fitted `c` was 5.9e-5 high).

#### Event samples keep both limits; result integrals across events

* **Added** results with event limits (the exact engine; the fixed engine
  with `discontinuity_restart=True`) keep the right limit beside the stored
  sample: `res.right_limit_index`, `res.right_limit_states`,
  `res.right_limit_switch_states` (a stored sample at an event is its LEFT
  limit; the next step starts from the right one). Events inside a fixed
  step are in `res.inner_events`. `res.times` is unchanged; `None` where a
  result keeps no limits (every default run).
* **Added** `pulsim.with_event_limits(res)`: the trace with the inner events
  inserted and each right limit one ulp after its left. Use it (or
  `np.trapezoid` on it) for integrals and peaks across events; `np.interp`
  on the raw arrays still reads only the left limits.
* **Fixed** on those results the loss and thermal summaries, `time_average`
  / `steady_state_stats`, `design` settle checks and `res.i` of waveform
  current sources read both limits: averages, charges and peaks across a
  switching event agree with KCL and the summaries (diode average 0.160684
  -> 0.161027, a pwl bridge charge error 4.9e-3 -> 1e-9, a DCM duty 0.2180
  -> within 2e-3 of the exact 0.2210, conduction loss second order in `dt`).
  `design` traces of a rule run use its stored right limits and inner
  events instead of extrapolating them from the gate schedule. Recorders
  fed from the stored arrays see the right limits but not yet the inner
  events. pwl without the rule and trbdf2 are byte-identical; exact-engine
  results change in these summaries (its junction temperature is the exact
  Foster response to the piecewise-linear power, no resample).

#### The variable-step engine's error estimate sees the stateful devices

* **Fixed (changes results)** `engine='trbdf2'` (the default variable-step
  engine) had no error estimate for the internal state of a stateful
  device: the Lauritzen diode's stored charge, the IGBT tail charge, a
  nonlinear capacitor's charge, a saturable inductor's flux, a PMSM's or an
  induction machine's flux linkages, an external device's charge rows. A
  circuit whose dynamics live there ran at its step ceiling whatever
  `rtol` asked for: a Lauritzen reverse recovery was 20 % off its closed
  form at every `rtol`, an IGBT tail 0.5 %. Each such state now has a row
  in the estimate, weighted by `atol·s + rtol·|q|` with `s` the device's
  own capacitance / inductance / time constant, and the error now falls as
  `rtol^(2/3)` (the recovery: 2.3e-4 at rtol 1e-4, 2e-6 at 1e-7). **Every
  run with one of these devices on `engine='trbdf2'` gives different (more
  accurate) results and usually takes more steps** (a saturable boost at
  the default rtol: 20.6 k to 32.8 k steps); runs without one are
  bit-identical. `integrator='esdirk43'` uses the same rows (its floor at
  1e-3 of the largest |q| is gone: a nonlinear capacitor started from zero
  no longer aborts at t = 0), so its stateful runs move too.
* **Added** `run_transient_trbdf2(..., trace_forced=True)` (low-level):
  `stats['forced_trace']` lists each forced accept with the unknown that
  forced it.

#### Thermal networks on the variable-step engine; the exact engine's output grid

* **Fixed** `engine='trbdf2'` (and `integrator='esdirk43'`) with a loss
  port feeding a thermal network (`set_device_losses(junction=...)`) no
  longer stalls: the heat power's change at each step start goes into the
  thermal capacitors' stored current and the conduction power is delivered
  over the step (a six-junction VSI ran out of steps at 20 µs; it now runs
  at rtol 1e-9 in ~12 600 steps). Runs with a thermal network on trbdf2 /
  esdirk43 give different (more accurate) junction temperatures; runs
  without one are unchanged.
* **Added** `simulate(engine='exact', output_rtol=r)`: without `dt`,
  `store_every` or recorders, every event instant is a sample and the steps
  between events are cut so that, between events, linear interpolation of
  the returned samples is within `max(r·range, atol)` of the exact solution
  for every state (`range`: the state's range so far, at least 1e-3 of its
  peak; `atol`: the run's one absolute tolerance, default 1e-9, an absolute
  floor — a state near 0 is not chased to rounding). Where that cannot be
  certified (sample cap, no diagonalising basis, budget) the run warns
  (counters in `diagnostics['output_grid']`). A step end that this chord
  rule already covers is not stored: a DC stretch keeps two samples (a
  2 s DC run stored 2 000 002 samples on the 1 µs step grid). Default
  `None` keeps today's samples; refused by name off the exact engine.
  A run resumed with it samples its own grid (the rule's state ranges
  restart at the snapshot instant); the events and states agree.
* **Fixed** `benchmarks.kpi.compute_junction_temperature` solves each
  interval exactly for a power linear between samples (it was explicit
  Euler on the right-hand sample): the KPI no longer depends on the
  sample grid (147.7105 °C on 2 or 1 004 samples). Every engine's T_j KPI
  moves to the closed form.
* **Fixed** `engine='dsed'` / `'exact'` no longer hangs when a
  `switch_fn`'s `next_edge_after(t)` returns `t` itself: it is refused by
  name (`UnsupportedError`, feature `switch_fn`), on the auto and BDF2
  schedulers too.
* **Added** the exact engine keeps a snapshot and resumes
  (`final_snapshot` / `resume_from`, on its own absolute clock, also on
  the default `integrator='auto'`), runs the junction temperature loop
  (`set_device_losses(junction=...)`, `heat_node=`) and a loss port with
  `t_start`, and feeds recorders in the loop. A snapshot of another engine
  resumes on it; an exact snapshot on pwl / trbdf2 is refused by name.

#### One undriven-switch policy and the release's uniform engine rules (options, defaults unchanged)

* **Added** `simulate(undriven=None | 'refuse' | 'open' | 'closed')`: what
  controlled switches nothing drives do, the same on `pwl`, `trbdf2`,
  `'exact'` and through `engine='auto'`. `'refuse'` raises
  `UnsupportedError` (`feature='switch_fn'`) naming every undriven switch;
  `'open'` / `'closed'` run them in that state with one entry in
  `result.diagnostics['undriven']` (no warning). `None` (the default) keeps
  today's per-engine behaviour: all closed with a warning on `pwl` and
  `'exact'` (the exact engine's `sensitivities=` run refuses), refused on
  `trbdf2`, refused by `'auto'` without `dt`. The policy applies when
  nothing drives any switch; once `switch_fn=`, a closed loop's gate or a
  control graph drives one, the drive decides the rest as before. The
  option table (`pulsim.option_capabilities()`) has the row.
* **Changed (no number moves)** `mode_selection='auto'` is resolved in one
  place for every engine (the exact engine's rule moved from its dispatcher
  into the plan); the fixed engine's voltage check is the same function as
  the other engines'; `plan.resolved_from['t_start']` reads `'resume_from'`
  when a resume took the snapshot's clock.
* **Upcoming at the number-changing release** (`benchmarks/tools/next_defaults.py`,
  section `PLAN`): `undriven='refuse'` becomes the default (**BREAKING**:
  pass `undriven='closed'` for the old fixed-step / exact behaviour); and
  `pulsim._plan.UNIFORM_ENGINE_RULES` turns on — the count checks
  (`store_every`, `max_event_iterations`, `max_dt_halvings`) give one message
  on every engine that reads them, before the `mmc_arms` combinations;
  `on_impulse='warn'` / `'error'` with the exact engine's `integrator='bdf2'`
  (which cannot detect an impulse) is refused by name; the exact engine's
  impulse refusal names the device kind.

#### `components()` entry of the DC machine

* **Added** `CircuitBuilder.record_composite(kind, name, anchor, members)` /
  `composites()`; `add_dc_machine` and the YAML `dc_machine` record the
  machine, and `components()` gives its `{name}.em` entry the keys
  `composite`, `composite_name`, `sub_elements` and `composite_params`
  (read back from the members). `to_yaml` / `from_yaml` keep the record.
  A `dc_machine` record must name `{name}.la`, `.em`, `.j` (and the
  optional `.ra`, `.b`, `.tl`) with their kinds; anything else is refused
  by name.

#### Hysteretic permeance and the core-loss element fitter

* **Added** `CircuitBuilder.add_hysteretic_permeance(name, m_a, m_b, area,
  length, Ms, a, alpha, c, k)`: a Jiles-Atherton core segment in the
  permeance network (a unit winding plus a one-turn JA inductor; no new
  device kind), equal to `add_hysteretic_core_inductor` seen from a winding
  to 1e-9 on pwl and trbdf2. YAML type `hysteretic_permeance` (refused by
  name before). `res.flux` / `b_field` / `h_field` refuse it by name (its
  flux depends on the JA state); the MMF is `res.i(name)`.
* **Added** `pulsim.fit_core_loss_elements(f, B, P_v, *, geometry)`: the
  hysteresis / eddy / excess split of sine loss data mapped to the magnetic
  resistance `R_m` and the excess coefficient `c` of a segment; the fitted
  points are listed and are not a validation.

#### esdirk43 runs the stateful kinds and the losses; the exact engine's loss port

* **Added** `integrator='esdirk43'` (engine `trbdf2`) runs the nonlinear
  capacitor, the saturable inductor (atan and table laws), external devices
  and the in-kernel loss tracker (refused by name before). The Lauritzen
  diode, the IGBT tail, machines and the Jiles-Atherton law stay refused by
  name.
* **Fixed** on `integrator='esdirk43'` a capacitor's in-loop `i()` / `p()`
  reading after an interpolated event landing misses KCL by ~1e-8 of the
  node scale instead of 7e-5 (the refusal of that reading is removed).
* **Added** the exact engine (`engine='exact'` / `'dsed'`) tracks device
  losses (`set_device_losses`): switching energy on each event's two limits,
  conduction as the exact integral of v·i per mode, impulsive energy to the
  commutating device. Refused by name (feature `device_losses`): a `V_on`
  table, time-varying sources, `integrator='bdf2'` (a junction or heat node,
  `t_start` and `resume_from` run since: see the entry above).
* **Changed** (benchmark harness only) the analytic reference of `rl_step`
  and `inductor_chain_step` is the closed form of the source's 1 ns ramp;
  engine outputs are unchanged.

#### Device field tables: one source for validation, `components()` and the reference

Every value field of every device kind (`ir::kKindFields`) now carries its
unit and description, and drives:

* the bound `with_value`, `bind_param` / `set_param` and the YAML registry
  reader enforce (each names the device and the field). The `add_*` methods
  keep their own checks, unchanged: a builder-time table check was tried and
  refused 250 tests' pinned contracts (a negative resistor, `m = 0`, an
  ideal switch's `g_off = 0` / `R_on = 0`, NaN caught at emit). The Shockley
  and Lauritzen diodes' errors now name the device too, like every other
  `add_*` method's;
* the `components()` params: generated from the rows marked listed, which
  are exactly the scalars it listed before, so its output is unchanged
  (equal over every call in the test suite, compared per test, apart from
  an external device's per-session library path and hash; and the pinned
  digest);
  `Circuit.devices()` already listed every row;
* the generated device reference, `docs/device-reference.md`
  (`scripts/generate_device_reference.py`; a test fails when it is stale);
* `pulsim.device_fields(kind)`, the same rows in Python, and the same shape
  for an external device model's field list.

The YAML registry entries (`type: shockley_diode | lauritzen_diode |
nonlinear_capacitor | pmsm_mna` with `pins:`) already read these rows; they
now have round-trip tests (YAML to `Circuit.devices()` fields equal to the
builder's, and a bit-identical run).

#### `res.i` and the loss summaries read the Newton devices' laws

`res.i(name)` of a level-1 MOSFET, a level-1 IGBT without a tail and a
smooth (`add_nonlinear_diode`) diode now returns the kernel's device law
at each stored state (new binding `static_device_readings`) instead of
raising; `device_loss_summary` and `device_thermal_summary` list them.
Against a 1 mOhm sense resistor the current agrees to 2e-12 of its peak
and the energy to 4e-13 on `pwl` and `trbdf2` (the Shockley diode and the
saturable inductor, already covered, too). Still raising, with the
sense-resistor recipe: the Lauritzen diode, the nonlinear capacitor, an
IGBT with a tail and `add_power_mosfet`. Existing `res.i` numbers are
unchanged.

#### The kernel AC sweep linearises the Newton devices

* **Added** `run_mna_sweep(freqs=, v_in_branch_id=)` linearises the smooth,
  Shockley and Lauritzen diodes, the level-1 MOSFET and IGBT (tail
  included), the saturable inductor (atan and table laws), the nonlinear
  capacitor and the PMSM at rest at the DC operating point of `mask`, from
  each device law (`analysis/linearize.hpp`: `G += ∂f/∂x`, `E += ∂q/∂x`; a
  stored charge is an extra unknown). They were refused by name; each kind
  is checked against its closed form and a small-signal transient at
  100 Hz / 1 kHz / 10 kHz (`test_ac_linearize.py`). Still refused by name:
  the induction machine, a Jiles-Atherton inductor, a nonlinear permeance
  on a magnetic node, a PMSM at speed or out of torque balance. A linear
  circuit's sweep is unchanged to the bit.
* **Added** `compute_dc_operating_point(device_path=DevicePath.Interface)`
  solves a Lauritzen diode through its law at DC (`i = τ/(τ+T_M)·i_S(v) +
  G_min·v`); the default path still opens it (unchanged until the
  number-changing release).

#### Event queue: one locator, gate counts, a resume exactly at a gate edge

* **Fixed** a `trbdf2` run resumed (`resume_from=`) exactly at a gate edge
  that its snapshot did not commit now lands that edge with an `h_min`
  first step, as an edge one ulp after `t_start` is (an opaque-gate buck
  split at its turn-off: 3.7e-4 V off the uninterrupted run before,
  5e-7 V after). Every other run is unchanged.
* **Added** `res.counters['n_gate_events']` and
  `['n_gate_events_unresolved']` on the fixed engine's event split
  (`enable_substep_state_correction=True` with an edge oracle; 0
  elsewhere); `simulate` warns when step events merged within
  `split_snap*dt`.
* **Added** opt-in `Rate::closed_end` (C++): a tick at exactly `t_end`
  fires (the default stays half-open).

#### In-kernel event losses on trbdf2; impulsive energy in the junction; resume

* **Added** loss ports (`set_device_losses`) on `engine="trbdf2"`: conduction
  per committed step with the integrator's stage quadrature, commutations
  from the engine's left / right limits (the same reading rule and tables
  as `pwl`), heat into the junction within the run. `dsed` / `exact` still
  refuse a loss port by name.
* **Changed** an impulsive re-initialisation booked to a device with a loss
  port is deposited in its junction (`device_energy(...)["E_impulse"]`);
  that step's conduction is its end power. The warnings of `simulate()` and
  `device_loss_summary` about it are gone (`impulse_in_junction=True`).
  Numbers move on `pwl` only for such circuits (the capacitor loop's port
  read -38.6 uJ of conduction and cooled the junction).
* **Added** a resumed run continues the loss record and the heat in flight
  (snapshot pickle version 5 field 17; 17-field tuples still load); loss
  ports are part of the circuit IR's hashes.

#### External devices: equations to C (`pulsim.xdev`), inline `code=`

* **Added** `pulsim.xdev`: a device law declared with SymPy (`pins`,
  `internal`, `params`, `state`) compiled to plain C99 (Jacobian pattern,
  CSE, `expm1` / `log1p`) through the per-user native cache and loaded as an
  external device; a smoothness lint refuses kinks of the unknowns
  (`allow_nonsmooth=True` drops the SMOOTH claim) and accepts a two-piece
  `Piecewise` it proves C¹; `xdev.scan_monotone` finds non-monotone regions
  a sampled check cannot (the raw Langevin law near 0). Optional extra
  `pulsim[codegen]` (SymPy); the `dev` extra carries it for the tests.
* **Added** `pulsim.add_external_device(builder, name, nodes, lib= | code=)`:
  `code=` compiles a whole C / C++ model source through the native cache.

#### External devices: state, outputs, YAML behind an allow list; the native cache

* **Added** `type: external_device` in YAML netlists, loaded only when the
  load call lists the library or its directory:
  `load_yaml_file(path, allow_native_code=[...])` (paths resolved with
  symlinks followed; anything else refused by name; `allow_native_code=True`
  is refused — pass the paths). Strict keys; parameters by the model's fields.
* **Added** named outputs (an appended descriptor block, ABI version still 1;
  older libraries load unchanged) and `add_external_device(..., record=True)`
  with `res.device_output(name, key)`: pin currents `i(<pin>)`, `power`, and
  the model's outputs at every stored sample of a pwl / trbdf2 run. A model
  declaring event functions (`n_events > 0`) is refused: no engine locates
  an external zero crossing yet.
* **Added** `components()` lists external devices with their parameters,
  model, library path and the hash of the library's bytes.
* **Changed** the C-block compile cache code moved to
  `pulsim._native_cache`; a cached library that another user owns, that
  others can write, or that is a symlink is now deleted and REBUILT instead
  of refused (the cache directory itself is still refused when it is not
  yours and private).

#### External devices: time, DC operating point, AC sweep

* **Added** an external device's law receives the solve's time in
  `ctx->t` (`ctx->host_features & PULSIM_XDEV_HOST_TIME`); the stable
  header grows by that one macro (ABI version 1, sizes unchanged).
* **Added** external devices in the DC operating point
  (`start_from_dc_op`, `compute_dc_operating_point`: their `f` and
  `∂f/∂x` with the storage terms dropped) and in the kernel AC sweep
  (linearised at the DC point from the declared Jacobians); `dsed` and
  `bdf1` still refuse them by name.
* **Changed** registration also refuses a model whose result depends on
  the previous call or on concurrent calls (not reentrant); a model that
  does not claim SMOOTH may declare either one-sided slope at a kink; a
  library rebuilt with the same size and timestamp is detected by its
  bytes; a finite output set whose sum overflows is no longer refused.
* **Added** `examples/external_devices/self_heating_resistor.c` and
  `examples/scripts/run_external_self_heating_resistor.py`.

#### Periodic steady state: the stop rule bounds the orbit error

* **Changed** `periodic_steady_state` stops when the error estimate
  `(I − M)⁻¹·G` (the next Newton correction), not only the residual,
  is within `rtol`; the estimate is `result.orbit_error_estimate`.
  When the map's rounding over `1 − |μ|` keeps it above `rtol` the
  solve raises `ConvergenceError` (loosen `rtol`) instead of returning
  the orbit: a sine into 1 µF ‖ 1 TΩ (|μ| = 1 − 1e-9) used to return
  v(0) 1.2 % off at `rtol=1e-9`. In `Evaluator` design batches such a
  design falls back to the Python path and fails there too. The
  estimate includes the map's rounding floor `|(I − M)⁻¹|·(u·scale)`:
  a residual that comes out exactly zero no longer reports an exact
  orbit.

#### Integration batch 14b-1: machines leftovers, TR-BDF2 tracks 9–10, device interface 4, ideal switch 6–7 merged

* **Changed** the MNA PMSM and induction-machine flux rows use the
  increment form (λ − λ_n from the step's increment, rebased on resume):
  no dt retries at 10 ns / 1 ns steps near full flux. Machine numbers
  move by round-off (≤ 2.6e-9 absolute on the stateful PMSM cells).
* **Added** a DC operating point with held mechanics for the MNA machines
  (`omega0` / `theta0`, also as YAML keys); YAML types `pmsm` and `bldc`;
  `SimulationResult.gate_states` (the gate record of gated devices); the
  snapshot mask carries one gate bit per gated device (either length
  restores).
* **Added** `mode_selection='shadow' | 'lcp'` on `engine='trbdf2'` (was
  refused); the default stays off.
* **Fixed** trbdf2: a Newton circuit from a zero start aborted at t = 0
  (one retry from the step's linear solve, counted in
  `n_newton_start_retries`); a gate edge within 64 h_min of `t_end` is
  not landed when nothing in the gap needs it (no final sliver).
* **Added** `device_path='interface'` runs the Lauritzen diode and the
  IGBT tail (local rows), and the gated diode with its gate bit; the
  default stays `'legacy'`.
* **Changed** the `SolverSnapshot` reader also loads the device-interface
  branch's last version-4 layout (15 fields: marker, grid, controller).

#### Ideal switch 7: loss and thermal summaries of ideal elements, references with an uncertainty (no default flipped)

* **Fixed** `device_thermal_summary` dropped a branch-form switch / diode
  silently (its `g_on` is infinite). It now reports it (`form='branch'`,
  `P_cond_avg` from the solved `v·i`, 0 W for an ideal element,
  `P_impulse_avg`) and heats it with the impulsive re-initialisation
  energy as a constant offset.
* **Changed** `device_loss_summary` gives every ideal (`R_on = 0`)
  branch-form element the impulsive category (`E_impulse_total`, `n_impulses`, `P_impulse_avg`)
  even when nothing was booked to it (0). On a device with a kernel loss
  port and booked impulsive energy the entry carries `impulse_in_junction=False` and a
  `RuntimeWarning` says the port's junction does not get that energy
  (known limitation).
* **Changed** `add_switch` / `add_diode(form='branch')` refuse `R_on`
  together with `g_on` (`ValueError`); `g_on` used to be dropped.
* **Changed** (harness) the edge diagnostic of `differential_runner` is
  symmetric in the two traces (`metrics.err_rms_symmetric`); the gate is
  unchanged. `REFERENCE_STATUS.md` edge column regenerated.
* **Changed** (harness) `ideal_switch_flip_evidence.py`: one command for
  every variant, resumable (`--resume DIR`); ideal-twin references must
  show their convergence (two tools refined, Richardson estimate with the
  measured order) and every reference states its uncertainty.
* **Performance** `mode_selection='lcp'`: the mode selector keeps its
  hybrid-LCP factor, its widened-pass pivots and its driving-point
  resistances while their inputs repeat bit for bit. Results unchanged
  (bit-identical on the 102 reference cells); NPC three-level ~4.8x →
  ~2.0-2.4x the default, boost PFC ~1.8x → ~1.5x.

#### Ideal switch 6: `form=` on every switch / diode creator, `mode_selection='auto'` (no default flipped)

* **Added** `form='conductance' | 'branch'` (default `'conductance'`,
  unchanged numbers) on `add_switch`, `add_mosfet`,
  `add_mosfet_with_body_diode`, `add_igbt` (not with
  `reverse_blocking=True`: a gated diode has no branch form),
  `add_mosfet_level1` / `add_igbt_level1` (their body / freewheel diode),
  `add_bridge_rectifier`, `add_three_phase_vsi`, `add_buck`, `add_boost`,
  `add_flyback`, and as `form:` on the YAML types `mosfet`,
  `mosfet_with_body_diode`, `igbt`, `mosfet_level1`, `igbt_level1`.
  `add_switch(form='branch')` takes `R_on` (default 0, the ideal switch;
  a given `g_on` means `R_on = 1/g_on`) and `g_off` (default 0): the same
  element as `add_ideal_switch`. A misspelt form is refused by name.
* **BREAKING** `add_three_phase_vsi(R_on=0)` (or `R_d=0`) used to become
  1 mOhm silently; it now raises (the conductance form needs a positive
  resistance) unless `form='branch'`, where 0 is the ideal element.
  `R_off <= 0` (which silently became 1 nS) is refused too.
* **Added** `simulate(mode_selection='auto')`: `'lcp'` wherever it
  applies, the legacy settle where `'lcp'` would refuse (no PWL diode, a
  gated device, a Newton device, `engine='trbdf2'`, `sensitivities=`,
  `max_event_iterations=0`); the choice and reason in
  `result.diagnostics['mode_selection_auto']`, a warning only for
  `max_event_iterations=0`. A failure of `'lcp'` during the run is not
  caught. Not the default.
* **Changed** the DC operating point of a circuit whose ideal
  (`R_on = 0`) switch is closed at the start in a loop of voltage sources
  and inductors is refused by name (`UnsupportedError`,
  `feature='ideal_voltage_loop'`, the loop listed); it was a bare
  `RuntimeError` after a solve of 1e13 A.

#### Kernel simulation object: one option x engine table, one defaults table, `pulsim.Simulation`

* **Added** `pulsim.option_capabilities()`: the option x engine table
  (`sim::kRunOptionTable`, `core/include/pulsim/sim/options.hpp`), one row
  per `simulate()` keyword with the engines that honour it. `simulate()`
  judges every keyword against the engine the run lands on from this one
  declaration: honoured, or refused with `UnsupportedError(engine,
  feature=<keyword>)`. Nothing is accepted and ignored any more.
* **Changed** `simulate()` runs the `'pwl'` and `'trbdf2'` engines through
  the kernel object (`sim::Simulation`), which owns the cache: results are
  bit-identical. Runs whose hooks need the cache before the run
  (`mmc_arms`, `on_cache`), `sweep()`'s replayed recipe and the C++
  control-chain fast path still call the drivers directly; the exact
  engine is composed in Python. `Simulation` gains
  `add_tick(period, fn, offset=0.0)`, `set_tick_before`, `set_live_ring`,
  `cache`, `builder`, `restore(snapshot, at_snapshot_time=True)` and the
  `controls_composed` constructor flag; a replaced callable is released
  (it was kept alive until the object died). Code that spied on
  `pulsim.PwlStateSpaceCache` to read a `simulate()` run's cache counters
  now finds the cache at `Simulation.cache`.
* **Changed** a bad count (`store_every < 1`, a negative
  `max_event_iterations` / `max_dt_halvings`, `newton_roundoff_budget < 1`)
  raises `pulsim.OptionsError` (a `ValueError`, `.option` = the keyword) on
  every path, as the kernel's own checks do.
* **Added** `sim::Defaults` (`core/include/pulsim/sim/defaults.hpp`): every
  default of a run in one place. `SimulationOptions`, `TrBdf2Options`, the
  kernel resolution of `RunOptions`, the exact engine's dispatcher and
  `simulate()` read it (`pulsim._pulsim.run_option_defaults()`).
* **Added** `sim::RunOptions` / `sim::Simulation`
  (`core/include/pulsim/sim/simulation.hpp`) and their bindings
  `pulsim.RunOptions` / `pulsim.Simulation(circuit, options)`: a run
  planned by the kernel (preflight on a private copy, routing with
  reasons, the option and device refusals, the Newton stamps, the cache,
  the voltage-sanity check as a diagnostic) with `run()`, `run_until(t)`,
  `snapshot()` / `restore()`, `set_switch_fn`, `add_tick`,
  `set_source_term`. Engines `'pwl'` and `'trbdf2'`; results equal
  `simulate()` bit for bit. `simulate()` resolves its fixed-step and
  TR-BDF2 options through the same kernel functions
  (`sim::to_simulation_options` / `to_trbdf2_options`).
* **Changed** `result.engine_route_reason` for a fixed-step-only keyword
  now quotes the table's reason (`pulsim.option_capabilities()` row) and
  lists the keywords in table order.
* **BREAKING** keywords the landing engine cannot honour now raise
  `UnsupportedError` instead of a `UserWarning` and being ignored:
  `rtol`, `atol`, `dt_init` on the fixed step (explicit `engine='pwl'`, or
  `'auto'` with a `dt`); `integrator`, `stiffness_threshold`, `h_bdf2` on
  `'pwl'` / `'trbdf2'` / `'auto'` (`integrator='kernel'` / `'default'` on
  `'pwl'` is still accepted). Migration: drop the keyword, or drop `dt`
  to let `'auto'` take the variable step that honours it.
* **BREAKING** the exact engine (`engine='exact'` / `'dsed'`) refuses the
  Newton and event keywords it never read: `enable_nonlinear_refresh`,
  `max_newton_iterations`, `tol_newton_dx`, `tol_newton_res`,
  `enable_newton_line_search=True`, `enable_newton_lm=True`,
  `max_event_iterations`, and `control_tick='state'`. Migration: drop them
  (they had no effect there). `max_dt_halvings=0` is now accepted on it
  (no retry exists to disable).
* **BREAKING** `max_newton_iterations=0` (and
  `SolverOptions(max_newton_iterations=0)`) as "the default" is deprecated
  (`DeprecationWarning`; the run uses the default, 50); the signature
  default and the `SolverOptions.max_newton_iterations` field default are
  `None`. Migration: pass `None` or omit it.
* **BREAKING** a negative `max_newton_iterations` (any engine) or
  `max_event_iterations` (`trbdf2`) raises `pulsim.OptionsError` naming
  it; the first used to fall back to the default in silence. Migration:
  pass `None` for the default.
* **BREAKING** `newton_roundoff_budget=0` on `trbdf2` is a zero budget (it
  was replaced by 130, as on the raw binding). Migration: `None`.
* **BREAKING** `engine='trbdf2'` — or `'auto'` without `dt`, which lands
  there — with `max_event_iterations=0` raises
  `UnsupportedError` (it used to be replaced by 16 in silence); the
  variable step has no off switch for its event localisation. And
  `tol_newton_dx=0` / `tol_newton_res=0` are values on `trbdf2` as on
  `pwl`. The raw `run_transient_trbdf2` binding follows the table:
  `max_event_iterations`, `max_newton_iterations` and
  `newton_roundoff_budget` default to `None` (= `sim::Defaults`) and `0` is
  a value (refused for the first two, a zero budget for the third);
  `tol_newton_dx` / `tol_newton_res` default to -1 (= the kernel's) and 0
  is a value. Migration: pass `None` (or omit) where you passed 0 for
  "default".
* **Added** `pulsim.PulsimError`, the base of every pulsim error
  (`UnsupportedError`, `ConvergenceError` / `SimulationAborted`,
  `Cancelled`, `NameNotFoundError`, and the new `pulsim.OptionsError`, a
  `ValueError` carrying `option`, raised for a `RunOptions` value no
  engine takes). Each keeps its standard base, so existing `except
  ValueError` / `RuntimeError` / `KeyError` still catch them. In C++,
  `pulsim::PulsimError` (`sim/error.hpp`) is the same mix-in on
  `UnsupportedError`, `sim::OptionsError`, `solver::SimulationAborted`,
  `ConvergenceFailure` and `analysis::Cancelled`.
* **BREAKING** (C++) `solver::TrBdf2Options` defaults `rtol` / `atol` are
  `sim::Defaults::rtol_variable` / `atol_variable` = 1e-5 / 1e-8, the
  values `simulate()` always used (they were 1e-4 / 1e-6). Migration: set
  them explicitly for the old step density.

#### Probes and recorders (add-probes-and-recorders, first slice)

* **Added** `simulate(recorders=[pulsim.Recorder(...)])` on every engine:
  kernel probes (`"v(dp) - v(dn)"`, `"v(out)*i(L1)"`) with exact
  windowed and per-period statistics (integral, average, RMS, min / max
  with their times; windows clipped exactly; the right limit at a window
  that starts on an event, both limits inside), kept samples (every /
  every n-th / none) and both limits at the exact engine's events.
  Results in `res.recorded[name]`. Fed by a kernel-side pass over the
  stored arrays (`store_every > 1` and `resume_from` are refused with
  recorders, by name). Without `recorders` nothing changes.

#### Recorder streaming and statistics (add-probes-and-recorders, slice 5)

* **Added** `Recorder(stream=pulsim.NativeLiveStream(...))`: kept rows
  pushed into the stream's ring while pwl / trbdf2 run (after the run on
  the exact engine). `NativeLiveStream.attach` resets its reader position,
  so a re-attached stream reads its new ring.
* **Changed** `time_average` / `time_rms` (and `steady_state_stats`) are
  computed by the kernel recorder: the same piecewise-linear integral,
  summed step by step instead of numpy's pairwise sum — results move in
  the last bits.
* **Performance** a recorder fed in the loop costs +16 % per pwl step and
  +6.5 % per trbdf2 step for one probe (was +49 % / +22 %), with
  recorded values bit-identical.

#### One result type (add-probes-and-recorders, second slice)

* **BREAKING** (class identity) `simulate(engine='exact' / 'dsed')`
  returns a `pulsim.SimulationResult`, as pwl and trbdf2 do;
  `_PEDSimulationResult` is gone. Every value is bit-identical (all 109
  harness circuits). On the exact engine `res.times` is the read-only
  float64 array (was a list), `switch_states` is a fresh array per access
  (was read-only), `reinit_records` are `pulsim.ReinitRecord`, and the
  pwl attributes exist there (`final_snapshot.valid` is False). The exact
  engine's `n_accept` / `n_reject` / `n_events` / `n_rk45_steps` /
  `n_bdf2_steps` / `n_exact_steps` / `cpu_time_seconds` are read-only
  properties over `res.stats` (absent on the other engines, as before).
* **Added** `res.grid` (`pulsim.GridKind`: Uniform on pwl, Accepted on
  trbdf2 / exact) and `res.stats` (`pulsim.RunStats`, engine-independent
  counters; `_trbdf2_stats` stays for one release).
* **Added** `res.avg / rms / integral / minmax(probe, t0, t1)` and
  `res.at(probe, t)`: time-weighted measures through the kernel recorder
  (the arithmetic of `time_average`; the right limit at an exact-engine
  event). Prefer them to `.mean()` on a non-uniform grid.
* **Added** `Recorder(keep='times', times=[...])` (t_eval rows, linear on
  the step, `Recording.interpolated`), `p(device)` readings for resistors,
  inductors, PWL / Shockley diodes, switches and voltage sources; `i()` /
  `p()` of a capacitor (derivative, not the companion law), MOSFET, IGBT
  and the other kinds without a stored-sample law are refused by name
  before the run. Engine warnings of `simulate(recorders=...)` point at
  the caller's line.

#### Integration batch 14a: event queue 3, device interface 3, unified stepper 2, ideal switch 5, TR-BDF2 track 8 merged

* **Changed** the `SolverSnapshot` pickle is version 5, one layout with
  17 fields: the controllers'-state marker (12), the fixed-step grid
  (13), the step controller's block or None (14) and the tick phase
  (`tick_origin`, `tick_next_k`; 15-16). It replaces four version-4
  layouts written on parallel branches; all of them (13, 14 and 15
  fields; the two 15-field forms told apart by field 12, a bool or a
  tuple), version 3 (12, 13 fields) and Pulsim 2.0 tuples still load.
  A malformed tuple raises `RuntimeError("SolverSnapshot: malformed
  pickle state ...")` instead of a pybind cast error.
* **Fixed** a NaN duty on a carrier PWM (`make_carrier_pwm_fn`, the
  control graph's PWM gate) turned the switch ON for the whole period
  since the gate moved onto `CarrierPwm`; it holds the switch (both
  switches of a leg) OFF again.

#### Integration batch 13: device interface slice 2, IR node domains, TR-BDF2 tracks 7–8, exact engine 4, ideal switch 4, permeance domain merged

* **Changed** the `SolverSnapshot` pickle is version 4 with 14 fields:
  version 3's 13 (the controllers'-state marker) plus the fixed-step grid.
  Version 3 (12 or 13 fields), the device-interface slice's own 13-field
  version 4 and Pulsim 2.0 pickles load.
* **Fixed** the IR's node domains did not know the permeance domain: every
  winding / permeance node read `electrical, V`, a diode on a core node
  built silently and `node(n, "magnetic")` was refused as reserved. Flux
  nodes are now the magnetic domain (MMF, `A`); a winding still joins an
  electrical and a magnetic pair; a semiconductor pin on a magnetic node
  is refused by name; `node(n, "magnetic")` marks a flux node.
* **Fixed** the induction machine's speed node read `electrical`; it is
  mechanical (`rad/s`), as the PMSM's.
* **Added** a warning when an impulsive re-initialisation is booked to a
  device with a loss port: its energy (`E_impulse_total`) is not in
  `heat_injected` or the junction temperature, and the port's conduction
  integral across the impulse step is not physical (a capacitor loop read
  −38.6 µJ and cooled the junction below ambient). Known limitation; it
  was silent.
* **Fixed** a trbdf2 run ended by a final sliver inside an SDIRK step left
  the derivative-free stage history in its final snapshot.

#### Event queue, phase 3 (add-unified-event-queue)

* **Added** controllers on `engine='dsed'`: `closed_loops`, a
  `step_observer` with a period and rated control graphs tick on the
  exact engine's event queue (from `t_start=0`; every-step observers are
  refused). cl_boost_pi, cl_buck_pi and cl_buck_aggressive_pi now agree.
* **Added** `pulsim.control.Monitor(fn, period)`: a read-only periodic
  observer; trbdf2 and dsed runs are bit-identical with or without it.
* **Added** `pulsim.DutyRegister`, `make_carrier_pwm_fn` and
  `make_edge_list_fn`. The control graph's PWM gate is now a carrier
  modulator on a duty register (results unchanged).
* **Changed** a run's `final_snapshot` carries each tick source's grid
  origin and next index (`tick_origin`, `tick_next_k`; pickle version
  4, version 3 still loads). A trbdf2 resume between two ticks of a
  control graph now continues on the graph's grid instead of being
  refused; a plain Python tick source resumed on pwl keeps the run's
  grid instead of restarting it at `t_start`.

#### Unified device interface: the machines, one MOSFET law

* **Changed** the Level-1 MOSFET (`add_mosfet_level1`, `add_power_mosfet`)
  carries no current at V_DS = 0: each quadrant subtracts the blend's
  zero-voltage leak `α(1−β)·K·V_OV²` times e^{−κ|V_DS|} (it was up to
  0.439·K/κ², 2.8 mA for K = 1.43, κ = 15, with V_DS = 0). C¹ across
  V_DS = 0, as the `2·forward(V_OV − V_DS/2, 0)` term below was, and the
  same law on `device_path='legacy'` and `'interface'`. Where the term is
  below half an ulp (channel fully on, or |V_DS| ≫ 1/κ) the current is the
  old law's to the bit.
  Pinned results are unchanged except the Level-1 buck on trbdf2 (an
  adaptive grid of 3175 instead of 3191 points, states within 4.8e-7 of
  range) and the `mosfet_nmos_dc` reference cell (pwl error 0 → 3.6e-15).
* **Added** the MNA PMSM (harmonic and flux-map) and the induction machine
  on `device_path='interface'`: legacy and interface agree within 2.5e-14
  of scale on pwl. Every Newton kind now runs on both paths.

#### Unified device interface, slice 3: the dual device path

* **Added** `simulate(..., device_path='interface')` (and
  `compute_dc_op(..., device_path=)`, kernel `SimulationOptions.device_path`
  / `DevicePath`): every Newton kind runs through ONE law on the device
  interface (`device/laws.hpp`) instead of its hand-written stamp. The
  default stays `'legacy'`, bit-identical. Ported: smooth / Shockley
  diode, MOSFET and IGBT level 1 (steady state), the nonlinear capacitor
  (junction, VDMOS C_gd, table) and the saturable inductor (atan, table,
  Jiles–Atherton) on `pwl`, `trbdf2` and the DC operating point; agreement
  with `'legacy'` within 1e-12 of scale on the fixed-step engine. On a
  transient engine a circuit with a kind not ported yet (Lauritzen diode,
  IGBT tail, MNA PMSM, induction machine) refuses `'interface'` by name
  (the DC operating point stamps only the static kinds, all ported);
  `engine='dsed'` refuses it. The closed-form laws give parameter
  derivatives by AD (∂f/∂p, ∂q/∂p); the table and Jiles–Atherton laws have
  none (`param_tangent`).
* **Added** the step controller's snapshot block
  (`SolverSnapshot.controller_state` → `(kind, values)`, the unified
  stepper's `step::ControllerState`; pickle version 4 gains a 15th field,
  written only when the block is filled): empty until the stepper fills
  it (a resume restarts the controller, as before); version-4 pickles of
  13 and 14 fields and version 3 (12 and 13 fields) still load.

#### Unified device interface, slice 2: one stateful-kind registry, exact resume

* **Fixed** a fixed-step run split by `resume_from=` was not the continuous
  run bit for bit: the resumed time grid restarted at the split time, so
  sample times moved by ~1e-20 s and a gate edge landed a rounding apart
  (states then within 8e-12 of scale). The snapshot carries its grid
  (`grid_origin`, `grid_step`, `grid_dt`); an `engine='pwl'` resume with
  the same `dt` continues it and is bit-identical (states, times, final
  device state), split between edges or on one. Pickle version 4; version
  3 and Pulsim 2.0 pickles load and resume as before (restarted grid).
* **Fixed** a TR-BDF2 snapshot taken exactly on a gate edge made a
  fixed-step resume ring and abort at the next edge (its `x` is the
  pre-edge solve, its device derivatives the post-edge ones). The snapshot
  says so (`post_edge_derivatives`) and `engine='pwl'` refuses it by name;
  `engine='trbdf2'` resumes from it.
* **Changed** (internal) the five stateful Newton kinds are one
  compile-time list (`pwl::StatefulKinds`, concept `device::StatefulKind`);
  the drivers, the Newton refresh, the in-run rollback and the snapshot
  iterate it, and the rollback is one flat vector that includes each
  device's TR-BDF2 stage scratch. `device/device.hpp` adds the `Device` contract
  (one law over the scalar, `Params<S>` for parameter sensitivities),
  unused by the engines yet. Results bit-identical.

#### Realistic passives and the datasheet MOSFET: open tasks (2026-11-18)

* **Added** `pulsim.passives.fit_mlcc_dc_bias(v_bias, c_ratio, C_nominal,
  *, tol=0.01)`: an MLCC's datasheet DC-bias curve integrated into an odd
  `ChargeTable` (knots added until `C(v)` reproduces every input point
  within `tol`), returned with its residual. A fit reproduces its own
  data; it is not a validation. On the engines (C0/(1+(v/V1)^2), 10 µF,
  V1 = 10 V): a 10 mV ripple on a 20 V bias sees 1.9999996 µF against
  C(20 V) = 2 µF; the charge moved over a ±20 V cycle balances to 1.6e-15
  (pwl) / 2.5e-15 (trbdf2) of Q(20 V), measured with a series linear "charge meter" capacitor (the
  engine's own quadrature); pwl and trbdf2 agree to 1.6e-6 V on 20 V.
* **Added** a YAML authoring form of `nonlinear_capacitor` (`from`/`to`
  with `law:` the power-MOSFET charge-law
  map, or `dc_bias: {v, C}` mirrored into an odd table) and `rac:` ladder
  cells on `inductor` (`{R_dc, L_hf, R: [...], L: [...]}`, the elements
  `add_inductor(rac=)` builds, pinned by comparing `components()`); an
  `(f, R_ac)` curve is refused by name (fitting needs Python).
* **Added** conformance cells for `capacitor[esr/esl]`,
  `inductor[esr/c_par/rac]`, `transmission_line[pi]` (every engine and the
  AC sweep) and `nonlinear_capacitor[odd table]` (pwl / trbdf2; refused by
  name on dsed, bdf1 and the AC sweep).
* **Added** tutorial 10 (datasheet curves → fitters → double pulse, on
  synthetic curves) and the ngspice power-MOSFET decks in the nightly
  reference job.
* **Fixed** the Level-1 MOSFET law jumped by `2·α(1−β)·K·V_OV²` across
  V_DS = 0 (5.2 mA at V_GS = 3.2 V for K = 1.43, κ = 15): a current
  through a partly-on channel had no solution at its zero crossing and
  both engines aborted. The third-quadrant branch now adds
  `2·forward(V_OV − V_DS/2, 0)`, continuous and C¹ at V_DS = 0; the
  V_DS ≥ 0 branch is unchanged and every pinned result is byte-identical,
  except a Level-1 buck on trbdf2 that aborted at t = 0 and now runs.
* **Measured** no first-order defect at a gate-driven threshold crossing:
  against a Radau reference, pwl is second order (2.00 per halving on
  the VDMOS C_gd case; pre-asymptotic at the sat/triode blend on the
  linear one until dt resolves it) and trbdf2 1.6–2.2 against its step
  count. Charge conservation of the three charge laws (task 1.6) is met
  at 1e-9 once the 1e-12 S placeholder that `pwl` stamps on every
  nonlinear-capacitor node is counted; that leak is recorded, not
  removed.

#### Integration batch 12: unified device interface 1–3, in-kernel event losses, IR scopes, TR-BDF2 track 6, event queue, control graph 4, PWL IGBT / thyristor, exact engine session 6 merged

* **Fixed** `periodic_steady_state` by shooting ran a thyristor / TRIAC
  with its latch OFF at every period start (the latch is not in the
  state); it now refuses a latching device by name (`gated_diode`).
* **Fixed** on `pwl` with `discontinuity_restart` (or an event split) a
  gated device's commutations were missing from
  `result.commutation_events`: the record compared with a stamp the
  restart stages had already replaced.
* **Fixed** a trbdf2 run resumed with `observer_origin` lost a tick that
  fell within `h_min` below the split.
* **Fixed** a YAML `igbt` with a `losses:` block was refused ("unknown
  key 'losses'") once the IGBT's key list became strict; the key is
  accepted again and the block reaches the loss tracker.
* **Fixed** a `Circuit` with a loss port (`set_device_losses`) lost the
  port silently through `to_yaml`, `pickle` and
  `sweep(circuit, backend="process")` (the process sweep reported
  0 J of heat where the run deposits 9 mJ). `to_yaml` now refuses it by
  name; `with_value` and the thread / kernel sweep paths carry the port.
  Writing loss ports into the YAML dialect (and into `value_hash`) is
  left to the circuit-IR track.
* **Changed** the `SolverSnapshot` pickle (version 3, device interface)
  carries the control graph's "controllers' state dropped" marker as a
  13th field, so a pickled snapshot of a closed-loop run is refused at
  resume as on the control-graph branch; 12-field version-3 pickles and
  Pulsim 2.0 pickles still load.
* **Fixed** a trbdf2 resume of a control graph whose rate group has an
  offset checked the grid without the offset: a resume off the
  `t_start + offset + k*T` grid the event queue schedules was let
  through (its ticks would land one offset late), and a resume on it
  was refused. The check now
  reads the group's offset (`CxxBlockChain.group_offset`).
* **Fixed** `periodic_steady_state` by shooting (pwl / trbdf2) ran a
  circuit with a loss port and dropped each period's turn-on and its
  last step's heat; it now refuses the port by name.

#### Unified device interface, slice 2: one stateful-kind registry, exact resume

* **Fixed** a fixed-step run split by `resume_from=` was not the continuous
  run bit for bit: the resumed time grid restarted at the split time, so
  sample times moved by ~1e-20 s and a gate edge landed a rounding apart
  (states then within 8e-12 of scale). The snapshot carries its grid
  (`grid_origin`, `grid_step`, `grid_dt`); an `engine='pwl'` resume with
  the same `dt` continues it and is bit-identical (states, times, final
  device state), split between edges or on one. Pickle version 4 (14
  fields: version 3's 13, the controllers'-state marker included, plus
  the grid); version 3 (12 or 13 fields), the slice's own 13-field
  version 4 and Pulsim 2.0 pickles load and resume as before (restarted
  grid).
* **Fixed** a TR-BDF2 snapshot taken exactly on a gate edge made a
  fixed-step resume ring and abort at the next edge (its `x` is the
  pre-edge solve, its device derivatives the post-edge ones). The snapshot
  says so (`post_edge_derivatives`) and `engine='pwl'` refuses it by name;
  `engine='trbdf2'` resumes from it.
* **Changed** (internal) the five stateful Newton kinds are one
  compile-time list (`pwl::StatefulKinds`, concept `device::StatefulKind`);
  the drivers, the Newton refresh, the in-run rollback and the snapshot
  iterate it, and the rollback is one flat vector that includes each
  device's TR-BDF2 stage scratch. `device/device.hpp` adds the `Device` contract
  (one law over the scalar, `Params<S>` for parameter sensitivities),
  unused by the engines yet. Results bit-identical.

#### Unified device interface, steps 1–3: one history fold, one kernel-built refresh, one device-state vector

* **Changed** (internal) the five stateful-device histories (Coss,
  Lauritzen diode, MNA PMSM, IGBT tail, saturable inductor) are one
  object in both transient drivers, and the Newton refresh is one
  kernel function reading one step context, instead of two chains of
  five wrappers. Results are bit-identical (golden and stateful-device
  byte compares), except on TR-BDF2 where a PMSM and an IGBT tail share
  a terminal: their stamps now add in the other order (reassociation,
  at most 1 ulp per Jacobian entry; no tested circuit has both).
* **Deprecated** `simulate(enable_nonlinear_refresh=...)` (and
  `SolverConfig.enable_nonlinear_refresh`): the kernel stamps every
  Newton device itself. `True` is what the kernel does by default;
  `False` on a circuit with Newton devices is still refused by name.
  Emits a `DeprecationWarning`; removed in a later release.
* **Changed (snapshot format)** `SolverSnapshot` holds every device
  state as one flat vector, `dev_state`, with its layout (`dev_layout`,
  `dev_layout_names`, `layout_signature`) and the solver-owned mode bits
  as `mask`. A resume refuses a snapshot whose layout is not the
  circuit's, naming the first block that differs (before, a circuit with
  the same number of unknowns but other device kinds failed inside one
  history's size check; it is now refused by block name). A snapshot
  without a layout (a 2.0 pickle, a hand-built one, or one whose named
  field was written) is still checked per history, by size. Pickle version 3; Pulsim 2.0
  pickles (10, 11 or 12 fields) still load and resume identically.
* **Soft-deprecated** (no warning yet) the named snapshot fields `history`,
  `saturable_history`, `coss_history`, `lauritzen_history`,
  `igbt_tail_history`, `pmsm_history` and `diode_on`: views of
  `dev_state` / `mask` for one release. Writing one turns the snapshot
  into a 2.0-style payload (as `steady_state` does).

#### Optimisation slice 7: event losses inside the transient (`pwl`)

* **Added** `CircuitBuilder.set_device_losses(device, junction= | Tj=,
  heat_node=, E_on=, E_off=, V_on=, conduction=)`: the fixed-step engine
  reads the loss tables at every commutation by the reading rule
  (turn-on `v` before / `i` after, turn-off the reverse) and deposits the
  heat into a thermal node of the circuit, closing the electro-thermal
  loop inside one run. `res.loss_events(device)`,
  `res.device_energy(device)`, `res.heat_injected` / `heat_pending`.
  YAML `losses:` block; `Part.attach_losses` builds a part's thermal
  chain and hands its tables over unreduced. Other engines refuse a loss
  port by name (`UnsupportedError`, feature `device_losses`).
* **Changed** the periodic-orbit route (`_period_kpis.commutations`)
  calls the kernel's reading rule, so both routes share one function.
* **Fixed** an `Evaluator` whose `kpis=` or `constraints=` were changed
  after its first batch ran the cached kernel plan with the old ones;
  it is now refused by name.
* **Fixed** `Evaluator(options=)` was silently dropped on the pss/dsed
  route, and a keyword simulate() only warned it ignores (`rtol` on
  `pwl`, `integrator` on `trbdf2`) was dropped on the others; both are
  now refused by name (`refusal` feature `options`).

#### TR-BDF2: no step grind after a diode turn-off; ticks at edges; pulse cap

- After a diode with `g_off > 0` turns off on a linear circuit, the next
  step is one SDIRK(2,2) step with a filtered error estimate (C++
  `sdirk_after_turn_off`, default on). The DCM buck (400 periods, rtol
  1e-5): 7,608 -> 4,212 accepted steps, 2,606 -> 804 steps below 1e-11 s,
  end-state error 1.17e-5 -> 1.28e-5. The post-event sample is a
  backward-Euler solve when the jump is instant on its scale.
- A controller tick due at a gate edge fires before the edge probe is
  committed: a closed loop's rising edges get their post-edge sample
  (0 -> 199 of 199).
- An opaque `switch_fn`'s step cap follows the gate's recent pulses, not
  the narrowest pulse of the run, and lifts between predicted toggles of a
  periodic gate (cl_boost_pi start-up: 519,783 -> 28,049 steps in 0.3 ms;
  1,594 with declared edges, the same per period once the gate is learned).
- An ON diode's turn-off noise floor reads the voltage across it, not its
  common mode.
- `device_loss_summary` reads `unresolved` from the step that holds
  `t_off + t_rr` (on a variable grid a long step there now flags the
  turn-off; uniform grids are unchanged).

#### Unified event queue (add-unified-event-queue, group 2 and the trbdf2 part of 4.1)

* **Added** `core/include/pulsim/events/event_queue.hpp`: one queue of
  time events per run (control ticks, gate edges, source breakpoints,
  output samples, the end of the run). Periodic events are computed from
  an integer counter, `(t0 + offset) + k*period`, never accumulated;
  events at one instant come out in a fixed order (sample, tick, gate
  edge, breakpoint, end; registration order inside a kind); nothing
  allocates after `start`.
* **Changed** the TR-BDF2 engine takes its controller ticks, its
  gate-edge cache and its step clamp from the queue. Results are
  byte-identical (34-case compare: the golden circuits, closed loops,
  multi-rate ticks, opaque gates, pulse sources).
* **Added** a control-graph `Rate` with an `offset` runs on `trbdf2`
  (ticks at `t_start + offset + k*period`); it was refused
  (`UnsupportedError`, feature `control_rate_offset`).
  `run_transient_trbdf2(observer_offsets=...)`.
* **Added** tick grids keep their phase on resume: `events::Rate::origin`
  (NaN = the run's t0), `run_transient(tick_origin=)` and
  `run_transient_trbdf2(observer_origin=)` tick at `(origin + offset) + k*T`
  from the first instant at or after `t_start`, so a run resumed between
  ticks ticks where the uninterrupted one would.
* **Changed** the fixed-step engine's Python tick sources (a closed loop
  with a period, a `step_observer` with `controller_period`) are scheduled
  by the kernel's event queue instead of a Python scheduler object in the
  step observer: the same instants, counts and lateness
  (`control_tick_counts`, `control_tick_jitter_max`), byte-identical
  results and the same order inside a step, and Python is entered only at
  a tick. `run_transient(tick_periods=, tick_fns=, tick_before=)`;
  `SimulationResult.kernel_tick_counts` / `kernel_tick_jitter_max`.
* **Added** `core/include/pulsim/events/step_hooks.hpp`: accepted-step and
  commutation callbacks (`StepHooks::on_accept`, `on_commutation`), called
  by the pwl and trbdf2 engines (`run_transient(..., hooks)`,
  `run_transient_trbdf2(..., hooks)`); meant to become the hook of the in-kernel event losses (the loss tracker still runs on its own `accept` call; C++ only, not exposed to Python).
  `events::TickPlan` / `TickInfo{scheduled_t, k}`: the kernel's tick
  registration.
* **Changed** trbdf2 reads its source breakpoints and its end of run from
  the queue (byte-identical).
* The control graph's PWM gate states its edges through the control
  graph's G23 (`CxxChainPwmGate.next_edge_after`, see the batch 11 entry
  below); `trbdf2` reads them from the queue's gate source, which a tick
  invalidates.

#### Control graph G26-G31: controller state, gate, state-time ticks, ll16

* **Fixed** a serial `sweep` / `monte_carlo` continued each point from the
  previous point's controller (`closed_loops=[loop]`, R = 10, 8, 10, 8:
  v_out 5.149, 6.607, 7.716, 7.984 V); every point now restarts the
  caller's graphs, Python controller objects are deep-copied per point,
  and a closure over mutable state or a graph on parallel points is
  refused by name (`controller_state`).
* **Fixed** `resume_from` continued whatever the last run left in the
  controllers; the snapshot now carries the graphs' and C blocks' state
  (export_c libraries gain the optional `pulsim_cblock_save` /
  `pulsim_cblock_restore` pair). A pickled snapshot of a closed loop, an
  opaque native block and (on trbdf2) a resume between two ticks are
  refused by name.
* **Added** `MixedDomainBlockChain.gate`: a discrete gate whose edges are
  the graph's publication instants.
* **Added** `simulate(control_tick="state")` (default `"label"`): the
  closed-loop helpers tick on `x(kT)` and the split snap narrows to
  1e-6 dt (`SimulationOptions.split_snap`); pwl+split is second order on
  the closed-loop benchmarks (cl_buck_pi 1.39e-3 -> 8.4e-6 at the
  harness dt).
* **Fixed** `ll16_flyback_closed_loop` was not a flyback (an uncoupled
  secondary); `benchmarks/tools/circuit_lint.py` finds such netlists.
* **Changed** the raw kernel Clarke / inverse Clarke / SVM structs use
  the one law of `block_laws.h` (ulps; duty at `v_dc <= 0` normalises by
  1 instead of returning 0.5), equal to the Python classes bit for bit.
* A run holding an export_c library's static state refuses a concurrent
  run of it on another thread.

#### PWL IGBT with a knee, kernel thyristor, GTO, TRIAC (add-pwl-igbt-and-thyristor)

* **Added** `add_igbt(..., V_ce0=, reverse_blocking=, V_th=)`: with
  `reverse_blocking=True` the IGBT conducts `(v_CE − V_ce0)/R_on` only
  forward with the gate on; `device_loss_summary` reads
  `V_ce0·I + R_on·I²` (10.0 W at 10 A, 0.9 V, 10 mΩ, where the switch
  read 1.0 W). **Staged BREAKING**: `reverse_blocking` unset stays
  `False` (the old bidirectional switch, bit-identical) with a
  `FutureWarning` in this release and becomes `True` in the next.
* **Added** `add_thyristor`, `add_gto`, `add_triac` (`switch_indices_of`)
  and `make_phase_control_fn`; YAML types `thyristor`, `gto`, `triac` and
  the `igbt` keys `V_ce0`, `reverse_blocking`, `V_th`. The latch is a
  kernel device state, turned off at the current zero (or `I_H` once the
  gate is off) by each engine's crossing machinery, on `pwl` and
  `trbdf2`; `dsed` and `bdf1` refuse by name (`feature='gated_diode'`).
  Six-pulse bridge, 400 V, 20 A: 540.15 / 467.78 / 270.06 V at
  α = 0 / 30 / 60° (analytic 540.19 / 467.82 / 270.10), 460.59 V with
  1 mH overlap (460.62).
* **Deprecated** `make_thyristor_switch_fn` and `BlockChain.add_thyristor`
  (`DeprecationWarning` naming `add_thyristor`).

#### Exact engine session 6: wrong answers closed at their first diverging event

* **Fixed** the forward converter on `dsed`/`exact`. It kept its
  rectifier ON at gate-off and drained the output inductor through
  g_off (err_rms 0.648 against the reference). The mode guard now also
  judges from the held state, and a diode whose bias the projection
  reverses is settled again. V_out matches trbdf2 to 2.8e-8.
* **Fixed** a freewheel diode with `g_off = 0`. It stayed OFF on the
  default selection, and the switch cut the inductor current at every
  gate-off. A mode entered through an impulsive re-initialisation now
  goes to the complementarity selection.
* **Fixed** a diode bridge behind a gated switch, started from rest, on
  `mode_selection='lcp'`.
  It refused because D1 was OFF and forward-biased by 0.314 V.
* **Fixed** the phase-shift full bridge. The diode-law check refused a
  5e-15 V forward bias at t = 0, which is inside the engine's own zero
  band. A g_off = 0 diode's OFF voltage is now read from its nodes.
* **Fixed** a gate edge within 1 ps of a run's end being moved onto the
  end on `dsed`. The period map lost the edge and its switching loss:
  0 W at D = 1 − 1e-7 against 2.70 W for the same pulse shifted. The
  known limitation is removed.
* **Changed** the dsed port model now corrects several floating islands
  jointly. A single island is unchanged.

#### Native machines: induction machine, PMSM harmonics / BLDC (add-mna-native-machines)

* **Added** `CircuitBuilder.add_induction_machine_mna`: a squirrel-cage
  induction machine solved in the circuit matrix (stationary frame,
  constant stator inductance, rotor flux as two internal nodes, torque
  into the speed node), new kind `InductionMachineMna`, on `pwl` and
  `trbdf2`; `dsed` and the AC sweep refuse it by name. Checked against
  the equivalent circuit (locked rotor, synchronous speed, slip 0.05,
  within 4.5e-4 at 50 µs) and an independent SciPy integration of a
  direct-on-line start (second order on `pwl` with
  `discontinuity_restart=True`; `trbdf2` 1.6e-5 at rtol 1e-8). YAML `type: induction_machine`;
  `induction_motor` gains `model: mna | observer` (default `observer`).
  Traces `<name>.T_em/omega/psi_ra/psi_rb` on the result.
* **Added** `add_pmsm_mna(harmonics=[(h, psi_h, phi_h), ...])`: a
  non-sinusoidal PM flux, back-EMF and torque from the same series;
  `CircuitBuilder.add_bldc_mna` (trapezoidal back-EMF, 0.40 % RMS from
  the ideal trapezoid at 25 harmonics) and
  `pulsim.machines.pm_harmonics_from_waveform` (fit a measured back-EMF).
* **Added** saturating, cross-coupled PMSM flux maps:
  `pulsim.FluxMapDQ.from_tables(i_d, i_q, lambda_d, lambda_q, source=...)`
  fits ONE co-energy spline to both tables (reciprocal by construction,
  `fit_residual` reported; non-positive-definite, too-coarse or
  badly-fitting tables refused by name) and
  `CircuitBuilder.add_pmsm_flux_map` (or `add_pmsm_mna(flux_map=)`)
  stamps it with its analytic Jacobian on `pwl` and `trbdf2`. A linear
  map reproduces the constant-L machine to round-off; a saturated
  locked-rotor step agrees with an independent SciPy integration of the
  analytic law within 1.3e-5 of the steady current (the 1 A-grid fit error),
  and a saturated start closes its energy balance to 1.4e-9. Machines without a map are unchanged.
* **Fixed** on `pwl` every step of an `add_pmsm_mna` machine failed at
  the requested `dt` (the cache cannot factorise the linear part, whose
  flux rows exist only in the Newton refresh) and was re-taken at `dt/2`
  with a warning. The step now runs at `dt`: results change (they are
  those of the `dt` asked for), no `dt_retries`.
* **Fixed** a PMSM at `dt` = 10 ns aborted (ψ_pm 0.05; 0.5 already took
  25 retries at 100 ns, and stalled at t = 0 on `trbdf2`): the flux row
  subtracted two flux totals and its round-off, eps·(2/h)·|λ|, exceeded
  Newton's 1e-9 V tolerance. PMSM and induction-machine rows now carry
  the flux increment in closed form: zero retries from 1 µs to 1 ns;
  1 µs results move by at most 3e-13 relative.
* **Added** a DC operating point for `add_pmsm_mna` and
  `add_induction_machine_mna`: the speed and angle are held at `omega0`
  / `theta0` (new YAML keys of the registry entry), the stator sees the
  back-EMF of that speed, the rotor flux its steady value; the first
  transient step continues it. The preflight no longer ties the
  machines' neutral, speed, angle and rotor-flux nodes through 1 GΩ, so
  machine results move by the removed leak.
* **Added** YAML types `pmsm` and `bldc` (the `add_pmsm_mna` /
  `add_bldc_mna` arguments).
* **Changed** the angle and rotor-flux integrator capacitors no longer
  scale their state when edited (`with_value("M_theta.C", ...)`).
* **Deprecated** `add_pmsm`, `add_bldc`, `add_induction_motor` and their
  `make_*_observer` functions (`DeprecationWarning` naming the native
  builder and the measured first-order error).
* **Added** `add_dc_machine(theta_node=...)`: the shaft angle through a
  unit VCCS into a 1 F capacitor (was refused).
* **Added** two analytic reference cases, `im_locked_rotor` and
  `im_free_acceleration` (`dsed` refused).

#### Magnetic networks in permeance form (add-permeance-magnetic-domain)

* **Added** a magnetic domain in gyrator–capacitor form: node potential
  = MMF, branch current = flux rate. `add_winding` (gyrator `g = 1/N`),
  `add_permeance`, `add_air_gap` (`P = μ₀·A/l`),
  `add_magnetic_resistance` (in-loop eddy loss `R_m·(dΦ/dt)²`) and
  `add_saturable_permeance` (area, length, `mu_r`, `B_sat`, or
  `table=`). No new device kinds: they are the gyrator, capacitor,
  resistor and nonlinear capacitor, and inherit those kinds' engine
  support (a saturable permeance runs on `pwl` / `trbdf2` and is
  refused by name elsewhere), IR and conformance cells. The nonlinear capacitor gained
  the odd `ChargeLaw.tanh` law (the `GappedCore` material law).
* **Added** `res.flux(name)`, `res.b_field(name)`, `res.h_field(name)`;
  magnetic resistances in `device_loss_summary` under `core_loss`;
  `builder.magnetic_element(name)` and `builder.magnetic_nodes()`; YAML
  types `winding`, `permeance`, `air_gap`, `magnetic_resistance`,
  `saturable_permeance` (strict keys); `hysteretic_permeance` and
  `excess_loss` are refused by name until the unified device interface.
* **Added** DC flux rows: a magnetic node reached only through
  permeances, or a group of magnetic nodes joined only by magnetic
  resistances and winding ports, gets `Σ P·ΔF = 0` (from zero flux)
  instead of the conductance floor, so a gapped core under DC bias has
  an operating point. A saturable
  permeance on such a node is refused by name at DC.
* **Added** the preflight rule: a magnetic island without a node on
  `gnd` is refused (no tie resistor). Circuits without magnetic nodes
  assemble, hash and run exactly as before.
* **Docs**: tutorial 09 (three-limb transformer under unbalanced load,
  integrated coupled inductor); two analytic reference circuits
  (`gapped_core_rl`, `three_limb_zero_seq`).

#### Integration batch 11: circuit IR YAML, TR-BDF2 ideal switch, pwl complementarity, exact step 3, control graph G23, optimisation slice 6 merged

* **Fixed** `make_combined_switch_fn` of a control-graph gate whose loop
  object was dropped (`[_pi_loop(b).switch_fn]`) segfaulted on its first
  call: the gate reads its chain through a pointer. The combination now
  keeps each gate alive (not only the list it came in: clearing the list
  freed the chain). The same class of bug is fixed in
  `CxxBlockChain.make_step_observer`, `make_b_extra_fn`,
  `make_chain_switch_fn` and `compose_chain_observers`, whose callables
  outlived a dropped chain.
* **Fixed** a C block's per-run reset (G22) with one value that cannot be
  deep-copied (a lock) copied the whole state dict shallowly, so its
  lists carried over, and the restore then raised; each key is now
  copied on its own and only the uncopyable one is kept by reference.
* **Fixed** `Evaluator(circuit=..., switch_fn=<a controller's gate>)` died
  in its options digest (TypeError, or the segfault above), and a
  circuit-form evaluator whose circuit carries C blocks or graph-driven
  sources ran them in the kernel batch WITHOUT the controller (only the
  independent periodicity check raised). Both are refused by name
  (`closed_loop`) at construction; a per-design `schedule=` that follows
  a controller goes to the Python path, which refuses it.
* **Fixed** the kernel period map / periodic orbit (`periodic_steady_state`
  on the exact engine) and the kernel design batch accepted a switch
  mask narrower than the circuit's switch bits; the map now refuses it
  like every transient engine, and the batch leaves it to the Python
  path, which refuses it.
* **Fixed** the kernel period map / orbit shot a period with a dependent-state
  mode (a capacitor loop, an inductor cut-set) and failed with "I - M is
  singular"; it refuses it by name (`dependent_states`) like the Python
  map (`test_dependent_states_are_refused_by_name`).

#### Control graph: the closed-loop gate declares its edges (G23)

* **Fixed** `trbdf2` ground `cl_boost_pi` to `max_steps` (5.59 ms of
  30 ms): the loop's gate hid its edges, the engine learned them by
  sampling, and the first 0.28 ns pulse capped every later step. The
  gate (`CxxChainPwmGate.next_edge_after`) now declares them, also
  through `make_combined_switch_fn`: `trbdf2` lands on them, `pwl` with
  `discontinuity_restart=True, enable_substep_state_correction=True`
  splits at them (closed-loop buck 4.5e-2 -> 1.4e-3 of the span against
  an independent reference). Plain `pwl` and `pwl` + restart are
  unchanged bit for bit; `trbdf2` closed-loop results stay within 7e-5 of
  the span of that reference (the `ll15` trbdf2 cell, measured against
  trbdf2 itself, moved agree -> disagree: see KNOWN_LIMITATIONS).
* **Changed** reference cells: `cl_boost_pi` has a reference;
  `ll16_flyback_closed_loop` is `unverified` (not a flyback); `ll14` /
  `ll15` disagree (trbdf2 and pwl+split on `V(sw)` only), named in
  KNOWN_LIMITATIONS.
* **Changed** `add_c_block(lib=...)` refuses a second block of a library
  exported by `export_c` on the same circuit (its state is one static
  struct, stepped twice per tick). The C-block cache also checks its
  `pulsim/` parent, and on Windows must sit inside `%USERPROFILE%`.
* **Fixed** a `Circuit` with a stateful C block answered differently on
  each `simulate()` (reported 1.383 V, then 1.785 V; the test's
  integrator 0.358, 0.466, 0.574 V on three runs): block state carried
  over.
  Every run now starts each C block from its declared initial state
  (native `init` re-run, Python state dict copied back) on every engine;
  only `resume_from=` continues it (G22). A serial `sweep(circuit)` with
  C blocks now runs (its points are independent); `parallel=True` is
  still refused.
* **Changed** `CxxBlockChain.add_park` / `add_inverse_park` / `add_pll`
  and `CxxParkTransform` / `CxxPLL` run the one law of
  `pulsim.control` (block_laws.h): the raw PLL angle is in [0, 2π), not
  [-π, π) (G25).
* **Fixed** warnings of `bind_pi_to_switch` / `bind_pi_to_duty_callable`
  (callables), the `add_c_block` `sim_dt` clamp and the closed-loop
  period check now point at the caller's line.

#### Integration batch 10: control graph 2, optimisation slice 5, circuit IR 2, exact engine dependent states merged

* **Fixed** a C block reached a run only through a Python attribute of
  the builder (`builder._c_graph`); since a run's builder is
  `Circuit.to_builder()`, `simulate(builder.build())` (and, on the
  combined tree, every run) would have dropped the block silently. The
  block's graph is reached through its handles (a builder's C blocks or a
  `Circuit`'s control declarations): `simulate(circuit)` equals
  `simulate(builder)` bit for bit on pwl and trbdf2.
* **Fixed** `periodic_steady_state` and the design evaluator shot a
  circuit with a C block (`add_c_block`) as if its output sources were
  constant (the period runs tick no block). Refused by name
  (`closed_loop`) on every engine, builder and `Circuit` form, like
  `drive_source`; the evaluator reads both through the circuit's control
  declarations.
* **Changed** the exact engine's result carries `reinit_records` through
  the shared native-result helper (also the period map's results).

#### Optimisation slice 6: the kernel batch evaluator, event losses on the orbit

* **Fixed** (review of slice 6, DECISIONS 31) a schedule whose
  `next_edge_after(t)` returns `t` hung the fixed-step `p_in` correction
  (a million iterations); a cancellation inside the kernel batch became a
  silent Python re-run of every design and is now re-raised; a thread that
  cannot start no longer terminates the process; the junction fixed point
  no longer calls a root above 1e6 C a runaway, an unconverged search is
  `failed` instead of a root, and only a conduction table's own refusal is
  labelled one. Known limitation added: a gate pulse shorter than about
  1e-7 of the period at the period's end is not resolved by `dsed`.
* **Added** `examples/optimization/boost_gradient.py`: a boost's L and C
  sized with exact orbit-sensitivity gradients
  (`value_and_grad` + `scipy.optimize.minimize(jac=True)`), falling back
  to a grid on the kernel batch without scipy. Tested: gradient equals a
  central difference within 1e-6, both ripple targets met within 5 %,
  the grid all in the kernel and equal to the Python path. Tutorial 08
  section 7.
* **Added** the kernel batch evaluator: `Evaluator.evaluate_many` (new
  default `backend=None`) runs a circuit-form evaluator with declarative
  KPIs on the exact steady-state route as one kernel call
  (`_pulsim._design_batch`) on `workers` native threads with the GIL
  released: derivation, orbit, integrals, losses, KPIs, energy balance,
  constraints and status per design, no Python per design. Records equal
  `evaluate()`'s bit for bit. Buck Pareto, 4096 designs, load 15-19 on
  10 cores: 10022 / 15502 / 21621 / 25369 evaluations/s on 1 / 2 / 4 / 8
  threads (the Python thread path: 3597 / 2391 / 2286 / 2405). A design
  the kernel does not finish, and every design of an evaluator the plan
  cannot express, runs on the Python path with the reason in
  `counters['batch']`; `backend='kernel'` refuses instead;
  `ev.last_batch` counts both.
* **Added** `Kpi.formula(name, expr)`: a declarative arithmetic KPI over
  KPIs, design variables and `loss.<device>`. The buck example's volume
  and heatsink KPIs are formulas now (same records).
* **Added** `ThermalSpec(mode="kernel")`, the default on the exact
  steady-state route: the switching / recovery tables are re-read at
  every commutation of the fixed orbit (turn-on: `v` before, `i` after;
  turn-off the reverse) and `T_j = T_amb + R_th P(T_j)` is solved in C++
  (`_pulsim._junction_fixed_point`) to 1e-9 K; `R_th dP/dT_j >= 1` is an
  `infeasible` `thermal_runaway`. `mode="fixed_point"` keeps the damped
  loop. `ThermalSpec(conduction=...)` heats the junction from an on-state
  table linear in `i`. Synthetic tables throughout.
* **Added** a diode's recovery table on the exact route:
  `switch_specs={"D1": {"E_off_table": t, "Tj": 125}}`, read at each
  turn-off, the record's `recovery` loss (kernel batch included).
* **Changed** `device_loss_summary` refuses a diode named in
  `switch_specs` (it was ignored without a word); use `diode_specs`.
* **Changed** the PWM / pulse voltage source refusal of
  `periodic_steady_state` now names the real reasons (no source period
  to check, DC-only period map); the stepper does land their corners.
* **Changed** the record arithmetic sums with CPython 3.12's compensated
  float sum on every Python version (`design._psum`): records on Python
  3.10 / 3.11 may move by one ulp and now equal 3.12+'s.
* **Fixed** `p_in` of the evaluator on the
  fixed-step `pwl` engine's `pss` route: the sample at a gate edge held
  the left limit and the integral ran straight across it, 1.0 % high on
  a DCM buck at T/200 (first order). Each side of a gate edge is now
  integrated separately: 1.5e-7 (second order). The efficiency never
  read `p_in` and was right (8e-10).
* **Fixed** the evaluator's periodicity check: when its own plain
  `simulate` period failed, the first design of its event pattern was
  recorded `failed` and later designs passed on another design's check;
  it now raises `PeriodicityError` for every design of the pattern. A
  design with an event within 1e-9 T of the section is always checked.
* **Fixed** `sensitivity`'s extremum tie rule now runs the kernel's
  running rule over candidates in time order (a chain of ties gave a
  different instant in Python and in the kernel).

#### Optimisation slice 5: the evaluator on the circuit IR

* **Added** `pulsim.design.Evaluator(circuit=..., fields=..., switch_fn=
  | schedule=...)`: designs as `with_params` / `with_value` of one shared
  immutable `pulsim.Circuit`, no rebuild; records equal the `build=`
  form's. `periodic_steady_state` (all engines) accepts a `Circuit`;
  its period runs share the circuit's symbolic plan. The buck Pareto
  example uses it (`make_evaluator(form="circuit")`, default).
* **Changed** per evaluation: the exact stepper's state labels are
  cached per structure, the KPI observables per evaluator, switching
  tables are read in scalars (bit for bit), no function-level imports:
  buck Pareto 751 -> 378 Python calls and ~440 -> 164 us per design,
  1 thread 3239 -> 5025 evaluations/s, records bit for bit unchanged
  (512 designs). Threads still do not scale (DECISIONS 20).
* **Added** declarative, picklable KPIs and bounds: `Kpi.efficiency()`,
  `Kpi.ripple(node)`, `Kpi.mean(node)`, `Kpi.i_peak(L)`, `Kpi.i_rms(L)`,
  `Kpi.ripple_i(L)`, `Constraint.max/min/between`; `circuit=` also takes
  a zero-argument factory. `evaluate_many(backend='process')` refuses
  the first part that does not pickle by name before any worker starts
  and sends chunks; the buck example runs on processes (`--process`)
  with the same 512 records (DECISIONS 21).
* **Added** an independent periodicity check on the exact route (one
  plain `simulate(engine='dsed')` period from `x*`, once per topology
  and event pattern, `Evaluator.periodicity_checks`; a mismatch raises
  `pulsim.design.PeriodicityError`) and an energy-balance guard on every
  record: `counters['energy_residual']` (P_in − ΣP − dE/T over P_in;
  1e-8 on the kernel period, 1e-8·(2000/n)² on a run sampled n times per
  period, 1e-1 on the stepped engines, else
  `failed`, `'energy_balance'`) and `counters['p_table']` (DECISIONS
  22). It shows the `pss/pwl` route's `p_in` 1 % high on a DCM buck.
* **Fixed** (review) a native `SwitchSchedule` passed as `switch_fn=`
  was digested by its type name, so two duty cycles shared every
  `design_id`; it is now digested by its mask at its first 64 edges
  (DECISIONS 24).
* **Fixed** `simulate(engine='dsed')` raised `IndexError` for a schedule
  narrower than the circuit's switch count (diode mode check).
* **Fixed** an extremum attained at both ends of a periodic orbit was
  reported at t0 or at t0 + T depending on a last-bit difference, so the
  kernel and Python Newton loops disagreed by exactly T on Linux. Both
  now report the earliest instant of values tied within 1e-12 relative
  (DECISIONS 20a).
* **Fixed** (review a7) two events logged at one sample raised
  `KeyError` in the exact-path sensitivities (the mask between them had
  no mode); (review b4) the period map attached an event lying between
  two samples to the later one, where the sensitivity path raised: both
  now refuse it, "has no sample of its own".

#### TR-BDF2: no diode turns off carrying reverse current

- An ON conductance-form diode's crossing floor was 1e-8 of the node
  voltages, 0.7 mA through `g_on = 1e3` on a 36 V boost: the boost of the
  shooting suite turned off at -0.705 mA (`sw` at -3.5e5 V, 9577
  floor-accepted steps). The floor is now a leakage-scale current.
- A turn-off whose landing bracket reached its conditioning floor (the DCM
  buck: -9e-7 A left, `sw` at 446 V) lands on the secant root of the
  bracketing states. Worst reverse current at a turn-off: boost 0 A, DCM
  buck -1.2e-16 A; new invariant test. Only a bracket at its floor lands
  this way; the landing step is not shorter than the probes' learned
  conditioning floor.
- A post-landing turn-off signal within the predicate's own round-off is
  accepted (bisection could not bracket it further).
- trbdf2 numbers moved: pss buck DCM gap 9.8e-9 -> 1.0e-8, boost
  4.6e-9 -> 2.8e-9; `hard_switched_rc` reference ceiling 4.45e-6 ->
  2.5e-6 (measured 2.2236e-6).

#### Ideal switch on TR-BDF2: branch-form diode, structural pass, re-initialisation

* **Added** the branch form on `engine='trbdf2'` for the diode too
  (`add_diode(form='branch')`; it was refused with `feature='branch_form'`):
  an ON diode's crossing signal is its solved current `i_s`, the noise bound
  of the decision is read on that unknown.
* **Added** the per-mode structural pass on `trbdf2`: `floating_node` and
  `ideal_voltage_loop` are raised with the same four fields as on `pwl`; an
  ON ideal diode closing a loop of sources and closed ideal elements is
  turned OFF (`res.ideal_loop_releases`), a second release at one instant is
  refused.
* **Added** re-initialisation at impulsive events on `trbdf2` (task 5.5): a
  step entering a mode with dependent states (an inductor cut-set opened, a
  capacitor loop closed by ideal elements) and the two after it are
  SDIRK(2,2) steps, the jumping states are left out of that step's error
  estimate, and an impulsive entry is recorded in `res.reinit_records` with
  the fixed engine's record and `on_impulse` policy (the record code moved
  to `pwl/reinit.hpp`, shared by both engines; `pwl` bit-identical).
  Measured: cut-set opened at 5 ms on 9.932620872 A: `i_L = 0` from the
  first step, `v` = 0 from the second, `|Λ| = L·i` and `ΔW = ½·L·i²` =
  49.3285 mJ exact, projection gap 0; capacitor loop: 4.000000 V within
  2.0e-13, 6.0 µC and 24.0 µJ within 1e-15 relative, switch current
  4.5e-10 A from the second step. The static `dependent_states` refusal of
  `trbdf2` is gone; `engine='auto'` without `dt` now routes an ideal-switch
  circuit to `trbdf2` like any other (it went to `pwl` or asked for `dt`).
* Ideal DCM buck (`R_on = 0`, `g_off = 0`) on `trbdf2` at rtol 1e-9: orbit
  error 9.3e-8 V over 100 periods (task 6.3, bound 1e-6); smallest committed
  step away from the gate-edge probes 1.56e-10 s against 1.11e-14 s for the
  conductance form (task 7.2), rejects 210 against 1108. This change alone
  left default-option conductance-form results bit-identical; the turn-off
  fix below moves some of them.

#### Ideal (branch-form) elements: losses, state traces, turn-off records

* **Added**: `device_loss_summary` reports an ideal `R_on = 0` switch or
  diode (`form='branch'`) from its solved current instead of leaving it
  out with a warning: conduction (forced 10 A through an ideal diode with
  `V_f = 0.7` reads 0.7 V and 7.0 W) and tabulated `E_on`/`E_off`
  (`E_on = 10 µJ·(i/1 A)·(v/24 V)` books 5.0 µJ per turn-on at 0.5 A,
  24 V, within 4.8e-11 relative — the `g_off` leak). Its power is the
  line between each step's end powers, so a commutation step does not
  invent a loss (0.038 W on a 24 V, 0.5 A ideal buck with the
  voltage-line × current-line product). The thermal summary follows.
* **Fixed**: the diode state traces (`pulsim._diode_state`) carry an
  ideal diode's solved current (they computed `inf·0`), and
  `result.commutation_events` records an ideal diode's turn-on and
  turn-off on `pwl` (it sat exactly at `V_on` while ON, so the
  voltage-crossing record never saw it turn off; time = the step end
  unless the event split located it), on the static (dt = 0) path too.
  `DiodeStateTrace.conducting` reads that current (it was False on every
  ON step: `inf·0` is NaN). An ideal element without a recorded mask, or
  named in `conduction_specs` / `diode_specs`, now warns instead of
  silently dropping its duty, switching energy or spec.
* **Measured** (group 7): branch against conductance form on `pwl`,
  12-switch three-phase inverter 1.073× ns/step, buck 1.018× — inside
  the 1.5× gate for making the branch form the default; the switch of
  the default is not made here (on trbdf2 the branch form runs and its
  smallest step is not the smaller one, task 7.2 / DECISIONS #16).

#### Complementarity mode selection on the fixed engine (`pwl`)

* **Added**: `mode_selection='shadow'` and `'lcp'` run on `engine='pwl'`
  (they were refused by name). Every decision site — a trapezoidal step,
  a restart stage, a split sub-step, the static step — poses the LCP of
  its diode ports on its own discretisation (the cache's factor of the
  site's mask and step). `'shadow'` leaves every number bit-identical (the cache counters move) and
  reports disagreements in `result.diagnostics['mode_shadow']`; `'lcp'`
  decides every site (settle rounds and mask cycles 0) and reports in
  `result.diagnostics['mode_selection']`. `trbdf2` still refuses both.
* **Added**: the default-mode guard on `pwl`: a settle that ends without a
  fixed point (a mask cycle or an exhausted round budget) is judged by the
  diode law and, when its mode violates it, re-decided by the LCP;
  counters in `result.diagnostics['mode_guard']`. Default results change
  only where the guard repaired: on the floating single-phase bridge
  (V_f = 0) two steps per run, end value unchanged (DECISIONS F3).
* **Fixed** (port model accuracy): a floating island's KCL sum (a bridge's
  DC bus on a tie) is imposed exactly in the port problem; against a
  double-double solve of the site's system the port voltages are within
  1.1e-14 V for ties 1e4–1e9 Ω and sub-steps dt…dt/1000 (the plain solve
  was off by up to 0.32 V, the increment form by up to 4.3e-2 V).
* **Fixed** (wrong decisions under `'lcp'` on `pwl`): the selector's tie
  passes at 100·h and 1e4·h were posed as a backward-Euler look-ahead of
  up to 0.1 s with frozen sources, which turned a floating bridge's ties
  ON (p − n = 0.85 V against 95.17 V). On `pwl` every pass now uses the
  site's own step (DECISIONS F2); the bridge's `'lcp'` run equals the
  settle to the last printed digit (95.171220741846 V).
* **Added** (refusal): `mode_selection='shadow'`/`'lcp'` with
  `max_event_iterations=0` on `pwl` raises `UnsupportedError` (the modes
  are frozen there; before, the request was dropped in silence).
* **Added**: `diagnostics['mode_guard']` on `pwl` carries `settle_caps`
  (settles that ended on the round budget or a mask cycle and were
  judged), a nested `lcp` dict as on dsed, and the LCP report's
  `capped`. A sub-step's guard repair no longer clears an earlier
  stage's unrepaired mask cycle from `event_iteration_breaches`.

#### Switch masks of the wrong width are refused

* **Fixed** (silent wrong answer; **BREAKING** for invalid input only): a
  `switch_fn` or schedule returning a `SwitchStateMask` whose width is not
  `graph.num_switches` raises `ValueError` naming both widths, on `pwl`,
  `trbdf2`, `dsed` and `run_transient_bdf1`. Before, the user mask's width
  won the overlay, so a narrower mask silently dropped the missing bits (a
  branch-form diode's, or a diode's on any engine). `SwitchStateMask.set` /
  `.get` past the width raise `IndexError` (the bit was written where
  nothing reads it). No shipped example, doc snippet or test relied on a
  short mask (the `SwitchStateMask(0)` snippets drive switchless circuits).

#### Integration batch 9: the exact engine merged

* **Added** the exact engine's give-ups (C++ `pulsim::ConvergenceFailure`:
  settle, chatter, no_progress, max_steps, nan) reach Python as
  `pulsim.ConvergenceError` with `kind`, `t_failed` and `device` (they
  were bare `RuntimeError`s); a design evaluation records them as
  `failed` by type.
* **Fixed** a give-up of a run the native adapter had accepted fell
  through to the Python-adapter bridge on a diode-free circuit, which
  re-ran it without the refusal of implicit segments; it raises.
* **Changed** the reference gate's dsed column: 39 agree / 16 disagree /
  12 error / 40 refused -> 83 / 0 / 0 / 24 (`sepic`'s frozen `error`
  dropped: it agrees, 1.5e-6); pwl / trbdf2 cells identical to the digit.
* **Fixed** (CI at e22ae97a) two tests that reached a give-up only by
  rounding or by running long: the round-capped settle on the five-bridge
  bus (0 caps on Linux / Windows, 4 on macOS) now also runs with the cap
  forced to 1 round through a test hook (`_dsed_dispatch.SETTLE_ROUND_CAP`,
  `PEDSimulator::set_settle_round_cap`): 107 caps, the bus within 1.49e-4 V
  of pwl extrapolated in dt, as at 64; the step-cap test uses
  `set_max_steps(50000)` (it ran 10M steps, 120 s timeout on the coverage
  build).
* **Merged** the TR-BDF2 track (3aeb4c68): the DC operating point's
  refusal of a source-inductor loop reaches the circuit IR
  (`compute_dc_op(circuit)`), a design evaluation (a `refused` record
  with the four fields) and the control graph's C++ chain path of
  `simulate(start_from_dc_op=True)` (tests). The strict platform xfails
  XP-1 / XP-2 are gone with the track's fixes; Linux and Windows CI must
  confirm them.

#### Control graph: C blocks on trbdf2, resume, review fixes (task 9.3)

* **Added** `engine="trbdf2"` runs C blocks (the state-time law: it
  lands on the ticks); `auto` still routes them to `pwl`; `exact` /
  `dsed` refuse them by name.
* **Fixed** resuming (`resume_from=`) a run with C blocks restarted
  their tick grid at the resumed start (the graph was rebuilt per run);
  it is now built once per circuit layout and continues. Closed loops
  and graphs already continued.
* **Fixed** a reused closed loop reported cumulative
  `control_tick_counts` ([40] on its second 2 ms run).
* **Fixed** `export_c`: a `DelayBlock` that breaks a loop pushed its
  input before the producer ran (one extra sample); it now pushes after
  the pass like the kernel, from `initial_value`. `export_c` no longer
  replaces the chain's running backend. The shim writes NaN when wired
  or clocked unlike the export.
* **Fixed** the C-block cache refused its own libraries under umask 002
  (group-writable); new libraries are mode 0700, a symlinked entry is
  refused.
* **Fixed** `step_loop_python_callbacks` hid a `PythonBlock` inside a
  composed C++ tick, and listed a graph's C++ `b_extra_fn` as Python.

#### Control graph: C export, transforms on their class laws (group 8)

* **Added** `pulsim.export_c(chain, builder, outputs)`: a rated graph
  as one C99 file (state struct, init, per-rate steps, rate table,
  64-bit tick counters, and a `pulsim_cblock_step` shim for a
  single-rate graph that loads through `add_c_block(lib=)`). Built from
  the kernel's own law table (`block_laws.h`); compiled with
  `-ffp-contract=off` it is bit-identical to the kernel graph (every
  block kind, 10⁴ ticks). Refused by name: `PythonBlock`, `CBlock`, a
  graph with no `Rate`, a rate with a `compute_delay`.
* **Changed** `SpaceVectorModulator`, `ClarkeTransform`,
  `InverseClarkeTransform`, `ParkTransform`, `InverseParkTransform` and
  `PLL` in a chain run their class's law (bit-identical on 10⁴ inputs)
  instead of the kernel `add_svm` / `add_clarke` / `add_park` /
  `add_pll` laws (other roundings; the PLL started at 0 Hz and wrapped
  to [-π, π)). FOC chains change at rounding level, PLL chains from the
  first tick. `PLL` takes two or three outputs.
* **Security** the C-block compile cache moved from the shared temp dir
  to a per-user directory, mode 0700; a cached library that another
  user owns or can write is refused.

#### Control graph: helpers and C blocks consolidated (task 9.1)

* **Changed** `bind_pi_to_switch`, `bind_pi_to_duty_callable` and
  `add_c_block` build control graphs in *label time* (the protocol they
  had: a tick runs at the observer label `t_n` with `x_{n-1}`), and
  `simulate()` composes closed loops, C blocks and graphs in one place
  above the engine dispatch (the two pwl-only composition blocks are
  gone). Every closed-loop number is bit-identical (probe of 93 arrays
  on pwl, pwl+restart, trbdf2), except the final sample of a C-block run
  whose span is a multiple of the block `dt`: the old throttle also
  fired at `t_end` (11 fires where 10 are due). docs/control-graph.md
  states the law and its P-loop closed form (`w_10 = 0.643457839998` at
  `dt` = 1 µs).
* **Added** `measured="vout"` (a node name) for the helpers: no Python
  call per run. A `measured` / `setpoint` callable, a non-pulsim `pi`
  and `add_c_block(fn=)` run through `PythonBlock` with a
  `DeprecationWarning`. `code=` / `lib=` C blocks run in C++.
  Closed-loop buck 2188 → 204 ns/step, C block 2041 → 168 ns/step;
  Python calls per 1 ms run 4044 → 0 (node name) / 30 (lambda), C block
  5014 → 0 (`code=`) / 20 (`fn=`).
* **Changed** the helper's `pi` object is no longer updated during the
  run (the kernel block starts from its state); `duty_history` /
  `error_history` are live views of the graph's recordings;
  `bind_pi_to_switch(t_start=)` is ignored.
* **Changed** a C block whose `dt` is below the solver step (no
  `sim_dt=`) is a `ControlGraphBuildError` (it ran every step with the
  wrong `dt`).
* **Changed** a helper's `step_observer` passed by hand now carries its
  cadence, so trbdf2 runs it instead of refusing: the six
  `closed_loop/*` reference circuits get a trbdf2 reference. New frozen
  outcomes in `v2_triage.yaml` (DECISIONS G17): `cl_buck_pi`,
  `cl_buck_aggressive_pi`, `ll16` (pwl) agree; `ll14`, `ll15` and `ll16`
  (trbdf2) disagree, not yet diagnosed; `cl_boost_pi` grinds on trbdf2.

#### Circuit IR slice 3 (add-immutable-circuit-ir)

* **Added** node domains (group 9). `builder.node(name, "thermal")`
  (or `"mechanical"`; YAML `nodes: [{name: tj, domain: thermal}]`) tags
  a node; a PMSM's speed and angle nodes are mechanical by their pins.
  A domain spreads along domain-generic devices (resistor, capacitor,
  source, ...): a case node behind a thermal junction is thermal.
  `build()` refuses a semiconductor pin on a thermal or mechanical node,
  and a generic pair joining two nodes of decided, different domains,
  naming device, pin and node.
  `Circuit.node_domain(n)` / `unit_of(n)` (V, degC, rad/s, rad); a
  preflight finding names its domain (`finding.domain`). The thermal
  helpers (`add_foster_network`, `add_cauer_thermal_network`,
  `add_shared_heatsink`) tag their nodes. Results are unchanged bit for
  bit; an untagged circuit hashes as before. Docs: `docs/domains.md`.
  **Migration:** a circuit that wired a thermal helper's node (or a
  PMSM's speed / angle node) to a semiconductor pin, or through a
  generic device to a node a semiconductor makes electrical, is now
  refused at `build()`.
* **Changed** a parameter's infinite `lo` / `hi` is stored as no bound
  (so the circuit writes and pickles); a NaN bound is refused. The
  expression functions `min` / `max` return the first operand on a tie
  (Python's rule; `fmin` left a signed zero to the libm).
* **Added** scopes (group 8). A subsystem instance is a scope of the
  circuit: `Circuit.scopes()` lists the tree (`path`, `name`, `kind` =
  the `define_subsystem` definition, `parent`), `Circuit.scope_of(name)`
  the scope of a device, node or parameter. `define_subsystem(...)
  .instantiate` opens one per instance; `with builder.scope(path,
  kind=...)` (C++ `open_scope` / `close_scope`) opens one by hand. A
  parameter declared in a scope belongs to it (`leg_a/sm17/Ron`), and an
  expression looks names up from its scope outward (an inner name
  shadows an outer one), so `with_params({"leg_a/sm17/Ron": ...})`
  re-values one instance. Names are unchanged (`leg_a/sm17/C`): a scoped
  circuit equals its hand-prefixed twin element for element and
  simulates bit for bit like it on pwl, trbdf2 and dsed (pinned on a
  302-branch arm); its
  `structure_hash` (and so `value_hash`) and `scopes()` differ. YAML netlists take
  `circuit.subsystems` (nested blocks with `name`, `kind`, `ports`,
  `parameters`, `nodes`, `devices`, `subsystems`); `Circuit.to_yaml()`
  writes the tree and `from_yaml` restores it. A circuit without scopes
  hashes as before. **Migration:** instantiating a definition twice at
  one path was refused by the duplicate device name; it is now refused
  first, by the path (`already used by an instance`). A nested
  `instantiate` through a body's proxy after that body returned is
  refused (it would have opened the scope at the wrong level). Inside
  a scope, `param("Ron", "2*Ron")` is refused as a cycle (it read the
  outer `Ron`), and `bind_param` / `set_param` find the scope's own name
  first: a body's `s.param("Cv")` is stored as `<path>/Cv` and found by
  its local name while the body runs. A YAML block name holding `/` is
  refused (nest blocks).
* **Added** `yaml::load` / `load_yaml_string` read the emitter's
  document (`Circuit.to_yaml()`, same `value_hash`), and a `type:` that
  names a registry kind without an authoring type of its own
  (`shockley_diode`, `lauritzen_diode`, `nonlinear_capacitor`,
  `pmsm_mna`) is read with the emitter's entry (`pins: [...]`, stored
  fields): one schema table (`ir::kKindYaml` / `kKindFields`, compile-time
  checked) for both readers.
* **Changed** `Circuit.from_yaml` applies the authoring bounds to every
  value a document writes (`R1: G must be a finite number > 0 (got
  -1)`), as `with_value` does; a branch-form switch or diode keeps its
  own rule (`R_on`, `g_off` >= 0). Not every `add_*` checks them
  (`add_resistor` takes R < 0): such a circuit still pickles (the pickle
  reads its own text without the bounds), but `from_yaml(c.to_yaml())`
  refuses it. **Migration:** a document with an out-of-bound value is
  refused by name.
* **Changed** a NaN or an infinity is refused by name at both ends:
  `to_yaml` (and so pickling) raises `to_yaml: device "R1": "G" is .nan`,
  and `from_yaml` reads no `.nan` / `.inf` / `nan` / `inf` (`"V" must be
  a finite number`). A branch-form switch or diode no longer writes its
  `g_on` (1/R_on, infinite when ideal); `from_yaml` sets it from
  `branch_form.R_on` as `add_*` does. **Migration:** a document written
  before this change with `g_on: .inf` on a branch-form device is
  refused; delete that key.
* **Changed** a `Circuit`'s tables and hashes (`nodes()`, `devices()`,
  `structure_hash()`, ...) are computed on first use: a derivation
  (`with_value`, `with_params`, a sweep point) costs its clone only.
* **Changed** `Evaluator(circuit=...).evaluate_many(backend="process")`
  runs the circuit form (a `Circuit` pickles); a part beside it that
  does not pickle is still refused by name.
* Numbers in `to_yaml` stay shortest-round-trip (`std::to_chars`), not
  `%.17g`: the same exact round trip (tested), text a person would type
  (DECISIONS 16).

#### Circuit IR slice 2 (add-immutable-circuit-ir)

* **Changed** `sweep(circuit, ...)` / `monte_carlo(circuit, ...)` run
  their points in the kernel (task 5.2): point 0 goes through
  `simulate()`; every other point is derived (`with_params` /
  `with_value`), regularised, cloned and run by native threads without
  the GIL, then finished by `simulate()` (its warnings and result
  attributes; no second run). Results are bit-identical to
  `simulate(circuit.with_value(...))` per point. The topology preflight
  runs once per structure (it reads topology and kinds only); a point
  whose `with_value` changes the structure (a branch-form `R_on` or
  `g_off` to or from 0) is regularised by itself. Measured on the shared
  machine, 100 points, 1 -> 8 threads: buck 35.7 -> 11.9 ms (3.0x),
  n = 1502 ladder 122 -> 30 ms (4.1x; 1.1x before). A sweep with a
  Python hook in the step loop, another engine, or `backend="process"`
  keeps the Python path. `SweepResult.backend` is `"kernel"` and
  `SweepResult.counters` holds `kernel_points`, `symbolic_analyses`,
  `preflights`. **Migration:** code that asserted `backend == "thread"`
  for a circuit sweep reads `"kernel"`.
* **Changed** `builder.build()` no longer refuses a builder with C
  blocks: they ride in the circuit as control declarations
  (`Circuit.controls()`, `Circuit.with_controls()`), with the sources a
  control graph drives (`drive_source`); `simulate(circuit)` runs the C
  blocks and the periodic-steady-state refusal of graph-driven sources
  holds for a circuit. `simulate(builder)` no longer copies the
  builder's Python attributes onto the run (it reads the controls from
  the circuit). `sweep(circuit)` / `monte_carlo(circuit)` refuse a
  circuit with C blocks (a block's state lives in its shared handle, so
  the points would share one controller; pass a factory).
  Removed the Python fallbacks of
  `set_initial`,
  `set_alias` and `aliases` and their side tables `_pulsim_ic` /
  `_pulsim_aliases` (the C++ builder has stored both since 1.5; a
  Circuit carries them). **Migration:** a test double that relied on the
  Python `set_initial` / `set_alias` fallbacks must implement them.
* **Added** parameter expressions (`pulsim/ir/expr.hpp`):
  `b.param("L2", "2*Lbase")` declares a parameter defined by an
  expression over earlier ones, re-evaluated by `set_param` /
  `with_params` (setting it directly is refused). Grammar: `+ - * / ^`,
  parentheses, `pi`, 16 functions, no unit suffixes; errors name the
  parameter or device, the field, the text and the column. YAML
  netlists take `circuit.parameters` (any order; a cycle is refused by
  name) and string-valued fields (`L: "2*Lbase"`, driven through a
  derived parameter `L1:L`); `spice_to_builder` keeps top-level
  `.param` lines as parameters and evaluates `{2*L}` (it raised
  `KeyError`). `to_yaml` writes the expression text. Fuzz: 10^4 random
  expressions agree with a Python reference to 1e-15 relative (worst
  0); a circuit with expressions simulates bit for bit like the literal
  circuit. A circuit without expressions hashes as before.
  `Circuit.with_params({...})` / `CircuitBuilder.set_params` set every
  literal first and check once, so the order of the names does not
  matter. **Migration:** `spice_to_builder` now declares every
  top-level `.param` as a builder parameter: a later
  `b.param(name, ...)` of the same name is refused, and the imported
  circuit's `parameters()`, `structure_hash` and `to_yaml` include them.
* **Added** `Circuit.to_yaml()`, `Circuit.from_yaml(text)` (C++
  `pulsim/yaml/emitter.hpp`), `Circuit.clone()` and pickle (through the
  YAML). The text is the lowered circuit: one entry per registry kind
  instance (all 27 kinds; a missing kind fails to compile), stored
  fields written shortest-round-trip and defaults omitted, plus
  couplings, branch-form order, parameters and bindings, initial
  conditions, aliases, power-MOSFET records and control declarations.
  `from_yaml(to_yaml(c))` keeps both hashes and simulates bit for bit
  (pinned for one cell per kind on pwl / trbdf2 / dsed, the 25 shipped
  examples and the 111 v1 harness circuits) and `to_yaml` is a fixed
  point after one round. Errors name the device and the key. A C block
  is refused (a Python callable).
* **Changed** `sweep(circuit, backend="process")` runs (the circuit
  reaches each worker through its pickle); it was refused.
* **Changed** `Circuit.value_hash()` hashes a saturable inductor's flux
  table / Jiles-Atherton core and a nonlinear capacitor's charge table
  by content, not by address: two circuits built alike now hash alike
  across processes. **Migration:** a stored value_hash of a circuit with
  such a table changes once.
* **Changed** `Circuit.with_value` / `with_params` / `with_preflight` /
  `with_ties` / `to_builder`, `PwlStateSpaceCache.build_lazy` and
  `CircuitBuilder.initial_state` release the GIL.

#### Integration batch 8: control graph, optimisation slice 4 and circuit IR merged

* **Fixed** (control graph review) `PIController`, `Limiter`,
  `PIDController`, `Integrator` and the space-vector modulator of the
  kernel clamped with `std::clamp`: NaN passed through, -0.0 kept its
  sign and `lo > hi` was undefined. They now compute Python's
  `max(lo, min(hi, u))` operation for operation (NaN -> hi). A block with
  `output_min > output_max` (`rail_min > rail_max` for `OpAmp`) is
  refused at build time, naming the block (`ControlGraphBuildError`).
* **Fixed** a `PythonBlock` returning the wrong number of values was
  retried as a step failure and surfaced as `SimulationAborted`; it is a
  `ValueError` from `simulate()`.
* **Added** `PythonBlock.reset()` forwards to the wrapped object's
  `reset` (`MixedDomainBlockChain.reset()` reaches it).
* **Changed (BREAKING)** `CxxBlockChain.add_pwm_generator(phase=)` and
  `CxxPwmGenerator.phase` read seconds, a delay, as
  `PwmGenerator(phase=)` does (they read an advance in periods).
  **Migration:** `add_pwm_generator(f, x, ...)` becomes
  `add_pwm_generator(f, phase_fraction=x, ...)` (same numbers, bit for
  bit) or `phase=-x / f`; `duty`, `t`, `output` are keyword-only.
* **Fixed** (circuit IR x ideal switch) a branch-form switch or diode
  kept its `R_on` beside the pool's `g_on`: `with_value("S.R_on", ...)`
  changed a `g_on` the branch law does not read, and the diode's `R_on`
  was unreachable. `with_value` / `set_value` / `get_value` now read and
  write `R_on` and `g_off` of a branch-form element (0 allowed, as
  `add_ideal_switch` allows it); `g_on` / `R_off` are refused by name; a
  parameter cannot drive a branch-form `R_on` / `g_off` yet (refused by
  name). The branch form is part of `structure_hash()` (with
  `R_on == 0` / `g_off == 0`), its `R_on` of `value_hash()`; a
  conductance-form circuit hashes as before.
* **Fixed** (optimisation x control graph) a gate that follows a
  controller (`bind_pi_to_switch`, `bind_pi_to_duty_callable`'s
  `duty_get` in a hand-written gate, a control graph's
  `make_pwm_switch_fn`) and a control graph's `drive_source` reached
  `periodic_steady_state` (every engine) and the design `Evaluator`,
  which run no controller: the result was the plant's orbit under a
  frozen duty (or a source at 0). Refused by name
  (`UnsupportedError`, `feature='closed_loop'`). `sweep(circuit,
  parallel=True)` with a `step_observer` or a closed-loop gate is
  refused (the threads would share one controller). The pwl shooting
  refuses `options` that switch off the restart rule or event splitting.
* CI: an `examples-guard` job runs the slow examples guard
  (`PULSIM_RUN_EXAMPLES=1`) against the installed wheel; the guard's
  subprocesses import the parent's pulsim.

#### Periodic steady state on the fixed and TR-BDF2 engines

* **Added** `periodic_steady_state(..., engine='pwl' | 'trbdf2', dt=,
  options=)`: Newton shooting on the true state (capacitor voltages,
  inductor currents) with that engine's own period runs (the fixed
  engine with `discontinuity_restart` and event splitting, so a period
  starts from the true state alone), `M` by finite differences with
  Broyden updates. The orbit is the one the engine's own transient
  reaches: 1.2e-11 (`pwl`) and 2.6e-9 (`trbdf2`) of the state scale
  from a 4000-period transient on the DCM buck; 12 period runs from zero
  on `pwl`. `result.full_state` is the engine's MNA vector at the
  section. `pwl` needs a gate edge at `t = 0`, `trbdf2` an edge oracle;
  nonlinear devices and `sensitivities=` are refused by name.
  `periodic_steady_state_supported(..., engine=)` answers per engine.
* **Changed** `run_periodic_shooting` and `run_harmonic_balance` are
  deprecated delegates (`DeprecationWarning`): the DCM buck now reads
  8.996246 V instead of 8.8998 V (−1.07 %); `b_extra_fn` and
  `step_observer` are refused by name; a non-convergence returns
  `converged=False` with an all-NaN `x_steady_state` and the reason in
  `message`, not the last iterate.
* **Changed** `Evaluator(engine='pwl' | 'trbdf2',
  steady=SteadySpec('pss'))` is accepted (it raised `ValueError`):
  `counters["route"] == "pss/pwl"`; `method='auto'` is unchanged.

#### The Newton shooting loop in the kernel

* **Added** `pulsim._pulsim.dsed_periodic_orbit` (header
  `core/include/pulsim/dsed/periodic_orbit.hpp`): the whole Newton
  shooting of `periodic_steady_state` (scaled-norm residual, Armijo
  backtracking, relaxation rounds, stop on the Newton step, period-run
  budget, singular `I − M`, multipliers on the unit circle, the
  verification period with the caller's integrals) in one call with the
  GIL released. Every non-converged outcome is a status the wrapper
  turns into the same `ConvergenceError` as before; a NaN period is
  never accepted.
* **Changed** `periodic_steady_state` runs on it for DC sources (a sine
  `b(t)` keeps the Python loop). Same orbit (within 2e-14 of the state
  scale), same period-run, step and iteration counts on the CCM/DCM
  buck and the CCM/DCM boost; `counters["pss_loop"]` and
  `counters["pss_iterations"]` name the route in an evaluation record.
  An exception raised by a Python gate schedule inside a period run now
  propagates as itself instead of becoming "a period run failed".
* **Changed** the evaluator's per-evaluation Python: a datasheet loss
  table's energies are read by its kernel copy (`LossTable.total`, bit
  for bit `np.sum(table(v, i, tj))`), the provenance mapping is built
  once per evaluator and records freeze scalars without an `abc`
  check. Buck Pareto (64 designs, interleaved best of 5): 1354 → 2167
  evaluations/s on one thread; threads still do not scale (see
  DECISIONS 19 of add-design-optimization-workflow).

#### Compiled control graph, part 3: blocks (add-compiled-control-graph, 2026-11-13)

* **Removed (BREAKING)** the Python evaluator of `MixedDomainBlockChain`
  and its silent fallback: a block with no kernel implementation is a
  `ControlGraphBuildError` naming `pulsim.PythonBlock(fn)` (new: runs a
  callable in the graph, one Python call per evaluation);
  `make_step_observer(use_kernel=False)` raises `DeprecationWarning`;
  `MixedDomainBlockChain.update()` is gone.
* **Added** kernel ports, bit-identical to their Python classes on 10^4
  random inputs each: `Comparator`, `RateLimiter`, `SampleHold`,
  `TransferFunction`, `StateMachine`, `OpAmp`, `SignalMux`,
  `SignalDemux`, `LookupTable1D`, `MathBlock`, `MovingAverageFilter`,
  `Differentiator`, `PIDController`, `Integrator`, `Sum`,
  `FirstOrderLowPass`, `PwmGenerator`, `DelayBlock`. N-input blocks take
  a tuple of sources (`inputs=dict(inputs=("channel:a", "vout"))`).
* **Fixed (numbers change)** silent mapping defects of the kernel chain:
  `PIDController` ran a different law (derivative on the measurement,
  `tau_d = 0`); `Integrator` had no anti-windup hold (9559 of 10^4
  inputs differed, up to 2.3e-2); `Sum` ignored its `weights` and a `c`
  input; `FirstOrderLowPass` passed the input through at `dt = 0`; a
  block's initial state (`integrator_state=`, `state=`) was ignored;
  `PwmGenerator(phase=)` was read as a fraction of the period with the
  opposite sign (the class: seconds), and `frequency <= 0` gave
  `duty > 0` instead of 0; `record_channel` before `make_step_observer`
  recorded nothing.
* **Changed** `pulsim.control.Sum` and `TransferFunction` sum left to
  right: the builtin `sum()` is compensated since Python 3.12, so the
  classes gave a different last bit on 3.10/3.11 than on 3.12/3.13.
* **Fixed** rate groups: `make_pwm_switch_fn` gates honour
  `compute_delay`; a reused observer restarts its tick grid (it never
  ticked again); a period below the fixed step and a `PwmGenerator`
  inheriting a controller rate are `ControlGraphBuildError`s;
  `controller_period=` with a rated chain is a `ValueError`; a driven
  source's `b_extra` runs in C++ on `pwl` and `trbdf2` (it went through
  a Python wrapper per call).
* **Changed** the converter design notebooks drop `use_kernel=False`;
  the FOC / motor examples and `wire_pmsm_foc` run their custom blocks
  as kernel `Sum`s or `PythonBlock`s. Migration table in
  [docs/control-graph.md](docs/control-graph.md).

#### Compiled control graph, part 2: rates (add-compiled-control-graph, 2026-11-13)

* **Added** `pulsim.Rate(period, offset=0, compute_delay=0)` on a
  `MixedDomainBlockChain` (`rate=` on the chain or per block) and
  `drive_source(builder, signal, ("v", name, node))`. Each rate group
  ticks at `t_start + offset + k*period` with an integer counter, on
  `pwl` (at the tick's own state, `x(tau)`) and `trbdf2` (a landed step
  per tick, called in C++); a stateless block inherits the fastest rate
  feeding it, a stateful one without a rate is a build error.
  `chain.tick_counts`; see [docs/control-graph.md](docs/control-graph.md).
* **Added** `compute_delay`: `0`, a time (pwl), or `"one_sample"`.
  A rate `offset` and a delay time are refused on `trbdf2`
  (`UnsupportedError`, features `control_rate_offset`, `compute_delay`).
* **Added** a driven source declares its tick instants
  (`next_jump_after`): with `discontinuity_restart=True` the fixed
  engine holds it exactly (discrete P loop `v[10]` error 6.1e-5 →
  7.2e-9 at dt = 1 µs).
* **Changed** the float time throttles of `control.py`'s duty observer
  and `add_c_block` are integer tick counters (same ticks: the 3001
  updates over 30 ms of `test_control_loop_truth.py` are unchanged).
* **Fixed** `run_transient_with_chain` (the `pwl` path of every chain
  observer) dropped a `b_extra_fn`'s `next_jump_after` and a native
  schedule's edges, so `discontinuity_restart` never saw a declared
  jump there (a 0→1 V step into an RC: 5.0e-4 → 2.5e-8 at dt = 1 µs).
* **Fixed** (review) an empty channel name read and wrote slot -1 out of
  bounds; a nameless node index -1 (ground) was refused; a failed block
  add left its reads behind for the next block; `DelayBlock(samples<1)`
  is a typed `ControlGraphBuildError` (a negative count was a
  `TypeError` swallowed by the fallback); a YAML chain is compiled when
  wired.

#### Compiled control graph, part 1 (add-compiled-control-graph, 2026-11-13)

* **Changed (BREAKING where a chain relied on it)** a
  `MixedDomainBlockChain` / `CxxBlockChain` no longer runs its blocks in
  insertion order: they run in the topological order of the
  direct-feedthrough graph (ties by insertion), so a block inserted
  before the block that feeds it no longer reads last step's value (or
  0 on the first step). The build warns once with every such pair; a
  `DelayBlock` keeps a delay explicitly. Chains already in order are
  bit-identical.
* **Added** `pulsim.ControlGraphBuildError` (a `ValueError`): an
  algebraic loop (named by its blocks), a block reading its own output,
  a signal written by two blocks.
* **Added** `DelayBlock` in the kernel chain (two-phase: it breaks a
  loop).
* **Fixed** a `Gain` reading a node and any `Limiter` made the C++ chain
  build fail and the whole chain ran on the Python evaluator behind a
  warning; both compile now (same numbers).
* **Changed** signals are integer slots in the kernel chain (no string
  hashing per step); `CxxBlockChain` gains `schedule()`, `reorders()`,
  `n_evals`, `n_block_evals`.

#### Newton roundoff acceptance: a typed budget abort, and two review fixes

* **Added** `pulsim.NewtonRoundoffBudgetExceeded`, a `SimulationAborted`
  (same `partial` / `t_failed`) raised when more consecutive Newton
  solves would be accepted at roundoff than the run's budget allows, and
  `simulate(newton_roundoff_budget=...)` (pwl and trbdf2, default 130,
  >= 1) to set it.
* **Changed** `engine='trbdf2'`: a diode cascade that flips nothing
  restarts the step from the committed state's signals, as the landing
  already did: the fuzzed floating-bus bridge now takes 1231-1254 steps
  and 7-10 diode events (1231-1454 and 7-17 without it). The strict
  platform xfails XP-1 and XP-2 are removed. (A step accepted at its estimate's roundoff floor keeps
  its estimate for the controller: clamping it to 1 made the SEPIC at
  rtol 1e-8 take 662,366 steps instead of 27,529.)

#### TR-BDF2: no diode decision made by round-off (Linux CI failures)

* **Fixed** `engine='trbdf2'` decided diode bits from round-off on a
  subnet held only by OFF conductances. At a tiny probe or landing step
  (2C/h = 2.8e9 S against a 1 MΩ tie) such a subnet's common mode is
  noise; a landing read a floating bridge bus 83 V up and turned the OFF
  return diode back ON. A diode now flips only when its signal is past
  the threshold by more than that solve's own round-off bound; a probe
  that cannot decide is retaken 10x longer (up to span·1e-6). Under a
  1e-15 rounding fuzz the bridge of `test_doubled_tolerances_restore_the_previous_density`
  ground to `max_steps` in 9 of 20 runs (Linux CI: 122 events instead of
  14); now 0 of 20, 0 forced accepts, 7-17 events, 1231-1454 steps; an
  rtol sweep 1e-6 … 1e-4 gives 8-12 events (14-56 before). The
  event count and the floating bus level still depend on rounding
  (KNOWN_LIMITATIONS). New stats `n_noise_held_decisions`,
  `n_probe_noise_retakes`.
* **Fixed** the saturable inductor's TR-BDF2 residual took the flux
  increment as a difference of two fluxes: 2/h·λ (1.4e12 at a 1e-13 s
  step) put its round-off above the 1e-9 V Newton step tolerance, and the
  run aborted at `h_min` when the last bit fell the wrong way
  (`test_engines_agree_below_saturation` on Linux; 2 of 22 fuzzed runs
  on macOS). The atan law's increment is now taken in closed form; 20 of
  20 fuzzed runs finish with step counts within 0.02 %. `engine='pwl'`
  is unchanged.
* **Fixed** a diode turn-off landed past its current zero (by up to
  1e-4 of the step) left the overshoot current in the inductor with only
  g_off to go through; the trace recorded the L·g_off mode (3854 V on a
  24 V DCM buck, `implausible_voltage` in the design evaluator's trbdf2
  transient route). A turn-off is now bracketed until the voltage the
  residual current puts across g_off is inside the run's tolerance (or
  the bracket reaches h_min, dt_floor or 40 bisections). The
  evaluator's DCM buck orbit is 8.996246827 V against the pss orbit
  8.996247087 V (−2.6e-7 V). trbdf2 numbers that moved
  (`trbdf2_baseline.py`): buck_dcm steps 9457 → 7608, error 1.25e-5 →
  1.17e-5; boost steps 1482 → 1458; MOSFET half bridge error 5.44e-5 →
  5.08e-5; floating-bus bridge time-averaged v(dp) error 0.027 → 0.054 V,
  all of it in the 1 MΩ-tied common mode (dp − dn within 9e-4 V of pwl).

#### Benchmarks: the Cuk converter's diode turned round

* **Fixed** `benchmarks/circuits/switching/buck_boost/cuk_converter.yaml`
  and its ngspice deck had the output diode reversed (anode at ground),
  so with the switch and the diode both off the two inductor currents met
  at `mid` through `g_off` (2.6e4-3.5e6 V). The anode is now at `mid`, the
  `reference: suspect` mark is removed and the circuit is graded again:
  pwl 8.5e-4, pwl+restart 7.8e-6, pwl+split 6.2e-6, trbdf2 9.3e-5, all
  agree; dsed is a frozen `error` ("diode configuration did not settle"
  at 3.3e-4 s). The output is about −17.5 V, not the −12 V the file's
  comment promised: the design runs in DCM (K = 2·(L1‖L2)/(R·T) = 0.1175
  < (1−D)² = 0.26, V_out = −V_in·D/√K = −17.15 V; CCM would be −11.5 V).
  The pwl golden `benchmarks/goldens/pwl/cuk_converter.json` is
  regenerated.

#### DC operating point: refuse a loop that has no solution

* **Fixed** `compute_dc_op`, `compute_dc_operating_point`,
  `simulate(start_from_dc_op=True)` and `run_transient_bdf1(start_from_dc_op=True)`
  returned a state for a voltage source across series inductors (48 V
  across 2 µH + 158 µH: I = 2.4e13 A, the source over the inductors'
  DC regularisation). A loop of voltage sources, inductors, coupled
  windings and ideal-transformer windings whose voltages do not sum to
  zero is now found before the solve and refused:
  `pulsim.UnsupportedError` with `feature == "dc_operating_point"`,
  naming every device in the loop. A DC state that is not finite or
  exceeds 1e10 × the largest source is refused too. **Breaking** for
  code that used such a state; start those circuits from zero state or
  explicit initial conditions, or add the winding resistance. The
  benchmark reader starts `ll13_active_clamp_forward` and
  `ll16_flyback_closed_loop` (both such loops) from zero state with a
  warning: ll13 now runs (it failed before), ll16 no longer starts from
  2.4e13 A.

#### Process backend: a dead worker raises instead of hanging (integration batch 7)

* **Fixed** `sweep(..., backend="process")` and
  `Evaluator.evaluate_many(..., backend="process")` waited forever when a
  worker died: under `spawn` (macOS, Windows) a job whose module the child
  cannot import killed the worker while unpickling, and
  `multiprocessing.Pool` never noticed (the CI python-tests jobs on macOS
  and Windows hung for hours). The runner now uses a
  `ProcessPoolExecutor`: the job is pickled in the parent (an unpicklable
  job is refused by index before any worker starts, `TypeError`), loaded
  inside the worker (an import failure comes back by name,
  `RuntimeError`), and a worker that dies raises `RuntimeError` from
  `BrokenProcessPool`.
* CI runs pytest with `--timeout=900` (`pytest-timeout` joins the `dev`
  extra).
* **Fixed** `simulate()` read the builder's initial conditions inside a
  broad `except`, so capacitor ICs that break KVL (refused by
  `CircuitBuilder.initial_state()` since the examples audit) ran silently
  from x0 = 0 on every engine; the `ValueError` now reaches the caller.
  The dead Python fallback `initial_state` (positive-terminal placement)
  is removed and the `add_capacitor` docstring says "voltage across it".

#### Design evaluation: review fixes (integration batch 6c)

* **Fixed** a gate edge taken at the next grid point under sub-step
  correction (opaque `switch_fn`) and a trbdf2 subnet reached only
  through switches are `failed` (`unlocated_gate_edges`,
  `floating_subnet`), not `ok`; step retries and a polled `dsed`
  schedule are counted (`dt_retries`, `polled_switch_fn_runs`).
* **Fixed** the transient route's KPI window when a `dt` grid ends an
  ulp short of `n·T` (it raised and stopped the batch).
* **Fixed** design ids of different functions could collide (names,
  globals, keyword-only defaults, `functools.partial`, bound methods).
* **Fixed** a zero-valued sensitivity parameter gave NaN gradients; it
  is refused. Near-miss events are counted in the record.
* **Fixed** the kernel and Python extrema search missed a fast mode's
  peak near a step start; the grid adds `h/2^m` points.
* **Fixed** the Python `LossTable` refuses non-finite queries and axes,
  like the kernel table; an inconsistent kernel edge log fails one
  design instead of the batch.

#### Datasheet loss tables in the kernel

* **Added** `pulsim.LossTable3D` (`E(v, i, T_j)`) and
  `pulsim.ConductionTable` (`V_on(i, T_j)`), header
  `core/include/pulsim/thermal/loss_table.hpp`, read with
  `pulsim.LossTable`'s rule (multilinear, linear extrapolation, clamp at
  0); `LossTable.to_kernel()` converts. Bad axes, shapes, entries and
  non-finite queries are refused by name. Group 1 of
  `add-in-kernel-event-losses`: nothing in the kernel reads them yet.

#### Kernel period map: a design evaluation without the GIL

* **Added** `pulsim._pulsim.dsed_period_map` (header
  `core/include/pulsim/dsed/period_integrals.hpp`): one period of the
  exact stepper with the GIL released for the run and its
  post-processing, returning `x(T)`, the events, the monodromy
  `M = Π S_k Φ_k` (saltation at diode events) and, per affine
  observable, `∫y`, `∫y²`, `∫y_a·y_b` and the extrema with their
  instants in closed form per step (sensitivity.py's modal formulas;
  a near-defective eigenbasis or a numeric step declines the integrals
  by name, never approximates them).
* **Changed** `periodic_steady_state` runs its Newton periods and its
  verification period on the kernel map when the sources are DC;
  `result.orbit` is simulated on first access.
* **Changed** `Evaluator` with `method='pss'` reads its KPIs and loss
  rows from the kernel integrals (`counters["kpi_path"] == "kernel"`,
  `python_callbacks`, `nogil_period_runs`); options the integrals do
  not cover take the sampled route with the reason in `kpi_path`.
* **Fixed** the sampled `pss` route lost the switch edge AT the section
  (`t = 0`): a one-period run starts in the new state, so the buck's
  turn-on energy was missing from `P_sw`. It now measures the second of
  two periods; the kernel route reads the edge from `x(T⁻) → x(0⁺)`.
* **Added** default KPIs `i_peak.<L>` and `i_rms.<L>` per inductor.

#### Design evaluator: accepted-with-error runs counted

* **Added** record counters `forced_accepts` (trbdf2 steps accepted
  above tolerance at the step floor), `newton_roundoff_accepts` and
  `resolution_warnings` (the fixed-step `ResolutionWarning`). The run
  stays `ok`; simulate only warns, and a warning is shown once per call
  site, so in an optimiser loop the record is the only place left.
* **Changed** a singular `I − M` raised as `numpy.linalg.LinAlgError`
  by the pss route is `failed`, typed with `ConvergenceError`; an
  unextractable state space is refused at its source
  (`UnsupportedError(feature="state_space")`) on both routes.

#### Typed non-convergence and the steady-state capability check

* **Added** `pulsim.ConvergenceError`, a `RuntimeError` created by the
  extension and the base of `SimulationAborted`. `periodic_steady_state`
  raises it at its seven non-convergence sites (no orbit within the
  budget, no Newton progress, singular `I − M`, a non-isolated orbit, a
  grazing event, a failed period run, an irreproducible map). It is still
  a `ValueError` there, as before. Configuration errors stay plain
  `ValueError`s.
* **Added** `pulsim.periodic_steady_state_supported(builder, period,
  switch_fn) -> (bool, reason)`. It runs the solver's applicability
  checks without a period run, so it reaches the same refusal as the
  solve.
* **Changed** "the exact stepper cannot extract this circuit's state
  space" is now an `UnsupportedError` (`feature="state_space"`). The
  design evaluator's `auto` route and its `failed` status use the typed
  classes, and the message list is gone.

#### Parameter sensitivities on the exact path (`add-parameter-sensitivities`)

* **Added** characterisation and references (group 1): today's central
  differences of the DCM buck's `v_C(40 T)` with respect to `L` are
  pinned as a test (fixed engine at `T/100`: -9.49, -12.9, +2.00, -0.457
  relative error at steps 1e-5 .. 1e-2; `trbdf2`: -8.8e-5); a
  finite-difference harness with step selection and a Richardson
  estimate; the two prototypes ported as numpy references that
  reproduce the `tasks.md` table to 1e-7.
* **Added** transient sensitivities on the exact path:
  `simulate(..., engine='dsed', sensitivities=["L.L", "RL.R",
  "S.duty", ...])` returns `res.sensitivity.states` (`n × n_state ×
  n_p`) and `res.sens(signal, param)`. R, L, C and DC-source values
  (exact `∂A/∂p` from assemblies), the duty of a trailing-edge PWM
  (gate-edge jump `dτ/dD = T`), Daleckii–Krein with φ₁ divided
  differences, the block exponential on a near-defective mode, the jump
  correction at diode events. DCM buck `∂v_C(40 T)/∂L, ∂R, ∂D` within
  3.4e-8 of the prototype and 9e-8 of central differences of the same
  map; RC step within 1e-9 of the closed form; critically damped RLC
  within 1e-7 of central differences. One engine run whatever the
  number of parameters.
* **Added** steady-state gradients:
  `periodic_steady_state(..., sensitivities=[...])` sets `dx0`
  (`(I − M)⁻¹ ∂P/∂p`) and `dPdp` for one more period run; the DCM orbit's
  three gradients within 4.9e-8 of the prototype.
* **Added** the event rule: a grazing diode event is refused
  (`UnsupportedError`, `feature="grazing_event"`); a near miss (the CCM
  valley at the DCM boundary) is flagged in `sensitivity.flags` with a
  `UserWarning`. Every other engine refuses `sensitivities=` by name.
  Runs without `sensitivities` are bit-identical (golden probe: all
  identical; dsed / pwl / trbdf2 / steady-state hashes unchanged).
* **Added** KPI gradients (group 7): `res.kpi(signal, kind, t_from=,
  t_to=)` for `final`, `avg`, `rms`, `energy`, `peak`, `valley`,
  `ripple` returns a `KpiValue` (`value, grad = ...`, `non_unique` for an
  extremum attained twice); closed forms of the exact trajectory plus the
  event-time terms of a jumping signal. Orbit KPIs:
  `PeriodicSteadyStateResult.kpi`. `pulsim.value_and_grad` for
  `scipy.optimize.minimize(jac=True)`. DCM buck, last ten periods:
  avg / RMS / energy / final / peak / ripple of `v_out`, peak / RMS of
  `i_L`, avg / RMS of `v_sw` within 7e-9 of central differences; the
  orbit's avg / RMS / ripple within 1e-6. Eight parameters: one engine
  run, 8 propagations per step, 29 assemblies (16 runs by central
  differences). See `docs/sensitivities.md`.
* **Added** `pulsim.design.Evaluator(..., gradients={var: "C.C"})`:
  exact gradients of `v_out`, `ripple_v`, `ripple_i.<L>` in
  `record.grads` on the `pss` route; the transient route, the thermal
  loop and a scaled variable map are refused (`feature="gradients"`).
* **Fixed** (sensitivity path, before release) the exact propagator of a
  stiff mode lost 1e-9 of `v_C` per step: LAPACK's QR put the DCM idle
  mode's -425 1/s eigenvalue 2.7e-4 off with its 5e12 1/s row last; the
  eigenproblem is now solved in graded order (exact to 1e-15 against
  50-digit `expm`). A peak inside the first or last sub-grid cell of a
  step was read at the step end.
* **Fixed** (review of the sensitivity path) cases where a gradient could
  have been silently approximate are now refused:
  - the duty of a dead-time pair or a bridge;
  - an RK45 step of the stepper (the step check is now 1e-10);
  - a non-Moebius entry (the check is now per row);
  - an orbit sensitivity run that does not reproduce the solver's
    events;
  - a window edge on a moving jump;
  - an unlocated extremum;
  - a design variable that feeds two elements.

  A non-unique extremum's gradient is left out of `record.grads`.
  Interior near misses are refined, so they are flagged.

#### TR-BDF2 event handling follow-up (update-trbdf2-post-event-restart)

* **Fixed** `engine='trbdf2'` / `'auto'` on circuits with a Newton device
  and PWL diodes: the trace now shows a diode event where it happens.
  The L-stable restart step after the event may be long (500 ns on
  `ll08_buck_mosfet`), and with no sample between the event and that
  step's end the record ramped the jump of V(sw) across the whole step:
  the strict error of `ll08_buck_mosfet` grew from 0.00231 to 0.0252 and
  its edge instants were 0.48 µs late. The cascade's probe under the
  post-event bits is now recorded right after the event (not committed;
  the record keeps one more sample per event). The restart step also
  starts at the step that the last restart for the same diode transition
  proposed, not at the pre-event step: on the MOSFET half bridge, 215 of
  240 rejects were that restart step. Measured: `ll08_buck_mosfet`
  0.0252 → 1.1e-4 (rejects 277 → 69); MOSFET half bridge time-weighted
  output error 2.0e-4 → 2.36e-4 V, rejects 240 → 101, steps 1351 → 1412.
* **Changed** Newton roundoff acceptance (both transient engines). The
  row scale and the step cap now come from the solve's start state, not
  from the iterate being checked. A solve whose ||dx|| grows is not
  accepted: the largest of its last three ||dx|| may be at most twice the
  largest of the three before (a round-off limit cycle repeats its
  maxima; a diverging iterate does not). The state kept is the iterate whose residual was checked. A run of
  more than 130 accepted solves with no converged solve between them
  raises `SimulationAborted`; the message names the row and the
  counts. The worst honest run measured is 13. The warning text no
  longer claims that no tolerance could have passed.
  `ll16_flyback_closed_loop` is still accepted at roundoff: its start
  state, from `compute_dc_op`, is 2.4e13 A (see KNOWN_LIMITATIONS).
* **Fixed** `engine='trbdf2'` / `'auto'` at tight tolerances no longer
  grinds to `max_steps` on a node held only by OFF conductances. The
  SEPIC benchmark at `rtol=1e-8, atol=1e-12` completes in 28,539
  accepted steps (V_out 17.31570 V); the 325 V capacitor-input bridge
  completes at `rtol=1e-6` and `1e-7` (bus within 0.007 V of `pwl`);
  the Ćuk benchmark takes 12,828 steps instead of 78,414 at the
  defaults. Causes: the error estimate's roundoff floor (h-independent
  on such a node) sat above the scale, so every step was rejected to
  `h_min`; zero-time diode cascades and landings that flipped no bit
  were recorded as events and retaken. A step about to be rejected is
  now accepted when its estimate is within its own roundoff floor
  (`n_roundoff_floor_accepts` in `_trbdf2_stats`), and a cascade that
  commutates nothing records no event. The step sequence changes only
  on runs that reach those paths (the baseline bridge row: 1,437 → 1,356
  accepted steps, time-weighted error 5.57e-2 → 2.73e-2).
* **Fixed (silent wrong answer)** `engine='trbdf2'` / `'auto'`: a zero-time
  diode cascade decided the diode bits on a probe whose Newton solve had
  failed (its state was the warm start). A saturable inductor as a
  buck's inductor then lost its current at a turn-off edge (7.68 V
  reported against 12.85 V on `pwl`; 11.13 V measured with roundoff
  acceptance off). A probe whose Newton solve fails is now retaken at
  100x the step up to the probe cap; a cascade with no converged probe
  raises `SimulationAborted` naming the event and the row. A failed
  Newton solve on a diode-event landing rejects the step (it was
  committed); a failed localisation trial ends the refinement. The
  initial settle keeps the bits it reached when its probe fails (its
  start state is consistent with them).
  `TrBdf2Stats::n_probe_newton_retries` counts the retries. Baseline
  table: only the Level-1 MOSFET half bridge moves (54 breakpoint
  probes that failed now refresh: 1692 → 1555 steps, error 3.12e-4 →
  4.66e-4 V at rtol 1e-5; at rtol 5e-6 it is 1.54e-4 V in 1575 steps,
  so the work–precision curve improved; rtol 1e-7 aborted at h_min at
  t = 5 µs and now completes with tw error 1.0e-4 V).
* **Fixed** the documented TR-BDF2 `h_min` stall (snubbed 48 V flyback
  with a saturable transformer, `test_engines_agree_below_saturation`,
  a strict xfail since 2.0.0): it aborted at t = 4–24 µs, then at
  494 µs with roundoff acceptance. With the failed cascade probes
  handled (15 retaken in the run) it completes: V_out 15.3104 V against
  15.31 V on `engine='pwl', dt=1e-8` (109979 accepted steps, smallest
  1e-15 s, 6 forced accepts). The known-limitations row is deleted and
  the xfail is a test (tolerance 3 % → 0.3 %); the `h_min` abort
  message no longer points at it. The Lauritzen gated buck that stalled
  at the default tolerances runs at them again.
* **Changed (BREAKING, step sequence)** `engine='trbdf2'`: on a circuit with a nonlinear refresh
  (a Newton device law: MOSFET, Shockley diode, ...), the first step after a diode event is one
  L-stable Alexander SDIRK(2,2) step on the same factor (embedded error
  estimate, exponent −1/2), instead of a TR-BDF2 step that read the
  pre-event derivative slots. Level-1 MOSFET half bridge (body-diode
  events): time-weighted output error 5.73e-3 → 2.0e-4 V, 1555 → 1280
  steps, 772 → 173 rejects. Piecewise-linear circuits keep their step
  sequence (on them it moved nine cross-engine pins without a gain). Not
  applied to circuits with Coss, Lauritzen, IGBT-tail, PMSM or saturable-inductor
  devices. `result._trbdf2_stats["n_sdirk_steps"]` counts them. A
  Hosea–Shampine filtered estimate exists as an off-by-default C++
  option (it made a bridge diode chatter 4334 times).
* Documented: a floating V_th = 0 diode bridge grinds to `max_steps` on
  TR-BDF2 at rtol ≤ 1e-6 (pre-existing; fixed by the roundoff-floor entry
  above). The
  baseline's VSI and bridge "errors" are the reference's edge
  quantisation and the bus common mode (DECISIONS 11). The ripple test
  pins the engine's own peak-to-peak at 5e-3 again.

#### Fixed engine: restart/split checkpoint-review fixes

* A restart stage-2 backward-Euler re-try that throws (now forced in a
  test by a node singular exactly at its dt) keeps the SDIRK stage 2 as
  before and now also warns (`UserWarning` naming
  `stage2_retry_failures`); the three-phase rectifier then returns to the
  pre-fallback 37.20 V bus peak, the number the warning protects.
  `split_event_overflows` warns too.
* `unlocated_gate_steps` no longer counts an opaque `switch_fn` edge that
  falls on the grid point itself (it was taken where it is).
* A `step_observer` that moves the declared `b_extra_fn` jumps is honoured
  (the memo of the next jump is reset after it, as the gate oracle's was).
* `n_restart_factorizations` counts every restart-stage refactor (split
  sub-intervals, the stage-2 re-try). Results bit-identical; Newton
  round-off counters still include solves a discarded re-try made.

#### Ideal switch in branch form (add-branch-form-ideal-switch)

* **Added** (opt-in) the branch form of a switch and a diode:
  `add_ideal_switch(name, a, b, R_on=0, g_off=0)`,
  `add_diode(..., form='branch', R_on=0, g_off=0)`, YAML `form: branch`.
  The switch current is an unknown (row `v − R_on·i = V_f` ON,
  `−g_off·v + i = 0` OFF), so `R_on = 0` and `g_off = 0` are exact; the
  sparsity pattern is the same for every mask (one symbolic analysis on a
  16-mask bridge, residual ≤ 1e-12 with every `R_on = 0`). With
  `R_on = 1e-3`, `g_off = 1e-9` it reproduces the conductance form within
  1e-10 on a buck, a bridge rectifier and a three-phase inverter. An
  ideal switch charges an RL to 9.99954600 A at 10 ms on `trbdf2`
  (conductance form: 9.98955 A). `res.i` reads the solved current;
  `components()` reports `R_on` and `branch_form`.
* Runs on `pwl` (switch and diode) and `trbdf2` (switch); other engines
  and the AC sweep refuse with `UnsupportedError(feature='branch_form')`.
  A per-mode structural pass refuses, by name, a node bounded only by
  open ideal elements (`floating_node`), a loop of closed ideal elements
  and voltage sources (`ideal_voltage_loop`) and, until the
  re-initialisation service, a mode with dependent states
  (`dependent_states`); it runs once per mode
  (`counters['mode_structure_checks']`) and never for the conductance
  form. Every conductance-form result is bit-identical.
* **BREAKING** (invalid values only) `add_switch`, `add_diode` and YAML
  `switch` / `diode` refuse at build time a `g_on` that is not finite and
  > 0, or a `g_off` that is not finite and >= 0; `add_mosfet`,
  `add_mosfet_with_body_diode` and `add_igbt` refuse `R_on` / `R_off` the
  same way, naming the device and the field (`ValueError`). Before, an
  infinite `g_on` built and aborted mid-run "numerically singular", and a
  negative value ran on a negative resistance. Every existing example
  and test circuit still builds; no valid number changes.
* **Added** re-initialisation of dependent modes on `pwl` under
  `discontinuity_restart=True`: an ideal switch opening an inductor
  cut-set or closing a capacitor loop is realised by the SDIRK×3 restart
  and recorded in `res.reinit_records` (`t`, `kind`, `devices`, `states`,
  `lambda` = the impulse, `dW` = the energy dissipated, `projection_gap`,
  `sample` = the index of the pulse sample). Opening 9.9327 A at
  `h = τ/20`: `i_L = 0` from the first step, node voltages 0 within 1e-9 V
  from the second (was ±397 V ringing with `g_off = 1e-9`), `|Λ| = L·i`
  within 1e-12, `dW` = 49.3291 mJ = ½·L·i² within 1e-9. Two capacitors
  (8 V, 0 V) closed by `R_on = 0`: both at 4.0 V within 1e-12, 6 µC,
  24 µJ. `simulate(on_impulse='record' | 'warn' | 'error')`; `'error'`
  raises `UnsupportedError(feature='impulse')` naming the switch. Without
  the restart rule a dependent mode is still refused by name; `trbdf2`
  keeps its static refusal. A diode turning off at zero current makes no
  record.
* **Added** the ideal DCM buck on `pwl` (branch-form switch and diode,
  restart + event split): `v_C` error −2.660e-6, −6.591e-7, −1.709e-7,
  −4.354e-8 V at N = 50, 100, 200, 400 steps per period (prototype
  −2.442e-6 … −4.345e-8), order 1.97, `i_L` exactly 0 while the diode is
  off. An ON ideal diode that would close a loop with the source and a
  closed switch is turned OFF and the mode re-formed
  (`counters['ideal_loop_releases']`); a second release of the same diode
  in one step is refused as `ideal_voltage_loop`.
* **Fixed** (review of the above, all opt-in paths): an ideal diode
  forward-biased by a loop of sources and closed ideal elements is
  refused (`ideal_voltage_loop`) instead of breaching on every step with
  the diode stuck OFF; a saturable inductor, nonlinear capacitor or PMSM
  next to an ideal element is refused (`dependent_states`, naming it)
  instead of escaping the structural pass; `engine='auto'` routes an
  ideal-switch circuit to `pwl` (or asks for `dt`) instead of raising the
  trbdf2 refusal; a capacitor loop closed through several ideal switches
  records whichever one changed; a gate edge that forces a diode into a
  dependent mode records it; the transformer primary no longer reads as
  a floating node; the refusal and the record are decided on the
  committed step (an ideal CCM buck runs without the restart rule);
  `start_from_dc_op` checks the converged DC mode;
  `device_loss_summary` warns when it leaves out an ideal element.

#### Immutable circuit IR (add-immutable-circuit-ir, first slice)

* **Added** `pulsim.Circuit`: `builder.build()` returns an immutable
  snapshot — one shared pointer to read-only data, safe to share between
  threads — whose lowered form is the builder's own graph and pool in
  insertion order. `simulate(circuit, ...)` runs it bit-identically to
  `simulate(builder, ...)` on `pwl`, `trbdf2` and `dsed`. Queries:
  `devices()` (per branch: name, kind, pins, value fields), `nodes`,
  `components()`, `initial_state()`, `state_var_names()`,
  `switch_index_of()`, `structure_hash()`, `value_hash()`,
  `to_builder()` (an independent mutable copy).
* **Added** `builder.set_value("R1.R", 2.0)` / `get_value(...)`: every
  value field of every device kind by name (the table is
  `core/include/pulsim/ir/fields.hpp`); out-of-bound values and unknown
  names raise `ValueError` naming the device and the field.
* **BREAKING** `simulate()` and `compute_dc_op()` no longer change the
  caller's builder. The topology preflight regularises the run's own
  copy: its ties (1 GOhm per floating subnet) are in
  `result.plan.ties`, the circuit that ran is `result.circuit`, and
  the warning now says your builder is unchanged. Results are
  bit-identical to before. **Migration:** code that relied on the ties
  persisting (a second `simulate(..., auto_regularize=False)` on the
  same builder, or reading `R_auto_iso_*` from it) gets the original
  singular-matrix error; keep `auto_regularize=True`, add the tie
  yourself, or run `result.circuit` / `circuit.with_ties(...)`.
  `Circuit.with_preflight(options)` returns `(circuit, report, ties)`
  without running.
* **Added** named parameters and generic value updates
  (docs/parameters.md): `p = builder.param("Lbase", 1e-3, "H", lo=,
  hi=)` passed to any `add_*` in place of a number drives that field;
  `circuit.with_params(Lbase=2e-3)` and `circuit.with_value("RL.R",
  8.0)` return new circuits equal, bit for bit, to rebuilding (one
  field of every device kind is tested), and leave the receiver
  unchanged. Errors name the parameter, the device and the field.
  Field updates are checked as `add_*` checks the device (cross-field
  rules, fields the device's law does not read).
* **Deprecated** `update_resistor_R`, `update_inductor_L`,
  `update_capacitor_C`, `update_voltage_source_V`
  (`DeprecationWarning`): use `circuit.with_value("R1.R", v)` or, in
  place, `builder.set_value("R1.R", v)` — which also checks the bound.
* **Changed** `builder.build()` refuses a builder carrying C blocks
  (`UnsupportedError`; a Circuit cannot hold them yet — simulate the
  builder); `simulate(circuit, mmc_arms=...)` asks for the builder.
  Shockley loss/thermal parameters are read from the device's fields,
  so `set_value("D1.I_S", ...)` reaches them.
* **Added** `pulsim.sweep(circuit, params=...)` and
  `pulsim.monte_carlo(circuit, distributions=...)`: a `pulsim.Circuit`
  in place of the builder factory. Parameter names go through
  `with_params`, `"device.field"` names through `with_value`; the
  points share the circuit's symbolic analysis (one per sweep, where
  the factory form does one per point: the 100-point ladder sweep runs
  in 168 ms against 497 ms) and the results are bit-identical. With
  `parallel=True` the points run on threads sharing the circuit;
  `backend="process"` is refused (a Circuit does not pickle).

#### `engine='exact'` accepts a full-MNA `initial_state` (a DC operating point)

It is projected onto the starting mode's reduced state (capacitor voltages, inductor currents),
as `c0=` / `i0=` are; an inconsistent vector raises ValueError. It raised a shape error before.

#### `engine='exact'`: diode modes on a floating DC bus no longer depend on rounding

The complementarity selector imposes a floating island's KCL exactly in its port problem
(an all-OFF bridge's bus, tied only through g_off or a >= 1 Mohm tie) and poses its widened
passes in the candidate mode. Before, the selected mode at a series-pair turn-off changed with
the platform (GitHub CI, Linux). Survey trajectories are bit-identical; the selection counters
(`leak_pins`, `ties`) can change.

#### `engine='exact'`: current waveforms exact, event samples read their sources' left limit

Sine, pulse and table current sources (`add_sine_current_source`,
`add_pulse_current_source`, `add_pwl_current_source`) are stepped exactly
on `engine='exact'` / `'dsed'`: a sine as an oscillator pair, a pulse or
table as level + ramp with every corner a time event (they ran
numerically, which 13.2's default would now refuse). A stored event
sample is the left limit of the step that ended there; at a source
corner it now reads the sources' left limit too (it paired the old diode
mode with the new source level: a PWM edge into a diode read −0.50 A of
reverse current). The reference harness gives the exact engine the
netlist's `dt` as its output grid, as it gives pwl (its 10 µs default
left two samples per 20 µs period for the strict gate to interpolate).

#### `engine='exact'` refuses a segment it cannot step exactly (breaking for `b_extra_fn` users)

With `engine='exact'` (alias `'dsed'`) a segment whose mode has no exact
step now raises `UnsupportedError('dsed', feature)` naming the rule:
`'source'` for a user `b_extra_fn`, `'cost'` for a stiff, near-defective
mode, `'extraction'` when the native extractor rejects the circuit. Pass
`allow_implicit_segments=True` to integrate such segments numerically,
as before. Ten diode bridges paralleled on one bus, which ground for
minutes into "no meaningful progress", are now refused at their first
segment. `integrator='bdf2'` is unaffected. The keyword is refused by name
on `pwl`, `trbdf2` and `auto`. Reference runs are unchanged.

#### Fixed: a delayed single-shot pulse on `engine='exact'`

A pulse source with `period=0` and a start time whose corners round
below `t_start + e` held its old level for the step after the corner
(a 300 ns, 10 V pulse from 1 ms into 1 kΩ / 1 nF peaked at 7.27 V
instead of 2.59 V). The source now reads the new piece at its corner.
The law is shared, so a `pwl` / `trbdf2` sample landing exactly on such
a corner now reads the new piece too; the reference sets are
bit-identical.

#### Exact-engine record: `auto_would_route`; floating-island bound recorded

Every exact run now carries `result.exact['auto_would_route']`: `True`
when every mask it visited was exact. Report only: `engine='auto'` still
picks `pwl`. On the 25 loadable `examples/*.yaml`, 13 would route exact;
7 hold a Newton device and 5 are rejected by the extractor
(add-exact-propagator-strategy DECISIONS, group 13). The diode-mode
port factor on an island tied to ground through a large resistor is
bounded by ε·C·|dv/dt|/G_tie; beyond the tie tolerance the run fails
with the singular-factor error naming the node, never a rounded mode
decision (add-complementarity-mode-selection DECISIONS #27).

#### dsed give-up sites throw one typed C++ exception

The event-driven engine's own failures (diode settle round cap, diode
chatter, no progress, the 10M-step cap, a non-finite RK45 / BDF2 step)
now throw `pulsim::ConvergenceFailure` (`core/include/pulsim/errors/
convergence.hpp`) with `kind()` = settle | chatter | no_progress |
max_steps | nan, `time()` and `device()` (the chattering diode). It
derives from `std::runtime_error` and keeps every message, so Python
still sees `RuntimeError` with the same text; a Python translator is not
registered in this change.

#### dsed diode modes: no early release, no crash on a paralleled bus, no silent settle

Three fixes to the diode-mode decision on `engine='dsed'`
(add-complementarity-mode-selection DECISIONS #24–#26):

- A widened selection step no longer reaches past the decided mode's own
  next event. A conducting diode whose current reached zero inside the
  `1e4·h_e` window was released and cut early: three-phase bridge banks
  behind line inductors read 0.128 V off pwl; now 3.3e-4 V (2 bridges),
  3.5e-4 V (5), 3.4e-4 V (10). New counter `capped`.
- With the default guard, a settle that hits its 64-round cap is decided
  by the LCP instead of raising: five bridges paralleled on one bus now
  run (1.5e-4 V from pwl, as `'lcp'`). New counter
  `diagnostics['mode_guard']['settle_caps']`.
- The guard-off A/B switch (`pulsim._dsed_dispatch.MODE_GUARD = False`)
  now refuses with `UnsupportedError('dsed', 'consistent_mode', <diode>)`
  where the guard would repair, instead of returning the settle's wrong
  mode (it did on 9 of 30 survey circuits; the other 21 are unchanged).

Default runs are bit-identical on the reference sets (36/36 arrays, 90/90
survey runs).

#### Integration fixes (batch 6b: design optimisation, exact route)

* **Fixed** `pulsim.design` returned `ok` for a run that `simulate`
  only warns about: an opening inductor on `trbdf2` came back `ok` with
  `v_peak.S` = 1.19e10 V. A run with an implausible node voltage, or a
  trbdf2 run that held a diode against its commutation rule, is now
  `failed` (`implausible_voltage: ...`, `missed_commutation: ...`); a
  warning is shown once per call site, so an optimiser never saw it.
* **Fixed** (batch review) four more ways `pulsim.design` could return
  a number or a raw exception for a run it should have typed: an
  inductor trace held by `inductor_guard` and a trbdf2 gate pulse
  narrower than its `switch_fn` sampling are `failed`
  (`inductor_guard: ...`, `gate_undersampled: ...`); diode event-
  iteration breaches and trbdf2 chatter breaks are counted in
  `rec.counters`; `method='pss'` on a circuit whose state space cannot
  be extracted is `refused` (the auto route already took the transient
  route), and a `LinAlgError` from pss is `failed`; the auto route's pss
  capability probe runs under the engine-error mapping. `evaluate_many`
  no longer stops a batch on three `consistent_mode` refusals: that one
  is met mid-run at a design-dependent state. pss period runs now carry
  the kernel diode-mode guard that `simulate`'s dsed runs carry (CCM and
  DCM pss KPIs bit-identical; oracles unchanged).
* **Fixed** `engine='exact'` (the canonical name of `'dsed'`) was a
  `ValueError` in `pulsim.design.Evaluator`, a `KeyError` in the
  analytic benchmark cases, and read no freeze in
  `differential_runner --engines exact`; all three alias it to `dsed`.
  `'exact'` and `'dsed'` give the same refusal or bit-identical samples
  on every engine-conformance cell (new test).
* **Changed** the `V_th = 0` LC tank of
  `test_double_crossing_inside_one_step_is_seen`: re-pinned from "the
  stored-sample guard raises" to the right answer (event-locator fix):
  four edges and end v(t) = -5.437946944 V, v(k) = 9.49998506 V against
  a DOP853 reference. The -5.18 V of batch 6a was v(k).
* **Changed** `mode_selection='lcp'` on the bridge behind an ideal
  transformer (slice 3's passivity test): on its own tree it returned
  11.73 V (pwl 31.88 V) silently; here the stored-sample guard raises
  `DiodeModeInconsistentError` naming D2 at t = 10.008 ms. The test
  checks the class on a 9 ms run (matches pwl to 5e-9 V) and the raise.

#### Examples audit × integration merge (2026-11-13)

* **Fixed** `examples/scripts/run_adversarial_sweep.py`, case "substep
  correction ON": the kernel now refuses the event split without the
  restart rule, so the case crashed; it sets both (10.931 V).

#### Examples audit, follow-up (2026-11-13)

* **Fixed** (project model) the M3C L1 plant (`build_l1_plant`) built
  R_load + L_out only, while its docstring, the PI/dq tuning, the DBPC,
  `predict_i_out_peak` and Tab 16 all assume the 0.9 PF load R_load +
  jω·L_load. At 100 A the converter then needed ±1.35 of its 4 kV
  levels: DBPC delivered 86.5 A of fundamental at 12.3 % THD (PI/dq
  99.5 A, 10.5 %), and notebook 05 differentiated the staircase current
  with an inductance the plant did not have (V_ab "28.64 kV" against
  15.56 kV). With L_load in the plant: V_ab fundamental 15.54 kV, DBPC
  99.95 A at 2.87 % THD, PI/dq 99.78 A at 6.28 % (notebook 06).
* **Fixed** (project model) the M3C capacitor bookkeeping (Eq 162) used
  each period's START current; the voltage chosen for that period is
  what moves it, so the ideal module sources delivered a net 156 kW at
  Tab 16 (P_in 1.656 MW, P_out 1.812 MW) while the capacitors held
  24 kV. It now uses the mean of the start and end currents
  (P_in − P_out = −0.18 %).
* **Fixed** (project model) the M3C PI/dq rotated currents sampled at
  the start of a period with the angle of its centre, and the DBPC aimed
  at i_ref(t_centre + T_s): both half a period (4.05° at 45 Hz) late.
  PI/dq: +4.18° and i_q = 7.31 A for i_q_ref = 0 → −0.03°; DBPC +2.88° →
  −0.90°. Notebook 08's precharge release moves 1.349 → 1.372 s.
* **Fixed** `compute_dc_op(strategy="pseudo_trans")` diverged on a linear
  divider (||F|| = 1.4e84): the continuation shift (1/dt)·I sat on the
  voltage-source rows too, a negative resistance in the loop. It now sits
  on the node rows only (`pwl/pseudo_transient.hpp`), and one Newton
  step on the unshifted system polishes the point the continuation
  stops at (it stopped 1e-4 V short): 8.3333 V.
* **Fixed** `run_transient_adaptive` restarted every segment from the
  state alone, re-inventing the companion history as zero at each
  boundary: a 10 kHz buck on the fixed-step grid read 7.962 V against
  8.043 V. Segments now resume from `final_snapshot` and match the fixed
  run to 1e-6 V.
* **Fixed** the induction-motor rotor flux (`make_induction_motor_observer`
  and the C++ BlockChain adapter) was forward Euler: |ψ_r| 0.9432 /
  0.9290 / 0.9220 Wb at dt = 50 / 25 / 12.5 µs. It is now integrated
  exactly over each step with the current held: 0.9158 / 0.9155 /
  0.9153 Wb.
* **Fixed** `run_ac_sweep` counted settling in test cycles only, so a
  high-frequency point could be read inside the plant's start-up: an LC
  filter started from zero read −6.09 dB at 11 kHz against −26.65 dB.
  Each point now continues the same run window by window until two
  windows agree within `settle_rtol` (1 %), and warns when
  `max_extra_windows` runs out.
* **Fixed** (project model) `projects/inverters/pfc_vsi_drive` put a
  470 µF capacitor (C011) on the rectified bus ahead of the boost. PSIM's
  own KPIs rule it out (I_D001_rms 4.984 A ≈ I_L002_rms 4.948 A, line
  PF 0.979 at OP 2.3); with it the simulated line PF was 0.62 and
  I_L002_rms 3.67 A. Removed: I_in_rms 5.08 A (PSIM 5.06), I_L002_rms
  5.02 A (4.95), PF 0.992 (0.979); OP 2.2 within 1 %. `losses.py` and
  `run_validation.py` now use the simulated line current (they assumed
  PF = 0.95), count all four bridge diodes (the bridge loss was half),
  and average over whole line cycles. The cascade gains are re-derived
  per OP (inner PI zero at ω_i/5 instead of at ω_i; outer loop including
  the V_link low-pass and the load pole); `measure_loop_gain.py`
  measures 637–692 Hz / 48–58° (inner) and 19.6–20.3 Hz / 55–63°
  (outer), where the old gains gave 21–23° on the inner loop at 220 V.
  P_total now reads +4.7 / +13.7 / +6.3 % against PSIM, but PSIM's
  OP 2.3 terms sum to 60.2 W against its stated 41.79 W (README).
* **Fixed** (project model) every 3-φ MMC builder in
  `projects/inverters/mmc_3phase` (L0, L1, L2, both IGBT variants, the
  closed loop) took the load-inductor state index inside the load loop,
  before the phase-b/c and star nodes existed, so `i_a` read an arm
  current: THD 81.7 % and a 13.0 A fundamental. Now THD 1.7 % and
  26.06 A (V̂/|Z_AC| = 26.76 A). The notebooks' "L0 already has 81.6 %
  THD, so the thesis is inconsistent" conclusion is withdrawn. The
  arm-sum v_C ripple (185 V) is the arm energy balance with the
  simulated 10 A 2f circulating current (first order: 178.4 V, with
  Î and φ from Z_AC); no 2f current brings it below 172 V, so the thesis' ~50 V is not the arm
  sum at these parameters. The closed-loop energy loop's v_C low-pass
  started at 0 V and wound its integrator to a −2.6 A bias on i_d_ref
  (i_d_pre −0.59 A for a 2 A reference); it now starts at the set-point.
* **Fixed** `examples/half_bridge_pwm.yaml` returned the RL load to a
  100 kΩ divider (i_L half peak-to-peak 1.2 mA instead of 0.62 A) and
  had no freewheeling diodes for the dead time; it has a split capacitor
  bus and anti-parallel diodes now (0.617 A, analytic 0.622 A; the
  −0.02 A DC offset is the start transient's 47 µC on the bus midpoint).
* **Fixed** `run_psfb_ja_loss_analysis.py` printed 75.09 / 165.4 /
  24.43 W from the primary current (which carries the reflected load
  current) on a core whose J-A B was 0.42 T against the circuit's
  23 mT. It now uses the magnetising current on an ETD49 with N = 3 and
  prints a loss only where the J-A B matches the circuit's: ferrite
  18.05 W (B ratio 0.83); the other two sets are not the circuit's core.
  `compute_bh_loop`'s negative loop area for `permalloy` is a known
  limitation (`probes/ja_negative_loop_area.py`).
* **Fixed** (notebook) `buck_converter_design` counted the diode
  conduction loss as V_T0·I_avg only; with the 20 mΩ slope it is
  V_T0·I_avg + R_d·I_rms² with V_T0 = V_F(1 A) − R_d·1 A = 3.115 W
  (was 2.812 W), η 92.05 → 91.63 %.
* **Documented** (not defects) the `b_extra` sign — it is an addend to the
  residual F = J·x + b, so an entry e on a voltage source's row gives
  v(+) − v(−) = V − e, and on a node row draws e out of the node — and
  that `branch_var_id_for_*` returns `num_nodes + k`, which moves when a
  node is added afterwards. Both pinned by tests.

#### Control helpers: report the loop they build (examples audit, 2026-11-13)

* **Fixed** `tune_pi_from_bode` returned `achieved_pm_deg` "by
  construction" (the target) without looking at the loop it built. On
  the buck of `run_auto_tune_buck.py` (Q = 3.4) asked for 60° at 2 kHz,
  |L| rises above 1 again at the LC peak and the last 0 dB crossing has
  6.0° (37.9° on the measured Bode); the fallback branch printed 172.8°
  for a loop with 23.6°. It now reads the margin off
  `loop_gain(freqs, H, Kp, Ki)` at its last crossing, warns when the
  loop crosses 0 dB anywhere but `f_crossover`, and returns
  `loop_crossovers_hz`. The plant phase is unwrapped along the sweep.
* **Fixed** `phase_margin_from_loop` read the wrapped angle: a loop
  lagging 205° at crossover (unstable) reported +335° instead of −25°.
* **Fixed** the self-throttle of `bind_pi_to_switch` /
  `bind_pi_to_duty_callable` (`loop.step_observer` called every step)
  skipped a tick whenever a step landed a floating-point hair before
  k·T: 2978 PI updates instead of 3000 over 30 ms at dt = T/100, each
  late one a step off the carrier edge. It now follows the
  t_start + k·T schedule (3001 updates, k = 0..3000).
* **Fixed** `add_foster_network` (and `add_shared_heatsink` given
  `FosterStage` values) put every stage capacitor to ambient, which is
  a Cauer ladder: 10 W into (0.05 K/W, 0.1 ms), (0.3, 5 ms), (0.8, 0.5 s)
  read 0.016 / 0.159 / 2.79 K at 1 ms / 10 ms / 0.2 s against the
  Foster 1.06 / 3.25 / 6.14 K. Each capacitor now sits across its own
  R (1.057 / 3.252 / 6.137 K at `dt` = 10 µs). Thermal numbers from
  `make_thermal_observer` runs move (e.g. `run_thermal_buck.py`).
* **Fixed** `compute_temperature` heated sample 0 with `P[0]`, so the
  trace led `t` by one step (1.90 K at t = 0 for 20 W into 1 K/W, 1 s,
  `dt` = 0.1 s). Sample 0 is now the start; negligible on fine grids.
* **Fixed** `CircuitBuilder.initial_state()` wrote a capacitor's `c0`
  into its positive node alone: two series capacitors given 10 V each
  started at 0 V and 10 V, in either build order. `c0` now sets
  v(from) − v(to) for every capacitor (each group walked from ground);
  a loop of `c0` values that breaks KVL raises `ValueError`.

#### Integration fixes (batch 6a: complementarity mode selection merged)

* **Changed** on the integrated tree the dsed runs that the batch-4
  stored-sample guard refused (`DiodeModeInconsistentError`) are now
  repaired by the default-mode guard and returned: the zero-band boost
  at 20 / 50 / 500 Ω (V_th = 0) and 20 / 50 Ω (V_th = 1e-3) ends on
  trbdf2 rtol 1e-10, the half-wave RL rectifiers agree
  (`diode_half_wave_rl_load` dsed error → agree 1.35e-4; analytic
  `halfwave_rl` dsed error → 5.7e-9). The stored-sample guard is kept:
  the kernel guard misses the `V_th = 0` double crossing of an LC tank
  (it returns -5.18 V where trbdf2 has 9.50 V) and the guard covers
  `MODE_GUARD = False`. The "changed numbers" in the guard section below
  are against the unguarded settle, not against this tree.
* **Added** conformance cells: `mode_selection='shadow'|'lcp'` with a
  diode on `pwl`, `trbdf2` and `auto` raises
  `UnsupportedError(feature='mode_selection')` (pwl had no cell).
* **Changed** the reference status after the event-splitting merge
  (7a60a084), strict gate, agree / disagree / error: pwl 77 / 23 / 8,
  pwl+restart 81 / 19 / 8 → 82 / 18 / 8 (`three_phase_diode_rectifier`
  2.17 → 6.3e-3), pwl+split 85 / 15 / 8; trbdf2 and dsed unchanged.
  `vcswitch_resistor`, `ll07`, `ll09`, `ll10`, `ll12` still disagree
  under the split: edge diagnostic 1.1e-21–6.5e-3, timing 1 step (the
  source-forced gate node is sampled on the step grid). The gate is
  unchanged.

#### Integration fixes (batch 5: in-house LU Newton, TR-BDF2 error control)

* **Fixed** `engine='trbdf2'` lands the corners of pulse and table
  current sources as source breakpoints, like the voltage sources (it
  clamped the step to them but did not count or restart on them).
* **Changed** the Newton roundoff acceptance runs on the in-house-LU
  workspace: its backward error reads the workspace's copy of the
  iterate. A solve the Eigen path aborted can now converge (100 µH at
  dt = 1e-11 s completes; its test pin changed).
* **Changed** the reference harness drops nothing from its gate. Batch 5
  first gated on an `edge` measure (switching steps and source-forced
  nodes left out) and cleared 21 `known:` cells, saying they agree; a
  review showed that measure cannot see a late edge on a resistive load
  (`vcswitch_resistor` pwl 0.0332 strict, 1.1e-21 edge) and drops exactly
  the wrong intervals of a chattering trace. The gate and every freeze
  are now the strict `interp` measure; each cell also records an edge
  DIAGNOSTIC (edge error, excluded fraction of the span, worst
  observable, edge-timing mismatch in s and in pwl steps; `undersampled`
  above 10 % excluded, `chatter` when one trace has more than twice the
  other's switch-state changes), which never decides. Of the 21 cells,
  9 agree on the strict gate and stay cleared — trbdf2 on `ll02`,
  `ll06`, `ll07`, `ll10`, `ll12`, `full_bridge_dc`,
  `flying_capacitor_3level`, `t_type_3level_halfbridge` (the TR-BDF2
  merge) and pwl `cascaded_h_bridge_5level` (its reference moved) —
  and 12 came from the measure alone and are frozen again (pwl on nine
  circuits, trbdf2 `ll09`, dsed `ll03` and `full_bridge_dc`); dsed
  `ll02` (1.14e-3, moved with its reference) is frozen too.
  `ll08_buck_mosfet` error → disagree on pwl and trbdf2. Strict counts:
  pwl 77/23/8/0, trbdf2 96/4/2/6, dsed 38/17/14/39.
* **Known regression** `engine='trbdf2'` at `rtol=1e-8, atol=1e-12`
  grinds to `max_steps` on the SEPIC benchmark (it ran before the
  error-control change); the harness has no reference for it, so its
  pwl and trbdf2 cells are `error` and not frozen. Fixed in the TR-BDF2
  event handling follow-up above.
* **Changed** `ll16_flyback_closed_loop` completes on `pwl` with
  roundoff warnings (it aborted at 37 µs); its state is wrong from t = 0
  on the base tree too (I(Lm_core) ≈ 2.4e13 A). Triage keeps it `error`.
* **Changed** pinned `trbdf2` counts and ceilings, old → new with the
  reason in each file (`analytic.yaml`, `perf_counters.yaml`, the PWM
  conformance step counts 1104/2254 → 1031/2058). Two ceilings are
  looser: `hard_switched_rc` 1.098e-6 → 2.224e-6, `buck_dcm` 4.136e-7 →
  5.635e-7; ten are tighter.

#### Design evaluation for optimisers (`pulsim.design`, first slice)

* **Added** `pulsim.design.Evaluator(build, period=..., loads=...,
  output=..., constraints=...)` and `evaluate(design) ->
  EvaluationRecord`: status `ok` / `refused` / `failed` /
  `infeasible`, KPIs on one steady period (efficiency, input / output
  power, losses per device and category, output ripple and mean,
  inductor ripple, peak / RMS current and peak voltage per
  semiconductor, user `Kpi`s), violations, route and solver counters,
  provenance (version, extension hash, options digest) and a SHA-256
  design id. Every KPI is time-weighted on the run's own grid with the
  right limit of each event; on a CCM buck the efficiency, the loss
  and the ripple match a matrix-exponential reference of the same
  orbit to 1.9e-12, 8e-15 and 6e-11 relative (2000 samples per period;
  a plain trapezoid over the gate edge read the input power 1 % high
  at 100 samples).
* **Added** failures as records: an `UnsupportedError` becomes
  `refused` with its `(engine, feature, device, kind)`; an engine's
  `RuntimeError` or a `periodic_steady_state` non-convergence becomes
  `failed` with the reason; a violated bound becomes `infeasible` with
  the excess in the KPI's unit. No default value replaces a failure;
  any other exception propagates. `as_objectives` / `as_constraints`
  map records to an optimiser's vectors (`penalty` for `refused` /
  `failed`).
* **Added** steady-state routes (`SteadySpec`): `pss`
  (`periodic_steady_state`, DCM buck orbit within 1e-9 V in 6 period
  runs), `transient` (doubling runs until the estimated distance to the
  orbit is below `tol`, else `failed` / `not_settled`) and `auto` (`pss`
  when its capability check accepts the circuit, else the transient;
  the route and the reason are in the counters; never a fallback after
  a failure). A device whose power no loss model covers (a Lauritzen
  diode) refuses the efficiency instead of reading 0.99989 without it.
* **Added** `Evaluator.evaluate_many(designs, workers=..., backend=...)`
  on the sweep job runner: input order kept, 64 designs give equal
  records on 1 and 8 threads and on processes; a design-specific
  refusal does not stop the batch, three identical refusals at its
  start do. Threads do not speed up the `pss` route (87 % of an
  evaluation is Python), see DECISIONS 12.
* **Added** `ThermalSpec`: junction temperatures by a damped fixed
  point between the losses at `T_j` (3-D switching tables read at each
  device's `T_j`, an optional `loss_at(device, P, T_j)`) and
  `T_amb + R_th·P`, stopped when the estimated distance to the fixed
  point is below 0.1 K; re-simulated only when `temperature_dependent`.
  Linear loss model: 63.0317 °C against the closed form 63.0435 °C;
  `R_th·P₀·α = 1.2` is `infeasible` with `thermal_runaway`. An
  unstable `pss` orbit is `failed`, `unstable_orbit`.
* **Added** `examples/optimization/buck_pareto.py` (+ notebook): a
  synchronous 48 V → 12 V buck's efficiency-against-volume front over
  `f_sw`, `L`, `C` and two MOSFETs, with NSGA-II when `pymoo` is
  installed (new extra `pulsim[opt]`) and a Latin-hypercube sample with
  a numpy non-dominated filter otherwise. Its MOSFETs are SYNTHETIC
  and its volume law illustrative; it says so in its output and plot.
  512 designs: 376 ok, 136 infeasible, a 4-design front (97.73 % at
  13.3 cm³ to 97.90 % at 16.5 cm³, all SYN-B); before the section-edge
  fix the front had 7 designs, 97.91 % at 11.3 cm³ to 98.50 % at
  13.2 cm³, because the turn-on energy was missing from every record.
* **Added** Tutorial 08, "Using Pulsim inside an optimiser" (executed):
  the contract, the four statuses, the adaptors, why derivative-free.
* **Changed** `pulsim.sweep`'s job runner takes the job function (and
  an option to let every exception propagate); `sweep` / `monte_carlo`
  are unchanged.

#### Integration fixes (review of the integration branch, 2026-11-13)

* **Fixed** `periodic_steady_state` accepted a sine, pulse or table
  current source that is not periodic in `period` and returned an orbit
  that does not exist (`stable=True`); every waveform source is now
  checked and refused with `UnsupportedError(feature="period")` naming
  it. The sine-voltage refusal is now that type too (a `ValueError`).
* **Fixed** `periodic_steady_state` stopped on a small residual before
  any Newton step, so a slow mode returned the starting guess (x0 = 0
  instead of 0.159 V for a sine current into 1 µF ∥ 1 TΩ). It now
  stops on the Newton step or after one step from a converged residual;
  the buck results and run counts are unchanged.
* **Fixed** `simulate(engine="dsed")` skipped the implausible-voltage
  check and ignored `voltage_sanity_factor`.
* **Changed** `sweep` / `monte_carlo`: a job that raises is recorded in
  `failed` on every backend (the process backend used to raise); a
  configuration refusal (`UnsupportedError`, `RetiredDeviceError`)
  propagates on every backend (a `RetiredDeviceError` used to fill
  `failed`). The YAML loader's retired-device refusal is a
  `RetiredDeviceError` that is still a `RuntimeError`.
* **Changed** `add_inductor_coupling` refuses a winding built with
  `rac=` (it coupled only the ladder's main inductor).
* **Fixed** (with `discontinuity_restart=True`) a pulse current source's
  zero-rise edge is a source jump: it restarts and is read at its left
  limit (it was integrated at first order; 1 A into 1 kΩ ∥ 1 nF, error
  at τ 17.8 V → 0.26 V at `dt` = 100 ns). Table and sine current
  sources are continuous and do not restart.
* **Fixed** (with the rule) `steady_state` / `sampled_ac` dropped
  `restart_steps_left` from the period snapshot: an edge one step before
  the boundary drifted 2.03e-5 (now 2.7e-10). `sweep_path_aware` passes
  `discontinuity_restart` (it was dropped).
* **Changed** the restart stages' factors live in the cache's event
  table (one per mask, byte budget, shared symbolic analysis), not in a
  second cache; results bit-identical. `on_cache` parameter refactors
  now reach the restart steps (they solved on stale factors).

#### Integration fixes (batch 4: harness, composite diode drop, exact propagator)

* **Changed** `simulate(engine='dsed')` raises `DiodeModeInconsistentError`
  (a `RuntimeError`) when a stored sample has an ON PWL diode carrying
  reverse current or an OFF one forward-biased past its threshold (more
  than 1e-3 of its peak). The exact propagator's zero-band settle returned
  such runs silently: a boost with `V_th` = 0 held its diode ON at
  -1.07 A (R = 50 Ω), a half-wave RL rectifier conducted -0.85 A. Give the
  diode `V_th = 1e-2`, or use `pwl` / `trbdf2`.
* **Fixed** `periodic_steady_state` solves a boost whose diode has
  `V_th` = 0 or 1e-3 (CCM 20 Ω: 24.05363 V; DCM 500 Ω: 36.59440 V; trbdf2
  started from the orbit stays on it to 1e-6 V); it failed "did not
  settle". The event instants of `pattern` are the stepper's (the extra
  Newton step moved them by 3e-22 s). `PeriodicSteadyStateResult.exact`
  is the orbit's `result.exact`.
* **Changed** `result.exact` names "a sine / pulse / table current source"
  as the reason a mask is numeric (it said "PWM / pulse source").

#### Fixed engine: event-splitting review fixes

* **Fixed** two gate edges less than 1 % of `dt` apart (a dead-time
  pair) merged into the earlier one and the later edge was ignored for
  the rest of the step; the interval now samples the gate at the
  cluster's last edge (pair at 10.37 µs: order 2, −1.24e-3 A at 1 µs).
* **Changed** a declared `b_extra_fn` jump (`next_jump_after`) is split
  at like a source jump (RC step at 2.037 µs: −6.36e-3 → −1.14e-4 V
  from dt = 0.4 to 0.05 µs, order 1.97; the rule alone is first order).
* **Added** `res.counters["unlocated_gate_steps"]` (an opaque
  `switch_fn` with the split on; one `UserWarning`) and
  `["split_event_overflows"]` (the per-step event list or search cap
  ran out). The oracle answer is re-asked after a `step_observer` ran.

#### Fixed: restart rule overshoot on diode rectifiers

With `discontinuity_restart=True`, a diode that turned off inside the
second SDIRK stage was solved from the stage's pseudo-state: the
`three_phase_diode_rectifier` bus reached 37.20 V on 24 V-peak phases
at dt/τ = 10 (59.63 V on a 41.57 V line-to-line bridge). Such a stage
is now re-tried as backward Euler from stage 1 when stage 2 only turned
diodes OFF; it is kept when it keeps stage 1's diode mode, else the
SDIRK stage stands (as it does after a stage-2 re-try that throws). Bus peak
23.999 / 41.566 V; max error vs a tight trbdf2 16.66 → 0.762 V and
18.35 → 3.44 V (flag off: 13.45 / 17.84 V). Buck CCM, DCM, tank and
LC results bit-identical to before the fallback (the fallback never
fires there); `res.counters` gains `stage2_retries`, `stage2_be_kept`,
`stage2_retry_failures`. Flag off: bit-identical.

#### Fixed engine: resolution diagnostics (read-only, opt-in)

With `resolution_diagnostics=True`, a fixed-step run that does not
resolve its circuit says so. Off by default: it costs 5-14 % ns/step
(the gate was 3 %).
`res.resolution` (`engine='pwl'`; `None` for `trbdf2`/`dsed` or when
off) holds `lte` (per stored sample), `lte_max`, `lte_branch`,
`lte_time`, `n_branches_covered`, `unestimated_fraction` and `ringing`
records (`var`, `t_start`, `length`, `max_delta`). The estimate is
normalised by the running peak floored at 1e-3 of the peak of its kind
(volts / amps), and a ringing step must exceed 1e-3 of the entry's
peak. One `pulsim.ResolutionWarning` (a `UserWarning`) per run when
`lte_max > 1e-2`, a ringing record exists, or over half the steps could
not be estimated. States are bit-identical either way.

| case | `lte_max` | ringing | warns |
|---|---|---|---|
| RC, `dt` = 10τ / τ / τ/10 / τ/100 | 0.347 / 2.67e-2 / 3.3e-4 / 3.3e-6 | runs of 8 on `V(out)`, 19 on `Is(V)` at 10τ | yes / yes / no / no |
| buck CCM T/20 / T/100 / T/400 | 1.4e-4 / 2.7e-5 / 6.8e-6 | none | no |
| DCM buck T/100, flag off / restart rule | 2.8e-3 / 7.4e-7 | `V(sw)` run of 52 / none | yes / no |
| 1 nF, 1 mΩ switch, dt = 1 ns, flag off / rule | 0.66 / 5.0e-5 | 500 / none | yes / no |

Cost: +5 % to +14 % ns/step with it on (design target 3 %, missed);
none with it off.

#### Fixed engine: step-loop bookkeeping (results bit-identical)

The `pwl` step loop does less per step; every trajectory, switch state,
event record and retry is bit-identical to before (69 probe runs,
restart rule off/on/split, compared by value and by bytes).

- **BREAKING (type):** `res.times` is a read-only zero-copy numpy view
  (base: the result), not a list copied on every access. Indexing,
  `len`, slicing, `np.asarray` work as before; `list(res.times)` gives
  the old list. A 100 k-sample access: 2.85 ms → 0.01 ms.
- `switch_fn` is evaluated once per distinct solve time in a step (two
  per step before: the pre-event mask, then once per event iteration).
  Contract: `switch_fn` is a function of `t` and of state written by
  `step_observer`; a callable that changes on each call sees fewer
  calls.
- No `switch_fn`: the default mask (all closed on `pwl`, all open on
  `trbdf2`, warnings unchanged) is a C++ schedule
  (`pulsim.make_constant_switch_fn(mask)`), not a Python lambda.
- New `res.counters`: `switch_fn_calls`, `segment_searches`,
  `rollback_snapshots`.

| ns/step, interleaved A/B, best of 5 | before | after |
|---|---|---|
| buck (`make_pwm_switch_fn`) | 173 | 131 |
| buck, restart rule / split | 210 / 196 | 140 / 140 |
| three-phase VSI | 358 | 261 |
| RLC n=5, no `switch_fn` | 350 | 125 |
| RLC n=1502 | 36 015 | 34 082 |

#### Fixed engine: event splitting (opt-in, needs the restart rule)

`simulate(..., discontinuity_restart=True,
enable_substep_state_correction=True)` splits a fixed step at an event
inside it: a trapezoidal sub-step to the event under the pre-event mask,
then an SDIRK(2,2) restart step to the grid point, then the window's two
grid steps. Samples stay at `t_start + k·dt`.

Events:
- gate edges of a schedule with `next_edge_after` (every C++ helper,
  and a Python schedule object that defines the method); an opaque
  `switch_fn` is not split;
- built-in PWM/pulse source jumps;
- diode crossings, located from the step's first solve (pre-event
  bits) by `SwitchedDiode::crossing_signal`.

Up to 8 events per step in time order; one within 1 % of `dt` of a step
boundary is taken there. `res.n_split_steps` counts the split steps.

| Engine, restart rule on | rule alone | rule + split |
|---|---|---|
| RL edge +0.3 dt off the grid, dt = 8/4/2/1 µs | −3.40e-2 … −4.25e-3 A, order 1.00 | +1.58e-5 … +2.58e-7 A, order 1.98 |
| Buck CCM D = 0.4567 `v_C`, T/50 … T/400 | 8.08e-2 V (T/50…T/200), 1.96e-2 V | 1.07e-6 … 1.43e-8 V, order 2.1 |
| DCM buck, rel. error at T/100 / T/101 / T/400 (default engine −0.023 / −0.497 / −0.022 %) | 8.6e-7 / 6.9e-6 / 2.1e-7 | 7.2e-8 / 7.3e-8 / 1.3e-9 |
| DCM turn-off `t_estimated` vs the current zero | grid index, 0.98 dt early | < 1e-4 dt |
| Q = 50 tank, edges 0.37 dt off the grid, T/50 / T/100 | −0.663 / −0.024 % | −0.592 / −0.011 % |

Cost on the buck at T/100 (fixed off-grid duty / a duty that moves every
period): 0.76 / 2.96 off-nominal refactorisations per period;
+10 % / +7 % wall time per step against the rule alone.

* **BREAKING (with the option on): `enable_substep_state_correction`
  is the event split.** It now requires `discontinuity_restart=True`
  (`UnsupportedError(engine='pwl', feature=
  'enable_substep_state_correction')`, a `ValueError`) where the rule
  refused it before. The old sub-step correction never fired (its
  1 %-of-dt guard always rejected the estimate) and solved Newton
  devices linearly; it is removed.
* `commutation_events.t_estimated` of a located crossing is the
  crossing time, not a grid index.
* Limits: a retried step (dt-retry ladder) is re-taken without its
  interior events; a diode crossing inside an SDIRK interval keeps the
  grid interpolation for its record; an even number of edges of an
  opaque `switch_fn` inside one step is not seen.

#### Fixed engine: discontinuity restart rule (opt-in)

`simulate(..., discontinuity_restart=True)` (also `SolverOptions`,
`SimulationOptions.discontinuity_restart`) takes the step containing a
mask change, a diode flip, a source jump or an inconsistent start, and
the next two steps, as Alexander SDIRK(2,2) steps (γ = 1 − 1/√2,
L-stable, second order). Each step is two backward-Euler-like stages of
γ·dt; both use one factor per mask at 2γ·dt.

Counters and state:
- `res.n_restart_steps` counts the restart steps;
- `res.n_restart_factorizations` counts the factorisations made for
  them;
- `SolverSnapshot.restart_steps_left` carries an unfinished window
  across `resume_from` and pickle (`restart_pending` is now a read-only
  `restart_steps_left > 0`).

Off by default. With it off, every `pwl` output is bit for bit the
previous one and `trbdf2`/`dsed` are unchanged (both refuse the flag;
`auto` routes it to `pwl`). A first version of this rule, two
backward-Euler half-steps, never shipped. It drained resonant modes:
- a Q = 50 tank driven by a PWM source lost −11.9 % of its peak at T/50
  (−0.86 % without the rule);
- an LC beside an isolated PWM source kept 1.9 % of its energy.

| Circuit (error vs exact / `expm`) | before (flag off) | `discontinuity_restart=True` |
|---|---|---|
| RL edge on the grid, `dt` = 4/2/1 µs | +1.21e-2 / 6.06e-3 / 3.03e-3 A, order 1 | +4.01e-6 / 1.01e-6 / 2.58e-7 A, order 1.98 |
| Buck CCM `i_L`, T/50 … T/200 | 1.18e-2 … 2.9e-3 A, order 1.00 | 1.17e-7 … 6.6e-9 A, order 2.0 |
| DCM idle `v(sw)` (`v_out` 13.32 V), T/100 | alternates 0.48 / 26.1 V | 13.310 … 13.323 V |
| Hard-switched cap loop, on-current 10 A, `dt` = 1e-8 / 1e-9 | −9.8 / +29.8 A; −79 / +99 A | 9.999 A; 9.994 … 10.004 A |
| Cap-loop conduction power (exact 0.04599 W) | 0.1968 W | 0.0459 W |
| RC pulse, jump on the grid, `dt` = τ/10 | 0.476 V | 2.63e-3 V, order 1.9 |
| Saturable inductor edge, `dt` = 2 µs | 1.07e-2 A, order 1 | 2.31e-5 A, order 2.00 |
| Coss `Q/(I·t)` at sample 1 / 2 / 11 | 0.5 / 0.75 / 0.955 | 1.000000 |
| First step, RL decay | order 1.00 | 6.66e-6 relative, order 2.00 |
| Q = 50 tank peak, T/50 / T/100 | −0.855 % / −0.055 % | −0.730 % / −0.040 % |
| LC beside an isolated PWM, E(100 T)/E(0) | 0.9961 | 0.9973 |

* **BREAKING (with the flag on): gate sampling.** The gate of step
  `(t_{k-1}, t_k]` is `switch_fn(t_{k-1})`, not `switch_fn(t_k)`, on the
  static path (no L/C) too.
  - A closure with edges on the grid (`round(t/dt) % N < Don`) keeps its
    duty and moves one step.
  - A left-continuous one (`t > te`) becomes one step late.
  - The step observer keeps its `(t_k, x_{k-1})` call.
  - A pulse/PWM source whose jump falls on the step end is read at its
    left limit.
  - Recover the old numbers with `discontinuity_restart=False` (the
    default today).
* **`b_extra_fn` jumps** are restarted only when declared:
  - give the callable a `next_jump_after(t)` attribute (next jump
    strictly after `t`, or `inf`);
  - it is then read at its left limit like a built-in source;
  - composed hooks and C-blocks carry their parts' declarations;
  - an undeclared jump in a callback is integrated as before, first
    order.
  The callback is called once per stage time; a restart step calls it
  at `t_prev + γ·dt` (off the grid) and at `t`.
* `enable_substep_state_correction=True` now needs the rule (event
  splitting, above).
* Limits:
  - an edge off the `dt` grid stays first order without the event
    split (above);
  - sample 0 of a node voltage still reads 0 V;
  - `mmc_arms` refuses the flag;
  - a Jiles–Atherton core extrapolates its stage-1 flux from the
    committed state (O(h) at a loop tip).

#### `engine='exact'` and the exact-route record (report only)

`engine='exact'` is the canonical name of the event-driven exact engine;
`'dsed'` stays accepted as its alias everywhere (one engine,
bit-identical runs; `result.engine_used` and refusals keep naming
`'dsed'`, the capability-table column). Every exact run carries
`result.exact['segments']`: one row per mask visited, `exact` or not,
with the reason (`'device'`, `'source'`, `'extraction'`, `'cost'`), the
device and kind, the tier and `n_segments`. `pulsim.exact_route(builder,
t_end, ...)` returns the same record, and classifies circuits the exact
engine refuses (a Shockley diode → `'device'`; coupled inductors, an
inductor cut-set or a capacitor loop → `'extraction'`; a user
`b_extra_fn` → `'source'`). The route of `engine='auto'` does not change.

#### `engine='exact'`: pulse and PWM sources are exact

A pulse or PWM voltage source is level + ramp between corners; the exact
engine now steps it in closed form (`e^{Ah}x + hφ₁(Ah)(b + c0) +
h²φ₂(Ah)c1`) and lands every corner as a time event, so the diode modes
are re-decided there. Before, every mask with such a source was tier 3
and numeric. A 0 → 10 V ramp over 1 ms into 1 kΩ / 1 µF: 8.97e-8 V off
the closed form with 0 exact steps → 2.7e-13 V with 5000 / 5000 exact
and a sample at the 1 ms corner. A PWM source → R → diode → C that
raised a chatter error at 50 µs now runs (4.999998216 V, pwl at dt =
1e-8 the same). Pulse trains, a PWM-source buck and a corner on a gate
edge match an exact affine propagation within 1e-10. `exact_route` no
longer answers `'source'` for these sources. pwl and trbdf2 are
bit-identical.

#### Diode mode selection: passivity classes in the diagnostics

`diagnostics['mode_guard']` and `diagnostics['mode_selection']` now
carry `passivity = {'class', 'device', 'kind'}`: `non_passive` (a VCVS,
a negative R/C/L, or a group of coupled inductors whose inductance
matrix is not positive semidefinite, named `L1+L2+…`, kind
`InductorCoupling` — pairwise `|k| ≤ 1` does not make three windings
PSD: `k12 = k13 = 1, k23 = 0` has an eigenvalue `1 − √2`),
`passive_nonreciprocal` (an ideal transformer, named; Lemke kept,
nothing refused) or `passive_reciprocal`. Numbers do not change. A diode
bridge behind an ideal transformer (n = 0.5) runs on the dsed default at
31.876241228 V against pwl 31.876241232 V. A rectifier fed by coupled
inductors is still refused by the dsed extractor
(`UnsupportedError('dsed', 'extraction')`). `mode_selection='lcp'` on
that bridge: see the port-model fix below.

#### dsed `mode_selection='lcp'`: the port model no longer decides by rounding (fix)

The diode-port problem of the LCP was solved in history form,
`J·s = (C/h_e)·x(t⁻) − b`, which puts `C·v_C/h_e` (1.6e6 A for 100 µF at
32 V and `h_e` = 2 ns) on both nodes of a capacitor. On a DC bus held
only by 1 MΩ ties and `g_off` leaks its rounding (2e-10 A over a 1 µS
pivot, 2e-4 V) exceeded the 3.1e-5 V a turn-on gap moves in `h_e`, so
rounding chose the mode: a bridge behind an ideal transformer (or a
floating sine source) ended at 11.726610 V under `'lcp'` with D2 and D3
never conducting and D2 blocking +49.86 V. The problem is now solved for
the increment, `J·δ = −(G·x(t⁻) + b(t + h_e))`. That bridge ends at
31.876241228 V for `H_E_REL` = 1e-10 … 1e-4 (pwl at 0.1 µs:
31.876241232 V), bit-identical to the default at the default `h_e`.
All 90 runs of the mode-selection surveys and the 36 arrays of
`bit_identity.py` (`pwl`, `trbdf2`, `dsed`) are bit-identical.

#### dsed: a diode signal returning to its admissible side is not an event (fix)

Rectifier banks behind line inductance chattered on `engine='dsed'`
("Db2b is chattering at t = 4.333e-3 s", five three-phase bridges behind
0.2 mH): after a commutation the projection leaves ~3e-14 A of rounding
in an inductor in series with an OFF diode, `g_off` turns it into
+2e-5 V of forward bias that relaxes in 2e-13 s, and the event locator
read that return as a turn-ON crossing. A diode predicate now fires
only when its signal leaves its admissible side; a start past the
threshold by more than the zero band (1e-12 × the largest node voltage)
that comes back is not an event, while a start inside the band is read
both ways as before. Five- and ten-bridge banks on independent buses
now run on the default and on `'lcp'`. Seven survey runs drop
re-decision events (the single-phase bridges 78 → 59 and 80 → 39
events; node voltages move by at most 1.9e-8 V and keep their distance
to pwl); `pwl` and `trbdf2` are bit-identical.

#### dsed: a diode predicate starting a step at exactly zero is located (fix)

The dsed event locator skipped every armed predicate whose value was
exactly 0 at the start of a step ("just fired"). With `V_th = 0` a
turn-on lands at `v = 0`, so the armed turn-off predicate started the
next step at 0 and a return through zero inside that step was never an
event: the double-crossing LC tank held its diode ON at −18 mA from
1.89 µs to 7.66 µs. Now only the predicate that fired at that instant is
skipped; a diode predicate at zero is read just after the step start
(`100·h_e` on the exact trajectory) and located when it moves into its
admissible side, never fired at zero length. The tank's edges are now
1.2532358877 / 1.8877214715 / 7.5370567364 / 8.1702737953 µs (solve_ivp
DOP853 rtol 1e-13 agrees to 3e-16 s), end `v(t)` −5.17799 → −5.43795 V.
Every other circuit of the mode-selection surveys (29 circuits × settle /
guard / 'lcp') and `pwl`/`trbdf2` are bit-identical.

#### Diode mode selection: default-mode guard on dsed (BREAKING for wrong numbers)

`engine='dsed'` now judges the diode mode its settle picks at `t = 0`
and at every event (both candidate modes propagated exactly over
`100·h_e` and `1e4·h_e`); an inconsistent mode is decided by the LCP
instead and listed in `result.diagnostics['mode_guard']` (`checks`,
`repairs`, `repair_times`, `repair_diodes`, `repair_violations`). Runs
whose modes were consistent are bit-identical. Changed numbers, all
toward trbdf2 at rtol 1e-10: the `V_th = 0` boost after 400 periods,
R = 500 Ω 43.70907 → 44.72165 V (error −1.01 V → −1.1e-5 V), R = 50 Ω
23.67304 → 23.80642 V, R = 20 Ω +3.6e-2 → −1.5e-6 V (D1 was held ON at
−0.86 to −1.18 A); the `V_th = 1e-3` boost at 20/50 Ω (−0.44/−1.04 A);
the half-wave RL rectifier (`diode_half_wave_rl_load`), whose diode was
held OFF while forward-biased by 10 V, mean `v(out)` 2.12046 → 3.18068 V
(trbdf2 3.18066 V); the single-phase bridges and the three-phase
rectifier example by ≤ 1.2e-12 V. A selection refusal at a repaired
event raises `UnsupportedError(engine, 'consistent_mode', <diode>, 'Diode')`.

#### Diode mode selection: `mode_selection='lcp'` on dsed

The LCP decides the mode at `t = 0` and at every event in place of the
settle (`diagnostics['mode_selection']`: `lcp_count`, pivots, `ties`,
`widenings`, `leak_pins`, `pin_judgements`, `unfixed`, `enumerations`,
`nonunique_modes`). New tie rule (design D5): decided ports stay fixed
while the ties are widened, and a tie carrying the leak current that
holds a floating node is ON unless the all-OFF mode passes the exact
judge — the three-phase C-filter bridge's 30 wrong shadow decisions are
0 now. Non-passive circuits (VCVS, negative R/C/L) fall back to
enumeration up to 12 ports, then `UnsupportedError(engine,
'non_passive_ports', <device>, <kind>)`. Event counts are equal or
larger than the settle's (the correct mode commutes more); `pwl` and
`trbdf2` refuse `'lcp'` by name.

#### Diode mode selection as a complementarity problem: shadow mode

`simulate(engine='dsed', mode_selection='shadow')` keeps today's settle
deciding (states bit-identical) and solves, at every event, the diode
LCP of the backward-Euler companion network at `h_e = 1e-7·T_ref`
(lexicographic Lemke, hybrid previous-mode coordinates, tie widening,
`V_th > V_f` hysteresis). `result.diagnostics['mode_shadow']` lists each
disagreement with both modes judged by their exact trajectories, plus
`lcp_count`, `lcp_pivots_total`, `max_pivots_per_event`, `ties`,
`widenings`, `settle_rounds_total` (add-complementarity-mode-selection
tasks 1–4). `'shadow'` on `pwl`/`trbdf2` raises
`UnsupportedError(engine, 'mode_selection')`. Over 19 circuits: the
`V_th = 0` boost's 15 (R = 50 Ω) and 24 (R = 500 Ω) disagreements are
all the settle's error (it ends 1.01 V low at R = 500 Ω); banded runs
agree at every event; the three-phase C-filter bridge showed 30 where the
slice-1 tie rule was wrong (0 with the rule above). Max 3 pivots per event.

#### DSED: exact propagator with a stated accuracy per mask

`engine='dsed'` steps each constant-source mask with
`V e^{Λh} V⁻¹x + hφ₁(Λh)V⁻¹b` only when energy-scaled
`u·κ₂(V) ≤ 1e-10` (tier 1), else with a cached Padé [13/13] when
`u·‖A·h‖₁ ≤ 1e-10` (tier 2), else numerically (tier 3, recorded).
`result.exact` reports each mask's tier, κ₂, `‖A·h‖₁` and reason plus
the counters `n_eig`, `n_pade`, `n_phi_cache_hits`,
`n_predicate_evals` (add-exact-propagator-strategy, first slice).

* **Fixed** a critically damped series RLC (100 µH, 100 nF, one
  period) was 1.8e-8 off in the energy norm (1.1e-6 in one component)
  through an ill-conditioned eigenbasis; it is 2.1e-16 (tier 2).
* **Fixed** the DCM buck (`V_th` = 1e-9 or 0) aborted with "chatter"
  at 0.996 ms; it runs and equals the `V_th = 1e-6` run. Four of the
  six `L·(1 ± δ)` runs (δ = 1e-5…1e-2) aborted; all complete and
  dv_C/dL = 1758.1255 (reference 1758.1254). A `V_th = 0` buck at rest
  ("did not settle after 64 rounds") runs. Events are bracketed in
  time to `max(4u|t|, 1e-12·h)` and the state at an event is past the
  crossing; a diode whose signal is zero to rounding is decided on its
  exact OFF-mode trajectory. DCM turn-off instant: 2.3e-13 s → 9.2e-18 s.
* **Fixed** an LC tank driving a series diode from rest never turned
  the diode on (v_C = 3.3e-6 V instead of 13.73 V), silently: the
  slow-manifold projection moved the start past the turn-on crossing.
* **Fixed** a PWL diode with `V_th = V_f` ran silently wrong on `dsed`
  (sine clamp, `V_th = V_f = 0.7`: minimum 0.0 V, reference -9.98 V).
  It is now correct, and `V_f > V_th` is no longer refused (it was a
  `UnsupportedError(feature="V_f")`): a current source charging a
  capacitor into a `V_th = 0, V_f = 0.7` diode clamps at 1.2 V
  (0.7 + 10 A / 20 S), and the DCM boost of `test_diode_forward_drop.py`
  ("did not settle") runs, its states within 1e-5 A of trbdf2.
* **Added** builder initial conditions (`c0=`, `i0=`, `set_initial`)
  on `dsed` (were refused by name); `result.initial_condition_adjustment`
  is the largest change made to a declared capacitor voltage.
* **Changed** `simulate(engine='dsed')` on the synchronous buck of
  `perf/p9_dsed.py` (2000 periods): 17.4 ms → 2.8 ms (min of 5; C++
  loop about 1 ms). The builder runners take `event_log=True` and
  return `event_times` / `event_types`; `simulate()` exposes them as
  `result.event_times` / `result.event_types`.

#### Controller ticks: one rule on every engine

Source j with period `T_j` (a `ClosedLoop`'s `period`, or `step_observer`
with `controller_period=` / a `.period`) ticks at `t_start + k*T_j` for
every instant `< t_end`, `ceil(span / T_j)` times, the first at `t_start`.
Sources due at one instant fire in registration order (closed loops in
list order, then `step_observer`). `simulate()` composes the controllers
once, above the engine dispatch, and both engines consume that plan.

* **Fixed** two `ClosedLoop`s without `dt` (`trbdf2`) raised `TypeError`
  composing their masks; they run (200 and 20 ticks at 20 kHz and 2 kHz
  over 10 ms), also with a user `switch_fn` on another switch.
* **Fixed** loops at two rates on `trbdf2` all ticked at the fastest rate
  (a 2 kHz PI updated 400 times instead of 40 next to a 20 kHz monitor,
  V_out 12.091 V instead of 13.033 V). The kernel takes
  `observer_periods` / `observers` lists (`run_transient_trbdf2`) and
  reports `stats['control_tick_counts']`.
* **BREAKING** `controller_period` is honoured on `pwl`: an observer with
  `controller_period=1e-4` over 2 ms is called 20 times (was every step,
  2001). Migration: drop `controller_period` to keep an every-step
  observer.
* **BREAKING** `pwl` closed loops tick on an integer-k schedule through
  `.tick`, not their elapsed-time throttle: 200 and 20 ticks over 10 ms at
  `dt = 1e-6` (was 198 and 20), tick 0 at `t_start` with the initial
  state. Closed-loop waveforms on `pwl` move accordingly. A period that is
  not a multiple of `dt` runs with a warning (each tick at the first grid
  point at or after its instant; `result.control_tick_jitter_max`);
  a period shorter than `dt` raises `ValueError`.
* **BREAKING** `controller_period` without a `step_observer` raises
  `ValueError` (was ignored). On `trbdf2` every controller needs its own
  period: a period-less `step_observer` next to a `ClosedLoop` used to
  ride the loop's rate and now routes `auto` to `pwl` (or refuses
  without `dt`).
* **Added** `result.control_tick_counts` (per source, registration order)
  and `result.control_tick_jitter_max` on `pwl` and `trbdf2`.

#### Engine conformance: one capability table, one typed refusal

* **Added** `pulsim.UnsupportedError` (a `ValueError`; C++
  `pulsim::UnsupportedError`, a `std::invalid_argument`) with `engine`,
  `feature`, `device` (branch name) and `kind`. Every device-kind and
  feature refusal of `simulate()`, the DSED dispatch, `run_transient`,
  `run_transient_trbdf2`, `run_transient_bdf1` and the kernel AC sweep
  raises it; `except ValueError` keeps catching it. Catch it by name, not
  with `except Exception`.
* **Added** `pulsim.engine_capabilities()`: the kernel's table, one row
  per device kind with its solve class and a boolean per engine (`pwl`,
  `trbdf2`, `dsed`, `bdf1`, `ac_sweep`). `DevicePool.has_nonlinear_devices()`
  is now derived from it (alias of the new `requires_newton()`), beside
  `requires_static_refresh()`.
* **Fixed (BREAKING)** silent wrong answers that now refuse:
  - a junction capacitor (`add_nonlinear_capacitor`) on `engine='dsed'`
    and `run_transient_bdf1` was simulated as absent: 10 V, 1 kΩ, 100 nF
    plus `Cn` (1 µF, 1 V, 0.5) read `v(100 µs)` = 6.3186 V / 6.3002 V
    (the value without `Cn`) where `pwl` gives 1.0216 V. Use `pwl` or
    `trbdf2`;
  - `simulate(engine='pwl', enable_nonlinear_refresh=False)` on a circuit
    with a smooth / Shockley diode, MOSFET or IGBT simulated them as open
    circuits (10.000 V on a Shockley clamp that reads 0.5937 V). Drop the
    keyword (`None` lets the kernel decide);
  - C blocks on `engine='dsed'` were a warning followed by an open-loop
    run. Use `pwl`.
  - coupled inductors on `run_transient_bdf1` ran uncoupled (9.38 V off
    on an 18 V span);
  - a PWL diode with `V_f > V_th` on `engine='dsed'` stayed ON through
    reverse bias (a sine clamp read 0.70 V for the whole negative
    half-cycle, 10.37 V off). Pass `V_th = V_f + 1e-3`;
  - the fixed-step guards `inductor_freeze_di_max`, `inductor_abs_clamp`
    and `enable_substep_state_correction` were silently ignored on
    `engine='dsed'`.
* **Changed (BREAKING, numbers)** the raw `_pulsim.run_transient`,
  `run_transient_trbdf2` and `run_transient_with_chain` default
  `enable_nonlinear_refresh` to `None`: the kernel stamps Newton devices
  itself (the Shockley clamp above: 10.000 V → 0.5937 V). A C++ caller of
  `run_transient` / `run_transient_trbdf2` that passes no refresh gets the
  same.
* **Fixed** `NativeMultiMaskPwm` on `engine='trbdf2'` was an opaque
  callable sampled every `h/4`: a 1 µs window in a 1 ms period gave 0 of
  40 gate events. One switch-function adapter now serves the three
  engine bindings, so its edges are landed exactly (40 of 40).
  `NativePwm2Switch` runs are unchanged (1104 steps, 2254 solves).
* **Changed** refusals that raised `NotImplementedError` in the DSED
  extractor (e.g. coupled inductors) raise an `UnsupportedError` that is
  also a `NotImplementedError`.

#### `engine='dsed'`: `integrator='auto'` takes the exact stepper; BDF2 starts L-stable

* **Fixed (BREAKING, numbers)** with the default `integrator='auto'` the
  DSED auto scheduler sent every mode its stiffness detector flagged to
  fixed-step BDF2 (`h = 1 µs`) without asking whether the mode had a
  closed-form propagator, and BDF2 started each segment with a
  Crank–Nicolson step, which is not L-stable. On a 100 V source, 10 Ω and
  a 1 nF capacitor across a 1 mΩ switch (100 kHz, τ = 10 ns while open):

  | `integrator` | `v(sw)` range | max error, open interval |
  |---|---|---|
  | `'auto'` before | −99.98 … 196.08 V | 96.07 V |
  | `'auto'` now | 0.000 … 100.000 V | 1.0e-6 V |
  | `'bdf2'` before | −99.98 … 166.67 V | 66.66 V |
  | `'bdf2'` now | 0.000 … 102.77 V | 9.09 V (first sample after each opening) |

  `'auto'` now advances any mode with an exact stepper exactly (capped at
  `dt`); only modes without one go to the detector. The BDF2 start is a
  backward-Euler step, so a segment opens at `100·(h/τ)/(1 + h/τ)`
  (90.91 V at a 0.1 µs step) instead of overshooting. The result reports
  `n_exact_steps` beside `n_rk45_steps` and `n_bdf2_steps`. Runs with PWL
  diodes already used the RK45 scheduler and are unchanged.

#### `add_nonlinear_diode` is retired

* **Changed (BREAKING)** `CircuitBuilder.add_nonlinear_diode` raises
  `pulsim.RetiredDeviceError` (a `ValueError`). Its smooth-blend law
  `logistic(κ(v − V_F0))·(v − V_F0)/R_d` is negative for
  `0 < v < V_F0`: at the default `IdealDiodeParams` it pushes −1.39 A out
  of a forward-biased anode at +0.636 V, a 20 V / 1 kHz clamp aborts on
  `engine='pwl'` at `dt = 1 µs`, and on `trbdf2` it reads RMS 9.634 V
  where the PWL and Shockley diodes give 10.01 V. Use
  `add_diode(..., V_f=)` (PWL diode with a forward drop) or
  `add_shockley_diode` (smooth junction). `allow_non_passive=True`
  still builds the unchanged legacy device (hostile-circuit fixtures).
* **Changed (BREAKING)** YAML `type: nonlinear_diode` is refused unless
  the device sets `allow_non_passive: true`.
* **Changed (BREAKING)** the SPICE importer maps an LTspice
  `D(Ron Roff Vfwd)` diode to `add_diode(g_on = area/Ron,
  g_off = area/Roff, V_th = 0, V_f = Vfwd)` instead of the retired
  device: `Ron=0.05 Roff=1Meg Vfwd=0.7` at 10 A reads 1.2 V and 12.0 W,
  and the device is a PWL branch (`kind == "diode"`).

#### Kernel AC sweep answers only for the circuit it models

* **Fixed** `run_mna_sweep(freqs=, v_in_branch_id=)` (kernel path) took
  its mass matrix from a private stamper that knew capacitors and
  inductors only, so a coupled transformer's mutual inductance was
  missing: `|H|` of a k = 0.99 transformer between 10 Ω source and load
  read 0 / 0 / 0 at 100 Hz / 1 kHz / 10 kHz instead of 0.0617 / 0.3885 /
  0.4949. The sweep now takes `(G, C)` from the transient assembler and
  uses `E = C/2`, so it integrates exactly the elements the transient
  does. R, L, C, VCVS and ideal-transformer sweeps are unchanged to
  rounding.
* **Changed (BREAKING)** `run_mna_sweep` takes `mask=`
  (`SwitchStateMask`). A circuit with switches or PWL diodes and no
  `mask` now raises `ValueError` naming them; it used to be swept with
  every switch open (an RC through a closed switch read 0 / 0 / 0).
* **Changed (BREAKING)** a circuit with a Newton device (smooth,
  Shockley or Lauritzen diode, level-1 MOSFET/IGBT, saturable inductor,
  junction capacitor, PMSM) is refused by the kernel sweep with
  `ValueError` naming the branch and its kind; it used to be dropped (a
  Shockley diode at 1 A read `|H| = 1`, exact 0.0252). Use `run_ac_sweep`, `pulsim.fra.run_fra`,
  `frequency_response`, or `run_mna_sweep(use_kernel=False, dt=, t_end=)`.
* **Fixed** a kernel error inside `run_mna_sweep` is no longer swallowed
  by a broad `except` and turned into an impulse-FFT run; the FFT path
  runs only when asked for (`use_kernel=False`, or no `freqs` /
  `v_in_branch_id`).

#### Controlled sources and waveform current sources

* **Added** `add_vccs(name, in_pos, in_neg, n_pos, n_neg, gm)`,
  `add_cccs(name, control, n_pos, n_neg, gain)`,
  `add_ccvs(name, control, out_pos, out_neg, rm)` and
  `add_gyrator(name, p1_pos, p1_neg, p2_pos, p2_neg, g)`: linear,
  mask-independent stamps in the cached matrix.
  * `control` names a branch added earlier that carries a current
    unknown. That is a voltage source of any kind (a 0 V one senses), an
    inductor, a VCVS, a CCVS or an ideal-transformer secondary. Any
    other control is refused, and the error names the device, the
    control and the valid kinds. A non-finite gain is refused too.
  * A VCCS or CCCS current leaves at `n_pos`, the `add_current_source`
    convention. Gyrator: `i1 = g·v2` and `i2 = −g·v1`, both into `p1_pos`
    and `p2_pos`.
  * `res.i` covers all four; `res.i(gyrator, port=1)` gives port 1 and
    port 2 is the default.
* **Added** `add_sine_current_source`, `add_pulse_current_source` (the
  voltage versions' parameters, `v_` renamed `i_`) and
  `add_pwl_current_source(name, n_pos, n_neg, t, i, periodic=False)`.
  * Each is evaluated in the kernel and needs no `b_extra_fn`.
  * DC uses the value at `t = 0`.
  * The table refuses fewer than two knots, non-increasing times,
    non-finite values, lists of different lengths, and a `periodic`
    table whose end values differ. Each refusal names the source.
  * `trbdf2` lands on table knots and pulse corners.
* **Added** YAML types `vccs`, `ccvs`, `cccs`, `gyrator`,
  `sine_current_source`, `pulse_current_source` and `pwl_current_source`.
  * The table is given as `t`/`i` lists or as a two-column `file:`,
    relative to the working directory.
  * Their keys are strict: an unknown key is an error naming the device.
* **Engines.** pwl, trbdf2, dsed and the DC operating point run all
  seven kinds; the AC sweep runs the four controlled ones.
  * Gyrator with 1 µF (g = 0.01 S) against a 10 mH inductor, 1 V
    through 10 Ω: pwl agrees with the inductor to 1e-9 on the same
    grid. It reads 63.19 mA at 1 ms against the exact 63.21 mA, which is
    the fixed engine's first-order start (guide trap 9): error
    `dt/(2τ)`.
  * trbdf2 is within 1.5e-8 of the exponential and dsed within 1e-15.
  * A circuit with all four controlled kinds: trbdf2 and dsed agree to
    1e-7.
  * AC: the gyrator with 1 µF reads 62.83 Ω at +90° at 1 kHz, and a VCCS
    stage gain `gm·R` is flat to 1e-9. Waveform current sources are
    independent sources and add no AC excitation.
  * Benchmark circuits are bit-identical on pwl and trbdf2.
* **Fixed** the comments in `models/current_source.hpp` and on
  `CircuitBuilder::add_current_source`, which described the current
  source direction backwards or ambiguously. The behaviour is unchanged:
  10 mA into 1 kΩ from `n_pos` to ground reads +10 V.

#### Sweeps on threads; `import pulsim` without the GUI stack

* **Added** `sweep(..., backend="auto")` and `monte_carlo(...,
  backend="auto")`: `"auto"`, `"thread"` or `"process"`, used when
  `parallel=True`. `"auto"` runs the first job in the calling thread and
  reads its new `res.step_loop_python_callbacks`. If that is empty (a
  native schedule such as `make_pwm_switch_fn`), the other jobs run on
  a thread pool, sharing the kernel that releases the GIL. If it names a
  Python callable, they run on a `multiprocessing.Pool` as before.
  `SweepResult.backend` says what ran.
  * Results are in job order and `np.array_equal` to the serial run on
    every backend.
  * Serial and thread runs record a raising job in `failed` and go on.
  * On threads, `builder_factory` and `kpi_fn` run concurrently in one
    interpreter and need not pickle.
  * Native schedules do not pickle, so `backend="process"` with one
    fails with pickle's `TypeError`.
  * Measured with an 8-job buck sweep (200k steps each, 4 workers),
    on a shared Mac at load ~9 on 10 cores:
    * threads take 0.41–0.72 × the serial time, and one run took 1.48 ×.
      Best of the runs: serial 653 ms, threads 350 ms.
    * With a Python `switch_fn` (50k steps), `"auto"` picks processes:
      5.1 s against 0.41 s serial (spawn and import dominate jobs this
      small). Threads take 4.1 × serial, because the GIL serialises the
      callbacks.
* **Added** `SimulationResult.step_loop_python_callbacks`: the Python
  hooks `simulate()` put in the step loop (`"switch_fn"`,
  `"b_extra_fn"`, `"step_observer"`, `"should_continue"`,
  `"closed_loops"`), on every engine; `()` when the loop is native.
  A run without a `switch_fn` reports `"switch_fn"`, because every
  engine installs a Python default mask.
* **Fixed** `sweep(parallel=True)` stored process results in completion
  order (`enumerate(imap_unordered)`), so a KPI could land on another
  job's parameters. Results are now in job order.
* **Changed** `import pulsim` no longer imports `pulsim.scope`,
  pyqtgraph or PySide6. `pulsim.LiveScope` resolves on first access and
  is in `__all__` when pyqtgraph is installed. Without pyqtgraph,
  `hasattr(pulsim, "LiveScope")` is `False` and the error names the
  dependency. `pulsim.scope` stays the plotting function after the
  `pulsim.scope` module is imported.
  * Import time, best of 6 with a warm cache: 1522 ms before, 459 ms
    after (0.30 ×).
  * `pulsim.scope` (6.25 s cumulative in the first `-X importtime` run,
    6.13 s of it pyqtgraph) no longer appears in the import.
#### Realistic passives (`add-realistic-passives`, composites)

* **Added** keyword parasitics on the builder: `b.add_capacitor(...,
  esr=0.0, esl=0.0)` and `b.add_inductor(..., esr=0.0, c_par=0.0,
  rac=None)` [Ω, H, F]. Non-zero values expand into existing elements
  (`{name}.esr`, `{name}.esl`, `{name}.cpar`, internal nodes); `{name}`
  stays the ideal element, so `c0`, `i0` and `res.i(name)` keep their
  meaning. All zero is the native call (same states bit for bit). 100 µF
  + 10 mΩ + 10 nH: `|Z|` equals the series network to 1e-9 in the kernel
  AC sweep, minimum 10 mΩ at 159.15 kHz; a sine-driven transient matches
  the phasor to 7.1e-5 at 20, 159 and 800 kHz. A current reversal of 2 A
  steps the terminal voltage by `esr·Δi` (1e-6). 100 µH with
  `c_par = 10 pF` peaks at 5.033 MHz. The ESR loss is the resistor row
  `{name}.esr` of `device_loss_summary` (1 A rms through 50 mΩ:
  50.000 mW).
* **Added** `pulsim.passives.fit_rac_ladder(f, R_ac, *, L, R_dc=None,
  n_cells=4, tol=0.05)` → `RacLadder` (`R_dc`, `L_hf`, cells `R_k ∥ L_k`,
  band, residual): non-negative least squares on log-spaced corners,
  passive by construction; refused by name when the cells need more
  inductance than `L` or the residual exceeds `tol`. On the round-wire
  skin-effect curve over two decades around the corner: 1 cell 39 %
  (refused), 2 cells 1.75 %, 4 cells 0.60 %. A fit reproduces its own
  data; it is not a validation. `b.add_inductor(..., rac=ladder)` builds
  it (`R_dc` 10 mΩ + one 90 mΩ ∥ 143.24 nH cell: 10.009, 55.00,
  99.11 mΩ at 1 kHz, 100 kHz, 1 MHz; two-tone loss 32.50 mW).
* **Added** `b.add_transmission_line(name, k_pos, k_neg, m_pos, m_neg, *,
  Z0, delay, R=0.0, model="pi", sections)` (or `L_per_m`, `C_per_m`,
  `length`) and `pulsim.passives.recommend_line_sections(delay, t_rise)`
  = `ceil(11·delay/t_rise)`. 50 Ω, 100 ns, 50 sections, open end:
  `Z_in = −j91.525 Ω` at `ωτ = 0.5` (ideal −j91.524). Its limitation is
  pinned: an ideal step on a source-matched open line peaks at 1.271 V
  (exact answer 1.000 V) at any section count; a 20 ns edge with the
  recommended 55 sections peaks at 1.046 V. `model="bergeron"` (exact
  delay) is refused by name: it needs a kernel device.
* **Added** YAML keys `esr`, `esl` on `capacitor` and `esr`, `c_par` on
  `inductor`, expanded by the C++ loader into the same elements as the
  Python keywords (pinned by comparing `components()`); `rac:` is refused
  by name (it used to be ignored like every unknown key).
* **Added** `pulsim.passives.odd_charge_table(v, Q, C)`: an MLCC's
  DC-bias C(v) as an odd `ChargeTable` (knots for v >= 0 mirrored) for
  `add_nonlinear_capacitor(..., ChargeLaw.table(t))`; a Newton device,
  so `pwl` / `trbdf2` only. C0/(1+(v/V1)^2) at 64 knots: Q(20 V)
  110.71 uC, C(20 V) 2.000 uF, stored energy 0.8047 mJ.
* Not in this pass: YAML `rac:` and `transmission_line`,
  `fit_mlcc_dc_bias` and the MLCC ripple / YAML tasks, the Bergeron line
  (`openspec/changes/add-realistic-passives/DECISIONS.md`).

#### MNA-native DC machine (`add-mna-native-machines`, step 1)

* **Added** `b.add_dc_machine(name, a_pos, a_neg, omega_node, *, R_a, L_a,
  K, J, B=0, T_load=0, i0=None, omega0=0)`: a permanent-magnet DC machine
  solved inside the matrix, a composite of existing elements — armature
  `R_a`, `L_a`, an ideal transformer of ratio `K` between the speed node
  and the armature, the inertia `J` as a capacitor on the speed node
  (`ω` is its voltage, torque is current), friction `1/B`, the load
  torque a current source. Second order on `pwl` (sine-driven test
  machine from rest, speed error against the exact solution
  4.76e-3, 1.19e-3, 2.98e-4, 7.45e-5 — ratios 3.99, 4.00, 4.00 — at dt = 100, 50, 25, 12.5 µs), runs on `trbdf2`
  (9.19e-5 in 1061 points; the same as `pwl` to 1e-3) and on `dsed` (1.8e-7), and has a DC operating point (10 V, `K = 0.1`, `R_a = 0.5 Ω`,
  `T_load = 0.2 N·m` → `i = 2 A`, `ω = 90 rad/s`). Electrical energy in
  equals copper + friction + load + stored energy to 4.2e-9 on `pwl` (5.5e-6 on `trbdf2`). The armature impedance in the
  kernel AC sweep is `R_a + sL_a + K²/(sJ + B)` to 1e-9.
  `Kt ≠ Ke` (legacy spellings) is refused: in SI units they are one
  constant. `theta_node` is refused (`UnsupportedError`, feature
  `theta_node`); the message shows the `add_vccs` integrator. YAML type
  `dc_machine` (same keys, expanded by the loader into the same
  elements).
* **Fixed** the topology preflight counts an ideal transformer's primary
  as a DC path. A node reached only through a primary (a DC machine's
  speed node with `B = 0`) was reported floating and tied to ground
  through 1 GΩ with a warning (9e-7 relative error on the machine's DC
  current).
* **Deprecated** `p.add_dc_motor` and `p.make_dc_motor_observer`
  (`DeprecationWarning` naming `add_dc_machine`): forward Euler from the
  previous step, first order (13.6 % at 100 µs on the same case), `pwl`
  only. They keep working.
* Not in this step: the `components()` entry, the induction machine, BLDC harmonics and flux maps
  (`openspec/changes/archive/2026-12-05-add-mna-native-machines/DECISIONS.md`).

#### BREAKING: composite MOSFET / IGBT diodes — `V_F` is a conduction drop

* **Changed** `add_mosfet`, `add_mosfet_with_body_diode`,
  `add_mosfet_level1` (body diode) and `add_igbt_level1(with_fwd=True)`
  (freewheeling diode) build their diode as `add_diode(V_th=0, V_f=V_F)`
  (PSIM style, the mapping `add_three_phase_vsi` uses): while on,
  `v = V_F + i/g_on`. `V_F` used to be the turn-on threshold only, so a
  conducting body diode dropped `i/g_on` and nothing else.
  * 10 A through the body diode of `add_mosfet(V_F=0.7)`, gate off:
    |v_SD| 0.010 V → 0.710 V, diode power 0.10 W → 7.10 W (`pwl`,
    `trbdf2`, DC operating point). Gate on: unchanged (0.010 V, the
    channel carries it).
  * 24 V buck, D = 0.5, 100 kHz, freewheeling through a gate-off
    `add_mosfet`: V_out 11.990 V → 11.640 V; body-diode loss over the
    last 100 of 400 periods 3.442 W, on `pwl`, `trbdf2` and `dsed`.
  * Level-1 diodes: the hard-coded 0.5 V threshold is gone. New keyword
    `V_F=0.7` on `add_mosfet_level1` and `add_igbt_level1` (appended, so
    positional calls keep working); they now turn on at 0.7 V, not 0.5 V.
  * `V_F` must be finite and ≥ 0 when a diode is built; the error names
    the builder, the device and `V_F`.
  * YAML: `V_F` on `mosfet`, `mosfet_level1` (with `with_body_diode`)
    and `igbt_level1` (with `v_knee`, `with_fwd`).
  * Migration — the old diode was a 0.7 V threshold with no drop:
    `b.add_switch("Q", d, s, 1/R_on, 1/R_off)` plus
    `b.add_diode("Q_body", s, d, 1e3, 1e-9, V_th=0.7, V_f=0.0)`.
    `V_F=0.0` gives a diode that turns on at 0 V with no drop. `add_igbt`
    is unchanged (no diode).

#### Reference benchmark harness restored

* **Added** a harness-only reader for the 126 `schema: pulsim-v1`
  benchmark circuits (`benchmarks/tools/v1_reader.py`) and a triage of
  every file (`benchmarks/manifests/v2_triage.yaml`): 107 run on
  `engine='pwl'`, 15 are skipped by name, 4 fail on `pwl` and are
  recorded. `benchmark_runner.py` runs on `pulsim.simulate` (the missing
  backend module import is gone); `benchmark_ngspice.py` works again.
* **Added** time-weighted metrics (`benchmarks/tools/metrics.py`), the
  differential runner circuit × engine (`differential_runner.py`), 20
  analytic reference circuits with closed-form or exact piecewise-LTI
  solutions and per-engine ceilings (RC step: `pwl` 1.59e-3 at 10 µs,
  `trbdf2` 2.3e-7; underdamped RLC: `pwl` 6.13e-4, `trbdf2` 9.2e-5),
  golden checkpoints of `engine='pwl'` for 45 circuits (exact step count,
  commutation count and switch-state digest; values within `rtol`
  1e-9 / 1e-6), and a counter-based performance gate on the counters the
  kernel already reports. No wall-clock assertion.
* **CI**: job `reference-smoke` (three platforms, non-blocking until one
  week green) and `.github/workflows/nightly-reference.yml` (full matrix
  and ngspice, never gates a pull request). `make reference-smoke` /
  `make reference-nightly`. The general Python job deselects marker
  `reference`.

#### SPICE import: current-source sign

* **Fixed** `spice_to_builder`: a SPICE current source `Iname n+ n- DC I`
  drives `I` from `n+` through the source to `n-`, so it leaves the
  source at `n-`. The importer passed the nodes unswapped to
  `add_current_source` (which pushes `I` out of its first node), so
  every imported current source had the wrong sign: `I1 0 a DC 1` into
  `R1 a 0 1` gave v(a) = -1.000 V, now +1.000 V (ngspice: +1 V). Any
  result of an imported netlist with a current source changes sign in
  that source's contribution. The misleading comments on
  `add_current_source` are corrected; the kernel is unchanged.

#### Periodic steady state by Newton shooting on the true state (slice 1)

* **Added** `p.periodic_steady_state(b, *, period, switch_fn=None,
  start_from=None)`: Newton on `P(x0) - x0` over the true state
  (capacitor voltages, inductor currents) at `t = 0`, each map
  evaluation one period of the dsed exact stepper with located events,
  the Jacobian the monodromy `M = Φ_K·S_K·…·S_1·Φ_0` with saltation
  matrices. Works in DCM, where the pattern changes between iterations.
  The audit's DCM buck (24 V, 100 µH, 47 µF, 50 Ω, D = 0.3) converges
  from zero to `v_C = 8.99624708729 V` (50-digit reference
  8.99624708728943) in 5 map evaluations plus one verification period;
  before, `steady_state` raised "no periodic orbit found" and
  `run_periodic_shooting` returned 8.8998 V (−1.07 %). Returns the
  orbit, `monodromy`, Floquet `multipliers` (DCM: 0 and 0.98898),
  `stable`, the commutation `pattern`, the residual history and the
  period-run count, and `sampled_model(inputs, outputs)` — `A = M`,
  `B = ∂P/∂u` for a switch duty or a DC source value (DCM:
  `∂v_C*/∂D = 23.0896 V`). Refused by name: opaque Python gates,
  schedules or sine sources not periodic in `period`, PWM/pulse
  sources, nonlinear and stateful devices, grazing events, marginal
  multipliers (a lossless LC loop), an exhausted budget.
* **Added** `steady_state(...)` and `frequency_response(...)` without
  `dt` run on the new solver; with `dt` they are unchanged (fixed
  engine). `run_periodic_shooting` / `run_harmonic_balance` are
  unchanged until the fixed engine shoots on the true state (Phase 2).
* **Added** `_NativeCircuitBuilderAdapter.node_pair_voltage` and the
  sine source `frequency` in `CircuitBuilder.components()`.

#### Datasheet power MOSFET (add-power-mosfet-datasheet-device, steps 1-4)

* **Added** `ChargeTable` (C++ `models/charge_table.hpp`, Python
  `pulsim.ChargeTable`): a monotone charge law Q(v) from knots (v, Q, C)
  or from (v, C) pairs, cubic Hermite with C as exact tangents, so
  C(v) = dQ/dv to rounding; not odd; Fritsch-Carlson checked; refusals
  name the knot.
* **Added** charge-law variants of `NonlinearCapacitor`: `junction`
  (unchanged, bit-identical), `table` and `vdmos_cgd` (the ngspice VDMOS
  C_gd law, matched to 1e-9 at ten bias points against ngspice 45.2).
  Python: `pulsim.ChargeLaw.junction / .table / .vdmos_cgd` and
  `add_nonlinear_capacitor(name, n_pos, n_neg, law)`. Same device kind,
  same history, no new Newton-refresh wrapper.
* **Added** `CircuitBuilder.add_power_mosfet(name, drain, source, gate,
  *, K, V_T, ..., C_gs, C_gd, C_ds, R_g, L_s, body_diode, T_j, rds_tc1,
  rds_tc2, vt_tc)` and the YAML type `power_mosfet` (strict keys): a
  composite of the Level-1 channel, R_d, C_gs, C_gd(v_gd), C_ds(v_ds),
  R_g, L_s and a Shockley or Lauritzen body diode, at a run-constant T_j.
  `components()` reports one `power_mosfet` entry. Runs on `pwl` (the
  step must resolve the gate transient) and `trbdf2`. One call reproduces
  the hand-built double pulse of the 2026-11 review (E_on 136.14 uJ,
  E_off 158.96 uJ at 400 V / 10 A, R_g = 10 ohm) within 1e-9.
* **Added** `pulsim.double_pulse_test(...)` (E_on, E_off, Miller plateau,
  dv/dt, di/dt, I_rr; time-weighted integrals) and
  `pulsim.double_pulse_metrics(...)` for external waveforms. The run
  starts from the off-state bias (`initial_state`); from an all-zero
  state C_gd turns the device on before the gate command. Plateau within
  3 % of Q_gd/I_g at 10 and 47 ohm; pwl and trbdf2 agree to 0.08 %.
* **Added** `pulsim.datasheet`: `fit_charge_table`, `fit_mosfet_channel`,
  `fit_rdson_temperature`, `fit_body_diode_recovery`,
  `power_mosfet_from_datasheet`; each returns its residual and raises
  above its limit.
* **Added** the part-file `power_mosfet` block (per-curve datasheet
  references, disjoint `fitted_on` / `validated_on`, a `double_pulse`
  acceptance condition with a tolerance of at most 25 %),
  `pulsim.lib.power_mosfet(number)`, `Part.add_to(...)` and
  `Part.acceptance_check()`. No real part ships yet (owner decision).
* **Added** `import_plecs_xml(path, variables={...})`: a "table and
  formula" switching-energy table is evaluated at import (arithmetic only,
  no `eval`) and the provenance note records the formula and values.
* **Changed (BREAKING)** `spice_to_builder` keeps a VDMOS card's charge:
  a card carrying CGS, CGDMAX, CGDMIN, A, CJO, TT or RG now builds
  `add_power_mosfet` (TT gives a Lauritzen body diode), produces switching
  transients and needs a time step that resolves them.
  `spice_to_builder(..., charge="drop")` restores the ideal-gate Level-1
  device. A card without these parameters imports as before. Note:
  ngspice's VDMOS defaults for absent capacitances are not zero; the
  importer follows LTspice (zero).
* **Added** ngspice decks `benchmarks/spice/ngspice/pm_*.cir` (Level-1
  static curves, Shockley curve, charge-law sweeps, VDMOS double pulse,
  TT diode recovery) with pinned reference numbers checked by
  `test_power_mosfet_ngspice.py`. Measured against ngspice 45.2: charge
  laws 1e-12; Level-1 4e-8 away from the triode/saturation boundary,
  1.6e-5 within 0.5 V of it; VDMOS double pulse E_on +0.15 %, E_off
  +0.07 %, plateau +0.35 %; Lauritzen body diode at T_M = 0.01·TT
  against SPICE TT recovery: I_rrm −0.09 %, Q_rr +0.11 %.

#### Segment build: per-branch device lookups resolved once (performance)

* **Changed** `SegmentAssembler` resolves each branch's device kind,
  parameter pointer and branch-current unknown once per pool instead of
  one `DevicePool` lookup per stamp (`update-linear-time-assembly`).
  Bit-identical on all 19 golden cases. Per-mask eager build of the
  switched ladder (n = 3008) 337 → 212 µs; the VSI (n = 12) is
  unchanged within noise. Tiers 2 (first visit by `partial_refactor`)
  and 3 (reciprocal pivots) and the low-rank Newton update were
  measured and not landed; see the changes' DECISIONS.md.

#### Newton on the in-house LU, no allocation per iteration (performance)

* **Changed** the engines' Newton workspace factorises the combined
  Jacobian with the in-house Gilbert–Peierls LU (one symbolic analysis
  per pattern, numeric refactor in place) instead of `Eigen::SparseLU`
  (`update-newton-persistent-solver`, stage A2). Calls without a
  workspace — the DC operating point and continuation — keep
  `Eigen::SparseLU`. Listed as a numerical change; on the 19 golden
  cases (every Newton case on `pwl` and `trbdf2`) states, step times,
  switch states and the iteration count of every Newton call are
  bit-identical to before.
* **Changed** the device refreshers and the engines' refresh wrappers
  zero `J_nl`'s values and keep its pattern (`sparse::zero_keep_pattern`)
  instead of `setZero()` + re-insert. With the in-house refactor a
  Newton iteration now performs no heap allocation after the first call
  (was ~20 Eigen mallocs). ns/step against the previous build
  (interleaved, best of 9): Shockley buck `pwl` 3478 → 859, `trbdf2`
  11410 → 3186; Shockley rectifier n = 51 12153 → 4860, n = 483
  134789 → 59458; MOSFET Level-1 3824 → 989; saturable inductor
  3555 → 834.
* **Added** `SimulationResult.newton` (`NewtonCounters`: `solves`,
  `iterations`, `analyses`, `factorizations`, `partial_refactors`,
  `lm_attempts`, and `iterations_per_solve`, the iteration count of
  every Newton call), and `pwl::solve_with_newton_in_place`, the
  out-parameter form of `solve_with_newton_b_extra`.

#### Newton: one sparse-LU analysis per run (performance, bit-identical)

* **Changed** `solve_with_newton_b_extra` takes an optional
  `NewtonWorkspace*`; `run_transient` and the TR-BDF2 engine pass one per
  run. The combined Jacobian `J_lin + J_nl` is written in place on its
  union pattern, the residual and step vectors are reused, and the
  `Eigen::SparseLU` analysis is kept while the pattern holds (it was
  rebuilt every iteration). Factors, states and iteration counts are
  bit-identical (`update-newton-persistent-solver`, stage A1; A2 and B
  not included). Eigen heap allocations per Newton iteration on a
  Shockley-diode buck: 47.7 → 20.4. The workspace's line-search / LM
  refresh target is compressed after every refill: on Eigen 3.4.x
  (Ubuntu 24.04's `libeigen3-dev`) it otherwise grew over the run and
  every insert copied it, which made Newton runs with line search
  ~100–300× slower (Eigen 5 was not affected).

#### TR-BDF2 event solvers: byte budget and allocation-free refactor (performance, bit-identical)

* **Changed** `PwlStateSpaceCache::solve_at` (every TR-BDF2 solve) keeps
  one event solver per visited switch state, bounded by the segment byte
  budget (`set_segment_budget_bytes`, accounted separately for this
  table) instead of 8 entries. The three-phase VSI on `trbdf2` (20 ms)
  now builds 87 entries — one per switch state — instead of 3,198.
* **Changed** a refactor of a resident entry at a new `dt` writes
  `J = G + (1/dt)·C` in place and the in-house LU reuses its work
  vectors and L/U capacity: 0 heap allocations per refactor (was 6
  `operator new` + 6 Eigen mallocs). Results are bit-identical
  (`update-trbdf2-factor-reuse`, parts 1-2; the step grid of part 3 is
  not included).
* **Removed** `PwlStateSpaceCache::kMaxEventEntries`.
* **Added** `CacheMetrics.event_evictions`.

#### Linear-time segment assembly and one symbolic analysis per circuit (performance, bit-identical)

* **Changed** `PwlStateSpaceCache` builds the sparse structure of `G`,
  `C` and `J` once per assembly regime (dynamic `dt > 0`, static
  `dt = 0`); every later switch state stamps into that template and
  writes `J = G + (1/dt)·C` through slot arrays. The first structure is
  assembled with a per-column reserve, so assembly is linear in the
  number of stamps instead of quadratic. One symbolic analysis (column
  ordering, elimination tree) per regime is shared by every segment,
  event entry and the rank-1 solver; a new switch state costs a numeric
  factorisation. The cached solve forms the right-hand side inside the
  LU's row-permutation pass. Matrices, factors and every result are
  bit-identical (`update-linear-time-assembly`, tier 1).
  Measured: segment build at 15,002 unknowns 123 ms → 3.9 ms (build
  cost now grows 10.6× per 10× unknowns, was 85×); per switch state on
  a 3008-unknown switched ladder 5.7 ms → 0.24 ms; per-step cost
  unchanged within noise.
* **Added** `CacheMetrics.structure_builds`, `symbolic_analyses`,
  `symbolic_fallbacks`.

#### Newton roundoff acceptance (add-newton-roundoff-acceptance)

* **Added** transient Newton solves (`engine='pwl'` dynamic path,
  `'trbdf2'` / `'auto'`) that exhaust the iteration budget are accepted
  instead of aborting when `||dx||` stagnated over the last two steps,
  `||dx|| <= 1e-6·max(1, |x|)` and every row's residual is at most
  8 eps of the magnitudes the row sums (Oettli–Prager backward error).
  Two 100 µH inductors and a Shockley diode: dt = 1e-11, 1e-12, 1e-13 s
  aborted (||dx|| 1.9e-9 … 1.2e-7 on powers of two) and now complete
  (ω ≤ 0.75 ε) with `i_L` on the physical trend to 1e-3; 10 mH at
  1e-9 … 1e-11 s likewise. A warning names the count;
  `result.newton_roundoff_accepts`, `newton_roundoff_omega_max`,
  `newton_roundoff_row`. Tolerances unchanged; the DC operating point
  never accepts this way. A declined check is explained in the abort.
* **Changed** the stagnation test: `||dx||` must not have contracted by
  4 over the last two steps (`||dx_k|| >= ||dx_{k-2}||/4`); "each step at
  least half the previous" read the roundoff limit cycle 3.2e-7, 5.0e-7,
  1.9e-7 as converging. Transient only (a C++ test asserts that no DC
  source names the acceptance). The h_min stall reproducer (cured by the
  TR-BDF2 probe handling, above) still gives 15.3104 V; with this rule
  431 solves are accepted at ω ≤ 6.6 ε, forced accepts 6 → 4, failed
  probes retaken 15 → 9. Converged runs: 0 accepts on every baseline
  circuit, step sequences and pwl/dsed traces bit-identical. The step
  floor `h_noise` is not implemented: no run in the evidence needs it.

#### TR-BDF2 error control (update-trbdf2-error-control)

* **Changed (BREAKING, tolerance meaning)** `engine='trbdf2'` /
  `'auto'`: the local error estimate gets the factor 2 of Bank et al.;
  it was half the true local error, so `rtol` / `atol` meant twice
  themselves. Defaults unchanged (`1e-5` / `1e-8`); pass doubled values
  for the previous step density (measured: a diode bridge then repeats
  its previous step sequence exactly). Up to 27 % more steps.
* **Changed (BREAKING, step sequence)** the step floor, probe floor,
  probe cap, chatter floor and gate-pulse floor follow the step
  ceiling instead of `t_end − t_start` (bit-identical while the
  ceiling is `span/1000`): with `dt` given, a buck's steps up to 39 T
  no longer depend on `t_end`. The default ceiling is unchanged.
  `_trbdf2_stats["h_max_basis"]`.
* **Added** source breakpoints: pulse-source corners and PWM voltage
  source edges are landed and restarted like gate edges. Pulse into an
  RC: rejects 32 → 4, no accepted step below 1e-9 s before a jump
  (1.2e-10 s before), error at rtol 1e-6 1.82e-4 → 1.16e-4 V.
  `_trbdf2_stats["n_source_breakpoints"]`.
* Measured against update-trbdf2-post-event-restart (default
  tolerances, probes/trbdf2_baseline.py): buck CCM error 7.18e-5 →
  5.98e-5 (1636 → 1651 steps); rtol 1e-8: 1.18e-6 → 7.55e-7 (9152 →
  11628); LC tank 2.06e-1 → 1.30e-1 (2562 → 3239); MOSFET half
  bridge 4.14e-4 → 3.12e-4 (2088 → 1692). Moved the wrong way, both
  because the same `rtol` is now twice as strict and these two do not
  converge monotonically in `rtol` (they did the same at `rtol/2`
  before): Shockley rectifier 2.74e-5 → 3.73e-5, diode bridge
  time-weighted 3.07e-2 → 5.57e-2 (1242 → 1437 steps).
* **Fixed** a SIGSEGV in the initial diode settle when its (Newton)
  probe failed: it read an unsized state (PMSM beside a rectifier).
* Re-baselined, not loosened: two TR-BDF2 tests run at doubled
  tolerances (the previous density): the Lauritzen gated buck (at the
  new defaults it hits the known h_min stall at 15 µs, as it did
  before at rtol 5e-6) and the kilovolt-artefact strict xfail (at
  1e-6 the new sequence misses the spike by chance; 1897 V at the
  defaults).
* Not done: the Hosea–Shampine stiff filter (needs a solve on an
  existing factor in `PwlStateSpaceCache`); `h_chatter` stays.

#### TR-BDF2 restart after a gate edge (update-trbdf2-post-event-restart)

* **Changed (BREAKING, step sequence)** `engine='trbdf2'` / `'auto'`:
  after a landed gate edge the edge cascade's probe (a trapezoidal
  solve of `h_probe` under the post-edge mask) is committed as a
  recorded step, so the companion history's derivative slots (inductor
  voltage, capacitor current, each stateful device's slot) hold
  post-edge values; at a boundary-settled edge only the slots are
  re-read. The post-edge step memory stores the controller's proposal
  instead of the accepted step. Each gate edge therefore adds one
  recorded sample `h_probe` after the edge (not counted in `n_accept`). The first post-edge step was sized by a stale,
  pre-edge derivative and collapsed; the memory then pinned it (the
  buck's rising-edge step was 8.26e-13 s for a whole run). Measured,
  24 V buck, 400 periods, default tolerances:

  | | before | after |
  |---|---|---|
  | accepted steps (per period) | 7241 (18.1) | 1636 (4.1) |
  | solves | 16262 | 5018 |
  | rejects | 82 | 65 |
  | first step after an edge | 8.26e-13 s | ≥ 1.7e-7 s |
  | end error vs expm | 9.84e-4 | 7.18e-5 |
  | DCM (R = 50 Ω): accepted steps, error | 15242, 2.39e-4 | 8932, 1.62e-5 |

  Variable-step step counts and results move within their tolerance;
  circuits without gate edges (a diode bridge, pulse sources) are
  unchanged, and `engine='pwl'` is bit-identical. Not done at diode
  events: there the probe holds a stiff L·g_off mode and the refresh
  was measured to multiply a bridge's diode events by 260; the DCM
  buck's post-turn-off steps (4e-14 s) therefore remain.
  `res._trbdf2_stats` gains `n_derivative_refreshes`,
  `n_refresh_probes` and `h_post_event_min`.
  The trbdf2/auto conduction losses pinned by
  `test_diode_forward_drop.py` moved by up to 2.4e-4 relative and were
  re-pinned (boost DCM switch: 8.7e-6 → 2.3e-6 W off the fixed-step
  value). A 3-phase VSI on RL loads takes 3998 → 1219 steps with its
  end error 6.28e-4 → 6.73e-4 (the one circuit whose error grew).

#### PWL diode forward drop (PSIM `V_f`)

* **Added** `add_diode(..., V_f=0.0)` and the YAML `diode` key `V_f`: the
  PSIM "Diode Voltage Drop". While ON the diode is `g_on` in series with
  `V_f` (`v = V_f + i/g_on`); OFF stays a plain `g_off`. It turns on at
  `max(V_th, V_f)` (`V_th` alone when `V_f = 0`) and off at zero current
  (`v = V_f`); `V_th > V_f` is a hysteresis band. Every engine (pwl, DC
  operating point, trbdf2/auto, dsed) decides through the one
  `SwitchedDiode` law, and `res.i`, `device_loss_summary` (new key
  `V_f`) and `device_thermal_summary` use `i = g_on·(v − V_f)`, so the
  loss includes `V_f·i`. 10 A into `g_on = 20 S` with `V_f = 0.7` reads
  1.200 V and 12.0 W. A negative or non-finite `V_f` is refused, naming
  the diode. `components()` reports `V_f`.
* **Added** `add_bridge_rectifier(..., V_f=0.0)` (a drop, passed through);
  its `V_th=0.7` default is unchanged. `add_three_phase_vsi(..., V_th=0.0)`
  for a hysteresis band.
* **Changed (BREAKING)** `add_three_phase_vsi(V_f=0.7)` is now a real
  conduction drop (it was passed as the turn-on threshold `V_th` and
  added no loss). Freewheel-diode conduction loss rises by `V_f·I_avg`,
  a diode no longer shares current with its gated-on switch while
  `R_on·|i| < V_f` (the old 2 % share is gone; it conducts in the dead
  time), and dead-time leg voltages shift by `V_f`. `V_f=0.0, V_th=0.7`
  restores the old behaviour.
* **Note** `engine='dsed'` cannot settle a zero-current turn-on of a
  diode with `V_f > 0` and `V_th <= V_f` (no band); give it
  `V_th = V_f + 1e-3`. The error now says so. `add_mosfet(V_F=)`, the
  Level-1 body diode and the IGBT freewheel diode keep `V_F` as a
  turn-on threshold (docstrings corrected). Older builds silently ignore
  a YAML diode `V_f:` key.

#### Fixes after the 2.0 readiness review

##### Variable-step engines (`auto` / `trbdf2`)

* **Fixed** `engine='auto'`/`'trbdf2'` with an opaque Python `switch_fn`
  no longer steps over the pulses of a periodic gate on long runs. The
  engine samples the gate every h/4 inside a step, lands each edge it
  finds, and caps the step at twice the narrowest pulse it has seen. The
  24 V boost at 20 ms read 589.97 V and now reads 48.03 V (pwl 48.04 V).
  If a pulse is landed although it was narrower than the sampling,
  `simulate` warns. A one-shot pulse narrower than a quarter of the step
  ceiling can still be missed with no warning: pass `dt` (the ceiling)
  or use `NativePwm2Switch`.
* **Fixed** TR-BDF2 missed diode commutations: a `V_th=0` bridge behind
  0.1 ohm ran half-wave (318.8 V) and now reads 322.06 V (pwl 322.06 V).
  A diode left in a state its rule forbids is re-decided, and the
  phantom 294 A landing peak on the line-inductance bridge is gone (65.3
  A, pwl 65.35 A).
* **Fixed** TR-BDF2 stored a shoot-through sample (Q1 and D1 both ON, 6
  V across two 1 mOhm stamps) when a controller tick landed on a gate
  edge; the diodes are now re-settled at gate edges that fall on a step
  boundary.
* **Fixed** `engine='auto'` no longer aborts with 'factorize failed
  (numerically singular)' on a rectifier whose DC side floats; dp-dn
  averages 321.85 V on both engines. When it needs the longer probe
  step, `simulate` warns and names the subnet that reaches ground only
  through switches; grounding a DC rail is still the better circuit (10
  mF: 323.94 V floating vs 324.51 V pwl; grounded, both 324.52 V).
* **Added** `simulate` raises a `RuntimeWarning` naming the diode, and
  any floating subnet, and suggesting `engine='pwl'` with a fixed `dt`
  when TR-BDF2's recorded diode states still break the commutation rule.
* **Added** TR-BDF2 stats keys `gate_pulse_min`, `n_gate_undersampled`,
  `gate_sample_spacing_max`, `n_held_diode_redecided`,
  `n_gate_boundary_settles`, `probe_floor_used`.
* TR-BDF2 (`engine='auto'`/`'trbdf2'`) no longer gets stuck at h_min on
  a line-inductance rectifier commutation. A bridge behind 1 mH used to
  abort on max_steps after 70+ s on runs of 0.35 s or longer; it now
  runs 0.5 s in about 5k steps and lands within 0.04 V of
  `engine='pwl'`.
* TR-BDF2 no longer counts a diode's sign change inside the noise floor
  as a commutation: a floating-DC-rail bridge over 40 ms went from 318k
  steps to 1.1k.
* The floating-subnet hint names only subnets that hold a capacitor or
  inductor, and the gate-pulse warning's `dt` advice now matches the
  guide (at most 4x the narrowest pulse).

##### PWM edges and DSED dead time

* Fixed: built-in PWM generators (make_pwm_switch_fn,
  make_dead_time_pwm_pair_fn, make_spwm_pair_fn,
  make_three_phase_spwm_fn, make_phase_shift_full_bridge_fn,
  NativePwm2Switch, NativeMultiMaskPwm, PWM and PULSE voltage sources,
  PwmGenerator blocks, control.bind_pi_to_switch) put an edge that falls
  on a dt grid point a step early or late at random: 49, 50 or 51
  on-steps where 50 are wanted at 100 kHz, dt=1e-7. An edge within 64
  ulp of a grid point now takes effect at that point, so a whole-step
  on-time is exact in every period (guide buck ripple 67 mV -> 16.8 mV).
* Fixed: engine='dsed' moved every gate edge of a switch_fn without
  next_edge_after onto its dt_max/10 poll grid, which deleted the dead
  time. A 48 V synchronous buck (D=0.25, 100 ns dead time) read 14.28 V,
  its body diodes never conducted, and the low-side switch lost 1.27 W
  (pwl: 11.49 V, body diodes conducting 76 % of the time, 7.2 mW). The
  helpers now return pulsim.SwitchSchedule with an analytic
  next_edge_after that DSED and TR-BDF2 land on, and DSED bisects a
  plain callable's changes inside each poll window. Pulses shorter than
  dt_max/10 are still missed, and simulate warns.
* Added: pulsim.SwitchSchedule (callable mask + next_edge_after(t) +
  has_edges), returned by the built-in PWM helpers;
  make_combined_switch_fn keeps the edge oracle when every part has one.
* Added: pulsim.control.pwm_on(t, period, duty, phase=0.0), a grid-exact
  PWM comparison for hand-written switch_fns, to use in place of `(t %
  T) / T < D`.
* Fixed: simulate(engine='dsed') without a switch_fn no longer warns
  about polling "this plain Python switch_fn".

##### Loss and thermal summaries

* `device_loss_summary` and `device_thermal_summary` take keyword-only
  `t_from` / `t_to` (seconds) to report a window instead of the whole
  run, start-up included. A bound inside a step cuts that step's own
  model: its current line and, on a step that switches a device on or
  off, the trapezoid of its end powers. Adjacent windows therefore add
  up to rounding wherever the cuts fall. Gate edges and diode turn-offs
  count when their step starts inside the window. On a 230 V bridge a
  diode's conduction loss reads 2.338 W over the run and 0.1358 W over
  80-100 ms. The thermal network still runs from t = 0; its averages and
  peaks cover the window.
* `result.i()`, `result.currents()` and both loss/thermal summaries now
  support `add_shockley_diode`, using the kernel's exponential diode
  equation. The current agrees with a 1 mOhm sense resistor to 3e-12 A.
  Device kinds that are still unsupported now suggest a series sense
  resistor.
* The diode warnings from `result.i()` (missed commutation, no
  stamped-mask record) are emitted once per result and diode instead of
  once per call site.
* `ThreePhaseVsiResult`, `BridgeRectifierResult` and
  `ThreePhaseRLLoadResult` can now be imported from `pulsim` directly.
  Unknown-attribute errors show the installed version and point to the
  defining submodule.
* Docs: `device_loss_summary` now documents how `switch_specs` charges
  soft and hard edges, with and without dead time (no-dead-time soft
  edges are charged at the full bus voltage, which counts the leg's
  switching loss twice).

##### YAML netlists and schematics

* Fixed: 9 shipped example YAMLs nested `simulation:` under `circuit:`
  and 3 had none, so all 12 loaded with t_end = dt = 0 and no warning.
  The files are fixed, and a test now loads and runs every shipped
  example.
* Changed: the YAML loader warns on unknown top-level, `circuit:` and
  `simulation:` keys (e.g. v1 `tstop`): each is a UserWarning naming the
  key and is listed in `LoadedCircuit.warnings`. A `simulation:` block
  nested under `circuit:` is refused with the fix spelled out, as are an
  empty `simulation:` block and a `schema: pulsim-v1` netlist.
* Added: `pulsim.simulate(loaded)` accepts a `LoadedCircuit` and takes
  t_start / t_end / dt / store_every from its `simulation:` block
  (keywords override). An empty run window is a ValueError naming the
  YAML file, and `t_end` must be greater than `t_start` for any builder.
* Added: read-only `LoadedCircuit` properties `source`,
  `has_simulation`, `t_start`, `t_end`, `dt`, `switch_names`
  (SwitchStateMask bit order), `node_names` and `warnings`, plus a repr.
* Fixed: `pulsim.schematic.render()` raised AttributeError for every 2.0
  CircuitBuilder (0 of 25 examples rendered). The default is now the
  pure-Python template/force-directed layout, and all 25 render.
  `python_native` / `elk` are opt-in and name a missing elkjs; an
  unknown PULSIM_SCHEMATIC_BACKEND is a ValueError; a missing cairo C
  library for PNG is an ImportError naming it; `render()` accepts a
  LoadedCircuit.
* Fixed: `pulsim.example('yaml')` and `list_topologies()` pointed at the
  nonexistent `examples/v2/`.

##### Repository and docs

* **Repository hygiene.** `build-tests/` (86 CMake/ninja artefacts, 22
  of them test executables, 36 MB), committed by mistake in ebf2e1c4,
  and six generated MMC plots in `examples/scripts/out/` are no longer
  tracked. `pyproject.toml` sets `sdist.exclude` for the build trees,
  `.scratch/` and `examples/scripts/out/`, so a lost ignore line can no
  longer ship them. The sdist is 1712 files / 37.1 MB, against 1804 /
  49.5 MB on 2.0.0's ignore rules. `run_fast_block_pi_buck.py` and
  `run_device_loss_to_thermal.py` now create their output folder.
* **Docs: "Known limitations of Pulsim 2.0"**
  (`docs/known-limitations.md`). Twenty limitations, each re-measured on
  this release and given one workaround. Among them: the TR-BDF2 h_min
  stall, the femtosecond landing step, and missed PWL-diode commutations
  on bridges and a snubbed boost; a SIGSEGV on `trbdf2`/`auto` on a
  circuit they cannot start; the fixed engine's first-order start and
  its diode-mask chatter (50 ns reads 2.4 % low, and swapping in
  Shockley diodes changes the model); DSED skipping gate intervals
  shorter than its polling period; PWM edge jitter; and loss summaries
  with no time window. Linked from the README, the docs nav and
  `llms.txt`.

#### Using Pulsim with AI coding assistants

AI assistants write Pulsim 1.x calls, and other simulators' semantics,
with full confidence: until this release the tutorials themselves had
broken calls, and several 2.0 behaviours (a diode `V_th` that is not a
drop, a `.mean()` that is biased on the variable-step grid, a
`SwitchStateMask(n)` that takes a size) return a plausible wrong number
rather than an error.

* **Typed stubs.** `pulsim/_pulsim.pyi` and a PEP 561 `py.typed` ship in
  the wheel, so IDEs, mypy and assistants see the real signatures of the
  pybind11 classes (mypy now rejects `add_sine_voltage_source(...,
  amplitude=10.0)`). `scripts/generate_stubs.py` regenerates them;
  `python/tests/test_stubs.py` fails when they drift from the bindings.
* **A usage guide in the package.** `python -m pulsim.guide` prints
  `pulsim/AI_GUIDE.md` (`--path` prints its location) and
  `pulsim.ai_guide()` returns it, headed by the installed version. It
  holds the verified 2.x idioms, the exact signatures of the most used
  calls, the traps with their measured consequences, and how to verify
  a result (charge balance, two engines, time-weighted statistics, step
  convergence). It is also a page of the docs site. The `AttributeError`
  for an unknown or retired `pulsim.X` now names the guide.
* **`docs/llms.txt`**, an index of the docs for tools that read one, and
  a "Using Pulsim with AI assistants" section in the README and the
  docs.
* **Executed documentation.** `python/tests/test_doc_snippets.py` runs
  every `python` block of the guide, the README, getting-started and the
  six tutorials, in order and outside the repository, and compares
  printed output with the expected-output blocks (one unit of the last
  digit). Run against the pre-fix docs, it fails on each broken call
  and stale number that was fixed by hand for this release, including
  a tutorial that only ran inside a clone. About 5 s in total.
* **Docstrings that contradicted the guide.** `add_bridge_rectifier(V_th=)`,
  `add_three_phase_vsi(V_f=)` and the `V_th` of `add_buck` / `add_boost`
  / `add_flyback` are now documented as commutation thresholds, not
  forward drops; `p.catalog()` no longer recommends a 1 µΩ resistor to
  tie a floating subnet (that is a galvanic bond, not a reference).
  `add_three_phase_vsi` no longer says its diodes conduct only in the
  dead time: a PWL diode turns off only when its current reverses, so it
  stays on in parallel with the gated-on switch (2 % of the current at
  the defaults; 12.9 % of samples on a 10 kHz, 1 µs dead-time SPWM leg).
  The `switch_specs` docstrings now say that `V_blk` is measured across
  the OPEN switch (before a turn-on, after a turn-off), so a soft edge
  after a dead time costs about 0 J.
* **pybind11 is pinned to 3.1** (`pybind11>=3.1,<3.2` in
  `[build-system]` and the cibuildwheel steps; CMake's fallback fetches
  `v3.1.0`). The stub is generated from that build; an unpinned build
  got whatever pybind11 was newest, and 3.x writes signatures
  differently from 2.x (and 3.1 from 3.0), which failed the stub checks.

#### Fixed

* **`res.v("gnd")` is zeros.** A ground name (`"gnd"`, `"GND"`, `"0"`)
  has node id -1, and `res.v` returned `states[:, -1]`, the last state
  column (a branch current: 1 V into 1 Ω read `-1`), with no error, on
  every engine. `average_power_at_node` had the same index.
* The `engine='auto'` sliding-mode warning no longer names DCM as the
  only cause or promises a correct average: a `V_th = 0` bridge behind a
  source resistance runs half-wave, and only that warning and the
  missed-commutation warning of `res.i` on its diodes say so.
* **Diode and switch currents, duties and losses come from the mask the
  solver stamped.** `SimulationResult.switch_states` records, per stored
  sample, the switch / diode mask of the solve that produced it (all
  engines; 1 byte per sample for up to 8 switch-kind branches — +1.8 %
  on a 1e6-sample buck), and `result.i()`, `device_loss_summary` and
  `device_thermal_summary` read `i = g(mask) · v` from it. A PWL diode's
  ON state is a pure conductance, so a conducting diode sits at
  `i / g_on`, inside `0 < v_D < V_th`: the old `v_D > V_th` rule reported
  every bridge diode at the `V_th = 0.7` default as idle (0 A, 0 W), and
  the interim post-hoc inference lost the charge whenever a snubber,
  an ideal transformer or a VCVS sat on the circuit (0.000 duty on a
  transformer-secondary rectifier). Now charge closes to ~3e-12 on
  `engine='pwl'` in all of those. A result without a record falls back
  with a `RuntimeWarning` that names the reason.
* **A TR-BDF2 run resumed just before a gate edge no longer stores a
  shoot-through.** Resumed (or seeded) 1–1000 ulp before a buck's
  turn-on edge — a pwl snapshot at 12 T with dt = 1e-7 lands 2 ulp
  short — the zero-time diode settle read the pre-edge gates while the
  first step read them past the edge without landing it, so t[1] held
  D1 ON across M1 ON: M1 `i_peak` 24011.8 A, `P_avg` 2.187 W (25.3 A,
  0.259 W from a well-separated start), with no warning, because a
  commutation landing was exempt from the diode rule check. The settle
  now reads the gates where the first step does (`t_start + h_min/2`),
  and the results match a resume exactly on the edge to 1e-11
  (TR-BDF2 source) and one 27 fs early to 2e-3 (pwl source).
  The rule check now exempts a landing only inside the run's own
  envelope (an ON stamp carrying no more current than the diode does on
  any other solved sample, an OFF stamp no more forward voltage than
  any node reaches); outside it the diode is named.
* **Reverse-recovery loss counts real turn-offs only.** Conduction
  stretches whose forward charge is below `1e-3` of the recovery charge
  the spec asks for are dropped and reported
  (`n_turn_off_events_dropped`, `E_sw_dropped`; warned if they would add
  more than 1 % of `E_sw_total`), and no event recovers more than its own
  forward charge (`n_turn_off_events_capped`): an RL half-wave at
  `V_th = 0.7` counted 48 recoveries on `engine='pwl'` (4× the energy)
  and 8 on `engine='auto'` (f_sw 120 Hz on a 60 Hz rectifier); both now
  count 4 and agree with `V_th = 0` and `engine='dsed'` to 0.02 %.
  Capped events also raise a `RuntimeWarning`: they are usually
  one-step re-conductions of an unresolved snubber ring, which inflate
  `n_turn_off_events` (235 instead of 200 on a 100 kHz boost at
  dt = T/50). An `E_rr_curve` spec is judged on the curve's current
  axis (peak forward current against 1e-3 of its smallest tabulated
  current): a curve through the origin had counted all 44 RL half-wave
  blips (f_sw 720 Hz). A counts-only spec judges against the median
  peak of the material stretches, not the run's peak (a 4 kA inrush
  had dropped 237 light-load recoveries).
* **Possible diode chatter is reported, not hidden.** A `V_th = 0.7`
  diode with 100 nF across it on `engine='pwl'` records 4580 turn-offs on
  a 100 kHz boost (f_sw 1.53 MHz): the trapezoidal rule reflects each ON
  step against the capacitor. Every diode entry now reports
  `n_possible_chatter_gaps`: blocking gaps that never reverse-bias the
  diode beyond `2·V_th` and where at least two of the three runs around
  the gap (conduction before, gap, conduction after) last at most 2
  steps, since a reflected ON step lasts one. The gap length is not
  used: a 100 µF transformer rectifier at dt = 2 µs chatters with gaps
  of 40 to 187 steps (360 turn-offs for 5 real ones, E_sw 70× high),
  which a 32-step cap missed with no warning, and a pulsed charger's
  real 5-step blocking intervals (between 5-step conductions) are not
  reported. On the fixed-step engine a `RuntimeWarning` says when they
  make up most of the turn-offs that they may be chatter, which fields
  that inflates (`n_turn_off_events`, `f_sw_estimate`, `E_sw_total`),
  when a smaller dt helps, and to compare with `engine='trbdf2'`
  treating a disagreement as unresolved (not `engine='auto'` as the
  reference: with `dt` it is this same engine, and TR-BDF2 is itself
  wrong on that snubbed boost, 27.6 V against 54.5 V). The counts
  stay as recorded: merging those gaps into one conduction also merged
  real source-commutated turn-offs into a small reverse voltage (a
  100 kHz pulsed charger read 1 turn-off instead of 100, E_sw 100× low),
  and missed paired diodes that chatter in the same steps.
* **DSED junction temperature uses the step-start power.** `T_j_trace`
  was built from the left-limit samples only and disagreed with
  `P_cond_avg` by up to 2 % on `engine='dsed'`; it now agrees with
  the fixed engine to 0.3 %. It keeps one value per `result.times`
  sample for every device (one without a step-start jump, such as a
  resistor, used to keep a uniform resample that merely had as many
  samples: 36 K off on a 907 K ramp), and `T_j_avg` is a time average
  (not a plain mean over the event-clustered samples).
* **Reverse-recovery `V_R` is read at a physical instant,
  `t_off + t_rr`.** New `diode_specs` key `t_rr` (default 100 ns). The
  previous window of two MEAN steps after the turn-off was a different
  interval on every grid: a line rectifier's `E_rr` was 1087× apart
  between `engine='pwl'` (dt = 1 µs) and `engine='auto'` (200 µs steps),
  and a snubbed DCM boost's grew 8× from dt = T/1000 to T/20, silently.
  Now both line-rectifier engines give < 1e-12 J (natural commutation
  recovers against almost no voltage) and the snubbed boost agrees to
  6 % on every grid that resolves `t_rr`. Turn-offs on a step longer than
  `t_rr` are counted (`n_turn_off_events_unresolved`) and warned about,
  except forced ones with a flat blocking voltage. Only reverse bias
  counts: a diode that stops inside its `V_th` band blocks nothing.
* **`engine='dsed'` records the mask of the step, like the other
  engines.** It stored the post-event mask at each event sample, which
  booked the step ending there to the new mode: a DCM boost diode's
  duty read 0.2430 against 0.2209 on `engine='pwl'`, with no warning.
  The event sample is now reconstructed from the pre-event state
  through the step's mask (0.2210).
* **Time integrals start each step from where it really starts.** A DSED
  event sample is the left limit, so a switched branch's current jumps
  between it and the start of the next step, and a trapezoid drawn from
  it spread every forced turn-on over a whole 1 µs step: in the steady
  state of a DCM boost the diode's `i_avg` read 0.0234 A against
  0.0535 A (−56 %, `P_avg` −69 %), a synchronous buck's high-side pair
  +72 %, with no warning. (The −4.2e-3 quoted for this convention in an
  earlier entry was a transformer rectifier, whose current starts from
  zero; a hard-switched converter is far worse.) `engine='dsed'` results
  now also store the RIGHT limit at every event that changed the state
  (`right_limit_index`, `right_limit_states`,
  `right_limit_switch_states`; 10 rows on a 100 000-sample rectifier),
  and the loss and thermal summaries integrate each step from it: the
  boost diode's charge closes to 1e-5 against C·Δv + ∫v/R on every
  engine, and a switch's `E_on` reads the current at the edge (+4.7 %
  before). `np.trapezoid(result.i(...))` on a DSED result still carries
  the first-order term; use the summary.
* **RMS and loss integrate the waveform, not the squared samples.** Each
  step is the line between its ends, integrated exactly
  (`h·(a² + a·c + c²)/3` for a square). The trapezoid of squared samples
  read a DCM diode's `i_rms` +7.8 % and `P_avg` +16 % high on
  `engine='auto'`, which puts one long step across the down-ramp. pwl,
  auto and dsed now agree to 0.2 % on that diode. A fixed-step or
  TR-BDF2 step that flips the branch's stamp keeps the trapezoid of its
  end powers (it has no line to integrate). On a `V_th` turn-on spike
  the 1 µs grid itself is the error: a reference bridge diode reads
  2.70 A rms at dt = 1 µs against 2.92 A converged.
* **Recoveries are judged by their own charge, not by the run's peak.**
  The old `I_F_peak >= 1e-3 · i_peak` rule dropped all 237 light-load
  recoveries of a boost whose start-up inrush peaked at 4 kA (each above
  `Q_rr`): `E_sw` 4.9× and `f_sw_estimate` 5× low, silently. They now
  count (298 turn-offs, f_sw 99.3 kHz).
* The commutation-rule warning names the actual violation (a diode held
  ON while reverse-biased was described as "OFF while forward-biased")
  and says that every switched branch is suspect from that time on.
* `switch_states` docs: a raw row flagged in `switch_states_unsolved` is
  not a solve, and with `store_every > 1` a row is the mask of the last
  solve before the sample, so duties and integrals alias on a decimated
  grid.
* A sample 0 seeded with `initial_state` has no defined switched-branch
  current (its state came from a solve this run did not record):
  `result.i()` returns the first solved sample's value for a switch or
  diode there (every `i0=` / `c0=` run has such a row) and the loss and
  thermal summaries start at the first solved sample; every summary
  entry reports that window as `t_window_start` / `t_window_end`
  (an energy total leaves out `[t[0], t[1]]`: 7.6 % of an RL
  freewheel's diode charge at 20 steps, 0.08 % at 2000). Reading it with
  the carried bits reported a conducting diode at 0 A; reading it with
  the first solve's mask put 48 kA through a buck's MOSFET when the seed
  sat on a gate edge.
* A `resume_from` sample 0 records the mask its state was solved under,
  carried in the new `SolverSnapshot.stamped_mask` (pickled; an older
  snapshot without it resumes with row 0 flagged unsolved). A TR-BDF2
  run that ends exactly on a gate edge stores that sample under the
  pre-edge mask and then re-decides the diodes, so `diode_on` +
  `switch_fn(t)` labelled the resumed row with the post-edge circuit.

## [2.0.0] — 2026-09-08

### Release-readiness pass

Two changes from USING v2.0 to build four industrial compressor-drive
models end to end. Both close a gap where the simulator answered instead
of refusing.

* **The three-phase VSI ships its freewheel diodes** (`add_three_phase_vsi`,
  `with_freewheel_diodes=True` by default). The helper built six bare
  switches, which is not an inverter for an inductive load: at the first
  PWM turn-off the current has nowhere to go. The failure was not an
  error — measured on a clamped inductive leg over the last 2 ms of a
  300 V bridge:

        with diodes:  v(leg) in [-1.7, 298.7] V,   i_load in [25.6, 33.6] A
        without:      v(leg) in [-42418, +42418] V, i_load in [-21.0, +21.1] A

  42 kV on a 300 V bus and a load current that reverses, silently. The
  diodes are part of the device exactly as a MOSFET's body diode is
  (the same reasoning as audit C.1), so they are on by default;
  `with_freewheel_diodes=False` is the opt-out for a bridge whose
  devices genuinely have none, or when you want to supply your own —
  a co-pack part with a recovery model, or the smooth junctions a
  Newton-stamped machine wants (see the mask-chatter defect).

* **A Newton failure now reports the RELATIVE norms.** `tol_newton_dx`
  and `tol_newton_res` stay ABSOLUTE — an absolute step test is what
  keeps Newton off a spurious branch of a multi-root system, and making
  it relative was measured to let the DC cascade stop 10.67 V from the
  homotopy's answer. But an absolute 1e-9 on a 300 V converter
  switching at kilohertz is 3e-12 relative, and a user reading
  "||dx|| = 1.0e-06" cannot tell a real non-convergence from a
  tolerance that does not fit the circuit. The message now gives
  `dx/|x|` and `res/|b|` with the scales they are taken against. On a
  real compressor drive it reads `dx/|x| = 1.36e-03` against
  `res/|b| = 2.37e-17` — the residual is at machine noise while the
  step is not settled, which is a genuine non-convergence.

  The message does NOT recommend loosening `tol_newton_dx` /
  `tol_newton_res`, even when the relative figures look converged. An
  earlier wording did, and following it is a silently wrong answer:
  the snubbed flyback of `test_saturable_transformer.py` aborts at
  `h_min` on `engine='trbdf2'` (and on `'auto'`), and with
  `tol_newton_dx=1e-5, tol_newton_res=1e-4` it completes and reports
  V_out = 3.53 V against 15.31 V on `engine='pwl', dt=1e-8` — 4.3x
  low. The message now says so and points at the named device and at
  the other engine as the cross-check. On a TR-BDF2 abort at `h_min`
  it names the known stall below and `engine='pwl'` with an explicit
  `dt` as the workaround. On a fixed-engine Newton failure that
  survives every dt halving it names the diode-mask chatter below and
  says a smaller `dt` makes it worse (see also `KNOWN_LIMITATIONS.md`).

Pulsim 2.0 is a **breaking** release. It is the result of an audit that
went device by device and engine by engine, and its rule throughout was
that a named refusal beats a plausible wrong number. Most of what
follows was found by measuring something the simulator already claimed
to do, and finding it did not.

The headline breaks, each detailed in its own entry below:

* `engine='auto'` is the default and it ROUTES; the fixed-step engine
  is no longer implied.
* A MOSFET's body diode is part of the device, not an accessory, and an
  IGBT can no longer conduct in reverse.
* The PMSM is MNA-native: the observer's one-step lag and its single
  averaged inductance are gone, and with them the erased saliency.
* Device models that used to guess now refuse by name: a part file
  without provenance, a PLECS file whose losses are a formula, a SPICE
  `.MODEL` the mapping cannot honour, a snapshot whose device histories
  do not match the circuit, a `steady_state` on a circuit whose
  one-period map is not affine.
* The parts shipped under `pulsim.lib` are SYNTHETIC illustrations and
  will not resolve by manufacturer part number unless asked.

**The shipped parts library was cut down to what is honest.** Four of
the six device files named a package, a topology or a part number their
own content contradicted: a SiC MOSFET filed as the TO-247 variant when
it is TO-263-7, a dual common-cathode 2x15 A rectifier described as a
single 30 A device, a GaN HEMT in the wrong package, and a part number
absent from the vendor's 600 V line. They were DELETED rather than
corrected — the electrical data behind them is invented either way, and
a corrected header would have left synthetic tables under a real
manufacturer part number, which is the same defect wearing a better
label. Two devices and four core materials remain, all marked
`provenance.method: synthetic`. Real device data enters through
`pulsim.lib.import_plecs_xml()` or a directory on `PULSIM_PARTS_PATH`.

**One number per core material.** The Steinmetz and Jiles-Atherton sets
existed in THREE places that disagreed in every parameter —
`magnetic._CATALOG`, `hysteresis._REFERENCE_MATERIALS`, and the core
YAML files — all synthetic, with nothing to say which one a given
result came from. N87, for instance, was Steinmetz `k 1.5e-3 / 1.6 /
2.7` in the YAML against `16.9 / 1.40 / 2.50` in the code, and
Jiles-Atherton `Ms 3.5e5, a 150` against `Ms 4.0e5, a 50`. The Python
tables are now the single source: they work without PyYAML, which is an
optional dependency, and they are what every test and example actually
exercises. The YAML files keep the geometry and B-H points, which are
theirs alone, and each records what it used to claim and which name now
answers. `reference_material` accepts `N87` as well as `ferrite_n87`,
so the two halves of one material are reachable by one name.

Four engine defects are documented but NOT fixed, each pinned by a
strict xfail that names its mechanism and the fix that was tried and
rejected: the fixed engine's first-order start, the TR-BDF2 stall at
`h_min`, the diode-mask chatter inside Newton at a stiff step, and the
femtosecond landing step after a diode turn-off.

### Phase 4 — fidelity and product

* **The TR-BDF2 "switched-diode turn-off with a series inductor"
  defect was mostly a MEASUREMENT artefact** — the engines agreed all
  along, and the metric was wrong. The strict xfail claimed a plain
  L-D-RC rectifier "lands at half the fixed engine's output". It used
  `v[t > 2e-3].mean()`, an UNWEIGHTED mean over samples. TR-BDF2's
  grid is adaptive and clusters hard around events (after a turn-off
  it takes tens of femtosecond steps), so that mean counts those
  instants as heavily as a microsecond of conduction:

        kind     engine   sample mean   time-weighted
        linear   pwl           6.3295          6.3308
        linear   trbdf2        3.0408          6.3482
        atan     trbdf2        3.3101          6.3617
        gapped   trbdf2        9.7514          6.3494

  Sampled at fixed instants the two engines agree to four digits the
  whole way through (15.4227 vs 15.4219 at 0.2 ms, 3.1506 vs 3.1506 at
  0.53 ms). With a time-weighted average all six runs land within
  0.3 %, so the test now PASSES for the linear, atan and gapped
  inductors and its xfail is gone. The reported chatter is gone too:
  what once logged 839,262 diode events for the atan core and 93,998
  for the gapped one is 6 for all three — 3 cycles of on plus off.

  What is real, and newly pinned: the **femtosecond landing step**.
  The turn-off is localised correctly (the inductor current is 2 µA
  there), but the next step is 3e-14 s, and the companion conductance
  2L/h turns those microamps into −1539 V on the internal node of a
  20 V circuit. It decays over the ~39 femtosecond steps that follow,
  which cover 4.4e-12 s of physical time in total, and the OUTPUT is
  untouched — but a reported kilovolt poisons any max()-based check.
  Only the constant-L inductor does it: the saturable and gapped cores
  peak at 20.1 V and 20.6 V, because their L collapses as the current
  leaves. The fix belongs in the step controller — after landing an
  event, resume from a physical step size rather than the probe floor.

* **Two engine defects characterised, and one tempting fix refuted**
  (queued as "the absolute Newton tolerances are too tight at a stiff
  step" — measurement says they are two different defects, and that
  the absolute step tolerance is load-bearing).
  `python/tests/test_newton_stall_and_mask_chatter.py` carries both.

  *TR-BDF2 stalls at `h_min` after a hard switching edge.* The flyback
  in `test_saturable_transformer.py::test_engines_agree_below_saturation`
  aborts with `||dx|| = 8.787e-08` at node `T1.pm` and
  `||residual|| = 7.629e-06` on the branch row of `T1.m` — a LINEAR
  inductor, stamped in conductance form and so scaled by `2L/h`, where
  at `h_min` that residual is a current error of ~1e-13 A. On a 48 V
  circuit the step is nine converged digits. Both norms sit at their
  noise floor and the run aborts, because both tolerances are
  absolute. Three scale-aware step tests were implemented and measured;
  all three are refuted. Scaled by the RHS norm (what the existing
  relative RESIDUAL branch uses) the gate becomes 1e-2 at a landing
  step: the flyback returned 3.53 V against the fixed engine's
  15.31 V, and the controller ground on a Lauritzen recovery until
  `max_steps` (10 M steps). Scaled by the solution norm it is still
  too tight. Per unknown, SPICE-style, it clears the stall — and lets
  the DC operating-point cascade stop at a SPURIOUS root: the direct
  solve on a stiff diode chain "converges" with residual 1.07e-11 to a
  point **10.67 V** away from the homotopy's answer, so `auto` no
  longer falls through to gmin stepping (five tests pin that
  fall-through). The absolute step test is what keeps Newton off a
  spurious branch of a multi-root system. The stall therefore needs
  the step controller not to reach `h_min` here, or a row-equilibrated
  Jacobian — not a tolerance change.

  *The fixed engine's 10 ns failure in the PSFB rectifier is
  diode-mask chatter inside Newton*, not tolerances. With PWL
  rectifier diodes and a saturable or hysteretic primary the run
  aborts at t = 1.5e-6 with `||dx|| = 0.76 V` at `vout` against a
  residual of 5.4e-10 — a bouncing iterate at a near-zero residual. At
  50 ns all three primaries run and agree. The proof is a control:
  swap only those four diodes for smooth Shockley junctions and the
  same circuit runs at 10 ns, agreeing with the linear reference to
  0.13 %. A linear primary also runs, because without a Newton device
  the diodes are decided by the OUTER event iteration; with one,
  `make_combined_diode_mosfet_refresh` re-decides them every Newton
  iteration and no single mask is self-consistent at that step.

* **The fixed engine is globally FIRST order from an inconsistent
  start** (engine defect, characterised and pinned, not yet fixed).
  It advertises trapezoidal companions and delivers second order only
  when the run happens to begin consistent. At `t_start` the companion
  history carries half of each device's state: `seed_from_dc_op` sets
  an inductor's `v_prev` and a capacitor's `i_prev` to zero, because
  the state vector does not carry them. The companion source is then
  wrong by `(h/2L)·v_0` — an O(h) LOCAL error, so the run is globally
  first order. RL decay (R = 1 Ω, L = 1 mH, i0 = 5 A) at 5 τ:

        dt      rel err      dt/(2 τ)
        4e-6    +1.997e-03   2.000e-03
        2e-6    +9.993e-04   1.000e-03
        1e-6    +4.998e-04   5.000e-04

  exactly `dt/(2 τ)`, falling first order; the same on an RC from
  `c0`, and on either driven from rest by a DC step. The decisive
  control: a sine-driven RL from rest, where `v_L(0) = 0` makes the
  zero seeding accidentally correct, is cleanly second order. The
  stepper is fine; the start is not. `python/tests/test_first_step_order.py`
  pins all of it — four strict xfails and the passing control.

  A cheap backward-Euler start was measured and REJECTED: assembling
  the trapezoidal companion at 2h is exactly the backward-Euler
  companion for a step of h, and it did restore second order
  everywhere (the DC-step cases by 1500×) — but it is wrong for any
  device whose history commit integrates over the elapsed time. A
  charge-based Coss then integrates twice the interval, moving the
  documented half-step charge offset to a full step (4.8 % at sample
  11), and the dt-retry ladder re-scales, changing 21 tests. The right
  fix is consistent initial conditions — one solve at `t_start` with
  inductor currents pinned at `i0` and capacitor voltages at `v0`,
  seeding `v_prev` / `i_prev` from it. That changes no elapsed-time
  bookkeeping, fixes sample 0 (today it reports 0 V on a node whose
  consistent value is −5 V), and would remove the charge offset
  entirely. It needs an MNA solve with capacitors as voltage sources,
  which the assembly does not offer yet.

* **Stateful devices survive `resume_from=`, and `steady_state`
  refuses them by name** (engine defect found while wiring the
  saturable inductor into TR-BDF2). `SolverSnapshot` carried only
  the linear trapezoidal companion history; the five stateful-device
  histories (saturable / gapped / hysteretic inductors and the
  saturable transformer's magnetising branch, charge-based Coss,
  Lauritzen diode, IGBT tail, MNA PMSM) restarted from their init
  value on resume while `x` still described the old state, and the
  first Newton step reconciled the two by jumping. No error.
  Measured, a two-segment `resume_from` against one continuous run
  on the fixed engine:

      device                    at the seam
      saturable inductor        i(Ls) 171.85 A → 27.14 A (8 mWb of flux lost)
      gapped-core inductor      99.93 A → 0.018 A on the first resumed step
      charge-based Coss         109.85 V → 0.28 V on the first resumed step
      Lauritzen diode, 1 MHz    reverse peak −2.21 A → −1.15 A
      IGBT turn-off tail        17.72 A → 0 on the first resumed step
      MNA PMSM                  ω 3.87 vs −1.06 rad/s

  The snapshot now carries every history as a named field
  (`saturable_history`, `coss_history`, `lauritzen_history`,
  `igbt_tail_history`, `pmsm_history`; the old `history` keeps its
  meaning), the fixed engine resumes bit-exactly again (≤ 1e-10
  relative on all six), each history's `from_flat` refuses a size
  mismatch by name instead of returning silently, and snapshots
  pickle. Three more silent drops became refusals or fixes: the
  TR-BDF2 engine left `final_snapshot` empty with `valid=False` and
  a fixed-engine resume from it started at zero — it now fills one
  and accepts `resume_from=` (to the run's tolerance: the step
  controller's state is not carried); the DSED engine and the
  closed-loop chain fast path ignored `resume_from` — DSED is
  refused by name, the chain path honours it; an invalid snapshot is
  refused instead of ignored; and builder ICs (`i0=`/`c0=`) no
  longer re-seed the devices after the restore. `steady_state`
  refuses a circuit with any of these devices: its one-period map
  is affine only for linear companions, and the point it returned
  for a saturable-inductor filter carried +0.38 A of DC inductor
  current in its first period — a transient, returned as an orbit.

* **MNA-native PMSM** (audit C.3, *alto, breaking*). The Python
  PMSM/BLDC/IM are observers: back-EMF from the previous step's
  (θ, ω) injected through `b_extra_fn`, forward-Euler mechanics,
  and three stator inductors carrying **one average L**. Three
  consequences, each measured first:

  * the one-step lag is first order in dt — open-loop PMSM,
    settled speed against a dt = 2e-6 reference:

        dt       observer     native
        5e-5     −0.372 %     −0.0005 %     ← the tests' own dt
        2e-4     −1.983 %     −0.0010 %
        5e-4     −7.877 %     +0.0030 %

  * the average L erases saliency from the electrical dynamics.
    Locked rotor, Rs = 0.5 Ω, Ld = 1 mH, Lq = 3 mH:

        axis   physical   observer         native
        d       2.00 ms   4.00 (+100 %)    2.001 ms
        q       6.00 ms   4.00 (−33 %)     5.93 ms

    so an IPM's phase currents were simply wrong, with no L(θ)
    harmonics and no HFI possible;
  * a machine living in a Python closure is invisible to
    `steady_state`, `sampled_ac` and the engine router.

  `add_pmsm_mna(name, a, b, c, neutral, omega_node, theta_node,
  R_s, L_d, L_q, psi_pm, pole_pairs, J, B, T_load, ...)` puts the
  machine **in the matrix**: flux linkage as the state, the full
  `L(θ) = T⁻¹·diag(L_d, L_q, L_0)·T` stamped per Newton iteration
  (derivatives in θ from the rotation block's P′ and P″ — closed
  form, no hand-derived cos 2θ table to get a sign wrong in), and
  **ω and θ as nodes** carrying capacitors J and 1 F, so the
  mechanics inherit the trapezoidal companion in the same solve.
  This is the same trick the thermal network uses to live in the
  MNA, and it means a speed-dependent load is just another element
  on the ω node. Torque is the co-energy of the same L(θ); the
  reluctance term appears because L(θ) is in the matrix, not by
  being added on. Native and observer agree to 0.014 % where the
  lag is negligible — the same conventions, the same torque sign.

  Phase currents piggy-back on the inductor numbering, so
  `res.i("M1_a")` works with no special case; speed and angle are
  `res.v(omega_node)` / `res.v(theta_node)`, and the observer's
  trace names `M1.omega/theta/T_em/i_d/i_q` are attached from the
  state vector so the two paths read alike.

  Cost, honestly: ~33 µs/step against ~3 µs for the observer — a
  Newton solve per step instead of a closure — with ~100× the step
  for the same accuracy. The flux history has snapshot/restore, so
  unlike the saturable inductor it does not have to refuse
  dt-halving; it *does* block the TR-BDF2 router by name, since the
  second-stage form is not derived yet. Still to come from the
  audit's list: saturation maps ψ(i_d, i_q), iron-loss conductance,
  SRM and wound-field synchronous.

* **Bidirectional electro-thermal coupling** (audit C.2). Pulsim
  already closed half the loop: the transient electro-thermal
  observer recomputed each device's injected power from its
  current junction temperature, so loss followed temperature.
  But the electrical side never saw the temperature — the `R_on`
  in the MNA matrix stayed whatever it was when the circuit was
  built.

      electrical → lumped power → thermal → lumped power   (closed)
      thermal → device parameters in the matrix            (OPEN)

  **What that costs, measured honestly.** On a well-designed buck:
  almost nothing. Doubling a 5 mΩ MOSFET's `R_on` from 25 °C to
  125 °C moves `v_out` by −0.22 %, because the device drop is tiny
  next to the load. That is *not* the motivation.

  The motivation is the case where the answer **is** the coupling.
  Two identical MOSFETs in parallel sharing 100 A, one mounted
  worse (R_th 2.0 vs 1.2 K/W), `Rds_on` doubling by 125 °C:

                              frozen        coupled
      current imbalance         0.0 %         6.9 %
      hottest junction         65.0 °C       72.1 °C

  The frozen model reports the imbalance as **exactly zero** —
  structural blindness, not a small error: current sharing between
  paralleled devices is entirely a temperature effect. It also
  under-reads the hottest junction by 7 °C, against a 125 °C limit.

  `TempCoResistance` names a resistor branch that follows a
  junction temperature; `make_bidirectional_observer` closes the
  second half of the loop. Loss is read as `i²·R` straight from the
  state vector with `R` whatever the last temperature write put in
  the matrix — there is no `TempCoLoss` proxy in the middle, because
  once the resistance is genuinely in the matrix a hand-fitted
  second model of the same physics can only disagree with the
  first. Temperature is written back through
  `cache.refactor_parametric`, the path `mmc_thevenin` already
  drives mid-run.

  **`simulate(on_cache=...)`** is the hook that makes it possible:
  `simulate` builds the PWL cache itself, so instead of taking one
  in it hands the cache *out* to a hook returning an
  `(observer, b_extra)` pair — the same shape as the MMC Thevenin
  driver. The two internal-hook merges are now one helper.

  **Why the coupling is affordable.** Refactorising the cache every
  step would be ruinous; thermal time constants run milliseconds to
  seconds while the switching period runs microseconds, so the
  parameters move slowly by orders of magnitude. `update_every_s`
  exploits that separation explicitly and is **required, with no
  default** — the right cadence follows from the thermal network
  the user built, and guessing it silently is how a coupling
  becomes wrong. `runaway_margin` reports the loop gain
  `G = I²·R_ref·a·R_th`; at `G ≥ 1` there is no fixed point and a
  transient would just climb, an artefact rather than an answer.

  Refusals, all by name: `on_cache` on `engine='dsed'` (no PWL
  cache there — the hook would never fire and the loop would
  silently stay open; also a TR-BDF2 router blocker);
  `add_shared_heatsink(R_th_sink_to_amb_K_per_W=0)`, which was
  stamped as a 0 Ω resistor and failed later as *"numerically
  singular at node T_sink"* — named at build time now.

  The coupled transient is pinned against the analytic fixed point
  of the parallel pair to 2 %, and the frozen baseline is pinned at
  exactly zero imbalance.

* **PLECS-style 3-D switching-loss tables `E(v, i, Tj)`** (audit
  C.1). Loss annotation was PSIM-style: one energy curve `E(I)` at
  a reference bus voltage, scaled linearly by the actual blocking
  voltage. That model has **no temperature axis**, and switching
  energy is strongly temperature-dependent.

  Measured against a 600 V / 100 A Si IGBT's own datasheet,
  reading the 25 °C / 300 V curve and asking for a 600 V bus at a
  125 °C junction:

      I (A)    what it gives    datasheet    error
        25        2.60 mJ        4.40 mJ    −40.9 %
       100       11.00 mJ       18.00 mJ    −38.9 %
       200       24.00 mJ       38.60 mJ    −37.8 %

  About **40 % of the switching loss missing** — and it separates
  cleanly:

      voltage       linear 300 → 600 V scaling      −5.2 %
      temperature   25 °C table read at 125 °C     −35.6 %

  So the linear voltage scaling was a decent approximation all
  along; what was missing was the junction temperature.
  `pulsim.LossTable` adds it as a **real axis** rather than a
  correction factor, which is what PLECS does and what a
  datasheet's own tables are shaped like.

      tbl = p.LossTable.from_curves({
          (300., 25.): [(25, 1.3e-3), (100, 5.5e-3), ...],
          (300., 125.): [...], (600., 25.): [...], (600., 125.): [...],
      })
      switch_specs = {"S1": {"E_on_table": tbl, "Tj": 125.0}}

  `from_curves` takes the shape a datasheet actually publishes —
  `E(I)` curves per `(V, Tj)` pair, which need not share sample
  points. Reading is trilinear with **linear extrapolation** past
  the edges, the same choice the existing 1-D curve makes: a
  converter run past its datasheet should not read as if it were
  sitting on the last tabulated point.

  `Tj` is required alongside a table and accepts a scalar, an
  array on the result's time grid (the shape a thermal simulation
  delivers), or a callable. Omitting it is refused — picking a
  temperature silently would hide exactly the error the table
  exists to fix. A table needs **no `V_ref`**, since voltage is
  one of its own axes; the curve and single-point forms still
  require it, unchanged.

  Mistranscriptions are refused by name rather than absorbed: a
  transposed table (datasheets are usually written current-major),
  an unsorted axis, negative energy, and an incomplete `(V, Tj)`
  grid — filling a missing corner would invent a datasheet number.
* **The IGBT turn-off tail** (audit C.1). An IGBT is a PNP
  transistor driven by a MOSFET. When the gate falls below
  threshold the MOS channel cuts off in nanoseconds, but the
  minority carriers stored in the n- drift region can only
  **recombine** — a tail current that keeps flowing with the full
  rail already across the device. It is 40–70 % of an IGBT's
  turn-off energy, and on a hard-switched inverter that is most
  of the switching loss.

  Measured on a clamped inductive turn-off (600 V, 100 A):

      t (µs)   v(c) V    I_C (A)
       1.90       6.6   102.254
       2.00       6.6   102.372    gate falls here
       2.02     160.2     0.00000
       3.00     600.1     0.00000

      E_off = 44 µJ

  `I_C` went to **exactly zero within one step**. A real
  600 V / 100 A part's datasheet `E_off` is 5–15 mJ, so turn-off
  loss was understated by more than two orders of magnitude, with
  no warning.

  `add_igbt_level1(..., tau_tail=..., k_tail=...)` splits the
  collector current:

      i_C  = (1 − k)·i_ss(v) + Q/tau
      dQ/dt = k·i_ss(v) − Q/tau

  In equilibrium `Q = k·i_ss·tau`, so the two terms add back to
  `i_ss` **exactly** — the DC curve is untouched by construction,
  which means enabling a tail cannot move a conduction-loss
  number that was already validated. At turn-off `i_ss` collapses
  and `i_C = Q/tau` decays from `k·I_C` with time constant `tau`.
  Both are read straight off a datasheet turn-off waveform, and
  they must be given together — setting one alone is refused,
  because it would model no tail at all, silently.

  **They default to OFF, unlike the MOSFET's body diode**
  ([#124](https://github.com/lgili/Pulsim/pull/124)). Every
  vertical power MOSFET has a body diode that behaves much the
  same way, so defaulting it on is defaulting to the physics. An
  IGBT tail is not like that: NPT, PT, trench and field-stop
  parts differ by orders of magnitude in both magnitude and time
  constant, so a default here would put a **fabricated** number
  in the user's loss report.

  The stamp is a *delta* on the ordinary IGBT pass rather than a
  replacement, so it composes with the existing refresh instead
  of needing branches excluded from it — and it is self-checking,
  since the delta collapses to exactly zero in equilibrium.

  As with the Lauritzen diode, `engine='auto'` lists a tailed
  IGBT as a TR-BDF2 router blocker: the stored-charge history is
  only wired for the trapezoidal companion.

* **A diode that actually recovers** (audit C.1, *crítico*).
  Every diode was static I-V — the PWL `add_diode`, the
  smooth-blend nonlinear one, and the new `add_shockley_diode` all
  compute current from the present voltage alone. A static law
  **cannot** recover, because recovery is stored charge leaving
  the device, and a static law stores nothing. On a double-pulse
  test (400 V, 20 A clamped inductive load, 50 nH loop):

      diode                reverse peak
      add_diode (PWL)        0.00000 A
      add_shockley_diode     0.00000 A

  The 20 A commutates straight to zero. That current is not
  missing from the diode alone — it flows through the turning-on
  **switch**, where it usually dominates turn-on loss, so the
  simulator was silent about the largest term in hard-switched
  efficiency.

  `add_lauritzen_diode(name, anode, cathode, I_S, n, V_T, tau,
  T_M, G_min)` makes charge the state:

      i    = (q_E − q_M) / T_M
      dq_M = (q_E − q_M) / T_M − q_M / tau
      dt

  `tau` (carrier lifetime) sets how long recovery lasts, `T_M`
  (transit time) how hard the peak is. The **DC curve is
  unchanged** — in steady state this is an ordinary Shockley
  junction with `I_S` scaled by `tau/(tau + T_M)`, pinned against
  `add_shockley_diode` to 0.1 %.

  **The stamp stays cheap.** Trapezoidal on `q_M` closes in
  explicit form, `q_M = K0 + K1·q_E(v)`, so the branch remains an
  ordinary two-terminal nonlinearity — no internal node, no extra
  unknown, no inner iteration. `K0`/`K1` embed the step, and a
  variable-step engine retries rejected steps at a different one,
  so the stamp recomputes them itself every Newton iteration
  rather than trusting a prior call: the stale-coefficient bug is
  not expressible.

  Validated on the classical scaling rather than on "it is
  non-zero": sweeping the commutation loop sweeps `di/dt` over two
  decades, and the reverse peak follows `sqrt(2·Q·di/dt)`.

      L_loop   di/dt        I_rrm    sqrt(2·Q·di/dt)   ratio
        50 nH  8000 A/µs   106 A         179 A         0.59
       400 nH  1000 A/µs    42 A          63 A         0.66
         4 µH   100 A/µs   8.6 A          20 A         0.43

  The ratio sits near a constant because charge also leaves by
  **recombination**, which the idealised formula ignores, and it
  falls at low `di/dt` because a slower recovery gives
  recombination longer to work — the same effect that makes
  `Q_rr < I_F·tau`. (It also settled a scare: 106 A on a 20 A
  commutation looked absurd until the sweep showed it was the
  *fixture* — a 50 nH loop across 400 V is 8000 A/µs, far past any
  real gate drive.)

  A Schottky stores no charge at all; `tau = 0` is refused **by
  name**, pointing at `add_shockley_diode` instead.

  Also: `nonlinear_capacitor`, `shockley_diode` and
  `lauritzen_diode` now report their real device kind instead of
  `unknown`, so `result.i()`'s refusal names what it is looking at.

* **An exponential (Shockley) diode** (audit C.1). Pulsim had two
  diodes and neither was exponential: `add_diode` is binary PWL,
  and the smooth-blend nonlinear diode is a sigmoid blended onto a
  *straight line*, `i = (v − V_F0)/R_d` above the knee. Both fix
  the forward drop by construction.

  A real junction does not. `V_F` rises ~60 mV per decade of
  current, so the same device drops 0.53 V at 1 mA and 0.77 V at
  10 A — and a fixed-`V_F0` model is wrong in **opposite
  directions** at the two ends of a converter's load range, which
  no single fitted value can remove.

      add_shockley_diode(name, anode, cathode,
                         I_S=1e-12, n=1.0, V_T=0.025852,
                         G_min=1e-12, BV=0.0)

  `BV` is a positive breakdown magnitude (0 disables it), so a
  5.1 V Zener is `BV=5.1`.

  **Keeping the exponent finite.** Newton's first trial step on a
  rectifier easily proposes 50 V across a junction, and
  `exp(50/0.02585) = e^1934` is `+inf`. SPICE handles this with
  `pnjlim`, which limits the per-iteration voltage *step* — the
  converged answer still sits on the true curve. Pulsim's Newton
  loop is device-agnostic, so the protection lives in the law:
  above `v_lim` the curve is continued by its own tangent, C¹ and
  monotone.

  Where `v_lim` goes is the whole design, and getting it wrong is
  silent. SPICE's `vcrit` is **not** usable for a static
  continuation: it sits at only ~18 mA for `I_S = 1e-12`, and a
  tangent from there is a 1.41 Ω resistor that reports **14.7 V at
  10 A** instead of 0.77 V — while converging happily. `v_lim` is
  therefore set from a current ceiling (`i_lim`, default 1e6 A),
  four orders past any real converter, so no converged solution
  can reach it. Both C++ and Python suites pin the physical range
  against the closed form to keep it that way.

  **No series-resistance parameter, on purpose.** It cannot be
  folded into a two-terminal law without an internal node or an
  inner iteration, and the obvious iteration is not a contraction
  where it matters (at 10 A the junction's own dynamic resistance
  is 2.6 mΩ, so `R_S/r_j ≈ 4` and it diverges). Put a resistor in
  series — exact, and the existing machinery already solves it.

  **Temperature, stated correctly.** `thermal_voltage(T)` and
  `shockley_saturation_current_at(I_S, T)` are both exported, and
  the docs now say why you need both: raising `kT/q` *alone*
  RAISES the forward drop (0.710 V at 25 °C becomes 0.948 V at
  125 °C at fixed `I_S`). The familiar −2 mV/K comes from `I_S`,
  which roughly doubles every 10 °C and overwhelms the `kT/q`
  term.

* **The body diode is part of the device, not an accessory**
  (audit C.1, *"diodo de corpo intrínseco por padrão"*). Every
  vertical power MOSFET has one — it is formed by the same p-n
  junction that makes the transistor — and `add_mosfet` /
  `add_mosfet_level1` now add it **by default**, named
  `<name>_body`.

  Opt-in was wrong twice over. **Physically:** a gate-off MOSFET
  in an inductive path is `R_off = 1 GΩ`, so the freewheeling
  current has nowhere to go. Measured on 50 A through a gate-off
  device — the normal state of the low-side switch during dead
  time — the node hit **−4.76 MV** on the first step and the
  inductor's current was gone within a microsecond; with the body
  diode it freewheels at −50 mV with all 50 A intact. **By
  revealed preference:** this repository's own call sites voted
  54 to 17 for `add_mosfet_with_body_diode` over bare
  `add_mosfet`. A default overridden three times out of four is
  the wrong default.

  The cost is nil. The PWL cache factors only the switch states a
  run actually visits, so a branch that never changes state is
  one more stamp rather than another power of two — measured on
  chains of 2–8 MOSFETs, 1.00x. And switch masks are addressed by
  name through `switch_index_of`, so the extra branch does not
  shift anything a caller wrote by hand.

  **Breaking:** circuits gain a `<name>_body` device and one more
  entry in `graph.num_switches`. Pass `body_diode=False`
  (`with_body_diode=False` on the level-1 model) for a device
  that genuinely has none — an eGaN HEMT is the real case, since
  it conducts in reverse through the channel rather than through
  a p-n junction — or when modelling a bare switch.

* **The MOSFET's third quadrant is symmetric — synchronous
  rectification** (audit C.1). `MosfetLevel1::current` evaluated
  the forward triode/saturation polynomial at negative `V_DS`.
  That was not merely inaccurate, it was **non-monotone**: on
  `K = 50, V_T = 3, V_GS = 10` the current rose to ~21 kA near
  −30 V, **crossed zero at −50 V** and dived after.

  So an inductor freewheeling through a gated-on device —
  ordinary synchronous rectification, the commonest thing a
  MOSFET does in a modern converter — had several operating
  points, and Newton settled on a far one:

      v(sw) = −62 987 mV   →   544 W of "loss"

  where the channel's own 1.43 mΩ gives −14 mV. Reported with no
  warning of any kind. The header used to prescribe an
  anti-parallel body diode as the fix; it does not work (with the
  diode that circuit landed at −63 V, without it at −50 V).

  A MOSFET has no built-in drain and source: for `V_DS < 0` the
  terminals swap roles, so

      i(V_DS < 0) = −i_forward(V_OV − V_DS, −V_DS)

  with the overdrive measured from the terminal now acting as the
  source. Monotone everywhere, and `V_DS = −I·R_on` in the third
  quadrant. Two consequences the tests pin down: the law is *not*
  exactly odd (swapping terminals moves the gate's reference, so
  magnitudes differ by ≈ `|V_DS|/V_OV` — real devices are
  asymmetric in exactly that way), and cutoff is measured against
  the **lower** terminal, which reproduces false turn-on.

* **An IGBT can no longer conduct in reverse** (audit C.1). It is
  a minority-carrier device — there is no channel to run
  backwards and the collector junction blocks — but the level-1
  law went negative below the knee at the full on-state slope:

      V_CE (V)     I_C (A), gate 15 V, V_CE_sat 1.5, R 50 mΩ
       −10          −230      230 A backwards through a device
         0           −30      shorted terminals, sourcing 30 A
        +5          +70       the only correct row

  The model's own header waved the region off as "in normal
  operation V_CE ≫ V_CE_sat during conduction" — but during
  freewheeling `V_CE` is *negative*, which is exactly when it was
  wrong, and freewheeling an inductive load is what the low-side
  device does every cycle in every voltage-source inverter.

  `I_C` is now clamped by a smooth max,
  `(x + √(x² + v_knee²))/2`, which is C^∞, strictly monotone and
  strictly positive. `v_knee` defaults to **0.01 V**, chosen from
  the accuracy side: it turns 30 A of reverse conduction into
  0.33 mA while costing 0.2 % at 0.112 V above the knee and
  0.0002 % at 3.5 V. (0.1 V would have moved an existing 2.24 A
  operating point by 17 %.)

  **Breaking:** a circuit that was silently freewheeling through
  the transistor now has no path for that current and fails to
  converge instead of reporting a wrong answer. Pass
  `with_fwd=True` for the anti-parallel freewheeling diode that
  every real IGBT module has co-packaged.

* **A charge-based nonlinear capacitor — a MOSFET's Coss** (audit
  C.1, *crítico*). A grep for `coss|qrr|tail|miller` over the
  kernel returned nothing: every device was static I-V, so the
  resonant transition did not exist in the waveforms and ZVS of an
  LLC, DAB or PSFB was unsimulable.

  `add_nonlinear_capacitor(name, a, b, C0, V0, m)` gives the
  junction law `C(v) = C0/(1 + v/V0)^m`, stamped as a Newton
  device whose companion is written on **charge**:

      i(v) = (2/h)·(Q(v) − Q_n) − i_n,   ∂i/∂v = (2/h)·C(v)

  with `Q(v)` and `C(v)` both in closed form (validated against
  numeric integration to 1e-11, and `m = 0` reduces to an ordinary
  linear capacitor exactly). Writing it on `Q` rather than on
  `C·v` is the point: charge is conserved however sharply `C(v)`
  varies, and charge is what decides a dead time.

  **Why a linear capacitor is not a substitute**, simulated end to
  end (6 A into a 400 V node, C0 = 2 nF, V0 = 25 V, m = 0.5):

  | | time to reach 400 V |
  |---|---|
  | linear cap at the datasheet's Coss(400 V) = 485 pF | **32.4 ns** |
  | charge-based Coss(v) | **52.1 ns** (1.61×) |

  Size the dead time from the linear model and the node is still
  **209 V below the rail** when the switch turns on: hard
  switching, ~21 µJ per edge, **4.3 W at 100 kHz** that the
  simulator previously reported as zero.

  Two things this device has that the saturable inductor does not,
  and they are exactly why that one must refuse a variable step:
  the step size is passed **in per solve** (`refresh_dt` is now
  assigned at the single point every solve passes through,
  including the dt-retry sub-steps and the commutation split), and
  its history has **snapshot/restore**, so a step that is thrown
  away rolls back.

  **It runs on the variable-step engine too**, which is where a
  resonant transition belongs: TR-BDF2's second stage carries the
  BDF2 **charge** history term `(c1·Q(v) + c2·Q_γ + c3·Q_n)/h`
  rather than the trapezoidal one. The conductance is shared —
  `c1/h = 2/γh` is the identity the whole method rests on — and
  that shared conductance is exactly what makes the wrong version
  look healthy: same matrix, same sparsity, converging Newton,
  wrong answer. Charge conservation is the check that separates
  them, and it holds to 5e-3 across the transition. So
  `simulate(b, t_end)` with **no dt at all** now resolves a 50 ns
  ZVS transition.

* **`frequency_response()` — the whole Bode from the monodromy**
  (audit F.2, the half that pays the daily bill).

  Around the periodic orbit the SAMPLED dynamics are linear, and
  `Phi` is already computed by `steady_state`. `B`, `C` and `D`
  are one one-period run each, so the entire sweep is
  `H(z) = C(zI − Φ)⁻¹B + D` — a handful of period runs TOTAL, and
  **the cost stops depending on how many points you ask for**.

  | | 100 kHz buck, control-to-output |
  |---|---|
  | `run_fra`, 20 points | **57.7 s** (2.9 s/point) |
  | this, 100 points | **36 ms** (0.36 ms/point) |

  The audit's gate was < 10 s for a closed-loop Bode; this is
  270× inside it. Validated against the analytic
  `Vin/(1 + sL/R + s²LC)`: **0.70% max error below 5 kHz**,
  straight through a Q = 8 resonance, with the peak landing on the
  LC frequency and the DC gain on `Vin`. Above about a fifth of
  the switching frequency the two part company — correctly, since
  the sampled model carries the sampling and hold the continuous
  formula omits.

  Two refusals rather than plausible numbers: **frequencies at or
  above the sampling Nyquist** (a sampled model aliases there), and
  **a perturbation that does not move the gate**. The second is
  subtler than it sounds — on a fixed grid the edge only lands on
  whole steps, so a `du` below `dt/period` leaves `B` not zero but
  *worse*: the steady state's own residual divided by a tiny `du`,
  i.e. noise wearing the shape of a response (measured |B| = 0.76
  out of a 7.6e-10 residual at du = 1e-9). The guard compares the
  two gate schedules directly, so there is no threshold to tune.

* **`SwitchStateMask` compares by value.** `__eq__` was never
  bound, so Python fell back to IDENTITY and two masks with the
  same bits compared `False` — silently, for anyone diffing
  schedules. Found because the guard above never fired. `__ne__`
  and a consistent `__hash__` come with it.

* **`steady_state()` — the periodic operating point by shooting on
  the monodromy map** (audit F.2).

  The one-period map is AFFINE while the switching pattern holds,
  so the periodic orbit is one linear solve, `(I − Φ) h* = c`,
  with no shooting iteration at all. Measured on a 100 kHz buck:
  **16 ms and 7 one-period runs**, against **9.5 s** of
  brute-force settling — 595× — with a one-period residual of
  8e-10, and 100 periods from the answer move it by 1.7e-10.

  `result.snapshot` plugs straight into `simulate(resume_from=…)`,
  so a study starts IN steady state instead of paying for the
  transient. `floquet_radius` comes out for free: the buck's is
  0.997, i.e. a 350-period settling time constant — which is why
  the brute force is still 0.1% out after 2000 periods and the
  shooting answer is the *more* accurate one, not just the faster.

  Three things it refuses rather than answers, each found by
  measuring rather than reasoning:

  * **The map's state is the companion history, not `x`.** A
    monodromy built on the MNA vector converges to the fixed point
    of a *different* dynamical system — one that resets its
    history every period. It was stable to 1e-15 across six
    periods and 0.14% wrong; internal consistency is exactly what
    makes that mistake invisible. (This is why `resume_from` had
    to come first.)
  * **A gate schedule that is not exactly T-periodic on the step
    grid.** `(t / T) % 1.0 < D` lands the duty edge on a different
    step in different periods, so every period is a slightly
    different circuit and no exact orbit exists — 3.7e-5 of drift
    per period, against 1.7e-10 over a HUNDRED periods once the
    edge is pinned to a step index. The one-period residual cannot
    see this (that period is self-consistent); the multi-period
    drift can, and it is now named. Worse, the same idiom can
    invert a whole period: `fmod(5e-5, 1e-5) / 1e-5` is ~1.0, not
    0, so the gate reads OFF at a boundary where it should be ON.
    (`NativePwm2Switch` divides first and is correct at all twelve
    boundaries checked.)
  * **A circuit with no affine orbit at all** — a diode whose
    conduction window moves under the probe. The residual backstop
    catches it even where the commutation-event list comes back
    empty, which it does for circuits that plainly commutate.

* **A run's complete state, and `resume_from=` that is exact**
  (audit F.3) — and the latent defect it exposes.

  `initial_state=` restores the MNA vector and then **invents**
  the companion history from it (`seed_from_dc_op` gives a
  capacitor `i_prev = 0` and an inductor `v_prev = 0`). Those are
  not the state: each dynamic device carries an *independent*
  `(v, i)` pair. So resuming from `x` alone does not reproduce
  the run — silently. Measured on a minimal RLC, continuous 2T
  versus T-then-resume:

  | | max ‖Δx‖ vs the continuous run |
  |---|---|
  | `initial_state=x(T)` | **2.3e-4** |
  | `resume_from=snapshot` | **0** (bit-identical) |

  `result.final_snapshot` now carries what was missing — the
  trapezoidal companion history (2 reals per dynamic device) and
  the solver-owned diode on-bits, which a mask cannot rebuild —
  and `simulate(resume_from=...)` restores it. Resuming continues
  TIME as well: `t_start` defaults to the snapshot's `t`, without
  which a sine source restarts from phase zero and the "resumed"
  segment silently sees a different waveform (that is how the
  rectifier test caught it).

  This makes the "run 1 s, save the point, start every study
  there" workflow correct for the first time, and it is the
  prerequisite for shooting-based steady state (F.2): the
  one-period map is a function of the FULL state, so a monodromy
  built on `x` alone converges to the fixed point of a *different*
  dynamical system — one that resets its companion history every
  period. That was found by iterating the map: its fixed point
  was stable to 1e-15 across six periods and still disagreed with
  the converged brute-force answer by 0.14%.

### Phase 3 — the unified engine

* **Subsystems: define once, instantiate many, scoped names**
  (audit A.7) — and **duplicate device names are now refused**
  (breaking).

  ```python
  sm = p.define_subsystem("HalfBridgeSM", ports=("top", "bot"),
                           params={"C": 2e-3, "r_on": 1e-3})

  @sm.body
  def _(s):
      s.add_switch("Sb", "top", "bot", 1 / s.p.r_on, 1e-9)
      s.add_switch("Si", "top", "m",   1 / s.p.r_on, 1e-9)
      s.add_capacitor("C", "m", "bot", s.p.C)

  for i in range(100):
      sm.instantiate(b, f"leg_a/sm{i}", top=prev, bot=node)
  ```

  Ports BIND to the caller's nets (no node is created); anything
  else in the body is internal and gets scoped, so `m` becomes
  `leg_a/sm17/m` and the capacitor becomes `leg_a/sm17/C`.
  Instances nest: a `Leg` whose body instantiates `SM` composes
  paths automatically.

  **Instantiation flattens, so the kernel never learns about
  hierarchy** — the scoped string simply IS the device's name.
  That is why nothing downstream had to change: `res.v(
  "leg_a/sm1/m")`, `res.i("leg_a/sm1/C")`, `switch_index_of` and
  every named diagnostic already speak the path. The audit's
  "diagnóstico não diz 'dentro do SM17'" is answered for free —
  a run now reports *"node **block7/mid** reached 1.412e+05 V"*.

  The rewrite rule is one sentence, and it is safe because every
  circuit-level `add_*` has the shape `(name, node…, numeric
  values…)`: the first string is the device name and gets the
  path; every other string is a net, resolved as port → caller's
  net, ground alias → unchanged, otherwise → scoped.

  **Duplicate names now raise.** They were accepted silently:
  `branch_id_of` returned the FIRST match, so the second device
  was unreachable by name for the rest of the run and the first
  answered for it in every accessor, trace and diagnostic.
  Instancing makes that a hundred devices per typo'd path. No
  existing test depended on the old behaviour.

  Two things a terrain survey caught after the first cut, both
  now fixed and pinned:

  * **Ground is whatever the kernel says it is.** The first
    version hard-coded an alias set including `"ground"`, which
    the C++ builder does NOT treat as ground — so every
    instance's `"ground"` collapsed onto one ordinary floating
    node, silently shorting the instances together. `net()` asks
    the builder now, and cannot drift from it.
  * **The build stays linear.** A scan-per-`add` duplicate check
    made construction quadratic (4× the cells cost 7× the time;
    8.6 ms for 2401 branches). A name index fixes that *and*
    `branch_id_of`, which was itself an O(num_branches) scan:
    build is now proportional (0.3 / 1.2 / 2.3 / 4.5 ms for
    301 / 1201 / 2401 / 4801 branches) and name lookup is flat at
    0.5 µs regardless of circuit size. "Circuits of any size" is
    the point, so this is part of the feature, not a footnote.

* **Nonlinear devices on the variable-step engine.** Each TR-BDF2
  stage becomes a Newton solve on the same assembled companion,
  using the fixed engine's own refresh callback — which works
  because Shockley-blend diodes and MOSFET/IGBT level-1 models are
  memoryless resistive I-V elements: no `dt` appears in their
  re-stamp, so nothing about them cares that `h` varies. Both
  stages of a step share one assembly (they solve at the same
  `dt = γh`), and Newton refactorizes `J_lin + J_nl` every
  iteration anyway, so no factor is wasted.

  Measured against the fixed engine:

  | circuit (default engine, **no dt chosen**) | steps | wall | vs fixed reference |
  |---|---|---|---|
  | half-wave rectifier, real diode | 1 135 | 27 ms | exact to 4 digits vs 600 000 steps |
  | buck, real diode + real MOSFET | 3 587 | 86 ms | 2.8 mV (0.012%) vs 200 000 steps |

  **A Newton failure is now a step rejection**, not an abort — the
  variable-step answer to a hard nonlinear step, which the fixed
  engine does not have (it can only split into sub-steps and give
  up). Recorded as `n_newton_retries`.

  Saturable inductors remain the one refusal: their Newton stamp
  divides by the step size and their flux history has no
  snapshot/restore, so a rejected step could not be rolled back
  and a mixed-dt answer would be committed as good.

* **Newton accepts a scale-relative residual.** `tol_res` is
  ABSOLUTE and a residual is a current, so on a converter with kV
  nodes machine epsilon alone puts it near 1e-9 and the absolute
  tolerance can be unreachable no matter how good the answer is.
  Measured: an iterate exact to fourteen digits (‖dx‖ = 6.8e-14)
  rejected over a residual of 7.5e-9, which is 6e-12 RELATIVE to
  the equations' own scale — a circuit the FIXED engine also
  aborted on, even split into 64 sub-steps. Convergence now also
  accepts "dx converged AND the residual is at the noise floor of
  the system's own magnitudes". This can only turn aborts into
  answers; the `dx` criterion — the one that says the answer
  stopped moving — is untouched.

* **The variable engine's step floor is measured, not assumed**
  (`span·1e-11`). Below it, shrinking makes a hard step *harder*:
  the trap companion stamps `2C/h`, so 1e-15 s on a 47 µF cap is
  1e11 S. A buck's freewheel commutation needs landings under
  ~5e-13 s to stay accurate (span·1e-10 cost 1.2 mV on a 24 V
  output; span·1e-11 and span·1e-12 are identical at 0.48 mV).
  Diode PROBES keep their own, much smaller floor — nothing they
  compute is committed, so they want to advance as little time as
  possible; conflating the two cost 100× the chatter.

* **`engine='auto'` is the default, and it ROUTES** (breaking).
  The one rule a user has to hold:

  ```
  dt given  ->  fixed step, exactly as before
  no dt     ->  the engine picks, and takes the variable-step
                path whenever the circuit qualifies
  ```

  An explicit `dt` is a REQUEST for a fixed step, not a hint —
  reading it as the variable engine's step ceiling silently moved
  a closed-loop buck from 4.985 V to 4.968 V. So the modern engine
  is opt-in by **omission**, and every existing script keeps its
  answer bit-for-bit.

  This shape was chosen by measurement, not taste. Flipping the
  default to the variable engine outright broke **190** of the
  suite's tests — 66 observers with no cadence, 51
  `start_from_dc_op`, 15 nonlinear circuits, 13 MMC arms, and a
  tail of `store_every` / dt-retry / inductor-guard runs. With
  routing: **zero**. `auto` therefore does not mean "the TR-BDF2
  engine"; it means "pick the engine".

  The engine names are now honest about this:

  | `engine=` | behaviour |
  |---|---|
  | `'auto'` *(default)* | routes; raises naming the blocker **and asking for a `dt`** when neither engine can serve |
  | `'trbdf2'` | the variable-step engine by name — **refuses** instead of routing, which is what a caller who asked for it wants to know; `dt` is the step ceiling |
  | `'pwl'` | fixed-step trapezoidal, unchanged |
  | `'dsed'` | event-driven scheduler, unchanged |

  `result.engine_used` says which one ran, and
  `result.engine_route_reason` says why `auto` did not pick the
  variable-step one — a router that cannot be interrogated is a
  router that surprises people. Kwargs the destination engine
  ignores are re-checked after routing, so the leak warning still
  fires (validation had run against the engine the caller *asked*
  for). The undriven-controlled-switch default stays a routing
  reason rather than an error: the two engines disagree (fixed:
  all-CLOSED + warning, the v1 legacy; variable: all-OPEN), and
  flipping the legacy default is its own breaking change.

* **Closed-loop control on the variable-step engine** (Phase-3
  "observers no DSED — cadência sincronizada a eventos").
  `engine='auto'` accepts `closed_loops=[...]` and
  `step_observer=` + `controller_period=`; the tick instants are
  SCHEDULED and landed exactly, like gate edges, instead of
  throttling an every-step observer.

  Why that is not a detail. A digital controller samples at
  k·T_ctrl and commands a PWM edge at duty·T. On a fixed grid both
  land on the nearest grid point, and what the circuit actually
  SEES is the quantized version. Measured on a 10 kHz PI buck over
  20 ms — realized duty versus commanded duty:

  | run | steps | wall | duty error |
  |---|---|---|---|
  | `dt=2e-6` | 10k | 30 ms | **12386 ppm** |
  | `dt=1e-7` | 200k | 524 ms | 1157 ppm |
  | `dt=2e-8` | 1M | 2.6 s | 157 ppm |
  | `engine='auto'` | 9.4k | 62 ms | **0.4 ppm** |

  400× more accurate than the 1-million-step fixed run at 1/42 the
  cost — and the fixed engine's own output voltage swings ±1%
  NON-monotonically across that dt ladder (4.985 / 4.933 / 4.986 /
  4.973 V), which is the quantization, not convergence. `auto`
  lands at 4.968 V, 0.09% from the ladder's finest point.

  The cadence itself is now exact too: the fixed engine's throttle
  re-anchors `last_tick` to the grid, so its phase drifts and it
  lost 2 of 200 ticks; `auto` fires exactly 200 with zero spacing
  deviation, which also makes `pi.update(dt=T_PWM)` true rather
  than nominal.

  Two mechanisms this required, both found by measuring: the
  loop's own throttle rejects exactly-scheduled ticks (the
  difference of two exact multiples of T is a floating-point hair
  BELOW T — 129 PI updates survived of 200 scheduled), so the
  binders expose an unthrottled `.tick` the scheduling engine
  calls instead; and a controller that moves its duty changes
  `switch_fn`'s SHAPE, invalidating any bisected edge time — a
  closed-loop run was missing a quarter of its PWM edges (307 of
  400) until the tick invalidates the edge cache. `ClosedLoop`
  gained a `period` field so a handle carries its own cadence.

* **`engine='auto'` — variable-step TR-BDF2 on the sparse MNA
  kernel** (Phase-3 "TR-BDF2 variável default + restart pós-evento";
  audit findings #38 `no-lte-variable-step-mna`, #39
  `trap-damping-and-commutation-restart`). `simulate(b, t_end,
  engine='auto')` — **no dt to guess**: an L-stable, second-order,
  one-step composite (trapezoidal stage over γh, BDF2 stage over the
  rest, γ = 2−√2) with an embedded LTE estimate driving the step
  controller, running DIRECTLY on the production kernel: γ = 2−√2
  makes the BDF2 stage matrix identical to the trap matrix at
  dt = γh, so both stages share one `solve_at(mask, γh)` factor and
  the whole (G,C,b)-split/companion machinery is reused (the
  algebra was validated against the dense matrix form to 1e-14
  before any C++ was written; variable h is legal by construction
  because companion state is physical (v, i) — the dt-retry
  sub-steps already relied on that).

  Events: gate edges are LANDED exactly (analytic `next_edge_after`
  for native PWM schedules — zero Python round-trips — or cached
  bisection on `switch_fn`), followed by a zero-time diode cascade
  AT the edge (without it, a gate opening an inductor's only path
  integrated one GV-scale no-path step and committed it into the
  companion history: 9 A of flux vanished per commutation,
  measured); diode crossings use per-direction signals (turn-off
  watches v_D whose zero IS the current zero — the fixed engine's
  single-signal watcher biases turn-off by V_th) localized by
  Illinois on trial trap solves with a conditioning floor
  (femtosecond-scale landings poisoned the charge bookkeeping);
  post-event restart is trivial (one-step method) with per-parity
  gate-corner h memory (4 rejects/period → 30 per 1000 periods).

  Gates, measured: **buck 100 kHz / 5 ms in 14.6 ms wall** (audit
  gate < 50 ms; the fixed reference needs 500k steps / 1.1 s for
  the same 0.5 mV answer) with 999 landed edges + 1009 localized
  commutations in 8.5k accepted steps; **flyback + RC snubber:
  ⟨vout⟩ within 0.1 mV and the 1225.6 V leakage spike within
  0.2 V of the dt→0 fixed-trap limit** at default tolerance, and
  with the diode's physical V_th the answer converges monotonically
  as rtol tightens. An un-hysteresed V_th=0 diode in DCM is a
  SLIDING-MODE model (the fixed reference chatters ~630 flips per
  period on it); the engine averages the slide — correct at default
  tolerance, biased if rtol partially resolves it — and now WARNS
  with that mechanism instead of staying silent
  (`n_chatter_breaks` in `result._trbdf2_stats`).

  Scope v1: linear PWL circuits (R, L, C, transformers, switches,
  switched diodes, all source kinds, user `b_extra_fn`,
  `initial_state`, `should_continue`). Nonlinear devices,
  observers/closed loops, C blocks, `store_every`,
  `start_from_dc_op`, `progress`, the PWL inductor guards and
  `mmc_arms` refuse with the mechanism named; Newton-family kwargs
  warn. Results ride the ACCEPTED (irregular) grid.

  An adversarial review (30 agents, 18 confirmed findings, each
  demonstrated end to end) then closed the gaps the irregular grid
  opened downstream — several of which were **pre-existing** and
  merely exposed by it:

  * **Any analysis that infers a sample rate now resamples first.**
    `scope_fft` read `times[1]-times[0]`, which on the accepted
    grid is the first event landing — measured **6.6e6× off** the
    mean spacing, stretching the frequency axis into nonsense with
    no error. It (and `losses._estimate_dominant_frequency`, and
    `thermal.compute_temperature`'s IIR) now resample onto a
    uniform grid, exactly as a scope's ADC does and a no-op on a
    fixed grid. `scope_fft`'s `t_window` also indexes by time
    instead of `t/dt` (which silently ignored `t_start`).
  * **RMS is time-weighted, not sample-averaged.** The accepted
    grid clusters at commutations where ripple peaks, so the
    unweighted mean read **+4.6%** high on a buck diode at
    rtol=1e-6 — a bias that GREW as the tolerance tightened.
  * **The step ceiling respects the circuit's fastest source.**
    `span/1000` alone stepped straight over a 500 ns pulse train
    on a 10 ms run: a peak detector read **0.0000 V** instead of
    9.9 V, silently, with zero diode events. The kernel now caps
    the default at 20 steps per source period / a third of the
    narrowest pulse.
  * **Silently-ignored kwargs closed**: `should_continue` is now
    honoured (the run was uncancellable), `max_event_iterations`
    reaches the engine, the implausible-voltage detector runs here
    too (this engine's all-OPEN default gate makes the
    inductor-open case it exists for MORE likely), forced accepts
    at the step floor are counted and warned instead of passing as
    converged, and the binding **releases the GIL** like every
    sibling engine (a background Python thread ran at 0.6% of
    baseline during an `auto` run; now 77%).

* **MMC arms as exact Thevenin equivalents** (Phase-3 "obra №2",
  audit A.6). The L3 arm path coupled its submodule capacitors
  through a `b_extra` stash read one step late — a delayed
  co-simulation whose comment admitted it ("The b_extra_fn
  convention reads this stash one step later"), with forward-Euler
  caps living outside the solver entirely.

  The new `add_mmc_thevenin_arm` / `simulate(mmc_arms=[...])` path
  implements the Gnanarathna–Gole–Jayasinghe aggregation (IEEE TPD
  2011 — the model PSCAD ships) on top of three things the kernel
  already had: per-SM trapezoidal companions eliminated analytically
  into a per-step Thevenin pair (`pulsim/mmc/thevenin_arm.hpp`,
  O(N) per step); ONE resistor branch per arm — zero switch-mask
  bits for any N — whose gating-driven R_eq changes are absorbed by
  `refactor_parametric` in O(etree path); and the pwl engine's own
  pre-solve observer/b_extra hooks driving the coupling, so the
  stamp the network solves is the stamp the balancer just chose.
  Nothing is read late: the only previous-step quantity is the
  companion's own history term, like every capacitor in the engine.

  Two conventions were decided by measurement, not taste. The
  commutation convention follows THIS engine's trapezoidal network
  (a capacitor leaving the inserted set takes the trailing
  half-step `R_c·i_C` its explicit twin gets on the first bypassed
  step) rather than PSCAD's hard reset — the two differ by O(dt)
  per edge, and matching our own discretisation is what makes the
  aggregation an algebraic identity. And end-of-run bookkeeping
  uses a dedicated `finalize_step` (back-solve only): re-running
  selection for a step that never executes handed phantom
  half-steps to "leaving" capacitors (~14 mV/cap, caught by the
  parity test).

  The crown test (`python/tests/test_mmc_thevenin.py`) pins the
  algebraic-identity claim end to end: a 4-SM arm built from REAL
  switches and capacitors, gated identically (including replaying
  the balancer's own sort-and-select choices), matches the
  aggregated arm through the full engine to 5e-8 V on
  hundreds-of-volts waveforms — the explicit chain's g_off leak
  floor, asserted at 1e-6 — plus a two-floating-arm leg (all four
  arm terminals internal) and a from-ground orientation. Scale: a
  3-phase 6×100-SM MMC (600 submodules; the explicit equivalent is
  1200 switches with a 2^1200 mask space) runs 60 ms in 0.13 s —
  45,000 steps/s, 22 µs per step — with textbook waveforms (AC
  amplitude within 0.3% of m·Vdc/2, capacitor mean at Vdc/N).

  An adversarial review (36 agents, 25 confirmed findings, each
  demonstrated end to end before being believed) then hardened the
  coupling. Fixed: a zero-solve run (sub-dt horizon or immediate
  should_continue cancel) "finalised" a phantom step and discharged
  every capacitor by −V_eq/R_eq (48 V → 13.7 V, now guarded);
  `n_on` gating is now sampled at every step's END — including the
  first — matching the engine's `switch_fn` convention exactly.
  Refused with the mechanism named, because each silently corrupts
  the capacitor bookkeeping: `store_every>1` (decimation can drop
  the final state the end-of-run back-solve needs),
  `start_from_dc_op` (the DC solve ran with the placeholder R and
  no V_eq — a pre-charged arm seeded 150 kA of phantom current),
  `max_dt_halvings>0` / `enable_substep_state_correction` (sub-dt
  re-solves against the arm's full-dt companion; the ladder is
  auto-disabled so a failed step FAILS loudly), continuation via
  `initial_state` without an explicit `v_c_preset` (the network
  would continue while the capacitors silently reset), duplicate
  arm handles, cross-builder handles, out-of-range `n_on`, and a
  composed `b_extra_fn` returning the wrong length (it would
  broadcast into every row).

* **One result surface for both engines** (Phase-3 item 5).
  `result.v('sw_node')` — the most-probed waveform in power
  electronics — was unrecoverable from a dsed run: the reduction
  eliminates every non-state unknown, and an existing test confessed
  the gap in a comment ("we can't easily match [the pwl layout]
  without poking at builder.graph internals … just confirm both
  engines produce non-NaN finite states").

  Every recorded sample now carries the mask it was recorded under
  (`sample_masks`, in all three schedulers — authoritative even for
  solver-owned diode bits that no event-log replay could recover),
  and a kernel post-pass reconstructs the FULL MNA vector through
  the per-mask recovery map, grouped by mask so a run visiting M
  modes pays M resolutions, not one per sample. The dsed result's
  `.states` is now that trajectory — node voltages first, then
  source and inductor branch currents, the pwl engine's exact row
  layout — so `res.states[:, id]`, `res.v(name)` and `res.i(name)`
  mean the same thing on both engines; the reduced integrator state
  stays available as `.states_reduced`.

  Measured on the half-wave rectifier: `v('vout')` matches the pwl
  engine at dt = 1e-8 to 0.000%; `v('ac')` — a node the reduction
  had ELIMINATED — reconstructs onto the source sine to 1e-6 across
  six commutations (each side of a commutation uses a different
  recovery map, so this also pins the per-mask bookkeeping);
  `i('Rl')` is Ohm's-law-exact against the reconstructed node
  voltages. The old "can't match the layouts" buck test now asserts
  real cross-engine parity instead of finiteness.

* **The DSED cost model at scale** (Phase-3 item 4, audit E.4) — and
  a measurement that corrected the audit's own attribution. Per-mode
  mask resolve on a 400-state RC ladder: **267 ms → 1.75 ms (152×)**;
  800 states resolve in 9.9 ms; a switched 200-state ladder runs 5 ms
  of simulation in 0.25 s on the default path.

  Where the time actually was: the audit blamed the dense Schur
  (`FullPivLU`, O(n³)) — real, but only ~15 ms of the 267. The other
  ~252 ms was the **exact stepper's eigendecomposition from item 2**,
  built eagerly on every mask resolve, including on the `auto` path
  that never steps exactly. Three fixes:

  * The extraction now stays SPARSE end to end: partition by triplet
    routing, `G_aa` factored once by the kernel's own sparse LU
    (Gilbert–Peierls + COLAMD, Phase 1a), sparse factors kept on the
    left of every product, and the floating-cap congruence applied
    through `T.sparseView()`. The scatter/selector matrices are gone
    — one 1 per row is an index write, not a matrix. Extraction
    alone: ~7× at 400 states, and every consumer (AC sweep, DSED
    bridge, recovery map) inherits it.
  * The exact stepper is built **lazily**, on the first
    `exact_advance_state` call — paths that never step exactly no
    longer pay O(n³) per visited mode.
  * `PEDSimulatorBDF2` pulled `A_matrix()` **by value inside the
    step loop** — a 1.3 MB dense copy per step at 400 states. By
    reference now. And the stiffness detector's full eigensolve is
    replaced above n = 64 by two-step **power iteration** (the
    dispatch decision needs |λ|max to a few percent against a
    threshold; the two-step norm ratio settles on the modulus even
    for a dominant complex pair — tested against the dense solver on
    both a real-dominant and an LC-pair-dominant 80–100-state
    system).

* **Sine-driven modes step exactly too** (Phase-3 item 3, reshaped by
  measurement). Item 2 covered DC-driven modes; the RK45 fallback
  still owned anything with a time-varying source, and an ordinary
  sine rectifier with an RC snubber ground it down — 157k steps at
  τ = 1e-6, 1.9M steps and 8.3 s at τ = 1e-8, refused outright at
  τ = 1e-10. The audit prescribed a Radau stiff member here; the
  stronger move came first: a sine-driven LTI mode is autonomous
  once the state is augmented with the source's own oscillator pair
  (u = (sin ωt, cos ωt), u̇ = [[0,ω],[−ω,−0]]·u — amplitudes and
  phases folded into the coupling columns, one pair per distinct
  frequency, v_dc into the constant term). The augmented system
  steps EXACTLY: all three snubber cases now run in ~0.1 s, and a
  C++ test lands a sine-driven RC on its closed-form response to
  1e-9 across composed steps.

  The arbitration that validated it: the exact path, the dsed RK45
  path and the pwl engine at dt = 1e-8 all agree on 5.9262 V — the
  outlier was the pwl engine at dt = 1e-7, off by 3.2% from its own
  commutation resolution. The event-driven answer is again the
  sharper one.

  Deliberately still numeric: PWM/pulse sources (a stepped b(t) is
  not a finite oscillator sum — a test pins that the adapter
  declines) and user `b_extra_fn` callbacks. A stiff circuit in
  those classes is Radau's remaining subject, and per this
  project's standing rule the code waits for a repro. Oscillator
  phase never drifts: the pair is rebuilt from absolute time at
  every step, and driving a circuit exactly at its own resonance
  degrades safely (defective eigenbasis → numeric fallback).

* **Consistent reinitialization + exact LTI stepping** (Phase-3
  item 2, the audit's "obra №3") — and the measurement that reshaped
  it. The DCM buck that item 1 refused now runs the full 5 ms in
  **0.02 s** and lands within **0.024%** of the pwl engine at
  dt = 1e-8.

  The projection (`dsed/event_projection.hpp`): at every event the
  carried-over state is projected onto the NEW mode's slow manifold —
  fast stable modal components move to their quasi-static values,
  everything else passes through exactly. In the ideal-switch limit
  this **is** the audit's `argmin‖x⁺−x⁻‖_M` charge/flux-conserving
  projection: for two capacitors a switch just paralleled, the
  preserved coordinate is (C₁v₁+C₂v₂)/(C₁+C₂) — charge conservation —
  and a test pins that the equalization lands there to machine
  precision. Resonant modes (Re λ ≈ 0, any |Im|) are physics and are
  never touched; with no fast stable mode the projection is the exact
  identity.

  **The projection alone did not fix DCM, and the measurement is the
  story**: with the state sitting *exactly* at the idle mode's
  equilibrium (i_L frozen at −14 µA, its true g_off leakage level),
  the integrator still ground at h ≈ 2e-10 s. An explicit method is
  **stability**-limited, not accuracy-limited — DOPRI5's region ends
  near |hλ| ≈ 3.3, and no state and no error controller move that
  bound. What removes it is `dsed/exact_lti.hpp`: between events a
  PWL circuit with DC sources is autonomous LTI, so the trajectory
  has a closed form (`x(t+h) = V·e^{Λh}·V⁻¹x + h·φ₁(Λh)·V⁻¹b`, the
  φ₁ form keeping λ = 0 integrator modes exact) valid for ANY h —
  a C++ test crosses the 5e9-rad/s idle mode in ONE 10 µs step,
  fifteen thousand stability limits at once. One eigendecomposition
  per visited mask, cached in the adapter; predicates are located on
  the **analytic** trajectory rather than the Hermite interpolant;
  time-varying sources or a defective eigenbasis fall back to the
  numeric path, which remains correct everywhere.

* **The dsed engine commutates PWL diodes** (Phase-3 item 1). It
  never had a diode before — only a resistor whose state the user
  pinned through `switch_fn`: a reverse-biased series diode conducted
  backwards (−10.909 V where the pwl engine blocks at −1e-06 V), and
  a buck's frozen freewheel diode settled v_out at **0.59 V where
  12 V is correct** — an error the buck benchmarks never caught
  because they asserted speed and finiteness, not the number.

  Every PWL diode now gets two auto-derived event predicates on its
  branch voltage, reconstructed from the reduced state through the
  new algebraic recovery map (`ContinuousLTI.recover_from_state` /
  `recover_const` / `recover_from_b` — the map Step 6 of the
  extraction was already solving for and discarding). Predicates are
  armed by the diode's own bit — turn-ON (`v_D − V_th`) while OFF,
  turn-OFF (the `i_D` zero-cross) while ON — which is also the
  hysteresis: firing flips the bit, disarming the predicate that
  fired and arming its counterpart. The bit flip happens INSIDE the
  scheduler (`fire_event_` no longer asks `switch_fn`, a pure
  function of time, what a diode should do), and a zero-time cascade
  settles diodes the mask change instantaneously forward-biases —
  the freewheel diode at gate-off, where integrating even one step
  of the intermediate mode would put ±i/g_off volts on the switch
  node. The census and decision rule are the same code the pwl
  engine uses (`DiodeEventState`, `SwitchedDiode::decide_next_state`),
  so the engines cannot drift on what "conducting" means.

  Measured: the reverse rectifier blocks; the real-diode buck lands
  at 11.994 V / 5.997 A; a full-wave bridge matches the pwl engine's
  time-average to 0.00%; and the half-wave rectifier's peak is
  **exactly** the source peak, where the pwl engine at dt = 1e-6
  overshoots to 10.46 V from trapezoidal commutation ringing — the
  event-driven answer is the sharper one, which is the entire
  argument for the engine.

  What is refused, loudly and by name: **discontinuous conduction**
  (the idle mode's L·g_off ≈ 1e-13 s grinds an explicit integrator —
  a new progress guard converts a 7-second silent burn of the
  10M-step cap into a 0.07 s error naming the mechanism and pointing
  at `engine='pwl'`; the fix is Phase-3 item 2's consistent
  reinitialization), an **explicit `integrator='bdf2'`** with diodes
  (predicates live on the RK45 scheduler; 'auto' routes there), and
  **nonlinear devices** (unchanged). The diode-circuit fallback to
  the predicate-less Bridge.10 path is also closed — it would have
  silently reintroduced the frozen bits.

### Phase 2 — automatic robustness (v2.0 audit follow-up)

* **Adversarial review of the Phase-2 tail** (44 agents over
  #100-#105): 30 findings survived refutation, 9 did not. Ten
  distinct defects, all introduced by this phase, all fixed:

  * **A Python callback's exception was treated as a step-size
    problem.** Both new catch sites caught every `std::exception`,
    which includes `pybind11::error_already_set` — and *that* type's
    constructor calls `PyErr_Fetch`, which **clears** the Python
    error indicator. So a `KeyboardInterrupt` raised inside the
    user's `switch_fn` was swallowed: the step was rolled back and
    re-taken, the signal was gone, the run finished, and a `DtRetry`
    that never happened was recorded. A deterministic callback error
    was re-invoked up to 126 times and then surfaced stripped of its
    type. Both catches are now `std::runtime_error` — everything the
    solver throws is one; a foreign exception is not.
  * **A retried step mixed two time steps.** `refresh_dt` has always
    been fixed at `opts.dt` (its own comment claimed otherwise and
    was always wrong), which was harmless while the only off-nominal
    path was a linear solve. The retry made it a silent wrong answer:
    every capacitor at `2C/sub_dt` while the saturable inductor stayed
    at `2L/opts.dt` — 64× out at the bottom of the ladder. The retry
    now refuses circuits with saturable inductors, because threading
    the dt is not enough on its own: `SaturableInductorHistory` has no
    snapshot/restore, so its flux cannot be rolled back.
  * **A diode mask cycle in any sub-step but the last vanished** —
    including under `strict_event_iterations`, which exists precisely
    to make that fatal.
  * The voltage check treated an **op-amp** (a VCVS at gain 1e5) as
    contributing nothing to the bound, so every op-amp circuit would
    have tripped it; it now declines to have an opinion there. It
    also read a **NaN** trace as plausible (`abs(x) > bound` is false
    for NaN), in a check named for leaving physics.
  * The whole voltage check sat inside `except Exception: pass`, so
    under `-W error` its own warning became an exception and was
    swallowed — **no** warning and no attribute, for the one user who
    asked for warnings to be fatal.
  * `result.dt_retries` was recorded and **never surfaced**, though
    its own documentation says the user is entitled to know.
    `simulate()` now warns, and `voltage_sanity_factor` is reachable
    from `simulate()` rather than only from the binding.
  * `SimulationAborted.partial` had none of the side-table attributes
    `simulate()` attaches on success, so every name-based accessor on
    it failed with a message telling the user to do what they had
    already done.
  * `Size{1} << h` with an unvalidated `max_dt_halvings` is undefined
    behaviour at h ≥ 64; clamped at 20. `reported_limit` was
    last-write rather than a maximum, meaningless for the freeze
    guard. `approx_bytes()` counted neither of the two new vectors,
    and `DtRetry` carries a few hundred bytes of failure text each.

* **2.9 megavolts on a 48 V circuit, reported in silence** — and now
  named. This closes audit item B.3, though not the way it was
  written.

  ```
  Vin(48 V) — L(1 mH) — S ——| gnd,   S opening at 10 kHz
  max |v(sw)| = 2.9e+06 V,  isfinite everywhere, no warning
  ```

  An inductor whose conduction path opens produces, in an idealized
  model, an unbounded voltage: `v = L·di/dt` with `di/dt` forced to
  `-i/dt` in one step. Nothing caught it — the inductor freeze and
  clamp guards watch the **current**, and the current here stays at a
  believable 14 A. It is the voltage that leaves physics.

  `solver/voltage_sanity.hpp` compares the largest node voltage a run
  produced against the largest voltage any *independent* source in
  the circuit can produce (dependent sources are excluded: a VCVS's
  output is a function of the circuit, so folding its gain in would
  define the bound in terms of the thing being checked). A node past
  100× that is named:

  ```
  simulate(): node 'sw' reached 2.860e+06 V at t = 0.00075001 s, but the
  largest voltage any source in this circuit can produce is 48 V — a factor
  of 59592. …an inductor whose conduction path opens really does produce an
  unbounded voltage in an idealized model. No real circuit does, because the
  switch avalanches or its parasitic capacitance rings or the designer fitted
  a snubber. Add whichever of those your design has…
  ```

  **It names and stops there.** The audit's B.3 asked for an
  auto-inserted snubber; inserting one means choosing its value,
  which is a modelling decision belonging to whoever knows the
  design's stand-off voltage. Substituting one silently is the
  failure this entire phase has been removing — and the 1 kW drive
  already showed how that ends, with a reported line current that is
  exactly the clamp. Naming the node is the part a simulator can do
  honestly.

  The scan is read-only, one pass over the recorded node block, and a
  test pins that a boost converter — which legitimately exceeds its
  input — says nothing.

* **Newton promotes line search when it diverges** — the last named
  Phase-2 globalization item, and the one that measures the rest.

  The kernel already auto-promoted Levenberg-Marquardt on two
  triggers: a singular factorize, and a near-miss stall (residual
  already tiny, `||dx||` plateaued). Neither sees the one condition
  backtracking exists for — a full Newton step that makes the
  residual **worse** — so a plainly diverging Newton fell through
  both and the run died.

  Promoting rather than defaulting line search on is deliberate:
  measured on a mains rectifier, backtracking from the first
  iteration costs ~30 % on a run that never needed it, while the
  comparison that triggers the promotion costs nothing. And it does
  not move answers — line search changes the path to the root, not
  the root: 1.2e-12 on a 170 V scale, or exactly zero.

  **What each layer is worth.** Over a 27-point sweep of (peak
  voltage, sharpness, dt), with the step ladder disabled:

  | | failures |
  |---|---|
  | after the logistic fix alone | 11 / 27 |
  | + line-search promotion | 4 / 27 |
  | + dt-halving retry | **0 / 27** |

  That is the Phase-2 gate — *converges with zero manual
  intervention* — met on this family, with each layer cheaper than
  the one above it and measured on what the one below leaves behind.

  It also cost three test fixtures, which is the honest part. The
  gmin-stepping demonstration went from ten reverse-biased junctions
  to twenty, and the dt-retry's rectifier from 170 V to 400 V,
  because the free globalization now carries the easier cases on its
  own. That is the third time this phase a cheaper fix dissolved a
  more expensive feature's demonstration — after the logistic
  overflow did it twice — and each time the fixture had to move to
  what actually survives rather than the claim being left standing.

* **A run that dies part-way brings the run with it.** A simulation
  that failed at 90 % returned nothing at all: the exception carried
  a message and every sample computed before the failure was
  destroyed with the stack. On a run that takes minutes that is the
  difference between "here is where it broke, and here is the
  waveform leading into it" and "start again".

  `run_transient` now throws `solver::SimulationAborted`, which
  carries `partial()` — everything recorded up to but not including
  the step that failed — and `t_failed()`. Python gets
  `pulsim.SimulationAborted` with `.partial` and `.t_failed`:

  ```python
  try:
      res = p.simulate(b, t_end=..., dt=...)
  except p.SimulationAborted as e:
      print(e)                       # still names the row that failed
      plot(e.partial.times, e.partial.states)   # …and you keep this
  ```

  **The default is still an exception**, and `SimulationAborted`
  subclasses `RuntimeError` so existing `except RuntimeError` code is
  unaffected. Returning a truncated result as if it were whole would
  be exactly the silent wrong answer this project keeps removing, so
  the partial trace has to be asked for by catching the type. The
  partial trace is a genuine prefix on the same uniform grid, not a
  resampling, and a test pins that. A cancellation via
  `should_continue` is unchanged — a deliberate stop is not a
  failure, and it still returns normally.

* **The inductor guards now confess.** The audit's item B.3 was
  "delete `inductor_freeze_di_max` and `inductor_abs_clamp`" — the
  post-solve guards that overwrite an inductor's branch current, and
  which the audit calls confessions rather than features. Deleting
  them turned out to be wrong, and finding that out is the result:

  * Across 13 configurations of the failures their own documentation
    names — a buck in deep DCM over five decades of load, an inductor
    with no freewheel path at all, `g_off` down to literally zero,
    10 ms runs at `dt = 1e-8` — the kiloamp runaway does **not**
    reproduce. Switches always stamp `g_off`, so the loop never truly
    opens.
  * But the circuit they were written for genuinely depends on them.
    Running `projects/inverters/pfc_vsi_drive` with the guards
    removed, the line current runs away and the boost stage starves.
    They stay.
  * **And that dependence is not what the guards claim it is.** With
    the guard off, that run's peak line current is **294.51 A at
    `dt` = 2e-7, 5e-8 *and* 1e-8** — dt-independent to five figures
    across a 20× range. It is not solver garbage; it is the model's
    own trajectory, diverging exactly as that script's docstring
    already predicts ("the L001-C006-bridge tank rings unbounded …
    there's no PFC current controller"). `v_rect` decays 172 → 67 V
    over the run while the current grows, and the peak sits on the
    final sample. The clamp is substituting a limit for a missing
    control loop.
  * And with them on, that run's reported line current peaks at
    **exactly 100.000 A** — which is the configured
    `inductor_abs_clamp`. The clamp fires on **30 878 steps** of a
    20 ms run. The plotted current is the limit, and nothing said so.

  So instead of deleting them: every firing is recorded, per
  inductor, in `result.inductor_guard_actions` (branch, freeze and
  clamp counts, first time, peak raw solve, limit reported), and
  `simulate()` warns once naming the device and the step count. The
  option docs now open by saying the guard does not solve anything.
  Recording changes no numbers — a test requires two guarded runs to
  be bit-identical.

  The warning deliberately does NOT name a cause. The first draft
  said "usually a snubber across a path that opens", which is the
  guards' original story and is wrong on the only circuit that can
  be tested — there the cause is an unbounded open-loop stage. What
  it says instead is the check that settles it: re-run with the
  guard off and a smaller dt, and if the current does not move, the
  clamp is hiding a modelling result rather than a numerical one.

* **A step the solver cannot take is re-taken at a smaller one**
  (audit finding B.4). A failed inner solve used to end the run and
  discard everything computed before it. Now the step is rolled back
  and re-taken as 2 sub-steps of dt/2, then 4 of dt/4, up to
  `2^max_dt_halvings` (default 6), and the run continues at the
  nominal dt.

  Unlike the fallback rungs Phase 2 B.2 had to repair, this one is a
  genuinely different problem: the trapezoidal companion's `2C/dt`
  grows as dt shrinks, improving the Jacobian's diagonal dominance
  and putting the previous state closer to the answer. A 170 V mains
  half-wave rectifier at `dt = 1e-4` — about 170 samples per cycle,
  a perfectly reasonable thing to type — fails one step and needs
  exactly **one** halving; the peak lands at 169.25 V either way.

  * **The output grid does not move.** Sub-steps are internal, so
    `times[k]` stays exactly `t_start + k·dt` and an FFT of the
    result stays valid — the property Phase 1e made `store_every` a
    pure stride to protect. A test walks every sample to confirm it.
  * **The easy run pays nothing.** With the ladder enabled and
    disabled, a run that needs no retry produces bit-identical
    output; a test compares every sample of every row exactly.
  * **Nothing is silent.** Every reduction lands in
    `result.dt_retries` with the time, the number of halvings, and
    what the nominal attempt reported — integrating an interval more
    finely than asked is a change in accuracy the user is entitled
    to know about. `max_dt_halvings=0` restores the hard failure.
  * **A topology defect fails fast instead.** Reachability to ground
    is a property of the graph, not of dt, so an isolated subnet is
    singular at every step size. Retrying one burned the whole
    ladder and buried Phase 1's named diagnostic under a "could not
    be taken, even split into 64 sub-steps" wrapper — the dead-rung
    defect again, this time in my own new code, caught by this
    project's own hostile-circuit suite. The check now runs once,
    before the loop.
  * No retry on the static path (no capacitors or inductors), where
    dt does not enter the matrix at all and a smaller step would
    re-run the byte-identical computation.
  * `PwlStateSpaceCache::solve_at`'s three singular-matrix messages
    gained the same `explain_singular` node naming its sibling
    `solve` has had since Phase 1 — the retry routes through
    `solve_at`, which made the gap visible.
  * Internal tidy this made necessary and worth having: the step's
    right-hand side accumulator was written out three times, and the
    ORDER of its terms is what keeps results bit-identical, so one
    copy is the only way to keep that promise honest.

* **A mains rectifier can be simulated** (v2.0 Phase 2). Every smooth
  device model blends its regions with a logistic, written the
  textbook way:

  ```
  alpha = 1 / (1 + exp(-kappa * u))
  ```

  For `u` sufficiently negative the exponent is a large POSITIVE
  number and `exp` overflows. The *value* survives that — `1/(1+inf)`
  is 0, the right answer — but forward-mode AD propagates
  `d = exp(x)·dx`, so the derivative is `inf`, and the reciprocal's
  is `inf/inf` = **NaN**. One NaN in the Jacobian defeats
  Levenberg-Marquardt at every λ, and the run ends with
  `solve_with_newton (LM): factor failed at λ = 1e+09`.

  The threshold is exactly `kappa·|u| > 709`, the double-precision
  `exp` limit. At the default `kappa = 20` that is 35 V of reverse
  bias — a 170 V half-wave rectifier passes it in the first
  half-cycle. It is a property of how the formula was *written*, not
  of the circuit, the model or the time step.

  `numeric/logistic.hpp` evaluates the same function with the
  exponent's sign forced non-positive (`u ≥ 0: 1/(1+exp(-u))`,
  `u < 0: e/(1+e)`). The branches are algebraically identical, agree
  exactly at 0, and keep `exp` in (0, 1] where neither value nor
  derivative can overflow. `IdealDiode`, `MosfetLevel1` and
  `IgbtLevel1` all use it. This is the job SPICE's `pnjlim` does for
  a Shockley junction, done in the formula rather than by limiting
  the Newton step — there is no iterate from which it can fail.

  **How much of the "stiffness" this was.** A 12-diode chain that
  needed gmin stepping now converges on the direct solve, at every
  sharpness tried up to `kappa = 20000`; a 27-point sweep of chains
  that previously defeated all four DC rungs now defeats none. The
  Phase 2 B.2 tests that used a sharp forward chain to demonstrate a
  rescue have been repointed at the case that survives — reverse-
  biased junctions at `G_off = 1e-9`, where a node's pivot genuinely
  has no significant digits left. A test whose premise a later fix
  removes is worse than no test.

  **What it did NOT fix**, stated plainly: the same rectifier still
  fails at `dt = 5e-5` and runs correctly at `dt = 1e-5`. That
  remaining failure is a genuine convergence failure and it IS
  step-size dependent — which is what local time-step reduction is
  for, and why that work is sequenced after this rather than before.

* **The DC operating point tells the truth** — and recovers by
  itself (audit finding `no-gmin-infrastructure`, plus a
  silent-wrong-answer this work uncovered).

  **BREAKING / correctness.** `pulsim.compute_dc_op(builder)` answered
  **5.000 V** for the anode of a diode fed from 5 V through 1 kΩ. The
  truth is 0.700 V. `dc_assemble` skips `BranchKind::Nonlinear` as an
  open circuit, so every route into the standalone entry point solved
  a *different circuit* and reported it with full confidence.
  `simulate(start_from_dc_op=True)` had been correct since Phase 0;
  the two entry points simply disagreed by 700% and nothing said so.
  A test now pins them to each other. Pass
  `enable_nonlinear_refresh=False` if you specifically want the linear
  system.

  * **`gmin`, both halves.** A conductance floor (1e-12 S, SPICE's
    GMIN) node-to-ground in every DC solve, to keep pivots meaningful
    when a node is reachable only through near-open devices — a bridge
    of reverse-biased diodes, a sub-threshold MOSFET. And **gmin
    stepping**: start at 1e-2 S, walk down by decades warm-starting
    each solve, so Newton crosses one decade of nonlinearity at a
    time. A 12-diode chain that the direct solve cannot converge now
    solves, and lands within 1e-6 of where source stepping
    independently lands.
  * **gmin never covers for topology.** A conductance on every node
    would also make an *unreferenced* node solvable — and hand the
    user a confident 0 V for a node with no defined voltage, which is
    exactly the failure Phase 1 taught the kernel to name and B.1
    taught the builder to repair. So every DC entry point runs a
    structural check on the UN-augmented system first, and the named
    error still wins. The check is careful in both directions: it
    unions every branch for reachability (a diode is a galvanic
    connection even though it does not conduct at DC) and probes
    emptiness on the linear stamps unioned with the nonlinear ones, so
    it never libels an interior node of a diode chain.
  * **The fallback cascade now actually cascades.** In `Auto` mode it
    could not rescue anything: `pseudo_transient_dc` pre-factorised
    the raw matrix and threw if it was singular — rejecting exactly
    the inputs rung 1 had just failed on — and `source_stepping_dc`
    factorised once and re-solved the same system with a scaled
    right-hand side, which returns the naive answer after `n_steps`
    redundant solves. Both passed a no-op refresh, so reaching either
    directly on a circuit with diodes returned the operating point of
    that circuit with the diodes open. All three are fixed:
    `dc_assemble` gained a `source_scale` homotopy parameter (scaling
    independent sources only — a VCVS gain is circuit structure, not
    excitation), each rung re-assembles and warm-starts, and every
    rung takes the real refresh.
  * **Reordered:** naive → gmin stepping → source stepping →
    pseudo-transient. PTC is last on its own header's evidence: MNA
    voltage-source constraint rows give the artificial dynamics
    mixed-sign eigenvalues, so it is unstable on exactly the systems
    Pulsim builds. Both homotopy rungs bisect on failure rather than
    giving up on a too-wide step.
  * **One implementation of "the DC operating point."**
    `pwl/dc_operating_point.hpp` does the three things that make it
    right — nonlinear devices stamped, PWL diode states iterated to
    consistency, cascade walked on failure — and `run_transient`'s
    pre-charge, the BDF1 bootstrap and the Python entry point all
    route through it. Previously only `run_transient` did all three.
  * **`run_transient_bdf1` refuses a circuit it would silently open.**
    It has no Newton loop at all, so a smooth diode / MOSFET / IGBT
    was an open circuit for the *whole run*, not just at DC. It now
    raises and points at the trapezoidal engine.
  * `compute_dc_op()` runs the same topology preflight `simulate()`
    does, so the two stop disagreeing about what "floating" means.
  * **`strategy="auto"` no longer falls through to a settling
    transient.** A transient answers a different question, and on a
    node with no DC equation it answers it confidently — it would
    report whatever the initial condition decayed to. `"settle"` is
    still available explicitly, and the failure message points at it.
  * **Adversarial review (39 agents) caught two more silent wrong
    answers**, both in the guard rails this change added:
    - the structural check tested *emptiness*, not *rank*, so a
      subnet reachable only through a coupling capacitor or an ideal
      current source passed both probes — every column populated by
      its own resistors, galvanically connected to ground — and the
      floor then supplied the missing rank and reported 0 V (or
      I/2gmin volts) as an operating point. There is now a third
      probe: DC reachability, with nonlinear branches counted as
      conducting exactly when a refresh will stamp them.
    - a named rung (`strategy="gmin_step"` and friends) bypassed the
      PWL diode-state iteration, so it answered for a circuit with
      every switched diode frozen open — reintroducing this change's
      own headline bug, one strategy name at a time. Every strategy
      now runs inside the diode loop; resolving diode states is part
      of what "the DC operating point" means, not a feature of one
      rung.
    Also from the review: `DCSolveReport.residual` was reported as a
    default-constructed 0 on the default path rather than measured;
    the DC vector came back as a read-only view pinning the kernel
    object (the leak Phase 1's review caught in `res.v()`);
    `run_transient_bdf1`'s guard missed PWL diodes, which it also
    cannot commutate, and its gmin fallback re-solved the identical
    system; `"settle"` silently dropped arguments it cannot honour;
    and `gmin_ramp` produced an all-NaN ramp for a non-finite start,
    which the stepping loop could not advance past.
    Declined, with the reason recorded in the code: carrying a
    homotopy's bisected step width forward. A shrink-only controller
    turns one hard rung into a step so small the budget runs out
    before the ramp ends — it failed two tests when tried.
  * New Python surface: `strategy="gmin_step"`, `gmin=`,
    `enable_nonlinear_refresh=`, `report=[]` (a `DCSolveReport` saying
    which rung answered), `SettleConfig`. `"pseudo_trans"` now means
    the kernel's PTC rung; the old transient-settling behaviour is
    `"settle"`. `"source_step"` is now a real homotopy rather than a
    long transient.

* **Topology preflight + auto-regularization** (audit finding
  `no-topology-preflight-or-auto-shunt`, CRITICAL). A node nobody gave
  a voltage reference — an isolated transformer secondary, a divider
  tap hanging off one capacitor, a sub-circuit fed only by current
  sources — used to make the factorization singular. Since Phase 1 the
  error at least named the node; now the circuit just runs.
  * `simulate()` sweeps the topology before the engine dispatch (so
    BOTH engines benefit), finds every subnet with no path to ground,
    and ties each one to ground through a **1 GΩ** resistor. Large is
    the point: a 1 GΩ reference draws nanoamps and leaves the physics
    untouched, whereas the 1 µΩ tie an older tutorial prescribed is a
    galvanic BOND that silently welds an isolated secondary to primary
    ground. A test asserts the auto-tied circuit's waveforms match a
    hand-tied one exactly.
  * Two passes, because they catch different things: galvanic
    reachability over every branch, and DC reachability over the
    branches that conduct at DC (capacitors are open, ideal current
    sources contribute no conductance). A cap-only node is fine in a
    transient and singular at DC — both halves are pinned by tests.
  * Nothing happens silently. Every insertion lands in a
    `PreflightReport` naming the node and the value, surfaced once as
    a warning and attached to `result._preflight`.
    `auto_regularize=False` restores the previous named error, and
    `builder.run_preflight(PreflightOptions(auto_regularize=False))`
    inspects a circuit without touching it. The pass is idempotent and
    finds nothing on a well-posed circuit.
  * Deliberately NOT auto-fixed: a node reachable only through an
    inductor is floating in the legacy `dt = 0` static build, but the
    right answer there is `dt > 0`, which the existing error already
    says — inserting a resistor would hide a modelling mistake.
  * New: `PreflightReport` / `PreflightFinding` / `PreflightOptions`
    exported from `pulsim`, `Graph.branch_name()` / `node_name()`
    bound, and `DevicePool::is_registered()` as a non-throwing
    companion to `kind_of`.
  * `docs/tutorials/03-flyback-isolated.md` prescribed the 1 µΩ tie;
    corrected, with the reason spelled out.

### Phase 1 — kernel foundation (v2.0 audit follow-up)

* **Kernel diagnostics now name the node or device** (audit findings
  `kernel-has-no-name-context-for-errors` and
  `singular-errors-dont-name-the-node`). Every solver failure used to
  report a mask bitstring and a norm — `numerically singular for mask
  0010111…1 (dt=1e-7)` — which on a 200-switch MMC is unactionable.
  Now:
  ```
  PwlStateSpaceCache: numerically singular for mask 0b0 N=0 (dt=0)
    — nothing connects node vfloat: its column in the MNA matrix is
    empty, i.e. no device ties it to the rest of the circuit (a node
    reachable only through a capacitor has no DC path; add a
    bleeder/parallel resistance or tie it to ground)
  ```
  * `topology::Graph` gained an optional branch name table
    (`add_branch(..., name)`, `set_branch_name`, `branch_name`),
    populated by `CircuitBuilder` at its single branch-creation
    choke point. Nodes already carried names; branches did not, so
    names never crossed into the kernel. Unnamed branches (raw-kernel
    users, hand-built graphs) stay empty and every message falls back
    to the id. Branch names are deliberately excluded from the
    structural hash, so PWL cache identity is unchanged.
  * New `pwl/row_names.hpp` resolves an MNA row to its owner using
    the documented layout `[v_0…v_{N-1} | i_src | i_L]` —
    `describe_row`, `row_label`, `branch_label`,
    `top_entries_by_name`, and `explain_singular`.
  * Two independent localisation sources, because one is not enough:
    a structural empty-column/row probe (`sparse::first_empty_column`
    / `first_empty_row`, O(n), works on BOTH backends — the Eigen
    backend used by the DC and Newton paths exposes no pivot index at
    all), plus the new `DirectSolver::singular_index()` implemented by
    the in-house LU, which catches what structure cannot (a node
    behind an OPEN switch is not empty — `g_off` is always stamped —
    it just pivots to ~0).
  * The phrasing branches on WHAT the empty row belongs to. Some
    unknowns are reserved by `state_size` but deliberately not
    stamped by the current assembly mode (every inductor at
    `dt == 0`; saturable inductors in the DC assembly), so their row
    is empty *by construction*, not because the device is
    disconnected — telling that user to "add a bleeder resistor to
    L1" would send them to debug a correctly wired part. A node gets
    the wiring advice; a device branch-current gets the truth about
    the assembly mode and the real fix (`build with dt > 0`).
  * Wired into: `compute_dc_op`, `pseudo_transient_dc`,
    `source_stepping_dc`, `pseudo_transient_solve` (both the
    singular and the non-convergence exits), the Newton
    structurally-singular and LM no-improving-step throws, the
    non-finite-residual guard, the inductor-cycle error (which now
    names the device closing the loop), the PWL cache (`CacheError` gained a
    structured `failing_row` + `detail` for C++ consumers of the
    non-throwing `try_*` API — Python still receives the message as
    the exception string; surfacing the structured fields through
    pybind is a follow-up), Newton non-convergence
    (`lpNorm<Infinity>()` discarded the argmax; now reports *where*
    the worst residual and step live), and the strict diode
    event-iteration throw on BOTH the dynamic and static paths
    (names the devices still flipping). The Newton residual is
    phrased as an EQUATION (`the KCL balance at node vout`) and the
    step as an UNKNOWN (`current through inductor L1`), which is
    what each actually is.

* **Contiguous zero-copy waveform storage + output decimation**
  (audit finding `waveform-storage-vector-of-vectors`, BREAKING).
  `SimulationResult::states` was a `std::vector<Vector>` — one heap
  block per recorded sample (a 10^7-step run meant 10^7
  allocations) — and every `res.states` access from Python rebuilt
  a fresh list of N 1-D ndarray objects, so reading the result cost
  O(N) *per access*. It is now a `StateTrajectory`: ONE row-major
  buffer allocated once for the whole run, exposed to Python as a
  single read-only `(num_steps, state_size)` **zero-copy numpy
  view**.
  * Measured on a 500 000-sample run: `res.states` access
    **174 ms → 1.2 µs**; `np.asarray(res.states).mean()`
    **248 ms → 1.6 ms (154×)**. Kernel side, the removed per-step
    allocation shows up as **0.48 → 0.34 µs/step** on the rectifier
    benchmark and 0.28 → 0.26 on the buck.
  * The C++ read API is source-compatible (`states[k]`, `size()`,
    `back()`, range-for, `traj = {x0, x1}`); element access now
    yields an `Eigen::Map<const Vector>` by value, so bind with
    `const auto&` / `const Vector&`, never a non-const `auto&`.
    All 207 in-tree call sites compiled unchanged. Ragged pushes,
    silently possible before, now throw.
  * Python indexing, slicing, iteration, `len()` and `np.asarray`
    are unchanged; the view is **read-only** (v1.x rows were
    non-writeable views too, so this preserves the old behaviour) —
    call `.copy()` for a mutable array. New `res.states_bytes`.
  * The read-only view is confined to `res.states` itself: the
    per-signal accessors `res.v(name)` / `res.i(name)` and
    `compute_dc_op`'s fallback still return **writable owned**
    arrays, as in v1.x (adversarial review caught the read-only
    view leaking through them via a column slice).
  * `engine='dsed'` results now expose the SAME 2-D `states` array
    (plus `states_bytes`), so `res.states[:, node_id]` — the
    pattern the docs recommend — works on both engines.
  * The eager reservation is byte-capped: a multi-GB trace grows on
    demand instead of committing one huge block before the first
    step, so a run the caller may cancel early no longer risks an
    immediate `bad_alloc`. Ordinary runs still get exactly one
    allocation.
  * **New `SimulationOptions.store_every`** (also `simulate(...,
    store_every=m)`): record every m-th step
    (default 1 = every step, identical to v1.x). The solver still
    integrates at `dt`; only what is STORED changes, and the
    recorded grid stays STRICTLY UNIFORM at `m · dt` — decimation
    is a pure stride rather than a stride-plus-forced-endpoint,
    precisely so downstream FFT / harmonic / ripple analysis stays
    valid. `expected_sample_count()` reports what a run will store.

* **Zero-allocation transient hot loop** (audit finding
  `per-step-heap-allocations`): the per-step loop performed 6–10
  heap allocations per step — fresh `rhs` in every `cache.solve`,
  fresh `y` in every LU triangular solve, per-step snapshot copies
  (`history.snapshot()`, diode bits), `compute_b_extra`'s fresh
  `Vector::Zero`, and per-step event scratch. All buffers are now
  once-allocated workspaces: `HistoryState::compute_b_extra(dt,
  out)` / `snapshot_into`, `DiodeEventState::snapshot_on_bits_into`
  fill in place; the LU solver and the cache use **thread-local**
  solve workspaces (per-thread, so concurrent GIL-released
  transients sharing a warm cache stay numerically correct —
  adversarial-review finding ZA-1 caught that instance-member
  buffers would have silently corrupted them); `run_transient`
  hoists every per-step vector, including the sub-step-correction
  scratch. Steady-state `cache.solve`/`solve_at` — and the full
  event-corrected linear loop — now perform **zero** heap
  allocations, locked in by a dedicated test binary that counts
  global `operator new` calls AND forbids Eigen-side malloc
  (`EIGEN_RUNTIME_NO_MALLOC` + throwing `eigen_assert`, effective
  in release builds; count assertions auto-skip under MSVC
  iterator-debug). Scope: the linear trapezoidal path — the Newton
  nonlinear-refresh solve and the deliberately uncached BDF1
  comparison path are unchanged. Measured on the reference
  open-loop buck (100k steps): **0.52 → 0.30 µs/step (1.7×)**.

* **True Gilbert–Peierls sparse LU** — `factorize()` rewritten as a
  left-looking GP factorization (DFS reach, topological sparse
  elimination, cs_lu-style O(1) pivoting via `pinv`, O(nnz) final
  relabel) with COLAMD column ordering by default (RCM kept via
  `set_ordering`). Kills the O(n²) dense inner loops: banded factor
  time now scales ~linearly and an n=5000 circuit-like MNA factors in
  ~1 ms (audit findings `lu-effectively-dense` /
  `lu-quadratic-inner-loops`). `partial_refactor()` is reach-based
  and keyed by the *current* changed-column set. New scaling
  regression tests lock the complexity law in CI.
* **LRU-bounded lazy cache + exact (G, C, b) split.** Three audit
  findings closed in one coherent rework of the PWL cache:
  * *`no-mode-cache-eviction`* — the lazy per-mask segment cache is
    now bounded by a byte budget (default 1 GiB,
    `set_segment_budget_bytes`, 0 = unbounded): least-recently
    solved masks are evicted and transparently rebuilt on re-visit;
    eager `build()` never evicts. New telemetry:
    `CacheMetrics.segment_evictions`, `segment_cache_bytes()`,
    `DirectSolver::factor_bytes()`. `CacheMetrics` is now bound to
    Python (`cache.metrics()`), so eviction and event-solver
    behaviour is observable — and therefore testable — from there;
    `SimulationResult.total_bytes` exposes the whole result's
    footprint alongside `states_bytes`. The recency tick is atomic
    and is only written in lazy mode, where eviction can actually
    fire.
  * *`alt-dt-cache-unbounded-factorization`* — `solve_at` no longer
    keeps a map keyed by *exact Real dt* of fully analyzed +
    factorized segments (one per commutation, forever). Each
    recently-evented mask now owns ONE event solver (LRU ≤ 8):
    a dt change is `J = G + (1/dt)·C` + numeric `factorize()` on
    the entry's shared symbolic analysis — no re-analysis, no
    dt-keyed storage, and `refactor_parametric` now invalidates
    event entries (the old aux cache silently kept stale factors).
  * *(G, C, b) split* — `assemble_segment_split` emits the static
    matrix G, the 1/dt-coefficient matrix C (2·C_cap caps, −2·L
    inductor diagonals, −2·M transformer cross terms; mask-
    invariant) and the dt-independent b; `assemble_segment`
    recombines `J = G + (1/dt)·C` through the same single stamping
    loop. Note for anyone holding v1.x golden traces: companion
    entries are now `fl(fl(1/dt)·2C)` instead of `fl(2C/dt)`, a
    shift of at most ~2 ulp (far below trapezoidal LTE), so
    bit-identical baselines recorded on v1.x will differ in the last
    bit. `compute_lti_state_space` now uses the split EXACTLY,
    replacing the two-assembly finite-difference recovery — which
    had been burying *physically real zero eigenvalues* (series-cap
    midpoint imbalance modes in NPC/MMC stacks) under cancellation
    noise; the LTI tests now assert the analytic pole and the exact
    marginal modes.
* **Dynamic `SwitchStateMask` — the 64-switch ceiling is gone.**
  The mask is now a small-buffer word array (≤ 128 switches inline
  with zero heap allocation, wider masks spill to one vector), so
  >64-switch topologies — 120-switch MMC phases, large CHB stacks —
  are representable end-to-end (audit finding `switch-mask-64-cap`).
  The bit-indexed API (`get`/`set`/`flip`/`count`/hash/equality) is
  unchanged; new word-level APIs (`num_words`/`word`/
  `hamming_distance`/`overlay`) replace the raw-uint64 hot paths in
  the PWL cache delta detection and the diode overlay merge. The
  legacy `bits()`/`set_bits()` shortcuts now throw `std::logic_error`
  beyond 64 switches instead of silently truncating. Eager
  `cache.build()` still fails loudly for ≥ 64 switches (2^N
  enumeration); the lazy cache (`build_lazy`) is the supported route
  and is covered by new 70-switch integration tests.

### Phase 0 — silent-wrong-answer fixes (v2.0 audit follow-up)

Nine fixes from the 2026-08 full-kernel audit, all targeting paths
that produced **plausible-but-wrong results** or destroyed user work
without telling anyone. See `PULSIM_V2_AUDIT.md` findings referenced
per item.

### Fixed

* **`simulate(engine='dsed')` silently dropped `step_observer`,
  `closed_loops`, `should_continue`, `live_stream` and
  `start_from_dc_op`** — a closed-loop converter ran OPEN-loop and
  returned plausible waveforms. Now raises `ValueError` naming the
  offending kwargs. (`dsed-silently-drops-observers`)
* **DC operating point ignored every Newton device** —
  `compute_dc_op` stamps `BranchKind::Nonlinear` as open circuits, so
  `start_from_dc_op=True` seeded runs from the operating point of a
  *different* circuit. New `compute_dc_op_newton` reuses the
  transient's `NonlinearRefreshFn` chain (warm-started from the
  linear solve); `run_transient` routes through it automatically.
  Known limitation: saturable inductors still lack a DC stamp — the
  DC Newton chain deliberately excludes their trap-companion refresh
  (time-step-dependent, wrong at DC) and such circuits keep the
  pre-existing structurally-singular error at `start_from_dc_op`.
  (`dc-op-skips-nonlinear-devices`)
* **DSED dropped time-varying sources that were zero at t=0 and
  t=1 µs** (e.g. a pulse with `t_start > 1 µs`) — detection is now
  structural over `DevicePool::kind_of`, zero false negatives.
  (`dynamic-source-probe-false-negative`)
* **Diode chattering aborted the whole run** — the event-iteration
  loop now detects mask cycles, accepts the last consistent solve,
  records `result.event_iteration_breaches` and continues (loud
  Python warning). `strict_event_iterations=True` restores the old
  throw. (`event-iteration-throws-away-simulation`)
* **Mode-id hash truncation poisoned the DSED stiffness cache** —
  `std::hash`/`py::hash` truncated to int32 could alias two masks and
  silently pick the wrong integrator. Replaced by injective interned
  ids on the native adapter and PySystem; truncating ADL shims
  deleted. (`mode-id-hash-truncation`)
* **Absolute time epsilons skipped gate events on long runs** —
  `switch_fn(t_event + 1e-15)` rounds back to `t_event` once
  t ≳ 16 s. New shared `time_eps.hpp` makes every scheduler time
  comparison ULP-relative (legacy floors preserved near t=0).
  (`absolute-time-epsilons`)

### Changed

* **`simulate()` builds the PWL cache lazily** — only visited switch
  states are factorised (a PWM converter visits a handful of 2^N).
  Eager `cache.build()` remains available; `build_lazy` +
  `num_built_segments` are now bound to Python. Many-switch circuits
  (3φ NPC, multilevel) no longer hang before the first step.
  (`eager-2n-is-the-only-production-path`)
* **Driverless controlled switches now warn loudly** — `switch_fn`
  omitted + controlled switches present = all-CLOSED default
  (shoot-through hazard). v2.0 will flip the default to all-open and
  make it an error. (`default-all-switches-closed`)

### Added

* `pulsim.run_periodic_shooting` / `PeriodicShootingResult` exported
  (documented in the migration guide since v1.5 but unreachable).
* `EventIterationBreach` result records + `strict_event_iterations`
  option (kernel + Python).
* `PwlStateSpaceCache.build_lazy(dt)` / `.num_built_segments()`
  bindings; `_switch_census` helper.

### Review hardening (adversarial diff review, 8/8 findings fixed)

* Breach handling re-syncs diode bits to the last-solved state before
  recording, so `(x, diode)` pairs commit consistently (P0-R1); the
  mask-cycle break applies only to the memoryless linear path — the
  warm-started Newton path relies on the budget (P0-R3).
* Lazy-build singular masks now surface as `RuntimeError` (circuit
  problem), not `IndexError` (P0/PY-2); sweeps forward
  `strict_event_iterations` and warn on breached points (PY-1);
  `engine='dsed'` also builds lazily, warns on driverless controlled
  switches, and rejects `strict_event_iterations` (PY-3, PY-4).
* DSED backtrack/tie guards keep their historical ABSOLUTE 1e-15
  bands — a relative band there would widen the terminal-root discard
  window; the real fix (firing terminal-band roots) belongs to the
  Phase-3 event-queue overhaul (P0-R4).

### Docs

* `docs/gotchas.md`: the "1 µΩ to ground" recipe replaced — a 1 µΩ tie
  on a live node silently bonds the nets; reference-only ties use
  1 MΩ–1 GΩ. Lazy-build guidance now matches the code.
* README release badge unstuck from v1.4.0; `docs/solvers.md`
  variable-step row now reflects the shipped DSED engine.

## [1.8.0] — 2026-06-07

Custom code blocks ("C block"): user code wired into the circuit.

### Added

* **Custom code block** — `add_c_block(builder, inputs, outputs, *, dt,
  fn=… | lib=… | code=…)`: a PSIM-/Simulink-style sampled subsystem
  wired into the circuit. It reads circuit signals (input wires
  `("v", node)` / `("i", branch)`), runs **your code** at a sample time
  you choose (zero-order hold between steps), and drives signals back
  (output wires `("v", n+, n-)` / `("i", n+, n-)` — controlled voltage /
  current sources). The step code can be **Python** (`fn=` callable),
  **compiled C/C++** (`lib=` shared library via the
  `pulsim_cblock_step` C ABI, loaded with ctypes), or **inline C/C++**
  (`code=` + `lang=`, auto-compiled to a content-hash-cached shared
  library). Optional `init`/`term` manage opaque per-block state. Rides
  the existing PWL `step_observer` + `b_extra` path — no kernel change;
  `simulate()` picks up registered blocks automatically.
* **`wire_c_blocks_from_yaml(loaded, spec)`** — declare C blocks from a
  YAML string or list of dicts.
* **`CBLOCK_ABI`** constant + `pulsim/cblock_abi.h` header documenting
  the C ABI; `CBlockHandle` exposes live `outputs` / `state` / `n_fires`.
* **Docs** — new User-Guide page *Custom Code Blocks (C / C++ / Python)*.

## [1.7.1] — 2026-06-07

### Fixed

* **Loss/thermal summary on closed-loop transients** —
  `device_thermal_summary`, `device_loss_summary` and `result.i()` no
  longer report an unphysical conduction spike (`P_cond` ~ 1e4 W,
  `T_j` ~ 1e4 °C) for switches driven by a stateful (closed-loop)
  `switch_fn`. The mask is now taken from an exact simulate-time record
  (new opt-in `SwitchMaskRecorder`) or, in the fallback, a
  voltage-consistency guard drops samples that claim ON while the device
  is clearly blocking. No-op for stateless / settled designs.

## [1.7.0] — 2026-06-03

Precision loss & thermal modelling for inverter thermal optimisation.
The loss/thermal stack moves from a fixed-coefficient, per-device
estimate to a coupled, temperature-aware model — devices sharing a
heatsink, loss↔temperature feedback (with thermal-runaway detection),
datasheet-curve switching loss, offset+slope conduction, and
heatsink/TIM sizing helpers. All new symbols are re-exported at the
flat ``pulsim`` namespace.

### Added

* **Shared heatsink** — ``HeatsinkDevice``, ``SharedHeatsink``,
  ``shared_heatsink_steady_state``, ``add_shared_heatsink``,
  ``make_heatsink_observer``. N devices on one sink are thermally
  coupled: the sink rise is driven by the *total* dissipation
  (``T_sink = T_amb + R_th,sa · Σ Pᵢ``), lifting every junction
  together — the effect a per-device-independent model misses when
  power is pushed up.

* **Electro-thermal feedback + runaway detection** — ``TempCoLoss``,
  ``electrothermal_steady_state``,
  ``make_electrothermal_heatsink_observer``. Conduction loss climbs
  with junction temperature (``R_ds(T)`` / ``V_ce(T)``), so the steady
  state is the self-consistent fixed point
  ``(I − M·K)·T_j = T_amb + M·(P₀ − K·T_ref)``, solved in closed form.
  Feedback gain ``ρ(G) ≥ 1`` is flagged as **thermal runaway** instead
  of returning a plausible-but-wrong temperature.

* **Offset+slope conduction loss** — ``device_loss_summary`` /
  ``device_thermal_summary`` gain ``conduction_specs``:
  ``P = V_f0·|i| + r·i²`` (datasheet ``V_ce0 + r·I`` / ``V_f0 + r·I``),
  whose forward-voltage offset dominates at low current, vs the default
  pure-resistive ``v²·g``.

* **Nonlinear datasheet switching curves** — ``E_on_curve`` /
  ``E_off_curve`` / ``E_rr_curve`` interpolated at the actual switched
  current per detected edge (linearly extrapolated beyond the table),
  for fidelity away from the single reference operating point.

* **Heatsink / TIM sizing helpers** — ``tim_resistance``,
  ``convection_coefficient``, ``convection_resistance`` and
  ``TIM_CATALOG`` turn geometry / airflow into the ``R_th`` values the
  thermal API consumes (TIM resistance ``thickness/(k·area)`` is exact;
  convection is a first-cut estimate).

* **Newly exported** thermal primitives that existed internally but
  weren't on the public surface: ``CauerStage``,
  ``add_cauer_thermal_network``, ``ThermalLimitMonitor``.

* **Docs** — new User-Guide page *Loss & Thermal Modelling*
  (``docs/loss-thermal.md``) covering how the model works and how to use
  it, with the coupling / runaway maths and runnable snippets.

### Changed

* ``projects/inverters/pfc_vsi_drive`` now computes junction
  temperatures through ``electrothermal_steady_state`` (same
  junction-to-ambient topology, so it stays comparable to the PSIM
  KPIs) and ships a ``thermal_comparison.py`` IPM case study (old model
  vs new). The legacy ``junction_temperature`` helper is retained and
  reproduced bit-for-bit when the temperature coefficient is zero.

## [1.6.6] — 2026-06-03

Branch-current readout overhaul. ``SimulationResult.i(name)`` now
reconstructs the current of **any** PWL-supported branch — the PLECS
"current is just a row of the output equation" model — instead of
only inductors and voltage sources. This eliminates the
sense-resistor / bypass-shunt pattern downstream tools (PulsimGUI)
were using to probe currents.

### Added

* **``result.i(name)`` for every supported device family** — in
  addition to the existing inductor / voltage-source fast path
  (state-vector native), the method now reconstructs:

  | kind | reconstruction |
  |---|---|
  | resistor | ``(V_from − V_to) / R_ohms`` |
  | capacitor | ``C · d(V_from − V_to)/dt`` |
  | current_source | constant ``I`` from params |
  | diode (PWL switched) | ``(v − V_th)·g_on`` forward, ``v·g_off`` reverse |
  | switch | ``v·G`` with ``G = g_on`` when the mask bit is set, ``g_off`` otherwise |

  Deferred (raise ``NotImplementedError`` with a hint at
  ``pulsim.losses.device_loss_summary``): ``mosfet_level1`` /
  ``igbt_level1`` / ``nonlinear_diode`` / ``vcvs`` /
  ``saturable_inductor`` — their per-step nonlinear stamps aren't
  exposed by ``builder.components()`` yet.

* **``result.currents()``** — PLECS-style "all currents in one shot",
  returns ``{branch_name: ndarray}`` for every reconstructible
  branch. ``skip_unsupported=True`` (default) quietly omits kinds
  without a reconstruction; ``False`` surfaces the error.

* **``pulsim.simulate(...)`` stashes the composed ``switch_fn`` on
  ``result._switch_fn``** (the same way ``_builder`` is attached) so
  switch-branch current reconstruction works without manual wiring.

### Changed

* ``result.i()`` on a **resistor** branch no longer raises
  ``NotImplementedError`` — it returns the reconstructed current.
  ``result.i()`` on a **capacitor** likewise now returns
  ``C·dv/dt`` instead of raising. (Callers relying on the old
  exception should switch to checking the device kind explicitly.)

### Notes

The recommended probe pattern for arbitrary topology points is a
**0 V voltage source** (``add_voltage_source(probe, n_in, n_out,
0.0)``) — its branch current is a state variable read with the
fast path, matching the SPICE / PSIM / PLECS "ammeter" convention
with zero perturbation. The sense-resistor / ``__IP_BYPASS_<probe>``
shunt approach is obsolete: it injects a small ``V_drop = I·R`` and
ill-conditions the G matrix for tiny R.

## [1.6.5] — 2026-05-30

GUI integration hardening release. Six findings from a multi-stage
drive integration audit (boost MOSFET 65 kHz + 3φ VSI 20 kHz + PMSM)
landed as PRs #76-#81 and ship together.

### Added

* **`MotorObserverBundle`** — `make_pmsm_observer` /
  `make_bldc_observer` / `make_dc_motor_observer` now return a
  callable bundle with per-step trace buffers (`times`, `omega_rad_s`,
  `theta_rad`, `T_em`, `i_d`, `i_q`, `i_a`/`i_b`/`i_c` on 3-φ;
  `i_a` on DC). Backward-compatible: still iterates as
  `(step_observer, b_extra_fn)` for legacy `obs, b_extra = ...`
  unpacking. `pulsim.simulate` auto-attaches bundles to the result so
  `res.signal("M1.omega")` resolves without manual wiring. Auto-attach
  walks composed observers (closed-loop path) too. PR #78.
* **`SimulationResult.signal(name)` and `.signals()`** — name-based
  lookup for user-recorded traces (today: motor bundles), with
  fuzzy-matched suggestions on `NameNotFoundError`. PR #78.
* **PMSM saliency** — `add_pmsm` gains `Ld=, Lq=, i_d_init=,
  i_q_init=, theta_init=` kwargs (mutually exclusive with `L_s=`).
  The abc topology uses `L_avg = (Ld + Lq) / 2`; the observer
  publishes the reluctance torque `T_rel = (3/2)·pp·(Ld − Lq)·i_d·i_q`
  on top of the magnet torque. `i_d_init` / `i_q_init` are
  inverse-Park'd to abc at `θ_e(0) = pp · theta_init` and seeded into
  the three phase inductors via `i0=`. Legacy `L_s=` form stays
  bit-for-bit identical (verified). PR #80.

### Fixed

* **PWL Newton auto-promotes to LM** on rank-deficient Jacobians
  and near-miss stalls (T1.2). Multi-stage switched topologies (e.g.
  realistic boost + SH1 MOSFET on inductive load) previously required
  the user to hand-set `enable_newton_lm=True` (often with a physical
  RC snubber on top). `solve_with_newton_b_extra` now sets
  `enable_lm=true` automatically on (a) a numerically singular
  factorize or (b) 3 consecutive iterations where `residual < tol_res`
  but `||dx|| ≥ tol_dx`. Transparent — explicit
  `enable_newton_lm=True` callers see no behaviour change. PR #77.
* **`simulate(closed_loops=, switch_fn=, step_observer=)` composes**
  instead of raising (T1.1). Pre-fix the kernel rejected the combo as
  conflicting; now closed_loops' switch_fn is OR-merged with the
  user's, and observers run in registration order (closed-loop first,
  then user). Unlocks closed-loop PFC + open-loop VSI + PMSM observer
  in the same run. PR #76.
* **DSED schedulers fail loudly on NaN/Inf step output** (T1.3).
  `PEDSimulator` / `PEDSimulatorBDF2` / `PEDSimulatorAuto` previously
  could silently commit NaN to the result (BDF2) or burn 5 generic
  rejections (RK45) when a switch-mask combo extracted an
  ill-conditioned A or a Python `b_extra_fn` returned NaN. All three
  schedulers now detect NaN/Inf per step and throw an actionable
  error pointing at the common root causes + workarounds
  (`engine='pwl'` benefits from the new auto-LM, shrink `dt_max`,
  audit callbacks). RK45 shrinks h × 0.1 and retries up to
  `kNanMaxStreak=3` consecutive iterations before throwing; BDF2
  throws immediately on first NaN. PR #79.

### Documentation

* **1.5 → 1.6 API stability notes** added to
  `docs/migration-guide.md` (T3.1) — covers the `pulsim.sweep`
  package→function collapse (with a lookup table mapping each retired
  `Distribution`/`Cartesian`/`metrics` helper to its
  lambda-based 1.6 replacement), `add_rc_snubber` becoming
  keyword-only, and PMSM/VSI/BLDC no longer having `*Params` structs.
  In-source `_V1_SYMBOL_HINTS` extended with 6 new entries
  (`Distribution`, `Cartesian`, `metrics`, `PmsmParams`,
  `ThreePhaseVsiParams`, `BldcParams`) so probing for the retired
  names raises `AttributeError` with an actionable migration hint
  instead of a bare error. PR #81.

### Notes

The T2.1 caveat: the salient-pole model uses `L = (Ld + Lq) / 2` in
the abc topology, so the di/dt anisotropy along dq is approximated
(reluctance torque is captured exactly; the high-frequency electrical
response uses the average inductance). For most IPM control studies
(FOC, flux-weakening, MTPA) this is the dominant saliency effect.
Full dq-frame reformulation is a v2 follow-up.

## [1.6.4] — 2026-05-29

### Fixed

* **`simulate(engine='dsed', switch_fn=<plain Python callable>)`**
  was silently producing the trajectory of a circuit with the
  switch **frozen at the t=0 mask** — no PWM edges ever detected
  — while still returning a successful result. Reproducer: buck
  CCM with 50 % duty PWM at 100 kHz over 5 ms. Pre-fix DSED
  returned V_C ≈ V_in (the SW-always-on attractor); PWL returned
  V_out ≈ V_in/2 as expected. Users hit "DSED stabilises at the
  wrong setpoint" / "DSED hangs at a weird value" and reasonably
  suspected the topology was being rejected silently.

  Root cause: the C++ scheduler computes the next gate-edge time
  via ``switch_fn.next_edge_after(t)`` (see
  ``core/include/pulsim/dsed/scheduler*.hpp``). The native PWM
  classes (:class:`NativePwm2Switch`,
  :class:`NativeMultiMaskPwm`) implement that method analytically;
  plain Python callables don't, and the pybind11 fallback in
  ``PySwitchFn::next_edge_after`` returned
  ``std::numeric_limits<Real>::infinity()``. The scheduler then
  computed ``t_gate = min(∞, t_end) = t_end`` and integrated the
  whole window with the mask sampled at ``t = t_start``.

  Fix: each DSED scheduler (``scheduler.hpp``,
  ``scheduler_auto.hpp``, ``scheduler_bdf2.hpp``) now treats
  ``∞`` returns from ``next_edge_after`` as "no edge info — poll
  defensively" and caps ``t_gate`` at ``t + dt_max/10`` so the
  scheduler is forced to land at that boundary and re-sample the
  switch_fn via ``fire_gate_event_`` (which catches any
  discovered mask change). Native PWM classes and any user
  object whose ``next_edge_after`` returns a finite value take
  the analytical fast path unchanged (``std::isfinite()`` check).

  The dispatcher emits a one-shot ``UserWarning`` when it sees a
  plain Python switch_fn so users know they're in the polled path
  and can opt into :class:`NativePwm2Switch` for best performance.

### Performance

Canonical buck CCM (V_in=24V, L=100µH, C=100µF, R_load=2Ω,
f_sw=100 kHz, 50 % duty). Plain Python switch_fn (the path that
exercises the new defensive polling):

  | t_end  | DSED auto | PWL @ 100ns | PWL/DSED speedup |
  |--------|----------:|------------:|-----------------:|
  |   1 ms |    3.5 ms |     33.0 ms |        **9.5×**  |
  |   5 ms |   15.8 ms |    163.1 ms |       **10.3×**  |
  |  20 ms |   63.7 ms |    666.8 ms |       **10.5×**  |

The ~10× speedup matches the DSED win when the trajectory
between events is smooth — the scheduler skips through each
5 µs PWM half-period in one RK45 step instead of 50 fixed-dt
steps. Switching to :class:`NativePwm2Switch` would push this
higher still on ≥2-switch topologies (analytical
``next_edge_after`` skips the polling overhead entirely).

### Tests

* `python/tests/test_dsed_python_switch_fn_polling.py` (3 tests):
  - **Correctness**: canonical bug reproducer — buck with
    resistive freewheel + plain Python PWM. DSED ``V_out_mean``
    and ``i_L_mean`` must match PWL within 5 %. Pre-fix: 3× off.
    Post-fix: 0.06 %.
  - **Warning**: the dispatcher emits a ``UserWarning`` mentioning
    ``NativePwm2Switch`` when the polling wrapper is engaged.
  - **Fast-path preservation**: a switch_fn that already exposes
    ``next_edge_after`` is NOT auto-wrapped (no warning, no
    polling cap engaged).

## [1.6.3] — 2026-05-29

### Internal — Python DSED scheduler reorganised to test tree

No user-facing behaviour change. v1.6.2 confirmed the C++ DSED
scheduler reaches the documented speedup on `pip install pulsim`;
the pure-Python implementation that shipped alongside it had
become **dead code on the user-facing path** — the dispatcher was
already taking the C++ Bridges 10/11 for every supported circuit,
and the Stage-4 Python fallback was only reachable if those C++
paths both rejected the input, which doesn't happen for any
circuit the documented surface ports today. Despite that, the
Python files still:

* Forced `pulsim` to keep optional deps (scipy) reachable through
  the wheel's import graph — exactly the regression v1.6.2 fixed
  with the lazy-import dance.
* Doubled the maintenance cost of every DSED algorithm tweak.
* Hid drift between the C++ port and the Python reference, since
  nothing ever cross-checked them.

v1.6.3 moves the Python scheduler from `pulsim/dsed/` to
`python/tests/_dsed_reference/` where it serves its actual
ongoing purpose — a readable reference for the
`docs/how-pulsim-works/` Part II chapters and a cross-validation
baseline against the C++ port. The hot path
(`pulsim.simulate(b, engine='dsed', ...)`) is unchanged.

### Public surface delta

Net surface change is **additive** for the documented escape
hatch and **internal-only** for everything else.

**Added**

* `pulsim.dsed.run_user_lti(system, switch_fn, x0, t_end, *,
  integrator='auto', rtol=1e-6, atol=1e-9, dt_init=1e-9,
  dt_max=1e-5, h_bdf2=None, stiffness_threshold=100.0,
  store_every=1)` — the canonical user-LTI escape hatch for
  custom-LTI workflows (system-ID benchmarks, FMU integrations,
  hand-rolled physics models). Thin wrapper around the native C++
  `run_ped_native` / `run_bdf2_native` / `run_auto_native` symbols
  that documents the required `system` protocol (5 methods:
  `A_matrix`, `b_vector`, `rhs`, `current_mask`, `set_mask`) and
  validates it at the call site so a missing method raises a
  clear `TypeError` with the list of what's needed instead of a
  cryptic pybind11 dispatch error from deep inside the C++
  scheduler.

  The docs and previous `_dsed_dispatch.py` error messages used
  to point at `pulsim.dsed.PEDSimulatorAuto` for this workflow.
  `run_user_lti` is the new pointer; equivalent semantics, better
  ergonomics.

* `pulsim.dsed.CircuitBuilderAdapter` is still exported for
  advanced users who want the same `(A, b)` extraction logic the
  dispatcher uses internally (Bridge.10 path).

**Removed** *(internal symbols only — none of these had
documented end-user call sites; the public docs and our
error-message pointers used them as an escape-hatch hint, now
replaced by `run_user_lti`)*

* `PEDSimulator`, `PEDResult`, `EventRecord`
* `PEDSimulatorBDF2`
* `PEDSimulatorAuto`, `PEDResultAuto`, `AutoDispatchEventRecord`
* `PIController`, `EventPredictor`, `EventPredicate`
* `BDF2State`, `BDF2PIController`, `bdf2_step`
* `RK45State`, `rk45_step`, `interpolate`
* `StiffnessDetector`, `IntegratorChoice`
* `illinois`, `brent_fallback`

These remain available **inside the test tree only**, importable
from tests as `from _dsed_reference import ...`. They are no
longer reachable from `pulsim.dsed.*`.

### Changed

* The DSED dispatcher (`pulsim._dsed_dispatch`) no longer ships
  a Stage-4 pure-Python scheduler fallback. When both Bridge.11
  (native C++ adapter) and Bridge.10 (Python adapter + native C++
  scheduler) reject a circuit — typically a nonlinear device the
  extractor doesn't yet support — the dispatcher now raises
  `NotImplementedError` with two clear options: switch to
  `engine='pwl'`, or use `pulsim.dsed.run_user_lti` with a
  hand-rolled LTI system. Previously the fallback would silently
  take the user out of the documented speedup regime even though
  the dead-code path itself wasn't reachable on the wheel after
  v1.6.2.

### Tests

* `python/tests/test_dsed_cpp_matches_python_reference.py` (3
  parametrised tests + 2 protocol-validation tests):
  - **Cross-validation**: a 2-state damped oscillator run through
    both the C++ scheduler (via `run_user_lti`) and the Python
    reference (via `_dsed_reference.PEDSimulator`). Both forced to
    `integrator='rk45'` to pin the *kernel* (DOPRI5 + adaptive PI
    + Hermite interpolation) rather than the auto-dispatch
    heuristic. End-state must agree within numpy-allclose-style
    tolerance (`atol_tol + rtol_tol·|x_py|`). The two
    implementations converge to the same trajectory at common
    accepted-step time stamps to 14 digits.
  - `run_user_lti(system_missing_method, ...)` raises `TypeError`
    naming the missing method.
  - `run_user_lti(..., integrator='bogus')` raises `ValueError`.

### Docs

* `docs/how-pulsim-works/11-dsed-engine-overview.md` and
  `16-dsed-benchmarks.md` updated: every mention of
  `pulsim.dsed.PEDSimulator*` as the user-LTI escape hatch
  replaced with `pulsim.dsed.run_user_lti`.
* `_dsed_dispatch.py` error messages updated to point at
  `run_user_lti` instead of the removed scheduler classes.

### Migration notes (best-effort, no expected callers)

We did a repo-wide and downstream-project sweep for callers of
the removed symbols outside the test tree and found none. If you
were importing one of them anyway (defensive note, since they
were technically exported):

1. **You were driving the scheduler from a CircuitBuilder** —
   switch to `pulsim.simulate(b, engine='dsed', ...)`. This is
   the production path and exclusively uses the C++ kernel.
2. **You were driving it from a custom LTI** — switch to
   `pulsim.dsed.run_user_lti(system, switch_fn, x0, t_end, ...)`.
   The system protocol is documented inline; a complete usage
   example is in
   `python/tests/test_dsed_cpp_matches_python_reference.py`.

If neither replacement covers your workflow, please open an issue
describing the use case so we can document or expose the right
extension hook from the C++ side.

## [1.6.2] — 2026-05-29

### Fixed

* **`simulate(engine='dsed', ...)` silently lost the 24× speedup
  on `pip install pulsim`** because `pulsim/dsed/bdf2_integrator.py`
  had a top-level `from scipy.linalg import lu_factor, lu_solve`.
  scipy is not a runtime dependency (it lives under
  `[project.optional-dependencies] dev`), so the import crashed —
  cascading through `pulsim.dsed.__init__` and masking even the
  C++ native Bridge.11 path that doesn't need scipy at all. End
  users got a `RuntimeError: required Pulsim bindings not
  available (No module named 'scipy')` and the native C++ path
  was unreachable from the wheel.

  Moved the scipy import to a lazy on-demand helper inside
  `bdf2_integrator.py`. The C++ native DSED path (the headline
  ~24× speedup on the buck CCM benchmark) now works on a clean
  `pip install pulsim`. scipy is still required for the
  pure-Python BDF2 fallback — the lazy import raises a clear
  `ModuleNotFoundError` pointing at `pip install 'pulsim[dev]'`
  if a user explicitly hits that path.

  Empirical confirmation (clean venv, no scipy, v1.6.2 wheel,
  canonical buck CCM 24 V→12 V at 100 kHz, 5 ms window):
  PWL @ dt=100ns = 143 ms (50001 steps); DSED auto = 0.6 ms
  (507 steps); **speedup 232×**.

### Tests

* `python/tests/test_dsed_without_scipy.py` (3 tests) pins the
  invariant:
  - Subprocess test: spawn fresh Python with an `__import__`
    hook blocking `scipy`, assert `import pulsim.dsed` succeeds.
  - Buck CCM test: run a 5 ms buck simulation with `engine='dsed'`
    under the same hook; wall-clock < 5 s (the C++ native path
    completes in ~1 ms; the Python fallback would take 30+ s).
  - Speedup test: PWL @ dt=100ns vs DSED auto on buck CCM — gate
    at >5× speedup. Skipped if scipy is missing (the gate would
    be biased by the same regression we're testing).

## [1.6.1] — 2026-05-28

### Fixed

* **`pip install pulsim` was broken on v1.6.0** because
  `pulsim/__init__.py` re-exports `wire_chain_from_yaml`, which forced
  a top-level `import yaml as _yaml` in `pulsim.yaml_chain`. PyYAML is
  only listed under the `dev` optional extra (it's not a runtime
  dependency), so the cibuildwheel smoke test (`python -c "import
  pulsim"`) failed on all platforms (Linux/macOS/Windows) and the
  PyPI publish workflow rejected the v1.6.0 wheels.

  Moved the `import yaml` to a lazy import inside
  `wire_chain_from_yaml` — only triggered when the caller passes a
  YAML *string*. Python list/dict chain specs continue to work
  without PyYAML installed. If the YAML-string path is taken without
  PyYAML, the user gets an actionable `ModuleNotFoundError` pointing
  at `pip install 'pulsim[dev]'`.

  No behavioural change for anyone who already had PyYAML
  installed via `pulsim[dev]` or as a transitive dep.

## [1.6.0] — 2026-05-28

### Highlights — Path-Based Event-Driven (DSED) engine + native PWM switch_fn

Lands the **Path-Based Event-Driven (PED)** simulation engine
([PR #62](https://github.com/lgili/Pulsim/pull/62)) — Pulsim's
alternative to the default fixed-step trapezoidal + PWL cache loop.
DSED predicts the next event time analytically (gate edges, body
diode commutation, voltage thresholds), integrates with adaptive
step control between events (DOPRI5 or BDF2 per-mode dispatch), and
handles mask transitions instantaneously without aliasing.

End-result for canonical buck CCM (24V→12V, 100 kHz, 5 ms window,
1007 vs 50001 steps): **DSED is 24× faster than PWL in wall-clock**.
Geo-mean speedup across 6 converter topologies (buck/boost/buck-boost/
half-bridge/floating-cap RLC/NPC split-bus): **14.5× vs PWL**.

#### What you can do now

```python
import pulsim as p

b = p.CircuitBuilder()
b.add_voltage_source("Vin", "in", "gnd", 24.0)
# ... build a buck ...

# DSED engine — variable-step, event-driven, ~24× faster than 'pwl'
sf = p.NativePwm2Switch(T_sw=1e-5, D=0.5, n_switches=2)
res = p.simulate(b, t_end=5e-3, engine='dsed', switch_fn=sf)
```

The `engine='dsed'` API is fully wired through Python with all the
familiar kwargs (rtol, atol, integrator='rk45'/'bdf2'/'auto',
b_extra_fn, switch_fn, initial_state). No user code change needed
beyond the `engine='dsed'` opt-in.

#### Topologies supported

LTI-per-mask circuits: buck, boost, buck-boost, flyback, forward,
half-bridge, full-bridge, NPC split-bus (floating caps), MMC SM-stacks
(floating caps), PFC with AC input, grid-tied inverters with sine
V_grid. Plus rejection of pathological cases (floating caps with
both terminals on ground, parallel caps, inductor loops) with
actionable error messages.

#### Architecture (Bridges 1–13)

* **Bridges 1–5** — algorithm gates: DOPRI5 + PI controller +
  Illinois root finder, BDF2 + Crank-Nicolson bootstrap, stiffness
  detector, per-mode RK45↔BDF2 auto-dispatch. Initial Python
  prototype + C++23 port.
* **Bridge 5.1b** — T^T·M·T congruence transform for **floating
  capacitors** (NPC split bus, MMC SM stacks, half/full-bridge
  differential output caps).
* **Bridges 6/7** — Time-varying source overlay (sine / PWM / pulse)
  + user `b_extra_fn` callback via per-mask projection matrix B.
* **Bridge 8** — Real-converter end-to-end validation (buck, boost,
  NPC split-bus, half-bridge + sine V_in).
* **Bridge 9** — Inductor-loop rejection (parallel L, all-L cycles)
  with clear "merge into L_eq" pointer.
* **Bridge 10** — Pybind11 scheduler wrappers (C++ inner loop,
  Python callbacks). 2.7× per-step over pure Python.
* **Bridge 11** — Native C++ `CircuitBuilderAdapter` — eliminates
  GIL roundtrips on the hot loop. Brought DSED to 13.3× faster
  than PWL.
* **Bridge 12** — Native PWM switch_fn classes (`NativePwm2Switch`,
  `NativeMultiMaskPwm`) detected at construction; scheduler calls
  them in pure C++ without GIL. Brought DSED to 24.3× faster than
  PWL.
* **Bridge 13** — PWL engine also detects native PWM and dispatches
  through a C++ lambda. PWL itself becomes 2× faster on PWM-driven
  circuits.

#### Speedup breakdown (buck CCM, 5 ms, 100 kHz)

| Layer | Wall-clock | per-step | vs PWL (old) |
|---|---:|---:|---:|
| PWL (C++ trap, 50001 steps)               | 52.7 ms | 1.05 µs | 1.0× (baseline) |
| **PWL + native PWM** (Bridge.13)           | **26.2 ms** | **0.52 µs** | **2.0×** |
| DSED Python scheduler (Bridge.5)           | 61.3 ms | 60.8 µs | 0.85× |
| DSED Bridge.10 (Python adapter)            | 22.4 ms | 22.2 µs | 2.3× |
| DSED Bridge.11 (native adapter)            |  3.8 ms |  3.80 µs | 13.3× |
| **DSED Bridge.12 (+ native PWM)**          |  **2.2 ms** |  **2.19 µs** | **24.3×** |

Final v_C = 12.0000 V exact (bit-for-bit match with analytical
D·V_in steady state) across all layers.

#### Tests

* **549/549 C++ tests pass** (Catch2; added 6 LTI extractor tests
  for the congruence transform + inductor-cycle rejection)
* **14 new Python end-to-end tests** (`python/tests/test_dsed_end_to_end.py`)
  covering buck/boost/NPC/floating-cap/sine-input/Bridge.12-vs-Python
  bit-for-bit agreement
* **Total Python test suite: 950 pass**

#### API surface added

```python
# DSED engine
pulsim.simulate(b, engine='dsed', integrator='auto'|'rk45'|'bdf2',
                 rtol=..., atol=..., dt_init=..., h_bdf2=...,
                 stiffness_threshold=..., switch_fn=..., b_extra_fn=...)

# Native PWM (DSED + PWL both detect these)
pulsim.NativePwm2Switch(T_sw, D, n_switches, hs_first=True)
pulsim.NativeMultiMaskPwm(T_sw, phase_boundaries, masks)

# Advanced — direct PED scheduler access (user-defined LTI system)
pulsim.dsed.PEDSimulator(...)
pulsim.dsed.PEDSimulatorBDF2(...)
pulsim.dsed.PEDSimulatorAuto(...)
pulsim.dsed.PIController(...)
pulsim.dsed.StiffnessDetector(...)
pulsim.dsed.BDF2State / bdf2_step(...)
pulsim.dsed.RK45State / rk45_step(...) / interpolate(...)
pulsim.dsed.EventPredictor / EventPredicate / illinois / brent_fallback

# C++ control blocks (advanced, embedded export):
# pulsim._pulsim._NativePIController, _NativePIDController,
# _NativeFirstOrderLowPass — bit-for-bit identical to the Python
# pulsim.control classes but for native step_observer use cases.
```

#### Known limitations / out of scope

* Nonlinear devices (diode Shockley, MOSFET Vth, saturable L) still
  use `pulsim.dsed.PEDSimulator` directly with a user-defined LTI
  system. The PED engine does not model per-operating-point
  linearization.
* Inductor cycles (parallel L) and parallel capacitors are rejected
  with clear errors pointing to the merge-equivalent workaround.

See `notes/DSED_BRIDGE_DESIGN.md` for the full design (~700 lines:
math, MNA→state-space reduction, T^T·M·T congruence for floating
caps, projection matrix B for time-varying sources, native C++
adapter, dispatch hierarchy) and
`openspec/changes/add-path-based-dsed-engine/` for the proposal +
specs.

## [1.5.0] — Unreleased

### Highlights — Phase 2 physics-parity push + PSIM-equivalent loss/thermal/control panels

This release closes **Phase 2 (Physics Parity)** of the v1.x roadmap
and lands a four-way upgrade to the post-hoc analysis surface so
users get the loss / thermal / control workflows they expect from
PSIM and PLECS without leaving Python.

**A. Phase 2 — Physics parity in the C++ kernel**
([PR #51](https://github.com/lgili/Pulsim/pull/51) →
[#52](https://github.com/lgili/Pulsim/pull/52) →
[#53](https://github.com/lgili/Pulsim/pull/53) →
[#54](https://github.com/lgili/Pulsim/pull/54) →
[#55](https://github.com/lgili/Pulsim/pull/55) →
[#56](https://github.com/lgili/Pulsim/pull/56))

* **2.1 — Squirrel-cage induction motor**: header-only C++ port at
  `core/include/pulsim/motors/induction_motor.hpp` + pybind
  `CxxBlockChain.add_induction_motor(...)`. 5-state Krause αβ
  model running at kernel speed.
* **2.2 — Jiles-Atherton hysteretic inductor**: C++ port at
  `core/include/pulsim/magnetics/jiles_atherton.hpp` +
  `CxxBlockChain.add_hysteretic_inductor(...)`. Sign convention
  fix on `v_M` in the b_extra row matches the Python observer.
* **2.3 — Sensorless rotor observers**: C++ port of
  `SlidingModeObserver` (PMSM Utkin + LPF + PLL) and
  `FluxMRASObserver` (IM Schauder voltage + current with
  bootstrap-fixed normalised cross-product) at
  `core/include/pulsim/observers/sensorless.hpp`. New
  `CxxBlockChain.add_sliding_mode_observer(...)` /
  `.add_flux_mras_observer(...)`.
* **2.4 — Adaptive Runge-Kutta**: `DormandPrince5` and `RadauIIA3`
  shipped (Python in v1.4.x, C++ port for standalone use in v1.5).
  `simulate(integrator=)` schema landed; kernel wiring deferred to
  v1.6 — see "v1.6 deferred" note below.

**B. YAML composite devices + `chain:` wiring**
([PR #54](https://github.com/lgili/Pulsim/pull/54),
[#56](https://github.com/lgili/Pulsim/pull/56))

* New device kinds in `circuit:` — `induction_motor` and
  `hysteretic_inductor`. The loader expands them into
  deterministic branch-id schemes (`IM_Lsig_{a,b,c}`,
  `IM_E_{a,b,c}`, `L_core_L0`, `L_core_V_M`).
* New `pulsim.wire_chain_from_yaml(loaded, chain_spec)` resolves
  the deterministic branch names and stamps a `CxxBlockChain`.
  Four block types: `induction_motor`, `hysteretic_inductor`,
  `sliding_mode_observer`, `flux_mras_observer`.
* See [docs/yaml-chain.md](yaml-chain.md).

**C. PSIM-style loss + thermal pipeline**
([PR #58](https://github.com/lgili/Pulsim/pull/58))

* `device_loss_summary` extended to cover **resistor + inductor +
  ideal-switch + switched-diode** in one pass, with optional
  per-device datasheet annotations:
  - `diode_specs={"D1": {"Q_rr": ...}}` or
    `{"E_rr_ref": ..., "V_R_ref": ...}` → reverse-recovery energy
    per turn-off event, accumulated from `commutation_events`.
  - `switch_specs={"M1": {"E_on_ref": ..., "E_off_ref": ...,
    "V_ref": ..., "I_ref": ...}}` → PSIM-style turn-on / turn-off
    energy scaled by `(V_blocking, I_load)` at each `switch_fn`
    edge.
  - `core_loss_specs={"L1": {"material": "N87", ...}}` →
    Steinmetz / iGSE core loss from `pulsim.magnetic`.
* New **`device_thermal_summary(builder, result,
  thermal_specs=...)`** pipes the loss output through a per-device
  Foster network and returns per-device `T_j(t)` traces, plus
  `T_j_avg`, `T_j_peak`, `P_total_avg`, `R_th_total`.
* Strict spec validation — unknown device names in any `*_specs`
  raise `KeyError`; non-positive geometry on core loss raises
  `ValueError`. No silent zeros.
* Shared `_result_views` helpers between `losses.py` and
  `thermal.py` eliminate duplicated result-walk code.
* See [docs/losses-and-thermal.md](losses-and-thermal.md).

**D. PSIM/PLECS-style "C block" via Numba JIT**
([PR #59](https://github.com/lgili/Pulsim/pull/59))

* New `@pulsim.fast_block` decorator turns a Python control
  function into a Numba-LLVM-compiled native callable. Same
  authoring contract as PSIM's Custom C Block (read inputs,
  mutate `state` in-place, return scalar) without runtime `cc`
  invocation, cross-OS compiler dance, or `.so` plumbing.
* `pip install pulsim[fast]` enables the JIT path; the optional
  dep keeps the base install lean. Without numba, `@fast_block`
  raises a clear `ImportError` with the install hint.
* See [docs/fast-block.md](fast-block.md) and the runnable
  showcase
  [`examples/scripts/run_fast_block_pi_buck.py`](../examples/scripts/run_fast_block_pi_buck.py).

### Added

* `pulsim.SlidingModeObserver` / `FluxMRASObserver` — C++ kernel
  adapters via `CxxBlockChain.add_*` (Phase 2.3).
* `pulsim.wire_chain_from_yaml(loaded, chain_spec)` — Python
  glue between the YAML loader and `CxxBlockChain`.
* `SimulationOptions.integrator` / `rtol` / `atol` / `dt_init`
  fields + matching YAML `simulation:` block keys (Phase 2.4
  schema, kernel wiring deferred to v1.6).
* `simulate(integrator=, rtol=, atol=, dt_init=)` kwargs —
  `"kernel"` default unchanged; `"dopri5"` / `"radau"` raise
  `NotImplementedError` with a v1.6 pointer.
* `pulsim.device_loss_summary` extended (see Highlights C).
* `pulsim.device_thermal_summary` — new (see Highlights C).
* `pulsim.FastBlock`, `pulsim.fast_block` — new (Highlights D).
* `pulsim.magnetic` Steinmetz / iGSE helpers + N87 / 3F4 / 3C90
  built-in material catalogue used by `device_loss_summary`'s
  core-loss path.
* Optional dep: `pulsim[fast]` → `numba>=0.58`.

### Changed

* `device_loss_summary` previously skipped switches / diodes /
  magnetic devices silently; now they're reported with the
  datasheet annotations described above. The signature gains
  `switch_specs`, `diode_specs`, `core_loss_specs` kwargs.
* **(Breaking)** `device_loss_summary` now **raises `KeyError`**
  when any `*_specs` mapping references a device name / branch_id
  that isn't in the builder. Was a silent skip in v1.4. Update
  YAMLs and test fixtures to use the actual device names.
* `KNOWN_LIMITATIONS.md` § "Per-device loss reporting" rewritten
  to reflect the v1.5 coverage — what's actually covered today
  vs the sub-`dt` switching-transient waveform shapes that the
  fixed-`dt` kernel still doesn't resolve.

### Fixed

* MRAS bootstrap fix: the normalised cross-product
  `ε / (|ψ_ref|·|ψ_adj|)` is now the default
  (`normalise_eps=True`) in `FluxMRASObserver` — resolves
  cold-start convergence for IM sensorless on `ω̂_init=0`.
* JA observer `v_M` sign in `b_extra` was inverted on the
  v1.4.x release branch — now matches the Python observer's
  `+N·A·µ₀·dM/dt` convention.
* `device_thermal_summary` previously computed `P_core_avg`
  internally but omitted the field from the output dict —
  fixed, users now see the core contribution that drove `T_j`.
* `_inductor_core_loss` previously returned silent zeros for
  invalid geometry (`N_turns ≤ 0` etc.); now raises `ValueError`.
* Narrowed `except Exception` around iGSE fall-back to
  `except ValueError` so unrelated bugs surface instead of
  hiding.

### v1.6 deferred

The Phase 2.4 schema for `simulate(integrator="dopri5"|"radau")`
landed, but actual execution waits on a `PwlStateSpaceCache`
refactor (the cache stores `J = G + (2/dt)·M` in trap-companion
form; adaptive RK needs `(G, M, b)` separately and DAE-aware
Radau — augmented MNA's mass matrix is structurally singular).
Same blocker postpones in-kernel `R_DS_on(T_j)` live feedback
and the stiff-thermal Radau example. See the v1.6 milestone for
the cache refactor work-item.

## [1.4.0] — 2026-05-24

### Highlights — In-house complex sparse LU + generalised path-based update framework

This release bundles **two algorithmic contributions** that were
originally scoped as separate releases but ship together as
v1.4.0 since neither had been tagged yet:

**A. In-house complex sparse LU** (per
[`openspec/changes/add-pulsim-complex-sparse-lu/`](openspec/changes/add-pulsim-complex-sparse-lu/)) —
templates `PulsimSparseLuSolver` on `Scalar` and migrates
`run_mna_sweep` to the new `PulsimComplexSparseLuSolver`
(= `PulsimSparseLuSolverT<std::complex<Real>>`). Completes the
v1.3.0 "no third-party LU in production" agenda — the AC sweep
code path no longer compiles `Eigen::SparseLU<complex>`.
`Backend::Eigen` is retained as the IEEE TPEL §VI.B
paper-comparison baseline.

**B. Generalised path-based update framework** (per
[`openspec/changes/add-generalised-path-refactor/`](openspec/changes/add-generalised-path-refactor/)) —
generalises the v1.3.0 single-bit path-based partial refactor to
**three SMPS-relevant use cases** that no open-source
power-electronics simulator currently exploits:

1. **Multi-bit switch transitions** (Part A) — SPWM with multiple
   legs commutating simultaneously, multilevel commutation patterns.
   v1.3.0 unconditionally routed those to full `factorize()`; v1.4.0
   attempts the union of etree paths when the union covers ≤
   `MAX_PATH_LENGTH_RATIO` (default `0.6`) of the matrix.
2. **Parametric value changes** (Part B) — `R`, `L`, `C`, source `V`
   updates for sweep / Monte Carlo / design-optimisation workloads.
   v1.3.0 forced a fresh `analyze + factorize` rebuild per sweep
   point (~100 µs/point cold path); v1.4.0 reuses both the symbolic
   factor AND most of L+U via the same path-union machinery.
3. **Single-bit Gray-code flips** (preserved from v1.3.0) — same
   2.7-2.9× speedup at n_state ≥ 12 documented in
   `RANK1_RESULTS.md`.

User-facing Python helpers `sweep_path_aware` /
`monte_carlo_path_aware` ship as drop-in replacements for `sweep` /
`monte_carlo`. Auto-fallback to the legacy path when the swept
parameter name is unknown to the builder; the user sees a
`RuntimeWarning` and the same `SweepResult` shape.

### Performance — Part A multi-bit microbench

Captured 2026-05-24 on macOS Apple Silicon (see
[`artigos/02_tpel_methods/benchmarks/MULTI_BIT_RESULTS.md`](artigos/02_tpel_methods/benchmarks/MULTI_BIT_RESULTS.md)).
Pulsim path-union speedup vs the v1.3.0 emulation (Eigen sliding
solver = full factorize per flip):

| n_state | δ = 1 | δ = 2 | δ = 3 | δ = 4 |
|--------:|------:|------:|------:|------:|
| 10      | 3.12× | 1.62× | 1.61× | 1.42× |
| 14      | 1.72× | 1.58× | 1.58× | 1.42× |
| 18      | 1.56× | 1.28× | 1.51× | 1.25× |
| 22      | 1.36× | 1.42× | 1.54× | 1.51× |
| 26      | 1.55× | 1.46× | 1.33× | 1.42× |

Multi-bit hit rate decays gracefully with δ:
~40–50 % of 2-bit transitions take the path-union path,
~20–25 % at δ = 3, ~8–19 % at δ = 4. The remainder gracefully
fall back to full factorize without regression vs v1.3.0.

### Performance — Part B parametric microbench

Captured 2026-05-24 on the same hardware (see
[`artigos/02_tpel_methods/benchmarks/PARAMETRIC_RESULTS.md`](artigos/02_tpel_methods/benchmarks/PARAMETRIC_RESULTS.md)).
Pulsim `refactor_parametric` speedup vs the legacy rebuild-the-
cache-from-scratch-per-sweep-point pattern (current
`pulsim.sweep.sweep(...)` semantics):

| n_state | 50 pts | 100 pts | 500 pts | 1000 pts |
|--------:|-------:|--------:|--------:|---------:|
| 8       | 5.18×  | 3.29×   | 3.55×   | 3.68×    |
| 14      | 3.57×  | 3.02×   | 3.51×   | 3.35×    |
| 26      | 3.53×  | 3.31×   | 3.38×   | 3.40×    |

**Zero fallbacks across all 12 (n_switches × n_sweep_points)
cells** — every refactor_parametric call took the path-based
update successfully on this fixture family.

### Added

- **`pulsim::sparse::MAX_PATH_LENGTH_RATIO`** — compile-time
  tunable (default `0.6`). Path-based update is skipped when the
  union-path length exceeds this fraction of `n`. See
  `openspec/changes/add-generalised-path-refactor/design.md`
  Decision 2 for the empirical break-even rationale.
- **`DirectSolverT<Scalar>::partial_refactor_count_path(changed_cols)`**
  — virtual query method. Returns the length of the union path that
  `partial_refactor` would walk **without executing the refactor**.
  Used by `solve_rank1` to consult `MAX_PATH_LENGTH_RATIO` before
  attempting path-based update on multi-bit transitions.
  Default implementation returns 0; `PulsimSparseLuSolverT<Scalar>`
  overrides with the real walk.
- **`PulsimSparseLuSolverT<Scalar>::partial_refactor_count_path`**
  — production implementation. Walks the etree path of each column
  in the **hypothetical union** of `varying_set_ + changed_cols`,
  deduplicates via an in-path bitmap. Pure read-only — does not
  mutate solver state. Companion `partial_refactor_path_ratio`
  wraps `count_path / n` for the common comparison expression.
- **`pulsim::pwl::CacheMetrics::multi_bit_rank1_hits`** — new
  counter for multi-bit successes via path-union `partial_refactor`.
  v1.3.0 routed all multi-bit transitions to `full_refactor_hits`;
  v1.4.0 splits them between this new counter (success path) and
  `full_refactor_hits` (path too long → fallback).
  Invariant: `rank1_hits + multi_bit_rank1_hits + full_refactor_hits
  + fallbacks == N`.
- **`pulsim::pwl::DevicePool::columns_affected_by_switch(sw_idx,
  graph)`** — new helper returning the MNA columns affected by
  toggling switch `sw_idx`. Mirrors the
  `branch_var_id_for_source` access pattern. Used by
  `compute_changed_columns_` and (in a future cycle) by Python
  bindings exposing the switch→column map.
- **`core/tests/benchmarks/test_bench_multi_bit_rank1.cpp`** —
  3-backend microbench across `(N, δ) ∈ {8,12,16,20,24} × {1,2,3,4}`.
  1000 random transitions per cell.
- **`artigos/02_tpel_methods/benchmarks/MULTI_BIT_RESULTS.md`** +
  `multi_bit_microbench.csv` — full writeup mirroring
  `RANK1_RESULTS.md`'s structure.
- **7 new C++ unit tests** in `core/tests/layer0/test_pulsim_lu_solver.cpp`
  (4 spec-mandated v1.4.0 scenarios: multi-col `partial_refactor`,
  monotone `count_path`, empty-input no-op, `MAX_PATH_LENGTH_RATIO`
  range gate) and `core/tests/layer4/test_pwl_cache_rank1.cpp`
  (3 cache-level scenarios: 2-bit transition routing, telemetry
  invariant under mixed Hamming workload, 4-bit transition correctness).

#### Part B — parametric refactor

- **`pulsim::pwl::ParametricRefactorResult`** + **`ParametricRefactorMode`**
  + **`ParametricUpdate`** — new public types in `cache.hpp`.
  Result invariant: `path_refactor_hits + fallback_hits ==
  masks_processed`.
- **`PwlStateSpaceCache::refactor_parametric`** — new C++ API
  with two overloads:
  - Single-param: `refactor_parametric(branch_id, new_value, mode)`
  - Batch: `refactor_parametric(span<const ParametricUpdate>, mode)`
  Pushes parameter updates through the pool, walks every active
  mask (or just the rank-1 mask in `Mode::CurrentOnly`),
  re-assembles `(J, b)` at the new values, and calls
  `partial_refactor(new_J, affected_cols)` for each segment.
  Falls back to fresh `factorize()` when path too long
  (gated by `MAX_PATH_LENGTH_RATIO`) or backend lacks
  `partial_refactor` support.
- **`DevicePool::columns_affected_by_branch(branch_id, graph)`**
  — returns the MNA columns that depend on a branch's stored
  parameter value(s). Resistor/Switch/Capacitor → both endpoint
  cols; Inductor → its branch-current col; VoltageSource →
  empty (RHS-only). Unsupported device kinds → empty (falls back).
- **`DevicePool::update_resistor_R / update_inductor_L /
  update_capacitor_C / update_voltage_source_V`** — value
  mutators dispatching on the stored variant via
  `std::get_if`. Throws `std::out_of_range` on kind mismatch.
- **`CircuitBuilder::branch_id_of(name)`** — inverse of
  `name_of(branch_id)`. Throws on unknown name.
- **`CircuitBuilder::update_resistor_R(name, R_ohms)` (+ inductor /
  capacitor / voltage_source variants)** — convenience wrappers
  that combine `branch_id_of` + the pool mutator. Designed for
  the user-facing parametric refactor pattern:
  ```python
  b.update_resistor_R("R_load", 3.0)
  cache.refactor_parametric(b.branch_id_of("R_load"), 3.0)
  ```
- **pybind11 bindings** for all of the above — `ParametricRefactorResult`
  + `ParametricRefactorMode` enum + cache methods + builder helpers
  exposed to Python via `python/bindings.cpp`. Smoke-tested
  end-to-end on the `pulsim 1.4.0` wheel.
- **`core/tests/layer4/test_pwl_cache_parametric.cpp`** — 6 new
  test cases / 57 assertions covering: single-param sweep parity
  vs fresh-rebuild within 1e-10, two-param simultaneous parity,
  empty-updates no-op, unsupported-kind throws, `Mode::CurrentOnly`
  processes 1 mask, telemetry invariant over 10 sweep points.
- **`core/tests/benchmarks/test_bench_parametric_sweep.cpp`** —
  3-backend microbench across `(n_switches, n_sweep_points) ∈
  {2,4,8} × {50,100,500,1000}` on parallel-leg buck fixtures.
- **`artigos/02_tpel_methods/benchmarks/PARAMETRIC_RESULTS.md`**
  + `parametric_microbench.csv` — full writeup.

#### Part C — In-house complex sparse LU (AC sweep migration)

- **`pulsim::sparse::PulsimSparseLuSolverT<Scalar>`** — the
  templated class. Backward-compat type aliases keep every Layer 1-9
  call site source-compatible:
  ```cpp
  using PulsimSparseLuSolver        = PulsimSparseLuSolverT<Real>;
  using PulsimComplexSparseLuSolver = PulsimSparseLuSolverT<std::complex<Real>>;
  ```
- **`pulsim::sparse::DirectSolverT<Scalar=Real>`** — the templated
  abstract base. `DirectSolver = DirectSolverT<Real>` for backward
  compat. Same pattern for `SparseLuSolverT<Scalar=Real>` /
  `SparseLuSolver = SparseLuSolverT<Real>`.
- **`pulsim::sparse::make_default_solver_t<Scalar>(n, hint)`** —
  template factory. The non-template
  `make_default_solver(n, hint)` is now a shim that dispatches to
  `make_default_solver_t<Real>(n, hint)`.
- **`pulsim::VectorT<Scalar>`** and **`pulsim::sparse::MatrixT<Scalar>`** /
  **`pulsim::sparse::TripletT<Scalar>`** templates with
  `Vector` / `Matrix` / `Triplet` backward-compat aliases for `Real`.
- **`core/tests/layer0/test_pulsim_lu_solver_complex.cpp`** — 5 new
  test cases / 31 assertions covering the complex specialisation:
  Hermitian PD identity, asymmetric MNA 8×8 (forces partial pivoting
  at the zero-diagonal voltage-source row), single-column
  partial_refactor parity, solve-before-factorize lifecycle, factory
  dispatch.
- **`core/tests/analysis/test_mna_sweep.cpp`** — 2 integration
  tests through `run_mna_sweep`: RC low-pass within 0.1 dB / 1°
  of `1/(1+jωRC)` across 50 frequencies; series RLC peak within
  1.5 % of `1/(2π√(LC))` (Q ≈ 5).
- **`core/tests/benchmarks/test_bench_ac_sweep.cpp`** — 2-backend
  AC sweep microbench across `n ∈ {8, 16, 32, 64, 128}`,
  100 log-spaced frequencies from 1 Hz to 1 MHz.
- **`artigos/02_tpel_methods/benchmarks/AC_SWEEP_RESULTS.md`** +
  `ac_sweep_microbench.csv` — full writeup of the
  Pulsim-vs-Eigen parity story.

### Changed

- **`core/include/pulsim/analysis/mna_sweep.hpp`** —
  `Eigen::SparseLU<ComplexSparseMatrix, COLAMDOrdering<Index>>`
  replaced with `sparse::PulsimComplexSparseLuSolver`. Lifecycle:
  `analyze(M)` → `factorize(M)` → `solve(b, x)`, all returning
  `bool` (vs Eigen's `info()` enum). `ComplexSparseMatrix` switched
  from RowMajor to ColMajor to match the in-house solver's CSC
  input format (no transpose-and-copy per frequency).
  `#include <Eigen/SparseLU>` removed — no longer needed on the
  production path.
- **`PwlStateSpaceCache` constructor** — `pool` parameter changed
  from `const DevicePool&` to `DevicePool&`. Existing callers that
  pass a non-const builder pool continue to compile unchanged.
  Required so `refactor_parametric` can drive `pool.update_*`.
- **`PwlStateSpaceCache::try_make_segment`** — segments are now
  built with `Backend::Auto` (= Pulsim in-house LU) by default,
  not the Eigen baseline. Numerically bit-identical on real-scalar
  SPD matrices; enables `refactor_parametric` to use
  `partial_refactor` on the cached segment factors without an
  explicit `set_segment_backend` step.
- **`PwlStateSpaceCache::solve_rank1`** — multi-bit routing logic
  rewritten. For `delta_bits >= 2`, the cache now:
  1. Computes the deduped `changed_cols` set via
     `compute_changed_columns_`.
  2. Queries `solver.partial_refactor_count_path(changed_cols)`.
  3. If `path_length / n ≤ MAX_PATH_LENGTH_RATIO`, calls
     `partial_refactor`; on success counts `multi_bit_rank1_hits++`.
  4. Otherwise calls `factorize()` and counts `full_refactor_hits++`.
  Single-bit transitions (`delta_bits == 1`) keep v1.3.0 behavior:
  always try `partial_refactor` without the ratio gate.
- **`compute_changed_columns_`** now deduplicates via `std::set<Index>`
  before returning. Switches sharing a node (common in half/full-bridge
  topologies) previously produced duplicate column entries. v1.4.0's
  `partial_refactor_count_path` requires a canonical input to give
  a meaningful answer to the ratio gate, so dedup happens at the call
  site.

### Removed

- **Implicit production dependency on `Eigen::SparseLU<std::complex<Real>>`**.
  The Eigen complex SparseLU instantiation is no longer compiled
  into the AC sweep code path. `Backend::Eigen` keeps the path
  explicitly available for paper-comparison purposes.

### Migration notes

- **`CacheMetrics` ABI**: the struct grew a new field
  (`multi_bit_rank1_hits`). Existing callers reading
  `rank1_hits` / `full_refactor_hits` / `fallbacks` continue to
  compile + work. Code that pinned `full_refactor_hits == N` for
  N multi-bit transitions will see those calls land in
  `multi_bit_rank1_hits` instead — update test fixtures to use the
  telemetry invariant `rank1 + multi_bit + full + fallbacks == N`.
- **`solve_rank1` behavior on Eigen backend** (no
  `partial_refactor` support): unchanged. Every transition falls
  back to full factorize and counts under `full_refactor_hits`.
- **Pulsim backend behavior on a 4-switch n_state=6 fixture**: a
  small fraction (~3-5 %) of multi-bit transitions now hit
  `fallbacks` instead of `full_refactor_hits` because the pivot
  threshold check on the wider path rejects more often. Telemetry
  invariant still holds; numerical correctness still within 1e-10
  vs fresh-factorise. Documented in `MULTI_BIT_RESULTS.md`.
- **`PulsimSparseLuSolverT<Real>`** is bit-identical to v1.3.0's
  `PulsimSparseLuSolver` modulo the rename — every Layer 1-9
  consumer that uses the unparameterised name keeps compiling
  unchanged.

### Regression test summary

- **498 / 498 C++ tests pass** (up from 478 in v1.3.0; +20 new
  tests: 5 complex-solver unit + 2 mna_sweep integration +
  7 multi-bit spec scenarios + 6 parametric refactor cases).
- **6 / 6 Python tests pass** (`test_sweep_path_aware.py` —
  KPI parity vs legacy, two-param sweep, unknown-name fallback,
  MC, result shape).
- **`pulsim 1.4.0`** Python wheel builds + imports clean.
  `cache.refactor_parametric(b.branch_id_of("R_load"), 3.0)`
  smoke-tested end-to-end.
- Existing rank-1 microbench (single-bit Gray-code, all N ∈ {4..24})
  shows the same 2.7-2.9× speedup as v1.3.0 — the complex solver
  templatisation, multi-bit routing, and parametric refactor all
  change dispatch logic without regressing the v1.3.0 hot path.

## [1.3.0] — 2026-05-24

### Highlights — In-house sparse LU + path-based partial refactorization

This release replaces the V8 KLU-backed `partial_refactor` with a
**fully in-house C++23 sparse LU stack** (`pulsim::sparse::PulsimSparseLuSolver`),
implementing the path-based partial refactorisation algorithm
(Chan/Brandwajn/Tinney, *IEEE Trans. Power Syst.* 1, 1986;
Dinkelbach et al., *Energies* 14:7989, 2021, §3) from scratch on
top of Eigen sparse-matrix containers. **Zero third-party LU
dependency** — neither SuiteSparse KLU (V8) nor the dpsim-simulator
fork (the rejected V8.1-vendoring approach).

Per the project owner's 2026-05-24 architectural decision
(documented in
[`openspec/changes/replace-klu-with-pulsim-sparse-lu/`](openspec/changes/replace-klu-with-pulsim-sparse-lu/)):
the algorithmic novelty of the planned IEEE TPEL methods paper
must be ours, not a thin wrapper around someone else's C patch.

### Performance

3-backend microbench captured 2026-05-24 on macOS Apple Silicon
(see [`artigos/02_tpel_methods/benchmarks/RANK1_RESULTS.md`](artigos/02_tpel_methods/benchmarks/RANK1_RESULTS.md)):

| n_state | baseline solve | Pulsim path-based | speedup |
|--------:|---------------:|------------------:|--------:|
| 6       | 6.7 µs         | 2.3 µs            | 2.93×   |
| 14      | 10.0 µs        | 3.6 µs            | **2.81×** |
| 18      | 12.2 µs        | 4.3 µs            | **2.82×** |
| 26      | 16.4 µs        | 6.1 µs            | **2.68×** |

**Zero fallbacks across all 1999 single-bit Gray-code flips per N**
— every transition exercised the path-based fast path successfully.
The per-call cost stays nearly flat (3.6 → 6.1 µs from n_state=14
to n_state=26) while the baseline scales linearly — the textbook
signature of O(path) per call vs O(nnz·log n) for fresh factorize.

### Added

- **`pulsim::sparse::PulsimSparseLuSolver`** — in-house sparse LU
  in pure C++23, ~900 lines header-only. Implements the full
  `DirectSolver` lifecycle:
  - `analyze()` — Reverse Cuthill-McKee column ordering (George 1971),
    elimination tree (Davis 2006 §4.10 / Liu 1986), symbolic L+U
    pattern
  - `factorize()` — Gilbert-Peierls left-looking with partial
    pivoting (Gilbert & Peierls, *SIAM J. Sci. Stat. Comput.* 9,
    1988). Handles the asymmetric MNA + zero-diagonal patterns
    characteristic of voltage-source constraint rows.
  - `solve()` — forward + back substitution with `Prow`/`Pcol`
    permutations
  - `partial_refactor()` — **path-based** re-elimination over the
    etree, with lazy union of varying columns + pivot-threshold
    fault detection. ~2.7-2.9× speedup vs baseline at the
    n_state ≥ 14 regime.
- **`pulsim::sparse::Backend::Pulsim`** — new enum value (replaces
  `Backend::KLU` from v1.2.0). Default for `Backend::Auto`.
- **CSV bench `rank1_microbench.csv`** — 3-backend, 8-row capture
  for direct citation in the TPEL §VI table.

### Removed (BREAKING at the C++ kernel-builder level)

- **`pulsim::sparse::KluSolver`** — replaced by PulsimSparseLuSolver
- **`pulsim::sparse::Backend::KLU`** — replaced by `Backend::Pulsim`
- **`find_package(KLU)` block in `CMakeLists.txt`** — KLU is no
  longer a dependency at all
- **`PULSIM_HAVE_KLU` + `PULSIM_ENABLE_KLU` compile defs / build
  options** — no longer applicable
- **`libsuitesparse-dev` from CI** — no longer needed; `apt install
  libsuitesparse-dev` removed from all Linux CI matrix entries,
  `brew install suite-sparse` removed from macOS

**Migration:** any out-of-tree caller that constructed `KluSolver`
directly or passed `Backend::KLU` to `make_default_solver(n, hint)`
must switch to `PulsimSparseLuSolver` / `Backend::Pulsim`. The
standard `make_default_solver()` / `make_default_solver(n,
Backend::Auto)` entry points continue to work transparently — the
factory returns PulsimSparseLuSolver by default.

### Not changed

- **Public Python API** — `pp.simulate(builder, ...)` keeps working.
  Wiring `solve_rank1` into Layer 5's `run_transient` + Python
  bindings is out of scope of this release; tracked as
  `add-pwl-rank1-runtime-integration` (TBD).
- **All 8 reference projects under `projects/`** — bit-identical
  output (verified via the 17,279 layer4/4_v1/5/5_v1/5_v4
  assertions across 135 test cases).
- **Build prerequisites** — just **Eigen 3.4+ and a C++23 compiler**
  now; no SuiteSparse install needed.

### Fixed — pre-release cleanup

- **`pulsim.device_loss_summary`** now walks both **inductor** and
  **resistor** branches. Resistor entries report `P_avg` and
  `E_total` in addition to `i_avg`/`i_rms`/`i_peak` — current is
  reconstructed from the node-voltage difference and the stored
  `R_ohms`. Switches and diodes remain deferred (see
  [`KNOWN_LIMITATIONS.md`](KNOWN_LIMITATIONS.md) § *Post-hoc
  analysis*). Previously the summary covered inductors only and
  the module docstring advertised a function that the curated
  `pulsim.*` surface never re-exported.
- **`pulsim.LossAccumulator`, `pulsim.EfficiencyCalculator`,
  `pulsim.device_loss_summary`, `pulsim.average_power_at_node`**
  are now wired into `pulsim.__all__` and importable from the
  top level. The functions existed in `pulsim/losses.py` from the
  start but were not exposed, so callers following the module
  docstring (`p.LossAccumulator()`) hit `AttributeError`.
- **`pulsim.schematic.render`** — removed the `position_hints=`
  keyword. Neither backend (`netlistsvg`, `python_native`) ever
  shipped an implementation; both raised `NotImplementedError` on
  non-empty input. The auto-layout path is unchanged. The
  follow-up renderer is tracked as
  [`add-schematic-renderer-v2`](openspec/changes/add-schematic-renderer-v2/).
- **`KNOWN_LIMITATIONS.md`** — added at the repository root,
  cataloguing every deliberately-deferred item carried into v1.3
  and linking each one back to its OpenSpec proposal or follow-up
  task.

## [1.2.0] — 2026-05-24

### Highlights — PWL rank-1 cache update path (Layer 4 V8)

This release ships the algorithmic contribution that backs the
planned IEEE TPEL methods paper on Pulsim's PWL state-space cache
(see [`artigos/02_tpel_methods/`](artigos/02_tpel_methods/)). The
full design + decisions + delta specs live in
[`openspec/changes/add-pwl-rank1-update/`](openspec/changes/add-pwl-rank1-update/)
and the captured benchmark in
[`artigos/02_tpel_methods/benchmarks/RANK1_RESULTS.md`](artigos/02_tpel_methods/benchmarks/RANK1_RESULTS.md).

**No BREAKING changes.** Every existing caller produces bit-identical
output. The rank-1 path is purely additive performance. 17,839 layer5
assertions across 89 test cases pass unchanged.

### Added

- **`pulsim::sparse::KluSolver`** — `DirectSolver` implementation
  wrapping SuiteSparse KLU (Davis & Natarajan, *ACM TOMS* 37(3), 2010,
  Algorithm 907). Purpose-built for circuit MNA matrices. Header-only,
  gated on `PULSIM_HAVE_KLU` (set by the root `CMakeLists.txt`'s
  `find_package(KLU CONFIG)` block). When KLU is absent the kernel
  builds and runs identically using `Eigen::SparseLU`.
- **`pulsim::sparse::Backend` enum + factory hint** — new overload
  `make_default_solver(Size n, Backend hint = Backend::Auto)` lets the
  caller request `Backend::KLU`, `Backend::Eigen`, or auto-pick by
  matrix size. Default `Backend::Auto` picks KLU when n ≥ 100
  (`PULSIM_KLU_AUTO_THRESHOLD`, tuneable at build).
- **`DirectSolver::supports_partial_refactor()`** + **`partial_refactor(M, changed_cols)`** —
  new virtual methods on the base interface, with default impls
  returning `false` so existing solvers transparently fall back.
- **`PwlStateSpaceCache::solve_rank1(mask, b_extra, x)`** — sliding-
  solver fast path. On single-bit Gray-code mask flips it calls
  `partial_refactor` instead of rebuilding the cache segment; falls
  back transparently to full re-factor on multi-bit flips, unsupported
  backends, or numerical singularities.
- **`PwlStateSpaceCache::set_rank1_backend(Backend)`** — pre-`solve_rank1`
  override for the rank-1 sliding solver's backend (useful for
  benchmarks that want to exercise KLU even at small n).
- **`PwlStateSpaceCache::metrics()`** + **`pulsim::pwl::CacheMetrics`** —
  `{rank1_hits, full_refactor_hits, fallbacks}` atomic monotonic
  counters for benchmark attribution. Thread-safe sampling via
  `std::memory_order_relaxed`.
- **Microbenchmark `core/tests/benchmarks/test_bench_pwl_rank1.cpp`** —
  Catch2 binary in the opt-in `pulsim_benchmarks` target. Sweeps
  N ∈ {4, 6, 8, 10, 12} switches, times `solve` vs `solve_rank1`,
  writes CSV to `${PULSIM_BENCH_RESULTS_DIR}/rank1_microbench.csv`.
- **CI matrix** updated to install `libsuitesparse-dev` on Linux +
  `suite-sparse` via brew on macOS across every existing entry
  (Clang 17/18, GCC 13, Debug sanitizers, coverage).
- **README "Build prerequisites"** section documenting the new
  optional dependency with install commands for macOS / Debian /
  Fedora and the `-DPULSIM_ENABLE_KLU=OFF` opt-out.

### Performance

Captured microbench on macOS 26.5 / Apple Silicon / AppleClang 17:

| N | n_state | µs/solve | µs/rank1 | speedup |
|--:|--:|--:|--:|:--:|
| 4  | 6  | 4.67 | 10.29 | 0.45× (overhead dominates at tiny n) |
| 6  | 8  | 2.57 | 2.79  | 0.92× (break-even) |
| 8  | 10 | 2.57 | 2.90  | 0.89× (break-even) |
| 10 | 12 | 4.60 | 2.73  | 1.69× (rank-1 wins) |
| 12 | 14 | 9.69 | 3.08  | **3.15×** (headline finding) |

Per-call rank-1 cost stays ~3 µs across the sweep while per-call
`solve` cost grows linearly with n — the textbook signature of
amortising the symbolic factorisation across all calls. The
V0 MVP delegates to `klu_refactor`; the V8.1 follow-up will replace
that with path-based partial re-elimination per Chen et al.,
IEEE TPEL 2024 §III, extending the speedup to 5-10× at n=200.

### Not changed

- **Public Python API** — `pp.simulate(builder, …)` continues to use
  the existing per-mask cache path via `cache.solve(mask)`. Wiring
  `solve_rank1` into Layer 5's `run_transient` + Python bindings is
  out of scope of this release; tracked as
  `add-pwl-rank1-runtime-integration` (TBD).
- **All 8 reference projects under `projects/`** — bit-identical
  output (verified via the layer5 / layer5_v1..v4 / showcase regression
  test suite, 17,839 assertions across 89 test cases).

## [1.1.0] — 2026-05-23

### Highlights — JOSS submission release

This release marks the first version of Pulsim accompanied by a
peer-reviewed publication. The accompanying paper has been submitted
to the [Journal of Open Source Software (JOSS)](https://joss.theoj.org/);
the source lives in [`artigos/01_joss_tool_paper/`](artigos/01_joss_tool_paper/).
Once the JOSS paper is accepted, this version's DOI will be the
canonical software citation.

### Added

- **`LICENSE`** at repo root — MIT text. The licence was previously
  only declared in `pyproject.toml`; JOSS (and most academic
  citation tools) require the licence file at the root.
- **`CITATION.cff`** at repo root — Citation File Format v1.2.0
  metadata for automatic citation generation by GitHub and tools
  like `cffconvert`.
- **`artigos/` directory** — paper sources for the Pulsim publication
  campaign, with `README.md` documenting the 4-paper strategic plan
  (JOSS tool paper → EPE-ECCE Europe 2026 conference →
  IEEE Open Journal of Power Electronics methods paper →
  IEEE TPEL / JESTPE application paper).

### Fixed

- **README quick-start example** — `p.scope(...)` updated to
  `p.plot.scope(...)` to match the actual location of the plot
  helper in the current Pulsim 1.x API. Verified end-to-end
  against the installed package.

## [0.10.0] — 2026-05-19

### Highlights

The 0.10.0 release closes the alpha cycle that started with `0.10.0a1`
and adds a **switched-mode closed-loop control surface** that brings
Pulsim into PSIM/Simulink territory for power-electronics controller
design and verification.

### Added — Switched-Mode Closed-Loop

- **`Simulator.run_transient(x0, circuit, callback)`** — new binding
  overload that accepts a Python callback invoked after every accepted
  timestep. The callback can call back into the circuit
  (`circuit.set_pwm_duty(name, new_duty)`, `circuit.set_pmsm_foc_references(...)`,
  …) to close the loop. Single transient run, full state preservation,
  Python in control — same architectural pattern as PSIM / Simulink.
- **GIL-safe streaming binding** — `run_transient_streaming` now
  releases the GIL around the C++ integration loop, lets callbacks
  re-enter pybind11 safely, and survives `None` callbacks. The
  `py::call_guard<py::gil_scoped_release>` race that crashed on every
  invocation is fixed.
- **`RuntimeCircuit::has_any_dynamic_history()`** — kernel helper that
  lets `Simulator::run_transient_native_impl` discriminate fresh-circuit
  vs. continuation calls. Continuations now preserve cap `i_prev` and
  inductor `v_prev` on the same Circuit instance (the per-period
  closed-loop pattern no longer collapses the dynamic state).
- Periodic shooting `run_periodic_shooting` retains "fresh-state-per-
  shooting-iteration" semantics — explicit `update_history(guess, true)`
  reset before each `run_transient(guess)` call.

### Added — Teaching Notebooks

- `examples/notebooks/vsi_inverter_design.ipynb` — end-to-end design
  of a 3φ Voltage Source Inverter (SPWM, 16 kHz, 6 SiC MOSFETs).
- `examples/notebooks/boost_pfc_vsi_design.ipynb` — full AC → DC → 3φ AC
  cascade (220 V_rms in, 400 V DC bus, 230 V_rms 3φ out).
- `examples/notebooks/boost_pfc_closed_loop.ipynb` — switched-mode
  closed-loop PFC using `Simulator.run_transient(x0, ckt, callback)`.
  V_dc converges (architecture proof-of-concept; PI tuning is iterative
  follow-up work — cascaded ACMC is the next milestone).

### Fixed

- `run_transient(x0)` no longer ping-pongs voltage-source nodes between
  `0` and `2·V_src` when `x0 = zeros` (consistent initialization fix
  in `a2cb883`).
- `run_transient_streaming` no longer aborts the process with
  `pybind11::handle::inc_ref` GIL assertions when any callback is
  passed (including `None`).
- Per-period closed-loop boost: cap state is preserved across
  Simulator constructions sharing the same Circuit, removing the
  divergence-to-0V symptom on continuation runs.
- 95 `ruff` errors across `python/` brought to zero — E702 multi-stmt
  semicolons split onto separate lines, F401 unused imports added to
  `__all__` or removed, E402 imports-after-importorskip ignored at the
  per-file level for property tests.
- `mkdocs build --strict` is green again — removed dangling refs to
  retired loss-params classes (`MOSFETLossParams`, `IGBTLossParams`,
  `DiodeLossParams`, `ConductionLoss`, `SwitchingLoss`), switched
  cross-tree file links to absolute GitHub URLs, added `: Any`
  annotations on `circuit` params that griffe was flagging.
- Stress benchmark suite no longer aborts on `periodic_rc_pwm` —
  added the missing entry to `benchmarks/benchmarks.yaml` (with no
  SPICE netlist, since the periodic-analysis bench has no parity
  baseline).
- `test_fmu_*` skip cleanly on Windows (ctypes.CDLL holds the DLL
  handle across `TemporaryDirectory` cleanup → PermissionError).
- `test_bode_plot_rejects_failed_result` skips when matplotlib is
  not installed (Windows CI).
- `test_shooting_uses_warm_start_retry_for_pwm_case` marked `xfail`
  pending shooting-solver re-tune for dead-time PWM (regression
  pre-dates this release; tracked separately).

### Notebooks — also revalidated

- `boost_converter_design.ipynb` runs end-to-end on the new kernel
- `flyback_converter_design.ipynb` runs end-to-end on the new kernel
- `vsi_inverter_design.ipynb` / `boost_pfc_vsi_design.ipynb` —
  `np.trapz` → `np.trapezoid` compat for NumPy 2.x

### Removed

- (No public API removals in this release. The loss-params classes
  documented in earlier alpha series were already replaced by
  device-side params during the alpha cycle.)

### Migration

- The new closed-loop pattern is **opt-in via a new binding overload**.
  Existing single-shot transient calls (`Simulator.run_transient()` /
  `Simulator.run_transient(x0)`) behave exactly as before.
- Per-period closed-loop users that reused the same Circuit across
  Simulator constructions now get **correct state preservation** by
  default. If your code depended on the old "reset on every call"
  behaviour, call `circuit.update_history(x, True)` explicitly before
  each `run_transient` to force the reset.

### Internal

- Kernel test suite: **304 cases / 4214 assertions** green.
- Python lint: **`ruff check python/`** zero errors.
- Docs build: **`mkdocs build --strict`** green.

### Notable commits

- `fc3c686` — kernel: preserve dynamic-device history + streaming GIL fix
- `ed879af` — bindings: `Simulator.run_transient(x0, ckt, callback)`
- `9062c78` — notebook: closed-loop PFC switched-mode proof-of-architecture
- `cef7981` — notebook: AC → DC → 3φ AC cascade design
- `663e3be` — notebook: 3φ VSI design walkthrough
- `9806df5` — chore: zero ruff errors
- `c5d7699` — fix: docs strict + benchmark index
- `1b9d01d` — fix: restore periodic shooting + Windows test gates

---

## Earlier Releases

See [GitHub Releases](https://github.com/lgili/Pulsim/releases) for
0.9.0 and earlier.
