# Design notes: update-3.0-follow-ups

## Forward converter: the chatter floor

Diagnosis and cure design for task group 6 (`trbdf2` without `dt` holds `D_rec` in a forbidden
state on `projects/converters/forward`). Measured 2026-12-05 on the 3.0.0 release tree
(commit 3ee7bd9d, macOS). Nothing was built: the counters come from
`res._trbdf2_stats`. The trace of forced accepts comes from the existing binding
`pulsim.run_transient_trbdf2(..., trace_forced=True)`. That call was checked to be the same run as
`simulate()`: every counter is identical at 10 ms / `rtol` 1e-3. The probes are
`probes/forward_chatter_stats.py` (`sim 10e-3 rtol=1e-3` for the counters, `direct 40e-6 1e-5`
for the forced-accept trace) and `probes/forward_chatter_window.py`
(`2e-4 2e-7 14.1666666e-6 14.16667e-6` for the 0.2 ms rows); their docstrings list the arguments.

Each statement below is labelled with its source: **code** (read in
`core/include/pulsim/solver/trbdf2_transient.hpp`), **measured** (a probe printed it), or
**hypothesis** (not instrumented).

### Mechanism

1. **The floors scale with the run, not the circuit** (code, lines 1914-1931). Without `dt`,
   `h_max = span / 1000`, `span_ref = span`, `h_min = span_ref * 1e-11` and
   `h_chatter = span_ref * 1e-7`. At 10 ms this gives `h_min` = 1e-13 s and `h_chatter` = 1e-9 s;
   at 0.2 ms it gives 2e-15 s and 2e-11 s. Measured: a 40 us run with `h_max = 1e-5` (so
   `span_ref` = 10 ms) reproduces the 10 ms run's steps to the digit: 1.84e-12 s, 1e-9 s,
   6.91e-13 s, ... So the floors decide the outcome. The run length matters only through them.
2. **The circuit has two time constants at Q1's turn-off** (measured, 0.2 ms run, which resolves
   them):
   - The leakage mode, about 2.3e-14 s (`D_rec` current 0.0300 -> 0.0179 A in 1.17e-14 s). Inside
     this mode `D_rec`'s current reaches zero.
   - The magnetizing mode through `R_off` = 1e9 Ohm, about 2.2e-11 s (primary current 7.70 -> 1.01
     mA in 4.56e-11 s).

   The task notes' "about 1e-11 s" is the second one. **The 10 ms `h_min` (1e-13 s) is 4 times
   longer than the first mode.**
3. **At 10 ms, `D_rec`'s turn-off cannot be landed** (measured + code). The step after the edge
   is 1.84e-12 s. It ends with `D_rec` ON at
   +0.021 A and `sw` at 9.8e6 V. That current reaches zero in roughly 1e-14 s, which is inside
   `dt_floor = max(h_min, 1e-4 h)` = 1e-13 s.
   - The crossing therefore takes the zero-time "chatter-safe" path (code, about lines
     4774-4797), not Illinois localization.
   - Its probes flip no bit (measured: no commutation event is recorded at t = 14.166668511 us).
     The code then retakes the step at the same h (lines 4874-4890).
   - The trace shows 4 forced-accept attempts at `h_min` at that instant (err 222.5, unknown
     `T1.s`), then the guard's give-up. Hypothesis: why the probes read `D_rec` as still
     conducting. No probe signal was instrumented.
4. **The give-up asks for a short step; the floor overrides it** (code). When the guard is
   exhausted (lines 4895-4958), it sets `chatter_exhaust_t = t`. It finds no bit to change from the
   step's end state (inferred from the trace counts). It then rejects with
   `h = max(h * 1e-2, h_min)`: the comment says "Take a SHORT step with the bits as they are".
   - The next attempt computes `h_lo = h_chatter` because it is inside the window
     `t - chatter_exhaust_t <= 1e3 * h_chatter` (lines 3780-3782). It then clamps `h` up to
     `h_lo` (line 3793).
   - So the "short" step becomes 1e-9 s: 10^4 times the step the guard gave up on, 5e4 times the
     leakage mode and 50 times the magnetizing mode.
   - That step is the 1 ns step. Measured (trace): `t` = 14.166668511 us, `h` = 1e-9, err = 278.5
     with the Hosea-Shampine filter on, unknown `T1.p`.
   - It is accepted by the forced-accept branch at line 4575 (`err > 1 && h <= h_lo`).
   - It ends with the body diode ON, `D_rec` OFF and the primary current at -0.338 A (measured).
   - **The guess in the brief is confirmed:** the 1 ns step is the `h_chatter` floor, taken as a
     forced accept. It is not `h_mem_gate`, a probe step or the x5 ladder.
5. **The floor renews itself** (code + measured). Every later step crosses `D_rec` again
   (+183 / -163 V alternating over 1 ns and 6.9e-13 s steps). Each crossing gives up again, and
   each give-up moves `chatter_exhaust_t`, which reopens the `span_ref * 1e-4` window. Counts at
   10 ms / `rtol` 1e-3: 24 180 chatter breaks and 149 966 forced accepts against 66 209 accepted
   steps.
   - Side finding (code): `n_forced_accepts` is counted before the event check, so attempts the
     chatter guard then rejects are counted too. That is why it exceeds `n_accept`.
6. **Tighter `rtol` fails earlier** (measured). At `rtol` 1e-5 and 1e-7 the same sequence (four
   attempts at `h_min`, then a forced 1 ns step with err 2.3e4 and 1.9e6) happens already at the
   FIRST turn-off, t = 4.1666667 us.

### Why 0.2 ms works, and why `dt` <= 1e-7 works

- **0.2 ms (measured):** `h_min` is 2e-15 s, below the 2.3e-14 s leakage mode. Two things follow:
  - The engine follows the decay in 1.2e-14 s steps and lands `D_rec`'s turn-off as an ordinary
    event at 14.166666948 us (a 6.6e-15 s step).
  - The chatter guard does not trip at this edge. It trips 3 times in the whole run, which is
    under the warning threshold.

  So at 0.2 ms the guard does not trip. It is not that the floor is merely comparable to the decay.
- **`dt` = 1e-7 (measured):** this sets `h_max`, so `span_ref` = 1e-4, `h_min` = 1e-15 and
  `h_chatter` = 1e-11. The run gives 28 breaks, 368 forced accepts and V_o 4.47693 V.
- **`dt` = 1e-6:** `h_min` = 1e-14 and `h_chatter` = 1e-10.
  - The turn-off still falls inside `h_min` (the last decay step is 1e-14 s and `D_rec` is at
    3.5 mA), so the guard gives up (2 056 breaks).
  - The floor step is 1e-10 s, about 5 magnetizing time constants, and V_o is still right
    (4.47693 V). A held-diode warning remains, naming Q1's body diode, not `D_rec`.

### Evidence table (10 ms run unless stated otherwise; `rtol` 1e-3 unless stated otherwise)

| run | h_min / h_chatter (s) | step after 2nd turn-off | chatter breaks | forced accepts | V_o (V) | min i(T1.p) (A) |
|---|---|---|---|---|---|---|
| default | 1e-13 / 1e-9 | 1.84e-12, then 1e-9 (forced, err 278) | 24 180 | 149 966 | 4.5692 | -2068 |
| 40 us, h_max 1e-5 | 1e-13 / 1e-9 | identical to default | 55 | 321 | (n/a) | -0.338 |
| 0.2 ms | 2e-15 / 2e-11 | 1.69e-13, 1.2e-14 ... (D_rec landed) | 3 | 61 | (start-up) | 0 |
| h_max 1e-6 | 1e-14 / 1e-10 | 1.1e-14 x6, 1e-14, then 1e-10 | 2 056 | 18 937 | 4.47693 | -0.002 |
| h_max 1e-7 | 1e-15 / 1e-11 | 1.2e-14 ... | 28 | 368 | 4.47693 | 0 |
| `rtol` 1e-5 | 1e-13 / 1e-9 | 1 ns forced step at the 1st turn-off (err 2.3e4) | 9 603 | 57 602 | 9.0033 | -1382 |
| `rtol` 1e-7 | 1e-13 / 1e-9 | 1 ns forced step at the 1st turn-off (err 1.9e6) | 2 571 | 16 074 | 7.3097 | -7968 |

The V_o and minimum-current figures for the `rtol` 1e-5 / 1e-7 rows and the default row's -2068 A
come from the task notes (`probes/forward_step_floor.py`). The rest were measured today.

### Where the floor comes from

- `f653b3f1` ("stop the h_min grind at a line-inductance commutation") added `h_chatter` and the
  window. The case was a V_th = 0.7 (and V_th = 0) diode bridge behind 1 mH of line. With all
  bridge bits OFF, the line inductor sees only g_off (a 1 ps mode). The LTE read that mode's kink
  as error at every h, and h sat at `h_min` until `max_steps`: an abort after 73 s.
- `76bf0ea2` then filtered the error estimate inside the same window (Hosea-Shampine). This took
  the phase-shift full bridge from 3.37 M to 16 k forced accepts.
- `15be0c32` removed one source of false give-ups after a gate edge (case A).
- `309709fa` re-expressed `span` as `span_ref` (bit-identical while `h_max = span/1000`).

The floor exists so that an error estimate the stages actually damp (a stiff L*g_off artifact)
cannot pin h at `h_min`. Its value (`span * 1e-7`) is circuit-blind. Here it lands on a decay whose
error is real: err stays 278 to 1.9e6 even with the filter on.

### Cure options

**A. Size the floor by the step the guard gave up on** (`h_lo = min(h_chatter, K * h_giveup)`),
and exempt the guard's own short step from the floor.
- Changes: a few lines at 3780 and 4951-4955.
- Weakness: the grind it was built for also gave up at `h_min`, so any K that keeps the bridge
  fixed (`K * h_min = span * 1e-7` means K = 1e4) gives the forward converter the same 1 ns.
- Rejected on that arithmetic alone.

**B. Scale the floors with the learned switching period.** Use
`span_ref_eff = min(span_ref, 10 * T_sw)` once `gate.learn_period` knows T_sw, so that
`h_min`/`h_chatter` stop being constants.
- Evidence: the `h_max` = 1e-7 proxy above (V_o 4.47693, 28 breaks) is what B would give here.
  That proxy also caps `h_max` and costs 2.5 times the steps; B alone would not cap `h_max`.
- Risks:
  - It moves the floors of nearly every PWM run without `dt`: a large part of the 380 trbdf2
    identity cells.
  - The floors become non-constant mid-run, which touches snapshots and resume.
  - Smaller floors are exactly where grinds come back.

**C. Land sub-floor crossings instead of chattering.** When the crossing estimate is inside
`dt_floor` and the probes flip nothing, take one step to the estimated zero, even below `h_min`
(bounded by `t_ulp`).
- This is what the 0.2 ms run does naturally.
- Risk: the chatter-safe path was added because femtosecond landings corrupted the flyback's charge
  bookkeeping by 60 mV at `rtol` 1e-6 (comment at about line 4789). C reopens that.

**D. The floor accepts only the error it was built to ignore. (Recommended.)**
- Rule: inside the window, a step at `h_lo = h_chatter` whose *filtered* estimate is still above
  tolerance carries real error, not the damped stiff artifact.
- Action: reject it, close the window (`chatter_exhaust_t` back to its initial value) and let the
  controller shrink normally down to `h_min`.
- Code: the one-shot floor bypass already exists as `newton_below_floor` (line 3789), so the
  change is a branch next to the forced-accept test at line 4575, limited to `!nl_effective`
  (where the filter runs).
- Expected here: the 1 ns step (err 278 to 1.9e6 filtered) is rejected. The decay is then followed
  at the controller's own h (at or above 1e-13 s, below the 2.2e-11 s magnetizing mode), the same
  regime as the `h_max` = 1e-6 row (V_o correct). Hypothesis: not run.
- Risks:
  - The grinds come back if their floor steps had filtered err > 1. The phase-shift full bridge
    still had 16 k forced accepts after the filter, so some do.
  - The threshold may have to be above 1. The threshold is a design guess.
- Does not change the run in any cell whose floor steps all pass the filtered test.

**Recommendation: D, with B as the fallback** if D brings back the bridge or full-bridge grind
beyond its test bounds. Also fix the counter (count a forced accept only once the step is
committed) in the same change. That fix moves `n_forced_accepts` readings: list them with before /
after.

### Tests

Acceptance (new, in `python/tests`, next to the task 6.1 strict xfail it replaces):
- The forward converter (`_build_builder(ForwardParams())`, `make_pwm_switch_fn`,
  `max_event_iterations=8`, `engine='trbdf2'`, no `dt`), 10 ms, at `rtol` 1e-3, 1e-5 and 1e-7:
  - no "commutation rule forbids" warning;
  - V_o (time-weighted, `np.trapezoid`, last 20 %) within 1e-3 relative of the same engine at
    `dt` = 1e-7 and the same `rtol` (4.4769 V at 1e-3). Today's miss is 2 % / 101 % / 63 %.
- A fast unit test that reproduces the 10 ms floors in 0.6 s: 40 us run with `h_max` = 1e-5.
  Assert:
  - min i(T1.p) > -0.01 A (today -0.338 A; resolved runs read 0 to -0.002 A);
  - no held-diode warning.
- Run-length independence: 0.2 / 1 / 3 / 10 ms all without held warnings.

Regression cases that pin the floor's purpose and must not move beyond their bounds:
- `python/tests/test_trbdf2_robustness.py`:
  - `test_line_inductance_bridge_completes_a_long_run` (both parameters, `n_accept < 20_000`,
    V_dc to 0.05 V)
  - `test_v_th_0_line_inductance_bridge_is_not_slow` (`< 5000`)
  - `test_line_inductance_bridge_holds_no_diode_against_its_rule`
  - `test_v_th_0_bridge_runs_full_wave` (the guard's short step: the 18.9 A turn-on)
  - `test_floating_dc_side_leakage_is_not_a_commutation`
  - `test_floating_bridge_with_choke_holds_no_diode` (`n_forced_accepts == 0`)
  - `test_example_psfb_completes_with_a_bounded_step_count` (`< 1_000_000`)
  - `test_example_flyback_grind_is_refused_by_name`
- `python/tests/test_newton_stall_and_mask_chatter.py::test_a_newton_failure_at_the_chatter_floor_does_not_loop`
- `python/tests/test_release_findings_fs5.py`: the case A tests (`test_case_a_*`), where the
  floor once took 174 forced accepts
- `core/tests/dsed/test_trbdf2_transient.cpp`: "TR-BDF2: a line-inductance bridge does not grind
  at one commutation"
- `python/tests/test_engine_auto.py::test_stats_expose_forced_accepts`, if the counter fix lands
- Gate set from `AGENT_RULES.md`: trbdf2 identity 380/380 (cells that move are listed with cause),
  the cost gate (the branch sits in the step loop), and the Eigen 3.4.0 build.

### Cure as landed (task 6.3, measured 2026-12-05, macOS)

- D alone was built first. Forward converter: V_o 4.47701 / 4.47681 / 4.47693 V at `rtol` 1e-3 /
  1e-5 / 1e-7, no held-diode warning. But the phase-shift full bridge
  (`test_example_psfb_completes_with_a_bounded_step_count`) aborted as grinding at 0.34 ms
  (200 000 steps advanced 3.5e-8 s). Its floor steps carry filtered err 1.2 to 1286 (5258
  forced accepts at `h_chatter` to 1.2 ms on 3.0.0, median 4.2), so no threshold on err
  separates them from the forward converter's 225 to 1e7. After a reject its steps at `h_min`
  read err 1e5: shrinking resolves nothing there.
- The separating measure is how often the reject repeats. The forward converter needs 3 to 9
  rejects per turn-off edge (all within 4e-13 s; 227 / 3079 / 5000 in the run). The bridge
  needed more than 1e5 in 1.1e-7 s. Landed: at most 64 rejects within one window
  (`1e3 * h_chatter`); past that the floor is kept for the rest of the run (relearned after a
  resume). The bridge turns it off at 0.3399 ms and completes (150 071 steps to 2 ms).
- `core/include/pulsim/solver/trbdf2_transient.hpp`, before the forced accept.
- Cost (min of 5 interleaved, macOS): buck 0.0 %, three-phase inverter +0.8 % (same steps;
  noise), RC ladder -0.7 %. The forward converter with `dt` = 1e-7 (2 ms) is touched: 42 388 ->
  53 974 steps, +31 % wall, V_o unchanged (4.476930382 -> 4.476930382 V at 10 ms).
- Settled (was "not established"): the filtered estimate (D) alone does NOT keep the phase-shift
  full bridge out of its grind (above). The line bridge tests pass with the landed form.

### Not established

- Why the zero-time probes at t = 14.166668511 us flip nothing. The probe signal was not
  instrumented; one way to settle it is a `trace_forced`-style dump of `cross_idx` and the probe's
  `D_rec` current.
- That the guard's give-up went through the "short step" reject and not the end-state re-decide.
  This is inferred from four forced-accept rows at `h_min` and no event.
- The primary-current proxy at `rtol` 1e-3: -0.027 A on one sample at the 194 us turn-off
  (3.0.0: -2068 A). That sample is inside forced steps at `h_min` = 1e-13 s, longer than the
  2.3e-14 s leakage mode; `h_max` = 1e-6 (`h_min` 1e-14) reads 0 A. Curing it means a smaller
  `h_min` (option B for `h_min`), not done. Its test stays a non-strict expected failure.
  Established 2026-12-09: the edge itself is landed exactly at 194.1667 us; the three steps after
  it, each at `h_min`, alternate Q1's body diode and `D_rec` ON (body ON / `D_rec` OFF, then the
  reverse, then body ON again); the -0.0266 A sample is the first body-diode step, 1.1e-13 s after
  the edge. The exact engine's minimum there is +5.4e-9 A. 20 of 20 draws of a 1e-12 frequency
  fuzz read -0.0266 A.

## Junction temperature: first order under the restart rule

Task 12.2. Tutorial 11 (`docs/tutorials/11-electrothermal-plecs-buck.md`, 20 kHz buck, PLECS-XML
IGBT, Cauer chain 0.4 + 0.6 K/W with 2 mF and 5 mF, `engine='pwl'`, 20 ms). Probe:
`probes/tj_restart_heat_balance.py` (3.0.0, macOS, 2026-12-05).

### Result in one paragraph

The heat is booked correctly; it does not all reach the thermal network. Under the restart rule
the Cauer network receives about 0.114 W less than the booked Q1 heat at `dt` = 1e-6, and that
shortfall is proportional to `dt`. All of it is conduction heat; switching energy arrives
exactly. The loss sits at the two seams of every restart window (the three SDIRK(2,2) steps
after an edge), where a trapezoidal step hands over to a restart step and back. The heat
deposit relies on the capacitor's stored current to carry half of each step's power into the
next step, and the restart steps do not follow that convention. Put the predicted shortfall
back as a DC current into the junction and the junction temperature lands on the `dt` -> 0
value at every step size.

### Measured

Energy balance of the network over the whole run: what the two capacitors hold plus what R1
passed to ambient, minus the booked `E_on + E_off + E_cond_table`. Restart rule on, full
tutorial circuit:

| dt | Tj (C) | booked (W) | network minus booked (W) | predicted by the seam rule (W) | Tj with the predicted shortfall put back (C) |
|---|---|---|---|---|---|
| 1e-6 | 71.0137 | 30.68997 | -0.11441 | -0.11603 | 71.1475 |
| 5e-7 | 71.0752 | 30.69634 | -0.06093 | -0.06179 | 71.1465 |
| 2e-7 | 71.1163 | 30.70064 | -0.02526 | -0.02562 | 71.1458 |
| 1e-7 | 71.1306 | 30.70216 | -0.01278 | -0.01296 | 71.1456 |

Restart rule off: network minus booked equals `-heat_pending` (the final step's queued heat,
0.026 W averaged over the run at both 1e-6 and 1e-7). So there is no loss rate without the rule.
Under the rule `heat_pending` is 0, and the ledger reports every joule as injected
(`heat_injected` = booked), even though the network is short.

Split by kind (separate runs with the same network; switching tables removed, or `V_on` scaled
to zero). Network minus booked over the run, in J:

| run | dt | rule on | rule off (= -pending) |
|---|---|---|---|
| conduction only | 1e-6 | -2.201e-3 | -4.5e-6 |
| conduction only | 2e-7 | -4.86e-4 | -8.8e-7 |
| switching only | 1e-6 | +6.9e-9 | -4.93e-4 |
| switching only | 2e-7 | +3.0e-10 | -4.88e-4 |

Per step, near the edges (conduction only, `dt` = 1e-6, the period starting at 15 ms; powers in
W, energy taken in by the network per step divided by h; from a scratch script that was not
kept, so no probe in `probes/` prints these):

- Turn-on at 15.000 ms. The restart steps end at +1, +2 and +3 us, and take in 0, 8.86 and
  9.34. Each is exactly the power that step injected: rectangular, with no stored-current half.
  The trapezoidal step that follows takes in 9.58, which is (9.34 + 9.83) / 2. So the last
  restart step's power is delivered a second time, by half.
- Turn-off at 15.025 ms. The step before the edge injects 20.41 and takes in 20.18 =
  (19.95 + 20.41) / 2. The restart steps take in 20.89, 0 and 0, each again exactly its own
  injected power. So the second half of the 20.41 is never delivered.

### Read in the code (3.0.0 release tree `p3-simulation`)

- The fixed engine deposits heat booked in step k-1 as a constant power `E / h` on every solve
  of step k. This happens in `advance(opts.dt)` at the step's start
  (`core/include/pulsim/solver/run_transient.hpp:5458`) and in `LossTracker::inject`
  (`core/include/pulsim/solver/loss_tracker.hpp:285`), called from `accumulate_b_extra`
  (`run_transient.hpp:2116`). It is the same power for trapezoidal and restart stages.
- On a trapezoidal step, the capacitor's stored current (`i_prev`) carries the previous step's
  power. The network therefore receives h/2 * (P_(k-1) + P_k): each power arrives half in its
  own step and half in the next. The tracker's header says so
  (`loss_tracker.hpp:25-28`: "the network receives E over two steps (h/2 + h/2) ... a restart
  (BE/SDIRK) step is within one step's heat").
- The restart window is three steps (`RestartPolicy::kSteps = 3`,
  `core/include/pulsim/solver/step/policies.hpp:68`). Its stages build the right-hand side
  without the stored current (`HistoryState::compute_b_extra_backward_euler`,
  `core/include/pulsim/pwl/history_state.hpp:169`, `i_prev` replaced by 0 at line 183). They
  commit with `commit_backward_euler` (`run_transient.hpp:2526`, used at 8410). That commit
  stores stage 2's own derivative (`history_state.hpp:383`, with `extrapolate_previous` at 420),
  which is the full current including the injected power.
- Consequence, per edge, with P_(k-1) the pre-edge step's power and P_(k+2) the window's last
  step's power: the first restart step drops the h/2 * P_(k-1) still owed through the stored
  current; the trapezoidal step after the window delivers h/2 * P_(k+2) a second time. Net:
  h/2 * (P_(k+2) - P_(k-1)).
- The switching energy is booked at the edge (the first restart step's `accept`) and injected in
  the second restart step. That is inside the window, not at a seam, so it arrives once. This
  matches the switching-only row above.
- The trbdf2 path has a correction for its own steps (`LossTracker::advance(h, hist,
  right_limit)`, `loss_tracker.hpp:754`, DECISIONS 17: the capacitors' share of the power change
  written into their stored currents). The fixed engine calls only the plain `advance(h)`.

### Inferred, not separately measured

- Size in this buck: at turn-on P_(k-1) = 0 and P_(k+2) is about 9.3 W (valley current), so the
  network gains. At turn-off P_(k-1) is about 20.4 W (peak current) and P_(k+2) = 0, so it
  loses. Net per period is h/2 * (9.3 - 20.4), about -5.5e-6 J at 1 us, which is -0.11 W at
  20 kHz. The predicted column above sums this rule from the run's own currents over the last
  10 ms. It agrees with the measured balance to 1.5 % at every step size.
- The booked heat's own drift with `dt` (30.690 -> 30.702 W) is the junction feedback, not a
  second defect. The tables rise by about 0.150 W/K (the tutorial's averaged model), so a
  junction 0.117 K low books about 0.018 W less. With the shortfall put back, the booked heat is
  30.7059 / 30.7048 / 30.7042 / 30.7039 W.
- Guesses (a), (b) and (c) of the brief.
  - (a), switching energy lost over a short sub-step: refuted. The switching-only runs balance
    to 7e-9 J.
  - (b), conduction sampled on the wrong side of an edge: refuted as the cause. The booked
    energies are right; the loss is in delivery.
  - (c), the thermal states advanced at a lower order: not quite. The thermal capacitors
    integrate their own dynamics correctly in the restart steps. What breaks is the hand-over
    of the injected power between the trapezoidal convention (half now, half via the stored
    current) and the restart convention (all now, nothing carried).

### Cure direction

Option A (recommended, tracker-only, restart steps only):

- Make every restart stage's injected power carry-aware, so the energy reaching the network
  over any sequence of trapezoidal and restart steps equals the booked energy.
- Let S be the power the last commit stored in the stored current. That is the last step's
  injected power, whichever integrator took it. A restart step must deliver its own owed
  energy E_k plus the h/2 * S that its stages drop. Its committed stored current then carries
  half of its power into a following trapezoidal step. So the restart step injects
  P' = (2/3) * (E_k / h + S / 2). The next step delivers the remaining h/2 * P' if it is
  trapezoidal. If it is another restart step, it drops that half, and the same rule picks it up
  again.
- Energy is exact for any window length or chaining (`restart_left` extensions, diode flips
  re-taken as restarts). Each energy arrives within one step of where it is owed, a
  displacement of O(h) for an energy of O(h * P). That is second order in the mean.
- Plumbing: `accumulate_b_extra` already knows a restart stage (its `backward_euler` flag), so
  `inject(b, restart)` can choose P'. `accept` must be told the step was a restart step (known
  at `run_transient.hpp:8419`) so that the ledger moves the right amount. Sub-stepped restart
  pieces shorter than `dt` keep a constant power that sums over the step.
- Risk: runs with a loss port under the rule change their readings (Tj, and the booked heat
  through the feedback). Rule-off runs and runs without loss ports should stay bit-identical,
  because only restart stages read the new power.

Option B (broader): make the deposit rectangular on every step.

- Correct the capacitors' stored current by their share of the power change at each step start,
  as trbdf2 already does, so that a trapezoidal step also delivers h * P_k and nothing is
  carried. Do not reuse `advance(h, hist, right_limit)` as is: its predicted-power part
  (`pred_`) is taken back out of the queue only by `accept_step`, so pwl's `accept` would book
  the conduction heat twice.
- Removes the seams and the half-step lag of the default trapezoidal deposit.
- Risk: every pwl run with a loss port moves, rule on or off, and `heat_pending` changes meaning.
  Networks that `bind_` cannot correct (it keeps the old rule) keep the seam. It adds per-step
  work for loss-port runs on the default path (cost gate).

### Acceptance for the cure

- The doctest `xfail` at `docs/tutorials/11-electrothermal-plecs-buck.md` line 170 is removed
  and passes. The check is |Tj - 71.21 C (averaged model)| < 0.1. Predicted with the shortfall
  put back: 71.1475, i.e. 0.058 K.
- Energy identity, as a new test: on the tutorial circuit, rule on, at `dt` 1e-6 and 2e-7, and
  separately for conduction only, switching only, and both, the network intake (capacitor
  energy change plus the integral of the R1 current) equals booked minus `heat_pending` within
  1e-6 of the booked heat. Today that is 3.6e-3 relative for the full circuit at 1e-6.
- Tj at `dt` = 1e-6 within 0.01 K of the `dt` -> 0 value (71.1456 C from the put-back runs).
  Predicted 0.002 K, against 0.132 K today.
- Convergence over three step sizes (1e-6, 5e-7, 2e-7). A caution on task 12.3's "second order":
  with the DC put-back, the remaining gap is 0.0019 / 0.0009 / 0.0002 K. That still looks first
  order, with a constant 60 times smaller. Write 12.3 as a bound plus the energy identity, and
  report the observed order, rather than requiring second order.
- Must not move:
  - rule-off runs with loss ports (bit-identical under option A);
  - trbdf2 runs;
  - the ledger identity `heat_injected + heat_pending = E_on + E_off + E_cond_table` (tutorial
    section 4, 1e-10);
  - switching-only balances;
  - pwl identity cells without loss ports.
  Cells with loss ports under the rule move; list them with this cause.

### Cure as implemented (12.3, 2026-12-05)

Instrumented first (a temporary per-step print in `LossTracker::accept`, tutorial circuit,
`dt` = 1e-6, the cure switched off): the reading above holds step by step. Around the turn-on
at 15.000 ms the restart steps take in exactly their own injected power (0, 514.60, 9.74 W),
and the trapezoidal step after them takes in (9.74 + 10.26) / 2 = 10.00 W. Around the turn-off
at 15.025 ms the last trapezoidal step takes in (20.87 + 21.36) / 2 = 21.11 W and the first
restart step only its own 21.86 W, so half of the 21.36 W never arrives.

What landed (option A, the tracker plus three lines of plumbing in `run_transient.hpp`):

- `LossTracker::left_` (until now trbdf2-only: "the power the last commit was solved under")
  is kept by the fixed engine's `accept` too, under the restart rule only (`keep_carry`): the
  power the step's last solve injected, which is what the capacitors' stored current carries
  into the next step. It is saved with the snapshot (version 2 of the loss state), so a resumed
  run continues the carry; a rule-off run never fills it, so its snapshot stays version 1 as
  before (a first cut kept it always: `trbdf2` resumed from a rule-off `pwl` snapshot then
  moved by 4.3e-8 K, found by the review). `trbdf2` resumed from a rule-on `pwl` snapshot now
  corrects its first step's capacitor slots from that power, as after its own commits.
- `inject(b, restart)`: a restart stage (`accumulate_b_extra`'s `backward_euler` flag) injects
  P' in place of P = E/h. `accept(..., restart)` is told whether the step's last commit was a
  restart one (`committed_be`), so `left_` becomes P' or P.
- Derivation. A trapezoidal piece of length a delivers a/2·(S + P) and stores P; a restart
  piece of length a delivers a·P' (SDIRK(2,2): (1 − γ)a + γa) and stores P'. Ask that after
  every step the network has received the booked energy less h/2 times the stored power (the
  plain trapezoid's own carry, which the next trapezoidal step delivers). For a step of h owed
  E = h·P, trapezoidal over its first a and restarting after it:
  a/2·(S + P) + (h − a)·P' = E + h/2·(S − P'), so P' = (P(2h − a) + S(h − a)) / (3h − 2a).
  A whole restart step (a = 0) gives the design's P' = (2/3)(P + S/2); a = h gives P (no
  restart piece, plain trapezoid). The invariant then holds for any chain of step kinds, the
  window cut short or extended by another edge, sub-stepped restart pieces (their lengths sum
  to h at one P'), and several devices on one node (per-node sums).
- The design's formula alone (a = 0 always) left a residual on steps split at an event inside
  them (a trapezoidal piece, then restart pieces): a·(S − P)/6 per such step. Measured on a
  DCM variant (diode natural turn-off inside a step, conduction heat only, Q1 and D1 on one
  node): 5.5e-5 / 8.5e-6 / 5.6e-7 relative at `dt` 1e-6 / 5e-7 / 2e-7 with the split, 5e-11
  without it. So the engine reports the trapezoidal piece's length (`trap_piece(h1)` after the
  split's intermediate trapezoidal commit, reset to 0 at every step attempt and before the dt
  retry ladder); with it the split runs balance to 5.7e-11 / 2.4e-11 / 8.4e-11.
- Not covered: a dt-retry ladder step taken as trapezoidal sub-steps keeps the plain power (its
  sub-steps' carry is shorter than h); the lone-island KCL right-hand side (`kcl_b`) reads the
  plain power. Both were so before; neither occurs in the runs measured here.

Results (rule on, full tutorial circuit, macOS, Eigen 5):

| dt | Tj (C) | booked (W) | network minus booked (relative) |
|---|---|---|---|
| 1e-6 | 71.1480 | 30.70617 | +1.0e-8 |
| 5e-7 | 71.1467 | 30.70494 | +2.8e-9 |
| 2e-7 | 71.1459 | 30.70420 | +4.6e-10 |
| 1e-7 | 71.1456 | 30.70396 | +1.2e-10 |

The junction's gap to 71.1456 C is now 2.4e-3 / 1.1e-3 / 3e-4 / ~0 K: it shrinks about as dt²
over the last two halvings. The booked heat matches the "put back" column above to 2e-4 W.
Rule-off, no-loss-port and trbdf2 runs: bit-identical (17 cells compared before / after:
chopper, three-phase VSI with two devices on one node, diode conduction rig, tutorial 11,
two YAML rectifiers). Every switch of the heat delivery now spreads an edge's energy over the
restart window and the next step (the turn-on at 15.000 ms: the step ending 15.002 ms owes
515 W, mostly its switching energy; the network takes in 343, 121 and 66 W over that step and
the two after it, where the conduction alone is about 10 W), and a restart step's stored
heat-current sample reads P'.

### Not established

- Whether the remaining 0.002 K first-order residual (with the shortfall put back) belongs to
  the deposit timing that option A would also fix, or to the edge handling itself (rule off is
  0.036 K off at 1e-6 for a different reason: its booked heat). The put-back was a DC current,
  not a per-step correction. No build was allowed.
- Option A's exact effect was not run. The figures under "Acceptance" are from the DC put-back,
  which restores the energy but not its timing.
- Other networks (Foster chains, a shared heatsink node, several devices on one node) were not
  probed. The seam rule predicts the same loss wherever a restart window starts or ends while
  conduction heat is being injected.

## Flyback: the common-mode voltage in the cut rows

Tutorial 03's flyback (secondary floating, tied by the 1 GOhm `R_auto_iso_sec_gnd`) warns that
`sec_gnd` reached 5.413e12 V. The value is only in the right-limit rows the restart rule stores at
each MOSFET turn-off; the grid, the differential output and the loss summary are right.

### Result in one paragraph

The row comes from the restart rule's right-limit solve (`event_right_limit` in
`solver/run_transient.hpp`). For a cut it is a backward-Euler solve over a tiny step,
eps = 1e-9 x h_s, with h_s = gamma x dt and gamma = 1 - 1/sqrt(2). At dt = 1e-7 that is
eps = 2.93e-17 s. Over that step the output capacitor's companion conductance is about
C/eps = 1.6e12 S, and the winding rows carry L/eps = 6.8e12 Ohm. The only thing that fixes the
secondary's common mode is its tie to ground. Against those entries, 1e-9 S sits about 5.5 orders
(the user's own 1e-6 S about 2.5 orders) below the factorisation's round-off, eps_mach x C/eps = 3.6e-4 S. So
the common mode of that one solve is a ratio of round-off residues, not a circuit value. The
secondary's internal differences stay right to about 5e-4 V. The offset does NOT depend on the
tie or on R_off, so it is not the documented i x R_off value; it is a defect of the row. The
guess in the brief (a round-off current divided by the tie) is wrong: the tie's value plays no
part.

### Read in the code (3.0.0 release tree)

- `event_right_limit` (run_transient.hpp, about lines 4044-4900) builds the row. Every
  capacitor and inductor state is pinned to its left value by correcting its history. The other
  unknowns come from one consistent solve at a small eps. A cut that the record reports as an
  impulse ("ip_jump, not structural") takes `eps = 1e-9 * h_s` (line 4391). `h_s = kGamma * h`
  (line 6140, kGamma from `step/policies.hpp`). In a linear mode the solve is
  `cache.solve_at(stamped_mask, 2*eps, ...)`, followed by one step of iterative refinement
  (`refine`).
- `refine` accepts the row when |r_i| <= n x eps_mach x (|J||x|)_i. Once the common mode carries
  1e12 V, (|J||x|) on the secondary's rows is about 1e24 A, so the test is met and the offset
  stands. Refinement could not remove it anyway: the common mode is the matrix's near-null
  direction.
- Nothing in the row's construction treats a galvanically isolated subnet. `mark_cuts_new`'s
  union-find joins the tie like any resistor, so the secondary is "joined to ground" there. That
  join is structural; it says nothing about how strongly the tie holds the voltage.
- The warning: `find_implausible_voltage` (`solver/voltage_sanity.hpp`) scans the stored rows
  and then the event rows (`right_limit_states`, `inner_event_right`). At an instant that has a
  record, only terminals of the record's DEVICES are judged as the cut (`touches`: here
  `Q1` / `Q1_body`, so `sw_pri` and `gnd`). A cut node is judged by |lambda|/dt = 9.36e-6 / 1e-7
  = 94 V, under the 2400 V bound, so it stays silent. `sec_gnd` is not such a terminal (the
  record's states, `T1.p` and `T1.s`, are not consulted), so its row value is judged as a plain
  node voltage. It produces the generic text "Nothing in the solver is wrong: an inductor whose
  conduction path opens ...". Python's `_auto_check_voltage_sanity` (`python/pulsim/__init__.py`)
  calls that kernel function and emits `describe_implausible_voltage` as it is. So yes: the
  warning reads the event rows.

### Measured (2 ms runs, 200 turn-offs, macOS, probe `probes/flyback_cut_row_common_mode.py`)

| case | rows with \|sec_gnd\| > 1e11 V (of 200 cut rows) | value | grid max \|sec_gnd\| |
|---|---|---|---|
| tutorial (auto 1 GOhm tie, R_off 1e9, dt 1e-7) | 42 | 2.70649e12 V and exactly twice it | 0.0451 V |
| user tie 1e8 Ohm | 53 | same quantum | 0.0208 V |
| user tie 1e6 Ohm | 48 | same quantum | 3.5e-4 V |
| user tie 1e5 / 1e4 Ohm | 43 / 48 | same quantum | 9.5e-6 / 2.2e-6 V |
| user tie 1e3 Ohm | 0 (max 1.02 V) | - | 1.4e-7 V |
| user tie 1 Ohm | 0 (max 9.6e-4 V) | - | 1.6e-10 V |
| 100 pF to ground instead of a tie | 0 (max 1.75e-5 V) | - | 1.75e-5 V |
| R_off 1e7 / 1e11 | 64 / 45 | same quantum | - |
| dt 2e-7 | 62 | 3.3831e11 V | 0.0258 V |
| dt 5e-8 | 47 | 1.7592e13 V (= 2^44) | 0.0839 V |

About another 20 to 50 cut rows in each failing case read 1e3 to 4e3 V: the same mechanism with a
smaller ratio. On every such row, `vout - sec_gnd` and `sec_pos - sec_gnd` are right (0.06 to
10.65 V). `sw_pri` reads the documented i x R_off (median 9.4e8 V at R_off = 1e9). The loss
summary's `i_peak` of a 1 MOhm tie is 7.4e-9 A (it reads the diodes' event limits, not these
rows), so it is not polluted.

The case table carries the diagnosis:
- The offset does not move with the tie from 1e9 down to 1e4 Ohm, so the tie is not the divisor.
- It vanishes between 1e4 and 1e3 Ohm, the round-off threshold predicted above:
  1/(eps_mach x C/eps) = 2.8 kOhm.
- It does not move with R_off.
- It vanishes with 100 pF to ground: C/eps = 3.4e6 S, far above the round-off.
- It grows steeply as dt shrinks, because eps scales with dt.

### Inferred, not separately measured

- The value is a quotient of two round-off residues: one in the pivot the elimination leaves
  for the common-mode direction, one in its right-hand side. Both residues come from entries of
  size C/eps and L/eps. That explains the power-of-two-like quanta (1.2307 x 2^41 at dt = 1e-7,
  1.2307 x 2^38 at 2e-7, 2^44 at 5e-8) and the "exactly twice" values (two units of the same
  residue). The dependence on dt is roughly dt^-3 over the three points, which is quantised.
- The exact arithmetic of 2.70649e12 was not reconstructed. It needs the factor's pivots, which
  Python does not expose.

### What the row should hold

Take the island {sec_gnd, sec_pos, vout}. Both ends of the secondary winding, Dout, Cout and R_L
lie inside it. Only the tie leaves it. KCL over the island gives G_tie x v(sec_gnd) = 0 at every
instant, so the model's common mode is zero, and the grid's 0.045 V is that solve's own
round-off. The island also has no capacitance to ground, so an instantaneous cut cannot move its
charge to ground. With such a capacitance, a finite tie current over zero time still moves no
charge. Either way the common mode is continuous across the cut: v_cm(t+) = v_cm(t-).

The bound for the acceptance test, on every stored row including the event rows:
- |v(sec_gnd)| <= 1 V. That is zero plus the grid's measured round-off of 0.045 V, with margin
  for other platforms.
- |v(sec_pos)| and |v(vout)| <= 1 V + 11 V. The differential part is bounded by the output's
  10.65 V peak.

### Cure direction

1. **Fix the row (preferred).** Once per run, find the subnets that connect to the rest only
   through ties below the eps solve's round-off floor. "Below the floor" means a conductance
   G < n x eps_mach x max(C/eps, 1/(L/eps)) over the factor's entries. Such a subnet has no
   capacitor to the outside, and the restart rule's union-find already has the joins. After the
   eps solve and `refine`, shift each such subnet's node voltages by one constant, so that its
   anchor node, the tie's inner node, equals its value in the left row `rl_x1`.
   - What changes: only the stored right-limit rows of floating subnets. Differences inside the
     subnet, the states and the grid do not change, and no step starts from these rows.
   - Risk: a subnet whose common mode really jumps. That needs a capacitive or ideal path to the
     outside, which is excluded by construction. A subnet tied by an ideal element is excluded
     too. Cost: one pass per row over a precomputed list, inside the out-of-line driver.
2. **Alternative for the row: scale the tie up in that solve only.** Inside the eps solve, multiply
   each sub-floor tie's conductance by h_s/eps, so it keeps the relative weight it has on the
   grid. This is simpler, but it pins the common mode to 0 rather than to the left value, and
   it changes the factor (one more cached mode matrix per run).
3. **The warning, if the row is left alone.** At an instant that has a `cut_set` record, judge a
   node of an event row only by its change from the left row, or only within its subnet's
   differential. Alternatively, treat every terminal of the record's STATES as the record's
   (here `T1.s`, which covers sec_gnd and sec_pos). The first is the honest test. The second
   only relabels the message, which would then still quote 5.4e12 V as "i x R_off".
   - Option 1 makes the warning silent on this circuit by itself: the cut is judged at 94 V,
     below the 2400 V bound.

### Acceptance test (tutorial circuit, 10 ms, `dt` = 1e-7, restart rule on)

- No stored row of `sec_gnd`, grid or event, beyond 1 V; none of `sec_pos` / `vout` beyond 12 V.
- The differential output is unchanged: 10.4116 V within 1e-4 relative.
- No voltage-sanity warning names `sec_gnd`. The run is either silent, or names `sw_pri` with the
  cut message.
- Repeat with a user tie of 1 MOhm, and with dt = 5e-8.

What must not move:
- The grid rows of every circuit; `sw_pri`'s i x R_off right-limit value (documented).
- Right-limit rows of circuits with no sub-floor subnet, bit for bit: the pwl identity cells.
- The loss summaries and the reinit records (lambda, dW).

### Cure as implemented (7.3, 2026-12-05)

Not option 1's "shift to the left value": one exact step of each island's summed KCL, the
correction `step/island_cm.hpp` already applies after the split's pieces. Over an island tied
to the rest only by resistors, every internal current (capacitor companions, windings, the
diode, voltage sources) cancels in the summed KCL, so Σ G_tie·(v_in − v_out) + Σ b_inj = 0
holds at any ε; the step solves it for the island's uniform shift (L·α = R over the islands'
resistor Laplacian), so it is right also when the tie ends on a node that moves at the cut,
and it needs no threshold on G_tie.

- `IslandCommonMode::setup(..., inner)`: with `inner`, a switch or diode whose two ends lie in
  one island is inside it (it reads only their difference). The steps' own correction keeps
  `inner = false` (a shift there could move a mode decision); the row's mode is fixed.
- `apply(x, pool, inj)`: the node rows' injected b (`rl_b`: b_extra_fn, heat) is in the sum.
- `run_transient.hpp`: `rl_island_cm` (out of line, set up at the first right-limit row,
  refused in a run with transmission lines or a device that reads a node besides its two
  terminals) applied to `out` when `event_right_limit` returns 1, before the start-row test.
- What reads the row: the loss tracker (device voltages are differences; only a tie's own
  current moves, the 1 MOhm tie's `i_peak` 7.39e-9 -> 3.53e-10 A), `with_event_limits`, the
  step's crossing signals (diode voltages, differences). No step starts from it.
- Measured: see tasks 7.3 / 7.4. Grid rows bit-identical on the flyback (max difference 0);
  on the event rows only `sec_gnd`, `sec_pos`, `vout` move.

### Cure on trbdf2 (7.4, 2026-12-05)

Measured on the base (a0710051, 2 ms, macOS): the variable-step engine stores the secondary
at round-off on its ORDINARY rows, not only at cuts. Largest |`sec_gnd`| on the grid rows:
1.16e5 V without `dt` (6.2e10 V on the event rows of `with_event_limits`), 2.96e7 V at
`dt` = 1e-7, 2.66e4 V with a 1 MOhm tie, 1.35e9 V with the tie and `dt` = 1e-7. It follows
the step size, solve by solve, as eps x C/(h x g_tie) predicts (no `dt`, median |`sec_gnd`|
per step-size band): 933 V for h in [1e-14, 1e-12) s, 3.1 V in [1e-12, 1e-10), 0.077 V in
[1e-10, 1e-8), 6.6e-4 V in [1e-8, 1e-6). The first row above 1 V is the 8.6e-12 s step
just after the first turn-on; a long step after short ones reads millivolts again, so the
common mode is not carried from step to step (the capacitor and winding histories hold
differences, and the error estimate reads device quantities only): each solve re-derives it.

Cause: `trbdf2`'s island correction (the fixed engine's rule, `step/island_cm.hpp`, run
after every stored row since 8f4b10d7) refused every island a diode or switch touches, so
this island (Dout inside it) was never corrected, and no note named it (islands with a
switch or diode were left to the floating-bridge path).

Cure: `trbdf2_transient.hpp` sets the rule up with `inner = true`, so a diode or switch
whose two ends lie in one island counts as inside it, as on the fixed engine's cut rows.
The shift is applied where the engine already applies it: in place on the state after each
accepted step (main step, diode landing, gate edge, start probe; history committed before
it), and on copies for the post-edge, post-event and right-limit rows. Each new solve,
and the diode decisions and noise bounds read from it (`decide_diodes`, `predicate_noise`
on `x_1` or the probe), carries the common mode again, unshifted. What the in-place shift
reaches is the shifted row as the next step's start: its crossing signal (`x_sig`, a diode's
v(a) − v(k), equal up to one rounding of each node) and a Newton warm start. That
round-off path is what moves step times below. The ESDIRK integrator stores through the
same sites. A diode or switch with one end outside the island
(a floating diode bridge) still refuses it.

Measured after (tip of `fix/trbdf2-island-common-mode`, 2 ms): largest |`sec_gnd`| on any row
7.6e-6 V (no `dt`), 1.2e-7 V (`dt` 1e-7), 3.6e-12 V (1 MOhm tie), 2.3e-10 V (tie and `dt`);
48/48 of a perturbed population within 1 V (6/48 before). Without `dt` at the default
tolerances the step times are unchanged on the default integrator (on `integrator='esdirk43'`
630 of 1829 step times move by up to 4.7e-13 s, `sec_gnd` 3.3e3 V -> 2.8e-14 V). With `dt`, or at `rtol` 1e-3, the step sequence moves:
the first difference (t = 234 us, `dt` 1e-7) is a step 4.72e-15 -> 4.65e-15 s after a diode
crossing whose signal the base read with the rounding of a 3.6e4 V common mode (~1e-11 V). The
base itself moves as much under a 1e-12 change of Cout (40 draws: V_o median 10.409744 V before,
10.409741 V after; one draw in 40 beyond 0.1 % at `rtol` 1e-3 on both builds, a separate
round-off-decided defect not addressed here). Held and chatter counts do not rise (no `dt`,
`rtol` 1e-3: noise-held 373 -> 382, chatter breaks 2 -> 2).
Refused islands with a diode or switch inside (a `b_extra_fn`, device losses, a current source)
are now named in the run's note, that diode or switch not listed as a reason; an island a
transistor, transformer or machine is inside stays unnamed, as before (review).

### Not established

- The exact arithmetic of the 2.70649e12 V quantum (see "Inferred").
- Other floating subnets in the suite: none found on the transformer / isolated benchmark
  circuits (task 7.4). The variable-step engine's rows: cured, "Cure on trbdf2" above.
- Options 1 and 2 were not implemented (the KCL step above was).
