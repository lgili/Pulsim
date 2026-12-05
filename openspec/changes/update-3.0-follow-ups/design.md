# Design notes: update-3.0-follow-ups

## Forward converter: the chatter floor

Diagnosis and cure design for task group 6 (`trbdf2` without `dt` holds `D_rec` in a forbidden
state on `projects/converters/forward`). Measured 2026-12-05 on the 3.0.0 release tree
(commit 3ee7bd9d, macOS). Nothing was built: the counters come from
`res._trbdf2_stats`. The trace of forced accepts comes from the existing binding
`pulsim.run_transient_trbdf2(..., trace_forced=True)`. That call was checked to be the same run as
`simulate()`: every counter is identical at 10 ms / `rtol` 1e-3. The probes are
`probes/forward_chatter_stats.py` and `probes/forward_chatter_window.py`.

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
   is 1.84e-12 s, not 1.8e-15 s: the task note's figure is in ns. It ends with `D_rec` ON at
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
     `t - chatter_exhaust_t <= 1e3 * h_chatter` (lines 3779-3782). It then clamps `h` up to
     `h_lo` (line 3791).
   - So the "short" step becomes 1e-9 s: 10^4 times the step the guard gave up on, 5e4 times the
     leakage mode and 50 times the magnetizing mode.
   - That step is the 1 ns step. Measured (trace): `t` = 14.166668511 us, `h` = 1e-9, err = 278.5
     with the Hosea-Shampine filter on, unknown `T1.p`.
   - It is accepted by the forced-accept branch at line 4573 (`err > 1 && h <= h_lo`).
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
    (4.47693 V). The held warning remains (task notes).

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
- Changes: a few lines at 3779 and 4950.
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
- Code: the one-shot floor bypass already exists as `newton_below_floor` (line 3787), so the
  change is a branch next to the forced-accept test at line 4573, limited to `!nl_effective`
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

### Not established

- Why the zero-time probes at t = 14.166668511 us flip nothing. The probe signal was not
  instrumented; one way to settle it is a `trace_forced`-style dump of `cross_idx` and the probe's
  `D_rec` current.
- That the guard's give-up went through the "short step" reject and not the end-state re-decide.
  This is inferred from four forced-accept rows at `h_min` and no event.
- Whether the filtered estimate (D) alone keeps the line bridge and the phase-shift full bridge out
  of their grinds. No build was allowed.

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
W, energy taken in by the network per step divided by h):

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
