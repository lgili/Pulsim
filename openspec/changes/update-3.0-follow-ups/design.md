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
