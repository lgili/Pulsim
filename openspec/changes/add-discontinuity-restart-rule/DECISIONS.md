# Decisions taken while applying add-discontinuity-restart-rule

Rule for every entry: the open question's proposed option, else the
most conservative one. Format: question → option → why → how to reverse.

## Open questions of design.md

1. **Coss charge test (D2).** → Accept the reading "the half-step
   offset is the defect, `Q = I·t` is the fix". → Measured with the
   flag on, `Q/(I·t)` = 1.000000 at samples 1, 2, 11 and 40 (flag off:
   0.5, 0.75, 0.955, 0.988), so the stop condition (`I·(t − h)`) did not
   occur. The flag-on test asserts `Q = I·t` to 1e-6; the flag-off pin
   in `test_nonlinear_capacitor.py` is untouched (default off). →
   Reverse: delete `test_coss_charge_is_exact_from_the_first_step`.

2. **One pair or two (D8).** → SUPERSEDED by the rework below (three
   SDIRK(2,2) steps). The original answer was one pair (capacitor loop
   9.995 … 10.003 A at 1e-8, 9.821 … 10.178 A at 1e-9).

3. **Slot-zeroing or an explicit stage (D3).** → Explicit
   `TrBdf2Stage::BackwardEuler` / `CossStage::BackwardEuler`, as D3
   proposes; the slot-zeroing identity is kept as the oracle of
   `core/tests/layer5_v1/test_backward_euler_stage.cpp` (1e-14). → The
   stateful devices (Lauritzen, IGBT tail) have no slot to zero, so the
   stage is needed anyway. → Reverse: route the BE branches through the
   trapezoidal code with zeroed slots; the oracle test stays valid.

4. **Release of the default flip; does the flag-off path survive.** →
   Most conservative: the default stays `false` in this change (Migration
   step 1); tasks 7.2/7.3 are left open; the flag-off path stays and is
   bit-identical (20 baseline runs, `probes/pwl_baseline.py check`). →
   The flip needs an owner decision on the release. → Reverse: n/a.

5. **Step-observer label.** → Keep `(t_k, x_{k−1})` and the `t_start`
   prime call (the proposed option and D4's text); only the mask moves to
   `switch_fn(t_{k−1})`. → The label belongs to
   `fix-control-tick-semantics`. A first draft moved it to `t_{k−1}`; it
   was reverted to follow D4, and
   `test_the_observer_keeps_its_label_under_the_rule` pins the flag-on
   calls equal to the flag-off ones. → Reverse: in `run_transient.hpp`,
   pass `gate_t` to `step_observer` and skip the prime call when
   `restart_rule`.

6. **Consistent initialisation as its own change.** → Yes, a separate
   change (not opened here; no change outside this one is implemented).
   Sample 0 of node voltages still reads 0 V. → Reverse: n/a.

## Choices the design left open

- **Left-limit offset.** A source whose jump coincides with the step end
  is read at `t − left_by`, `left_by = 1e-3·dt`. Jumps are detected with
  the same `pwm_phase` snapping as `value_at`, so the offset only picks
  the side and never lands in a ramp of finite rise. Reverse: change
  `left_by` in `run_transient.hpp`.
- **dt-retry ladder.** Superseded by the rework: every sub-step of a
  restart step is an SDIRK step. Ladder depth, sizes and `DtRetry`
  records are unchanged.
- **Sub-step correction (V3).** Superseded by the rework: the
  combination is refused.
- **Characterisation tests** were written as flag-off pins plus flag-on
  targets in one file, not as strict xfails later un-xfailed: with the
  default off both behaviours coexist, and the flag-off pins survive the
  future flip as `discontinuity_restart=False` checks. The four
  `test_first_step_order.py` xfails stay (they describe the default
  path); the flag-on versions are new tests.
- **Capacitor-loop power target.** Task 5.1's 0.0490 W is not the window
  the probe integrates; the test asserts the exact value of its window,
  0.04599 W (flag on 0.0459 W; flag off 0.1968 W).
- **PMSM in the composition test (4.6).** Excluded: an isolated MNA PMSM
  forces whole-circuit dt/2 retries at 1 ns with the flag on and off
  alike (pre-existing); its BE stamp is covered by the oracle test. The
  rework adds a PMSM test of its own through a restart (below).
- **Task 6.3** needed no code: `losses.py` and `_diode_state.py` already
  read the recorded `switch_states` and fall back to `switch_fn` only
  when no record exists; the pwl engine always records one.
- **Restart triggers on unsupported engines.** `engine='dsed'` refuses
  the flag; `engine='trbdf2'`/`auto` treat it as a blocker toward the
  fixed engine; `mmc_arms` refuses it. trbdf2 and dsed are bit-identical.

## Rework: three SDIRK(2,2) steps replace the backward-Euler pair

Coordinator decision after review of 41711488: the pair drained resonant
modes (tank −11.9 % / −3.1 % at T/50 / T/100; isolated-PWM LC kept
0.019 of its energy). The decision itself (SDIRK(2,2), γ = 1 − 1/√2,
three steps, stage 2 from `x0*`, one factor per mask, counter in the
snapshot) is the reviewer's; the entries below are the choices made
while applying it.

- **Diodes per stage or per step.** → Per stage (each stage runs its
  own event iteration; a flip in either sets the window to
  `max(left, 2)`). → Measured in the engine with a temporary switch: per
  step (stage 1 under the old bits, step redone on a flip) collapses the
  buck (CCM `v_C` error −11.9 V, DCM output 0.83 V instead of 13.3 V);
  per stage gives CCM `i_L` 1.17e-7 A at T/50, order 2, DCM idle 0.05 %.
  → Reverse: n/a (the alternative is wrong).
- **Where the stage factors live.** → A second lazy
  `PwlStateSpaceCache` at `2γ·dt`, same byte budget, used when a solve's
  dt equals it. → The 8-entry event LRU of `solve_at` refactored on every
  restart step of a VSI (3172 builds in 3157 restart steps, dt = 1e-6);
  now one per visited mask (`n_restart_factorizations`). The ladder's
  sub-steps (2γ·dt/2^j) still use `solve_at`. The Newton path assembles
  per stage as before. → Reverse: delete `restart_cache` in
  `run_transient.hpp`; the solves fall back to `solve_at`.
- **Window counter on a diode flip.** → `max(left, kRestartSteps − 1)`:
  the step with the flip is itself a restart step, the window covers
  the next two. A flip in a trapezoidal step rolls back and re-takes it
  as a restart step with the same rule. → Reverse: change the constant.
- **Legacy pickles.** → Field 12 as a bool `True` loads as 3 steps,
  `False` as 0. → Old snapshots predate the rework; 3 restarts as from
  a fresh discontinuity, the conservative reading. → Reverse:
  `bindings.cpp` setstate.
- **`b_extra_fn` jumps (fix 1).** → An opt-in attribute
  `fn.next_jump_after(t) -> float` (the next jump strictly after `t`, or
  `inf`). A declared jump in `(t − left_by, t]` is read at
  `t − left_by` (left limit) and a jump in the step arms the window.
  Composed callbacks (`_compose_step_hooks`, C-blocks) carry the minimum
  of their parts (`_carry_jumps`). Undeclared jumps are not restarted;
  documented in CHANGELOG, AI_GUIDE and known limitations. → Reverse:
  drop the attribute lookup in `bindings.cpp`.
- **Restart with sub-step correction (fix 2).** → Refused
  (`std::invalid_argument` → `ValueError`, naming both options). → The
  V3 path commits a trapezoidal history from an interpolated state that
  the SDIRK window would not see; the split change replaces V3. →
  Reverse: remove the check in `run_transient.hpp` validation.
- **MNA PMSM through a restart (fix 3).** → Tested, not refused. Every
  fixed step of an MNA PMSM goes through the dt/2 retry (its linear
  segment has no stamp for the phase currents), flag on or off. Inside
  the window the retry's sub-steps are SDIRK steps. Flag on, the
  step-halving ratios are 4.05 / 4.03; flag off the differences do not
  shrink (1.6e-3, 2.3e-3, −1.2e-3). → Reverse: n/a.
- **Static path (fix 5).** → Same sampling as the dynamic path (gate at
  `t_{k−1}`, left limits) and no restart (no dynamics). Tested through
  `run_transient` on a cache built at dt = 0 (`simulate` always builds
  with a dt). → Reverse: `gate_t`/`src_left` in the static loop.
- **Energy gates (fix 6).** → The tank gate is "flag-on error ≤ 1.5×
  flag-off" at T/50 and T/100 (measured 0.85× and 0.73×). The LC gate is
  "|E_on − E_off| ≤ 0.5 %" (measured 0.12 %). The smooth-segment test
  measures from E[0]: 5.49e-6 with the flag on (three SDIRK steps, order
  4 in energy), 3.93e-3 with it off (the half-step start), and < 1e-10
  after the window for both.
- **Jiles–Atherton stage-1 flux.** → Evaluated from the committed JA
  state, not a stage-1 JA update. → No JA state per stage exists; the
  error is O(h) at a loop tip only, and is documented in
  `saturable_inductor_history.hpp`. → Reverse: n/a.
- **Pinned expectations moved by the rework (flag on only):**
  - `test_gate_edge_on_the_grid_is_second_order`: bound 1e-5 → 2e-6.
  - buck CCM: 5e-5 → 2.5e-7, T/400 and T/800 dropped (they reach the
    reference's rounding).
  - DCM `v_out`: 1.5e-3 → 6e-5.
  - cap loop at 1e-9: ± 0.5 → ± 0.02 A, plus the power.
  - RC step: 0.03 → 5e-3 V.
  - PWM source restarts: 20 → 60.
  - LC restarts: 1 → 3.
  - nominal-factor test → one factor per mask (`event_builds` 0,
    nominal segments 2 instead of 4).
  - first-step test: the SDIRK amplification on steps 1–3, trapezoid
    on step 4, `n_restart_steps` 3.
  - snapshot `restart_pending` → `restart_steps_left`.

## Integration with update-trbdf2-factor-reuse (2026-11-13)

- **Where the stage factors live, revisited.** → The second lazy
  cache is removed; the stages call `cache.solve_at(mask, 2γ·dt)`. →
  The 8-entry LRU that motivated it became a byte-budgeted per-mask
  table with an in-place refactor and the regime's shared symbolic
  analysis. Measured, VSI 10 ms at dt = 1e-7: results bit-identical
  (golden `vsi_pwl_restart`, `buck_pwl_restart`); 56 restart
  factorisations = 56 event builds, 0 refactors; one symbolic analysis
  and one structure build per run (the second cache ran its own). A
  `refactor_parametric` (on_cache) now reaches the restart steps: it
  clears the event table, which the private cache never saw.
  `n_restart_factorizations` counts the event builds + refactors of the
  restart solves. → Reverse: restore `restart_cache` in
  `run_transient.hpp` (and refuse `on_cache` with the rule).
- **Pulse current source** (add-controlled-source-set) → a jump source
  like the pulse voltage source (`source_jumps.hpp`); the table current
  source is continuous by validation and does not restart.

## Stage-2 fallback (fix after the integration-branch report, 2026-11-13)

- **Defect.** → With the flag on, `three_phase_diode_rectifier` at
  dt/τ = 10 charged its bus to 37.20 V on 24 V-peak phases. Measured
  mechanism: stage 1 (diode ON) gives x1 = 15.4 V, so the stage-2
  pseudo-state is x0* = x0 + ((1−γ)/γ)(x1 − x0) = 37.2 V. Stage 2 ON
  overshoots to 25 V (> the 20.7 V phase; R(−10) ≈ −0.2), the diode
  turns OFF, and the OFF solve of an undamped capacitor returns x0*
  itself. An OFF solve from x0* = 37.18 V reproduces 37.203 V.
- **Fix chosen.** → When stage 2's event iteration flips a diode,
  re-try it as backward Euler over (1−γ)h from x1. Keep the BE step only
  when its mode equals stage 1's (the flip was the overshoot); otherwise
  restore the SDIRK stage 2 bit for bit. → The rule keeps its per-stage
  diode decision (deciding once per step collapsed the buck to
  −11.9 V), and real mode changes keep SDIRK accuracy.
- **Rejected.** → (a) BE remainder for every stage-2 flip: rectifier
  equal, but DCM buck T/50 −2.41e-4 instead of +2.93e-5 (8× worse,
  still order 2). (b) Recursive SDIRK on the remainder: depth 1 DCM
  −1.67e-4 with 2948 event-LRU refactors in 1000 periods; depth 4
  −1.26e-4 with 6412.
- **Numbers** (probe `probes/rectifier_stage2.py`, max |err| vs trbdf2
  rtol 1e-8 over 40 ms):

  | circuit, dt | off | on, before | on, after |
  |---|---|---|---|
  | benchmark, 50 µs: peak | 33.99 V | 37.20 V | 23.999 V |
  | benchmark, 50 µs: err | 13.45 | 16.66 | 0.762 |
  | L-L bridge, 50 µs: peak | 59.35 V | 59.63 V | 41.566 V |
  | L-L bridge, 50 µs: err | 17.84 | 18.35 | 3.44 |
  | benchmark / bridge, 5 µs: err | 6.21 / 8.04 | 0.363 / 0.167 | 0.363 / 0.167 |

  The first version re-tried every stage-2 flip and, on the buck CCM,
  kept backward Euler once, at t = 0 (the diode turning ON on
  round-off): a dt-independent +7e-10 A (1.182e-7 / 3.015e-8 /
  7.295e-9 A at T/50/100/200 against 1.175e-7 / 2.946e-8 / 6.608e-9),
  and one more nominal segment (2 → 3) plus one event entry. Review
  finding H1: the trigger is now "stage 2 turned at least one diode OFF
  and none ON", the mechanism isolated above. Buck CCM, DCM, tank and LC
  are bit-identical to before the fallback again (0 re-tries; order 2
  through T/1600 by successive differences: factors 3.93 / 3.98 /
  4.20); the factor test is back to 4 builds, 0 refactors, 2 segments.
  The rectifier: 19 re-tries, 5 kept at dt = 50 µs, 18 / 5 at 5 µs
  (L-L bridge 38 / 11 and 36 / 0): the count does not grow as dt
  shrinks. A re-try that throws keeps the SDIRK stage
  (`stage2_retry_failures`; review finding M2).
- **Reverse.** → Delete the `has_diodes && iters_2 > 1` block in
  `run_restart` and set `be_commit_h` back to γh; the two rectifier
  tests then fail.

## Stage-2 turn-on that undoes stage 1 (exact-truth scoreboard, 2026-11-19)

- **Defect.** → The 50-digit exact truth scored `flyback_converter`
  0.11 and `forward_converter` 0.092 on pwl+restart and pwl+split, not
  converging with dt (flyback 0.11 / 0.10 / 0.067 at dt, dt/4, dt/16).
  Measured mechanism, flyback's first switch-off (8 µs, coupling 0.95,
  g_off = 1e-6): stage 1 (BE) drains the flux through g_off and turns
  the rectifier OFF (exact: OFF 58 ps after the gate); stage 2 from x0*
  flips the sign of the stiff residual (R(z) < 0 for z < −1/(1−2γ)),
  forward-biases the rectifier and turns it back ON. The fallback only
  re-tried a stage-2 turn-OFF, so the SDIRK stage stood: the secondary
  kept −0.040 A (dt), −0.032 A (dt/4), −0.117 A (dt/16) at every
  switch-off (exact: +1.6e-6 A, the g_off leakage).
- **Fix chosen.** → A stage-2 turn-on is re-tried like a turn-off when
  it undoes stage 1's turn-off of a diode that conducted at the step
  start (bits at stage 1's start, `rs_bits0`). A turn-on of a diode that
  was off at the step start keeps the SDIRK stage (H1 unchanged: buck
  CCM zero start bit-identical). → exact V(out): flyback 2.6e-6 (dt) /
  1.1e-5 (dt/4); forward 5.0e-6 / 1.2e-4. Test:
  `test_restart_stiff_overshoot.py`.
- **Rejected.** → Re-trying every stage-2 turn-on: forward 5.6e-7 at
  dt/4, but it re-opens H1 (dt-independent 7e-10 A on the buck CCM).
- **Left.** → Two residuals of the same R(z) < 0 below dt/4, both far
  under the 0.02 tolerance: a step whose stages keep the mode still
  leaves a sign-flipped residual that the NEXT step's stage 1 reads as a
  turn-on (flyback dt/16: 2.1e-4); a physical re-turn-on of the forward
  rectifier (exact: ON again at 8.0067 µs) starts with −3e-4 A instead
  of −1e-5 A (forward dt/4: 1.2e-4).

## A fast start-up charge read as an impulse (diagnosis 2026-11-30, built 2026-11-30)

- **Symptom.** A sine source (24 V, 100 Hz, phase 2π/3) charges C = 1 mF from 0 V
  through a PWL diode (g_off = 1e-6), R = 200 Ω, `pwl` + rule + split, dt = 50 µs
  (`test_restart_startup_substeps.py`, the strict xfail). At τ = C/g_on = dt/30 the run
  has no commutation event at all and v_out(dt) reads 20.798 V for 20.687 V.
- **Guess refuted.** The brief's guess (a turn-off inside stage 1 of a step that starts
  OFF, not judged) is not the mechanism: no restart stage sees the conduction at all.
  The start's `consistent_start` probe reads the charge as a JUMP: one
  `capacitor_loop` reinit record at t = 0, cause D, dW = 0.2164 J (≈ ½CV², the
  charge's loss in the limit τ → 0). The capacitor starts at the source voltage, the
  diode is off from t = 0+, and the conduction interval [0, t_off] is collapsed onto
  t = 0.
- **Numbers.** A cliff at τ = γ²·dt = 0.0858·dt, the probe's window (the same one as
  the "ramp shorter than γ²h stays an impulse" limitation):

  | τ/dt | record | v_out(dt) error | true t_off/dt | events |
  |---|---|---|---|---|
  | 0.0909 | none | +0.0003 V | 0.58 | 1 |
  | 0.0870 | none | +0.0003 V | 0.56 | 1 |
  | 0.0833 | capacitor_loop | +0.243 V | 0.54 | 0 |
  | 0.0667 | capacitor_loop | +0.201 V | 0.45 | 0 |
  | 0.0333 | capacitor_loop | +0.111 V | 0.25 | 0 |
  | 0.0100 | capacitor_loop | +0.041 V | 0.09 | 0 |

  The impulse is the τ → 0 limit (the error falls with τ/dt), but just below the
  window it is a 1.2 % step error and a missing turn-off ~0.5·dt into the step.
- **Design (not built).** When the probe reads a jump whose path is a PWL diode's
  conduction (a `capacitor_loop` through a diode that the jump's own post-state turns
  off) and the split is on, the step is not collapsed: it is re-taken as `substep_run`
  pieces, as a start-up the re-take cannot judge. A piece of h/n has a probe window of
  γ²h/n, so the mode is resolved (no jump read) once n > γ²h/τ (n ≤ 64 resolves
  τ ≥ 1.3e-3·dt; below that the impulse stands as the limit it approximates). The
  mode's z for sizing is −h/τ with τ from the loop's g_on and its capacitance (the
  probe's own fit). Where it belongs: `consistent_start`'s impulsive branch in
  `run_restart`, before the reinit record is pushed (the record must not be booked
  for a step that is sub-stepped). Risks: every rule-on + split cell with a
  start-up `capacitor_loop` through a diode moves; the record's energy then becomes
  conduction energy on lines (the same total in the limit).

### Built: a jump through PWL diodes only is sub-stepped (2026-11-30, second line)

- **Mechanism confirmed** (base 7d619d1e, the test's rig, dt = 50 µs): the cliff sits
  between τ = dt/11.5 (+2.8e-4 V, turn-off at 0.5594·dt for 0.5601) and dt/12 (+0.243 V,
  record 0.2168 J to D, no event). The impulse's error is the collapse, not the energy:
  the capacitor holds J while the truth follows the falling source until
  t_off ≈ τ·ln(V/(τ·|v̇|)), so v(dt) is high by about |v̇|·t_off (O(τ·ln τ), → 0 with τ).
  The record is ½CJ² booked to D (the right device): +0.7 % over the closed-form E_cond at
  dt/12, +6e-4 at dt/1000 (the tracking conduction after the charge is in neither).
- **Rule.** In `consistent_start`, a `capacitor_loop` whose dominant capacitor has only
  registered PWL diodes among the switch / Newton branches at its terminals, on an armed
  split pass (`rs_sub.arm`: top level, `max_dt_halvings` > 0), sets `rs_sub.want` with
  z = −(1/a − 1)/γ, a = Δ2/Δ1 of that capacitor (frozen reading; a ≤ 0 → z = −1e12),
  f = J, tol = the state's noise band. `restart_lined` discards the pass (its record, its
  rows) and `substep_run` re-takes the step; `on_impulse='error'` does not throw on that
  pass (the pieces decide; a local flag, not the shared `rs_sub.want`, which a failed
  pass could leave set for the dt-retry ladder's unarmed re-run, review). Any switch or
  Newton device at the capacitor (a MOSFET and its body diode) keeps the impulse, and so
  does a restart interval that starts at a time event (run_restart's `ev`: a gate edge at
  the step start or inside it, a source jump; shortcut: a source edge into a diode-only
  capacitor keeps its impulse, upgrade with defect C) —
  review: C1 −M− D − C2 has only D at the dominant capacitor and was sub-stepped (63
  pieces, no record) while C1 − D −M− C2 kept it; there the gate's instant is the model. Nor a located crossing (t_from = rl_loc.t):
  a turn-on at V_th > V_f shares charge across the PWL law's own step, the model's
  instant (`test_a_located_turn_on_across_a_loop_voltage_records_the_charge_sharing`,
  which the first version of this rule sub-stepped: no record). A gate ON from t = 0 is no event there (the start-up is a probed
  jump only): C1 −M− D − C2 closed from t = 0 is sub-stepped, conduction energy on M and D
  instead of a record (the same total).
- **Sizing.** substep_run follows the mode over Ze = min(|z|, ln(|J|/tol)) ≈ 18.4 time
  constants in 63 pieces (the rest one piece), so a piece is Ze·τ/63 and its window
  γ²·Ze·τ/63 = 0.025·τ < τ for every τ: no second cliff at γ²h/64 (the brief's guess of
  an impulse left below τ ≈ dt/750 does not happen; τ = dt/1000 is resolved).
- **Numbers** (v(dt) error / turn-off error / E_cond rel / balance rel, after):
  τ = dt/12: +3.0e-4 V / −8e-4·dt / +1.4e-3 / +6.1e-4; dt/15: +3.8e-4 / −1.0e-3 / +2.1e-3 /
  +9.7e-4; dt/30: +3.3e-4 / −9e-4 / +3.2e-3 / +1.5e-3; dt/100: +1.1e-4 / −3e-4 / +3.2e-3 /
  +1.5e-3; dt/1000: +1.4e-5 / <1e-4 / +3.2e-3 / +1.5e-3 (before: +0.243 / +0.201 / +0.111 /
  +0.041 / +0.0097 V, no turn-off, E_cond −100 % with the record holding it). Bounds in
  `test_restart_startup_substeps.py`: turn-off 2·c₃·τ·Ze·z_s², E_cond and the balance
  2·c₃·z_s² (z_s = Ze/63). τ ≥ γ²dt unchanged.
- **Control.** A MOSFET closing C1 (10 V) onto C2 (1 mF each), R_on = 1 mΩ and 1/300 Ω:
  one record to M, 0.0249999999675 / 0.0249999999383 J before and after, no sub-steps.
- **Cost.** Only rule + split runs whose probe reads a diode-only capacitor jump take the
  pieces (64 per such step); the rule off never reaches `consistent_start`.

## Limitations survey and the pulse ramp corners (2026-11-30, third line)

- **Survey** (rule + split as it will ship; each against an independent oracle):

  | item | circuit | what a user reads | rule + split | oracle / method level | verdict |
  |---|---|---|---|---|---|
  | 1 (defect C) | 24 V pulse, tr = 0.03–0.3·dt, PWL diode, 1 mF, τ = dt/1000–dt/30, dt = 50 µs | the diode's conduction energy | −41 % .. −74 % (edge on grid), −91 % .. −12 % and samples 0.08–2.5 V off (edge at 10.37·dt) | closed form; rule off −60 % .. +129 % at dt, dt/20 off by −38 % (not converging) | defect: fixed below |
  | 2 (ll14 / ll15) | `ll15_boost_closed_loop`, `ll14_buck_closed_loop`, native dt | mean V(vout) over the last ms | ll15 47.80109 V, ll14 9.92665 V | trbdf2 rtol 1e-7: 47.80137 / 9.92807 (−2.8e-4 / −1.4e-3 V); split at dt/10: −1.6e-4 / −1.2e-4 V; rule off +0.088 / +0.184 V | ll15 at the method's level; ll14 1.4e-4 relative, first order in dt — the residual of item 2 (a short freewheel ramp) on a closed loop; not fixed |
  | 3 (rule alone) | — | — | split locates it (half_bridge_transformer_dc exact grade 1.0e-6 vs 1.5e-4 without, known limitations) | — | not in the shipped configuration |
  | 4 (τ ≈ dt) | sine start-up rig, τ = 0.8 / 1.6 / 3.2·dt | turn-off time, max sample error | −0.24 / −0.12 / −0.05·dt; 0.59 / 0.13 / 0.04 V | closed form; at dt/4: −0.023 / −0.009 / −0.004·dt (≈10x: second order); rule off +0.23 .. +0.40·dt, 2.8–6.8 V | the method's own error, converging: not a defect |

- **Item 1, mechanism (confirmed).** A ramp corner is no jump (`source_jumps.hpp` lists zero
  rise / fall times only), so it was no event. With an edge on the grid the step was
  sub-stepped for the diode's fast mode (Ze·τ in 63 pieces) and its last piece spanned the
  ramp's end: SDIRK integrated across the corner (dt/20 did not converge: −38 %). With the edge
  off the grid the ramp's start sat inside a trapezoidal step (−92 %).
- **Fix.** `for_each_family<Corners>` (template, default off: every existing caller compiles
  as before) adds a pulse's ramp corners; the split pushes them as in-step events and its
  step-start trigger counts them (`next_source_jump_after<true>`, `source_jump_in<true>`, split
  branches only). A cluster of corners only (`ev_c`: no gate edge, jump or b_extra jump in it)
  is no time event (`ev = false`; at a step start `rs_trig_ev = false`): the state is
  continuous there, so the diode-only capacitor sub-step rule applies to the decay after the
  ramp's end (first version kept `ev = true`: the decay became a `capacitor_loop` record and
  the step lost its lines: E_cond ≈ 0).
- **Numbers** (E_cond rel / max sample error, before → after, τ = dt/1000, tr = 0.03 / 0.1 /
  0.3·dt): edge on grid −0.41 / −0.74 / −0.58 → −1.1e-2 / −4.4e-3 / −1.6e-3, samples ≤ 1.1e-4 →
  ≤ 3.3e-9 V; edge at 10.37·dt −0.91 / −0.70 / −0.12, 0.082 V → −1.1e-2 / −4.4e-3 / −1.6e-3,
  7e-9 V. Moved the other way: edge on grid, τ = dt/30, tr = 0.1·dt +2.3e-3 → −2.6e-2 (and
  τ = dt/100, tr = 0.03·dt +2.7e-3 → −2.6e-2): the corner now ends the first piece, whose fast
  mode (z = −tr/τ = −3) is one SDIRK piece; before, the whole step was sub-stepped from its
  start (the probe's window over dt read the charge as a jump). Within the test's derived
  bound 2·C·(sτ)².
- **Left (open).** The ramp's first piece: z = −tr/τ between −1/γ² (−11.7, read as a jump and
  sub-stepped) and −(1 + √2) is neither read nor judged (no sign is decided): E_cond up to
  −2.6 %, and a ramp end on a grid point reads R(z)'s overshoot in that sample (τ = dt/30,
  edge at 10.9·dt: 1.1 V, was 5.1 V). Upgrade: read the probe's mode on a corner-only start
  without a jump (a = Δ2/Δ1 of the dominant capacitor) and sub-step for z < −(1 + √2).
  A current waveform's corners are not landed.
- **Controls.** tr = 0 (an ideal edge) keeps its `capacitor_loop` record, ½CV² (−7.6e-5 from the closed-form conduction energy at τ = dt/1000),
  with and without the split; the rule alone keeps its ramp impulse;
  `test_restart_startup_substeps.py` (switch onto a charged capacitor) and
  `test_restart_ramp_end_cut.py` (inductor cut) unchanged.
- **Review (fresh context) and fixes.** Confirmed and fixed: (a) a jump was marked hard by an
  exact float compare with the jumps-only sequence; an ideal edge 1 ulp after another source's
  corner was skipped and taken as a corner (no record, 63 sub-steps): hardness is now "a jump
  within snap" (`test_a_jump_within_snap_of_another_sources_corner_stays_a_time_event`); (b) a
  corner within snap of the step end set the end-of-step left-limit read: only jumps do;
  (c) a fast ramped pulse could fill the 8 event slots and set `ev_overflow` (sensitivities
  refuse such a step): a corner past the slots is dropped, never an overflow. Circuits without
  a ramped pulse take the old loop (`has_ramps`, computed once).

## The ramp's own piece; the split path's cost; Newton devices (fix/core-restart-ramp-piece)

- **Cost (measured).** The corner change cost +0.13 % (buck) / +0.09..0.12 % (vsi) instructions
  per step on split runs without any ramp. Not layout: executed instructions on every split
  step (a store of the hard-event count, a second flag test before the jump-source block, the
  per-cluster classification loop's flag test). Now: the corner block and the classification
  are out-of-line `PULSIM_STEP_DRIVER` lambdas reading plain values; `push_ev` is as before;
  the flag is tested inside `has_jump_sources` only (`has_ramps` implies it); a declared
  b_extra jump records itself as hard only when `has_ramps`. LTO both sides, 7 rounds, base
  b57bf691 (before the corners), final gate run: buck_pwl_split +0.104 % (head) -> -0.041 %
  (control -0.022 % [-0.031..+0.002]), vsi_pwl_split +0.090 % -> -0.025 % (control +0.002 %);
  rule off -0.007 % / +0.002 %; rule alone buck +0.044 % [+0.023..+0.073] vs control +0.008 %
  [-0.018..+0.042] (head +0.029 %; the new consistent_start flag test runs on restart pieces;
  within the 0.17 % floor of two byte-identical packages), vsi +0.010 %. (A first run: buck
  split head +0.131 %, tip -0.046 %.)
- **The ramp's own piece (mechanism, numbers).** From a ramp's first corner the piece to its
  end is one SDIRK step of z = -tr/tau: the lag s*tau builds up over tau, the probe reads it as
  no jump for z above -1/gamma^2 (moving = false, no record, no sub-step rule), so nothing
  sub-stepped it. E_cond rel: -1.0e-2 at z = -1, -2.6e-2 at z = -3, -2.1e-2 at z = -10 (a
  function of z alone across tau = dt/1000 .. dt/30); before the corners the whole step was
  sub-stepped (63) and those cells read +6e-4 .. +2.7e-3. Fix (consistent_start, non-impulsive
  branch, `has_ramps` only): at a piece a corner starts (no time event, not a located
  crossing), each diode-only capacitor's frozen probe reading gives a = d2/d1 = 1/(1 + gamma
  h/tau) and the mode's motion d1/(1 - a); the most negative z requests the sub-steps
  (`rs_sub`, sized by substep_run's rule as for the decay after a jump).
- **Grid (closed form; E rel, before the corners -> corners -> now), edge on the grid:**
  tau = dt/30, tr = 0.1 dt +2.3e-3 -> -2.6e-2 -> +6.0e-4; tau = dt/100, tr = 0.03 dt +2.7e-3 ->
  -2.6e-2 -> +6.0e-4; tau = dt/100, tr = 0.1 dt +6.0e-4 -> -2.1e-2 -> +1.8e-4; tau = dt/1000,
  tr = 0.1 dt -0.74 -> -4.4e-3 -> +2.4e-5. Ramp ending on the grid point (10.9 dt, tau = dt/30,
  tr = 0.1 dt): sample 5.1 V -> 0.95 V -> 1.1e-4 V off. Two cells off the test's grid are
  worse than before the corners: tau = dt/30, tr = 0.01 dt +1.2e-3 -> +2.6e-3 and tr = 0.3 dt
  +1.6e-5 -> +1.9e-4; both the sub-step cap's method error (max_dt_halvings 8 / 10: +1.7e-4 /
  +1.0e-5 and +1.2e-5 / +7.6e-7, vs before +4.9e-4 / -6.7e-5 and +1.6e-5 / +2.5e-6): every grid
  cell is within 0.26 %. Test bounds: c3*(ln(V/1e-8)/63)^2 = 4.8e-3 relative (the sizing rule's
  per-piece error at the cap over the mode's span), sample c3*(z/63)^2*s*tau. Review: the
  energy bound counts the integrator's error only, not the loss tracker's quadrature over pieces
  of z_k ~ 0.34; it holds because the fast mode is a small share of the conduction energy
  (margin 1.8x at the worst cell, off the test grid).
- **Exclusion scope.** `!nl_refresh_effective` is set for any stateful device history
  (device_refresh.hpp, `hs.any()`): saturable inductors and nonlinear capacitors are excluded
  from corner events too, not only Newton devices (from the code, not a run).
- **Newton devices (diagnosed, exclusion kept).** With corners landed (variant build), the IGBT
  of test_release_findings_a (100 A in 1 mH, gate 15 -> 0 V in 1 ps at 1.02 ns, dt 1 ns): the
  ramp's piece is solved with the IGBT turning off through its channel, i_L goes -100 -> -77 A
  inside it (2.0 J at ~2e10 V), the cut set at the ramp end records 2.99 J; with a 100 ps fall
  the record is 5.4 mJ. Nothing is lost by the solve: the energy is dissipated in the Newton
  IGBT, which has no loss port, so no reading books it. Landing corners there needs that loss
  port (or a Newton-region locator that keeps the instant): kept excluded (`has_ramps`),
  docs/known-limitations.md.

## Newton laws and ramp corners: a loss port does not close it (feat/core-newton-loss-port)

- **Question.** The exclusion of ramp corners on Newton runs (`has_ramps` needs
  `!nl_refresh_effective`) was blamed on a missing Newton loss port: give Newton devices one and
  (cut-set record + device loss) would be conserved. Diagnosed with the exclusion removed (a
  local build, not committed); oracle: `engine='trbdf2'`, rtol 1e-8 / 1e-9, atol 1e-12.
- **IGBT cut** (test_release_findings_a: 100 A in 1 mH, gate 15 -> 0 V from 1.02 ns, dt 1 ns,
  FWD on). Energy 5 J. Columns: cut-set record / FWD (PWL, loss port, `E_cond_electrical`) /
  IGBT (Newton, no port: rows of `p(QL)` see 1e-6 J) / unbooked (5 J minus the rest: inferred,
  not measured). The corners-landed rows are from the local build (not re-runnable).

  | fall | run | record | FWD | IGBT | unbooked |
  |---|---|---|---|---|---|
  | 1 ps | pwl, corners excluded (now) | 5.000 | 0 | — | 0 |
  | 1 ps | pwl, corners landed | 2.991 | 1.510 | — | 0.499 |
  | 1 ps | trbdf2 rtol 1e-8 (1e-6: FWD 1.7e-4, IGBT 9e-4 rel.) | 0 | 4.935 | 0.065 | 0 |
  | 100 ps | pwl, corners excluded (now) | 5.000 | 0 | — | 0 |
  | 100 ps | pwl, corners landed | 0.005 | 0.275 | — | 4.72 |
  | 100 ps | trbdf2 rtol 1e-8 | 0 | 2.143 | 2.857 | 0 |

  The voltages are physical for this model (trbdf2: |v_sw| up to 9.7e10 V at 1 ps, 3.3e10 V
  at 100 ps: no capacitance at the node, the current is carried by off-state conductances).
  The truth books the whole 5 J in the device (FWD + IGBT), no record.
- **Mechanism.** Where the Newton law carries the ramp's fast mode, the corner is landed but
  the ramp's piece is ONE stiff piece: `restart_substeps` = 0 (126 on the linear run). The
  ramp-piece rule (`rs_sub`, the probe's frozen reading: `is_cap` and `diodes_only_at`) and the
  after-end decay rule (`!cut && !nl`, `nl`: the dominant state is a nonlinear capacitor) read
  linear capacitors with only PWL diodes at their nodes; the IGBT's fast mode (the inductor cut
  through its law at a node with no capacitor) is neither (the decay rule fails on `!cut`). The
  third sub-step trigger, `substep_judge` (a PWL diode flipping on -> off in stage 2 with a stiff
  mode), is not gated on Newton but does not apply here (the FWD and D turn on). So the
  piece misplaces the energy: the record is 2.99 J where the truth has none, the FWD 1.51 J of
  4.93 J. A loss port that books the IGBT's piece energy exactly would close the SUM (record +
  FWD + IGBT = 5 J, which the exclusion already gives: the record, cause QL) but each device
  would stay off the truth by up to 3.4 J; and an end-point quadrature over a piece whose
  voltage goes 6.5 V -> ~1e10 V cannot book it (an estimate from the earlier line's ~2e10 V at
  the piece end: the trapezoid on the ends gives ~0.8 J of the 2 J).
- **Not the IGBT alone.** Same build, a 24 V ramp into a PWL diode and C = 1 mF || 200 Ohm
  (test_restart_pulse_ramp_corners's circuit), E_D vs trbdf2:
  - nonlinear capacitor (junction law C0 = 1 mF, V0 = 10 V) as C: tau = dt/1000, tr = 0.1 dt:
    corners -100 % (E_D 2e-10 J, record 2e-6 J; truth E_D 2.9e-3 J); excluded: record 0.223 J
    (the ideal edge's energy, 76x the truth's dissipation).
  - saturable inductor at the capacitor's node (+ 50 Ohm): -100 % with corners; tau = dt/30,
    ramp ending on the grid: sample 15.45 V vs 16.40 V (0.95 V, the linear run's number before
    the ramp-piece rule) and the decay recorded as `capacitor_loop` 0.037 J.
  - saturable inductor away from the capacitor (from the source node): corners work as on a
    linear run (126 sub-steps): -73.6 % -> +2.4e-5, -12.9 % -> +8.9e-5, +2.3e-3 -> +6.0e-4.
- **Decision.** The exclusion stays whole (no kind lifted): the defect is the corner rules'
  reach on Newton runs, not a missing loss port. The code comment at `has_ramps` now says so
  (comment only, same line count).
- **Design for a follow-up** (two parts, both in the restart's piece rules, not the loss
  tracker): (1) extend the ramp-piece and decay sub-step rules from linear diode-only
  capacitors to any fast mode the probe reads on a Newton run (nonlinear capacitor: its charge
  state; a Newton law at the node: read Delta2/Delta1 of the node voltage); (2) then lift per
  kind with the tests above as gates (E_D within c3*(ln(V/1e-8)/63)^2 of trbdf2; the IGBT cut:
  record ~0, FWD + IGBT = 5 J within the same bound, each device against trbdf2). Only then
  does a Newton device need a port: its piece energy over sub-steps of z_k <= 0.34 is booked
  by the existing stage-weighted quadrature if the device is given lines (StepLines). The one
  sub-case proven safe now (a saturable inductor touching no capacitor) is too narrow to lift
  alone: output chokes sit on their capacitor.

## Newton-carried fast modes: release table and the sub-step design (fix/core-restart-newton-substeps)

- **Release table (today's code, 7f47c6d7 + docs; `.scratch/nss/base.py`).** Oracle `engine='trbdf2'`
  (IGBT: rtol 1e-8, atol 1e-12; diode-C: rtol 1e-9). "off" is today's default (no rule), "rule" the
  rule alone, "split" rule + split (the candidate default). IGBT cut, 100 A in 1 mH (5 J), dt 1 ns;
  columns record / FWD (`E_cond_electrical`) / IGBT (rows of `p(QL)`; no loss port) / booked nowhere:

  | fall | truth | off | rule | split |
  |---|---|---|---|---|
  | 1 ps | 0 / 4.935 / 0.065 / 0 | 0 / 0.033 / 0 / **4.967** | 5.000 / 0 / 0 / 0 | 5.000 / 0 / 0 / 0 |
  | 100 ps | 0 / 2.143 / 2.857 / 0 | 0 / 0.033 / 0 / **4.967** | 5.000 / 0 / 0 / 0 | 5.000 / 0 / 0 / 0 |

  24 V pulse ramp through a PWL diode into C = 1 mF || 200 Ohm (+ the kind), dt = 50 us, edge at
  10 dt unless noted. E_D relative to the truth; worst sample |dv| over 6 dt after the edge:

  | kind, tau, tr | off | rule | split |
  |---|---|---|---|
  | nonlinear C, dt/1000, 0.1 dt | -61 %, 38 V | -100 % (rec 0.223 J), 3.5e-10 V | same as rule |
  | nonlinear C, dt/100, 0.3 dt, edge 10.37 dt | +16 %, 37 V | -16 %, 0.57 V | -15 %, 0.57 V |
  | nonlinear C, dt/30, 0.1 dt | -55 %, 35 V | -100 % (rec 0.223 J), 1.9e-4 V | same as rule |
  | nonlinear C, dt/30, ramp ends on 11 dt | -55 %, 35 V | -69 %, 3.4 V | -68 %, 3.4 V |
  | saturable L at C, dt/1000 | -60 %, 24 V | -100 % (rec 0.288 J), 8e-12 V | same as rule |
  | saturable L at C, dt/100, 10.37 dt | +19 %, 23 V | -15 %, 0.79 V | -13 %, 0.79 V |
  | saturable L at C, dt/30, ends on 11 dt | -49 %, 21 V | -65 %, 5.2 V | -63 %, 5.2 V |
  | linear C (control), dt/1000 | -60 %, 24 V | -100 % (rec 0.288 J) | +2.4e-5, 2.6e-9 V |
  | linear C, dt/30, ends on 11 dt | -49 %, 21 V | -65 %, 5.2 V | +6.0e-4, 1.1e-4 V |

  Reading: with the rule off these circuits are worse on every sample (the trapezoid charges the
  capacitor through the diode to 45-62 V from 24 V and holds it there: 21-38 V off to the end of
  the run) and the IGBT cut books 4.97 J nowhere. Rule + split closes the IGBT's balance (the 5 J as one
  cut-set record, the split between devices wrong) and holds every sample to 3.4-5.2 V at worst
  (the ramp ending on the grid); its conduction energy is off by 13-100 % (the ideal edge's energy
  goes to the record). Split is never worse than the rule alone. So these circuits are not a
  blocker for flipping the default: they are wrong today and, on samples and on the energy
  balance, less wrong with the flip. The diode's conduction energy is NOT less wrong: it gets
  worse in 5 of the 9 rows (e.g. -61 % -> -100 %, -49 % -> -63 %; better only in the two
  dt/100 rows and the linear-C control), so the per-device loss on them stays wrong either way
  (known-limitations).
- **Mechanism with the exclusion lifted (diagnostic build, env-gated, not committed:
  `.scratch/nss/diag.patch`, `dig.py`).** Two rules miss, for different reasons:
  1. *The ramp's piece.* The probe at the piece's start reads nothing: d1 = d2 = 1.9e-7 A, a =
     Delta2/Delta1 = 1 (100 ps fall, window gamma^2 h = 29 ps; the gate is still at 10.6 V, the
     channel fully on). The rate is not a lag at a fixed tau that the start can see (the diode-C
     case): the gate CREATES it inside the piece (the IGBT's alpha_on goes 1 -> 2e-22 over the
     ramp; tau = L*G goes 20 ms -> ~1 ps). Neither Delta2/Delta1 nor the linearised conductance
     at the piece start (20 S) can size it. (Also: `source_jump_in<true>` returned false at the
     piece starting at the 1.02 ns corner, so the rule was not even consulted there.)
  2. *The decay after the ramp's end.* Recorded as a cut set and the decay rule's `!cut` stops
     it. Forcing it shows two more defects for an inductor state: its d1 is read against
     `v_prev` (an inductor's slot holds a voltage, ~1e9 V here, not `i_prev`), and its floor
     `tol_i = g_leak (1 + v_max)` is 773 A (g_leak ~ 1e-9 S, v_max ~ 7.5e11 V in the probe), above the 84 A jump: in a cut
     carried by off-state conductances the floor equals the carried current by construction.
     With `i_prev` and no floor the probe reads the mode correctly: a = 0.0035, z = -979 per
     ns step (tau = 1.0 ps = L * 1.03e-9 S, the FWD's off-state conductance).
- **What fixes it (measured on the diagnostic build, inferred IGBT = 5 J - record - FWD - L's end
  energy, since the IGBT has no port; the inference folds the pwl run's own energy error into the
  IGBT, so its agreement with trbdf2 is the evidence, not the balance):** the ramp's piece
  sub-stepped at the cap (2^max_dt_halvings pieces; the documented fallback when the rate cannot
  be read) and the decay rule with i_prev and without the floor. Diagnostic only: the cap was
  forced by `NSS_CAP` at the hard-coded corner time 1.02e-9 (z = -50, f = 1, tol = 1e-30, so
  n = n_max); the patch's `NSS_RP` path alone does not size the piece correctly (its z = -1e12
  takes the sizer's remainder branch) and runs on every non-impulsive piece; `dig.py` runs the
  default max_dt_halvings 6, the rows below set 8 and 10 explicitly:

  | fall | max_dt_halvings | record | FWD | IGBT (inferred) | truth FWD / IGBT |
  |---|---|---|---|---|---|
  | 1 ps | 8 | 0 | 4.9353 (+1.2e-4) | 0.0647 (-1.1e-2) | 4.9347 / 0.0654 |
  | 1 ps | 10 | 0 | 4.9347 | 0.0653 (-1.5e-3) | |
  | 100 ps | 8 | 0 | 2.1432 (+1.4e-4) | 2.8568 (-1.1e-4) | 2.1429 / 2.8571 |
  | 100 ps | 10 | 0 | 2.1429 | 2.8571 | |

  The ramp piece alone (no decay fix): 100 ps closes (record 0, 2.1432 / 2.8568); 1 ps gives the
  IGBT's ramp share right (0.0655) but the post-ramp decay goes 3.52 J record + 1.41 J FWD. The
  record that is truly instantaneous at dt = 1 ns is 0: the decay's tau (1 ps) is above the
  finest piece's probe window gamma^2 * 0.98 ns / 256 = 0.33 ps, so the sub-steps resolve it.
  (A pwl run at a uniform dt = 1e-14 agrees: FWD 4.931 / IGBT 0.065 at 1 ps; 2.143 / 2.857 at
  100 ps.) Cost: Newton iterations on the 3-step run 77 -> 3229 (factorizations 72 -> 3088): ~255
  pieces per ramp piece and per decay, each one or two Newton iterations; bounded by the cap.
- **Why not landed in this line.** Three parts remain, none done: (a) a trigger for the ramp
  piece's cap that does not depend on the probe (a corner of a source that drives a Newton
  device's control terminal: the gate node of a Newton MOSFET / IGBT), plus the missed
  `source_jump_in<true>` at a sub-dt corner; (b) the decay rule for an inductor state with a
  Newton device at its node (`i_prev`, and a floor that does not scale with v_max); (c) a loss
  port for Newton devices: without it the IGBT's share (up to 2.86 J here) is booked nowhere a
  user can read, so the balance cannot be checked by a test and the exclusion must stay.
  Gates for the follow-up: the four rows above within c3*(ln(V/1e-8)/63)^2 = 4.8e-3 relative (the
  existing ramp test's bound; measured 1.4e-4 at the cap 8), record 0 within the same bound,
  balance (record + FWD + IGBT port) = 5 J within 2x that bound (the 1 ps IGBT share at the cap 8,
  -1.1e-2, fails it: the follow-up needs the cap 10 there, or a finer reading of that piece); the controls listed in the brief
  (ideal-edge PWL cut 5 J record, 0.025 J switch onto a charged C, linear ramp cells) unchanged.
  Exclusion (`has_ramps` needs `!nl_refresh_effective`) kept whole.

## Newton ramp: the gate-ramp trigger, the decay on the current, a Newton loss port (fix/core-restart-newton-ramp)

- **Order.** The loss port first (it is the reading the other two are tested by, and alone it
  changes nothing: a port on a Newton device was refused), then the ramp piece's trigger and the
  decay rule together (neither closes the case alone: the trigger alone leaves the 1 ps decay
  as 3.52 J of record, DECISIONS above).
- **Trigger (no probe, no time).** Once per run, `gate_ramps`: the ramped pulse voltage sources
  whose node is a level-1 MOSFET / IGBT gate node or reaches one through resistors. The corners
  are landed (the exclusion lifted) only when every Newton device is one of those kinds without
  a tail, no user `nl_refresh`, no ramped pulse current source, and EVERY ramped pulse source is
  in `gate_ramps`; otherwise the exclusion stays whole. A restart (sub)step whose start lies
  inside such a ramp ([start, end) within snap) is sub-stepped at once at the cap,
  `2^max_dt_halvings` uniform pieces, with no uncut pass (`rs_sub.cap`, `substep_run`). Why the
  cap: the rate is created inside the piece (tau from L·G_on to L·G_off), so no reading at its
  start sizes it. (`source_jump_in<true>` at the corner is not the test: with period 10 s and
  dt 1 ns both ends of its snap window read the corner "at", so it returned false at both
  corners of the IGBT case.)
- **Decay.** At a corner of a gate ramp (the ramp's end), an inductor's cut-set jump is sub-stepped
  like the diode-only capacitor's: d1 against `i_prev` (the state's own slot) and no current
  floor (tol_i = g_leak·(1 + v_max) is the carried current there: 773 A against 84 A).
- **Port.** `LossTracker` takes a level-1 MOSFET / IGBT (no tail): v_of_ returns its law's
  absorbed power (device_readings `static_reading`), i_of_ 1, no mode bit (always on: no
  commutation), so every quadrature of v·i is that of the power. A line's synthetic start
  2·w1·X1 + (1 − 2·w1)·X2 is not a state: p(combination) read 25 J for a 0.065 J share; the run
  stores the same combination of the stage POWERS (`StepLines::p_start` / `p_right`). trbdf2's
  port agrees with the trapezoid of its p(Q) rows (0.06536 / 0.06537 J, 2.85714 / 2.85714 J).
- **Numbers (IGBT cut, 5 J, dt 1 ns, 12 ns; record / FWD / IGBT port / not conserved; truth
  trbdf2 rtol 1e-8: 0 / 4.93465 / 0.06536 at 1 ps, 0 / 2.14286 / 2.85714 at 100 ps):**

  | fall | max_dt_halvings | record | FWD | IGBT | 5 J − all | Newton it. |
  |---|---|---|---|---|---|---|
  | 1 ps | (before: rule + split) | 5.000 | 0 | — | 0 | 44 |
  | 1 ps | 6 (default) | 0 | 4.94513 | 0.06486 | −1.0e-2 | 2899 |
  | 1 ps | 8 | 0 | 4.93526 | 0.06539 | −6.5e-4 | 10522 |
  | 1 ps | 10 | 0 | 4.93466 | 0.06538 | −4.1e-5 | 40510 |
  | 100 ps | (before) | 5.000 | 0 | — | 0 | 44 |
  | 100 ps | 6 (default) | 0 | 2.15976 | 2.79605 | +4.4e-2 | 2046 |
  | 100 ps | 8 | 0 | 2.14323 | 2.85450 | +2.3e-3 | 6562 |
  | 100 ps | 10 | 0 | 2.14288 | 2.85698 | +1.4e-4 | 24590 |

  Level-1 MOSFET (K 50, V_T 4, body diode), same cut; truth 0.04850 / 4.95152 (1 ps), 2.48336 /
  2.51664 (100 ps): at 8, 0 / 0.04850 / 4.95213 and 0 / 2.47934 / 2.51672; at the default 6 the
  1 ps fall keeps the 5 J record (the mode outruns the 64 pieces' probe window: the residual is
  a record caused by the device, never energy booked nowhere) and the 100 ps fall reads M −6.4 %.
- **Bound** (test_restart_newton_gate_ramp): per piece c3·z_k², z_k ≤ max(fall/(n·tau),
  ln(100 A/1e-6 A)/(n − 1)), tau = 1.0 ps, times E = 5 J, doubled. The default cap's residual
  is second order (cap 6 -> 8: 16.5x and 23x) and asserted as such, not within the bound.
- **Record truly instantaneous at dt = 1 ns: 0.** The decay's tau (1.0 ps) is above the decay
  pieces' probe window gamma²·h·(Ze/Z)/(n − 1) = 0.34·18.2·tau/63 = 0.1 tau at the default cap.
- **Cost.** Only runs with `gate_ramps` non-empty take the new paths; the price is bounded by the
  cap: n pieces per ramp piece, ~1-2 Newton iterations each, plus the decay's n − 1.
- **Minimum cap (reviewer).** At `max_dt_halvings` 0-5 the landed ramp is too coarse: 5 J − all
  measured −0.35 / +3.1 / −0.14 / −0.04 J (IGBT 1 ps / 100 ps at 2-5; 4.72 J at 0, the old "one
  stiff piece"). The lift needs `max_dt_halvings >= 6` (the default); below, the exclusion stays
  (the 5 J record, caused by the device). Also from the review: a periodic gate source read a
  ramp before its `t_start` (the period wrap); fixed and tested.
- **Not done.** A ramp past the restart window's three steps is integrated as before past them;
  the other Newton kinds (saturable inductor, nonlinear capacitor, Lauritzen, IGBT tail,
  machines, external devices) keep the exclusion (DECISIONS above: they need the ramp-piece
  and decay rules extended to their states); no E_on / E_off / V_on tables for a Newton port.

## A mask cycle on exact-zero ties is no breach (fix/core-rule-mask-cycle-and-split-resume)

- **Symptom.** `examples/phase_shift_full_bridge.yaml`, every gate OFF, dt 2e-8, 200 steps, rule
  on (split on or off): 200 event-iteration breaches (`cycle_detected`, 3 solves, first at 2e-8)
  and the settle warning; rule off: 0. Waveforms equal the rule-off run to 2.38e-20 V.
- **Mechanism (measured with prints).** The four rectifier diodes (conductance form,
  V_th = V_f = 0) read exactly 0.0 V in both modes at every restart stage (backward-Euler
  stages: the secondary is exactly 0; the rule-off trapezoidal step reads ±1.3e-20 V and
  decides on its sign, without a cycle). `decide` turns an OFF diode ON at v ≥ V_on and an ON
  one OFF at i ≤ 0, so 0.0 flips them every round: OFF → ON → OFF, the mask repeats, a cycle.
  The write-up's guess (a degenerate tie at exact zero) held; the cycle check itself is
  shared with the rule-off path, there is no separate tie-break there.
- **Tried and dropped.** Holding the tie in `band_hold` (ON at i = 0 stays ON, or OFF at
  v = V_on stays OFF) moves state: the ramp test's capacitor-loop record vanished (ON hold)
  and the V_f = 0 bridge's last-bit sweep moved 3.0e-5 V (OFF hold): which side an exact zero
  falls on is round-off there, and the sweep pins one answer to it.
- **Fix.** Report only: at a cycle under the rule, `real_cycle()` (out of line) checks whether
  any diode that flipped after the last solve has a nonzero crossing signal in the solved
  mode; if so the step time is kept in `cycle_real_t`. At the step's end a breach that is
  cycles only, none real, and not a spent budget, takes the breach path's state handling (the
  last solve's bits) without the record, the warning or the strict throw. No state moves: the
  V_f = 0 bridge ends at 95.17111915440569 / 95.17111709146783 V (rule / rule + split) as on
  d24298da, with 55 / 60 → 35 / 45 recorded cycles. The guard's counters and its repair
  attempt still see every cycle (unchanged).
- **Cost.** A run without the rule executes the new code only on a breach (one flag test); under
  the rule, `real_cycle` runs only when a cycle is detected.
- **Not done.** The static path (no capacitor or inductor) keeps reporting every cycle.

