# Decisions taken while applying add-fixed-step-event-splitting

Rule for every entry: the open question's proposed option, else the
most conservative one. Format: question → option → why → how to reverse.

The proposal was written for the backward-Euler-pair restart; the split
was re-derived for the SDIRK(2,2)×3 rule (restart change, design D0):
trapezoidal `dt1`, then one SDIRK step over `dt2`, then the window's
two grid steps. A first implementation on the pair (never committed)
was read for what it learned and ported, not applied.

## Open questions of design.md

1. **Flip with the restart rule or one release later?** → Neither in
   this change: the default stays `false` (Migration step 1), as the
   restart rule's own default did. → The flip is the maintainer's,
   together with the rule's; task 7.4 is left open. → Reverse: n/a.

2. **Alternative B (one refactor) from the start?** → No, alternative
   A (sub-step 1 solved), the design's choice. → The cost gate (task
   6.2) did not fire: +6.6 % ns/step with a moving duty, +10.4 % with
   a fixed off-grid one, against 25 %. → Reverse: replace sub-step 1 by
   an interpolation of the state in `split_step` (`run_transient.hpp`).

3. **`max_events_per_step` = 8 and the 1 % snap.** → Accepted as
   proposed (`kMaxStepEvents`, `snap = 0.01·dt`). → No measured case
   needed more. → Reverse: the two constants in `run_transient.hpp`.

4. **Bisect an opaque `switch_fn`?** → No (most conservative): the split
   uses `next_edge_after` only; an opaque callable keeps the restart
   rule's start-of-step sampling and its edges are taken at the next
   grid point. → An opaque function's meaning between grid points is
   unknown: the grid-indexed idiom of the probes and the guide
   (`int(round(t/dt)) % N`) changes value at the HALF step, so a
   bisection would split every such run at t_{k-1} + dt/2, a phantom
   edge that moves results the user wrote on the grid on purpose. It
   would also cost ~10 GIL round-trips per edge. A Python schedule can
   declare its edges with a `next_edge_after(t)` method instead (read
   by the `pwl` binding only when the split is on; `trbdf2` is
   untouched). → Reverse: in the event collection of
   `run_transient.hpp`, bisect `switch_fn` on (t_prev, t] when
   `switch_fn(t_prev) != switch_fn(t)` and no oracle is given.

## Choices the design left open

- **Refusal.** `enable_substep_state_correction=True` without
  `discontinuity_restart=True` raises
  `UnsupportedError("pwl", "enable_substep_state_correction")` (a
  `ValueError`) naming both options, at the top of `run_transient`, so
  every caller (simulate, YAML, sweep, raw binding) gets it. The rule's
  refusal of the pair is gone; `test_restart_and_substep_correction_
  are_refused_together` became `test_substep_correction_requires_the_
  restart_rule`. Two C++ tests that set the option alone now set both.
- **Window after a split.** Any split sets `restart_left =
  max(left, 2)`: the remainder `dt2` is the window's first step, the
  next two grid steps are SDIRK. Their masks equal the post-event one,
  so no trigger would arm them otherwise.
- **Diode location only in a trapezoidal interval.** Only the first
  interval of a step can be trapezoidal. A crossing inside an SDIRK
  interval (after a gate edge, or a step of the window) is resolved per
  stage, as the rule alone does; its record keeps the grid
  interpolation.
- **Crossing within snap of an end.** Near the start: the step is
  re-taken as an SDIRK step (the rule alone) and the window covers the
  next two. Near the end: the pre-event solve is kept, the bits flip at
  the end and the window covers the next three steps.
- **A diode already on the far side at the step start** (a decision
  that `decide(x_prev)` would also flip): crossing at the start, i.e.
  the rule alone.
- **Several diodes.** All diodes whose crossing lies within `snap` of
  the earliest flip together at it; the others are re-decided by the
  SDIRK stages.
- **Gate edge within snap after the step start.** The step samples its
  gate at the edge (post side), i.e. the edge is taken at t_{k-1}.
- **Gate sample of a later interval.** `switch_fn(t_e)`: every schedule
  with an oracle snaps its edges (`pwm_phase`), so `t_e` reads the post
  side.
- **Source jump within snap before the step end.** The step's last solve
  reads the source at its left limit (`value_at(tau - left_by)`), and the
  next step restarts; the restart trigger for built-in sources becomes
  "a jump in [t_{k-1} − snap, t_{k-1} + snap)" with the split on.
- **No discarded `b_extra_fn` call.** A step with located events does
  not accumulate the nominal (t, dt) right-hand side first; it calls
  `b_extra_fn` at dt1's end and at both SDIRK stages (pinned).
- **dt-retry inside a split step.** The ladder rolls back to the step
  start and re-takes the step without the split (the gate keeps the
  step's start sample, interior events go to the next step, which
  restarts on the new mask). Retries are rare; a `shortcut:` comment.
  Pinned on the mains rectifier at dt = 1 ms (retries at 21/22/23 ms,
  edge at 22.4 ms: no split, 6 restart steps).
- **The V3 correction path** (direct `cache.solve_at`, Newton devices
  solved linearly, crossing read from the post-flip state) is deleted
  (design D5); it was reachable only with the option on, which now
  implies the split.
- **Sweeps.** `sweep.py` did not forward `discontinuity_restart`
  (pre-existing gap of the restart change); it does now, else a sweep
  with the split would always be refused.
- **Characterisation as pins, not strict xfails.** As in the restart
  change: with the default off both behaviours coexist, so each test
  asserts the rule-alone ("before") and the split ("after") numbers.
- **Readout of convergence tests at a common grid point.** An event off
  the grid makes "te + 0.3 ms" an off-grid time; reading the nearest
  sample adds an O(dt) readout error that looks like first order. The
  stateful-device tests read at a grid point of every dt.

## Measurements (engine, `probes/split_probe.py`)

- Task 1.3 (rule alone, before the split): DCM buck relative error at
  T/100 / T/101 / T/400 = 8.6e-7 / 6.9e-6 / 2.1e-7 (default engine
  −2.3e-4 / −5.0e-3 / −2.2e-4). **The restart rule alone removes the
  T/101 outlier**; the split takes it to 7.2e-8 / 7.3e-8 / 1.3e-9 and
  places the turn-off records within 1e-4 dt (rule alone: grid index,
  0.98 dt early).
- Factorisations (task 6.1): the off-nominal factors go through the
  8-entry event LRU of `solve_at`, keyed on the exact `(mask, dt)`. A
  fixed off-grid duty still refactors 0.76 times per period, because
  `t_e − t_{k−1}` differs by ulps from period to period; a moving duty
  refactors at every split (2.96 per period: trapezoidal `dt1`, and
  `2γ·dt2` under each mask the remainder visits). A small per-mask
  cache keyed on `dt2` would not pay: its keys never repeat exactly
  with a moving duty, and with a fixed one they repeat only up to an
  ulp. Keying on a rounded `dt2` would change numbers at 1e-16
  relative; not done.

## A ramp ending late in a restart piece (2026-12-02)

- **Symptom.** `test_restart_ramp_end_cut.py`'s strict xfail: a freewheel diode's current ending
  at 0.72·h of a restart piece read +17 % charge against a 200× refined run; the known-limitations
  row placed the window at 1.185·γh … h.
- **Mechanism (measured).** The probe reads three backward-Euler stages of γh from x0 (s1, s2, s3
  at γh, 2γh, 3γh) and arms the ramp-end cut only inside the jump branch. For a ramp to rest at θ
  in (γh, 2γh): Δ1 = rγh, Δ2 = r(θ − γh), Δ3 = 0, so the test's d' term (1 + 1/γ)|Δ2 − Δ3|
  exceeds |Δ1 − Δ2| once θ > γh·(2 + 1/γ + 1)/(2 + 1/γ) = 1.185·γh = 0.347·h: no jump, no cut,
  SDIRK across the end. Measured at h = 0.25 µs: θ = 0.34·h fires (Δ = −0.0578, −0.0022, 0),
  θ = 0.36·h does not (Δ = −0.0482, −0.0118, 0). Past 3γh = 0.879·h the probe never reaches the
  end. (The brief's guess — readings at γh and h compared against a first-stage threshold — was
  not the mechanism: the gate is the jump test itself, with three stages.)
- **Fix.** Not jumped (or jumped with no ramp end read by the ε branch, unflagged states only): a linear state whose two readings (frozen and moved sources, as the test)
  are both at rest by stage 3 (|Δ3| ≤ 1e-2·|s3 − s0|) or both kinked in stage 3 (|Δ2 − Δ3| >
  (1 + 1/γ)|Δ1 − Δ2| + tol, the test mirrored; a mode gives ρ|Δ1 − Δ2|, a constant curvature
  equal ones) is cut at θ = (s3 − s0)/r (r = Δ1/γh, or the mean of Δ1, Δ2 for the kink) once a
  fourth frozen stage from s3 reads it at rest (|Δ4| ≤ 1e-2·|s3 − s0|). Two shapes the first
  version cut wrongly: a rectifier's capacitor tracking the sine rests in the frozen reading only
  (cut at 0.29·h; a dt-retry appeared at 6 ms) — hence both readings; an LC at its peak reads Δ =
  (2, 1, 0)·c — hence the fourth stage (it reverses there).
- **Sweep** (charge over the edge step vs 200×, error / the test's derived bound; both current
  directions identical):

  | θ/h | base h=0.25 µs | tip h=0.25 µs | tip h=0.75 µs |
  |---|---|---|---|
  | 0.10–0.34 | ≤ 0.06 % (cut) | ≤ 0.06 % | ≤ 0.17 % |
  | 0.36 | −23.6 % (5.2 b) | +0.09 % | +0.25 % |
  | 0.50 | +17.8 % (2.8 b) | +0.11 % | +0.28 % |
  | 0.60 | +20.6 % (2.7 b) | +0.17 % | +0.44 % |
  | 0.70 | +17.1 % (1.9 b) | +0.17 % | +0.41 % |
  | 0.80 | +11.4 % (1.1 b) | +0.18 % | +0.44 % |
  | 0.86 | +7.7 % (0.7 b) | +0.19 % | +0.36 % |
  | 0.88 | — | +6.5 % (0.58 b) | +6.2 % (0.19 b) |
  | 0.90 / 0.95 | +5.2 % / +2.1 % | same (not read) | +5.0 % / +1.9 % |

  A cut that lands a little short of θ (r read on the diode's slowing slope) leaves piece B a
  residue it books as a `cut_set` of ≤ 8.7e-12 J (1e-4 of ½·L·i_pk²).
- **Review (fresh context).** Refuted: (a) a hole at h = 1.5 µs, θ ≈ 2γh: the output capacitor
  the ramp feeds reads d = (+0.0183, −0.0075, −0.0079) V (its rate reverses where the diode stops)
  and passes the jump test by 0.4 % (|Δ1 − Δ2| = 0.02588 against |Δ2|/γ = 0.02576); the jumped
  branch's ε read found no ramp on that capacitor and the step booked a `capacitor_loop` impulse
  of the whole ½·L·i² (−50 % charge at 0.58·h; −45 % at 0.60–0.64·h on the base too). The late
  read now also runs when the jumped branch armed nothing, on unflagged states only (on flagged
  ones it read a real jump's own decay as a ramp to rest: 13 jump-conservation / right-limit /
  start-up tests lost their records); +0.3 … +0.5 % from 0.50·h to 0.86·h there. (b) The second
  hole it reported (an n = 1 diode, 24 V, θ nominally 0.74–0.80·h) is the 3γh limit: that diode's
  drop is not the 0.7 V the nominal θ assumes, and its ramp still moves 94 % of its rate in stage
  3 (θ ≈ 0.93·h). (c) The fourth stage now puts back everything the probe's ε solve does (x,
  b_extra, iters, flipped, mask_cycle, stamped_mask, the round-off budget and counters): the
  ideal-share check below it read the fourth stage's mask. (d) The known-limitations row said the
  rule alone keeps +17.8 % at 0.5·h: that is for an edge on the grid; off the grid the rule alone
  samples the gate at the step start and loses the pulse. (e) `ll15_boost_closed_loop` (split)
  moves (cuts 476 → 563; V(vout) ≤ 2.2e-4 V, closer to a dt/20 run): in the CHANGELOG. Not
  refuted: seven reference circuits (buck_dcm, boost_classic, flyback, rlc_step, bridge
  rectifier, lc_resonant_tank, rl_natural_response) bit-identical with the split, every circuit
  bit-identical without the rule and with the rule alone; no NaN; no allocation per step.
- **Gate (d24298da → tip).** pwl identity 385/388: `ll14` / `ll15` pwl+split move (cuts 27 →
  148 / 476 → 563), `ll13_active_clamp_forward` pwl+split only counts more factorizations (the
  fourth stage; states identical); every `pwl` and `pwl+restart` cell identical; trbdf2 380/380;
  exact 36/36. REFERENCE_STATUS (regenerated): ll14 pwl+split err_rms 0.126 → 0.111 (its edge
  err 0.0441 → 0.0561), ll15 0.0279 → 0.027 (edge err 0.00568 → 0.00501); the dsed column of
  half_bridge_transformer_dc / flyback_converter moves with the base itself (the same on a run
  of d24298da). Cost (LTO, 9 rounds, medians vs a byte copy of the base): fwd_restart −0.015 %
  (control −0.002 %), hbt_restart +0.037 % (+0.018 %), buck_pwl +0.017 % (+0.003 %), vsi_pwl
  +0.002 % (−0.043 %): inside the control's spread.
- **Cost.** The new reading runs only with the split, on a restart piece the cut is armed for,
  when the jump test did not fire: a few flops per linear state, and one stage solve on the two
  shapes only. `fwd_restart` / `hbt_restart` (rule alone) do not execute it.
- **Left open.** Ends after 3γh (reading them needs stages past 3γh on every steady ramp: a solve
  per restart piece); nonlinear capacitors and saturable cores; the rule alone.

