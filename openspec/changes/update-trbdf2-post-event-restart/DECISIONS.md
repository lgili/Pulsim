# Decisions taken while implementing (no owner answer yet)

The open questions of `design.md` had no answer and none was marked
"proposed"; the most conservative option was taken.

1. **One-release opt-out flag?** → Kept, C++ only:
   `TrBdf2Options::refresh_after_event` (default `true`). `false`
   restores the old step sequence exactly (no refresh, accepted-step
   memory). Not exposed to Python. Why: the cheapest rollback and
   bisect handle, and it lets a C++ test compare old and new on the
   same build. Reverse: delete the field and the two `if` it guards.
2. **Delete the known-limitations row if the stall reproducer passes?**
   → The row stays unless the reproducer passes (task 5.1); see the
   result recorded in `tasks.md` 5.1. Reverse: n/a.
3. **Split the initial-settle refresh into its own change?** → Moot:
   the initial-settle refresh is not shipped (see 6).
4. **Lengthened refresh probe at tight tolerances (design D1,
   `h_p = max(h_probe, h·0.14·ε/rtol)`)** → Not implemented; task 3.4
   measures whether it is needed (see `tasks.md`).
5. **SDIRK(2,2) fallback (D3)** → Not implemented. Its gate did
   trigger in a form the design did not foresee: 4.3 fails because at
   a diode turn-off the probe exists but holds a stiff mode (see 6),
   not because no probe exists. SDIRK needs a fourth stage form in
   five stateful devices; left as the follow-up for diode events.
6. **Material deviation: the refresh is applied at GATE-driven events
   only** (a landed gate edge, and a gate edge settled at a step
   boundary), not at diode events and not at the initial settle. It
   was implemented at all five places first and measured with
   `probes/trbdf2_baseline.py` (rtol 1e-5):

   | circuit | before | refresh everywhere | gate events only |
   |---|---|---|---|
   | 325 V bridge, 1 mH line | 22 diode events, 1242 steps, 2906 solves | 5814 events, 7157 steps, 78796 solves | unchanged (no gates) |
   | Level-1 MOSFET half bridge (no gates; body diodes) | err 4.14e-4 | err 4.34e-2 | unchanged |
   | bridge, initial-settle refresh only | completes | `max_steps` exhausted at 33.5 ms | — |
   | buck CCM | 7241 steps | 1636 | (see tasks 4.2) |

   Cause, measured on the bridge: a diode turn-off at the zero
   crossing of the line current leaves the 1 mH inductor on a
   g_off-only path. The probe then holds the stiff L·g_off mode
   (picosecond time constant; v(ac1) swings by 100 V in 1e-12 s) and
   the refreshed `v_L` feeds it to the trapezoidal stage, which does
   not damp it: ringing, diode flips, chatter. The stale slot is not
   right either, but it is bounded. A guard on the refreshed voltage
   (skip it when it leaves the circuit's voltage range, 1× and 3×)
   changed nothing. The initial-settle refresh only perturbs the
   bridge's state by roundoff-sized amounts, yet that was enough to
   turn its later event sequence into a grind: the bridge's event
   handling is sensitive to perturbations at this level, which is
   itself worth a look (not in this change).

   The proper cure for the diode-event case is an L-stable first step
   after the event (design D3, SDIRK(2,2)), which needs a fourth stage
   form in five stateful devices; not done here. Consequence: task
   4.3 (DCM buck, no accepted step below 1e-11 s) is not met — those
   steps follow the diode turn-off — and stays a strict xfail. The
   spec delta was narrowed to what ships. Reverse: call
   `refresh_after_event` after the diode cascades and the initial
   settle (the call sites are the cascades marked in the engine).
7. **The edge probe is committed as a recorded step (landed gate
   edges).** The slot-only refresh (states kept, slots replaced) passed
   the step targets, but 17 cross-engine loss/charge/recovery tests
   failed: post-processing integrates each quantity across samples
   with the per-sample switch state, and a 4e-6 s first post-edge step
   made that integral ramp across the edge with the wrong mask. The
   cascade's last probe is a valid trapezoidal step of `h_probe` under
   the post-edge mask, so it is now committed (history, Coss and the
   stateful devices updated, sample and mask recorded) and the
   derivative slots follow from that update. The slot-only refresh is
   kept where no step can be committed: a gate edge settled at a step
   boundary, and a probe that would reach `t_end`. Cost: one extra
   recorded sample per edge (not in `n_accept`); the buck table is the
   same within 1e-6 (1636 steps, 5018 solves, error 7.18e-5). 13 of the
   17 then passed unchanged; the other 4 pin trbdf2/auto conduction
   losses to 1e-6 relative and were re-pinned (CHANGELOG). Reverse:
   pass `commit=false` at the landed-edge call site.
   Two consequences of the commit, fixed: (a) the opaque-`switch_fn`
   pulse learner read the toggle at the next step's start, `h_probe`
   after the edge, and `h_probe` differs per edge (`gate_pulse_min`
   came out 2.999995e-6 instead of 3e-6); the commit now records the
   toggle at the edge. (b) A controller tick inside the probe would
   fire `h_probe` late (9e-12 s); the engine falls back to the
   slot-only refresh when a tick or `t_end` lies within the probe.

## Follow-up (maintainer decisions, 2026-11-13)

8. **Every probe failure is handled (silent wrong answer ended).** The
   zero-time cascades (gate edge, boundary settle, diode event, diode
   landing) ignored `probe_solve`'s result; a failed Newton probe left
   `x_trial` at its warm start and the diode bits were decided on it.
   `probe_solve` now retakes a Newton failure at 100x the step up to the
   probe cap (only a singular factor is learned as the run's probe
   floor: a Newton failure depends on the state), and a cascade with no
   converged probe throws a named error (`SimulationAborted`). The
   landing sub-step rejects on a Newton failure; a localisation trial
   that fails ends the refinement. The initial settle keeps its bits on
   failure (the start state is consistent with them) and the restart
   keeps the old slots. Measured: saturable buck inductor, roundoff
   acceptance off: 11.13 V → 12.85 V (pwl 12.849 V); with acceptance on
   both builds are right (probes/sat_buck.py). C++-only
   `TrBdf2Options::newton_roundoff_acceptance` (default true) exists to
   run that test.
9. **One L-stable SDIRK(2,2) step after each diode event on circuits
   with a Newton device law; none after the initial settle; none on
   piecewise-linear circuits.** Alexander SDIRK(2,2), γs = 1−1/√2 = γ/2, so
   C/(γs h) = 2C/(γh): both stages are the trapezoidal companion at
   dt = γh with the derivative slots zeroed and the state slots set to
   the stage base (stage 2 base x0 + ((1−γs)/γs)(x1−x0)). Same factor,
   no new device stage form. Error estimate: the embedded
   h(1−γs)(k1−k2), unfiltered, with exponent −1/2 in the controller
   (design D3). Circuits with Coss, Lauritzen, IGBT tail, PMSM or a
   saturable inductor take TR-BDF2 steps as before. Measured, rtol
   1e-5, diode × N / settle × M (err, time-weighted err, steps,
   rejects; `probes/trbdf2_baseline.py`):

   | circuit | today (0/0) | diode ×1 | diode ×2 | diode ×3, settle ×3 |
   |---|---|---|---|---|
   | MOSFET half bridge | 4.66e-4, 5.73e-3, 1555, 772 | 3.30e-4, 2.0e-4, 1280, 173 | —, 1.5e-4, 1312 | — |
   | DCM buck | 1.25e-5, 1.07e-4, 9457, 4745 | 1.26e-5, 1.07e-4, 9373, 4432 | | |
   | 325 V bridge | tw 5.57e-2, 1437, 501, 34 events | tw 2.87e-2, 1672, 378, 163 events | tw 5.71e-2, 1375 | `max_steps` grind |
   | boost | 1482, 223 rejects | 1494, 270 | | |
   | VSI on RL | 1235, 30 rejects | 1300, 77 | | |

   Only the MOSFET half bridge is a Newton circuit with diode events;
   the other rows are piecewise linear and were measured with the step
   forced on there (they keep TR-BDF2 in the shipped default; the
   Shockley rectifier has a Newton law but no diode events and is
   unchanged). Forced on, errors were equal or better on every row at
   the same rtol, at +47 rejects on the boost and on the VSI. Applied to every
   circuit, the full suite moved 9 pins, all on piecewise-linear diode
   circuits: bridge loss energies 0.6 % (V_f = 0 identity pin), a
   reference bridge's D2 RMS current 2.4 % from pwl (2 % allowed), the
   doubled-tolerance density 1242 → 1682 steps, a V_th-hysteresis
   event count 612 → 608, a reverse-recovery turn-off on a step longer
   than t_rr, forced accepts in a held-diode run. None of those rows
   gained accuracy, so the step is limited to circuits where a Newton
   law is present (the MOSFET half bridge is the measured gain);
   `sdirk_on_linear_circuits` (default false) turns it on elsewhere. A settle SDIRK step
   turns the bridge into a `max_steps` grind (its chaotic event
   sequence, item 6), so the settle keeps its TR-BDF2 restart. The
   derivative refresh at diode events stays off (item 6: 5814 bridge
   events). Not cured: the DCM steps below 1e-11 s (strict xfail kept;
   they are the gate-edge probe steps and the diode-landing sub-steps,
   not the first step) and the kilovolt landing artefact (SDIRK: 11919
   → 168 V at default tolerances, 1460 → 989 V at rtol 2e-6: the
   2L/h·(residual µA) is in the landing state, not in the stage
   order). C++-only `TrBdf2Options::sdirk_after_diode_event` (default
   1) and `sdirk_after_settle` (default 0); 0 restores the old run.
10. **Hosea–Shampine filter: implemented, off by default.** `solve_at`
   allows it on linear circuits: the estimate goes into the companion
   as a state increment (derivative slots zero), and the source terms
   cancel by linearity, x_f = solve(b_f) − solve(0). With the SDIRK
   step: DCM buck 9457 → 3301 steps, 4745 → 862 rejects; boost 223 →
   57 rejects. But the 325 V bridge then reported a time-weighted
   error of 13 V: one diode turned off 4334 times in 2 ms at t = 33.4
   ms (the filter lets the step grow onto the L·g_off mode). TR-BDF2
   steps alone filtered: DCM rejects 4745 → 14178. The kilovolt
   artefact is not a filter question: filtered, its peak is 20 V at
   rtol 2e-6 and at default tolerances but 1029 V at rtol 1e-6, so the
   strict xfail stays. C++-only `TrBdf2Options::filter_error_estimate`.
11. **The wrong-way rows of the baseline, explained (maintainer decision
   4).** None is an engine defect of this change; one is a separate
   defect, listed last.
   - *VSI on RL, final i_L error 6.28e-4 → 6.73e-4 A.* The reference
     scatters: `engine='pwl'` samples the opaque sine-PWM `switch_fn`
     on its grid, so each edge is quantised to dt with a random sign.
     Final i_L at dt = 1e-7, 5e-8, 2.5e-8, 1.25e-8, 6.25e-9 s:
     −4.57519, −4.58104, −4.58043, −4.58099, −4.58057 A (±3e-4, not
     monotone). TR-BDF2 bisects each edge to h_min and gives −4.58037
     (rtol 1e-5) … −4.58042 (rtol 1e-8): flat in rtol and inside the
     reference's scatter. The share of time a diode conducts beside its
     switch is 14.54 % on both engines.
   - *325 V bridge, final error 0.618 V, flat in rtol.* It is the
     floating DC bus's common mode, not the output: v(dp) − v(dn)
     agrees to ±0.01 V at every 2 ms sample, while after each
     conduction interval pwl puts dn at −0.59 V and TR-BDF2 at 0.000 V.
     With every diode off, dn is set by 1 MΩ and the 1e-9 S leakages,
     and a V_th = 0 diode at zero current is on or off within that
     leakage; both are solutions of the ideal-diode problem. The
     baseline measures v(dp) alone; v(dp) − v(dn) would not see it.
   - *Shockley rectifier error not shrinking from rtol 1e-5 to 1e-6*
     (3.73e-5 → 7.77e-5 final; then 1.64e-5, 3.30e-6 at 1e-7, 1e-8; tw
     5.5e-5, 8.5e-5, 1.9e-5, 3.8e-6). The steps barely move between the
     first two (1079 → 1273), so the error is the sum of signed local
     errors on almost the same grid; it converges from 1e-6 on.
   - *Ripple tolerance 5e-3 → 7e-2* (`test_fft_and_rms_survive_the_
     irregular_grid`). The 5.8 % is the uniform resampler at the median
     spacing (T/8) clipping the ripple cusp, not the engine: the raw
     grid gives 67.98 mV against 68.2 mV from (1−D)V_out/(8LCf²). The
     engine's own peak-to-peak is now pinned at the old 5e-3; the
     resampler keeps 7e-2 (a time-weighted AC RMS through the
     resampler is worse, −14.6 %).
   - *Separate defect, not fixed:* the 325 V bridge at rtol ≤ 1e-6
     exhausts `max_steps` (1e7) at t = 10.18 ms (1e-6) and 10.05 ms
     (1e-7), on this branch and on the build before it. That is the
     first all-diodes-off interval, the common-mode node of the
     previous point; the bridge's sensitivity to roundoff-sized changes
     (items 6 and 9) is the same mechanism. Left for a change of its own.
12. **The SEPIC grind: the error estimate at its own roundoff floor, and
   diode events that commutate nothing (2026-11-13).** `sepic.yaml` at
   rtol 1e-8 / atol 1e-12 exhausted `max_steps` (1e7) at t = 0.776 ms.
   Engine trace: D1 turns off at its current zero at 776.1222 µs while
   S1 is also off, so `sw` and `mid` are held only by g_off (2 × 1e-6
   S). Their elimination error is eps·(2C/h)·V/g_off, and the estimate
   reads it through v_L/L as h·δv/L: constant in h, 5e-11 to 1.4e-10 A
   against a scale of 1.5e-11 A (atol 1e-12 + rtol 1e-8 × 1.4 mA).
   Every h was rejected down to h_min = 1e-14 s, where KCL roundoff
   (1e-5 A) put 5 V of forward bias on the OFF diode; the crossing
   detector fired, the zero-time cascade changed no bit but recorded an
   event, three times, and the chatter guard then decided ON from the
   noise. A second path: an ON diode at +9e-10 A crossing within
   dt_floor, whose probe at t did not flip (all 77 zero-time events of
   the trace changed no bit).
   Fix: (a) a step about to be rejected on a piecewise-linear circuit
   adds the estimate's roundoff floor, eps·J⁻¹(|J||x| + |b|) read through
   each entry's estimate formula, to that entry's scale, and is accepted
   when the estimate is within it (`n_roundoff_floor_accepts`); steps
   that pass are unchanged. (b) A zero-time cascade whose probe at t
   flips nothing is rerun with its first probe dt_floor long (the
   post-crossing side); if that flips nothing either, no event is
   recorded and the step is retaken at the same h under the chatter
   guard (accepting it moved the SEPIC's V_out by 7.5e-5 V; localising
   it landed a bridge diode every 1.6e-12 s). (c) A diode-event landing
   whose cascade undoes its flip records no event and starts the next
   step from the landed x, not from the cascade's last probe: on the
   floating 325 V bridge that probe read D1 at −212 V (roundoff on a
   g_off-held node at h_zero) against +0.06 V in the landed state, and
   the detector re-found the same crossing every 4.25e-11 s (found when
   (a)+(b) moved the default-tolerance bridge onto that path).
   Measured (V_out, accepted steps, rejects, events):

   | run | before | after |
   |---|---|---|
   | SEPIC rtol 1e-8 / atol 1e-12 | `max_steps` at 0.776 ms | 17.31570342 V, 28,539, 1,085, 90 |
   | SEPIC 1e-8 / 1e-10 | 37,073 samples, 16,596 rejects | 27,499 accepted, 721 rejects |
   | SEPIC 1e-5 / 1e-7 | | 17.31574723 V, 3,507 |
   | 325 V bridge rtol 1e-5 (baseline row) | tw 5.57e-2, 1,437, 501 | tw 2.73e-2, 1,356, 129 |
   | 325 V bridge rtol 1e-6 | `max_steps` at 10.18 ms | 1,971, 80; bus within 0.007 V of pwl |
   | 325 V bridge rtol 1e-7 | `max_steps` at 10.05 ms | 3,241, 86; bus within 0.0015 V of pwl |
   | Ćuk (`cuk_converter.yaml`) default | 78,414, 122,804 rejects | 12,828, 371 rejects; V_out equal to 4e-7 V |
   | Ćuk rtol 1e-8 / atol 1e-12 | 989,930, 3,163 forced accepts | 88,284, 1 forced accept |

   Every other row of `probes/trbdf2_baseline.py` and every trajectory of
   the golden probe is byte-identical; the floor's two extra solves
   raise `cache.event_hits` (buck 3,569 → 4,779). The bridge's common
   mode v(dp) stays undetermined (all diodes off, tied by 1 MΩ): it
   differs from pwl by up to 41 V at rtol 1e-5 (22 V before). The Ćuk's
   node `mid` still reaches 3.4e6 V (3.5e6 V before).
   The 16× sample growth of `sepic` on the c1 build (409,476 samples
   against 4,701 at baseline) is the same regime: 390,959 of those
   samples lie in switch-and-diode-off intervals, 387,085 of them with
   |i_L1| < 10 mA. At the default tolerances the run takes 3,721
   samples (17.31575 V).
   The DCM buck (task 4.3) is a different mechanism and stays an xfail:
   0 floor accepts, 246 forced accepts, smallest step 4e-15 s, 4,325
   accepted steps below 1e-11 s. Those steps are the stiff L·g_off mode
   after a turn-off with residual current (τ ≈ 2e-13 s, `sw` swings to
   5.6 kV), which the raw estimate reads as error, plus the gate-edge
   probe steps that are committed and short by design. The
   Hosea–Shampine filter (item 10) does not remove them without the
   SDIRK step.
   Two warnings lost the runs that exercised them. The snubbed boost
   (6 ms, `engine='auto'`) took 5 chatter breaks and warned that D1
   rode its conduction boundary; it now takes 0, with the same tail
   average (53.6778 V both builds) and 603 forced accepts instead of
   670. The floating bridge with a 1 mH choke at rtol 2e-5 held a
   diode (9 events, 2 chatter breaks, 12 forced accepts); it now holds
   none (2 events, 0, 0), dn stays within 344 V and the bus is
   unchanged (329.0959 V). At the default tolerances that run also
   went from 50,566 samples to 1,132. The boundary-ride warning is now
   pinned by calling `_trbdf2_warn_stats` with the count the boost had.
   The held-diode warning's subnet naming has no run left that reaches
   it; `test_diode_state_reconstruction.py` still covers the warning
   itself.
13. **The ll08 regression: a long restart step and no sample at the event
   (2026-11-13).** `ll08_buck_mosfet` on trbdf2 went from 0.00231 to
   0.0252 (strict measure against trbdf2 at rtol 1e-8; edge mismatch
   9.6e-9 → 4.8e-7 s) with item 9's SDIRK step; with the step off it was
   0.00231 again. Engine trace at the first turn-on of D1 (gate corner at
   4.42 µs): the step from the corner finds D1 held OFF on its forbidden
   side, the zero-time cascade turns it ON at t, and the SDIRK restart is
   taken at the pre-event h = 5e-7 s and accepted (err 0.19). TR-BDF2
   read stale derivatives there and was rejected down to ~10 ns. The
   integration was right; the record was not: V(sw) is algebraic and
   jumps from +24 V to −0.1 V at the event, and with no sample between
   the event and the end of the 500 ns step the trace ramped across it
   (first sample in the new state 4.92 µs: the 0.48 µs "late" edge).
   The reference (rtol 1e-8) had a 33 ns ramp of its own.
   Options: (a) a short restart step (cost: steps on every event, and it
   only shortens the ramp); (b) record the cascade's last probe — a real
   solve under the post-event bits from the committed state,
   `last_probe_dt` long — as a sample, not committed (the step still
   starts from x; a later commit that would not lie after it replaces
   it). (b) taken, on circuits that take the SDIRK restart (the only
   ones whose post-event step can be long). The sample records the
   post-event mask (`mask_at(t)`; a landing has already reset
   `gates_decided` to the pre-commutation mask — recording that made a
   49.4 V held-diode warning out of a correct sample).
   The MOSFET half bridge on the merged tree had 240 rejects, not the
   173 of item 9: 215 were the SDIRK restart step itself, taken at the
   pre-event h (err 2.4–3.5 at 4–5e-7 s, then accepted at about half).
   Like the post-gate-edge memory (item 4.1), the controller's proposal
   after the last accepted restart step of the same diode turning the
   same way now starts the next restart step (`h_mem_diode`, 2 slots per
   diode).

   | run | before | after |
   |---|---|---|
   | ll08 trbdf2, strict vs rtol 1e-8 | 0.0252, edge 4.8e-7 s, 277 rejects | 1.11e-4, edge 2.1e-11 s, 69 rejects, 2001 steps |
   | ll08 trbdf2 vs pwl dt = 2.5e-9 s (independent) | 0.0245 | 0.0141 (= the rtol 1e-8 run's own 0.0141) |
   | MOSFET half bridge, tw / final error, steps, rejects | 2.01e-4, 8.66e-5, 1351, 240 | 2.36e-4, 5.44e-5, 1412, 101 |

   Held-diode warnings on the half bridge are unchanged (16 and 81
   samples, ≤ 3.1 V, as before). Every golden trajectory is
   byte-identical (none has an event followed by an SDIRK step); in the
   reference status only `buck_mosfet_nonlinear` trbdf2 moved (5.04e-7
   → 5.08e-7, agree) and the pwl cells of the two circuits whose
   reference gained samples (ll08: 0.2274 → 0.2278, 0.0843 → 0.0842).
   To reverse: drop `record_post_event()` and
   `restart_size_after_diode_event()` at the two event sites.

14. **A DC operating point that does not exist is refused, not returned
   (2026-11-13).** Question: `compute_dc_op` on 48 V across 2 µH +
   158 µH returned I(L1) = 2.4e13 A (the source over the inductors'
   1e-12 Ω DC regularisation), and `ll16_flyback_closed_loop` ran from
   it. Options: (a) a residual or magnitude test on the result; (b)
   find the loop structurally and refuse before solving; (c) both.
   (c) taken. The structural rule: node potentials are propagated over
   the branches whose DC voltage is fixed — voltage sources (DC, PWM,
   sine, pulse at `t_eval`), inductors, coupled windings and saturable
   inductors (shorts at DC) — with a weighted union-find; a branch whose
   ends already have a fixed difference that disagrees with its own
   closes a loop with a nonzero EMF. An ideal-transformer winding is
   fixed once the other winding's ends are tied (v_s = n·v_p),
   repeated to a fixpoint, and the refusal then also names the path
   that tied the other winding. A loop whose EMF is zero (inductors in
   parallel, a pulse source at 0 V at `t_eval`) has finite solutions
   and is not flagged; controlled sources (VCVS, CCVS, gyrator) are not
   followed. The refusal is `UnsupportedError(engine, 'dc_operating_point',
   <the source>, <its kind>)`, listing every device in the loop and the
   two ways out (zero state or explicit initial conditions; winding
   resistance). It runs at the top of `compute_dc_op`,
   `compute_dc_op_newton`, `compute_dc_op_with_strategy` and
   `compute_dc_operating_point` — before any rung or direct-failure
   handler that catches `std::exception` and would re-wrap it. After
   the solve, a state that is not finite or exceeds 1e10 × the largest
   source (at least 1) is refused (`runtime_error`, naming the unknown).
   Callers: `simulate(start_from_dc_op=True)` (pwl; engine `'pwl'` in
   the refusal), `run_transient_bdf1(start_from_dc_op=True)`,
   `pulsim.compute_dc_op` and the AC / MNA-sweep / adaptive wrappers
   all let it through; the only fallback is the benchmark v1 reader's
   DC start, which catches exactly this feature, warns, and starts from
   zero state (as `uic`). Evidence: of the 111 benchmark circuits the
   reader builds, two are refused — ll16 (it had started from 2.4e13 A)
   and `ll13_active_clamp_forward` (it had failed with "no DC operating
   point" after Newton did not converge). ll16 now runs from zero; its
   cells stay `error` (pwl dt/2 vs dt/4 differ by 0.166: no converged
   reference) and the circuit itself is not a flyback (Lm_core and Lsec
   are uncoupled; I(Lm_core) ramps to 604 A = 48 V·2 ms/160 µH). ll13
   runs and is frozen at its first measured cells (pwl 4.51,
   pwl+restart / pwl+split 0.335, trbdf2 0.00133 — worst V(ctrl_main), a
   PWM source edge). The 11 examples and projects that start from the
   DC operating point (`start_from_dc_op=True` or `compute_dc_op`) all
   still run. To reverse: drop the `require_no_dc_voltage_loop` /
   `require_sane_dc_state` calls in `pwl/dc_assemble.hpp`,
   `pwl/dc_strategy.hpp` and `pwl/dc_operating_point.hpp`.

15. **Two Linux-only CI failures were decisions made by round-off
   (2026-11-17).** CI at 485ab770 (Ubuntu, Eigen 3.4.0): the saturable
   transformer aborted on trbdf2 at 0.34 ms ("Newton failed ... h already
   at h_min") and the floating-bus bridge took 1398 steps / 122 diode
   events instead of 1235 / 14. Not the Eigen version: built against
   Eigen 3.4.0 headers on macOS, both runs are byte-identical to the
   Eigen 5 build (bridge 1235 steps / 14 events / 3 forced; transformer
   45,736 steps, 16.77750141895 V at 0.4 ms). What differs on Linux is the
   last bit of libm / the compiler. A ROUNDING FUZZ (every element value
   × (1 + u·1e-15), u uniform in ±1) reproduces both on macOS: the bridge
   ground to `max_steps` in 9 of 20 runs, the transformer aborted at
   h_min in 2 of 22 (0.350 and 0.370 ms).
   (a) Bridge. D1 and D4 carry the same current and turn off together;
   rounding decides which is detected first. The landing for the second
   solved a 3.3e-13 s step on a bus held only by OFF diodes and the 1 MΩ
   tie: 2C/h = 2.8e9 S against 1e-6 S, so the bus common mode is
   round-off (eps·J⁻¹(|J||x| + |b|) ~ 2e2 V). It read dn = +83 V and
   turned D4 back ON; D4 then rode its zero-current boundary and D2 / D4
   flipped every 1e-13 s. Option taken: a diode flips only when its
   crossing signal is past the threshold by more than that solve's own
   round-off bound, eps·(|y_a − y_k| + |v_a| + |v_k|) with
   y = J⁻¹(|J||x| + |b|) (item 12's construction). It applies to every
   zero-time cascade and the landing, costs two solves on the existing
   factor, and only when a flip is proposed; Newton circuits keep no
   factor and decide as before. A held flip is re-tested at the next
   step's end state (2C/h = 940 S at 1 µs). A PROBE whose flip is held
   is retaken 10× longer, up to span·1e-6 like a singular probe
   (`decide_probe`, stat `n_probe_noise_retakes`); with a cap of
   span·1e-9 the floating-DC bridge with a choke
   (`test_floating_bridge_with_choke_holds_no_diode`) could not decide
   its simultaneous D1/D4 V_th crossing at 13.7 µs (a floating 470 µF
   with g_off needs h ≥ 2e-8 s) and took a forced step. In the crossing
   DETECTOR the bound counts only for a crossing whose both sides are
   inside it: the far side (x_g or x_1) outside the bound, or the near
   side outside it on the committed x (not the probe x_sig, whose common
   mode may itself be round-off). Without the detector gate 5 of 8
   fuzzed bridge runs ground; with a far-side-only gate a V_th = 0.7
   bridge with a 1 mΩ floating input (`test_switch_state_record`) held a
   turn-on 0.0485 V past threshold (bound ~0.05 V at h = 60 µs), decided
   it one step late without localisation, and recorded a 493 A spike and
   a forbidden-state sample. Without that
   the gate made the `sepic` reference wrong: S1's turn-off at 9.8 µs was
   probed at span·1e-12 = 2e-15 s, where 2C/h = 1e10 S against the
   2e-6 S of two OFF devices makes the common mode undecidable
   (eps·G/g ≈ 1); the rectifier was held OFF, the committed step drained
   both inductors through g_off (τ = L·g_off = 4.7e-11 s), and the trbdf2
   rtol 1e-8 reference ended at 17.3033 V instead of 17.3157 V (pwl dt/8
   17.3149 V; every sepic cell `disagree` at 0.034). With the retake:
   17.315704 V, trbdf2 cell 2.96e-5 (as before the gate).
   Measured after, 20 fuzzed bridge runs: no grind, 0 forced accepts,
   1231-1454 steps (15 of 20 within 2 % of 1242), 7-17 events. An rtol
   sweep of the unperturbed bridge (1e-6 … 1e-4, atol = rtol·1e-3): 8-12
   events, at most 1 forced accept (it was 14-56 events, 41 forced at
   4e-5, D4 held OFF against 4.72 V at 1e-5). Committed samples with an
   OFF diode forward-biased remain: 0.61-0.64 V at every rtol, on a few
   picosecond samples of the L·g_off ringing right after a diode turns
   off at the source's zero crossing (10 and 30 ms). NOT independent of
   rounding: the event count, the step spread and the 30-40 ms bus
   average (311.155, 311.247, 311.322 or 311.341 V; pwl dt 1e-6 and
   2.5e-7: 311.344 V) still vary. The
   remaining degree of freedom is physical in the PWL model: after the
   D1/D4 pair turns off at its common current zero, which one is OFF
   first is a tie, and through the OFF interval the floating dn is set
   by nano-amp g_off leakage, whose sign flips at the source's zero
   crossings (the events at 10.000 / 20.000 / 30.000 ms). Recorded in
   KNOWN_LIMITATIONS; the brief's acceptance (identical event count,
   step count within 2 %, no OFF diode forward-biased in a committed
   sample) is not met.
   (b) Transformer. The abort is right after a D1 turn-off landing
   1.3e-13 s long: Newton at h_min, the flux row's b scale is
   2/h·λ = 1.4e12, its residual at round-off and ||dx|| stalled at 2e-7 V
   against the load-bearing 1e-9 V tolerance; roundoff acceptance
   declined it as growing. Option taken: the TR-BDF2 residual of an atan
   saturable inductor uses the flux INCREMENT in closed form,
   atan a − atan b = atan((a − b)/(1 + ab)) (`flux_increment`), instead
   of the difference of two fluxes; pwl keeps its form (bit-identical).
   With it and (a)'s localisation fix (item 16), 20 of 20 fuzzed runs
   finish to 1 ms: 109,946-109,967 steps (0.02 %), 99 events in every run,
   V(vout) at 0.339 ms 16.7714502 ± 3e-8 V, at 1 ms 15.3948549 ± 1.5e-7 V
   (rtol 1e-6). Attribution between the increment form
   and the localisation change is not separated.
   To reverse: drop the `noise` overload of
   `DiodeEventState::update_from_state` and route `decide_diodes` /
   `decide_probe` back to the ungated update; pass `increment_form=false`
   from the saturable wrapper in `trbdf2_transient.hpp`.

16. **The kilovolt after a diode turn-off was the landing, not the
   post-event record (2026-11-17).** The design workflow's DCM buck on
   trbdf2 (`Evaluator(..., engine='trbdf2', steady=SteadySpec(
   method='transient'))`) failed `implausible_voltage`: node sw at
   3854 V at 0.4855 ms. Trace: the turn-off of D1 was localised by
   Illinois and landed at the bracket's post-crossing end once the
   bracket was below 1e-4 h; the landing state held iL = −7.84 µA, and
   with D1 OFF that current has only g_off: v = i/g_off, an L·g_off mode
   (τ = 1e-13 s) that the next committed femtosecond steps traced
   (3854, 3733, 3183 V …). The sample was not the post-event record
   (this circuit is piecewise linear: no SDIRK restart). Option taken: a
   turn-off of a diode with g_off > 0 keeps bisecting until the voltage
   the residual current would put across g_off, |s|·g_on/g_off, is within
   atol + rtol·max|x|, or the bracket reaches h_min, dt_floor or the 40
   bisection cap. (With g_on/g_off = 1e12 that threshold is below the
   solve's own round-off of s, so in practice the bracket ends at one of
   the caps; a round-off floor on it is left open, reviewer 2026-11-17.) Measured: the
   Evaluator route is ok, v_c0 = 8.996246827288 V against the pss orbit
   8.99624708728943 V (error −2.60e-7 V, was 2.2e-5 before the
   regression); DCM buck to 0.64 ms max |v(sw)| 24 V, steps 1776 → 1542;
   the rectifier internal node of test_trbdf2_stateful_with_diodes 20.0 V
   at rtol 2e-6 / 1e-6 / default (was −1539 / 1460 / 1897 V), and its
   strict xfail is removed. To reverse: restore the break condition
   `(tb - ta) < max(h_min, 1e-4 h)` in the localisation loop.

17. **Reviewer risks on the roundoff paths (2026-11-17).** (a) Clamp the
   error to 1 on a roundoff-floor accept, so the controller does not
   grow h from an estimate that passed only because its noise joined
   the scale? Measured and rejected: the SEPIC at rtol 1e-8 took 662,366
   accepted steps instead of 27,529 (same V_out, 17.315704 V); h could
   not leave the floor. The estimate is kept. (b) The chatter-safe
   cascade that flips nothing now restarts from the committed x
   (`x_sig = x`), as the landing path whose cascade undid its flip
   already did; a probe of a g_off-held node is round-off. Measured on
   the 20 fuzzed bridge runs of item 15: steps 1231-1454 -> 1231-1254
   (all 20 within 2 % of 1242), events 7-17 -> 7-10, 0 forced accepts;
   the unperturbed rtol sweep, the SEPIC (17.315704 V) and the trbdf2
   baseline rows are unchanged. (c) The run
   budget of roundoff accepts is typed and settable:
   `NewtonRoundoffBudgetExceeded` (a `SimulationAborted` with the
   partial result) and `simulate(newton_roundoff_budget=)` (default 130,
   ten times the worst honest run). To reverse (b): drop the
   `x_sig = x;` in the no-flip branch; (c): drop the option and the
   `roundoff_budget` flag of `SimulationAborted`.

18. **The +1.76 V floating-bridge draw was an interpolated landing from the
   wrong bracket-start state (2026-11-18).** One rounding draw in ~600 of
   the floating-bus bridge (branch-form diodes, rtol 1e-7; CI Linux draw
   k = 9) read the 30-40 ms bus +0.5 ... +1.76 V high. Trace: at the
   23.578 ms D1/D4 turn-on the chatter guard decided the bits on the END
   of a 40 us trial (`x_sig = x_1`, bus 292.861 V). The retried 4 ns step
   then found D1 turning off at once, the bracket sat at its floor, and
   the turn-off was landed by interpolation from `x_ta = x_sig` while the
   trial solves and the history start from the committed x (293.1105 V).
   The landed state, 0.78 ps after t, was 5.4 mV below x on the 470 uF
   bus; `update_from_state` made that i_C = -6.58e6 A, and the next
   trapezoidal stage integrated it: 293.105 -> 273.303 V in one 4 ns
   step. Fix: `x_ta` starts at the committed x (trbdf2_transient.hpp,
   Illinois localisation). Measured: the bad draw -1.911e-4 V (the
   good-draw value); fuzz 0 bad in 6000 branch draws at 1e-13, 6000 at
   1e-15, 3000 conductance, 3000 `mode_selection='lcp'`. Regression:
   `test_bus_charge_is_conserved_on_every_step` (the draw itself plus
   |C dv| <= 2 h (max|i_L| + max|v|/R_L) on every sample pair). Left open
   (reviewer 2026-11-18): the bracket's signal `sa` is still read on
   `x_sig`, so after a chatter-guard break the localisation can collapse
   onto t and land a no-op (no charge error, a wasted landing); reading
   both interpolation signals on the endpoint states is the next step. To
   reverse: `Vector x_ta = x_sig;`.
   Hand-off (2026-11-18, after this fix): the PSFB example still does not
   converge in rtol (`.scratch/t10/psfb_table.py`, 1.8-2.0 ms mean at rtol
   1e-4 ... 1e-8: 23.966, 23.966, 23.966, 24.004, 24.005 V against
   24.066 V; zero-time current jumps 1888 / 2415 / 2820 / 3566 / 6810).
   The mechanism of track-10 note 43 stands (a D2/D3 tie at freewheel
   edges, probed OFF inside the L·g_off transient); this fix does not
   address it. Next in order: that tie, then the conditioning floor keyed
   on the pre-settle mode.

19. **A re-initialisation step overran a diode turn-off (2026-11-19).** On
   the ideal twin of `diode_rectifier` (branch-form diode, R_on = 0) the
   exact scoreboard put trbdf2 at 0.0044 for rtol 1e-6, 1e-8 and 1e-10
   (flat: a decision, not integration error), departing at the truth's
   25.0101 us D1 turn-off. Trace: the 24.3755 us turn-on was landed
   correctly; the ON mode ties the capacitor to the source (a dependent
   mode), so the next step is the SDIRK re-initialisation, and that step
   locates no crossing (the shortcut above the crossing detector). It ran
   a full 1 us (h_max of the 2 ms span), past the turn-off, ended with
   I(D1) = -7.07 A, and the held-diode path turned D1 off at 25.3755 us,
   0.37 us late at V(out) 9.9305 V instead of 9.9963 V. Fix: a reinit
   step that ends with a diode on its forbidden side, allowed at the step
   start (`x_sig`), beyond `held_tolerance` and the predicate's round-off
   bound, is rejected and retaken at h/10 (floor h_lo), so it ends before
   the crossing and the next ordinary step locates it (a diode forbidden
   from the start, or riding its boundary in noise, is not shrunk: no
   shorter step cures it; reviewer 2026-11-19).
   Measured (`exact`, ideal twin, old / new; truth = the mpmath ideal
   truth): rtol 1e-6 0.0044 / 4.5e-10, 1e-8 0.0044 / 4.3e-10, 1e-10
   0.0044 / 5.8e-10 (pwl+restart dt/16: 7.7e-7). Regression:
   `test_trbdf2_ideal_rectifier_reinit.py` (closed form with g_off, 2 ms:
   0.0658 V before at rtol 1e-5/1e-6/1e-8, 1e-7..2.6e-7 V after; bound
   5e-4 V = 8x the event-location error of one sample at a turn-on landed
   within its 1e-4 h bracket). To reverse: delete the `overrun` block.
   With it, the two follow-ups of #18: (a) the interpolated turn-off
   landing reads its start signal on `x_ta` (the state the line starts
   from), not `x_sig`, so the secant root lies on the interpolated line;
   (b) after a chatter-guard break re-decides the bits from x_1, `x_sig`
   is a probe at t under the new bits, not x_1, which is h later -- but
   x_1 still when that probe reads a diode on the side its new bit
   forbids (a g_off-pinned inductor at -1e-7 A): s0 from it would re-arm
   the guard at t (one reject and h/100 per break; seen as the doc
   flyback's refusal recording 1.20 M samples against its 1.1 M bound
   before this condition). Neither follow-up changes a strict reference
   cell (REFERENCE_STATUS.md unchanged). PSFB (`psfb_table.py`, 1.8-2.0 ms
   mean, truth 24.066 V): rtol 1e-5 23.966 -> 23.966, 1e-7 24.004 ->
   24.018 V; still not convergent (note 43's tie is untouched).

20. **`high_q_rlc_ringdown` at 0.0057 is phase error, not a defect.** Q =
   316, 50 periods in 10 ms. `exact` against the truth: default rtol
   (1e-5) 0.0057, 1e-6 0.0012, 1e-7 2.6e-4, 1e-8 5.6e-5 (rate ~
   rtol^(2/3), the LTE controller's order). Split by a fit over the last
   ms: frequency -1.44e-4 relative at the default (0.046 rad behind at
   10 ms), amplitude within 5e-5: the method's dispersion, not its
   damping. A ringdown over N periods needs N * 2pi * (dw/w) below the
   accuracy wanted: rtol <= 1e-6 for 1e-3 over 50 periods.

21. **The PSFB example does not converge in rtol on trbdf2: result of the
   investigation (tracks 12-17, 2026-11-19).** Circuit:
   `examples/phase_shift_full_bridge.yaml` (phi = pi/2, 100 ns dead time).
   Metric: mean of v(vout) - v(rect_neg) over 1.8-2.0 ms. Reference:
   `engine='exact'` 24.0661693 V (dt 2e-8 and 5e-9 agree to 1e-9 V). No
   independent truth exists over the full span: the mpmath tool (truth2)
   refuses at 2.4 us at dps 30 and at 1.01994 ms at dps 50 (a diode-mode
   tie its Taylor-sign test cannot break). Hand-offs:
   `.scratch/t12..t17/HANDOFF.md` on this worktree (not in git).
   Cells: mean V / forced accepts / zero-time current jumps.

   Tip b4b71492 (t14, "tip"):

   | rtol | 1e-5 | 1e-6 | 1e-7 | 1e-8 |
   |---|---|---|---|---|
   | tip | 23.96631 / 15.9k / 2455 | 23.96243 / 29.3k / 3009 | 24.01813 / 104k / 3206 | 23.94767 / 495k / 9129 |

   H0, the first wrong decision (t12). At the 2.4 us freewheel edge the
   committed trapezoidal edge probe is 15 tau of a parasitic mode
   (|lambda| = 1.146e15, tau 0.87 fs, L * g_off) that exists in the
   D2/D3-OFF mode only; its ring flips D2/D3 16 times. BE probes at
   located events plus a retaken undo-probe fix that decision (16 -> 0
   rounds) but not the run: 24.0659 / 24.0553 / 24.0786 / 24.0944 V at
   rtol 1e-5..1e-8, jumps 2253..8483.

   H1, L-stable first step after events (t13: BE edge commit, SDIRK(2,2)
   restarts, BE landing, all gated by a trap-vs-BE `rings()` test):

   | variant | 1e-5 | 1e-6 | 1e-7 | 1e-8 |
   |---|---|---|---|---|
   | BE probes (b9adb6ad) | 24.0659 / - / 2253 | 24.0553 / - / 3466 | 24.0786 / - / 4298 | 24.0944 / - / 8483 |
   | + pieces 1-4 (64b3c549) | 24.06617 / 1.1k / 112 | 24.0749 / 29.5k / 624 | 24.1068 / 116k / 1237 | 24.1228 / 583k / 8712 |

   Insufficient: the parasitic mode exists for the WHOLE OFF interval;
   at 329.92 us (rtol 1e-7, no event) an ordinary TR-BDF2 step's
   trapezoidal stage re-excites it, v_D2 reads -1.4e6 V, D2/D3 turn on.

   H2, filtered Hosea-Shampine estimate on every step (t14):

   | variant | 1e-5 | 1e-6 | 1e-7 | 1e-8 |
   |---|---|---|---|---|
   | tip + filter | 23.94597 / 10.9k / 1682 | 23.94314 / 36.6k / 1994 | 23.96828 / 50.9k / 2780 | 23.96746 / 148k / 3407 |
   | 64b3c549 + filter | 24.06616 / 0 / 3 | 24.06538 / 24.9k / 375 | 24.06661 / 95.9k / 680 | 24.05637 / 321k / 1922 |

   Necessary with the H1 pieces, not sufficient: forced accepts grow
   with tighter rtol; 94 % of them (rtol 1e-6) sit in the LS_A-off dead
   time, D_HS_A <-> D_LS_A chatter, at h_chatter = 2e-12 s. Derivative
   history ruled out from the code (t14 H2): ordinary steps already
   commit the BDF2-stage derivative (`history_state.hpp` commit_trbdf2).

   H3, ideal branch-form devices (t15: R_on 1e-3, g_off 0, 1 GOhm
   gauges; reference engine='exact' with gauges 24.0661634 V; the
   g_off -> 0 limit is known to ~4e-5 V only):

   | rtol | mean / error | forced | jumps |
   |---|---|---|---|
   | 1e-5 | 24.0661611 / -2.3e-6 | 82 | 0 |
   | 1e-6 | abort: max_steps 10M at 0.644 ms | - | - |
   | 1e-7 | 24.0661613 / -2.1e-6 | 94.6k | 0 |
   | 1e-8 | 24.0661612 / -2.2e-6 | 66.0k | 0 |

   The mean is right; the step count is not. A diode in series with an
   inductance turns off at zero current; the right successor is "all
   OFF" (inductor current a dependent zero); trbdf2 alternates the two
   complementary diodes ({D1,D4} <-> {D3} at 0.363 ms; D_HS_A <-> D_LS_A
   at 1.140 ms). `mode_selection='lcp'` refuses at 2.40002 us.

   H4, device capacitances (t16: C_oss 300 pF per bridge switch, C_j
   100 pF per rectifier diode, C_w 20 pF across the primary winding
   pri_pos-mid_b; "w" = with C_w; scale x0.1/x1/x10; no reference:
   engine='exact' fails on every capacitance variant):

   | variant | rtol | mean | forced | jumps |
   |---|---|---|---|---|
   | C_oss+C_j x1 | 1e-5 | 24.08758379 | 224 | 0 |
   | C_oss+C_j x1 | 1e-6 / 1e-7 / 1e-8 | grind abort 0.306 ms / 16.3 us / 31 ns | - | - |
   | + C_w, x1 | 1e-5 | 24.30480 | 450 | 0 ; 1e-6, 1e-7: max_steps 10M |
   | + C_w, x10 | 1e-5 | 24.58916735 | 4 | 0 |
   | + C_w, x10 | 1e-6 | 24.59055120 | 13 | 0 |

   C_oss + C_j remove the diode alternation (jumps 0) but the run grinds
   at pri_pos, the node between L_leak and T1.p (only inductors on it:
   an inductor cutset, index-2 node voltage). Short-span ladders:
   + C_w x10, 0.2-0.4 ms, rtol 1e-5..1e-8: 37.41944600 / .42144290 /
   .42175393 / .42185842 V, forced 2/2/2/4; + C_w x1, 0.05-0.1 ms,
   1e-5..1e-9: 6.42782653 .. 6.42813727 V, forced 35..539; C_w alone
   (no C_oss/C_j) x1: forced 0..10762, not monotone in rtol.
   Fuzz 1e-13, 6 draws: + C_w x10 rtol 1e-6 spread 2e-8 V, forced 4-27,
   all monotone; C_oss+C_j x1 rtol 1e-6 6/6 grind.

   H5, index-2 components out of the error norm (t17,
   `lte_index2='exclude'`, structural per-mode classification):

   | variant | rtol | include | exclude |
   |---|---|---|---|
   | C_oss+C_j x1 | 1e-5 | 24.08758379 / 224 | 24.08758387 / 103 |
   | C_oss+C_j x1 | 1e-6 / 1e-7 | grind 0.3061 ms / 16.28 us | grind 0.2854 ms / 16.21 us |
   | example | 1e-5 | 23.96630899 / 15897 | 24.02625216 / 15129 |

   Refuted. The norm already holds only capacitor voltages and inductor
   currents; the noise is in the solved currents: at h = 2e-16 s,
   std(diff i) 1.5e-8..3.7e-8 A against eps|i| = 1e-15 A, because the
   +-500 V round-off of pri_pos drives di = h/L dv.

   Mechanism chain: no capacitance at the switch and rectifier nodes ->
   L * g_off modes of ~1 fs in every mode with an OFF device in series
   with an inductance -> the trapezoidal stage re-excites them (H1) ->
   a zero-current diode turn-off has no right successor but "all OFF",
   which the settle does not select (H3) -> with device capacitances the
   grind moves to the all-inductor node pri_pos, whose voltage is solved
   to round-off at h ~ 2e-16 s (admittance h/2L ~ 1e-10 S against g_on
   1e3) (H4, H5).

   What converges: device C_oss + C_j AND a winding capacitance on
   pri_pos, at x10 of the values above (forced 4-27, fuzz spread 2e-8 V,
   rtol ladder settling to 1e-4 V). At x1 it still exhausts max_steps at
   rtol 1e-6.

   Remaining engine defects (for whoever takes them next):
   (1) a diode zero-crossing event landing next to an all-inductor node
   drives h to the 2e-16 s floor and h never grows back;
   (2) the round-off-floor accept rule's noise bound applies J^-1, with
   its signs, to a positive |J||x| vector and misses this noise.

   Unverified WIP (not for integration):
   - `origin/wip/core-p2-trbdf2-psfb` 0a99483b: b9adb6ad BE probes at
     located diode events + undo read at a longer horizon; 64b3c549
     `rings()` detector, BE edge commit, SDIRK(2,2) raw restarts with the
     filtered estimate, BE landing sub-step; 0a99483b TEMPORARY env
     toggles (PULSIM_X_*).
   - `origin/wip/core-p2-trbdf2-lte-index2` eb6ea19b: `lte_index2`
     option, `solver::index2_nodes` per-mode classification, debug
     toggles, an unbuilt C++ test.

   Fixed on the way, in the PR line: the Illinois bracket starting from
   a trial state (#18); the re-initialisation step that skipped the
   crossing detector (#19, b4b71492); a post-event record sample that
   could go backward in time (e50e7972, landing record order).

   `test_example_psfb_completes_with_a_bounded_step_count` pins 22.851
   +- 0.2 V over 1.0-1.2 ms of this non-converged run: a completion /
   bounded-step-count test, not a correctness claim.

   Release list: the trbdf2 PSFB claim of the example moves to a variant
   with device and winding capacitances; a structural refusal/warning
   for all-inductor nodes is NOT viable as tried (a simple rule flags
   ~35 of 109 healthy reference circuits: `_inductor_only_nodes` marks
   49 nodes, every buck/boost/half-bridge switch node).

22. **The gate-edge probe is recorded, not committed (release group D3,
    2026-11-20).** The committed trapezoidal probe started from the
    pre-edge slots; across a C_oss loop of tau = 0.6 ps it booked +3.9 %
    conduction energy on the release C_oss buck. Now: with a stateful kind
    the next step is the SDIRK(2,2) restart (as after a diode event);
    without one the slots come from the probe's own companion values and
    TR-BDF2 steps from x (SDIRK there cost +40 to +90 % steps on linear PWM
    circuits and moved ll12 and ll10 from agree to disagree). A probe that
    Newton retook 100x longer than requested stays committed: its slots
    are about 20 time constants past the edge (ll13). A start whose slots
    already balance the circuit to tolerance takes no restart step.
    Details: `update-number-changing-release/fixes/group-d3.md`.

23. **The stage-filtered estimate on Newton circuits does not shorten a
    C_oss turn-on; the "pre-edge slivers" are edge probes (measured
    2026-11-30 on a8282111, no engine change).** (a) Probe: the Hosea-
    Shampine filter of 22 applied on Newton circuits with the stage-2
    Newton factor already in the workspace (no extra factorisation,
    temporary switch, not committed) on the C_oss turn-on (48 V, 1 mOhm,
    1 nF, tau = 1.0 ps, saturable inductor): 7102 -> 6881 accepted steps
    (-3 %), E_cond 4.784009e-5 -> 4.784304e-5 J. The plateau step moves
    6.875e-14 -> 6.92e-14 s (err 0.729 at both): at h = 0.069 tau the
    filter (I + gamma h/2 A)^-1 multiplies the mode by 1/1.02, because the
    mode is resolved, not damped; the relative tolerance on a decaying
    amplitude keeps err constant at fixed h/tau (handoff phase B), and no
    filter of the committed stages changes that. The restart rejects stay
    too: filtered err 16, 23, 120, 1.2e3, 1.1e4, 4.8e4, 1.2e4, 240, 2.6 at
    h = 2.2e-7 ... 9.5e-15 s (raw 3.4e5 ... 0.82), so the step cannot grow
    over the mode either. Option 1 is refuted; what remains is option 2
    of the handoff (fit the mode, book its energy through the loss
    tracker) or accepting ~175 steps per edge. (b) DCM buck
    (`_buck(50, 0.3)`): the six intervals of 1.4e-14 ... 9.7e-14 s at
    periods 162-167 start ON the gate edge (within the 1e-14 s the edge
    sits before k T) and are each 1e-6 x the step before them: they are
    the committed edge probe, `max(h_probe_floor, 1e-6 h)`, after a
    landing step of 1.38e-8 ... 9.73e-8 s, the remainder of a constant
    1.098e-6 s step grid before the edge. No step ends short of an edge.
    The two other intervals below 1e-11 s are the run's first two steps
    (t ~ 4e-13 s). (c) A split resumed from a snapshot (buck with a
    100 pF switching-node capacitor, rtol default): the first run is the
    unsplit run's rows bit for bit up to its end, except that its last
    step may stop up to h_min short of `t_end` (2.6e-15 s with h_min
    4e-15 s), so the resumed grid starts off the unsplit one; from a
    bit-identical end row and the carried controller the resumed step
    sizes agree to 2e-8 relative and drift at round-off from there
    (first time difference above 1e-15 s at row 83). Off the grid, row 0
    is the first run's last row: i(Csw) and i_L differ from the unsplit
    run by 6e-5 relative there, against 5e-4 between the unsplit run and
    an rtol 1e-10 reference; at the run's end 1e-6 against 6e-3. Splits
    reproduce the trajectory to about 1/500 of the engine's own error;
    bit-identity holds only where `test_split_rlc_run_is_bit_identical`
    shows it (no switch). Not verified: whether the opaque gate's learned
    period and pulse caps (`events::SampledGate`, not in the snapshot)
    cause the round-off drift.


24. **~175 accepted steps per C_oss turn-on on Newton circuits accepted
    for this release (the owner, 2026-11-30).** Entry 23 measured it and refuted the
    stage-filter option; the cost is documented, not fixed, in this
    release. Fitting the mode and booking its energy through the loss
    tracker (option 2 of the handoff) stays open for a later release.

25. **The post-edge step count is the requested tolerance, not the
    estimator (re-measured 2026-12-03 on d6038007, no engine change).**
    Per-step trace (estimate, scale, dominating row) on a 48 V switch with
    1 nF across it into 5 Ohm, 50 kHz, defaults: 172 rows within 10 tau
    of each turn-on with the nonlinear C_oss (dominated by its charge
    row), 163 with a LINEAR capacitor (the stage filter is off by default
    and does not run there: linear circuits pay the same cost). After 7
    tenfold rejects and one smaller one (first edge of each parity only;
    later edges start from the remembered post-edge step) the step sits
    at h ~ 0.057 tau with estimate / tolerance 0.729 = 0.9^3, the
    controller's fixed point, while the scale atol + rtol·|y| falls by
    e^(-h/tau) per step: the state IS the decaying mode. TR-BDF2's exact
    local error on y' = -y/tau at h = 0.0571 tau is 0.715 of that
    tolerance, so the estimate is right to 2 %; at h = tau it is 1745x.
    The stage-matrix filter is 1/(1 + gamma h / 2 tau) = 0.98 there
    (entry 23). Rows per edge: 82 / 172 / 355 at rtol 1e-4 / 1e-5 / 1e-6
    (~rtol^(-1/3)); 1092 at 1e-8, where the default atol floors the scale
    at 1 V (1630 with atol 1e-11); 146 / 77 / 24 at atol 1e-6 / 1e-4 /
    1e-2; `esdirk43` 26 (91 at rtol 1e-8; 1.4x the linear solves per run).
    Fewer steps at the same promise need a higher order, not a filter.
    Under the same norm steps above ~6.6e5 tau meet the tolerance again
    (L-stability: true error ~4.8 tau/h |y_n|), but neither the raw nor
    the filtered estimate sees that (the filtered one levels off at
    1.6e5x the tolerance), the error grows as h shrinks there, and
    stepping over drops the edge's energy. ll13 (rtol 1e-8, 50 us):
    67-343 steps below 1e-11 s per edge, 2788 in the run (406 at the
    defaults). The committed trapezoidal edge probe (dtp 34 to 1.2e4 tau,
    amplification -0.89 to -0.9998) carries the L/R_off mode (tau ~
    2e-13 s) past the edge with one sign flip; TR-BDF2 then resolves its
    decay without oscillation, the step growing from 1.8 fs to 25 fs
    over 1.4 ps, about 3 tau / h_0 steps. Two-phase loss ports: 10174
    rows, 7728 round-off accepts, 7.94834e-3 J (as documented); the step
    there is set by the C_oss charge rows, the round-off accepts follow
    from it.
