# Decisions taken while implementing (feat/core-a-ideal-switch)

Each entry: question → option taken → evidence → how to reverse.

1. **`g_off = 0` in the conductance form.** Design "Decisions taken" #2
   says refuse it until the flip; tasks 2.1 / 1.1 say `g_off` finite and
   `>= 0`. → Kept legal (tasks 2.1). → Refusing it would remove the
   characterisation of task 1.1 (±396.8 V on `pwl`, 2.35e9 V on
   `trbdf2`), which is the measured reason the branch form exists, and
   would change no valid circuit's numbers either way; the branch form
   is the remedy the refusal would point to, and it is opt-in in this
   slice. → Reverse: one line in `CircuitBuilder::require_conductances_`
   (`g_off > 0`) and flip `test_goff_zero_*` to expect the refusal.

2. **Where the branch form lives in the capability table.** A row per
   `StoredKind` (D9) would need new kinds, and the branch form is a form
   of the Switch and Diode kinds (same mask bit, same parameters). →
   A separate table `pwl::kBranchFormCaps` ("Switch": pwl, trbdf2;
   "Diode": pwl), checked by `require_branch_form_supported` first in
   `require_supported`, by `run_transient_bdf1` and the kernel AC sweep;
   bound as `_pulsim._branch_form_capabilities()`, mirrored in a second
   docs block and checked by `test_engine_conformance.py` (one cell per
   form and engine; no silent cell). → The diode is pwl-only because its
   decisions are re-read through the solved current only in the fixed
   engine's sites (`DiodeEventState`, the split's crossings);
   `trbdf2_transient.hpp` is not ours to edit. → Reverse: add the engine
   bit to the row once its decision sites read `i_s`.

3. **Branch-form diode decisions.** The voltage law `decide(on, v)` reads
   `i = g_on·(v − V_f)` when ON. → An ON branch-form diode is entered in
   `DiodeEventState` with `g_on = 1` and reads `v = V_f + i_s`
   (`DiodeEntry::law_voltage`), so `decide` and `crossing_signal` get
   `i_s` (amperes) and every decision site stays the same code; OFF reads
   `v_a − v_k` as before. → Conductance-form entries are untouched
   (bit-identical: golden probe). → Reverse: a dedicated
   `decide_branch(i_s, w)` in `models::SwitchedDiode`.

4. **Islands bounded by OFF ideal diodes: refused, not a gauge (task
   4.2).** The design's gauge (complementarity D10) reports the potential
   at the centre of the interval the diodes allow. That is a per-mode
   replacement of the island's rows, which breaks D1's mask-invariant
   pattern (one symbolic analysis), and the centre equation couples the
   diode thresholds into the matrix. → `floating_node` with `kind =
   'Diode'` when any boundary element is a diode, naming every boundary
   element and the nodes; the message says the gauge is not implemented
   and gives the remedies (`g_off > 0`, a component to ground). With
   `g_off > 0` (the default 1e-9 in every test circuit) no island exists.
   → Reverse: implement D10 as a per-mode gauge row on a reserved
   structural slot (keeps the pattern), then drop the refusal for
   diode-bounded islands.

5. **TR-BDF2 dependent states (task 5.5 refused).** The per-mode pass
   needs a hook in the TR-BDF2 step loop (`trbdf2_transient.hpp`, not
   ours). → A static over-approximation at entry: any branch-form element
   with `g_off = 0`, or with `R_on = 0` closing a loop of voltage sources,
   capacitors or other `R_on = 0` elements, refuses with
   `dependent_states`. A circuit it refuses might never visit the
   dependent mode; none it accepts can. → Reverse: run
   `BranchStructureChecker` per mode inside the TR-BDF2 loop.

6. **One structural pass per mode, memoised.** → `BranchStructureChecker`
   keeps a map mask → result and a last-mask fast path; it is inactive
   (zero cost, zero checks) without an ideal branch element, so every
   conductance-form circuit skips it; `counters['mode_structure_checks']`
   counts the passes (4 for two ideal switches visiting their 4 masks,
   however often). → Reverse: drop the memo (the pass is O(branches)).

7. **Rank-one row update vs one factor per mask (task 3.2), by
   measurement.** Single-flip walk of 4000 masks on a 12-bit
   three-phase inverter in branch form (n = 24), best of 5, A/B/A/B
   (`[rank1_measure]` in `core/tests/layer4_v2/test_branch_form_switch.cpp`):
   the engines' per-mask factor cache 206/206 ns per solve (a hit after
   the first visit of each mask); `solve_rank1` 2113/2113 ns, and WRONG
   for the branch form: its path refactor keeps the previous pivot order
   and a flip swaps `(s, a)` between 1 and −g_off, so it lands on a
   g_off-sized pivot (`|x − x_ref| = 1.3e4` against 1.3e-8 allowed on the
   16-mask bridge; 5859 of 20000 path attempts fell back). → The per-mask
   cache stays the engines' path (it already holds one factor per visited
   mask on the one shared analysis); `solve_rank1` refactors in full when
   the circuit has a branch-form element (2195/2259 ns, equal to the
   per-mask factor within 1e-12). The conductance form keeps the path
   refactor. Dense partial-pivot growth max|U|/max|A| over the 16 masks:
   1. Same numbers with Eigen 3.4.0 (206/206 vs 2157/2209 ns, growth 1).
   → Reverse: a path refactor that re-pivots inside the path.

8. **Residual of task 3.3 on an all-OFF bridge.** With every switch open
   the bridge's inner nodes are tied by `g_off = 1e-9` alone; a 1–2 A
   injection into every row gives `‖Jx − b‖/‖b‖ = 8e-8` by conditioning,
   not by the factor. → The test checks the circuit's own right-hand side
   (`‖Jx − b‖/‖b‖ ≤ 1e-12`, measured ≤ 1.1e-15) and the normwise backward
   error under the injection (≤ 1e-15, measured ≤ 1.7e-18). Task 3.4's
   bridge rectifier is compared on its bus `v(p) − v(n)`: with every
   diode OFF its common mode is set through `Rg = 1 MΩ` by currents that
   cancel to the solver residual (7.6e-12 A in both forms; the gap scales
   with `Rg`: 7.6e-6 V at 1 MΩ, 7.8e-9 V at 1 kΩ), differential mode
   1.3e-11 V. → Reverse: none needed; the absolute node is ill-posed.

9. **Dependent modes on `pwl` need the restart rule.** The projection of
   D4 is realised by the SDIRK x3 restart, which the fixed engine runs
   only with `discontinuity_restart=True`. → With the rule a dependent
   mode runs and is recorded; without it the mode is refused
   (`dependent_states`, the message says to pass the flag), since the
   trapezoid rings on it (+-396.8 V, task 1.1). → Forcing the rule on for
   such runs was rejected: it changes every other event's integration
   too. → Reverse: arm the restart window on dependent-mode entry alone.

10. **The record is the explicit projection, `d` read after the restart.**
    One scalar constraint per dependent structure, `M` diagonal (`L` or
    `C` per state; coupled inductors are not in the structure). `d` is
    `K x(t+h)` (the restart leaves the constraint exact), so
    `lambda = (K x- - d) / sum(s_j^2 / M_j)` and `dW = lambda (K x- - d)/2`;
    `projection_gap` = max |x- - s_j lambda / M_j - x(t+h)| (0 on the
    cut-set; the step's own dynamics elsewhere). → Records are made after
    the step's commit, with x- the state at the step start: with the
    event split the split instant's state would be the right x- (noted as
    a shortcut in the code). → A mode entered only by diode changes is a
    consistent commutation and makes no record; neither does `K x- = d`
    exactly. → Reverse: compute `d` from the sources at t+.

11. **`on_impulse='error'` raises `UnsupportedError(feature='impulse')`.**
    It must pass through the step loop's `runtime_error` catches (dt
    halving would retry it); the typed refusal does. `'warn'` is one
    `UserWarning` per run from Python.

12. **An ON ideal diode that closes an ideal voltage loop is released.**
    In the ideal DCM buck the switch turns on while the freewheel diode is
    still ON, so the mode (source, closed switch, ON diode, all `R_on = 0`)
    is an ideal voltage loop and the run was refused at the first CCM
    turn-on. → The structural pass checks switches first (a loop of
    gated switches and sources is still refused) and returns the diodes
    of a remaining loop; the step loop turns them OFF and re-forms the
    mask (`counters['ideal_loop_releases']`). A second release of the same
    diode in one step is refused as `ideal_voltage_loop` (no cycling). →
    Evidence: the DCM buck then matches the prototype within 1.09× at
    N = 50 and 1.002× at N = 400 (task 6.2). → Reverse: drop the
    `loop_diodes` branch in `check_mode`; the refusal returns.

13. **Group-5 review fixes (fresh-context review, 2026-11-13).**
    - H1: a release that lands back on a mask already solved this step is
      the loop forward-biasing the diode → `ideal_voltage_loop` (was a
      silent breach with the diode stuck OFF).
    - H3: SaturableInductor, NonlinearCapacitor and PmsmMna with an ideal
      element → `dependent_states` naming the nonlinear device (the pass
      and the record model linear L and C only). Reverse: give them roles.
    - H4: `engine='auto'` routes a branch-form circuit trbdf2 refuses to
      `pwl` (or asks for `dt`) instead of raising.
    - M1: the record skips |r| <= 1e-12·Σ|x| (round-off at start/resume).
    - M2: ideal elements on a capacitor loop's path count as its elements.
    - M3: a step with a gated change ANYWHERE records (a gate can force a
      diode into the mode); shortcut noted in the code.
    - M4: the transformer primary is a connectivity tie in the pass.
    - M5: `device_loss_summary` warns for an ideal element it leaves out.
    - M6: the `dependent_states` refusal (and the record) are decided on
      the committed step and only when the committed state satisfies the
      cut-set (Σ s_j i_j = 0); the "flip at the step's end" rule keeps a
      solve whose mask is the cut-set while the diode already conducts.
    - L2: the DC structural check runs on the converged DC mode; the
      start mask is checked only when the DC solve fails.
    - Not changed: H2 (refuted: a resistive-only circuit is checked, the
      branch currents make the path dynamic); L1 (a duplicate cut-set needs
      two islands joined only by one inductor, which the floating pass
      refuses first); L3 (the extra `switch_fn` call exists only on
      opt-in split runs with an opaque `switch_fn`); L4 (commutation
      events of ideal diodes, C++ `run_trbdf2` callers, `res.i` hold —
      listed as remaining work).

## TR-BDF2 (feat/core-p2-trbdf2, task 5.5 and the trbdf2 half of group 4)

14. **One record, two engines.** → The detection of an entered dependent
    structure and the record (explicit projection, `on_impulse`) moved from
    `run_transient.hpp` into `pwl/reinit.hpp` (`in_dependent_mode`,
    `ReinitTracker::entering / record / note`), arithmetic unchanged; the
    fixed engine calls it from the same place. → Evidence: the golden probe
    and a byte compare of pwl's cut-set, capacitor-loop and ideal DCM buck
    runs (times, states, records) are identical before and after. On
    `trbdf2` the record is made after each committed step from the step's
    start state, as on `pwl`; `test_the_record_means_the_same_on_both_engines`
    pins Λ and ΔW of the same circuit to 1e-12. → Reverse: inline the
    tracker back into both engines.

15. **Which TR-BDF2 steps re-initialise.** Design D7: SDIRK x3 after an event
    with dependent states. → Every step whose mode has a dependent structure
    the last committed mode had not is an SDIRK(2,2) step, and so are the
    next two, whatever the circuit (the post-event SDIRK of
    `update-trbdf2-post-event-restart` stays Newton-only). Gated entries (and
    the start) are recorded when impulsive; diode-only entries (an ideal
    diode stopping at i = 0) are consistent and only take the steps. The
    gate-edge probe (a trapezoidal step of femtoseconds) is not committed
    when the post-edge mode is such an entry (it read 1e13 V on a 10 A
    cut-set). → Evidence: with gated entries only, the ideal DCM buck's TR
    stage after each diode turn-off read the pre-event derivative slot of the
    now-algebraic inductor current: 5 steps below 1e-12 s per period and 910
    rejects in 100 periods; with diode-only entries too: none, 210 rejects,
    orbit error 9.3e-8 V. A circuit with a Coss, Lauritzen, IGBT-tail, PMSM
    or saturable-inductor history that enters such a mode is refused
    (`dependent_states`): the SDIRK step has no stage law for them. →
    Reverse: `entering(..., gated_only=true)` in the step loop.

16. **The error estimate of the re-initialisation step.** The states of the
    entered structure jump by design (flux / charge conserved by the BE
    stages at any h), so their k1 − k2 is the jump over γ_s·h, not an error;
    left in, it does not shrink with h and rejects to h_min. → Their entries
    are zero in that one step's estimate; other states keep theirs. Task
    7.2 is measured away from the committed gate-edge probes (h_probe_floor,
    1e-14 s in both forms): 1.56e-10 s branch against 1.11e-14 s conductance.
    → Reverse: drop the exclusion loop in the SDIRK estimate.

17. **No crossing inside the re-initialisation step.** A landing there would
    be a trapezoidal sub-step across the impulse. → Crossing detection is
    skipped on that step (shortcut noted in the code); a diode left on its
    forbidden side is re-decided at the next step's start by the held-diode
    path. The `engine='auto'` route (review H4) is reversed by design D7: an
    ideal-switch circuit without `dt` now runs on `trbdf2`. → Reverse: land
    with an SDIRK sub-step.

18. **What the step-1 review changed.** The re-initialisation step's
    estimate skips the dependent states, so with every state dependent its
    proposal is 5x. → It does not set the post-edge h memory (it ratcheted
    the restart 5x per period); its growth is not capped (capping it left
    step 2 at 5e-12 s on the capacitor loop, and the switch current, a
    C*dv/h round-off, rose from 4.5e-10 to 1.14e-9 A). A resumed run
    continues its committed mode (no re-initialisation at the seam); the
    probe-commit gate counts diode-only entries; an ON branch diode's held
    tolerance scales with its current. → Reverse: each is one condition in
    trbdf2_transient.hpp marked "review M1/M3/L1/L5".

19. **Bridge on a 1 MOhm-tied floating bus: trbdf2 was right, the metric
    was wrong (step 2; corrected against the exact reference).** The exact
    30-40 ms bus average is 311.343881428885841697 V
    (benchmarks/tools/bridge_ground_truth.py, mpmath; unique mode sequence
    of 11 events). trbdf2 follows that sequence (D2's turn-on lands at
    13.234077 ms, exact 13.234043 ms). The "311.154 V, -0.19 V" read here
    before came from averaging the samples t >= 30 ms over 10 ms without
    clipping the window: trbdf2's first sample is at 30.006 ms, so 6 us of
    ~311 V were dropped (311.154 V branch, 311.155 or 311.341 V conductance
    by where that sample fell). Clipped: 311.341410 V, -2.47e-3 V in both
    forms, the integration error at the default ceiling (span/1000 =
    4e-5 s), O(h^2): -1.8e-4 V with a 1e-5 s ceiling, -7.3e-6 V with 2e-6 s,
    -1.91e-4 V at rtol 1e-7 (within rtol*|v| = 6.2e-3 V per step at
    rtol 2e-5). Over 20 runs with 1e-15 perturbations the average moves by
    <= 9e-6 V (rtol 2e-5) and <= 3e-6 V (rtol 1e-7) in both forms, while
    the diode-event count varies (6-13): leakage-scale decisions at the
    zero-current turn-offs (D3 at 1e-12 A), with no effect on the answer.
    The island KCL correction tried before (eps * 2C/h * v / G_tie on the
    common mode) is not needed and was not shipped. → Pinned:
    test_bridge_ground_truth.py (within 1e-3 V at rtol 1e-7, 3e-3 V at
    2e-5, rounding spread <= 1e-4 V). → Reverse: none (no engine change).

20. **trbdf2's periodic-source step ceiling stays at T/20 (step-ceiling
    study).** Question: would T/40 or T/80 buy accuracy? Evidence, the
    floating-bus bridge against its exact average (40 ms, both forms;
    error / accepted steps). The T/20, T/40, T/80 rows force `dt` = h_max;
    on this 40 ms run the default is min(span/1000, T/20) = 4e-5 s, the
    last row:

    | ceiling | rtol 1e-5 | rtol 2e-5 |
    |---|---|---|
    | T/20 (1 ms) | -3.08e-3 V / 632 | -4.59e-3 V / 512 |
    | T/40 | -2.98e-3 V / 631 | -4.72e-3 V / 522 |
    | T/80 | -3.75e-3 V / 687 | -5.95e-3 V / 581 |
    | span/1000 (4e-5 s) | -2.20e-3 V / 1306 | -2.47e-3 V / 1230 |

    The tolerance, not the ceiling, sets the error between T/20 and T/80
    (no monotone gain, +9 % steps at T/80). → Option kept: T/20, no
    breaking default change (no CHANGELOG entry, no re-pins). → Reverse:
    the cap in run_transient_trbdf2's periodic-source ceiling.

21. **Step-3 leftovers (order check, round-off floor, DCM xfail, ceiling).**
    (a) The C++ order check of the SDIRK(2,2) restart (half-wave RL
    rectifier, an SDIRK step after every event, controller off at rtol 1 so
    every step is the ceiling): error ratio per halving 4.09 (4.07, 4.04,
    4.0 down to 25 us), second order; plain TR-BDF2 on the same grid 2.28.
    A first attempt read 1.95 because tail_mean starts at the first sample
    past the window (an O(h) metric error); the check interpolates the
    window start. (b) spike_ok accepts a post-landing signal within the
    predicate noise: boost CCM pss gap 5.2e-9 -> 2.8e-9, everything else
    unchanged. (c) test_dcm_no_step_below_1e_11 stays strict-xfail: 2,606
    sub-1e-11 steps, 400 at each gate edge (probe commits) and 1,806 in
    the stiff L*g_off mode after a turn-off; fixing them needs an
    estimate that ignores the tau ~ 2e-13 s mode, not a landing change.
    (d) hard_switched_rc trbdf2 ceiling 4.45e-6 -> 2.5e-6 (measured
    2.2236e-6). (e) Not done: x_sig is still the pre-cascade solve after a
    second cascade at the same t. → Reverse: revert the step-3 commit.

## pwl losses and outputs of ideal elements (feat/core-a-ideal-switch)

22. **Losses, currents and commutations of ideal elements (tasks 6.4 /
    6.5, 2026-11-18).** Question: how are an R_on = 0 element's current,
    loss and turn-off reported, with no conductance law to apply? →
    Options taken: the current is the solved unknown i_s everywhere
    (`res.i` already read it; `_diode_state.DiodeStateTrace` now carries
    the column, so the state traces and every caller see a finite
    current instead of `inf·0`); `device_loss_summary` reports the
    element (`form='branch'`) instead of leaving it out (M5), integrating
    the power as the line between each step's end powers v·i (exact
    while ON: P = V_f·i is linear in i; the g_off·v² leak while OFF):
    the product of the v-line and the i-line across a commutation step
    invented 0.038 W on a 24 V, 0.5 A ideal buck, against 3.5e-10 W
    (the leak) now. Tabulated `E_on`/`E_off` go through the same
    `_switch_switching_loss` as the conductance switch. Ideal diodes sit
    exactly at V_on while ON, so the voltage-crossing commutation
    record never saw them turn off: their commutations are read from the
    stamped state at each step (time = the step end unless the event
    split located it). → Evidence (`python/tests/test_ideal_losses.py`):
    forced 10 A with V_f = 0.7 gives v_D = 0.7 V and P_avg = 7.0 W
    (window from 10 µs; the whole run reads 6.965 W, its first step
    ramps 0 → 10 A); `E_on = 10 µJ·(i/1 A)·(v/24 V)` books 5.0 µJ per
    turn-on within 4.8e-11 relative — not the 1e-12 of the task: the
    OFF leak g_off·24 V = 2.4e-11 A rides on the 0.5 A; 10 turn-ons and
    9 turn-offs of the ideal freewheeling diode recorded in 10 periods.
    Not done: the impulse energy category (6.4's last clause).
    (Numbered 14 on the ideal-switch branch; renumbered 22 at
    integration batch 11 behind the TR-BDF2 entries 14–21.)
    → Reverse: the `_ideal_entry` call sites in `losses.py`, `i_branch`
    in `_diode_state.py`, `has_ideal_diode` in `run_transient.hpp`.
    Review fixes (fresh-context review, 2026-11-18): `conducting` read
    `g_on·(v − V_f)` = `inf·0` = NaN for an ideal diode, so it was False
    on every ON step — it now reads `i_branch`; the static (dt = 0) path
    recorded no ideal-diode commutation (a sine source into an ideal
    diode and a resistor: 0 events, now 7, each within one dt after the
    zero); a result with no recorded mask, or a `conduction_specs` /
    `diode_specs` entry for an ideal element, now warns instead of
    dropping the duty, switching energy or spec silently.

23. **Group-7 measurement gate: the flip is allowed on pwl (2026-11-18).**
    (Numbered 15 on the ideal-switch branch; 23 at integration batch 11.)
    Question: does the branch form cost too much to become the default?
    → Measured (`probes/measurement_gate.py` → `measurement_gate.out`,
    median of 7 interleaved runs on a shared Mac): the 12-switch
    three-phase inverter at 1922 ns/step branch against 1791
    conductance (1.073×, 24 vs 12 unknowns, the same 251 event rounds
    and 492 segment searches); the buck at 680 vs 668 ns/step (1.018×).
    7.3's bound is 1.5×: the flip is allowed on pwl. Not done: the flip
    itself (out of this slice's scope). 7.2 was measured once the
    TR-BDF2 track landed the branch form there (#16: 1.56e-10 s branch
    against 1.11e-14 s conductance, so the branch form's smallest step
    is not the smaller one).
    → Reverse: none needed (measurement only).

## TR-BDF2 track 6 (feat/core-p2-trbdf2)

24. **The DCM grind: one filtered SDIRK step after a turn-off (linear
    circuits).** Question: 1,806 accepted steps below 1e-11 s on the DCM
    buck (400 periods) followed each diode turn-off. Cause, from the trace:
    the step after the turn-off was retried at the pre-event h (2.8e-8 s)
    and rejected down to ~8e-13 s, then grew back in four or five steps;
    the raw TR-BDF2 estimate read the L*g_off mode (tau ~ 2e-13 s, the
    residual 2.4e-8 A meeting g_off = 1e-9 S) as error at any h. Why the
    existing SDIRK restart did not help: on a piecewise-linear circuit it
    is off (item 9 of update-trbdf2-post-event-restart); forced on, it
    damps the mode in one step, but its embedded estimate h(1-gs)(k1-k2)
    reads the damped jump itself (k1 = jump/(gs h): constant in h) and
    rejects it the same way (DCM 7,608 -> 7,683 steps). Options measured
    (probes/trbdf2_baseline.py, accepted / rejects on the DCM buck):
    filter alone on every step 7,270 / 15,088; SDIRK + filter on every
    step and SDIRK after every diode event 3,301 / 862, but 18 tests moved
    (recovery energies -12 %, flyback 790 forced accepts, a fuzzed bridge
    run 0.095 V off); SDIRK + filter on the SDIRK step only 4,212 / 2,753.
    → Taken: after a turn-off of a diode with g_off > 0 on a linear circuit
    without stateful devices, one SDIRK(2,2) step whose estimate is
    filtered (W^-1 est on the stage factor), C++ handle
    `sdirk_after_turn_off` (default true). It is taken when ANY g_off
    diode of the event's cascade turned off (a bridge commutation, one on
    and one off, takes it); a cascade of turn-ons only, Newton circuits
    and ideal branch-form diodes are unchanged. Two consequences, fixed:
    (a) the post-event record (item 13 there) was the femtosecond probe,
    which has not moved the L*g_off mode: v_D = -0.52 V where the circuit
    is at -34.7 V a picosecond later, and the trace ramped across the
    0.87 us restart step (DCM boost recovery energy 9.9e-4 -> 2.4e-4 J);
    after such a turn-off the record is a backward-Euler solve over
    dt = max(h_min, 1e-4 h) from the committed state (L-stable: it lands
    on the post-jump state). The jump must be instant on that scale: if
    BE over dt and over 2 dt disagree on any capacitor voltage or inductor
    current beyond atol + rtol |x|, the mode is a real transient
    (half-wave RL: tau ~ 1e-9 s, 31 mA), and the step is the plain
    TR-BDF2 restart of before with no record (skipping that transient
    moved its reference cell 1.58e-5 -> 1.67e-4). (b) `device_loss_summary` flagged a turn-off
    unresolved from the step that carries it; a short record sample then
    hid a long step after it, so the flag now reads the step that holds
    t_off + t_rr, unless that step is flat (the plateau was already
    reached). A turn-off SDIRK step that is rejected falls back to
    TR-BDF2 steps (the flyback's coupled leakage at 1e-14 s: 100 forced
    accepts with the SDIRK step kept, 0 with the fallback; HEAD 0). The
    committed gate-edge probes stay (item 7 there): with `commit=false`
    10 loss / charge / recovery tests fail. The strict xfail
    test_dcm_no_step_below_1e_11 is now a plain test of the integration
    steps: every interval below 1e-11 s starts at an event instant (the
    edge probe, the post-event record) or in the first nanosecond.
    The records themselves are not short: on the DCM buck the interval
    starting at each of the 380 diode events is 9.6e-11 to 1.2e-10 s,
    except the first event's 9.2e-13 s in the first nanosecond. A record
    or SDIRK step that is skipped (probe failed, BE solve singular, jump
    not instant, step rejected for any reason) leaves the plain TR-BDF2
    restart; a rejected turn-off SDIRK step also removes its record (the
    jump it called instant is then resolved by TR-BDF2 steps). The
    undersampled-gate count now covers every closed pulse
    narrower than its sampling, not only a new minimum (25b lets the cap
    lapse on a quiet bit).
    Measured (rtol 1e-5 unless noted; error = max |iL|, |vC| at the end
    against expm):

    | run | before | after |
    |---|---|---|
    | DCM buck accepted / rejects / err | 7,608 / 4,306 / 1.17e-5 | 4,212 / 2,753 / 1.28e-5 |
    | DCM buck rtol 2e-5, 5e-6, 1e-6, 1e-7 err | 1.67e-5, 6.33e-6, 4.36e-7, 5.92e-7 | 1.52e-5, 6.48e-6, 4.52e-7, 5.92e-7 |
    | same, accepted steps | 6,913, 8,185, 10,857, 18,398 | 3,127, 5,292, 8,208, 18,398 |
    | DCM buck steps below 1e-11 s | 2,606 | 804 (800 edge probes, 4 in the first ns) |
    | DCM buck pss orbit v_C0 (exact 8.99624708729) | 8.9962470170 | 8.9962470170 |
    | boost accepted / rejects | 1,459 / 218 | 1,283 / 109 |
    | 325 V bridge accepted / rejects | 1,306 / 105 | 1,284 / 88 |
    | buck CCM rtol 1e-4 accepted | 1,620 | 1,617 |

    At equal rtol the DCM error moves by -9 % to +10 %; at 1e-7 the jump
    is not instant on the record scale and the run is the old one. At
    equal work it is lower (5,292 steps: 6.5e-6 against 1.67e-5 at
    6,913). Errors of every other baseline row, both pwl rows and dsed are
    identical. Rounding fuzz (20 runs, 1e-15 perturbations): DCM v_end
    spread 4.7e-8, 4,212 accepted and 800 sub-1e-11 intervals in every run.
    → Reverse: `sdirk_after_turn_off = false`.

25. **A tick at a gate edge fires before the edge probe is committed, and
    the pulse cap follows the recent pulses.** (a) `restart_after_gate_event`
    refused the commit when a tick was due within the probe, and a closed
    loop's period start is a tick: no post-edge sample at 0 of 199 rising
    edges (probes/trbdf2_tick_edge_sample.py of add-compiled-control-graph);
    V(sw) ramped across the first post-edge step (ll14 / ll15). → The due
    ticks fire at the edge, with x at t (what they read at the next step's
    start before), then the cascade decides under the post-tick gates and
    the probe is committed: 199 / 199. The same at a source breakpoint.
    (b) The step cap of an opaque switch_fn was twice the narrowest pulse
    of the run (a running minimum): cl_boost_pi's 0.28 ns start-up pulse
    capped every later step (519,783 accepted in 0.3 ms). → Per gate bit,
    the last high and low widths, counted while the bit keeps toggling;
    when one toggle direction is periodic (three toggles a constant period
    apart, 1e-6 relative), a step may run to just before its next
    predicted toggle (margin 2 w + 1e-3 period). That a step then holds no
    whole pulse assumes the gate does not get faster (every pulse bounded
    by a toggle at its predicted time); pulse skipping that resumes, or a
    rising frequency, breaks it (review: a pulse every 3T, then every T).
    So a lifted step calls switch_fn every w/2 inside it (up to 4,096
    calls, no solves): the pulse that comes where none is predicted is
    still seen and located (test: 74 of 78 such pulses without the dense
    samples, 78 of 78 with). A quiet bit keeps the
    run's narrowest pulse as its cap (a cap that lapsed missed 4 of 99
    10 ns pulses after a pause, and every 1 ns one). cl_boost_pi, 0.3 ms:
    28,049 accepted (26,947 in the first 0.1 ms, before the three periods
    prove the rises regular; 580 per 0.1 ms after, against 558 with the
    edges declared: 1,594 in all); 29 / 30 edges in both runs. The
    run-wide minimum is still reported (`gate_pulse_min`) and still drives
    the undersampling warning. → Reverse: the cap from gate_pulse_min.
    Reference cells after the merge of integration batch 11 (the
    reference is trbdf2 at rtol 1e-8): ll14 0.214 -> 0.00106, ll15
    0.00124 -> 0.00123, both still above their 1e-3 tolerance; edge
    timing 4.2e-6 -> 4.7e-11 s and 2e-7 -> 3.4e-12 s. What is left is not
    the sampling: ll14's is the default tolerance's duty error, 4.9e-6
    against the independent closed-loop reference (rtol 1e-8: 7.4e-8),
    which moves each edge 4.9e-11 s on a 24.9 V V(sw) jump; ll15's is one
    current zero 8 ns late at 1.1857e-4 s, because the inrush through the
    Shockley diode leaves I(L) at 27.394 A against 27.328 A converged
    (2.4e-3 at rtol 1e-5, 5.6e-4 at 1e-6): a global-error question of
    the Newton path, not of ticks or caps.

26. **Reviewer leftovers of step 3.** (a) The no-flip branch of the
    chatter-safe cascade reset x_sig to the committed x. When an earlier
    cascade at the same t (a gate edge) had decided the bits on its probe,
    x was solved under the bits before that cascade (the stale reference
    item 21(e)). Nothing flipped, so the state the bits were decided on
    did not change: x_sig is restored to its value before the probes. It
    equals x whenever no earlier cascade ran at t, so the runs of item
    17(b) are unchanged. (b) spike_ok accepted a post-landing signal inside
    its round-off bound whatever voltage it implied across g_off; the noise
    acceptance now also needs that voltage within the circuit's range
    max|x|. (c) The post-landing diode decision after an interpolated
    landing (no solve at dt_land) takes its noise bound on the bracket
    end's step if the dt_land factor is singular, instead of aborting.

27. **An ON diode's noise floor reads v_D, not its common mode** (batch 11
    review, finding 4). The leakage-scale floor of item 18 was
    g_off/g_on (1 + |V_th| + |V_f| + |v_a| + |v_k|): a diode floating at
    10 kV had a floor of 2e-8 V, i.e. a 2e-5 A reverse current taken for
    noise. → g_off/g_on (1 + |V_th| + |V_f| + |v_a - v_k|) plus the
    round-off of forming v_D, 64 eps (|v_a| + |v_k|): 2.8e-10 V at 10 kV
    (C++ test). Measured on the DCM buck floated at 10 kV (default and
    1e-10 tolerances) the worst turn-off current was -7.3e-9 A / -1.8e-9 A
    before the change, a few ulps of the node voltages through g_on, so no
    trace there was wrong yet; the floor was only waiting for a slower
    crossing. The common-mode-free runs are unchanged (golden, baseline).

## TR-BDF2 track 7 (feat/core-p2-trbdf2)

28. **ll15 / ll14: the error control was right; a periodic gate in a
    controlled run now caps the step like a PWM source.** Question: ll15's
    I(L) at 23 T read 27.394 A against 27.328 A converged (2.4e-3 relative
    at rtol 1e-5): does the estimate under-read during the 600 A start-up?
    → No. Measured (`.scratch/t7/ll15_lte.py`): the true local error of
    every accepted step (Radau at rtol 1e-13 from the engine's own state,
    steps inside one gate phase) over rtol·|x| + atol is at most 1.26 on the
    integration steps (2.7 on a 1e-12 s landing step, 2.8e-8 A), median
    0.88 at rtol 1e-7. The error came from one 4 us step per 5 us period
    (duty at its 0.05 floor): ratio ~1 each, all of one sign, 23 of them =
    0.066 A. That is what a per-step tolerance gives (global error ~ N·tol,
    ~ rtol^(2/3) for a second-order method); against the 400-600 A it built
    up on it is 1.1e-4 = 11 rtol, not two orders. Newton (absolute dx 1e-9)
    and the start (a DC operating point, consistent) play no part: the
    error falls as rtol^(2/3) down to 1e-10. The defect: the closed-loop
    gate escaped the ceiling every PWM / pulse / sine source gets (20 steps
    per period, #20); its ceiling was span/1000 = 5 us = one period. → In a
    run with controller ticks, once a gate bit rises three times a constant
    period p apart, the step is capped at p/20 (the default ceiling only;
    floors unchanged). Scoped to runs with ticks after the review: on every
    switch_fn gate it cost the CCM buck 8,803 steps in 400 periods against
    its pinned <= 8 per period, and a monitor-only tick period (the first
    version capped at T_tick/20) is no gate's period. The second review
    found any tick (a monitor's) still capped open-loop gates (1,729 ->
    8,960 steps): a rise now counts only at a tick (learned where the tick
    fires: at a step start, or at a gate-edge landing, whose committed probe
    starts the next step h_probe after the tick), the period must exceed 20
    pulse floors, and the cap does not go below the chatter floor. Monitor
    run 1,706 vs 1,729 without the monitor. Open-loop gates are therefore
    unchanged (owner question: should they get p/20 too?), with one known
    exception (final review): the engine cannot tell a monitor observer
    from a controller, so a monitor ticking at the PWM period or a divisor
    of it sees every rise at a tick and caps an open-loop gate at T/20
    (~2.5x the CCM buck's <= 8 steps per period). Also by design and
    untested: three equally spaced rises at ticks (a controller chattering
    at its tick rate for two periods) set the run-wide cap for the rest
    of the run; a resume relearns it from nothing.
    ll15 I(L) at 23 T minus converged, rtol 1e-4, 1e-5, 1e-6, 1e-7, 1e-8,
    1e-10: before 0.142, 0.066, 0.0155, 3.6e-3, 7.9e-4, 4.7e-5 A; after
    5.3e-3, 3.5e-3, 1.25e-3, 5.9e-4, 4.6e-4, 4.7e-5 A (the first three
    periods, before the rises prove periodic, still take the long steps:
    rtol-dependent; from 1e-7 the cap binds). ll14's duty error per tick
    against the independent closed-loop reference (`closed_loop_reference.py`)
    at the same rtols: before 8.8e-6, 4.9e-6, 1.1e-6, 2.2e-7, 7.4e-8,
    3.5e-8; after 1.2e-6, 4.4e-7, 2.0e-7, 8.3e-8, 5.2e-8, 2.1e-9. The ticks
    sample landed, solved states: the duty error was tolerance error (11x
    smaller now at the default). Harness cells (interp measure; vs the rtol
    1e-8 reference / vs rtol 1e-10): ll15 1.23e-3 / 1.23e-3 -> 2.6e-4 /
    2.9e-4, ll14 1.06e-3 / 1.07e-3 -> 5.5e-4 / 5.6e-4: both agree
    (tolerance 1e-3, untouched). The rtol 1e-8 reference is capped too; the
    vs-1e-10 figures are the honest ones and agree as well. Cost (accepted,
    default tolerances): ll14 13,336 -> 20,673; ll15 39,660 -> 55,541;
    cl_buck_pi 13,367 -> 19,264; cl_buck_aggressive_pi 6,776 -> 7,988;
    cl_boost_pi (30 ms) 19,839 -> 72,154 (3.6x; wall 0.06 -> 0.08-0.14 s,
    one run each on a loaded machine). Errors vs rtol 1e-10: cl_buck_pi
    8.5e-5 -> 1.9e-5, cl_buck_aggressive_pi 8.1e-5 -> 3.7e-5, cl_boost_pi
    6.9e-5 -> 1.5e-6. ll16 (reference suspect) still aborts in Newton (at
    34 us; it ran with the first, tick-period version: an accident of the
    step sequence, cause not found). Rounding fuzz (20 runs, values x (1 +
    1e-15 u)): ll15 I(L)(23 T) spread 2.8e-6 A. → Reverse: `learn_gate_period`
    and its cap at the step start in run_transient_trbdf2.

29. **Track 6 reviewer leftovers (a) and (b).** (a) `be_solve` (the
    post-turn-off backward-Euler record) called `mask_at(t)`, which settles
    the mode and can release an ideal diode, inside each of its two solves.
    → On that path the record decides the mode once (`m_rec`) and both BE
    solves and the switch-state row read it; the plain record keeps its one
    `mask_at(t)` for the row, after its early returns, as before. Results
    of the golden runs are identical (vsi_trbdf2: +2 event-cache
    refactors, 5443 -> 5445, same samples and states). (b) The flat exception of `_diode_turn_offs` (a long
    step after trbdf2's post-event record with equal ends counts as
    resolved): restricted to forced turn-offs it failed 8 tests, all
    natural turn-offs on trbdf2 traces (4 boost recovery-energy cells,
    the V_th = 0 chatter case, 3 half-wave RL `auto` cells). Equal ends
    prove nothing on a fixed step, which can alias a ring (the 2 us L-Cs
    ring at T/20). → The exception holds for a forced turn-off or a trbdf2
    trace (`engine_used == 'trbdf2'`); a natural turn-off on a fixed-step
    trace is unresolved. Not exact on trbdf2 either (review): the step
    after a turn-off record on a linear circuit is the L-stable SDIRK step
    with a filtered estimate, which damps a ring much faster than the step
    instead of reporting it; kept as a commented shortcut (upgrade: compare
    the step with the post-turn-off mode's ring period). → Reverse:
    `controlled=` in `_diode_turn_offs`.

30. **Learning a periodic opaque gate: the step cap is 64 w, sampled every
    w/2.** Question: cl_boost_pi behind an opaque lambda took 26,944 of its
    28,049 steps in the first 0.1 ms. Measured per period: 37, 17,922,
    8,568, then 56-62: the PI starts from duty 0, the first pulses are
    0.28 ns and 0.585 ns wide, and the cap 2 w held until the third rise
    proved the gate periodic (lifting after two rises would trust one
    period, which a gate that pauses breaks). The cap 2 w with 4 gate
    samples per step and a cap of K w with samples w/2 apart see the same
    pulses (a pulse >= w spans a sample in both); only the number of
    solves differs. → Cap = 64 w (kCapPulses) with `ceil(2 h / w)` samples
    (<= 4,096), the dense sampling a lifted step already had. Result
    (0.3 ms): accepted 28,049 -> 2,357 (first 0.1 ms 26,944 -> 1,295;
    periods 1-2 26,490 -> 866), solves 56,681 -> 5,296, steady state 580
    -> 558 per 0.1 ms (558 with declared edges), 29 rises / 30 falls in
    both. Track 6's gate tests (pause, speed-up, 1 ns pulse) and the DCM
    buck (4,212 accepted) are unchanged. Rounding fuzz (20 runs, R and L
    x (1 + 1e-15 u)): 2,357 accepted in every run, v_end spread 4.6e-9 V.
    → Reverse: kCapPulses = 2.

31. **Track 6 reviewer leftovers (c) and (d).** (c) The pulse-cap test's
    1 ns start-up pulse was seen only because the start-up steps were short
    there. → It now rises on a single-shot pulse-source breakpoint (a step
    always ends there; its rise is a step start, its fall located); passes
    with `dt_init` 1e-12 .. 2e-8. Its undersampling warning depended on the
    start-up steps too and is no longer asserted. (d) The learned probe
    floor: a capacitor held only by OFF diodes (1e-9 S against 2C/h) has an
    exactly zero pivot at a femtosecond probe (A + g rounds to A), so the
    run learns a floor (1e-11 s beside a DCM buck). With the floor in force
    a secant landing raised `dt_land` to it but stored the state at t_lin
    (a time/state mismatch of up to the floor). → The state is taken along
    the bracket at the stored time; `n_interp_floor_landings` counts the
    landings the floor moved. Reachable? Scanned (island C 1e-6 .. 1e-4 F,
    g_off 1e-9 / 1e-10, two loads): the one floor that runs (1e-11 s) moves
    no landing (0); every larger floor aborts in a step solve first (below).
    So the branch is unexercised; the test pins what is reachable: floor
    > 0, the DCM buck with and without the decoupled island gives 100
    turn-offs each, landing instants within 5.0e-10 s (the localisation
    resolution max(h_min, 1e-4 h)), v(out) within 1e-4 VIN. FOUND, not
    fixed: the same circuit at rtol 1e-10 aborts ("refactorize failed
    (numerically singular)", dt = 5.9e-14 s): only the probes climb the
    floor ladder, a step or landing solve that small does not; with
    C = 1 mF, g_off = 1e-12 the probe ladder itself reaches its cap
    (span_ref·1e-6) and aborts at the default tolerance.

32. **Track 8 speed: where trbdf2 time goes, and what moved.** Measured
    with `openspec/changes/update-trbdf2-factor-reuse/probes/trbdf2_speed.py`
    (work-precision against pwl / pwl+split, independent truths; never a
    timing assertion). Profiles (macOS `sample`): buck / boost spend 99 % of
    engine time in Python `switch_fn` (88.7 calls per period against pwl's
    22); the bridge spent 24 % assembling matrices for the round-off noise
    bounds and 9 % rebuilding the sine b vector; Shockley is 81 % Newton
    (one factorization per iteration). Changes:
    (a) gate-edge bisection first probes the predicted next toggle
    (periodic history, ± 4 h_min); bit-identical under the bisection's
    one-change assumption. (b) noise bounds read the cache's resident
    event matrix (`PwlStateSpaceCache::resident_event_matrix`, a const
    accessor), else assemble via `SegmentAssembler`; the Newton carrier
    uses `SegmentAssembler` too; sine sources are written into their rows
    only. Bit-identical (16 trbdf2 runs + pwl/dsed hashes). (c) once a
    pulse width w is known a step takes `ceil(2h/w)` gate samples, min 1
    (was 4): the floor of 4 is for gates not yet seen. This moves bits on
    gated circuits only: final states within 4e-10 .. 1.4e-8 relative,
    grids by <= 3.9e-10 s (1.7e-8 s on buck_ccm rtol 1e-8), counts equal
    except vsi12 rtol 1e-7 accepted 1429 -> 1430, rejected 89 -> 91, and
    factorizations (the dt sequence shifts): buck CCM 1576 -> 1691, boost
    1924 -> 2036 at default rtol. Result, per period at default rtol:
    switch_fn calls buck CCM 88.7 -> 38.6, DCM 154.7 -> 74.3, boost 92.5 ->
    40.3, VSI12 326.6 -> 260.9; accuracy unchanged to 3 digits. Factor reuse
    (hits / (hits + builds + refactors)): buck 0.60, DCM 0.57, boost 0.59,
    VSI12 0.68, bridge 0.79 (0.62 .. 0.88 over rtol 1e-7 .. 1e-3).
    Not done: hysteresis on h (moves every number for a small gain),
    modified Newton (algorithm change), skipping samples on the declared-
    edge path (those helpers are native: 0 Python calls already).
    Committed edge probes: each edge already has one probe whose solve the
    cascade reuses; committing it costs 0 solves and 1 sample.

33. **Track 8 aborts (a), (b): the conditioning floor.** (a) A capacitor
    between two OFF diodes (1 µF, g_off 1e-9) beside a buck at rtol 1e-10 /
    atol 1e-13: the controller chased the L·g_off mode (τ ~ 1e-13 s) at t = 0
    until the stage-1 factor was singular (2C/h against g_off below eps)
    and aborted. → A singular stage-1 factor on a controller-chosen step
    learns `h_cond = 4 h` (a reject, counted `n_conditioning_rejects`,
    floor in `h_conditioning_floor`); h never goes below it again. A
    singular LANDING or a step that cannot grow (4h > ceiling) raises a
    named SimulationAborted ("give it a DC path (a resistor) or raise
    g_off"); a singular final sliver (<= 64 h_min before t_end, an edge
    landed there) ends the run as the loop does within h_min. Result
    (100 periods): runs, 27,095 accepted, floor 4.0e-13 s, ~4 steps per
    period at it (diode turn-off), against 33,574 accepted without the
    island; v(out) within 5.4e-5 V of the island-free run. (b) C = 1 mF,
    g_off 1e-12: was a bare RuntimeError from the probe ladder cap; now a
    typed SimulationAborted naming node y. The initial settle's singular
    error is typed the same way. Bit-identical on the 16 hash runs.

## Ideal switch 4 (feat/core-a-ideal-switch, 2026-11-18)

(Numbered 24-29 on the branch; renumbered 34-39 at integration batch 13
behind TR-BDF2 tracks 6-8, which took 24-33.)

34. **Task 6.1: the LCP decides ideal diodes from their crossing signals
    and replaces the structural loop release under `'lcp'`.** Question:
    how does an ideal diode (R_on = 0) enter the port LCP, whose hybrid
    coordinates put an ON port's row at 1/R_on? → Option taken: an ideal
    port is always posed in OFF coordinates (`ModeSelector::coords_of_`:
    z = i_s, ŵ = w = V_f − v), whatever its previous mode, and the site's
    network is solved with it cut out (`PwlModePorts::ideal(j)`: the
    site's mask has it OFF). The LCP then reads exactly the two crossing
    signals of the element — the current it would carry and the gap it
    would block. A port shorted by a loop of sources and closed ideal
    elements has Z_jj = 0: OFF when the loop reverse-biases it (q_j > 0:
    DECISIONS #12's release, found by the LCP, `ideal_loop_releases`
    stays 0), no mode when it forward-biases it (refused as
    `ideal_voltage_loop`, the settle's name). A branch-form diode with
    R_on > 0 is now a port of its own R_on (was 0), kept in its mode;
    conductance ports (dsed included) are unchanged. A shorted ideal port
    whose gap is zero within tol_w (V_f = 0 across a closed ideal switch,
    every inverter leg) is held OFF before Lemke: the sign of the loop's
    round-off residual no longer decides it (a negative ulp was a ray;
    review finding). "Shorted" is |Z_jj|·iscale ≤ tol_w (scaled: an
    unscaled 1e-12·max|H| let one g_off port call a bulk-capacitor
    rectifier shorted). The default settle, the static path and the DC
    seed got a floor of the same kind
    (`DiodeEventState::update_from_state_floored`): an OFF ideal diode
    turns ON only past 1e-12·max(1, ‖x‖∞) (a positive ulp turned it ON
    and the leg was refused as `ideal_voltage_loop`); the half-bridge leg
    of `test_ideal_loop_release.py` runs under both selections, second
    order against the RL square-wave response (1.57e-5 A at T/100). Not
    shown by a test: that the leg's residual is nonzero on a given
    platform (the C++ case injects ±1e-13 into the selector; the Python
    leg no longer claims it). Held and released short ports are counted
    (`mode_diagnostics` `shorted_held` / `shorted_released`, #43). The
    judge reads the law voltage (`V_f + i_s` for an ON branch-form diode,
    so an ON ideal diode is judged on i_s; conductance entries: same
    bits). The default guard stays off on branch-form circuits (it would
    change the numbers of a run that asked for nothing); `'shadow'` and
    `'lcp'` run on them. Every R_on > 0 port, dsed included, is unchanged.
    → Evidence (`python/tests/test_ideal_loop_release.py`, pwl, restart
    + split, default and `'lcp'` the same switch states and waveforms
    within 1e-9 relative): a capacitor clamp released when its force i_s
    changes sign (sine current into C ‖ R ‖ ideal diode; 3.30e-4 →
    8.26e-5 → 2.07e-5 V at T/500, T/1000, T/2000 against the closed
    form); an inductor cut-set released when its force w changes sign
    (half-wave RL rectifier, 5.34e-6 → 1.34e-6 → 3.35e-7 A, extinction
    angle by root-finding); the CCM RL buck whose every turn-on closes
    source + switch + ON diode (6.64e-9 → 1.67e-9 → 4.17e-10 A; the
    settle releases 19 times in the measured run, the test asserts > 0;
    the LCP none). Oracles unchanged under
    `'lcp'`: ideal DCM buck −2.660e-6 / −6.591e-7 / −1.709e-7 /
    −4.354e-8 V at N = 50…400, order 1.972, no record. Bridge against
    the mpmath truth (311.343881428885841697 V, pwl + restart + split,
    dt = 1 µs, measured by a scratch probe, not a committed test):
    −3.733e-6 V for conductance and branch (R_on = 1e-3) forms, default
    and `'lcp'` alike, all four OFF after the D1/D4 tie.
    → Reverse: drop `coords_of_` (ideal ports refused again) and restore
    the `branch_form_diode` refusal in `run_transient`.

35. **Task 6.4 (last clause): the impulsive energy is a loss category
    booked to a switch.** Question: to which device is a re-initialisation
    dW booked, and where is it read? → Option taken: every `ReinitRecord`
    carries `cause` (`pwl/reinit.hpp`, shared by pwl and trbdf2): the
    gated element of the dependent structure whose bit changed on the
    step, else any gated element that changed (a gate that forced a diode
    into the mode), else the structure's first element. Python reads it in
    `pulsim.losses.impulse_losses(builder, result, t_from, t_to)` and
    `device_loss_summary` adds `E_impulse_total`, `n_impulses`,
    `P_impulse_avg` to the entry of that switch or diode — only when the
    run has records, so every other run keeps its keys. A record counts in
    the window its step starts in (`t_from <= rec.t < t_to`). dsed records
    (dicts) without `cause` fall back to the switch whose stored bit
    changed at `rec.sample`. `thermal/device_losses.hpp` is untouched; the
    reading rule there takes `E_impulse_total` from the summary. →
    Evidence (`python/tests/test_impulse_losses.py`): the capacitor loop
    books 24 µJ to `S` within 1e-9 relative on pwl and trbdf2, and
    impulse + conduction equals the stored-energy drop within 1e-12 (measured; the test bound is 1e-10 since batch 13, a platform margin); the
    cut-set (10 V, 1 Ω, 1 mH) closes source = resistor + switch + impulse
    to −2.57e-5 at τ/20 and −6.48e-6 at τ/40 on pwl (second order, taken
    around the pulse step: across it the sample quadrature is first
    order), −3.2e-7 on trbdf2. The pulse step itself is partitioned
    exactly (#42): dW at its start, conduction at its end power. The cause is searched
    among the structure's own elements (a gate first, then a diode),
    never a switch toggling elsewhere on the step (review finding).
    → Reverse: drop the field and the keys.

36. **Shared island correction (`events/islands.hpp`).** Question: pwl and
    dsed each carried a floating-island KCL correction; which is shared?
    → Option taken: `find_islands(graph, pool, mask, weak_g)` and
    `IslandCorrection` (joint LU when there are 2+ islands and the
    estimate is regular, else sequential; σ = g·s − Σ_S f, optional
    `base` term in dsed's expression order) live in one header, written
    for dsed to share (dsed still runs its own `port_islands_of_`); pwl's
    `PwlModePorts` uses it (its numbers bit-identical: survey and
    `[pwl_ports]`). dsed (`dsed/*`) is not edited here: its switch to the
    header is the dsed owner's (weak_g 1e-6 there, 1e-3 on pwl, as today).

37. **Engine-neutral site driver for trbdf2 (complementarity 4.2).**
    `pwl::select_site(selector, ports, cache, diodes, mask_of, prev_on,
    x0, dt, h_site, b_extra, Z, u, xj, coords)` in `pwl/mode_ports.hpp`
    is the whole decision of one site: run_transient now calls it;
    trbdf2's zero-time cascades call it with their own probe's (mask, dt,
    b_extra) since TR-BDF2 track 9 (#47).
    `trbdf2_transient.hpp` is not edited here (its owner's branch has
    commits on it after this branch's base). The shared tests skip trbdf2
    while it refuses `mode_selection` by name and run once the hook lands
    (`test_lcp_agrees_with_the_default_settle_on_every_engine`); the cost
    gate (`probes/measurement_gate.py`) runs over pwl and trbdf2.

38. **Nits.** (a) A branch-form diode flip forced by a gate edge at the
    step start is decided in the restart's first stage; it was stamped at
    the step end (one dt late). It is now stamped at t_prev when the
    step's gate bits changed at its start and the flip is already in the
    first stage's bits of the attempt (reset per step and per halving retry)
    (test: the RL buck's diode turn-ons at the gate-off edges within
    1e-3·dt, with and without the split). Conductance diodes keep their
    interpolated stamp (defaults unchanged). (b) The default guard's own
    mask cycles and settle rounds now reach `mode_guard.lcp.mask_cycles`
    / `settle_rounds_total` (were always 0; no test reaches a guard mask
    cycle without a hook, so this is not tested).

39. **Default-flip evidence (not the flip).** `benchmarks/tools/
    ideal_switch_flip_evidence.py` writes `benchmarks/IDEAL_SWITCH_FLIP_
    EVIDENCE.md`: 109 reference circuits × 5 configurations × {default,
    branch, lcp, branch+lcp}, graded the same way in both directions
    (outcome rank, else err_rms beyond 1 %). Branch form here is finite
    R_on = 1/g_on (no R_on = 0 port: the ideal cases are the unit tests):
    same outcome on all 109 on
    pwl / pwl+restart / pwl+split; trbdf2 2 better, 106 same, 1 new error
    (`ll13_active_clamp_forward`, Newton fails at t = 0 with h at h_min:
    trbdf2-side); dsed refuses the branch form by name (54 newly refused,
    task 8). `'lcp'` (36 circuits with a PWL diode): same outcome on the
    34 it runs on pwl; 2 refused by design (a Newton device: the port model
    is linear); trbdf2 refused until hook 4.2; dsed 5 errors
    (`DiodeModeInconsistentError` on transformer / coupled-inductor
    circuits — dsed builds its ports with R_on = 1/g_on > 0, which this
    change does not touch, so dsed-side). Cost: branch / conductance
    median-of-7 ns/step 0.85 (inverter) / 1.46 (buck, loaded machine;
    1.02 earlier) on pwl, 1.006 / 1.027 on trbdf2; `'lcp'` costs 4.4–5.1×
    the default in median wall time on pwl (`branch+lcp` 5.0–6.9×; one
    run per cell, cells where both ran): two site solves per step, the
    cost item before `'lcp'` can be a default.

## Ideal switch 5 (feat/core-a-ideal-switch, 2026-11-18)

(Ideal switch 5 and 6 were numbered 30-34 and 39-41 on the branch;
renumbered 40-47 when the branch took integration batch 13, which numbers
TR-BDF2 tracks 6-8 24-33 and ideal switch 4 34-39. Ideal switch 6-7, 45-52 on the branch, are 51-58
since integration batch 14b, behind TR-BDF2 tracks 8 (part 2) to 10, 45-50.)

40. **`'lcp'` poses the LCP only where its answer can differ from a known
    one.** Question: `'lcp'` cost 4.4–5.6× the default on pwl (one LCP and
    two solves per site); which sites need Lemke? → Option taken
    (`run_transient` `mode_lcp_site`, `PwlModePorts`): (a) the start mode
    is solved first (the step's own factor, no second solve); when every
    diode's crossing signal on that solve (ON: its current; OFF: the gap to
    V_on), after the floating islands' KCL, is clear of zero by 1e-8 of the
    circuit scale (10× the selector's tie tolerance, with the selector's own
    σ·C_max/h term), the start mode is a strictly complementary solution of
    a passive LCP and the step is that solve (`quiet_sites`; Lemke returns
    it with no pivot, any circuit; with an ideal diode ON, posed open so
    Lemke pivots, only on a passive circuit). (b) Else the
    LCP's last answer from the same start mask (gates + diode bits; at most
    256 kept) is solved and kept when it is clear of the band the same way
    (`cached_sites`; passive circuits only — a unique solution — and not
    with ideal ports in the circuit, nor with a
    hysteresis port, V_th > V_f, whose turn-on reads V_th on the START
    solve: the cache broke `test_lcp_banded_dcm_buck_equals_the_default`
    by 1.1e-2 before this exclusion). (c) Else Lemke
    runs on the start solve's port voltages (u is not re-solved), and when
    it keeps the start mode the start solve is the step. Port matrices and
    island corrections are cached per (mask, dt) (`port_matrices`), the
    branch part of the circuit scale once per run. `pwl::select_site` got an
    additive trailing `x_site` argument (signature otherwise unchanged).
    → Evidence: a temporary check that ran the full LCP at every (a)/(b)
    site and threw on a different answer found 0 mismatches over
    3,348,409 sites (3,115,780 quiet, 102,760 cached; 34 circuits × pwl /
    restart / split × conductance / branch R_on = 1/g_on / ideal R_on = 0)
    and the full pytest (4587 passed with the check on). `'lcp'` outputs
    are byte-identical to the pre-change `'lcp'` on all 102 cells (times,
    states, switch states). Cost (`probes/lcp_cost_gate.py`, median of 7
    interleaved runs, wall of `simulate()` only): median ratio to the
    default 5.64 / 4.67 / 4.93 → 1.058 / 1.087 / 1.088 on pwl / restart /
    split (load average 12–15: a shared machine). Above 1.2: cells whose
    diodes sit inside the selector's own tie band for long stretches
    (npc_three_level 1519 of 3000 sites quiet: an ON diode carrying ~1e-7
    of the current scale, below σ·C_max/h; boost_pfc 3176 LCP sites), where
    the LCP is the decision, plus noise of the loaded machine on sub-ms
    runs. → Reverse: drop (a)/(b) (Lemke at every site).

41. **Smallest branch-form R_on.** Question: `R_on == 0` is compared
    exactly; what does 1e-300 do? → Option taken: the builder refuses
    0 < R_on < 1e-9 Ω by name (`CircuitBuilder::kBranchRonMin`,
    `ValueError` naming the device and field): below it the port's ON row
    (1/R_on) is past the round-off resolution of the network. R_on = 0 is
    the ideal switch, 1e-9 Ω and up a resistor. → Evidence
    (`test_ideal_loop_release.py`): 1e-300 and 1e-12 refused; 1e-6 runs as
    a resistor to 1e-12 relative. → Reverse: drop the bound.

42. **The pulse step is partitioned exactly.** Question: a
    re-initialisation's dW and the conduction loss both touched the pulse
    step (sample−1, sample]; conduction integrated the step's linear
    interpolation from the pre-jump value, an O(h) excess. → Option taken:
    `step_start_states` (`_result_views.py`) takes the right limit at the
    start of a pulse step: the row before the record's sample is replaced
    by the sample's own state and mask, so the step conducts its end power
    only and dW is the jump. dsed records (dicts) are untouched; a record
    whose stored interval is not the pulse step alone (store_every > 1:
    the interval's earlier steps conducted from the pre-jump state) moves
    nothing. Limit: under the diode split the pulse step's first sub-step
    ran in the old mode, so "end power over the whole step" is exact only
    without the split (review finding). →
    Evidence (`test_impulse_losses.py`): on the capacitor loop at
    h = 1e-8 … 1e-5, E_impulse + E_total(S) equals the stored-energy drop
    to 1e-12 relative; on the cut-set, R's E_total over the pulse step is
    its end power × h to 1e-12. → Reverse: drop `_reinit_step_starts`.

43. **Reviewer leftovers of slice 4.** (a) Every pwl `ideal_voltage_loop`
    message names the loop element by element (trbdf2's is the trbdf2
    owner's) in loop order
    (`ModeStructure::loop_texts`, "D3 -> D2 -> D1 -> V1"); under `'lcp'` a
    loop through several ideal ports (none shorted alone: the LCP ends on
    a secondary ray; only on that status) is found by closing every ideal port the posed network
    does not reverse-bias, and refused by the same name (was
    `consistent_mode`). (b) `shorted_held` / `shorted_released` count the
    short ports held OFF before Lemke and released by it. (c) The leg test
    asserts the hold is reached (`shorted_held > 0`, none released) and no
    longer claims a platform residual. (d) Bridge truth on pwl
    (`test_bridge_ground_truth.py`): restart + split, dt = 1 µs, both forms
    × default / `'lcp'`: −3.733e-6 V, and the 11 exact commutations with
    their change sets, each within 1.5 dt (the D1/D4 turn-on tie of event 6
    may land on two adjacent steps under the default, one breach logged).


44. **Ideal-twin flip evidence.** Question: what does the R_on = 0,
    V_f = 0 twin of every reference circuit do, graded against a reference
    regenerated for that circuit? → Option taken:
    `ideal_switch_flip_evidence.py` variants `ideal` / `ideal+lcp`
    (`ideal_form()`: every switch and diode branch form, R_on = 0, V_f = 0,
    the netlist's g_off and V_th kept), graded against
    `differential_runner.reference` run under the same substitution
    (`not comparable` with the reason when it has none), refusals counted
    by `UnsupportedError.feature`; section "The ideal switch" of
    `benchmarks/IDEAL_SWITCH_FLIP_EVIDENCE.md`. → Evidence (109 circuits;
    better / same / worse / refused / error / not comparable): pwl
    9/70/16/8/2/4, restart 9/70/22/2/2/4, split 3/79/19/2/2/4, trbdf2
    9/84/8/3/4/1; dsed refuses the branch form (task 8). Structural
    refusals by name: `ideal_voltage_loop` 2 per pwl configuration and 3 on
    trbdf2 (three-phase diode rectifier and boost PFC: two ideal diodes of
    a stiff-source bridge both ON at a commutation close source-to-source;
    full-bridge DC on trbdf2), `dependent_states` 6 on plain pwl only (a
    capacitor through an ideal diode at t = 0: plain pwl has no
    re-initialisation; restart runs them), `floating_node` and `impulse` 0.
    Errors: no DC operating point for the ideal twins of
    `ll15_boost_closed_loop` and `ll10_full_bridge_inverter_lc` (a source
    across an inductor and closed ideal switches at DC: the DC solve
    returns 1e13 A and refuses with a RuntimeError, not by feature name).
    `worse` is mostly err_rms beyond 1 % against two different references
    with the same outcome; outcome drops: `boost_switching_complex` on
    restart / split (agree → disagree, 0.021) and `ll07_boost_vcswitch`
    on trbdf2 (0.0068) — not traced here. No cell was traced to a
    branch-form defect, so nothing was fixed under this item. Cost: median
    wall ratio ideal / default 1.05–1.11 on pwl, 1.05 on trbdf2;
    ideal+lcp 1.40–1.66 (loaded machine, one run per cell).
    Migration audit for 9.1–9.3: `MIGRATION_AUDIT.md` (no default flipped).

## TR-BDF2 track 8, part 2 (feat/core-p2-trbdf2, renumbered #34-#35 -> #45-#46 at batch 14a)

45. **Track 8 reviewer findings (items 1-2) and the batch-12 merge.**
    (1) A singular final sliver on an SDIRK step left the history with
    zeroed derivative slots (the snapshot a resume reads). → It restores
    `hist_snap` before `break`. (2) Tests: the sliver may be 0 on another
    platform (`<=`); the singular node may be x or y (pivot order); call
    bounds widened to >= 30 % margin (CCM < 52, DCM < 100). (4) The
    conditioning floor was run-wide; it belongs to the mode with the
    island. → Keyed by the step-start mode (`sw_now` overlaid with the
    diode bits), looked up at each step start. On the abort-(a) circuit:
    unchanged (the island's mode is the run's). (5) The post-event
    record and its BE solves built `m_rec` with `mask_at` (combine,
    which applies gates); now the pure overlay plus `settle_mode`, as the
    integration side's record. Identical without gated devices. (6, 7)
    Left, documented: the bisection's predicted probes and `ceil(2h/w)`
    assume a pure `switch_fn` (the engine already calls it at arbitrary
    instants); a pulse that shrinks by more than 2x between periods can
    be missed, counted in `n_gate_undersampled`. (8) The bit-identity of
    DECISIONS #32 is measured on macOS/clang only. (9) Factor hits also
    count the noise-bound and probe solves, so the reuse ratios of #32
    are of all `solve_at` traffic, not of step solves only. Merge of
    integration batch 12 (7ff35556): the event queue's EndOfRun bounds
    the step, `StepCtx` replaces the stage fields, ll16 (coupled, G31)
    now agrees on trbdf2 (0.000363): its freeze is dropped (item 2c).

46. **Shipped examples on trbdf2 (coordinator items).** (a) `flyback`
    (doc gates, every rtol 1e-3 .. 1e-9): the switch node has no
    capacitance, so with Q1, its body diode and D_cl all OFF the
    leakage drives it through g_off alone (tau = L_lk g ~ 3e-14 s). After
    a D_cl turn-off the restart is dropped when the post-event BE pair
    disagrees (i_p is round-off at 1e-12 s steps: 1.5e-8 vs 3.2e-8 A
    against atol 1e-8; at 1.6e-11 s the output capacitor's real drift,
    2e5 V/s, exceeds the pair tolerance), or the turn-off is committed by
    the chatter guard, which starts no restart; raw TR-BDF2 then reads the
    mode as error at any h and sat at 5e-14 s for 10 M steps. Tried, not
    kept: a 4x/16x BE ladder and a restart on the chatter path (each
    moved the grind one period later). → A grind is refused early, by
    name: 200,000 accepted steps advancing < 1e-4 of the span raise
    SimulationAborted ("the controller is grinding"), and the Python layer
    names the inductor-only nodes (sw, sec_anode) with the remedy (a node
    capacitance, or engine='pwl'). Refused in 1-2 s (was 10 M steps).
    With 100 pF on sw the example completes (1.77 M steps, a real 5 MHz
    Coss-leakage ring). (b) `phase_shift_full_bridge` (phi = pi/2, 100 ns
    dead time): completed on this tree but slowly: 21,468 chatter breaks,
    each pinning h at h_chatter = 2e-12 s for 1000 forced accepts (3.65 M
    steps, 3.37 M forced). → Inside that window (where h_lo already
    says the raw estimate reads the L*g_off mode at any h) the estimate is
    Hosea-Shampine filtered: 147 k steps, 16 k forced; mean V_out
    1.0-1.2 ms 22.816 V (truth 22.851), 1.8-2.0 ms 23.979 V (truth
    24.066; rtol 1e-6 / 1e-7: 23.798 / 23.969, not converged in rtol:
    open). It moves only runs with chatter breaks: bridge rejects 88 -> 76
    at rtol 1e-5 with the error unchanged (7.079e-6); buck CCM rtol 1e-3
    errors equal to 4 digits; the 1 mH line bridge of test_trbdf2_error_control
    1242 -> 1199 accepted (10 diode events, 5 chatter breaks); the reference
    flyback_converter cell 2.72e-06 -> 2.7e-06. (c) `three_phase_diode_rectifier`: the
    default route is pwl at the YAML's dt = 2e-5. Over 0.4-0.8 s against
    trbdf2 rtol 1e-10: V_dc rel 1.5e-5 and the common mode 4.95e-4 (7.6
    mV) are right; the LINE CURRENTS are wrong, 9.7-12.6 % RMS (peak 20.3
    A against 13.66 A): first order on the charging pulses, 0.7-0.9 % at
    dt = 2e-6. Not the gauge.

## TR-BDF2 track 9 (feat/core-p2-trbdf2)

(Numbered 36 on feat/core-p2-trbdf2 before the batch-13 merge, 42-45 on
the branch; renumbered 47-50 at integration batch 14b.)

47. **Mode selection on trbdf2 (complementarity 4.2 / 6.3 / 4b.3).**
    Sites: trbdf2 decides diode modes only at its five zero-time
    cascades (initial settle, gate edge at a step boundary, diode event,
    landing, gate-edge landing). After each, `mode_site` calls
    `pwl::select_site` on the cascade's LAST probe: mask = the cascade's
    gates with the start bits (bits0, the mode before the event), dt =
    `last_probe_dt`, b_extra = that probe's `b_stage` (mode-independent);
    h_site = the controller's h (the initial settle: h_init or h_max/100;
    the next site is a step away; the probe's femtoseconds would put every
    ON current inside the tie band). Every site counts under
    `sites['restart']`, disagreements carry `site = 'event'`.
    'shadow': posed at every site, nothing it computes is used; the
    masks are built from the site's own mask, no `switch_fn` call.
    'lcp': a settled cascade whose crossing signals on its own probe are
    clear of zero by 1e-8 of the circuit scale (pwl's quiet test, islands
    corrected) is a nondegenerate solution of the site's LCP and kept;
    else (round cap, a tie, a breach) the LCP's mode is applied and
    probed (x_sig from that probe); a mode its own probe violates is
    counted `inconsistent` and not reported settled (a gate-edge restart
    re-probes instead of committing it). A candidate singular at the probe
    step leaves the settle's answer, counted in `errors`. The settle's
    rounds still run first: 'lcp' on trbdf2 is "settle, then LCP where it
    can differ" (`settle_rounds_total` is not counted on trbdf2, 0). Not
    sites: a landing whose decision held every bit, and the diode-event
    path after the chatter guard is exhausted (no cascade runs there). No answer cache (pwl's active-set
    cache): trbdf2 sites are commutations only; cost measured without it.
    Refused by name as on pwl: no PWL diode, a Newton device,
    max_event_iterations = 0, a gated diode. The default guard stays off
    on trbdf2 (it would move default numbers). `update_from_state_floored`
    is not used: the cascades' decisions are unchanged (bits by
    `decide_probe`'s noise bound), and the LCP decides the rest.
    Results. 'shadow' bit-identical: golden (all cases), 16 hash runs, 68
    reference runs (34 diode circuits x conductance/branch), besides 4 runs
    (2 circuits x 2 forms) refused by name for a Newton device. Bridge truth (311.343881 V, 30-40 ms
    clipped): rtol 2e-5 default -2.4683e-3 / 'lcp' -2.4736e-3 V
    (conductance), -2.4713e-3 / -2.4715e-3 (branch); rtol 1e-7
    -1.9111e-4 / -1.9110e-4, -1.9106e-4 / -1.9104e-4: integration error
    either way; default and 'lcp' within 5.3e-6 V (rtol 2e-5) and 2e-8 V
    (rtol 1e-7). Events: the default commits D3+ at
    10.0458 ms (truth 10.0058: one 40 us ceiling step late); 'lcp'
    (conductance) at 10.0063 / 10.0059 ms (the shadow records the
    default's mode there as inconsistent, violation 3.6e-3 V). Branch
    form under 'lcp': exactly the truth's 11 commutations in order
    (default 13-14 with a D3/D4 chatter at 19.994 ms); conductance 'lcp'
    keeps that chatter (a leakage-scale tie). Strict cells: all 34 diode
    circuits agree in outcome under 'lcp' (as by default); 11 change
    numerically (largest: boost_pfc_open_loop 1.72e-7 -> 1.84e-7, all
    within 7 %). Left (review): `decide_probe`'s failed retake restores
    `last_probe_dt` but not `b_stage` (reachable only with a Newton
    device, which 'lcp' refuses). Cost
    (median of 7 interleaved in-process runs, load 12-15): median ratio
    1.075, max 1.80 (diode_rectifier, 388 sites), 7 of 34 above 1.2.
    → Reverse: drop `mode_site` calls and the TrBdf2Options field.

## TR-BDF2 track 10 (feat/core-p2-trbdf2)

48. **PSFB zero-time current jumps: diagnosed, not fixed.** Question:
    why does the phase-shift full bridge example's 1.8-2.0 ms mean not
    converge in rtol (23.92-24.00 V over rtol 1e-4..1e-8; truth 24.066 V,
    dsed dt 1e-9 / pwl+lcp / pwl dt 5e-9 within 1.5e-3 V)? Measured on
    this tree (`.scratch` probes, debug print in the gate-edge cascade):
    at a freewheel edge (LS_B off, HS_A on) the rectifier pair D2/D3 is
    a tie: probed ON they carry -4.8e-8 A (h·di/dt < 0, OFF is right);
    probed OFF, a 1.8e-15 s probe sits inside the L·g_off transient of
    the series winding / L_out loop and reads them +9.7e3 V forward. The
    cascade alternates to its 16-round cap and the step runs unsettled;
    the committed edge probe holds +-1e4 V on the primary and the next
    femtosecond TR-BDF2 steps ring at up to 2e5 V; a diode event on a
    ring turns D2/D3 ON (the 1.2 A zero-time jumps). Tried, not kept,
    all together: (a) gate-edge probes, commit and slot refresh by
    backward Euler (no pre-edge derivative term), (b) a cycle of bit
    sets lengthens the probe x10 up to min(span·1e-6, h/100), (c) one
    SDIRK step with the filtered estimate after every edge on a linear
    circuit. Chatter breaks fell 16-17k -> 2-8k and diode events 3-5x,
    but the mean still does not converge (rtol 1e-4..1e-8: 24.004,
    -, 23.997, 23.971, 24.025 V; jumps 468 / - / 1964 / 2867 / 6722 vs
    2054 / 2171 / 3464 / 3617 / 8026): after the edge the OFF mode's
    D2 voltage still rings across zero in 1e-13..1e-12 s steps while its
    slow value is -2 mV (2e-5 of the bus), so every ring is a crossing.
    The attempt moved every trbdf2 cell with gate edges and diodes, so
    it was reverted; the patch is kept in the worktree's .scratch
    (`t10/trbdf2_item1_attempt.hpp`). Next: decide crossings of a diode
    whose OFF voltage is algebraic noise on the slow manifold (a probe
    past the L·g_off mode, as in (b), at every diode event, not only at
    edges), and find why the post-edge ring grows on an L-stable step.
    The 'lcp' failure ("no conduction state" at 3.24e-5 s, rtol 1e-5;
    1.24e-5 s at rtol 1e-7) is at the same kind of site; unchanged.

49. **Newton from the run's start state.** Question: a Newton circuit
    from a zero start (48 V + 1 µF + closed switch + Shockley diode;
    `ll13_active_clamp_forward` in branch form) aborted at t = 0 with h
    at h_min: the solve converged in dx (7e-16 V), but its residual is
    the round-off of the 2C/h·v terms (4.8e-6 A), and the round-off
    acceptance scales each row by its magnitudes AT THE START STATE,
    which for x = 0 has none of those terms. Option taken: until the
    first accepted step, a failed Newton solve is retried once from the
    step's linear solve (`cache.solve_at` on the same mask, dt and
    b_extra: the nonlinear laws left out). Its terms are the residual's.
    The linear start can still be far from the answer (the diode law at
    its 48 V scales row b to ~1e9 A), so a round-off acceptance from it
    is re-measured by one more solve from the converged state, which
    must converge or round-off-accept at that state's scale. Scope: any
    Newton failure before the first committed step (accepted step or
    diode-event landing) is retried, not only a declined round-off
    acceptance (telling them apart needs a flag in the shared
    `nonlinear_solve.hpp`); a retry can converge to another root than a
    smaller h would have. `nonlinear_solve.hpp` is untouched (pwl
    bit-identical). Counted in `n_newton_start_retries`. Runs whose
    first solves converge are unchanged (golden: no counter moved). Measured: the minimal circuit runs in both forms (4
    retries; V(b) at 10 µs 0.29184 V vs pwl dt 1e-9 0.29187); ll13
    branch form runs (1 retry), conductance form unchanged (0 retries).
    Tried, not kept: replacing the zero start's derivative slots by a
    probe's when they are inconsistent (a consistent start). It moved
    every trbdf2 reference run from a uic start, and ll13's reference
    (rtol 1e-8) then aborted at t = 19 µs (its drain reaches 3.7e8 V: an
    opened inductor path): a strict cell got worse.

50. **The final sliver.** A gate edge within 64 h_min of t_end is not
    landed: the step runs to t_end under the pre-edge gates and the next
    run settles the edge at its start (its first step reads the gates at
    t_start + h_min/2). Only without a stateful device history: that
    settle does not commit its probe, and the Coss buck of
    test_device_state_snapshot resumed that way read i(D1) 474x and
    v(Cj) 0.86 off the continuous run; there the edge is still landed and
    the snapshot flagged (pwl refuses it, trbdf2 resumes it). Nor when a
    source corner or a controller tick lies inside the gap. The 24 V buck
    with edges 1e-9·T before each period: last step 9.3e-15 s -> a full
    step; its snapshot is unflagged and pwl resumes from it (6.8e-3 V
    from the continuous pwl run at 3T; tested). An accepted step longer
    than 64 h_min clears `slots_only_t` (its slots are its own); a
    shorter one, the sliver after a landed edge, keeps the flag. Not fixed: `steady_state(engine='trbdf2',
    dt=1e-7)` on that buck still finds no orbit (one period from the
    answer: 4.9e-3 -> 1.6e-5): the monodromy probes take different step
    grids (a 2.9e-14 s step at the mid-period edge), and slot 0's column
    scales as 1/probe (a fixed offset, not a derivative). The test is
    an xfail. Also: a diode-event landing now drops a post-event record
    placed after it (`drop_superseded_event_sample`), as an accepted
    step does; a record ahead of a landing broke the monotone time axis
    (seen only with the reverted #48 attempt). `decide_probe`'s failed
    retake restores `b_stage` (#47 leftover; reachable only on a Newton
    circuit, which 'lcp' refuses).

## Ideal switch 6 (feat/core-a-ideal-switch, 2026-11-18)

51. **Design D6 against the code: `form=` on every creator, no new
    numeric defaults.** Question: D6 row 1 assumed `add_switch(name, a, b)`
    defaults `g_on = 1e3`, `g_off = 1e-9`; they are required (migration
    audit F2), so a flip has no "default conductances" to convert, and
    nobody could pin today's numbers through a helper (F3). Decision:
    `form='conductance' | 'branch'` (default `'conductance'`, bit-identical)
    on `add_switch`, `add_mosfet`, `add_mosfet_with_body_diode`, `add_igbt`,
    `add_mosfet_level1`, `add_igbt_level1` (body / freewheel diode),
    `add_bridge_rectifier`, `add_three_phase_vsi`, `add_buck`, `add_boost`,
    `add_flyback` and YAML `form:` on the matching types. The conductance
    form keeps `g_on`/`g_off` required; the branch form reads `R_on` (else
    `1/g_on`, else 0 = ideal) and `g_off` (else 0) — so after the flip a
    call that gives `g_on` maps to `R_on = 1/g_on` (D6 row 2) and a call
    that gives nothing is the ideal element. A helper's resistance
    parameters map as written (`R_on`, `g_off = 1/R_off`, body diode
    `R_on = 1/g_on_diode`; `g_on = inf` is the ideal element). Gated
    devices (reverse-blocking IGBT, thyristor, GTO, TRIAC) have no branch
    form (`kBranchFormCaps`): `add_igbt(form='branch', reverse_blocking=True)`
    is refused by name and the others take no `form=`. The C++ builder
    helpers take `form` as a trailing parameter; `add_switch`/`add_diode`
    themselves stay conductance in C++ (`add_ideal_switch` /
    `add_diode_branch` are the C++ branch spellings). The circuit IR needs
    nothing: it hashes the pool's branch form per branch (test added for
    a switch and a MOSFET). `add_three_phase_vsi(R_on=0)` (and `R_d=0`,
    `R_off<=0`) silently became 1 mOhm / 1 nS: now refused under the
    conductance form, passed through under the branch form (BREAKING,
    CHANGELOG). → Reverse: drop the keyword (no caller outside the
    tests uses it yet).

52. **Passivity gate of the 'lcp' fast paths (review of slice 5): not
    fixed here, needs a loop edit.** The cached and quiet-with-ideal-ON
    paths are Lemke's answer only on a positive semidefinite port matrix;
    `passivity_of` names VCVS and negative R/C/L but reads VCCS / CCCS /
    CCVS and a non-PSD inductor coupling as passive. Widening
    `passivity_of` was tried and reverted: run_transient copies the same
    flag into `ModeSelector::passive`, which also decides the D3
    enumeration of the DEFAULT guard (`mode_selector.hpp:626`), so the
    default would change on those circuits. The edit: run_transient keeps
    two flags — the narrow class for the selector, the wide one (the four
    kinds plus an eigenvalue test of one inductance matrix over every
    coupled winding) for the fast paths at `run_transient.hpp:1015/1026`.
    Also corrected: "passive ⇒ one LCP solution" is false — a PSD matrix
    gives a unique *strictly complementary* solution, not a unique
    solution (parallel ideal diodes, Z_jj = 0 have several); the comment
    at `run_transient.hpp:~980` says otherwise. The reviewer's two loop
    findings (the multi-port loop search runs on a non-passive
    enumeration that found no mode; it can name a loop for ports at zero
    bias) need loop edits too: migration audit 6b.

53. **DC operating point with a closed ideal switch in a voltage loop.**
    The ideal twins of ll10 / ll15 failed with a bare `RuntimeError` after
    a solve of 1.2e13 A: their switch is closed at t = 0 in a loop of the
    source and inductors (shorts at DC), which has no DC solution (its
    conductance twin "solved" it at 24 kA through 1 mOhm). The structural
    loop check now takes the starting mask and treats a closed branch-form
    switch with R_on = 0 as a 0 V branch: refused by name
    (`feature='ideal_voltage_loop'`, the loop listed). Diodes are left out
    on purpose: their DC bit is a trial of the diode iteration, which turns
    a reverse-biased ideal diode in such a loop OFF; flagging it would
    refuse a solvable point. Without such a loop the DC system with branch
    unknowns is solved as before. → Reverse: the `mask` argument of
    `find_dc_voltage_loop`.

## Ideal switch 7 (feat/core-a-ideal-switch, 2026-11-18)

54. **A symmetric edge diagnostic; the gate stays one-sided.** Question:
    `boost_switching_complex` (ideal twin) graded 0.030 with the pwl dt/16
    trace under test against trbdf2 and 0.0023 the other way. Cause, measured:
    `err_rms` drops the initial sample of the trace under test only and
    divides by the reference's span. `V(out)` holds 24 V with 6 mV of
    ripple, so the span is the 1e-3 floor (24 mV) one way; the other way the
    reference's own initial sample (0 V at t = 0, the stored initial state)
    is interpolated into the window up to the other trace's first sample
    (14.4 V at 5 ns), which inflates the span 600x and hides the error.
    Decision: the edge DIAGNOSTIC is symmetric
    (`metrics.err_rms_symmetric`: both traces lose their initial samples,
    the span is the larger of the two; `diagnose` takes its window start
    from both traces too): `diagnose(a, b) == diagnose(b, a)` bit for bit,
    pinned with the 24 V case in `test_benchmark_harness.py`. On the real
    cell the symmetric measure reads 0.030 both ways and 8.1e-6 with the
    switching steps left out. The gate (`compare`, the `interp` measure) is
    unchanged, as ordered: making it symmetric moves every graded cell and
    belongs to the release's re-baseline (migration audit 6c).

55. **References with a shown convergence and a stated uncertainty.**
    Question: which reference may grade an ideal-twin cell? Decision
    (`ideal_switch_flip_evidence.converged_reference`): two independent
    tools, trbdf2 refined by rtol (1e-8, 1e-9, 1e-10) and pwl + restart
    refined by dt (dt/8 ... dt/256), each until its error estimate is at most
    tol/10. The estimate is Richardson's with the order measured from the
    last two moves, not the last move: the interp measure converges at order
    ~0.5 across a jump (a ramp over one step, rms ~ J·sqrt(h/T); measured
    0.0030 → 0.0021 → 0.0015 → 0.0011 on `boost_switching_complex`,
    0.0158 → 0.0112 → 0.0079 → 0.0056 on ll07's `V(ctrl)`), where the last
    move understates the error 2.4x. The reference is the tool with the
    smaller estimate; when the other tool's own estimate is below half of
    the two tools' distance, that distance is a real disagreement and
    becomes the uncertainty (ll07's ideal twin: trbdf2's estimate stays at
    0.069 at rtol 1e-10, pwl's is 0.013 at dt/256, the two differ by 0.04). A cell is graded only when the
    uncertainty is at most its tol/10, else `not comparable` with the
    number. The gate's own reference keeps `differential_runner.reference`
    and gets its uncertainty measured (trbdf2 1e-8 against 1e-9, or pwl dt/2
    against dt/4); both are in the References table of
    `IDEAL_SWITCH_FLIP_EVIDENCE.md`. Not a gate change.

56. **One command for the evidence, resumable per circuit.**
    `ideal_switch_flip_evidence.py --resume DIR` measures every variant
    (default, branch, lcp, branch+lcp, auto, ideal, ideal+lcp) on every
    configuration in one run, writes each circuit's cells to `DIR` once that
    circuit is done (atomic rename), and a restarted run measures only the
    missing cells, never cells stamped with another tree (commit + a digest
    of the uncommitted tracked diff); cached cells and the ideal-twin
    reference of variants not asked for are kept. A ladder whose last two
    settings give identical output is saturated, not exact: its estimate is
    the previous move. The rendered file names the tree it measured.

57. **Loss and thermal summaries of branch-form elements.**
    `device_loss_summary` always gives an ideal (`R_on = 0`) branch-form
    element the impulsive category (`E_impulse_total`, `n_impulses`, `P_impulse_avg`; 0 when
    nothing was booked to it) next to its solved `v·i` (0 W of conduction for
    an ideal one). `device_thermal_summary` used to drop a branch-form
    element silently (its `g_on` is infinite): it now reports it
    (`form='branch'`, `P_impulse_avg`) and heats it with the impulsive energy
    as a constant offset, as `P_sw_avg`. A kernel loss port
    (`set_device_losses`) still does not carry that energy into its own
    junction (pinned at integration batch 13 as a known limitation): the
    loss summary marks such entries with booked impulsive energy
    `impulse_in_junction=False` and warns. A branch-form element with
    `R_on > 0` is a conductance switch to the loss summary (`g_on = 1/R_on`)
    and gets the impulsive keys only when energy was booked to it.
    The wiring is the in-kernel event-losses track's. Also:
    `add_switch` / `add_diode` with `form='branch'` refuse `R_on` together
    with `g_on` (one resistance given twice; `g_on` was dropped), and the
    dsed `mode_selection='auto'` branch for an integrator other than rk45 is
    removed: a diode circuit reaches it only on rk45 (`'auto'` is routed to
    rk45 and `'bdf2'` refused before it).

58. **The `'lcp'` cost: exact memos, not a Lemke warm start.** Question:
    where do the 3.9-5.4x cells (NPC three-level half bridge, boost PFC)
    spend the time, and can a warm start remove it without changing a
    result? Measured (macOS `sample`, NPC on pwl, 10 s): the site driver
    is 73 % of the run; inside it `hybrid_lcp` 30 %, the driving-point
    resistance of the tie pins 20 %, the hysteresis loop 11 %, of which
    Lemke itself 3 %; 39 % of all samples are `malloc` / `free` from those
    small dense temporaries. Lemke pivots 187 times in 3704 LCPs (0.05 per
    LCP): the problem is already posed in the previous mode's coordinates
    (the hybrid LCP), so an unchanged active set is `q >= 0`, a trivial
    solve with 0 pivots — that IS the warm start, and a Lemke warm start
    from the previous basis has nothing left to save. Not done, so the
    question of a warm start that ends on another solution of a degenerate
    LCP does not arise: every result comes from the same cold Lemke as
    before. Decision: three exact memos in `ModeSelector`, each returning
    what its computation returns on bit-equal inputs (the same code made
    the stored values, so a hit and a recomputation give the same bits):
    (a) `hybrid_lcp`'s factor (H, the LU of I + ZΓ, B, c) per
    (Z, ports, coordinates) compared bitwise, and q per u — the site's Z is
    already one per (mask, dt) (`PwlModePorts`), so a quiet stretch pays one
    back-substitution and a widened pass on the site's own (Z, u) nothing;
    (b) the widened passes' principal pivots per (H generation, target
    coordinates), q pivoted with the stored blocks by the same expressions;
    (c) the driving-point resistance per (H generation, pivot set, port).
    A generation number names one H content: equal generations, equal H.
    Pinned: `[modes][memo]` (one selector over repeated / new (Z, u), plain
    and coordinate-anchored ports, against a fresh selector per site: the
    decision, counters, current and gap equal to the bit; pivot and
    resistance memos hit) and the 102-cell byte check (`lcp_cost_gate
    --compare` against the merged tree's `'lcp'` run: ALL bit-identical, in
    each of 3 rounds). Cost (`lcp_cost_gate --reps 7`, 3 rounds alternating
    the old and new build, median of the rounds' medians, load average
    10-16 on a shared 16 GB Mac): NPC three-level 4.84 / 4.16 / 3.40x →
    2.03 / 2.44 / 2.13x (pwl / restart / split), boost PFC 1.83 / 1.75 /
    1.33x → 1.53 / 1.54 / 1.48x; the median cell is unchanged (1.06 / 1.06
    / 1.06 → 1.06 / 1.09 / 1.06); cells above 1.2x: 6 / 6 / 7 → 8 / 8 / 10
    of 34, the extra ones cells with no LCP work whose ratio moves by 2x
    between rounds at this load (noise, not the memos). Target <= 1.2x NOT
    met on NPC and PFC: what remains is outside these two headers (the
    selector is about a quarter of NPC's samples after the change; the rest
    of the site is the step loop's per-site port callbacks in the frozen
    `run_transient.hpp`).

## Exact engine 6 (feat/core-a-complementarity, 2026-11-18; numbered 40 on its branch, renumbered 59 at the merge)

59. **Task 8, first slice: the controlled ideal switch on the exact engine
    (exact engine 6, 2026-11-18).** Question: what does dsed need to run a
    branch-form switch? → The LTI extraction already treats the branch
    current as an algebraic row (Schur-eliminated, recovered by
    `recover_from_state`), and an ideal switch that closes a capacitor loop
    or opens an inductor cut-set is the dependent-state mode the exact engine
    already projects and records. Done: (a) `kBranchFormCaps` lets dsed run
    the `Switch` row; the `Diode` row stays refused (`branch_form`) because
    every dsed diode site reads the conductance law `g_on·(v − V_f)` on node
    voltages, which reads 0 A for an ON diode with R_on = 0 (settle, the
    kernel law check, the look-ahead judges, the LCP ports, the period-map
    observables: the next slice moves them onto `DiodeEventState::law_voltage`
    and `pwl::select_site`). (b) The per-mode structural pass
    (`BranchStructureChecker`, engine name "dsed") runs inside
    `PwlStateSpaceCache::compute_lti_state_space`, the one extractor both the
    native and the Python adapter call, so `floating_node`,
    `ideal_voltage_loop` and `dependent_states` refuse with the pwl names and
    devices. (c) Re-initialisation records name devices as pwl does (`states`
    = capacitors / inductors, `devices` = the switch) instead of MNA row
    labels; `impulse_losses` books the energy to the switch. Evidence
    (`python/tests/test_exact_branch_form.py`): RL 10 V / 1 Ω / 1 mH closed,
    i(10 ms) = 10(1 − e⁻¹⁰) within 1e-9 relative, `res.i("S")` is the solved
    unknown; opened at 5 ms, |Λ| = L·i(5 ms) and ΔW = ½L·i(5 ms)² within 1e-9
    of the closed form i(5 ms) = 10(1 − e⁻⁵) (no step-size error, unlike the
    fixed-step oracle), i_L = 0 after; capacitor loop 4 V, 6 µC, 24 µJ within
    1e-9, booked to S; the two structural circuits of
    `test_branch_form_switch.py` refused by the same feature, kind and
    device; the capability table in docs/known-limitations.md and the
    conformance cells (`test_dependent_states_cell` now records on dsed/exact)
    follow. Not done: the ideal diode (DCM buck orbit, clamp release, CCM RL
    loop release, half-bridge leg at V_f = 0), the 54 reference cells,
    reduced-state saltation and Floquet multipliers (8.1, 8.2).

## Docs close-out (2026-12-05)

60. **Task 10.1 close-out for Pulsim 3.0.0 (`docs/ideal-switch.md`, `AI_GUIDE.md`, `CHANGELOG.md`).**
    `docs/ideal-switch.md` explicitly distinguishes Pulsim 3.0.0 opt-in flags
    (`form="branch"`, `mode_selection="auto"` / `"lcp"`) from 3.0.0 defaults
    (`form="conductance"`, `discontinuity_restart=True`,
    `enable_substep_state_correction=True`, `control_tick="state"`,
    `device_path="interface"`), verifies exact `res.diagnostics` keys across
    `pwl`/`trbdf2`/`dsed` directly against the compiled module, and is
    wired into `mkdocs.yml` and `docs/llms.txt`. `python/pulsim/AI_GUIDE.md`
    adds `b.add_ideal_switch` plus traps 17–18 (branch-form refusals/impulses
    and `mode_selection='lcp'|'auto'` vs `V_th`) while tightening prose to
    stay well below the 32,768-byte ASCII cap. All `test_doc_snippets.py`,
    `test_ai_guide.py`, `test_stubs.py`, and `mkdocs build --strict` checks
    pass.

## TR-BDF2 Task 6.1 close-out (2026-12-09)

61. **`trbdf2` LCP ideal-loop handling and `ideal_voltage_loop` refusal
    classification (`trbdf2_transient.hpp`, Task 6.1).**
    Question: when testing `engine="trbdf2"` across all four closed forms and
    ideal-diode voltage loops in `python/tests/test_ideal_loop_release.py`, two
    gaps surfaced under `mode_selection="lcp"` (and one formatting gap in
    `settle_mode`): (a) at every cascade site `mask_at` called `settle_mode`,
    so on the CCM RL buck turn-on edge `settle_mode` structurally released the
    freewheeling ideal diode (`ideal_loop_releases = 20`) and solved the
    already-released mask before `mode_site` ran, causing `mode_site` to mark
    it `quiet_sites` instead of letting the LCP decide it OFF directly; (b) on a
    loop forward-biasing an ideal diode (`V -> S(closed) -> D` or
    `V1 -> D1 -> D2 -> D3`), `mode_site` called `events::raise_if_refused`
    directly and raised `consistent_mode` instead of classifying the failed
    LCP as `ideal_voltage_loop` naming the diode and loop like `pwl`; (c)
    `settle_mode` omitted `(loop: ...)` from its refusal message.
    → Option taken: (a) extracted `run_cascade` (preserving exact `h_first` and
    `h_later` probe steps per site) which under `mode_selection == 2` checks
    `raw_mask_at(t_gates)` first and, if `structure.check(...).loop_diodes`
    is non-empty, skips `settle_mode` and the singular probe solve, fills
    `b_stage` / `last_probe_dt` for the probe horizon, and hands `settled = false`
    directly to `mode_site`; also avoided calling `settle_mode` on
    `initial_mask` when `resume_from` supplies `stamped_mask` or under `'lcp'`,
    added the `probe_solve`-style conditioning ladder (`dt_site *= 100` up to
    `span_ref * 1e-6`) around `pwl::select_site` in `mode_site`, and guarded
    `settle_by_sign` at `it == 0` so an unprobed `x_trial` or active loop mask
    runs `mask_at` + `probe_solve` before `decide_probe`;
    (b) ported `pwl`'s shorted-port (`|Z_jj|*iscale <= tol_w`, `u_j - V_f > tol_w`)
    and `SecondaryRay` `closure_candidate` loop checks to `mode_site` and
    verified `structure.check(m_site, true)` after `sel.on` is restored rather
    than calling `settle_mode`; (c) added `(loop: ...)` (`ms.loop_texts`) to
    `settle_mode`'s refusal message.
    → Evidence (`python/tests/test_ideal_loop_release.py`, `rtol=1e-9`):
    `rl_buck` under `'lcp'` now has `ideal_loop_releases = 0` (`lcp_count = 40`,
    `shorted_held = 20`, `shorted_released = 0`, max err `3.930e-8 A`) vs `20`
    under `'legacy'`/`'auto'` (`3.662e-8 A`); `clamp` (`7.507e-6 V`), `cutset`
    (`1.099e-7 A`), and `leg` (`1.156e-4 A` legacy/auto, `5.847e-7 A` lcp,
    `shorted_held = 42`) all match closed forms and `pwl` within bounds;
    single- and multi-diode forward-biased loops raise `UnsupportedError(
    engine='trbdf2', feature='ideal_voltage_loop', ..., kind='Diode')` naming
    the loop under `'legacy'`, `'lcp'`, and `'auto'`; `resume_from` at `0.9*Tb`
    and `1.0*Tb` on `rl_buck` matches continuous `trbdf2` within `8.5e-9 A`;
    `test_mode_trbdf2.py` (24/24) and `test_ideal_loop_release.py` (38/38) pass.
    → Reverse: inline `run_cascade` back to `mask_at` and drop the loop
    classifier in `mode_site`.
