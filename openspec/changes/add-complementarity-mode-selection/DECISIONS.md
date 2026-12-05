# Decisions taken while implementing tasks 1–4

Each entry: question → option taken → why → how to reverse. The design
left no open question for the owner; these are the implementation
choices it did not pin.

1. **Coordinates of the LCP.** Previous-mode (hybrid) coordinates
   always: `z = w` for ports ON before the event, `z = i` for ports OFF
   before; no greedy basis search. → It is what D2 states, it makes the
   answer cost zero pivots when the mode does not change (tested over
   all 8 previous modes of a 3-port network), and it matches the
   prototype pivot for pivot on the 218 dumped LCPs. → Reverse: change
   `ModeSelector::hybrid_lcp`; nothing else depends on the basis.

2. **Diode law on the conductance form.** D1 with `R_on = 1/g_on` in
   series with `V_f` and the `g_off` leak `Γ` in parallel on every port
   (`i_term = i_d + g_off·v`). → The resistor-pair diode is exactly this
   element; the port LCP equals the prototype's on the same circuit with
   the resistors made explicit (1.2e-10 to 2.3e-8 relative on the
   buck/boost, 2.5e-7 on the three-phase overlap). → Reverse: the four
   numbers of `DiodePort`.

3. **Port model through the cache.** `(Z, u)` from `solve_at(mask, 2h)`
   (the trapezoidal split at `2h` is backward Euler at `h`), the BE
   history `−(C/h)·x(t⁻)` and the sources at `t + h`; `C` and the
   per-mask constant `b_c` from `assemble_segment_split`, cached. One
   solve for `u`, one per port column. → Reuses the factor the engine
   already owns; no new factorisation. → Reverse:
   `NativeCircuitBuilderAdapter::diode_port_problem_full`.

4. **Tolerance.** `tol = 1e-9` (the design's), `tol_w = tol·vscale`,
   `tol_i = tol·iscale + tol_w·C_max/h_e`, not the prototype's 1e-11.
   → At 1e-9 no tie in any family is decided differently at `tol/10`
   (task 3.3); 1e-11 sits under the rounding of the conductance form
   (1.49e-8 V gaps were seen on a 10 A ON port). → Reverse: `ModeSelector::tol`.

5. **Classification of free ports.** A port the selector solved is read
   from Lemke's own `w` (exactly complementary by construction), not
   from a recomputed `H·z + q`. → The recomputed residual carried a
   1.49e-8 V rounding gap that read a 10 A ON diode as OFF. → Reverse:
   `solve_with_hysteresis_`, one line.

6. **Default `h_e`.** `h_e = 1e-7·T_ref`, `T_ref` = the smallest of the
   run window, the shortest source period and the PWM period (from the
   switch function's edges). → Measured band (task 3.2,
   `probes/h_e_band.out`): every family returns the prototype's mode for
   `h_e/T_ref ∈ [1e-9, 1e-6]` (bridge3 C filter fails from 1e-5, the
   buck below 1e-10). 1e-7 is inside with a decade of margin both ways;
   at 1e-6 the three-phase C filter had 12 ties decided differently at
   `tol/10`, at 1e-7 none. → Reverse: `H_E_REL` in `_dsed_dispatch.py`.

7. **Boost at `t = 0` (one event).** With `R_on = 1 mΩ` on switch and
   diode, an inductor at rest and the capacitor at 0 V, the diode shares
   the switch current: the conductance circuit selects ON where the
   ideal prototype sees a tie and takes OFF. Accepted as a model
   difference, not a selector defect (pinned in
   `test_mode_selector.py::MODEL_DIFFERENCE`). → Reverse: none needed;
   it disappears with the ideal elements of task 6.5.

8. **Hysteresis (D8).** An OFF-before port with `V_th > V_f` is held OFF
   (its row removed from the LCP); after the solve, if its open-circuit
   `v ≥ V_th` it is released and the LCP re-solved once. ON ports follow
   the plain law. → The design's rule; the half-wave rectifier turns on
   at 15.9155 µs as specified. → Reverse: `solve_with_hysteresis_`.

9. **Who is right in the shadow report.** Neither decider judges
   itself: for each disagreement the kernel propagates both candidate
   modes exactly from the held state over `100·h_e` and `1e4·h_e` and
   checks the mode's own law (ON: `i ≥ 0`; OFF: `v ≤ max(V_th, V_f)`)
   at both points, within `1e-9·vscale`. → An independent reference
   that needs no analytic solution, so it applies to every circuit. It
   is a necessary condition only (a mode can be consistent over
   `1e4·h_e` and wrong later). → Reverse: drop `judge_`; the report
   keeps the modes.

10. **Shadow failures do not abort the run.** An exception inside the
    shadow (port model or LCP) is counted in `errors` with the last
    message; the settle's numbers are untouched. → Shadow must not
    change behaviour; the error is visible, not swallowed. → Reverse:
    rethrow in `shadow_compare_`.

11. **pwl / trbdf2 shadow refused, not added (task 4.2 open).**
    `mode_selection='shadow'` raises `UnsupportedError(engine,
    'mode_selection', …)` on `pwl`, `trbdf2` and `auto`; `'lcp'` on
    every engine. → Neither hook is a few lines at one call site: the
    fixed engine iterates the mask inside `run_transient.hpp`'s event
    loop and the TR-BDF2 settle sits in `trbdf2_transient.hpp`; both
    need a port problem from their own factor and history. → Reverse:
    add the hook and drop the refusal (see "What remains" in tasks.md).

12. **Task 4.3's `V_th = 1e-6` clause.** The shadow reports every
    disagreement with the settle's round count on that event and the
    run total `settle_rounds_total`, rather than listing every
    multi-round event. → A multi-round event where both agree is not a
    finding; the counter gives the cost comparison. → Reverse: record
    every event with `settle_rounds > 1`.

## Slice 2 (2026-11-13)

13. **Tie rule: fixed widening, unfix, leak pins judged (D5).** Decided
    ports stay fixed while the ties are widened; a fixed port the wider
    pass contradicts is released (counted `unfixed`); a final tie whose
    current pins a node (`i·R_jj > tol_w`) is ON unless the all-ties-OFF
    mode passes the exact judge (#9). → Measured 0 wrong modes on every
    family, prototype and engine, ideal and conductance, banded and not
    (`probes/tie_rule.out`, `probes/shadow_survey.out`); the three-phase
    C filter 30 → 0. The pin is real physics in the conductance form:
    the ~49 nA leak holds the floating DC bus. → Reverse: drop the pin
    step in `ModeSelector::select` (ties OFF, slice 1).

14. **Refusals reuse `UnsupportedError`.** No consistent mode on a
    passive circuit (secondary ray, pivot cap) raises
    `UnsupportedError(engine, 'consistent_mode', '<diodes>', 'Diode')`
    with `t`; a non-passive circuit (VCVS, negative R/C/L, found at build
    time by `CircuitBuilderAdapter::passivity()`) whose Lemke run ends on
    a ray is enumerated up to `k = 12` (`enumerations`,
    `nonunique_modes`), then `UnsupportedError(engine,
    'non_passive_ports', <device>, <kind>)`. → One exception type the
    callers already route; the feature string names the cause. →
    Reverse: a dedicated subclass in `mode_refusal.hpp`.

15. **Default-mode guard judges the projected settled state.** After
    each settle (t = 0 and every event) the kernel judges the settled
    mode with the exact judge (#9) from the projected state; an
    inconsistent mode is decided by the LCP from the held state instead
    (`diagnostics['mode_guard']`: `checks`, `repairs`, `confirmed`,
    `repair_times`, `repair_diodes`, `repair_violations`); an LCP refusal
    there is re-raised naming the violating diode. Consistent runs are
    bit-identical to the unguarded settle (24 of 24 surveyed correct
    circuits). → The settle stays the decider where it is right; only
    its wrong answers change. BREAKING for wrong numbers only. →
    Reverse: `pulsim._dsed_dispatch.MODE_GUARD = False` (A/B switch).

16. **Bridge repairs kept; double crossing is an event-location defect.**
    The guard repairs 19–20 events on the single-phase bridges and 9 on
    the three-phase rectifier example where the settle's mode fails the
    judge by a rounding-level margin; the waveform moves by ≤ 1.2e-12 V.
    → Keeping them costs nothing and the rule stays "every inconsistent
    mode is repaired"; exempting them would need a magnitude threshold.
    The V_th = 0 double-crossing tank stays wrong under the guard and
    'lcp' alike: after a turn-on at exactly v = 0 the armed turn-off
    predicate starts the next step at 0, which `locate_event_in_step_`
    skips as "just fired", so the return through zero 0.64 µs later
    inside that 1 µs step is never an event. → Not a mode decision;
    recorded for the event-location owner. → Reverse: n/a.

17. **'lcp' does not save events.** Settle / LCP event counts are equal
    on every correct circuit and LARGER where the settle was wrong (boost
    50: 969 → 978, boost 500: 1133 → 1157, single-phase bridge 78 → 80),
    because the correct mode has more commutations. → The claim in the
    proposal that the LCP removes settle rounds is about solves per
    event, not events. → Reverse: n/a (a measurement).

18. **'lcp' opened on dsed only.** `mode_selection='lcp'` runs on the dsed
    event integrator (diode circuits) and is refused by name on `pwl`,
    `trbdf2` and a diode-free dsed run (#11 still holds for the hooks).
    → The other engines' hooks sit in files this change does not own. →
    Reverse: refuse 'lcp' everywhere again in `pulsim.simulate`.

## Slice 3 (2026-11-13)

19. **Zero-start predicates: skip only the one that fired (fixes #16).**
    `locate_event_exact_` and `locate_event_in_step_` skipped every armed
    predicate with `g(t0) == 0`. Now: the predicate that fired the last
    event is skipped only on a step starting at that instant; a diode
    predicate at exactly zero is evaluated at `t0 + d` (`d = 100·h_e`,
    the judge's shortest propagation; `1e-6·h` without h_e; at most half
    a scan interval) and located from there when it moves into its
    admissible side (DiodeOn `v − V_on < 0`, DiodeOff `v − V_f > 0`).
    One that stays at zero (a diode at rest) or leaves on its event side
    (an inconsistent mode — the guard's case) is skipped; nothing fires
    at zero length, so no Zeno loop exists by construction
    (`test_diode_resting_at_exactly_zero_does_not_spin`). Non-diode
    predicates keep the old skip (no direction is known for them).
    → Measured: the V_th = 0 tank now switches at 1.2532358877,
    1.8877214715, 7.5370567364, 8.1702737953 µs (solve_ivp DOP853 rtol
    1e-13: within 3e-16 s; pwl at 0.1 ns: same edges to its grid); worst
    ON reverse current −1.83e-2 → 0 A. Every other survey circuit
    (shadow_survey + extra_circuits, 29 circuits × settle / guard /
    'lcp' = 87 runs) is bit-identical to 11ab8e95
    (`probes/survey_bit_identity.out`); `bit_identity.py` 36/36. → Reverse: restore `if (g == 0) continue;` in both locators.
    Review (fresh-context, read-only): no Zeno loop — a zero start is
    located only in `(t0 + d, t1]` and the predicate that fired at `t0`
    is skipped, so each zero start advances time by `d`. Residual risks,
    recorded in KNOWN_LIMITATIONS and not changed: `d = 1e-6·h` when
    `h_e = 0` (guard off), so a diode sliding on its threshold advances
    slowly until the chatter detector stops it; a zero start leaving
    toward its event side is skipped for the step (the decision at `t0`
    owns it; unjudged without the guard); current zero-crossing and
    custom predicates at zero are still skipped (as before);
    `last_fired_*` is not reset between two `simulate()` calls on one
    `PEDSimulator` (Python builds a new one per run).


20. **Cost gate on a 60-diode bank (task 8.3): the guard is affordable.**
    Ten three-phase bridges (60 diodes, phases 6° apart, each on its own
    200 µF ‖ 50 Ω, tied by 1 MΩ), `V_th = 0`, no line inductance,
    `t_end = 0.04 s` (`probes/bank60_cost.py`, `.out`). All three modes
    end at 173.198150009 V − 2.71e-11 V against trbdf2 rtol 1e-9.

    | mode | events | guard checks / repairs | LCP problems = port-model solves | pivots (max / event) | widenings | enumerations | masks = eigendecompositions | median wall (7 interleaved rounds) | per event |
    |---|---|---|---|---|---|---|---|---|---|
    | settle (guard off) | 435 | — | 0 | 0 | 0 | 0 | 221 | 21.2 s | 48.6 ms |
    | default (settle + guard) | 373 | 374 / 98 | 292 | 699 (30) | 188 | 0 | 204 | 21.4 s | 57.5 ms |
    | 'lcp' | 373 | — | 1102 | 1177 (30) | 728 | 0 | 126 | 21.7 s | 58.2 ms |

    Gate "no event over `4·k` pivots": max 30 against 240, passes. The
    enumeration limit (`k ≤ 12`) is never reached: the bank is passive,
    Lemke always terminates. The machine was shared; the min/max spread
    was 13–37 s per mode, so the medians differ by noise, and the
    counters decide: the guard adds 292 port-model solves and 699 pivots
    to a run whose cost is one eigendecomposition per new mask (221 /
    204 / 126). The 62 fewer events under the guard are settle detours
    the repaired mode no longer takes. The guard is affordable; nothing
    was made cheaper. Per-event time is dominated by mask extraction
    (add-exact-propagator-strategy owns the mask cache).

    Variants, as measured at slice 3 (11ab8e95, not caused by #19): 0.2 mH
    line inductors chattered ("commutated 32 times") at `V_th = 0` and
    `1e-2` in every mode; the same bank paralleled onto one 2 mF ‖ 5 Ω bus
    does not settle at `t = 0` (settle, guard) or makes no progress
    ('lcp'); trbdf2 aborts on both ("non-finite step … h_min"); pwl at
    `dt = 1 µs` runs both (181.81 V / 200.01 V). **Re-measured after #23**
    (`bank60_cost.out`): the line-inductance bank on independent buses
    runs on the default (521 events at `V_th = 0`, 408 at `1e-2`) and on
    'lcp' at `V_th = 0` (515 events), ending at 181.808127 V; the settle
    alone still chatters (7.39 ms, 32.2 ms) and 'lcp' at `V_th = 1e-2`
    chatters at t = 1.4e-19 s; the paralleled bus is unchanged. The cost
    case keeps its end value (−2.71e-11 V against trbdf2) with 435 / 311 /
    311 events (settle / default / 'lcp'; 373 before #23: the removed
    events are the return re-decisions of #23), max 30 pivots per event.
    Recorded in KNOWN_LIMITATIONS. → Reverse: nothing to reverse (a measurement); a
    cheaper guard would cache the judge's two propagations per mask.

21. **Passivity classes at build time (task 5.1).**
    `CircuitBuilderAdapter::passivity()` now reports three classes,
    exposed as `diagnostics['mode_guard'|'mode_selection']['passivity']
    = {'class', 'device', 'kind'}`: `non_passive` (a VCVS; a negative
    R, C or L; a group of coupled inductors — connected by couplings —
    whose inductance matrix has an eigenvalue below `−1e-12·max L_ii`,
    named `L1+L2+…`, kind `InductorCoupling`), `passive_nonreciprocal`
    (an ideal transformer, named; Lemke keeps its PSD guarantee, the
    class is reported, nothing refused), `passive_reciprocal`.
    Pairwise couplings with `0 ≤ k ≤ 1` do not make three windings PSD:
    `k12 = k13 = 1, k23 = 0` has eigenvalues `1 ± √2, 1` (Catch2
    "Passivity: coupled inductors, ideal transformer, VCVS");
    `add_multi_winding_transformer` already refuses such a matrix at
    build time, `add_inductor_coupling` calls do not, so the check
    belongs here. No gyrator device exists in the builder. → Measured on
    real circuits: a four-diode bridge behind an ideal transformer
    (n = 0.5) on dsed default: 31.876241227679 V against pwl at 0.1 µs
    31.876241231725 V, 2 guard repairs, no diode conducting in reverse
    or blocking forward voltage; a rectifier fed by a coupled-inductor
    transformer is refused before any mode decision by the extractor
    (`UnsupportedError('dsed', 'extraction')`; the inductance-matrix
    block is add-exact-propagator-strategy task 7), so the PSD class is
    exercised by the Catch2 test only. → Reverse: `passivity()` back to
    the slice-2 loop.

    **Finding (closed by #22, not a passivity matter):** `mode_selection='lcp'`
    is wrong on that bridge — 11.726610 V, D2 and D3 never conduct and
    D2 blocks +49.86 V — and identically with the transformer replaced
    by a floating sine source between the secondary nodes (n = 0.5 /
    1 / 2: 11.73 / 23.45 / 46.91 V against 31.88 / 63.75 / 127.50 V).
    The result flips with `H_E_REL` (wrong at 1e-10, 1e-9, 1e-7; right
    at 1e-8, 1e-6…1e-4). The shadow shows the LCP's open-circuit gap of
    D2 at its turn-on event as +2.3e-4 V (reverse) where the exact
    trajectory rises 0.31 V in 1e4·h_e: the port model's `q` at a
    turn-on event on a bus whose common mode is set by 1 MΩ and g_off
    leaks. The default (settle + guard) is right on all six.

22. **Port model solved for the increment (fixes the #21 finding).**
    `diode_port_problem_full` solved the backward-Euler companion in
    history form, `J·s = (C/h)·x(t⁻) − b(t + h)`. The history term puts
    `C·v_C/h_e` on both nodes of a capacitor (100 µF, 31.9 V, 2 ns:
    1.6e6 A); the common mode of an island held by weak ties is their
    sum, where that term cancels, and its rounding (~2e-10 A) over the
    island's pivot (1 µS) is ~2e-4 V. At D2's turn-on root the gap moves
    `h_e·dv/dt` = 3.1e-5 V in `h_e`, so rounding chose the sign: +2.3e-4 V
    read as OFF with zero pivots, decided, never widened. The error grows
    as `1/h_e` and its sign is arbitrary — the flips with `H_E_REL`. Now
    `J·δ = −(G·x(t⁻) + b(t + h))`, `u = v(x) + v(δ)`: the same equation,
    no `1/h` on the right-hand side; `G` per mask is cached next to
    `b_c` (the cached `C` is gone). A numpy replica of the all-OFF
    companion gives, for `H_E_REL` = 1e-10 … 1e-4, history-form gaps of
    +2.8e-1, +6.9e-3, −1.9e-3, −3.3e-5, −3.4e-4, −3.1e-3, −3.1e-2 V
    against the algebraic −3.1e-8 … −3.1e-2 V; the increment form
    matches to four digits at every one. → Measured: the bridge under
    'lcp' ends at 31.876241228 V for `H_E_REL` = 1e-10 … 1e-4, floating
    sine and ideal transformer alike, bit-identical to the default at
    1e-7 (pwl at 0.1 µs: 31.876241232 V); D2's turn-on is a tie, widened
    (and a judged leak pin at 1e-9, 1e-10), as D5 intends. Shadow
    disagreements on it 6 → 2, both guard repairs where the settle fails
    the judge. `survey_bit_identity.py`: 90 runs bit-identical, 0
    changed. `test_mode_selector.py::LEAK_PINS['bridge1_vf0']` 3 → 2:
    that count is which series-pair turn-offs carry a pA residual on the
    judge-less probe surface, rounding by its own description. Not
    removed: the factor `G + C/h` still cancels on the island's pivot
    (relative error ~eps·(C/h)/G_tie = 5e-6 at the default `h_e`), which
    now scales the increment, not the state. Checked on a scratch build
    with the history form back (everything else as committed): the new
    test fails in all six cases at 11.726609512 V and
    `test_mode_selector.py[bridge1_vf0]` reads 3 pins. → Reverse: the
    history right-hand side in `diode_port_problem_full`.

23. **A diode predicate fires only when its signal leaves its
    admissible side (beyond the zero band).** Five three-phase bridges
    behind 0.2 mH line inductors (each on its own 200 µF ‖ 50 Ω) chattered
    at 4.333 ms ("Db2b … commutated 32 times inside 1e-7 s"), default and
    'lcp' alike. After a commutation the projection leaves ~3e-14 A of
    rounding in an inductor in series with an OFF diode; g_off = 1 nS
    turns it into +2e-5 V across that diode, relaxing to its reverse
    value in L·g_off ≈ 2e-13 s. Both locators accepted a sign change in
    either direction and read the return as a turn-ON crossing, so the
    same mode was re-decided until the chatter guard threw. Now
    (`starts_admissible_` in `locate_event_exact_` and
    `locate_event_in_step_`) a bracket whose start is past the
    threshold by more than the zero band (`zero_band_tol_`, 1e-12 × the
    largest node voltage, evaluated only for such a start) holds no
    event. A start inside the band is read both ways, as before: the
    first version of this fix skipped every start past zero and held
    D1 of the floating single-phase bridge ON at −1.9e-7 A from 5.103 to
    10 ms (series-pair turn-off, D1 left at v_D = −1.4e-14 V, then
    drifting at leak scale; mean v(p) 43.38 V against 47.62 V, pwl at
    0.1 µs within 6e-3 V of the latter). The zero-start rule (#19) is
    untouched: the tank's edges 1.2532358877 / 1.8877214715 /
    7.5370567364 / 8.1702737953 µs are unchanged (test pins 1e-12 s).
    Who catches a diode that starts a step OFF with v above V_on by more
    than the band (an inconsistent mode)? The decision at the instant
    that left it there: the guard's judge (default) and the LCP
    ('lcp'); before this change the return crossing was not a catch
    either (it fired a turn-ON while the signal fell back below V_on).
    With the guard off nothing judges it (KNOWN_LIMITATIONS).
    → Measured: the five-bridge bank runs on the default and on 'lcp'
    (16 events to 6 ms; end error 4.8e-6 … 3.4e-4 V against pwl
    extrapolated from 0.5 / 0.25 µs, first order); ten bridges run
    too (34 events). Without the fix (scratch build, everything else as
    committed) `test_a_signal_returning_below_its_threshold_is_not_an_event`
    chatters at 4.333333575e-3 s in both modes; without the band
    `test_a_signal_drifting_out_of_the_zero_band_is_still_an_event`
    reads −1.9e-7 A. `survey_bit_identity.py` against 450314ff: 83
    bit-identical, 7 changed, every change a removed return event: the
    single-phase bridges (V_f = 0 and 0.7, default 78 → 59 / 80 → 60
    events, 'lcp' 80 → 39 / 81 → 40; node voltages old − new ≤ 1.9e-8 V,
    both 5.8e-9 / 1.05e-8 V from pwl at 0.1 µs on v(p) − v(n)), the
    three-phase example (default and 'lcp' 59 → 50; old − new 1.2e-12 V)
    and the half-wave RL settle (5 → 4; 1.5e-14 V). `bit_identity.py`:
    34/36 arrays — every pwl and trbdf2 array unchanged; dsed bridge1_vf07 changes
    (12 events, old − new 6.7e-9 V on v(p) − v(n), both 1.05e-8 V from
    pwl). → Reverse: drop the `starts_admissible_` tests in both
    locators.

24. **A widened pass stops short of the decided mode's own next event
    (fixes the false repair).** The selector widens a tied event to
    `100·h_e` and `1e4·h_e`. A conducting diode whose current really
    reaches zero inside that window looked like a contradiction at the
    wide step: the pass released it, and the diode was cut early.
    Measured on two (and five, ten) three-phase bridges behind 0.2 mH on
    their own buses over 20 ms (`h_e = 2 ns`, window 20 µs): dsed cut
    Dt0c with Dt1c at 0.887458 ms where pwl at 20 ns turns Dt1c off at
    0.88648 and Dt0c at 0.89752 ms; 0.128 V off pwl at 0.9 ms, on the
    default and on 'lcp'. Now `select()` takes `horizon(mode, decided)`:
    the scheduler (`first_departure_`) propagates the candidate mode
    (ties OFF) exactly from the held state at `100·h_e·2^k`, k = 0..7,
    and returns the first d at which a decided diode breaks its law (the
    judge's measure, `1e-9·vscale`); the event lies in (d/2, d], and a
    widened step is capped at d/2 (`ModeSelection::capped`,
    `diagnostics[...]['capped']`). → Measured: max bus deviation against
    pwl extrapolated from 0.5 / 0.25 µs: 2 bridges 0.128 → 3.3e-4 V
    (cap fired 33 / 56 times, default / 'lcp'), 5 bridges 0.128 →
    3.5e-4 V, 10 bridges to 6 ms −1.3e-2 → 3.4e-4 V, 1 bridge 2.2e-4 V
    (unchanged; it never tripped). `bit_identity.py` 36/36 and the mode
    survey 90/90 bit-identical against 25ceafec: the cap never shortens
    a widening on the five families, the bridges or the extra circuits;
    `shadow_survey` / `guard_survey` / `extra_circuits` change in
    wall-time columns only (0 wrong modes before and after).
    `test_a_widened_pass_does_not_release_a_diode_before_its_own_turn_off`
    fails on 25ceafec (0.128 V) in both modes. The guard's judge still
    reads `1e4·h_e` and flags such a mode; the LCP now returns the same
    mode, so it is a confirmation, not a repair. Runs outside the
    reference sets that change: the bank60 cost case (ten bridges, no
    line inductance, 40 ms; `probes/bank60_cost.out`) goes from 311 to
    372 events on the default and 'lcp' (cap fired 309 / 483 times; the
    shortened widenings leave 462 / 654 leak pins where there were 0),
    end value unchanged (−2.71e-11 V from trbdf2), max bus deviation
    from trbdf2 at rtol 1e-9 over the run 2.40e-3 → 1.18e-3 V (4001
    samples); its line-inductance variant 521 / 515 → 642 / 649 events,
    end 181.808127 V unchanged. → Reverse: drop the horizon argument.

25. **A settle that hits its round cap is decided by the LCP (default).**
    Paralleled bridges on one bus: at rest every diode pair fights over
    the bus, and the settle raised "did not settle after 64 rounds" at
    t = 1.8e-26 s (5 bridges) / 2.9e-13 s (10) before the guard could
    judge anything; 'lcp' ran the 5-bridge bus. Verdict on the
    paralleled bus, 5 bridges, 20 ms: 'lcp' is right (1.49e-4 V max
    from pwl extrapolated; pwl converges to 183.282915 V), the default
    was a crash. Now, with the guard on, the cap (`ConvergenceFailure`, kind settle) is
    caught in `decide_modes_` and the event is decided by the LCP from
    the held state (`mode_guard['settle_caps']`; an LCP refusal names
    the diode); with the guard off the cap still raises. → Measured:
    the 5-bridge paralleled bus runs on the default, 4 capped settles,
    1.49e-4 V like 'lcp'; `test_a_settle_that_hits_its_round_cap_is_decided_by_the_lcp`
    raises the cap error on 25ceafec. Bit-identity 36/36, survey 90/90
    (no survey run hit the cap). Ten paralleled bridges: the event at
    rest pins all 30 diodes ON (510 leak pins), and that mode has no
    exact step: tier 3 'cost', κ₂(V) = 2.3e6 and ‖A·h‖₁ = 1.5e6 (ten
    identical bridges in parallel: a near-defective eigenbasis). The
    numeric fallback grinds at h ≈ 1.5e-11 s ("no meaningful progress",
    t = 1 µs, 'lcp' and default). Not made to run here: it is the
    tier-3 segment rule of add-exact-propagator-strategy 13.2 (refused
    by name under `engine='exact'`). → Reverse: rethrow in
    `decide_modes_`.

26. **The settle alone (`MODE_GUARD = False`) refuses instead of
    continuing silently wrong.** The module switch stays (four probes
    and the A/B tests use it), but off it now means "the settle
    decides, judged": every settled mode goes through the guard's judge
    and LCP, and where the guard would repair (judge flags the mode and
    the LCP decides another), the run raises
    `UnsupportedError('dsed', 'consistent_mode', <diode>, 'Diode')`
    naming the diode and the violation; where the LCP confirms the
    settle, the run continues bit-identical to before. Removing the knob
    would have deleted the A/B record without making anything safer; a
    refusal keeps the record (the old wrong numbers stay in the test
    docstrings) and leaves no path that returns a mode its own law
    rejects. → Measured: on the 30 survey circuits the settle alone
    refuses on exactly the 9 the default guard repairs (0 mismatches:
    the boosts at V_th = 0 / 1e-3, both single-phase bridges, the
    three-phase example, the half-wave RL); the other 21 are
    bit-identical (`survey_bit_identity.py`: 81 identical, the 9 settle
    rows now refusals). Three of the nine refused settles were wrong
    only in law, not in waveform: the single-phase bridges and the
    three-phase example read within 1.1e-9 / 3.7e-10 / 1.2e-12 V of the
    guarded run (`guard_survey.out` before this change); the refusal
    still applies, since the A/B switch is not a user path and the mode
    it continued violated its own law.
    `test_guard_leaves_consistent_runs_bit_identical`
    now also checks that the judged guard-off run counts the same checks.
    → Reverse: pass `mode_guard_refuse=False` from the dispatch.

27. **The port factor's cancellation on a floating island is bounded,
    and beyond the bound the run refuses; nothing rounds a decision.**
    An island tied to ground only through a large R_tie (a bridge on a
    floating DC bus) is decided by the port factor of G + C/h_e. The
    tie current is the difference of two O(C·|dv/dt|) terms, so its
    rounding error is ε·C·|dv/dt| and the error on the island's gap is
    ε·C·|dv/dt|/G_tie, independent of h_e (it cancels between the C/h
    stamp and the h-scaled history). The selector decides ties at
    tol_w = 1e-9·vscale (5e-8 V on a 50 V bus); the bound has to stay
    under it. Sweep on a single-phase bridge island (`lcp` − pwl dt
    1e-7 at end, H_E_REL = 1e-10 / 1e-9 / 1e-7 / 1e-5):

    | R_tie | C | bound | result |
    |---|---|---|---|
    | 1e6 Ω | 1e-4 F | 3.5e-10 V | −3.9e-9 V at every h_e |
    | 1e6 Ω | 2e-3 F | 7.0e-9 V | −6.1e-9 V at every h_e |
    | 1e9 Ω | 1e-4 F | 3.5e-7 V | refuses at 1e-9; −3.9e-9 V otherwise |
    | 1e9 Ω | 2e-3 F | 7e-6 V | refuses at 1e-10, 1e-9; agrees otherwise |
    | 1e12 Ω | 1e-4 F | 3.5e-4 V | refuses except at 1e-5 |
    | 1e12 Ω | 2e-3 F | 7e-3 V | refuses at every h_e |

    The refusal is `PwlStateSpaceCache::solve_at` "factorize failed
    (numerically singular)" naming the island node; it appears only
    where the bound exceeds tol_w, and every run that completes is
    within 6.2e-9 V of pwl. No change to the factor: compensated
    summation would move the bound by one ε without changing who
    refuses, and the refusal already names the node. Recorded as the
    contract instead: `test_port_factor_cancellation_stays_below_the_tie_tolerance`
    (1 MΩ, 2 mF, H_E_REL 1e-10 and 1e-5, within 2e-8 V of pwl) and
    `test_port_factor_beyond_the_bound_refuses_instead_of_rounding`
    (1e12 Ω, 2 mF → the singular-factor error). → Reverse: n/a (no code
    change); if the factor is made compensated, re-run the sweep.

28. **Fresh-context review (2026-11-13): one defect fixed, four risks
    recorded, not fixed.** A read-only reviewer was asked whether the
    one-sided diode predicate can miss a real event, whether the
    false-repair fix (#24) is sound on every family, and whether source
    corners are landed exactly. Defect: a delayed single-shot pulse
    read its old piece at a corner landed on exactly (fixed;
    add-exact-propagator-strategy DECISIONS, group 16 row). Risks kept
    open, each with why it is not fixed here:
    - The selector's probes (`first_departure_`, the judge) propagate up
      to 12 800·h_e = 1.28e-3·T_ref with the gates and the source piece
      frozen at t; they do not stop at the next gate edge or source
      corner. A departure inside that window after a time event is
      judged on a trajectory that does not happen (a spurious repair, or
      a refusal with the guard off). For a single-shot pulse T_ref is the
      run length. Fix: cap the probe at the next time event; it changes
      every guarded run's selection trace, so it needs its own
      bit-identity pass. Not seen on any survey circuit. Fixed 2026-11-18: #31.
    - With no exact step (tier 3, allowed numeric), `first_departure_`
      returns +∞, so the widening is uncapped and #24's early release is
      possible again. Under the default (13.2) such a mode is refused
      before it runs; it applies only with `allow_implicit_segments=True`.
    - At k = 0 the cap is 50·h_e even for a departure at τ < 50·h_e:
      an early release of at most 5e-6·T_ref.
    - `exact_scan_step` scans a real-eigenvalue or ramp-driven mode in
      one interval, so a crossing and recrossing inside one step (both
      ends admissible) is missed; the reviewer could not trigger it
      (the dt_max/10 poll bounds the step). A predicate that starts at
      exactly g = 0 off an event relies on the next event's mode
      decision. Sign conventions match `SwitchedDiode::crossing_signal`
      for V_f > 0, V_th > V_f and series / antiparallel pairs; source
      corners on PWM and periodic pulses, and corners coinciding with a
      gate edge, were found sound.

29. **Task 8.2, cost per event on the D9 families: inside the pivot
    table; more solves than the settle, each on a factor already held.**
    `probes/family_cost.out` (dsed; 'shadow' gives the settle's rounds
    and the LCP's work on the same events; `'lcp'` its own run):

    | family | events | settle rounds / ev | 'lcp' max pivots (D9) | pivots / ev | solves / ev |
    |---|---|---|---|---|---|
    | buck at rest | 1 | 2.50 | 0 (2) | 0.00 | 2.00 |
    | DCM buck | 1178 | 2.36 | 2 (2) | 2.00 | 3.32 |
    | boost R = 50 | 978 | 2.65 | 2 (2) | 2.16 | 3.43 |
    | boost R = 500 | 1157 | 2.41 | 2 (2) | 2.00 | 3.31 |
    | 1-ph bridge V_f = 0.7 | 40 | 2.33 | 3 (6) | 5.17 | 7.63 |
    | 1-ph bridge V_f = 0 | 39 | 2.37 | 3 (6) | 5.90 | 8.40 |
    | 3-ph bridge, C filter | 60 | 2.02 | 3 (5) | 3.98 | 6.46 |

    Max pivots per event (first LCP) are within D9 on every family
    that runs (the gate is D9 + 1). Pivots per event include the tie
    re-solves and widenings, D9's bracketed numbers; they are higher
    than D9's means because every event here re-poses at 100·h_e and
    1e4·h_e. Solves follow D9's count (one for q per LCP problem, one
    column per pivot): 0.8–3.5× the settle's rounds, but a settle round
    re-factors the new mask while the LCP's solves reuse the event's
    factor, so the counts do not compare cost. The three-phase overlap
    family does not run on dsed at all (the extractor rejects the
    all-six-ON mask: G_aa singular), so it is not measured. Wall per
    event is reported as whole-run wall / events (exact stepping
    included), median of 3 interleaved runs: `'lcp'` 0.9–2.6× the
    default; the per-decision time is not separated by any counter.
    Information, not a gate. → Reverse: n/a (measurement).

30. **A floating island's KCL is imposed exactly in the port problem, and
    a widened pass is posed in its candidate mode (fixes the Linux CI
    selector divergence; revisits #22 and #27).** GitHub CI (Linux,
    Eigen 3.4.0) selected a different mode from the prototype at two
    bridge1_vf0 events, and the leak-pin count changed with the
    platform (Mac vf0 3 / vf07 2, Linux arm64 vf07 3). Two rounding
    sources, measured:
    - *The island's common mode in the port factor.* `probes/island_rounding.py`
      poses the bridge's all-OFF companion at a consistent state and
      solves it in double and in mpmath (60 digits), h_e/T_ref 1e-12 …
      1e-4, tie none / 1 MΩ / 1 GΩ / 1 TΩ. Worst port-voltage error:
      history form 2.7e-3 … 60 V (it grows as 1/h_e); increment form
      (#22) 2e-11 … 2.3e-8 V, flat in h_e, the bound of #27
      (ε·|internal current|/G_tie, about tol_w = 1e-7 V here); the
      island's own impedance (a Z entry, 2.5e8 Ω) is wrong by 2.2e-5 …
      0.78 relative. Neither form is robust. With the island's KCL sum
      imposed exactly both forms give 2e-15 … 3.5e-14 V and the island
      impedance to 2.4e-16, at every h_e and tie. The sum must be taken
      from the boundary branches themselves: column sums of the
      assembled G keep the 1/R rounding of the leaks (1.4e-8 … 1.7e-8 V).
      Implementation (`NativeCircuitBuilderAdapter::port_islands_of_`,
      per mask): union-find over the nodes joining every element except
      OFF switches / diodes and resistors of ≤ 1 µS (ties: the builder's
      1 GΩ and user 1 MΩ); a component without ground, of ≥ 2 nodes, with
      a non-empty boundary is an island; any device kind the rule does
      not classify (controlled sources, transformers, nonlinear devices)
      disables it for the circuit, as does a user `b_extra_fn` (it can inject
      a net current into an island; fresh-context review). Sources join their nodes, so no source
      sits on an island's boundary and its KCL sum has no source term.
      After each solve J·s = f: σ = g·s − Σ_S f, s −= w·σ/(g·w),
      w = J⁻¹e_ref — one more back-substitution per island and port
      problem.
    - *The candidate's split read through the previous mode.* At a
      series-pair turn-off (D1 + D4 ON, both at a pA residual) the
      widened passes pivoted the ON-mode port matrix onto the all-OFF
      candidate: the 2×2 block has condition 4.5e11–5e11, and the pair's
      gaps came out ±0.507 V (×1) and ±3.6e-3 V (×100) where the
      all-OFF mask gives −9.77e-12 / −9.88e-8 V on both (`probes/pair_split.py`;
      the same numbers to 10 digits when the pivot is
      redone in mpmath from the double H: the information is lost in H,
      not in the pivot). A pass > 0 is now posed in the candidate mode
      (decided ports as decided, ties OFF) when the caller's port
      callback takes the mode (`std::is_invocable`; the scheduler and
      `_mode_select_at` do; a 3-argument callback keeps the old
      behaviour); hysteresis still holds only ports OFF before the event.
      Pass 0 is unchanged.
    Result: on bridge1_vf0 / vf07 the selected mode equals the
    prototype's at every event with no leak pins (were 2 / 2, and 3 with
    the history form); bridge3_cfilter keeps its 12 pins, one per
    turn-off (#13, structural). Rounding fuzz (20 random last-bit
    perturbations of each event state): the selection never changes on
    bridge1_vf0 / vf07 / bridge3_cfilter / bridge3_overlap (before: two
    bridge1_vf0 events, 0.0051 and 0.0251 s, changed mode); the
    prototype's own decisions are fuzz-stable on the same families (it
    is double precision; its decisions sit outside rounding, so it is
    not ported to mpmath). dsed runs of the bridges (V_f 0 / 0.7, and
    the 325 V bridge on a 1 MΩ tie that chattered on trbdf2 under Linux)
    with every component perturbed at 1e-15: one mode sequence over 21
    runs, the bus within 2.2e-11 of pwl at dt 1e-7 / 5e-8. Bit identity:
    golden 21/21, `bit_identity.py` 36/36, `survey_bit_identity.py` 81
    identical + the 9 settle-only refusals unchanged (the engine's judge
    had already overruled those pins; the trajectories never moved).
    Tests: `test_floating_island_rounding.py`;
    `test_mode_selector.py::LEAK_PINS` keeps only bridge3_cfilter. Not
    removed: #27's refusal where the factor itself is numerically
    singular (1 TΩ ties, h_e ≤ 1e-10·T_ref: no LU to correct). → Reverse:
    drop the `fix` calls in `diode_port_problem_full` and the
    anchored callbacks (each half alone is measurable with the probes).

31. **The selector's probes stop at the next time event (closes the
    first risk of #28).** The judge's probes and `first_departure_` used
    to propagate up to 12 800·h_e with the gates and the source piece
    frozen at t. Each probe is now capped at `next_time_event_(t)`: the
    next edge the switch function announces, or the next source corner,
    else the run's end. An edge within `near_time` of t is the one just
    landed, so the edge after it is used. When the mode holds up to the
    cap, `first_departure_` returns the time event itself, so the
    widening (#24) never looks past a gate edge or a source corner.
    Before, it returned +∞ there.
    - **No edge oracle.** A switch function without `next_edge_after`
      adds no cap. Its scheduler adapter (`PySwitchFnSSM`, `PySwitchFn`)
      answers `next_edge_after` with the dt_max/10 poll boundary of
      `EdgeSearch`, which is not an edge, and caches its search. The
      adapters now say so through `has_edge_oracle()`, an optional member
      of the scheduler's SwitchFn contract. A type without it is trusted.
    - **Measured failure without that rule.** Capping at the poll
      boundary brought #24's defect back: the bridge bank released a
      diode early again, 0.128 V off pwl
      (`test_a_widened_pass_does_not_release_a_diode_before_its_own_turn_off[lcp]`).
    - **Bit identity.** `survey_bit_identity.py` against the step-2b
      build: 81 trajectories identical, plus the 9 settle-only refusals
      unchanged (same t, same violation). Golden ALL IDENTICAL;
      `bit_identity.py` 36/36 default and shadow (pwl / trbdf2 do not
      use the selector).
    - **Interface.** `ModeSelector`'s public interface is unchanged. Only
      the value its `horizon` callback can return on the dsed scheduler
      changed: finite at a time event.
    - **Tests.** Rounding fuzz in `test_probe_horizon.py`: a DCM buck
      whose diode turns off a few µs before each gate edge, 21 runs with
      every component perturbed at 1e-15, default and `'lcp'`, gives one
      mode sequence (ptp of the output 1.5e-13 V on 17.1 V).
    - **Reverse.** Drop the `cap` lines in `judge_` and
      `first_departure_`.

32. **The singular port factor on a floating island is a typed refusal
    (#27).** `diode_port_problem_full` solves through `port_solve_`.
    When `solve_at` fails "numerically singular" and the mask has a
    floating island, the failure becomes
    `pulsim.UnsupportedError(engine='dsed', feature='floating_island',
    device=<island node>, kind='Node')`. The node is the island node
    named in the factor's diagnosis, else the island's reference node.
    The message keeps the factor's text and names the remedies: a
    smaller tie resistance, or engine 'pwl' / 'trbdf2'. Any other failure
    passes unchanged.
    - **Why typed.** Before, it reached Python as a `RuntimeError`, and
      callers that try the next bridge on `RuntimeError` could take it
      for an extraction failure.
    - **Tests.** `test_port_factor_beyond_the_bound_refuses_instead_of_rounding`
      runs on 'dsed' and 'exact' alike (1 TΩ ties, 2 mF), with
      `engine == 'dsed'` and `feature == 'floating_island'`.
      `exact_triage.cause()` names the cause.
    - **Reverse.** Call `cache_.solve_at` directly again.

33. **Fresh-context review (2026-11-18) of the exact-engine steps.** A
    read-only reviewer (opus, medium) read 98225161 … e9a10fe7. It found
    no change to the pwl / trbdf2 paths, and the projection algebra,
    dW ≥ 0, the LLT coupling path and the typed island refusal sound.
    **Fixed:**
    - **Undone projections.** Records of a projection the scheduler
      undid (`x = shadow_x_` in the guard's repair and in the settle-cap
      path) are dropped (`truncate_reinit_log`). Before, a repaired event
      listed a record whose λ and dW never happened.
    - **#31's skip rule.** An edge within `near_time` of t is skipped
      only when it is the edge just fired (`last_time_event_t_`, 0 at
      the start). Before, a predicate located a few ulps before an
      unfired gate edge probed a whole period past it.
    - **`judge_` with no room before the event.** It returns −1 (not
      judged) instead of 1 (consistent).
    - **The island refusal's node name.** It now matches the whole name
      ("n" no longer matches "node n1").
    - **The auto scheduler's numeric paths.** A gate edge that projects
      a dependent state keeps its left limit, only when x moved, so
      nothing else changes.
    - **Periodic steady state.** A constrained mode is refused by name
      (feature `dependent_states`). The period map has no Jacobian of
      the projection, and K x = k gives a multiplier of exactly 1.
    - **User injection on a constraint.** A user `b_extra_fn` on a
      constrained mode is refused (feature `extraction`). The flow keeps
      K ẋ = 0, so the injection would break K x = k unseen.
    - **Tests.** `test_probe_horizon.py` says that it is the fuzz of the
      decision and does not show the cap firing.

    **Recorded, not fixed:**
    - Records follow the eigen-directions of KE⁻¹Kᵀ. Two identical
      independent loops (a symmetric split link) give a degenerate
      eigenvalue, and the records mix the loops. The sum is exact.
    - `kind` can be "mixed".
    - The selector judges a candidate from the unprojected state
      (already open under dependent states).
    - The structural cond₁ cut and the general SVD tolerance differ by
      up to a factor of n.
    - `fast_t_` is not cleared per `simulate()` (latent: one simulator
      per call).
    - `test_dsed_auto_integrator` takes its event time from the engine.
    - `with_right_limits` extends only times, states and switch rows.
    - Found while trying to make the cap fire: a gated single-phase
      bridge (100 V sine, 100 µF ∥ 100 Ω bus, a 10 kHz switch to 5 Ω)
      fails on `mode_selection='lcp'` with D1 OFF and forward-biased by
      0.314 V at t = 1e-5 s. It fails identically with the cap disabled,
      so the cap is not the cause. The default selection runs it with
      2 repairs.

    → Reverse: each fix is local (the named function).

34. **The dsed guard judges what the projection skips; ties the LCP leaves
    are released; a settle mode the extraction cannot pose goes to the
    LCP (2026-11-18, exact-engine session 6).** Question: why did three
    runs come out wrong or refused with the guard on? → Options taken,
    each in `dsed/scheduler.hpp`:
    - **Held-state judge.** When the settled mode is consistent from the
      projected state, it is judged again from the held state (constraint
      re-initialised, no slow projection). The forward converter kept
      D_rect ON at gate-off: consistent at t+ and after the projection,
      which drained L_o (2.7 A) through 2 MΩ of g_off in 23 ps. D_fw broke
      its law only inside that skipped transient.
    - **Impulsive-record trigger.** If the settled mode needs a cut-set or
      capacitor-loop re-initialisation, the LCP confirms or repairs: the
      value law cannot see a diode's bias there. A g_off = 0 freewheel
      diode stayed OFF and the switch cut the inductor (ΔW = ½·L·i²) at
      every gate-off.
    - **Re-settle after the LCP's projection.** Any diode whose value law
      the projection reverses beyond the zero band is flipped, then the
      state is projected again (at most four rounds; ties untouched). The
      repaired forward converter left D_rect forward-biased by the
      freewheel drop (0.0137 V) for the whole off interval. A first
      version re-ran the settle cascade and cycled 64 rounds on a bridge
      at rest (rounding fuzz, 14 of 21 runs). A flip needs a violation
      on the circuit's scale, 1e-6 of its sources and drops (a held node can sit at MV behind g_off). It
      is then confirmed on the OFF-mode trajectory, as the settle confirms
      one. At a zero crossing the LCP's companion decides. The forward
      converter's rectifier is off by 0.0137 V. With the zero band, and
      then with the LCP's own band (1e-9·vscale), a voltage doubler's D2
      chattered 32 times: the LCP put it ON at −1.05e-8 V and at
      −2.9e-8 V, and the flip took it OFF again. That band applies to ON
      diodes only. An OFF diode past its threshold sits on its predicate's
      event side, so no event would ever turn it ON; it keeps the floored
      zero band. With the wide band on both, a tied bridge (V_f = 0.7,
      1 MΩ tie) was left with D1 OFF 3e-7 V above V_f after the guard's
      second repair, and D1 stayed OFF while forward-biased by 1.1 V
      (rounding fuzz: 21 of 21 runs refused by the Python check;
      `test_a_tied_bridge_with_a_forward_drop_conducts_after_the_guard_repairs`).
    - **`release_band_ties_`.** A diode the LCP leaves OFF inside the
      zero band is decided by the settle's look-ahead (`zero_band_on_`).
      The gated bridge from rest had a pin holding D4 ON and left D1 OFF
      with its signal rising from exactly 0. The predicate starts on its
      event side and never fires, so D1 was OFF and forward-biased by
      0.314 V (the open item in #33). Its band is at least 1e-12 of
      the circuit's voltage scale (sources included). From rest every
      node is at 0 V, so `zero_band_tol_` is 0, and a rounding-level
      look-ahead turned D2 of a tied bridge ON (rounding fuzz, 11 of 21
      perturbed runs).
    - **Extraction failure in the settle.** With the guard on, it is
      arbitrated like a settle cap. A g_off = 0 series diode behind the
      freewheel turned OFF after the cut-set and left its node with no
      conductance at all (G_aa singular, a RuntimeError).
    - **The Python check.** `check_diode_modes` uses the engine's zero
      band (1e-12 of the largest node voltage or drop), not an absolute
      1e-12 V. The phase-shift full bridge starts at 5e-15 V across an
      OFF diode. A g_off = 0 diode's OFF voltage is read from its nodes
      (it was 0/0).

    Tests: `test_exact_guard_transient.py`. Moved: on the bridge behind an
    ideal transformer (`test_mode_passivity.py`), D2 is ON from the 20 ms
    repair carrying down to −6.4e-8 A (−6.4e-11 V, inside the 1e-10 V zero
    band); the end bus moved 31.876241227679 → 31.876241227676 V (pwl at
    1e-7: 31.876241231725). The test's absolute −1e-9 A bound became the
    zero band.

    **Fresh-context review (opus, medium, read-only) of this diff.**
    Fixed:
    - The re-settle now keeps the records of the final mode only,
      re-initialised once from the held state (it double-counted ΔW).
    - A fifth flip refuses (`consistent_mode`) instead of continuing
      unchecked.
    - The re-settle uses the same floored band as the release.
    - The extraction catch matches "G_aa is singular" only.
    - The held judge runs only on a judged-consistent event (`c == 1`),
      so `c < 0` stays unchecked.
    - The `past` test in `next_time_event_` keeps its 1e-12 s floor; only
      the run-end tie is ulps.
    - The joint island solve needs rcond > 1e3·ε.
    - The Python check uses a per-sample band and survives missing
      states.
    - A run-end test with t_end built as an accumulated sum.

    Left:
    - An extraction failure in a mode chosen by the LCP still escapes as
      a RuntimeError, not a named refusal (unchanged from before).
    - Releases after the LCP have no counter in the report.
    - Found after the review: the judge's 1e4·h_e probe (2e-5 s at
      h_e = 2e-9 s) reaches past the mode's own next crossing. On the tied
      bridge it calls D4's regular turn-on 6.9 µs later a violation, and
      the guard repairs 4 events per run that need none. The result is
      right (the bus matches across selections); the cost is LCP calls.

    **Final review (opus, medium, read-only).** Fixed: the Python check
    read a reduced state as node voltages (now only with
    `has_full_states`); the phase-shift full bridge test runs 2e-5 s (the
    breach was at t = 0); a test indexed D1 as switch 0; the gate row
    names the bit-identity commands; the survey row points to the recount.
    Left, with reasons:
    - The re-settle's ON band (1e-6·scale, a voltage) lets an ON diode
      keep a reverse current up to g_on·1e-6·scale (0.1 A at 1e3 S, 100 V)
      when the look-ahead does not confirm the flip. The doubler needed
      more than the LCP's 1e-9·vscale; a current-based band was not
      measured. The Python check (rel 1e-3 of the peak current) refuses
      such a run; a C++ caller has no such net.
    - The run-end tie is ulps only. An edge a few ulps more than 8ε·t_end
      before the end takes a sliver step, and the last sample reads the
      new gate state. Continuous states move by rounding only.
    - An impulsive-record LCP call has no counter of its own (it is counted
      as a repair, with no diode named).
    - `release_band_ties_` runs after LCP decisions only. When the LCP
      confirms the settle, the settle's own `zero_band_on_` has already
      decided its band ties.
    - Within one re-settle pass later diodes are read under the mask from
      before the pass (Jacobi); the next pass sees the flips.

    → Reverse: each block is local to its function.

35. **The diode-law check is in the kernel; the resettle band stays a voltage
    band (2026-11-18).**
    - `PEDSimulator::check_diode_law` runs at the end of every projected
      `simulate()`. It applies the same rule that python's
      `check_diode_modes` used, over every stored sample under its own mask.
      It throws `DiodeLawViolation`, which Python maps to the typed
      `DiodeModeInconsistentError` (`.device`, `.t_failed`).
      `run_ped_native_builder(diode_law_rel=…)` sets the threshold; 0 turns
      it off.
    - Unprojected runs are not checked. A period map
      (`periodic_steady_state`, the orbit kernel) starts from Newton trial
      states and is judged by its own residual. Checked there, the
      zero-band boost failed on one event sample (-0.57 A at 10 µs).
    - The kernel check reaches callers the Python check never saw.
    - A per-state reverse-current bound for ON diodes was tried twice and
      failed both times:
      - **The LCP's own tol_i.** Its tol_w·C_max/h_e term is about 5 A at
        h_e = 2e-12 s on the 20 µs flyback. Under `mode_selection='lcp'` it
        kept Drect ON through -1.3 A over 540 samples, and the check caught
        it.
      - **1e-6·iscale.** The doubler's D2 chattered 32 times again, and the
        fuzz bridge1 went from 11 to 13 events.
    - The band therefore stays 1e-6 of the circuit's voltage scale. For an
      ON diode, current and voltage differ only by g_on, so a current
      bound is the same rule with a different scale.
    - The fuzz (12 configs × 21 runs) is unchanged: 0 errors and one mode
      sequence per config. The doubler takes 19 events on both selections.

    → Reverse: drop the `check_diode_law` call in `simulate()`.

## Slice 4: the fixed engine (2026-11-13 … 2026-11-17)

Numbered F1, F2, … so they do not collide with #22–#33 of
`feat/core-a-complementarity` (written in parallel on dsed, merged here
2026-11-18 through `feat/core-integration`). The 2026-11-13
work in progress recorded its port model as "22."; F1 replaces it.

F1. **The pwl port model is the site's own system, solved directly, with
    every floating island's KCL imposed exactly (revises the WIP's
    "22." premise; the idea of #30, re-implemented for pwl).** Question: at which
    discretisation, and in which form, does a `pwl` decision site pose
    its LCP? → Option taken: pass 0 is the site's own linear system
    `J(mask₀, dt)·s = −(b_c + b_extra)` — the trapezoidal step at `dt`,
    a restart stage on the factor of `2γh` with its backward-Euler
    history, a split sub-step at `dt₂`, the static step at `dt = 0` —
    solved through the cache's factor of the settle's first mask
    (`cache.solve_at(mask₀, dt, b_extra)`: the very solve the settle's
    first round makes; on the static path the engine solves through its
    segment, the port model through the dt = 0 entry of the same
    matrix), so the LCP and the settle answer the same discrete
    question. After each solve, every floating island (nodes
    joined by capacitors, inductors, sources, ON switches / diodes and
    resistors > 1 mS, tied to the rest only through OFF switches /
    diodes and resistors ≤ 1 mS) gets its KCL sum imposed exactly:
    `σ = g·s − Σ_S f`, `s −= w·σ/(g·w)`, `w = J⁻¹e_ref`, with `g` the
    island's summed row from its boundary branches alone and `Σ_S f` the
    exact (Neumaier) sum of the site's right-hand side over the island's
    rows (so a user `b_extra_fn` injection is honoured, unlike #30's
    analytic zero, which needed #30's follow-up refusal). One more
    back-substitution per island and site; several islands are corrected
    jointly, `K·α = σ` with `K(m, n) = g_m·w_n`: K is the identity in
    exact arithmetic (disjoint islands, `g_m` sums J's rows over `S_m`),
    but behind a 1e7 Ω tie its off-diagonal rounding left two buses
    joined by 1 MΩ 6.5e-9 V off (u) and 4.3e-9 relative (Z) when they
    were corrected one after another, as the dsed adapter does (#30);
    jointly: within the 1e-10 V bound; disabled for a circuit with a
    device kind the rule does not classify (controlled sources,
    transformers, Newton devices). The WIP's increment form
    (`J·δ = −(b_c + b_extra + J·x₀)`, `u = v(x₀) + v(δ)`) is dropped: it
    is no more accurate than the direct solve (table).
    → Evidence (Catch2 `[pwl_ports]`, floating-bus rectifier 100 V,
    1 mF ‖ 50 Ω, both diodes OFF, tie 1e4 … 1e9 Ω, sub-step `f·dt`,
    dt = 10 µs; reference: the same system assembled and solved in
    double-double arithmetic (~32 digits; `long double` is `double` on
    arm64, so the previous "long-double" reference — and the f = 1e-3
    numbers quoted in the wind-down — were double-precision LU against
    double-precision LU); worst |u − u_ref| over both ports):

    | tie Ω | f | direct cache solve | increment form (WIP) | direct + island KCL |
    |---|---|---|---|---|
    | 1e4 | 1 … 1e-3 | 1.2e-9 … 3.1e-6 | 8.0e-9 … 2.1e-5 | ≤ 6.0e-15 |
    | 1e6 | 1 … 1e-3 | 6.7e-7 … 5.2e-4 | 2.8e-6 … 8.0e-4 | ≤ 7.9e-15 |
    | 1e7 | 1 … 1e-3 | 1.8e-6 … 4.0e-3 | 1.1e-5 … 1.5e-2 | ≤ 1.1e-14 |
    | 1e9 | 1 … 1e-3 | 3.4e-4 … 3.2e-1 | 1.5e-4 … 4.3e-2 | ≤ 9.9e-15 |

    Neither form is accurate on an island; the form matters less than
    the island's common mode (the dsed finding of #30 holds on pwl). The
    test asserts ≤ 1e-10 V on u and ≤ 1e-12 relative on Z at every tie,
    f ∈ {1, 0.5, 0.1, 0.01, 0.001} and both an island and a grounded
    mask, and on two buses joined by 1 MΩ (ties 1e5 … 1e9 Ω). The engine's own settle solve is NOT corrected (it is the
    trajectory; changing it changes every floating-bus default run):
    the first column is the rounding the pwl settle itself decides on
    (KNOWN_LIMITATIONS). → Reverse: drop the `fix_` calls in
    `PwlModePorts::site`. Duplicated from the dsed adapter
    (`NativeCircuitBuilderAdapter::port_islands_of_`, c4255226): the
    island classification and the correction formula; to unify in a
    shared `pwl/port_islands.hpp` once both branches are integrated.

F2. **On pwl every selector pass, the tie widenings included, is posed
    on the site's own step.** Question: what does the port callback
    return for the selector's 100·h and 1e4·h tie passes on the fixed
    engine? → The WIP posed them as backward Euler over 100·dt and
    1e4·dt from the step start (0.1 s = five 50 Hz cycles at dt = 10 µs)
    with the sources frozen. Measured on the single-phase bridge
    (100 V, 50 Hz, 1 mF ‖ 100 Ω, V_f = 0, bus on a 1 GΩ tie, dt = 10 µs,
    40 ms, standalone C++ driver on run_transient): 'lcp' ended at
    p − n = 0.848 V (settle 95.171 V; trbdf2 95.1711166 V) with 990
    sites whose selected mode its own solve violated, and 'shadow'
    reported 846 disagreements. At the first wrong site (t = 12.14 ms,
    all OFF, bus at 93.2 V, source at −62 V) D2 leaks 5e-10 A forward —
    a tie at the site's step — and the widened passes (bus discharged
    over 0.1 s) turned D2 AND D3 on: the port model itself predicted
    −4410 A for that mode, matching the solve (−4410.07 A), so the model
    was right and the look-ahead wrong. The dsed band (#3.2) is
    h_e = 1e-7·T_ref, where 1e4·h_e is still a sliver of the period; on
    pwl the site's step IS the decision horizon (the next site is one
    step away). → Option taken: the callback returns the site's own
    (Z, u) at every pass (computed once per site); a tie left after the
    passes goes OFF unless it pins an island and the engine's judge
    rejects the all-OFF mode (the selector's own rule). The widened
    backward-Euler model (`PwlModePorts::widened`) is deleted. The
    selector-side remedy on feat/core-a-complementarity (#24: a widened
    pass stops short of the decided mode's next event) is not on this
    branch; it would not help here, the pass ends five cycles out.
    → Evidence: see the survey (F3). → Reverse: restore `widened` and
    the h ≠ h_site branch of the callback.

F3. **What the shadow found on pwl, and what the guard repairs.**
    Question: where do the settle and the LCP disagree on the fixed
    engine, and who is right? → Measured over 15 circuits × 3 configs
    (`probes/pwl_shadow_survey.py` / `.out`: buck at rest, DCM buck
    V_th = 0 and 1e-2, boost 50 / 500 Ω V_th = 0, half-wave RL, the
    single-phase bridges V_f = 0 / 0.7, the three-phase overlap and
    C-filter bridges, L·(1 ± δ) × 6, the 5- and 10-bridge banks with
    0.2 mH lines); each disagreement judged by the engine's law on the
    site's solve under both modes. No disagreement at all on the
    converters, the half-wave rectifier, the overlap bridge and the
    banks; 'lcp' is bit-identical to the default there. On the
    single-phase bridges 505–567 (V_f = 0.7) and 21–47 (V_f = 0)
    disagreements, nearly all "both" (a diode at the leak current, both
    labels consistent; the waveforms agree to 3.1e-11 V); the LCP alone
    right at 2 sites per config of the V_f = 0 bridge (pwl, restart),
    the settle alone right at 1–27 sites (the LCP's choice violates the
    raw, uncorrected solve by ≤ 3e-4 V — the island rounding of F1, the
    same reason 'lcp' counts 3–87 `inconsistent` sites there); the
    three-phase C-filter bridge 1 "both". The settle ended without a
    fixed point 25–43 times on the V_f = 0 bridge, nowhere else; the
    guard repaired 2 of them in the pwl and restart configs (D1 at
    105.12 / 125.12 ms, 9.9e-7 V; D2 at 115.12 / 175.12 ms, 9.1e-4 V);
    old → new: pwl, max |Δ(p − n)| 4.5e-13 V, end 95.171220828299 V
    unchanged; restart, max |Δ(p − n)| 7.07e-3 V near 185 ms, end
    95.177877798615 V unchanged, distance to trbdf2 over 175–190 ms
    7.099e-3 → 7.098e-3 V. Every other default run is bit-identical.
    The restart and split runs of the V_f = 0 bridge settle 6.8e-3 /
    4.5e-3 V off trbdf2 (95.1711166 V) where 'lcp' lands within
    3.1e-5 / 4.6e-7 V: a converged settle decided on the island's
    rounding, which the guard (it judges breaches only) cannot see. →
    Option taken: the guard stays breach-only (a converged settle is
    consistent with its own solve by construction; judging it on the
    corrected model would move every floating-bus default run); 'lcp'
    stays opt-in on pwl. → Rounding fuzz (20 last-bit perturbations of
    C and R): one waveform within 2.7e-11 V on every bridge, one mode
    sequence on the three-phase bridge; on the single-phase bridges ≤ 6
    of 4001 samples label a diode differently while every diode carries
    < 1e-7 A (ties). → Found on the way (engine, not changed here): a
    restart stage or split sub-step entered with the previous stage's
    mask cycle never solves — `mask_cycle` is kept per outer step on
    purpose (breach reporting), and `run_event_iteration` breaks on it
    before its first round. The shadow and the guard skip such a site
    (they read an empty settled mode before; the review found it in two
    survey rows). 'shadow' leaves the trajectory bit-identical but not
    the cache counters: its judge solves candidate masks through the
    cache (event entries, restart factorizations, segment searches
    move). → Reverse: `_PWL_MODE_GUARD = False`.

F4. **Guard counters on pwl follow dsed's names; a site judges only its
    own breach (2026-11-18, merge of #24/#25 and the final review).**
    `mode_guard['settle_caps']` counts the settles the guard judged (round
    budget hit, or a mask cycle found at this site), `mode_guard['lcp']`
    nests the guard's LCP counters (the flat keys stay), `capped` counts
    tie passes shortened to the mode's next event. The outer step's
    `mask_cycle` survives its sub-steps and restart stages on purpose
    (one breach per outer step); the guard read it as the site's own,
    so a later sub-step re-counted it and, on repairing its own breach,
    cleared the earlier unrepaired one from `event_iteration_breaches`.
    Each site now remembers the cycle it was entered with and restores
    it after a repair. The 54-run shadow survey is unchanged (every
    value column identical; only wall times moved). → Reverse: the
    `cycle_in` lines in `run_transient.hpp`.

## Ideal switch 6 (2026-11-18)

F5. **`mode_selection='auto'`: the value the release flips to.** A
    literal `'lcp'` default would raise wherever it refuses today
    (migration audit F5). `'auto'` resolves before the run: `'lcp'` where
    it applies, the settle (`None`) where `'lcp'` would refuse — no PWL
    diode, a gated device, a Newton device (`pwl::lcp_circuit_refusal`, the
    circuit half of run_transient's setup refusals, bound as
    `_lcp_circuit_refusal`), `engine='trbdf2'` (no hook yet),
    `sensitivities=`, `max_event_iterations=0`. The record
    `result.diagnostics['mode_selection_auto'] = {requested, chosen,
    reason}` is kept on every path; a warning only for
    `max_event_iterations=0` (the caller asked for frozen modes). The
    circuit reasons, trbdf2, `max_event_iterations=0` and `sensitivities=`
    are tested (`test_mode_auto.py`; the circuit ones against the explicit
    `'lcp'` refusal — the predicate is duplicated, not shared: the loop
    files are frozen). The dsed "integrator other than rk45" branch is
    defensive: the dispatcher forces rk45 whenever diodes exist. Not handled: a failure of the LCP during the run (a
    secondary ray, an ideal loop the settle would release) raises under
    `'auto'` as under `'lcp'`; catching it would mean re-running a stateful
    `switch_fn`. A per-site fallback in `mode_lcp_site` is a loop edit
    (listed). The C++ `SimulationOptions::mode_selection` keeps 0/1/2;
    `'auto'` is a Python run option (for `sim::kRunOptionTable` at the
    merge). → Reverse: the `'auto'` branches in `simulate()` and the dsed
    dispatch.

F6. **`'lcp'` cost in the tie band: the port matrix is built lazily.**
    `PwlModePorts::correct()` (the island KCL on an engine solve) needs the
    island correction of its (mask, dt) only, but went through `entry_()`,
    which also built the k-column port matrix Z: one solve per port at
    every new (mask, dt), split sub-steps included. Z is now built on the
    first `site()` of the entry; `correct()` prepares the correction only.
    Same solves in the same order for every Z that is used, so the states
    are the same bits (`lcp_cost_gate.py --compare`). Not done: a Lemke
    warm start from the previous site's basis and a reuse of Z's
    factorization across sites (a warm start must not change the decision
    on a degenerate tie, which needs its own test). → Reverse: `z_ready`
    and `build_z_` in `pwl/mode_ports.hpp`.

## Group 6 on trbdf2 (2026-11-29, feat/core-complementarity-group6)

F7. **`'lcp'` on trbdf2: no settle round, one LCP per event instant.**
    Branch DECISIONS #47 ran each zero-time cascade's settle first and
    posed the LCP only where its answer was not quiet; `settle_rounds_total`
    read 0 on trbdf2 because it was not counted. Now, under `'lcp'` only,
    a cascade round never flips a bit (`cascade_flip`): the cascade is the
    site's one probe under the mode before the instant (bits0), and the
    site keeps that mode when its crossing signals are clear of the quiet
    band (then it is the LCP's nondegenerate solution) and applies the
    LCP's mode otherwise. A diode landing marks the instant only: its sign
    flip is undone and the site poses from the landing's bits; the landing
    probes (h_probe_floor, then dt_floor) are skipped. The selected mode is
    judged on its probe with the floating islands' KCL imposed first, as
    the quiet test reads it (the uncorrected judge called a floating
    bridge's mode inconsistent on its round-off common mode). The chatter
    guard's give-up (3 re-decisions at one t) is trbdf2's mask cycle and is
    counted in `mask_cycles` under `'lcp'` / `'shadow'`. The default path
    is untouched (`mode_selection == 0` evaluates the same calls in the
    same order). A selected mode its own probe violates is counted
    `inconsistent` and then settled from (flips counted in
    `settle_rounds_total`; measured 0 flips on every cell below).
    Measured (`python/tests/test_mode_trbdf2.py`, 0.2 s bridges / 400 T
    converters): the 6.2 list, the V_th = 0.5 V half-wave rectifier and the
    banded DCM buck run with settle_rounds_total = mask_cycles = 0; the
    banded buck equals the default within 1e-9 on every state. Bridges:
    end value within the default's error (bridge1 V_f=0 -2.53e-7 V vs
    default +4.74e-7; V_f=0.7 +4.02e-7 vs +4.31e-7; three-phase equal), BUT
    the floating single-phase bridges chatter under 'lcp': 75 / 51
    commutations in 0.2 s against the default's 22 / 24, chatter give-ups
    1 / 9, inconsistent 5 / 1 (three-phase: 120 = 120, inconsistent 1).
    #47's settle-first had 0 inconsistent there. Not diagnosed; my guess
    (unverified): the femtosecond probe cannot decide the floating rail's
    common mode, the gauge of task 7.1. Pinned as a strict xfail
    (`test_lcp_bridges_on_trbdf2_commutate_as_the_default`). 6.3 stays open
    on trbdf2 until it passes. → Reverse: `cascade_flip` → `decide_probe`,
    drop the landing branch, the fallback and the island-corrected judge.

F8. **F7's one-LCP form on trbdf2 reverted; the settle rounds are counted.**
    Diagnosis (single-phase bridge, V_f = 0, 'lcp', 0.2 s; instrumented
    `mode_site`): the extra commutations are not round-off flips of one
    decision but a second mode at every capacitor-charging peak. When the
    series pair's current (D1 + D4) crosses zero, the LCP from 1001 returns
    1000 or 0001: one diode OFF, its partner ON carrying only leak-scale
    current (5.6e-9 to 6.2e-8 A, the other OFF diodes' g_off = 1e-9 S
    currents plus the probe's C/h dynamics), its gap 0. Both 1000 and 0000
    are complementary there: the ON partner only pins the floating rail's
    common mode (v_p + v_n jumps from v_C-centred-on-a to the leak-set
    value). Recorded masks: the default goes 1001 → 0000 at the peak (once in
    three peaks 1001 → 1000 → 0000); F7 went 1001 → 1000 → 0000 every peak,
    the 1000 held 0.6 ms (three steps of 2e-4 s), and at shorter runs swapped
    1000 ↔ 0001 at consecutive sites 1e-8 s apart before reaching 0000. So
    it is a gauge effect (which partner pins the floating rail is decided by
    its undetermined common mode), not the probe step amplifying round-off
    and not stale bits. The "inconsistent" instants are the same thing: the
    ON partner's current read on the 2e-9 s probe is round-off
    (−7.4e-9 A = 1e3 S × −7.4e-12 V, ~500 ulp of 100 V on a matrix with
    1e3, C/h = 5e5 and 1e-9 S) against the judge's tol·iscale = 1e-9 A.
    Fixing it needs the selector to release a decided-ON port whose current
    only pins an island when all-OFF is consistent (the leak-pin rule today
    arbitrates only remaining ties), i.e. task 7.1, in the shared
    ModeSelector (moves pwl 'lcp' cells), and the bridge exit metric reads
    `commutation_events`, which the default does not fill at cascade turn-ons
    (default 7 events in 0.06 s for 13 mask changes): equality there is not
    a physics test. Both exceed this slice's budget.
    Reverted (forward edit): `cascade_flip` calls `decide_probe` again and
    counts each flipping round in `settle_rounds_total` under 'lcp' (it read
    a false 0); the landing branch, the inconsistent-mode fallback and the
    island-corrected judge are gone; the chatter guard's give-up is still
    counted in `mask_cycles` under 'lcp' / 'shadow'. Measured after the
    revert (0.2 s): bridge1 V_f=0 40 commutations (default 22), inconsistent
    0, give-ups 0, settle rounds 21; V_f=0.7 41 (24), 0, 0, 20; three-phase
    134 (120), inconsistent 5, give-ups 19, settle rounds 224. 6.2 list:
    settle rounds 535-803, LCP solved at 0-4 sites per run (the rest quiet).
    6.3 and 6.4 stay open on trbdf2; the strict xfail now names these
    numbers. → Reinstate F7 only together with the release rule above.

F9. **Gauge release (task 7.1, conductance form) and F7 re-applied on trbdf2.**
    Rule (shared `ModeSelector::select`, `gauge_release`, set for 'lcp' only;
    the default's guard, 'shadow' and dsed decide as before): after the
    passes and the D5 pins, an ON port j is released when (a) it is not on
    an island in the selected mode, (b) with j OFF its terminal is on an
    island whose links to the rest are leaks only — OFF diodes / switches and
    resistors at or below the ports' largest g_off (`PwlModePorts::
    pins_island`) — so by KCL j's current IS those leaks' current (no
    threshold: topology decides), and (c) the mode without j passes the
    engine's judge on its solve with the islands' KCL imposed (a bare factor
    rounds the released island's common mode). Ideal ports (g_off = 0) are
    excluded: D10's centre-of-interval convention is not built.
    Worked example (single-phase bridge, V_f = 0, 0.2 s, trbdf2 'lcp'): at a
    charging peak the LCP from 1001 returns 1000; D1 alone links {p, n} to
    the AC side, its 5.6e-9..6.2e-8 A is the three OFF diodes' leak, 0000
    is consistent: released (20 releases per run). With equal g_off the
    leak divider puts the rail's common mode at the AC side's, the centre
    of the interval the four OFF gaps allow.
    F7's engine part re-applied on top (cascade rounds never flip under
    'lcp'; the landing marks the instant; an inconsistent selected mode is
    settled from, its flips counted). Mask changes in 0.2 s (default → 'lcp'):
    bridge1 V_f=0 42 → 40, V_f=0.7 43 → 40 (the default's extra changes are
    its 1000 / 0010 gauge pins, each held 0.6 ms; the rest of the sequence
    is equal), three-phase 121 → 121 (same sequence); settle rounds 0, mask
    cycles 0 on all three; inconsistent 0 / 0 / 1 (three-phase: one, not
    diagnosed). The 6.2 list: settle rounds 0, inconsistent 0, within the
    default's error. Hysteresis rectifier: the LCP now decides the V_th band
    (2 releases). Settle-round counting reads each cascade's SettleReport
    inside `mode_site` (after the default's early return).
    Open: the three-phase inconsistent instant; dsed wiring; ideal-form
    centre and `diagnostics['gauge_nodes']`; 7.2. Gates not yet run on this.

F10. **F9 gated; review corrections; the three-phase instant is judge round-off.**
    Corrections to F9's wording (fresh-context review): (1) the release is
    set by `mode_selection == 2`, and `'auto'` resolves to `'lcp'` on pwl
    and dsed (`_resolve_mode_auto`), so `'auto'` on pwl runs it too; the
    default, `'shadow'` and the default pwl guard never set the flag. (2)
    "No threshold" means no tuned constant: the leak class is every
    resistor or OFF device at or below the largest `g_off` of the circuit's
    ports, so one port with a large `g_off` widens it for all; the released
    mode's judge (b) is what stops a wrong release then. (3) Under `'lcp'`
    a settle by sign still exists as the counted fallback of an instant the
    LCP cannot decide: its selected mode fails its own probe
    (`inconsistent`) or, new here, its pose is singular (`errors`; before,
    that instant stayed undecided at the cascade's start bits). (4) A
    diode event under `'lcp'` read two probes (h_probe_floor, then
    dt_floor) and posed the site on the second; the first is now skipped
    under `'lcp'` (no round flips, nothing read it), so an event is one
    probe and one LCP.
    The three-phase bridge's one inconsistent instant (t = 0.0705002 s,
    0.2 s run, trbdf2 'lcp', measured with a temporary trace): the bridge
    enters DCM, Dtb and Dbc stop together (same series current); the LCP
    from 001001 returns 001000 (Dtb alone pins the floating {p, n}). Dtb's
    current on the 1.81e-10 s probe reads −1.37e-7 A against the judge's
    limit tol · iscale = 1e-9 · 5 A = 5e-9 A. The other pin, 000001, reads
    −1.51e-7 A; all OFF (000000, islands' KCL imposed) has Dtb forward by
    7.82 V, so (b) refuses the release. Both single-pin modes reading a
    reverse current is impossible in this linear network: if pinning Dtb
    lifts the rail above its leak equilibrium (it does: all-OFF puts Dtb
    7.8 V forward), the six g_off = 1e-9 S leaks draw a FORWARD pin current
    of order 6e-9 S · 7.8 V ≈ 5e-8 A. The reading is the probe's right-hand
    side round-off: the capacitor's companion term is (C/h) · v ≈
    (1e-3 / 1.81e-10) · 170 V ≈ 9e8 A, and eps · 9e8 A ≈ 2e-7 A, which
    divided by g_on = 1e3 S gives the 1.37e-10 V the diode's voltage reads
    below V_f. So the selected mode is the physical one and the judge's
    absolute limit is below the solve's own resolution on nanosecond probes
    of a stiff C filter. The fallback settle flips nothing (settle rounds
    0) and the run takes the default's 121-mask sequence. Not changed: a
    judge limit from the matrix scale (eps · max_i Σ_j |J_ij x_j|) is the
    derived bound, but it moves every engine's judge (pwl, dsed share it)
    and is left for 7.1's predicate work; the test pins this instant as
    `inconsistent == 1` with this note.

F11. **The check's ON-current limit from the probe solve's own resolution ('lcp' only).**
    `pwl::judge_mode` allows an ON diode −i ≤ tol · iscale (1e-9 · iscale).
    On the opt-in paths (`PwlModePorts::judge_resolved`: the selector's
    candidate judge and release judge when `gauge_release` is set, i.e.
    `mode_selection == 2`; trbdf2's and pwl's `inconsistent` check under
    'lcp') a reading past that limit is judged again against the reading's
    round-off on its own solve x of J(mask, dt)·x = −(b_c + b_extra):
    δx = eps · (J⁻¹·r + |x|), r = |J|·|x| + |b_c| + |b_extra| (first-order
    forward error of a backward-stable solve whose residual is eps · r;
    the code base's estimate, trbdf2's `predicate_noise`), read as
    g_on · (|δx_a − δx_k|) for a nodal diode and |δx_var| for an ON
    branch-form diode (its current is the unknown). No constant is tuned:
    eps, the matrix, the right-hand side and the solution only. Costs two
    solves on the resident factor, and only when the fixed limit fails.
    The default guard (`mode_guard_site`), 'shadow' and dsed's own judge keep
    the fixed limit, so the default path evaluates the same calls (it never
    reaches `judge_resolved`).
    Measured (three-phase C-filter bridge, trbdf2 'lcp', 0.2 s): the only
    judgement in the run that failed the fixed limit is the F10 instant;
    its two ON diodes read −1.37e-7 A and −1.94e-7 A, the bound reads
    1.67e-6 A (11.8x / 8.6x the readings), the fixed limit 5e-9 A, the
    circuit's current scale 5 A (bound / iscale = 3.3e-7). inconsistent
    1 → 0, settle rounds 0 → 0 (Linux CI had 4). The single-phase bridges
    (V_f = 0 / 0.7) and the pwl runs of the three bridges never fail the
    fixed limit (no `judge_resolved` second pass). The test now asserts 0
    inconsistent and 0 settle rounds on all three bridges: the count is
    decided at reading / bound ≈ 0.1, not at 1, so a platform's round-off
    has to grow ~9x to change it.
    What the check guarantees now: it can call a correct mode inconsistent
    only when the solve's actual error in that diode's reading exceeds the
    first-order estimate (growth or cancellation the signed J⁻¹·r misses:
    the estimate is not a rigorous bound; a rigorous |J⁻¹|·r costs one
    solve per diode); it can pass a wrong mode only when the true reverse
    current is below max(1e-9 · iscale, bound): 1.67e-6 A on the
    three-phase bridge, 3.3e-7 of its current scale. The OFF side
    (v − V_on ≤ 1e-9 · vscale) is unchanged: 1e-9 relative is ~4.5e6 ulp,
    above the solve's resolution except on an undetermined potential,
    which the islands' KCL correction fixes before the check reads it.

F12. **Gauge release wired on dsed ('lcp'); ideal-form gauge not built; 7.2 measured.**
    `PEDScheduler`'s selection sets `gauge_release = lcp_decides_` and passes
    the release predicate: pwl's `pins_island` rule on the adapter's netlist
    (`events::find_islands` at the ports' largest g_off) and dsed's own
    `judge_` of the mode without the port. The default guard, 'shadow' and
    the default settle never set it (`lcp_decides_` is 'lcp' only); a system
    without a netlist (no `graph()` / `pool()`) releases nothing.
    `diagnostics['mode_selection']['gauge_released']` is now reported on
    dsed. Measured (0.2 s, 'lcp', temporary trace): single-phase bridges
    V_f = 0 / 0.7 — every ON port tried is refused at (b) (without it its
    terminal is on no island: the dsed LCP keeps the series pair, never one
    pin alone), 0 releases; three-phase — 60 D5 pins, each tried port
    refused by the judge (worst 8.14 V forward without it), 0 releases. So
    no dsed number moves on these; mask changes 59 / 60 / 120 (pwl 'lcp'
    40 / 40 / 121) are not gauge pins.
    7.2 measured: the single-phase bridge with ideal diodes (branch form,
    R_on = 0, g_off = 0) is refused by name today on all three engines,
    default and 'lcp' alike (`UnsupportedError` floating_node, mode 0000:
    p, n have no path to ground, `pwl/branch_structure.hpp`). The task's
    "1.9e-10 V against 47.586 V" are the conductance form's numbers
    (`probes/today_dsed.out`). Nothing of D10's ideal form is built: the
    gauge direction per mode, the island potential at the centre of its
    OFF diodes' interval, gauge-free predicates, `diagnostics['gauge_nodes']`
    (for the conductance form D10 reports the potential as solved, so the
    list would be empty everywhere until the ideal form runs).

F13. **Review of F11 / F12 (fresh context, read-only).** Confirmed no default
    or 'shadow' path reaches `judge_resolved` (pwl: `gauge_release` only for
    mode_selection 2, and the default guard is off then; trbdf2 'shadow'
    returns first; dsed assigns `gauge_release = lcp_decides_` at every
    select). Risks it raised, and what changed: (1) on a mask with a floating
    island the bare factor is conditioned by 1/g_off and its J⁻¹·r estimate
    can be large, and the bound has no cap: `judge_resolved` now keeps the
    fixed limit on such a mask (the measured instant has none: unchanged);
    the bound is not capped otherwise (a cap would be a tuned constant), so
    on an ill-conditioned island-free mask it widens with the solve's own
    error, which is the intent; (2) dsed's release judged a mode whose solve
    can throw a non-refusal error, which escaped `select` and skipped the
    mask restore: such a mode is now not released (pwl's and trbdf2's
    `releasable` let a SingularError through to the caller, as before F11:
    trbdf2 counts it in `errors` and settles by sign); (3) open, not changed:
    dsed's release judges the released mode with `judge_`, without the
    islands' KCL correction pwl applies (0 releases measured on dsed, so no
    number depends on it); trbdf2's 'lcp' check passes the site's
    (dt_site, mode_bx) also when the probe ladder retook the probe at a
    longer step (pre-existing for `correct`; the bound inherits it); the
    test's exact 0 on the three-phase bridge is argued (reading / bound ≈
    0.1), not yet seen on Linux.

## Gauge islands, ideal form (2026-11-30, feat/core-gauge-islands)

F14. **D10's ideal form on the exact engine: pin + centred reconstruction.**
    Detection: `BranchStructureChecker` (opt-in `allow_gauge`, set only by the
    exact engine's cache, `PwlStateSpaceCache::enable_gauge_islands`) returns
    a node set with no path to ground as a GAUGE ISLAND (`GaugeIsland`) instead
    of throwing `floating_node` when (1) every element with one terminal on it
    is an OFF branch-form ideal diode / switch whose other terminal is on the
    grounded part, (2) the circuit holds only R, C, L, independent sources,
    switches and ungated diodes, (3) its OFF diodes bound its common mode θ on
    both sides. Otherwise the refusal stands (an island bounded by switches
    only has no interval: still `floating_node`).
    Interval: anode on the island, v_i + θ − v_o ≤ V_on (upper bound
    U = v_o + V_on − v_i); cathode on it, θ ≥ v_o − V_on − v_i (lower L);
    V_on = `SwitchedDiode::turn_on_voltage`. Convention θ* = (max L + min U)/2.
    Engine entry (reduced system + reconstruction): a pin conductance at one
    island node in the mode's G (and J): the island's KCL rows sum to g·v_r,
    so the pin carries no current and moves no other unknown for any g > 0
    (g = the island's largest |G_ii|, a pivot scale). dsed's state never holds
    a node voltage: A, B are unchanged; the recovery map's island rows read
    v_r = 0, and every recovery (outputs, `node_pair_voltage`, the scales)
    shifts the island by θ* − θ computed from the recovered vector.
    Predicates: on the centred vector a boundary diode's gap is U_d − θ* (or
    θ* − L_d), determined quantities only; the binding pair's gaps are each
    (U − L)/2, half the D10 pairwise sum, so the ordinary diode predicate
    crosses exactly when the interval closes, both diodes of the pair at once.
    Charge: no element crosses the boundary in the island mode; dsed's state
    (capacitor voltages) is continuous across the mode change.
    Not built: the LCP's port problem in a gauge mode (the port currents need
    the island's KCL, Σ into the island = 0) — refused by name
    (`floating_node`, "gauge island"); the default guard skips its repair when
    the mode or its LCP pose (ideal ON diodes open) has a gauge island; pwl and
    trbdf2 keep the refusal (their state vector carries node voltages: every
    solve site would need the shift).
    Measured (bridge 100 V / 50 Hz, R ∥ C = 100 Ω ∥ 1 mF on p–n, branch diodes
    g_off = 0, R_on = 0.01 Ω, dsed default, 0.2 s): runs (refused before);
    max |v(p) − (v(a) + v_C)/2| over every OFF sample 7.1e-15 V (closed form,
    DESIGN.md hand case (a)); largest OFF-diode forward voltage 9.9e-14 V;
    interval width at the located turn-on −1.8e-13 V; `gauge_nodes`
    {'0b0000 N=4': ['p', 'n']}. With R_on = 0 the same bridge is still refused:
    its conduction mode puts C across the sine source through two ideal diodes
    (a capacitor loop through a time-varying source, a candidate refusal), the
    settle hands that decision to the LCP, whose pose is the gauge mode.
    No reference circuit of add-branch-form-ideal-switch MIGRATION_AUDIT.md
    changes status (none is refused for a diode-bounded island on dsed; see
    the report). Every run that works today never reaches a gauge mask (it
    threw), so it reads the same code path.

F15. **Review of F14 (fresh context, read-only).** Confirmed and fixed: (1) a run
    whose first mode is the gauge mode (any user `switch_fn`: diode bits start
    OFF) was still refused, because the Python dispatch builds the first mode
    on its own cache before the native adapter enables the flag: the dispatch
    now enables it on the dsed cache (`PwlStateSpaceCache.enable_gauge_islands`),
    tested; (2) the guard's gauge skip ran a structural check at EVERY guard
    check (a mask never checked before could throw, and a skipped check moved
    the `mode_guard.checks` counter): the skip now sits right before the repair's
    LCP (where a gauge pose threw before) and the query catches the pass's
    refusals (a query, not a decision). Open, not changed: (3) recorders'
    closed-form segment integrals (`segment_integrals.hpp`) and the periodic
    steady state (`period_integrals.hpp`) read the recovery rows directly, so a
    recorder / PSS average of an island node voltage integrates the pinned
    potential, not the centred one (differences across the island are right);
    tolerance scales (`port_scale`, `node_pair_voltage_scale` / `_forced`, the
    output-defer check) read it too (sizes only); (4) the exact engine's root
    scan treats a diode predicate as linear in the state over a step; centred,
    a boundary predicate is piecewise linear (max / min over bounds): linear on
    the single-phase bridge (max + min = sum), but an island with uneven bounds
    (three-phase bridge) kinks inside a step and an event could be missed — not
    tested; (5) the 7.1e-15 V reading is at t_end = 0.2 s; at 0.05 s it reads
    1.42e-14 V (both far inside the test's 64·eps·scale bound).

F16. **Gauge islands, follow-up: cost of the first line, uneven bounds, readers of
    the pinned rows.**
    Cost (measured, instructions per accepted step, LTO on both sides, medians of 7
    interleaved rounds, control = a second copy of the base; base 5730a640 = the tree
    before the gauge merge 090a99db; head = integration-7 bb795a3c):
    buck_ccm 42311 → head 43066 +1.79 % → tip 42097 −0.51 %; bridge3 58082 → head
    +4.50 % → tip −2.87 %; active_clamp_forward 201518 → head +0.71 % → tip −0.51 %
    (control within ±0.10 %; the gauge merge alone, 090a99db, measured the same as
    the head). Mechanism (A/B: removing only the two tests below restored the base):
    the `gauge` test in node_pair_voltage (every diode predicate evaluation) and in
    recover_full_into (every output sample). Now one hot pointer, `plain_entry_` =
    the resolved entry of a mode without a gauge island, replaces the resolution
    test those readers already made; a gauge mode (or an unresolved one) takes an
    out-of-line path (PULSIM_STEP_DRIVER). The cache opts a circuit in only when it
    has a branch-form diode with g_off = 0 (a leaky OFF diode is a path, so no island
    can exist otherwise): the per-mode structural query and the per-event pin test
    no longer run for any other circuit. The tip is cheaper than the base because
    the hot pointer also drops the base's own double load of current_entry_.
    Uneven bounds (three-phase ideal bridge on a floating rail, 100 V / 50 Hz,
    100 Ω ∥ 100 µF, g_off = 0, R_on = 0.01 Ω, dsed default): every OFF interval
    holds a bound switch (the phase setting max L or min U changes inside it). Each
    turn-on instant against the closed form from the run's own first OFF sample
    (v_C decays as e^{−t/RC} to max − min of the phases): within 2.0e-16 s (default
    poll) and 2.4e-15 s (dt = 1e-6), 18 intervals each in 0.06 s; centre error on
    OFF samples 1.4e-14 V. Why no event is lost at a bound switch: the interval
    width U − L = min over pairs (k, j) of the smooth pair sums U_k − L_j, so its
    kinks are concave (min of smooth functions): a kink is never a local minimum,
    and a crossing missed by the scan is a dip of one smooth pair sum inside one
    scan interval. That is the same miss class as any predicate; what a gauge mode
    lacks is F-X-5's no-crossing certificate, which needs a predicate affine in the
    state (its `affine()` gate: a centred boundary predicate is not, so the scan
    alone decides, as for an ideal diode inside its band — `affine()` is tested at
    one point and can pass where x0 and the probes share a piece; a wrong certificate could
    only skip a halving, never remove an event the scan finds). Not built: per-pair
    certificates.
    Readers of the recovery rows (pinned, not centred) and what each does now:
    recorder closed-form segment integrals: a probe with a reading whose node
    weights over an island do not sum to zero (`v(p)`, not `v(p, n)`; a probe
    written `v(p) - v(n)` has two such readings and also takes the line: the closed
    form lost, never a wrong value) takes the recorder's line through the stored
    centred samples, named in `recorder_closed_form['why']` when it is the run's
    first line reason (single-phase bridge, window
    inside an OFF interval: ∫v(p) was 0.0 = the pinned node; now 0.27658585780620,
    the samples' trapezoid; v(p, n) keeps its closed form); the C++ period map and
    the Python periodic_steady_state (exact) refuse a mode with a gauge island by
    name (its event Jacobian and observables read the pinned rows); the loss port
    reads (v, i) pairs only as products: a v across the boundary meets an
    identically zero i (OFF, g_off = 0), so it runs; any other pair reading the
    island is refused by device name (the first build refused the boundary diode's
    pair too — fresh-context review; tested); `sensitivities=` refuses a mode with a gauge island
    (its rows were fitted on node_pair_voltage, which is piecewise affine there).
    Size-only readers, left: the output-defer gap test and the tolerance scales
    (port_scale, node_pair_voltage_scale / _forced) read the pinned rows; the
    output rule's chord bound covers the pinned rows, so linear interpolation of an
    island's potential between stored samples is not certified across a bound
    switch (the samples themselves are exact) — docs/known-limitations.md.

F17. **Gauge islands: the no-crossing certificate of a gauge mode is per bounding pair.**
    What decided before (measured, not the F16 premise): F16 said a centred boundary
    predicate fails F-X-5's `affine()` gate, so the scan alone decides. It passes: the
    gate probes the state only (capacitor / inductor directions) with the sources held
    at t0, and on the bridges every bound of a side shares its island node and has a
    source node outside, so a state probe moves them all by the same island-internal
    difference and the binding diodes never change under it (a bound whose outer
    terminal is a state node, e.g. an AC-side filter capacitor, breaks that condition). F-X-5 then certified with
    the predicate's own rows, whose source share is `node_pair_osc` on the PINNED rows:
    not the centred predicate's dependence on the phases (it is (v_a - v_b - v_C)/2 for
    a top diode near a three-phase envelope peak, the pinned row reads v_a). That bound
    has no derivation for a centred predicate.
    Built: option (a). For a boundary diode p of island side ±, the certificate of a
    scan interval is: for every opposite bound j of its island, the pair sum
    P = g_p + g_j (θ enters the two with opposite signs and cancels exactly, so P is
    affine in the state and its rows are q_p + q_j, the pinned osc rows included, which
    are gauge-invariant in the sum) keeps the admissible sign at both ends and
    min |P| > P's chord bound (the same E as F-X-5). Sound: then U_p > L on [a, b]
    (resp. L_p < U), and the centred g_p = (U_p - U)/2 + (U_p - L)/2 > 0 throughout, so no
    root of g_p, a double crossing included; if any pair is not clear the interval is
    halved as F-X-5 does (same depth cap and budget), the root located on g_p itself.
    Rows: P's rows are q_p + q_j only when both were probed at the same t0 (a probe can
    change the binding bound where a bound's outer terminal is a state node, so a
    boundary predicate's own rows depend on t0); both are re-probed once per step and
    mode (fresh-context review). The interval ends' g_p are the scan's own values.
    `scheduler.hpp`: `gauge_pairs_clear_`, `gauge_side_`; F-X-5's q probe moved into
    `scan_q_build_` (same arithmetic; built once per mode and predicate, the check
    inline), the pair's chord term in `scan_chord_`. A step whose mode has a gauge
    island scans in `locate_event_exact_impl_<true>` (out of line); every other step
    in `impl_<false>`, where the pair code is behind a compile-time false (cost: one test per step;
    LTO, 7 rounds against the integration head, byte-copy control within ±0.03 %:
    bridge3 −0.30 %, buck_ccm −0.11 %, active_clamp_forward −0.03 % per step; the
    single-instantiation form cost +0.29 / +0.08 / +0.06 %). Option (b), bound changes as island events, was not built: a bound change
    is a kink of U or L, i.e. a root of a difference U_k - U_k' that can itself cross twice
    inside a scan interval, so it needs the same pair certificate on those differences,
    plus extra event instants that split steps; (a) adds no instant and costs only in
    gauge modes.
    Evidence (three-phase ideal bridge, R_on = 0.01, g_off = 0, R = 1 GΩ ∥ C = 1 mF, phases
    + π/2, v_C(T/12) = √3·100 − 1e-5 V, dsed, dt = 1e-3 so 100 µs poll steps, n_scan = 1):
    the envelope exceeds v_C for 2.16 µs inside one scan interval, the boundary
    predicates negative at neither end. Scan alone (F-X-5 disabled, A/B build): missed,
    no conduction, v_C ends 4.0e-7 V below √3·100 − 1e-5. Pairs: turn-on 1.0e-11 s from
    the closed form, v_C ends +2.8e-7 V (dt = 1e-6: 5.8e-12 s, same v_C within 2e-10 V);
    the pair path runs in this case. The pre-F17 pinned-row certificate also found this
    one (no counterexample to it was constructed; it is replaced because it has no
    proof), so the test separates the certificate from the scan alone, not the new
    certificate from the old one.
    The single-phase bridge is not a test of either: max + min = sum, its centred
    predicates are affine. Test: `test_two_crossings_inside_one_scan_interval_are_found`.
    Seen, not changed (pre-existing or not gauge): (1) dsed, three-phase, dt = 4e-3,
    v_C0 = 173.205 V just below the envelope at t = 0: v_C reaches 173.20508 V (the peak)
    where dt ≤ 2e-4 turns off at 173.2050075 V after 3 µs; g_off = 1e-12 reads the same,
    so not the gauge path. (2) single-phase ideal bridge, R = 1e9, dt = 1e-4, v_C0 just
    below the peak: `DiodeModeInconsistentError` (D1 ON at −2e-11 A at its turn-off),
    gauge path only (g_off = 1e-9 runs). Measured 2026-11-30 (the guesses were wrong):
    (1) is the rule-off event projection, not the scan: without `output_rtol` the
    parasitic cut is `dt_max / 100` (docs/solvers.md), 4e-5 s at dt = 4e-3, and the
    bridge's charging mode (2·R_on·C = 2e-5 s) falls under it, so the start settle
    moves v_C from 173.205 to its quasi-static target √3·100 at t = 0
    (`diagnostics['event_projections']`: t = 0, amplitude 8.075e-5 V, tau 2e-5 s);
    dt ≤ 1e-3 (cut ≤ 1e-5 s) records no projection and ends at the same v_C within
    1e-9 V. Documented behaviour of the rule-off cut: not changed here (moving the
    cut changes every rule-off run with a mode between the two scales). (2), R = 1e9,
    v_C0 = 100 − 1e-6 V, dt = 1e-3 (also dt = 1e-5 with 1e-7 V): the 1.1 µs
    conduction starts at a current inside the significance band (−9.1e-13 A), so its
    turn-off is the drift branch's band exit, located where g = −B, B = 1.864e-11 A;
    the stored left limit reads −1.910e-11 A (closed form at that instant: −2.37e-11
    A, 8.9e-14 s after the closed-form zero) and the end-of-run law check judges it
    against signal_bound_ at the sample (a different evaluation of the same function,
    here also 1.864e-11 A): a margin of 2.4 % decided at
    round-off. dt = 1e-4 locates the same turn-off on a sign change (−4.3e-13 s) and
    passes. Not fixed: the check needs the locator's exit level at that sample. (3) three-phase, R = 1e12, excursion 1e-7 V, dt =
    1e-3: the turn-on is located at the closed-form instant, then the settle hands the
    decision to the LCP in the gauge mode, refused by name (item: the LCP's port problem).
    Fixed 2026-11-30 (feat/core-exact-gauge-5): (2) is the drift exit read twice. The
    locator records B_loc on the event (PredicateEvent::exit_band, set only by the drift
    branch; logged per event by note_band_exit, never per step), and check_diode_law gives
    that event's left limit the bound 2 B_loc + band. |g_row| <= |g_loc| + |g_row - g_loc|:
    the located read is -B_loc plus the bracket's last move |g'| t_tol (measured 4.6e-13 A
    against B_loc = 1.864e-11 A). That move is not bounded by B in general, so a steeper exit
    is still refused, never hidden. The two reads of one instant each lie inside their own
    bound. The bound applies to the fired diode and to every diode the event switches the
    same way (same law unit, same pre- and post-event bits: D4, in series with D1, read the
    same -1.910e-11 A and raised next). That is wider than the series partners the case
    needs; the extra room is 2 B_loc, a rounding-level amount. Both cases above now match the closed
    form (v_C(8 ms) within 2e-12 V). Tests: `test_turn_off_at_the_band_exit_passes_the_law_check`,
    and the C++ control "The band-exit allowance covers its event row only". That control
    shows the check still refuses a row past 2B + band, the same row at another instant,
    and a diode the event does not switch (forward-biased at that left limit only).
    LCP in a gauge mode, not built (2026-11-30): the θ unknowns of the mixed LCP below go
    into `events/mode_selector.hpp`. pwl and trbdf2 share that selector, so the change
    needs their dump identities, which need 6 GiB of free disk (3.2 GiB free). The θ
    columns also have no DiodePort data (R, g_off, V_f, V_th) for the selector's hybrid
    coordinates, ties and hysteresis, so they need their own design first.
    Next (not built): the LCP's port problem in a gauge mode is the mixed LCP
    v = u − Z e + S θ, Sᵀ e = 0 (S: ±1 per boundary port and island, u, Z from the pinned
    factor, whose pin then carries no current); θ = θ⁺ − θ⁻ with slacks σ± = ∓Sᵀe turns it
    into a standard LCP of matrix [[M, S, −S], [−Sᵀ, 0, 0], [Sᵀ, 0, 0]], PSD when M is
    (Lemke covers it), but the selector's hybrid coordinates, ties and hysteresis hold
    per-port DiodePort data that two θ ports do not have. pwl / trbdf2: the pin enters
    the step matrix as on dsed; the stored node potentials of an island are re-centred
    after every solve (a common-mode shift moves no capacitor voltage, so no charge),
    and the history terms read only island-internal differences (the island's capacitors
    have both ends on it), so a mode change needs no state change.

## 'auto' on the exact engine (2026-12-01, fix/core-exact-auto-mode)

- F18. A located crossing stands over the LCP (F5 (b) on the LCP). The locator finds a diode
  crossing only to its signal's band B; the fired diode still carries the residual of that
  time error. The LCP reads the port at the located instant and routes the residual: it kept
  Dta ON on the conductance three-phase bridge (+1.99e-4 A at a root 2.5 ns early, B = 8.9e-6 V
  of v_D = 8.9 mA), or turned the leg partner ON to carry it (six-pulse with an RL load). The
  next event was then the drift out of the band at -B and the bridge chattered into a law
  violation (-0.28 A / -1.36 A). Rule (`keep_located_crossing_`): when every diode on which the
  selection departs from the crossing's mode (pre-event bits, fired diode flipped) is the fired
  diode or one the selection turns ON, and the settle's test (`zero_band_on_`: the root's state
  and time error) confirms the crossing's mode at each, the crossing's mode is taken; the
  projection removes the residual. A selection that turns further diodes OFF is left to the LCP
  (the boost PFC's bridge pair at the inductor's DCM zero: a tie at zero current whose floating
  `ac_p` both choices miss trbdf2 by 0.5-1.2 V; taking the crossing there moved it by 1.16 V).
  Not a regression: f05ae370 and the release branch before its merge (2a6ce5e5) abort the same
  way (-0.2825 A at 126.37 us); the F-X-7 bridge test that exposed it came from main.
- F19. Owner (2026-12-01): under `mode_selection='auto'` a decision whose port problem has a
  gauge island (`refuse_gauge_port_`) is the settle's, counted in `mode_shadow.gauge_settled`
  (`diagnostics['mode_selection']['gauge_settled']`, `gauge_settled_reason`); an explicit
  `'lcp'` refuses by name as before. The settle starts from the event's own bits and mask, with the
  default's guard lent for that decision (the guard is off under 'lcp'; the reviewer found the
  first version ran the settle unguarded), so the decision is the default path's: every circuit of `test_gauge_islands.py` is bit-identical
  to `'legacy'`. The full fix (an LCP with the island's potential as an unknown) stays open.

## A located crossing under 'lcp' on pwl (2026-12-01, fix/core-branch-form-step-engines)

- **Mechanism (measured).** Five paralleled bridges, branch-form diodes (R_on 1e-3), pwl with
  the restart rule and the split, 'auto': at t = 7.93 ms the split located Db0c's turn-on and
  restarted from the crossing in the crossing's mode. The LCP read the located diode's leftover
  (-2.7e-13 V on its port, i.e. -2.7e-10 A; ten bridges: -2.6e-8 A, the partner's
  g_off·v_bus flowing through it) as real and reverted the flip; the step end turned it ON
  again; the restart then sub-stepped down to 1.25e-13 s, below the OFF legs' L·g_off = 0.2 ps
  pole, where the legs' history mismatch (~1e-4 A) read as ±3.5e4 V; the LCP turned every
  bottom diode ON, a 12 A leg lost its path (x0a at 1.3e5 V) and the bus lost charge. The
  settle ('legacy') keeps the flip inside `events::held_tolerance`; the shadow recorded the
  disagreement at that instant. Same family as the exact engine's `keep_located_crossing_`.
- **Fix.** `keep_located_crossing` in `run_transient.hpp`: on an LCP site inside the interval
  (a, b] that starts on a located crossing (`loc_keep_a/b`, set with `rl_loc` by the split and
  by a cut's second piece), when every port where the selection departs from the start mode
  is a located flip (`rl_loc.bits != rl_loc.pre`) reverted, with |signal| on the start solve
  within `held_tolerance` or, ON, the run's current resolution `g_leak·vscale`, the start mode
  stands (`crossings_kept`).
- **Numbers.** Bus at 10 ms, five bridges: 199.69 / 201.40 V (dt 1e-7 / 5e-8) -> 198.3437 at
  1e-7, 5e-8 and 2.5e-8 (exact 198.3437). Max error against the exact engine's samples:
  1 / 5 / 10 bridges 3.4e-7, 3.2e-7, 3.1e-7 / 2.1e-6, 5.5e-7, 1.6e-7 / 4.8e-6, 1.2e-6,
  2.5e-7 V at dt 1e-7 / 5e-8 / 2.5e-8 (order 1.8 to 2.2; one bridge sits on its floor).
  Test: `test_pwl_lcp_keeps_a_located_crossing_and_converges_on_branch_bridges`.
- **Review (fresh context).** Not refuted: default paths bit-identical (5 runs, base vs tip), the
  convergence, the defect-4 diagnosis. Taken: the keep interval is restored with `rl_loc` when a
  cut is discarded and cleared on a dt retry. Left: the ON band `g_leak·vscale` is the circuit's
  total leakage, not the diode's neighbourhood; a diode turned ON at a located crossing that
  really reverses by less than that within the interval is held to the interval's end (the
  reviewer's attempts, a 0.1 S open switch and a DCM load, moved nothing).
- **Not done.** trbdf2's 'lcp' has no such keep (its sites decide each instant once); the
  rehearsal's trbdf2 KCL failure is not this family (known-limitations: branch-form switch,
  probe rows of 1e-12 s keep KCL to eps·L/h·|i_L|).
- **Follow-up (2026-12-01, fix/core-located-crossing-robust).** Linux CI read 0.318 V at dt
  2.5e-8 (five bridges). Reproduced on macOS by shifting every source 1.3e-8 / 2.2e-8 /
  2.4e-8 rad (0.318 V each). Not the band: over 40 shifted runs the kept leftovers reach
  0.086 of their band (0.69 with the change below, real slow reversals held). The interval
  (a, b] ended one step after the crossing while the leftover still dominated: near a
  grazing turn-on the real current grows as (dv/dt)·τ²/(2L) (-7.8e-8 A at 1.3 dt); the next
  step's LCP reverted the flip, the restart fell to 2.5e-14 s. Fix: the site at b, when it
  keeps, extends b once by 1.5 dt (the next grid time, rounding-safe; the following grid site
  lies past it). Review: this is one extra step, not "until the signal leaves the band"; a
  grazing turn-on slower than that at a finer dt would be reverted as before. Making it run on
  needs a cap (a diode conducting only leakage would stay inside its 3e-6 A band
  indefinitely); not done. Separate and open: a crossing
  located 2.6e-13 / 7e-13 s before b (snap 1e-6·dt is 2.5e-14 s) leaves a second piece whose
  backward-Euler start solve at h ~ 1.5e-13 s, near the OFF legs' L·g_off = 0.2 ps pole, turns
  the trapezoid's undamped stiff-mode residue in those legs' currents (i_prev/g_off) into
  5e4..3e5 V; observed in 2 of 20 shifted runs at dt 5e-8 and 1 of 40 at 2.5e-8.
- **Second cause (2026-12-01, fix/core-split-short-piece): not the L·g_off pole.** Traced
  (five bridges, shift 3.7e-9 rad, dt 5e-8, piece of 2.6e-13 s at 7.9308 ms): the piece's
  start state is consistent (OFF legs' i_L − g_off·v_D = 6e-19 A, histories equal to x; the
  bus's Σi_L = v_n/Rg to 2e-9 A), yet its start solve in the start mode put the bus's common
  mode at +3.4e5 V. The stage-1 factor at γh = 7.6e-14 s stamps C/(γh) = 2.6e10 S across p, n;
  the common mode is held only by Rg (1e-6 S) and the ON legs' γh/L, and eps·C/(γh) = 5.8e-6
  S of round-off is larger (LAPACK reports that nodal matrix singular). Every failing cell of
  the sweep (10 of 120 branch-form, 'auto'; 20 shifts × 3 dt × 5 / 10 bridges) had such a
  piece (7e-14..1.3e-12 s, start solve 3e4..2e10 V); the 1.97e32 V cell was 63 restart
  sub-steps of 4.2e-14 s (substep_run following a 0.2 ps mode). 'legacy' and conductance-form
  runs fail nowhere (they meet such pieces too; the settle recovered from them).
- **Fix.** `piece_min = eps·C_max/(γ·g_leak)` (C_max: the largest capacitor between two
  non-ground nodes; g_leak: the run's total OFF conductance): the stage's round-off current
  eps·C/(γh)·v stays below the run's current resolution g_leak·(1 + v) (consistent_start's)
  only for h >= piece_min. A crossing closer to an end than max(snap, piece_min) is taken at
  that end (split_step and the restart cut's locator), and substep_run takes no piece shorter.
  Five / ten bridges: 5.0e-11 / 2.5e-11 s. Re-initialising the OFF legs would not help: they
  were consistent. After: 0 of 120 (and 0 of 120 more shifts) above 1e-4 V, worst 4.8e-6 V;
  test `test_pwl_split_takes_a_crossing_too_near_a_step_end_at_that_end`. The F54/F55 bridge
  charge reading is unchanged (2.560e-5 / 7.617e-6 / 2.177e-6, ratio 3.4987): its order loss is
  the keep rule's, not this.
- **The length's conductance (2026-12-01, review of af42751e).** Dividing by the total OFF
  leakage was wrong both ways: a floating 0.1 F bus with g_off = 1e-12 S gave 1.9e-5 s > dt and
  silently took every crossing at a step end (1.17e-3 V against 8.9e-7 V with the split), and
  ten bridges at shift 8.5, dt 4e-8 still failed (5.15e-4 V). The quantity is per floating
  island: tie every capacitor and source (over a short piece they are stiff), open every
  inductor, and the island's common-mode pivot after eliminating its C/(γh) entries is its
  driving-point conductance to ground `g_hold` (resistors, switches and diodes at g_off: the
  worst case), with absolute round-off eps·C/(γh); r = eps·C/(γh·g_hold) is its relative error
  and the common mode is off by ~r·v. Computed once per run (union-find, then one sparse LDLT
  of the islands' Laplacian, a solve per floating island); an island ground does not reach
  through weak links, or a device it does not model (counted as a tie), gives no floor.
- **The ratio is measured, not derived.** Traced (ten bridges, shift 8.5, dt 4e-8, ratio 10:
  pieces of 1.6e-11 s, r = 0.09): the restart's sub-steps following the OFF legs' 0.2 ps
  L·g_off mode swung the common mode 88 V inside one step, every OFF diode's decision flipped,
  two legs kept a 1.9 mA circulating current (L/R = 0.2 s) and the bus drifted to 5.2e-4 V.
  kPieceR = 100 (r <= 1 %): 0 of 960 cells above 1e-4 V (shifts 0..39 and 0.5..39.5 × dt 1e-7, 7e-8, 5e-8, 4e-8, 3e-8, 2.5e-8; worst 4.9e-6 V; before: 10 of 120 on the integer shifts × 3 dt), and 0 of 240 with mode_selection='legacy', 0 of 120 with conductance-form diodes. A ratio of 1000 degrades the 0.1 F rectifier at dt 2e-7
  to its split-off reading (3.4e-4 V; 3.4e-8 at 30..300) and the 20 kHz one at dt 1e-7 already
  at 300 (7.2e-5 against 5.3e-5): the snap error of a crossing grows with the length.
- **Nearest end; the trailing sub-step; scheduled events.** Within the length of both ends the
  crossing goes to the nearer one (as before when the length is the old snap). substep_run's
  trailing rest piece is folded into the followed pieces when shorter than the length. Gate
  edges, source jumps and ramp corners within the length of a step end are taken there (the
  restart trigger window widened to match): a pulse edge 3e-13 s after a grid point read
  0.706 V on five bridges (3.3e-7 V now).
- **Only islands a diode touches; the length is reported (2026-12-01, fresh review of 462ee641).**
  The reviewer refuted "the floor never costs accuracy where the base was accurate": one idle
  island anywhere (10 mF on 1 GΩ, no device on it) set the length for the whole run (7.6e-7 s
  at dt 1e-6) and a diode charger pulsed 0.3 µs per 10 µs read 2.13 V off (base 1.24e-4 V).
  The length must stay global in time (any piece stamps every capacitor), but the harm is not:
  the island's common mode is algebraic (no state holds it), so a round-off error in one piece
  is gone at the next solve unless a diode decides its state from it. An island no diode
  touches now sets no length (charger: 1.24e-4 V again; every measured cell above has a
  diode-touched bus, so its length is unchanged). Second refutation, kept: a 0.1 F bus on
  1 GΩ gets 7.6 steps at dt 1e-6 and reads the split-off 1.17e-3 V where the old 4e-14 s
  snap read 2e-6 V: the length is reckoned with every diode OFF (the bus truly floating),
  while in that rectifier a conducting pair holds the bus at most crossings. Not fixed (a
  per-crossing g_hold with the post-event mode would need a factorisation per event); made
  visible instead: res.counters['split_piece_min_dt'] (the length in steps; a warning would
  break simulate's bytecode ratchet, 2894 > 2890). Bounds on the ratio from both sides stay the measured ones above.



## The LCP in a gauge mode: design (2026-12-01, docs/core-design-parked-items)

- F20. **Design, not built: the gauge mode's port LCP is a mixed LCP reduced by one block pivot per
  island (design D10b, task 7.3).** The objection recorded with F17 (θ columns without
  `DiodePort` data) is answered by removing θ before the selector: per island one OFF boundary
  port `r` exchanges `(i_r, θ)` for `(w_r, island KCL)`; the 2×2 pivot block
  `[[M_rr, −s_r], [s_r, 0]]` has determinant 1, so the exchange always exists, and what is left is
  an ordinary k-port LCP whose every coordinate is a real diode. A Schur complement on the free
  block is not available (its diagonal block is zero). The split form θ = θ⁺ − θ⁻ stays the test
  oracle. The selector's classification must read the CENTRED gaps (θ* of F14) or the boundary port
  that binds the end Lemke returns shows a false tie. Uniqueness of the currents needs `M`
  positive definite on the null space of `Sᵀ` (every `R_on > 0`; with `R_on = 0` parallel ideal
  ports split by D3's minimum-norm rule), plus the centring convention for θ, not a P-matrix (the
  reduced matrix has a zero diagonal entry and a zero row in its symmetric part). Review
  (fresh context, 2026-12-01) confirmed the derivation, the reduction's formulas and their
  equivalence to the mixed LCP, the zero free block, the determinant-1 pivot, and every number
  quoted from the probe; it refuted the first wording of the uniqueness step (cone instead of null
  space), of θ's uniqueness (also unique when the interval has zero width) and of where the false
  tie sits; all three corrected in D10b. Measured in NumPy only
  (`probes/gauge_mlcp.py` / `.out`): mode and centred potential of the single-phase ideal bridge
  equal the closed form to 1.4e-14 V (after the companion step's own 9.0e-7 V discharge), pin
  value 1e-6…1e6 S moves `v(p)` by ≤ 1.4e-14 V, the conduction mode equals a direct solve to
  2.8e-14 V, the closing instant reads as a tie (1e-12 A, `w = 0`). Not measured: the engine's
  settle on the same instants, the three-phase bridge, cost. `'auto'` keeps F19 until the
  number-changing release decides; first slice is explicit `'lcp'` / `'shadow'` on dsed.

## Restart follow-ups (2026-12-02, fix/core-restart-followups)

- **A restart cut's turn-off slope (fixed).** `restart_lined`'s cut at a located V_f = 0
  turn-off called `move_to_crossing(x, rs_cut.x0, a - td, …)`: the secant's second point was
  the piece's START state, the left-limit solve before the gate edge at 5 us that turned D1
  on. Its ON signal there is g_off·(-10 V): slope 0.012 A/s for the inductor's -8.6e3 A/s,
  τ = 4.58e-8 s > snap·dt = 1e-12 s, so the settle + branch-form turn-off at 5.8005 us was
  left unmoved (row v(a) = 0.270 V, `restart_crossings_unmoved` 1). Instrumented: in the
  three other configurations (LCP either form, settle conductance form) piece 1's own stage 2
  had already solved D1 OFF (live bit 0), and the "moved" verdict came from a meaningless
  ON-law reading (conductance: -2.3e-6 V, i.e. -2.3 mA through g_on, against 1e-8 A of
  inductor current). Now: the second point is piece 1's stage-1 state (`rs_x1` at
  `rs_t1 = t_from + γh`, D1 ON) when it holds every located turn-off ON, else the start state
  as before; a located turn-off piece 1 already solved OFF moves nothing and is not counted.
  Measured: branch settle τ = -6.27e-14 s, row 1.6e-11 V, counter 0; ideal (R_on = 0) τ =
  2.1e-22 s, row ≤ 5.3e-12 V; the other three rows unchanged (2.3e-6 V). The other four call
  sites pair two old-mode states of a trapezoidal interval (x_first / x_prev): unchanged.
  Review amendment (fresh-context reviewer, same day): the first version set `rl_loc.moved`
  true when ANY located turn-off was already OFF, without a move: (a) `held_off` then read
  `rl_loc.lo` of an earlier crossing as its band; (b) with two located turn-offs, one OFF and
  one still ON, the ON one was neither moved nor counted (the base moved or counted it). Now
  the move's candidates are the located turn-offs still ON (`rs_cut.on`, the pre bits with the
  already-OFF ones cleared); with none, no move, no count, `rl_loc.moved` false (the row
  re-decides on the real signs). Measured against the base on the six form / mode runs:
  counters and cut rows as above (ideal settle -9.1e-10 V -> -5.2e-12 V), stored samples
  bit-identical except branch settle (v(a) 1.3e-5 V, i_L 2.6e-14 A: the move is new there).
  Not tested: the mixed case itself (no circuit found that decides one of two simultaneous
  turn-offs OFF in piece 1).
- **Kept crossings at dt 0.125 us (diagnosed, not fixed).** The guess (the keep interval too
  short in absolute time) is wrong. At the 0.0243 / 0.0443 s turn-ons (D1/D3, the pair whose
  OFF currents read -1e-11 A: the floating AC side's common mode leaves them near 0 V) the
  event iteration's first solve decides D1 ON alone (bits 1000; D3 stays OFF), so the island
  grouping (`locate_islands`, ≥ 2 flippers) does not apply and the illinois refinement runs on
  D1's own OFF voltage, a leakage ratio: -9.78e-4 V at the step start, +7.07e-4 V on the
  trials closing in on it. The bracket collapses to a (t_new = a = 0.024366875 s, 8 trials), the
  crossing is taken at the step start with the pair still reverse-biased by 1.95 mV, the
  real crossing (0.75 h later, 0.02436696876 s as on the D2/D4 windows) is never located,
  and the pair ends the step OFF with 0.65 mV forward: turned on one step late (first order,
  ratio 0.37). The keep interval is not the cause: the crossing is misplaced before any
  LCP site reads it. The fix belongs to the
  locator: a single flipper on a floating island must be refined on the island's sum signal
  around the conducting path (its series partners that the decided mode has not flipped yet),
  not on its own leakage-ratio voltage. Open; the release test stays strict=False.
- **Diode-free floating islands (measured: a thrown sample).** 2 mF between p and n at
  100 V, 1 MΩ per node to ground, no diode, a pulse edge 3 ps before the 2 us step end into
  an RC elsewhere: with the split the 2 us sample reads v(p) = 52.0 V (exact 50.0; split off
  1.46e-5 V); 1e-11 s: 2.0 V, 5e-11 s: 1.06 V; with a 1 mH inductor on the island 0.104 V.
  The next sample equals the split-off run's (the error is not carried by any state). So
  recording alone is enough: extending the floor to islands an inductor or a controlled
  source touches would not cover it, and extending it to every floating island moves events
  by up to a step (the idle 0.01 F / 1 GΩ island, 7.6e-7 s). The right fix is the stored
  sample at the end of a piece shorter than the island's length (store the next solve's
  common mode, or no sample from such a piece), an owner decision. Pinned by
  `test_a_diode_free_floating_island_keeps_its_stored_sample_after_a_short_piece`
  (strict=False expected failure); known-limitations row amended.

## Floating-island follow-ups (2026-12-02, fix/core-floating-island-followups)

- **A diode-free floating island's common mode after a short piece: fixed.** Mechanism
  (confirmed against the code): a piece of h stamps C/(γh) on the island's rows; the stored
  matrix entry G + C/(γh) already carries an absolute round-off eps·C/(γh), so the stamped
  system itself has a different common mode (iterative refinement cannot recover it, and the
  summed residual b − Ax computed in floating point carries the same eps·C/(γh)·|v| noise:
  12 V on the test island). What is exact: summed over an island S (capacitors and voltage
  sources tied, inductors open), every capacitor and tie stamp cancels, so Σ currents crossing
  S = 0 holds at the piece's end in any integrator (resistors and sources are algebraic at the
  end point). Fix: after each piece of a cut step (`n_ev > 0` or a located split, and the
  located cut's first sub-piece before its commit), R_S = Σ resistor currents crossing S is
  evaluated from the resistors alone (conductance-sized terms, round-off ~eps·|v|), and the
  islands' uniform error α solves L·α = R (L: the resistors' Laplacian over the islands of
  the component, ground fixed; its inverse formed once per run, so a piece allocates
  nothing); x −= α on the island nodes. For resistor links this is one exact Newton step:
  R(x* + Σ α_s u_s) = L·α.
- **Inductors: refuted by review, now excluded.** 028303ff also corrected islands an
  inductor touches (its current an injection from x, its link h/L in L, with the claim "the
  step never overshoots"). That claim was false: the shift moves node voltages but leaves the
  inductor current, which carries the earlier stage's error; a coupled winding's mutual term
  is not in L; and the history is then committed from a mismatched pair. Measured by the
  reviewer (the 3 ps island plus a winding L2 from p to ground, L1 shorted by a 0 V source,
  v(p) at 2 µs, exact ≈ 0, split off ~1e-19 V): k = 0, L2 = 1 µH: uncorrected −0.723 V,
  028303ff +0.979 V; k = 0.999, 1 µH: −8.6e-3 V → −3.49 V; k = 0.999, 1 mH: −2.40 V →
  +1.79 V. Decision (coordinator): an inductor or winding with an end on an island group
  disables the correction for that group (only resistor links, where it is exact), and a run
  with any device that reads a node other than its two ends (a MOSFET / IGBT gate, a
  controlled source, a machine, an external device, a transmission line, a transformer) is
  not corrected at all. Now those three circuits and the 1 mH-on-the-island one read exactly
  their uncorrected values (−0.7234, −8.64e-3, −2.4000, 0.1039 V), bit-identical to the same
  circuit made ineligible by a 0 A probe source.
- Answers to the brief's open questions. (1) The wrong common mode is algebraic: the next
  piece re-solves it (true for the resistor-only islands now corrected; not for an inductor
  link, whose current carries the stage's error) and the capacitor histories carry only
  differences, so the stored row
  and what reads x at the step end (hooks, losses, ringing check, controllers sampling the
  step end) were the consumers; no diode reads an island this fix touches (a diode on its
  component disables it, and such islands have the piece minimum). Probe stages inside a
  restart piece still see the unshifted state (no measured effect: the rows after the cut
  equal the split-off run's). (2) The common mode may legitimately jump inside a piece (a
  source inside the island steps, the weak links divide differently): the fix solves the
  summed KCL at the piece's end, it does not restore the start's common mode — a 10 V edge
  of a source in series with the 2 mF, held 1 MΩ / 3 MΩ, reads v(p) = 27.5 V after the edge
  (closed form (v_C + 10)/4; 25 V before) to 1e-8 V. A switch closing to ground is not
  covered: a component with a switch, a diode, a current source, an inductor or any device
  other than ties / resistors is left alone, and a run with a device reading a node other
  than its ends is left alone entirely (its output would keep the unshifted reading). (3) The piece's output, not only the stored sample: every reader of x
  at the step end then agrees, and the next piece starts from the corrected state.
- Cost: `cm_on` is computed once per run, out of line (false without the split, and false
  without a capacitor between two non-ground nodes, before any allocation); per step only a
  branch on cut steps; a corrected piece is a mat-vec into preallocated vectors (no
  zero-allocation test covers this path: none was added). Uncut steps and runs without an
  eligible island are unchanged. Parameter sensitivities are not shifted.
- Numbers (isl.py, dt 1 µs, max |v − dsed| over p, n): 3e-12 s piece 2.0 V → 1.460e-5 V;
  1e-11 s 2.0 V → 1.460e-5 V; 5e-11 s 1.06 V → 1.460e-5 V — each equal to its split-off
  run's error; the inductor variant stays 0.104 V (not corrected). Tests:
  `test_a_diode_free_floating_island_keeps_its_stored_sample_after_a_short_piece` (strict),
  `test_a_floating_island_common_mode_is_set_by_its_summed_kcl_after_a_short_piece`
  (bound 2× the split-off error: the remaining error is the differential's integration
  error; a miss measures 3.6e4–6.8e4× the bound),
  `test_a_floating_island_common_mode_jumps_with_a_source_inside_it`,
  `test_an_island_an_inductor_touches_is_not_shifted` (the four inductor / winding circuits:
  bit-identical to the probe-disabled run, which 028303ff fails; the round-off-decided
  uncorrected error's size is not asserted).
  Second review (fresh context, tip 75e21669), measured: a current injected into a node row
  is not in the resistors' sum, so the shift removed the common mode it sets — 10 µA into p
  through a `b_extra_fn` read v(p) = 50 V for 55 V at every cut step, a 0.5 µs piece
  included. Read from the code, not run: a loss port's heat into a thermal island (a Foster
  stage to a source-held ambient), and a resistor a hook changes mid-run
  (`refactor_parametric`) against the inverse computed at setup. Now `cm_on` is false with a
  `b_extra_fn` or any device losses, and `island_cm` returns without a shift once a crossing
  resistor's conductance differs from its setup value. "Σ crossing currents = 0 in any
  integrator" above holds only without such injections. Test:
  `test_an_island_with_an_injected_current_is_not_shifted` (short and long piece). Known and
  left: a voltage source INSIDE a corrected island keeps the lost solve's branch current (a
  recorded current off by about g_hold·α, 2 µA on the test island; not measured); a branch
  not registered in the device pool (raw C++ graphs) counts as a tie; no C++ zero-allocation
  test reaches this path; the stale-resistor return has no test.
- **Inductors that bring an untied node in (2026-12-03, fix/core-floating-inductor-island-split-sample).**
  The exclusion above kept the 1 mH island's 2 µs sample 0.104 V off with the split (4.7e-6 V
  without: the release default made that one sample worse; 3.15 V at a 10 ps piece, 13.4 V
  with a coupled 1 µH winding on the island). Measured on 400501a1: the whole error is common
  mode (v(p) − v(n) and the inductor current equal the split-off run's to 1e-8). Now an
  inductor (a coupled winding too) whose end is a node no capacitor or source ties (q) joins
  that node to the island: both ends shift alike, so its voltage, current and mutual terms are
  untouched, the history pair stays matched, and its current cancels in the summed KCL; q
  keeps its own KCL only if its resistors stay in the island, else the island is not shifted.
  The first version (887a5499) made every inductor a tie; its review measured that wrong in
  two places: an inductor between two capacitor islands (each loses its own common mode, one
  shift cannot remove both: r, s 0.146 V -> 1.01 V) and an island tied by a resistor to a node
  an inductor holds to ground (the shift solved against that node's lost voltage). Both, and an
  inductor to ground, keep the exclusion (bit-identical to the probe-disabled run). An
  inductor with both ends already in one tied group (1 mH across the 2 mF) shifts too (second
  review: 2.0 V -> 6.6e-12 V). A saturable inductor passes the same rule, but the second
  review saw its island's run bit-identical to 400501a1 (not corrected; cause not traced; dsed
  refuses it, so no oracle). Tests:
  `test_an_inductor_inside_a_floating_island_shifts_with_it`,
  `test_an_island_an_inductor_cannot_shift_with_is_not_shifted`.
- **The saturable island, traced (2026-12-03, fix/core-floating-island-large-errors).** The rule
  is reached and accepts it; on a 0.5 µs piece the shift leaves a common mode of 3.6e-15 V.
  On the 3 ps piece that piece's Newton solve fails (50 iterations, ‖dx‖ = 9.1 at n), and the
  halving ladder takes the step again at dt/2 with no event cut, so no piece ends there and no
  shift runs: the sample reads 7.7e-5 V off (4.6e-6 V split off), with a `dt_retries` entry.
  Left as a known limitation (no cut, nothing to correct).
- **The same rule on `trbdf2` (2026-12-03, fix/core-floating-island-large-errors).** The
  variable-step engine lost the island's common mode in every solve (2.1 mV median per 4 ns
  row, 78 V on a 2.8 fs edge step, 2.0 V on the last 3 ps step; differential within 2e-8).
  The rule and the shift moved to `step/island_cm.hpp` (`IslandCommonMode::setup` / `apply`),
  called by both engines; trbdf2 decides eligibility once at setup (the fixed engine's gate
  without the split condition: no `b_extra_fn`, no device losses) and shifts x after every
  commit that stores a row (the main accept, the gate-edge and start-probe commits, the diode
  landing). Rows stored from a vector that is also a Newton warm start or a crossing signal (the
  post-edge probe, its right limit and the right-limit re-solve, the post-event row, a diode right
  limit) are shifted in a copy: shifting the post-edge probe in place moved the right-limit
  re-solve's Newton start, and on a saturable-inductor run that re-solve read q − n 2.8 V off
  (review). The shifted x is the next step's start, as on the fixed engine (its histories read
  device differences only, so they are untouched); with a Newton-solved device elsewhere the
  step times then move at the Newton tolerance (4e-11 s), the errors against dsed equal to 3
  digits. Every row, not only event rows: the loss is per solve, not per short
  step. Not inside the Newton or LTE loop. Islands the rule refuses keep the uncorrected rows
  (known limitations). Tests: `test_trbdf2_keeps_a_floating_islands_common_mode_on_every_row`,
  `test_trbdf2_does_not_shift_an_island_the_rule_refuses`.
- **The refused islands: noted, not corrected (2026-12-04, fix/core-floating-island-refused-classes).**
  The run now says so: `setup` notes, once per run, every component held to ground by resistors
  with a floating capacitor that it does not correct (its nodes and why: an inductor to ground,
  one between two capacitor islands, a resistor leaving from an inductor's untied node, a current
  source or other unmodelled two-terminal device on it, a device elsewhere that reads a third node,
  a `b_extra_fn`, device losses), in `res.floating_island_notes`; `simulate()` warns per note.
  Islands a switch or diode touches are not noted (the floating-bridge path's). Setup only: a run
  without a floating capacitor returns before any of it. On pwl the note needs the split (the only
  runs the correction serves).
  Why the classes stay uncorrected. Each lost direction is a uniform shift per island (α_I) and
  per node an inductor holds without a tie (β_m); a resistor's current changes by g·Δ, an
  inductor's by its companion conductance G_L·Δ, where G_L is the stage's (trapezoidal h/(2L),
  backward Euler / TR-BDF2 stages γh/(2L) and the BDF2 coefficient over h), so the exact
  common-mode equations of a solved row are, with R the resistors' Laplacian and r the summed
  KCL residuals at the row:
  `two` (I1, I2 joined by Lx): (R + G_Lx·[[1, −1], [−1, 1]])·[α1; α2] = r, and i_Lx += G_Lx(α1 − α2);
  `beside` (I tied by Rp to m, Lm from m to ground): [[g_p + g_n, −g_p], [−g_p, g_p + g_m + G_Lm]]·[α; β_m] = r,
  i_Lm += G_Lm·β_m; `q_to_gnd` (q held by Li to I, Rq to n, Rg to ground): [[g_p + g_n + g_q, −g_q],
  [−g_q, g_q + g_g + G_Li]]·[α; β_q] = r, i_Li += G_Li(α − β_q). Only the sum over islands joined by
  inductors is free of G_L (it is the eligible case's equation); every other row of the system
  carries the inductor's stage conductance, which depends on h and on the stage (not once per
  topology), and the corrected inductor current is a state: the history committed from the
  unshifted row must be committed again from the corrected one. On trbdf2 the γ-stage row x_g
  carries its own lost shift into i_L(γh), which the BDF2 stage reads: correcting x_1 alone
  leaves b·G_Lγ·β_g in i_L (measured i_Lm 4.3e-7 A off, enough for volts on 1 MΩ); exact needs
  the correction between the stages, before the LTE reads x_g. Treating the inductor currents as
  known states of the step instead (R alone, formed once) leaves α off by G_L/(g + G_L) of the lost
  shift (G_L = 2e-6 S for 1 mH at 4 ns, g = 1e-6 S): not exact. Not built: the stop condition
  (inside the step) and well over the ~200-line cap with the history recommit.

## A lone turn-on on a floating island (2026-12-02, fix/core-island-lone-flipper)

- **Diagnosis** (floating 325 V / 50 Hz bridge, 470 µF ‖ 1 kΩ, `pwl` + restart + split,
  `mode_selection='auto'`, dt 1.25e-7; instrumented `locate_islands`). On 3812daf1 the two
  D1 / D3 turn-on steps (a = 0.024366875 and 0.044366875 s) are bit-identical: the first
  solve decides D1 ON alone (bits 1000), so the island grouping (≥ 2 flippers) does not
  apply; D1's own OFF voltage reads −9.77e-4 V at x_prev and +7.07e-4 V on a trial solve at
  t → a (the trials carry a 3.37 mV common-mode offset, vD1 − vD3 = v_a + v_b − v_p, which
  the step-end solves do not: it is the round-off of the island's common mode, ~eps·325 V
  through Rs = 1 mΩ against g_off); Illinois ran 8 trials and collapsed onto a (t_new = a), so
  the pair turned on a step late (−1.4629e-8 C per window against −7.40e-10 C for D2 / D4).
  The pair's sum (crossing signals of D1 + D3 = v_ab − v_p) read on the same trials is
  −1.955e-3 V at a, −1.102e-3 V at 0.327 h, +6.51e-4 V at b: linear, root at 0.750 h, in the
  mode the trials use, in both windows.
- **Why the earlier attempt fixed one window only**: once window 243 moved, the trajectory into
  443 differed at round-off and its first solve decided **D3** ON alone (bits 0010). D3's own
  signal at the first solve is −1.359e-3 V, so it had no own crossing (`cross_scratch` = b +
  h), `flips()` was false and the attempt (which started from a flipper with a crossing) never
  ran; D1's own chord placed the event at 0.327 h and the step ended with D1 OFF at +0.65 mV.
  Which diode the first solve picks is round-off: the fix must not depend on it.
- **Why the attempt warned**: its cut's pre-event solve (stored as the left-limit row) carried
  the trial's common-mode offset: vD1 = +1.6846e-3 V, vD3 = −1.6846e-3 V (sum 0), past the
  post-run check's 1 mV band. Not a decision problem: the settle and the cut were right.
- **Fix** (`locate_islands`, `lone_island_kcl`): a decided OFF→ON diode alone on its floating
  island (no other decided flip there; with or without its own crossing) is located on its sum
  with an OFF, undecided partner on the same island whose forward current re-enters it, the
  partner whose summed chord crosses earliest (q(x_prev) < 0 < q(x_first)); the partner keeps
  its decided bit (the next piece turned it ON in every window measured). At the cut, when that
  diode flips there, its island's common mode is set by one exact step of the OFF diodes'
  leakage KCL (α = −Σ±g_off·v / Σ g_off; the OFF laws are linear and no branch inside the island
  sees a uniform shift): the cut row then reads vD1 = 0, vD3 = −4.7e-15 V. Without that step
  (measured) the test warns at both windows.
- **Numbers** (residual per 0.1 ms window, D1 / D3 windows 243 / 443 against D2 / D4 143 / 343):
  dt 2.5e-7: −5.3847e-9 everywhere, before and after (the base already located it there);
  dt 1.25e-7: −1.4629e-8 / −1.4629e-8 → −7.4015e-10 / −7.4015e-10 (D2 / D4 −7.4014e-10);
  dt 6.25e-8: −6.9264e-9 / −6.9264e-9 → −1.0110e-10 / −1.0110e-10 (D2 / D4 −1.0110e-10). The cut
  lands at a + 0.7500 h in both windows, as the D2 / D4 one. No post-run warning.
- **Scope**: the code runs inside `split_step` only (the split), and only when the decided mode
  turns on a diode on a floating island (a node set with no path to ground but through OFF
  diodes): a circuit without such an island never sets `lone_j`, and the correction runs only
  at a cut where that diode flips. Test:
  `test_split_locates_a_lone_turn_on_on_a_floating_bridge_on_the_pair_sum` (dt 1.25e-7 and
  6.25e-8, bound derived from the locator's band; fails on 3812daf1). (A first version of this
  entry said "an island with two lone turn-ons keeps the last one's correction": impossible, two
  decided turn-ons on one island make neither lone; the real gap was two ISLANDS, below.) A
  non-diode coupling into the island (a controlled source sensing it) is not checked by the KCL
  step.
- **Review of bde430e0: two floating bridges on one bus regressed; scoped to one island.**
  Two bridges (BR, BS) on the 470 µF ‖ 1 kΩ bus, BS's source OFS·dt later, dt 1.25e-7.
  Diagnosis (instrumented, D1 / D3 windows; diodes 0-3 BR, 4-7 BS): at OFS 0.3 the split step
  decides BR's D3 alone (bits 00100000), the pair sum locates it at 0.7629 h (D2 / D4 window:
  the same at 0.7629 h); BS's pair crosses 0.3 h later, in the NEXT step, inside the restart
  window the cut opened, where `restart_cut_at` locates stage 1's lone BS D1 (s1 = 10101000) on
  its own round-off voltage: no crossing, `cut = nan`, the pair ends late and BS__D1 is stored
  OFF 12 mV forward. In the D2 / D4 window the same locator found BS D2 alone at 0.057 h (that
  pair's own voltages carry no offset). OFS 2.0: BR located at 0.8134 h, BS's turn-on two steps
  later is again a `restart_cut_at` lone turn-on (stage 2 decides BS D3 alone, `cut = nan` on
  two successive steps; 9.9 mV forward). So the reviewer's E, not A / B / C: each split step had
  one lone island, the partner was the right one, no "others" re-test ran. On the base the
  first bridge's cut sat at the step start, which moved the second bridge's turn-on out of a
  restart sub-step. Locating E needs the island structure, the pair sum and the KCL step inside
  `restart_cut_at` (stage-1 / stage-2 / from_start brackets): estimated well over 100 lines, so
  not done. Scope instead: the lone path acts only when the run has exactly ONE floating
  diode island with every diode OFF (counted once per run), and never with a `b_extra_fn` or
  device losses (the KCL step does not see an injected current: review finding D). Also, cheap
  and needed regardless: a partner must have exactly one end on the island and neither diode
  may be gated (a gated device's OFF signal is a sentinel, finding C); the "others" re-test of
  a lone diode that is not the earliest crosser uses its pair sum (finding B). Finding A is
  moot under the scope (one island: one lone diode at most).
- Two-bridge table (residual in C per D1 / D3 window; reference = D2 / D4 window; held = post-run
  warnings): OFS 0: base +9.44e-9 (ref −2.65e-9), held 1; OFS 0.3: +3.38e-9 (ref −3.47e-9),
  held 1; OFS 0.6: −4.79e-8 (ref −2.70e-9), held 2; OFS 2.0: −1.70e-8 (ref −2.93e-9), held 1.
  bde430e0: −1.33e-9 / +1.62e-8 / −3.53e-8 / −6.75e-9, held 1 / 2 / 2 / 2. Scoped tip: the base
  at all four offsets, bit for bit (sha of times + states equal). None reaches its reference:
  the two-bridge case stays as before the fix (`docs/known-limitations.md`). The single bridge is
  unchanged by the scoping (−7.40e-10 / −1.01e-10 C at dt 1.25e-7 / 6.25e-8, as bde430e0).
  Test: `test_the_lone_turn_on_pair_sum_is_scoped_to_one_floating_island_and_no_injection`
  (two bridges at OFS 0.3 / 2.0 bit-identical to the zero-`b_extra_fn` run, no BS__D1 warning at
  0.3 — largest OFF forward 7.5e-8 V against the 1 mV check, 12 mV on bde430e0; a zero
  `b_extra_fn` on the single bridge leaves the late turn-on). It fails on bde430e0.
  Third review (fresh context, code reading, tip 9b807967): (1) the lone test accepted a
  diode with BOTH ends inside the island (a clamp across a series element on the AC side):
  it would be located at a pair-sum instant that is not its crossing — now the lone diode
  must have exactly one end on the island. (2) Known and left: a lone turn-on in a restart
  window opened by a gate edge or a source jump, and in the pieces after a gate edge, goes
  through `restart_cut_at` (own signal, no pair sum, no KCL step) as before — about 5–8 % of
  the steps of a 100 kHz stage at dt 1.25e-7; known-limitations says so. (3) An OFF
  branch-form diode's current unknown is not shifted with the island (off by g_off·α, about
  1e-12 A). (4) Scope is wider than "a floating bridge": with every gated device counted
  OFF, an H-bridge whose load sits between its two midpoints is one floating island, so the
  path can act on its antiparallel diodes (the sum is the loop voltage; untested); it also
  acts under every `mode_selection`, not only 'auto'. (5) The two-bridge test asserts
  bit-identity with a zero `b_extra_fn` only; a no-warning assertion on that pre-fix path was
  dropped (its lone location is decided at round-off).

## A lone turn-on inside a restart window; several floating islands (2026-12-02, fix/core-restart-window-lone-turn-on)

- **Diagnosis** (instrumented `restart_cut_at`, scope gate lifted in a scratch build; two
  bridges BR (diodes 0-3) and BS (4-7) on 470 µF ‖ 1 kΩ, dt 1.25e-7, D1 / D3 window 243).
  OFS 0.3: BR's turn-on is located by the split step; BS's falls in the next step, a restart
  step, where the call is `from_start` with stage 1's bits deciding BS D1 alone (post
  10101000) and stage 2's adding D3 (also 10101010). So it is NOT a lone turn-on there: two
  decided turn-ons on one island, which `restart_cut_at` located each on its own voltage. Those
  carry the island's common-mode round-off: at the step start D1 = D3 = −7.25e-5 V, at the
  SDIRK trial ends D1 +1.357e-2 / D3 −1.128e-2 V, on the trials (f = 0.05, 0.0025, …)
  D1 ≈ +1.24e-2, D3 ≈ −1.24e-2 V. D1's own chord crossed at 0.0053 h and Illinois collapsed
  onto the step start (t_new = t_from); the second call (stage 2 alone, D3) had D3 already
  positive at stage 1: `nan`. The pair's sum on the same states: −1.45e-4 V at the start,
  −1.8e-5 V at 0.05 h, +2.30e-3 V at h: root ≈ 0.057 h, where the D2 / D4 window's cut lands
  (0.056980 h, both diodes crossing on their own voltages, no offset there). OFS 2.0: BS's
  turn-on two steps later is a true lone one in a restart step (stage 2 decides D3 alone, its
  own signal has no crossing: `cut = nan`); its pair sum crosses at 0.9355 h, where the D2 / D4
  window's cut lands (0.935546 h). With the lone path in `restart_cut_at` alone, OFS 0 / 0.6 /
  2.0 reached their references but BS__D1 still warned (9.9 mV at OFS 2.0): the stored row was
  the left limit of BR's split cut, where BS's island (all OFF) read D1 +9.9 mV / D3 −15 mV —
  BR's KCL step corrected only BR's island.
- **Fix** (`run_transient.hpp`, about 90 net new lines; the lone search moved unchanged into a
  shared `lone_pair`, islands into `build_islands`). (1) `restart_cut_at` (the restart
  window's and the post-edge pieces' locator), split only: a lone turn-on is located by
  `lone_pair` on the stage brackets (x_a at t1, the trial at h); two or more turn-ons decided
  on one floating island by the two stages (all turn-ons, ungated, one end each on the island)
  share one signal, their sum (`locate_islands`' grouping without its own-crossing condition).
  (2) `lone_island_kcl` applies the OFF-diode leakage KCL step to EVERY floating island of the
  pre-side bits (on one island: the same operations as before, bit for bit), at the split
  step's cut and now also at a restart cut, after piece 1 and before its commit, when a
  located lone / grouped turn-on flips there (`lone_cut`).
- **Scope decision: lifted** to any number of floating islands (still none with a
  `b_extra_fn` or device losses, gated diodes, or a diode not with exactly one end on the
  island). Two-bridge table (D1 / D3 window, its D2 / D4 mirror = reference; held = post-run
  warnings): OFS 0: base +9.438e-9 → tip −1.328e-9 / −1.332e-9 (ref −1.332e-9), held 1 → 1;
  OFS 0.3: +3.383e-9 → −3.465e-9 (ref −3.465e-9), 1 → 1; OFS 0.6: −4.788e-8 → −2.704e-9 (ref
  −2.704e-9), 2 → 1 (BS__D1 1.5 mV gone); OFS 2.0: −1.695e-8 → −2.928e-9 (ref −2.928e-9),
  1 → 1. The remaining warning is BR__D1's at the start-up (and at its turn-off near 45 ms at
  0.6 / 2.0), the same text on base and tip. Over all 600 windows of each run no window's
  |residual| grew by more than 1e-12 C except 243 / 443 at OFS 0.3, whose magnitude goes
  3.383e-9 → 3.465e-9: the base's value had the wrong sign (error against the mirror 6.85e-9
  C), the tip's equals the mirror (error 1.0e-13 C). That is the one reading of "no worse"
  that does not hold literally; lifted on the error against the reference.
- **Limitation (2) repro**: one bridge plus a 100 kHz pulse source into 10 Ω (own loop to
  ground), an edge d·dt before every turn-on (phase-locked: 10 ms = 1000 periods, so all 5
  turn-ons of the 60 ms run are inside a window). Base, D1 / D3 window: d = 0.3 / 0.6 / 1.3 /
  2.3 → −1.461e-8 C (mirror −7.0e-10 … −7.3e-10); d = 3.3 (outside the 3-step window) and
  d = 20 → equal to the mirror. Tip: every d equal to the mirror (|diff| ≤ 6e-15 C); at
  dt 6.25e-8: −6.913e-9 → −8.79e-11 C. In those windows the D2 / D4 turn-on also went through
  the new path (lone D2 or D4 decided alone); its residual moved by ≤ 1e-15 C.
- Tests (`test_mode_pwl.py`, bound: `_mirror_windows`, the existing derivation, times the
  cuts per window): the restart-window case at dt 1.25e-7 / 6.25e-8 and d 0.3 / 1.3 (ratio to
  bound ≤ 1.3e-3; base 1.3e3), with a check that each turn-on lies within 3 steps after an
  edge; two bridges at OFS 0.3 / 0.6 / 2.0 (ratio ≤ 5e-3; base 298 to 1950) and no warning
  naming BS. OFS 0 is not tested: two identical bridges, which one takes the start-up warning
  is a round-off tie (BS__D1 at OFS 1e-6), and one window there reads 4e-12 C (ratio 0.18).
- Review (fresh context, measured base vs tip): claims (a)-(g) not refuted (bit-identical
  without the split / restart / a floating island, single bridge bit-identical, zero
  `b_extra_fn` gives the base's bytes, KCL before the commit, bounds derived). Fixed: the OFS 0
  test case (round-off tie, above) and three wording slips. Left, documented: `restart_cut_at`
  does not join two floating islands through a flipping diode as `locate_islands` does (an
  isolated bridge whose output side also floats; untested); the restart cut's KCL step uses the
  pre-side bits, so a diode piece 1 itself turned on counts as OFF (as the split step's). The old scope test is restated as
  `test_the_lone_turn_on_pair_sum_is_refused_with_an_injection` (a zero `b_extra_fn` changes
  both the one- and the two-bridge run; its "two bridges bit-identical to a zero injection"
  assertion was the scope this change lifts).

## The guard looks inside a collapsed transient (2026-12-02, fix/core-exact-flyback-settle)

- **Finding** (group C side observation F-3-3): `_flyback(False, 1.0)`, `engine='dsed'`, default
  selector, 1 ms: v_out 0.000 V; i_p 2.06141 A → 9.6e-8 A at every gate-off.
- **Mechanism, read with the settle instrumented** (the earlier hypothesis, "v_D1 = 0 at t+, a
  tie", does not hold): at t = 5 µs the held state is (v_C, i_p, i_s) = (−1.2e-9 V, 2.06141 A,
  −2.39e-8 A). D1 reads v_D = −23.88 V (the on-interval reverse bias, held by i_s through
  g_off = 1e-9 S): OFF by value, 24 V from V_th, no ladder. The projection of the mode
  (Q1 OFF, D1 OFF) collapses its fast cluster (τ = 2.62e-13 s, amplitude 2.06141 A) to
  (2.9e-11 V, 9.6e-8 A, −2.9e-20 A); the second cascade reads −2.9e-11 V: OFF. Guard: the judge
  from the projected state and from the held state (constraint re-initialised, no projection)
  at 100·h_e = 1e-10 s and 1e4·h_e = 1e-8 s: consistent (the transient is over), no reinit
  record (no ideal cut-set), no projection record either (its significance, 1e-3 of
  max(|x0|, iscale = 48 kA), misses 2.06 A): 4 checks, 0 repairs. Inside the transient D1's
  OFF signal reaches ~1.7e8 V (di_s/dt = −v_p/(N·L_lk) ≈ 7.7e14 A/s at t+).
- **Decision**: in `guard_check_`, after both judges confirm, a non-located event whose
  pending projection is at t (`proj_pending_ && proj_t_ == t`) calls
  `off_forward_in_collapse_` (out of line): when the projection removed more than half of a
  state above 1e-6 of the held state's largest entry, the settled mode is advanced from the held
  state to τ, τ/10, τ/100, τ/1000 (τ = the collapsed cluster's `fast_cluster_tau`) and an OFF
  diode breaking its law there (`breaks_law_`, the judge's test, with the ideal-path hold) makes
  the mode inconsistent: the LCP confirms or repairs, as for an impulsive re-initialisation. The
  settle, the judge and the LCP are unchanged; `'lcp'` / `'auto'` never reach the guard.
- **Numbers**: default = 'auto' bit for bit on the flyback (2 repairs in 20 µs, D1, 1.69e8 V and
  3.29e8 V); 10 ns output grid 16.3650910 V, fixed engine 16.3650913 / 16.3650914 / 16.3650918 V
  at dt 2.5 / 5 / 10 ns. The 16.357 V quoted for 'auto' was the trapezoid over the 300 event
  samples. i_s(0+)/i_p(0−) = 1/N within −8.6e-8 one 1 ns sample later.
- **Reach and cost**: bit-identity probe (36 arrays, default and 'shadow'): identical; its 1203
  confirmed non-located decisions called the new function once and never advanced. Exact test
  files: 45341 such decisions, 2349 calls, 409 past the significance test, 241 sent to the LCP,
  all in two circuits (`flyback_converter.yaml`, run by two tests, and
  `half_bridge_transformer_dc.yaml`); scoreboard (dsed, default)
  flyback_converter 1.37e-6 → 2.77e-7, half_bridge_transformer_dc 2.99e-6 → 2.61e-6.


## A floating island's stored pre-event rows; the bridge's two forms (2026-12-02, fix/core-split-bridge-held-diode)

- **(c) Diagnosis** (325 V / 50 Hz bridge, AC side grounded through 1 mΩ, DC side floating,
  470 µF ‖ 1 kΩ, V_th = 0.7 V, `pwl` + restart + split, dt = 1 µs; instrumented split_step).
  The step to t = 24.437 ms is not a cut: the first solve flips D1 alone (0.7135 V), the
  settle decides D1 + D3 ON, `locate_islands` finds no group (D3 has no crossing of its own)
  and no lone turn-on (D3 also moves), the located time lands within `snap_piece` of b, and
  the step keeps its pre-event solve x_first, OFF, as the stored row. That solve's island
  {p, n} common mode is round-off: the island KCL residual v_D1 + v_D2 − v_D3 − v_D4 has a
  median of 30 mV at dt = 1 µs on every all-OFF row (63 mV at 0.5 µs, also with the split off
  and with the rule off: C/h = 470 S against 4e-9 S of leakage); the pair's sum 1.383 V is below
  2·V_th, so OFF is right and KCL puts D1 at 0.6915 V. Under `'auto'` the same at-b row
  (24.438 ms, D1 0.70304 raw, 0.70076 corrected) plus two cut first-piece rows (44.4379,
  54.4376 ms: the event's left-limit row, x after the cut's first piece), which took the KCL
  only for a lone turn-on. Split off: no such rows (same round-off, never above V_th by luck:
  0.6949 V max).
- **Bisect over the recently landed mechanisms**: none is the cause. `island_cm` is off here
  (diodes touch the island); `lone_pair` / `lone_island_kcl` did not act (not a lone flip);
  `keep_located_crossing` sits in the LCP site and the settle row is not from it;
  `split_piece_min_dt`, `move_to_crossing`, the restart cut and its ramp-end probe did not run
  in that step. The guess (the split's right-limit mode store, F-5-9 family) held in kind: a
  raw solve stored on a floating island, as F-2-3 / F-5-9 and the lone flipper's cut row.
- **Fix**: the kept-at-b branch and the cut's first piece of `split_step` call
  `lone_island_kcl(diodes_snap)` whenever the run has a floating island (`float_islands > 0`,
  which already excludes `b_extra_fn` and device losses); the cut piece called it only for a
  located lone turn-on (a subset). `island` is the one `locate_islands` built for the step.
  The restart cut (`restart_cut_at`) is unchanged.
- **Numbers**: device_loss_summary violations, base → tip: settle 1 µs 1 → 0 (13.5 mV),
  0.5 µs 2 → 0; `'auto'` 1 µs 3 → 0, 0.5 µs 4 → 0; 2 µs 0 → 0 both. Test
  `test_split_floating_island_rows.py` (4 cases, all fail on 84d6d9b3).
- **Review (fresh context)**: over 56 runs (C 47 µF–1 mF, dt 0.25–2 µs, both selections)
  held-diode warnings 107 → 22 (≤ 6.8 mV, base up to 645 mV). The 22 are cuts whose left-limit
  row lies past the pair's crossing (pair sum 1.40846 V, auto, 470 µF, 0.6 µs; 1.41128 V, settle,
  1 mF ‖ 330 Ω, 1.5 µs): a location error; the KCL step splits the excess over the pair, so the
  partner is now named too (base named one diode, larger). Not fixed here (the cut's location).
  A DC-grounded bridge (AC side floating) runs the new code: event rows move ≤ 1.69 mV, grid
  samples identical. Without the split: 16 runs bit-identical (states, events, counters).
- **(a) Diagnosis only** (100 V bridge, 1000 µF ‖ 100 Ω, Rg = 1 MΩ, dt = 10 µs). First
  difference at the D1 / D4 turn-on step (23.69 → 23.70 ms). D1's chord crosses at 0.5437 h in
  both forms; D4's voltage is v_n, the DC side's potential held by Rg against C/h = 100 S
  (resolved to ~2e-6 V of a 2.6e-4 V swing per step): its chord crosses at 0.5472 h
  (conductance) and 0.5414 h (branch). The F-SB-4 locator refines the earliest crosser's own
  signal: D1 in one form, D4 in the other; cuts at 0.5428 h and 0.5330 h (9.8e-8 s apart), the
  bus 1.861e-4 V apart at 23.70 ms, 7e-9 V at 23.80 ms, identical at 30 ms. Against dt = 1e-7
  (91.751372533 V at 23.70 ms): conductance −2.22e-3, branch −2.40e-3; at dt = 5 µs the roles
  swap (−2.92e-3, −2.22e-3): neither form is right, round-off picks. The counter: all four
  turn-offs are unmoved in both forms, by different paths: branch's located residual is 1e-20 to 1.6e-11 A
  and the row's re-decision turns the diode back ON (back_on) every time; conductance's
  locator stops 6.5e-11 s early (6.4e-10 V on g_on = 1e3, τ > snap = 1e-11 s:
  `move_to_crossing` counts it) and at 20 / 40 ms the row also counts back_on, so one crossing
  is counted twice (6 against 4; 3 / 4 at 5 µs, 2 / 4 at 1 µs). A root fix locates a pair that
  turns on together on its sum on a resistor-held island too (the floating-island grouping
  generalised): a change to which crossings the locator groups, not attempted here; pinned by
  a non-strict xfail in `test_branch_form_switch.py` and a known-limitations row.

## The split's every solve takes a floating island's KCL common mode (2026-12-02, fix/core-rule-floating-bridge-peak)

- **Symptom** (rule + split + `control_tick='state'`, `device_path='interface'`): the bridge
  whose DC side floats (325 V, 1 mΩ, 470 µF ‖ 1 kΩ) read D2 / D4 `i_peak` 464.515 A at
  dt = 1 µs and 465.934 A at 0.1 µs against 466.668 / 466.667 A on the DC-referenced bridge.
  Truth for a turn-on located at the pair's crossing: 2 V_th / (Rs + 2/g_on) = 466.667 A (the
  zero-drop ON law closes 1.4 V onto 3 mΩ; the peak is that event's right limit).
- **Mechanism** (instrumented build): at the 14.437 ms step (1 µs) the settle's decided mode
  turned on D2 and D4, but over that step D2's own voltage rose 0.6875 → 0.7172 V while D4's
  FELL 0.6954 → 0.6843 V (their sum 1.3829 → 1.4015 V): the island's common mode, set by
  4 nS of leakage against C/h = 470 S, drifts at the solve's round-off (≈ 10 mV at 1 µs,
  0.1 V at 0.1 µs). Only D2 crossed on its own chord, so `locate_islands`' grouping (it needs
  each member's own crossing) and `lone_pair` (it needs one moved diode) both stood aside and
  the cut was refined on D2's own voltage: 0.347 µs early, left-limit pair sum 1.3935 V,
  right limit 464.515 A. At 0.1 µs the settle itself turned pairs on early: D2 / D4 at a
  sum of 1.3978 V (no sum crossing in the step), D1 / D3 at 1.120 V (each diode swung
  0.23 V in one step). D1 / D3 were not spared: their later turn-ons were as wrong (sum
  1.3817 V at 44.437 ms), but their peak is the start's turn-on, where the island starts
  at an exact zero. The DC-referenced bridge's floating AC side had the same error (D1 / D3
  at a sum of 1.3966 V at 24.437 ms), hidden the same way. The brief's guess (a per-event
  location error of the pair) held; the cause is the common mode in the settle's reading,
  not the cut location.
- **Fix**: every solve of the split's settle (not the LCP site, not Newton) on a run with a
  floating island (`float_islands`: no `b_extra_fn`, no device losses) applies the island's
  OFF-diode KCL step (`lone_island_kcl`) before any diode reads `x`, on its own island
  scratch (`solve_island_kcl`; `island` stays the locator's between its calls). Each diode
  of a pair then reads half the pair's sum, so the pair crosses together and the existing
  grouping locates it on the sum. A grouping of decided turn-ons without their own crossings
  (restart_cut_at's, shared with `locate_islands`) was tried first: it fixed 1 µs but not the
  premature turn-ons at 0.1 µs, and is not needed with this fix (not kept).
- **Numbers**: i_peak, all four diodes, both bridges: 466.667–466.677 A at 1 µs and 0.1 µs
  (before 464.515 / 465.934 on the floating bridge, 463.967 at 0.5 µs, 465.447 at 0.5 µs
  under `'auto'`, D1 / D3 467.176 at 1 µs `'auto'`). Every turn-on's left-limit pair sum
  1.400000 V; event times 4e-13 s apart between the two bridges. The bus v_p − v_n is
  unchanged (321.568218 V at the end); the floating island's potentials move to their KCL
  value (v_p + v_n = v_a on every all-OFF row, ≤ 1e-6 V; before up to 1.86 V).
  Item (a): over a 56-run reconstruction of the sweep (C 47 / 100 / 470 µF ‖ 1 kΩ and
  1 mF ‖ 330 Ω; dt 0.25, 0.5, 0.6, 1, 1.25, 1.5, 2 µs; settle and `'auto'`) held-diode
  warnings 18 → 0. Item (b) (the resistor-held bridge) is not a floating island: bit-identical,
  its xfail stays. The V_f = 0 floating bridge (`bridge1_vf0`, 10 µs) under the split: 45
  mask-cycle breaches → 0; at the rule's cycle steps the pair's sum is −0.4 to −4 mV (OFF)
  and the common-mode error ±2 mV, which at V_f = 0 alone forward-biased one diode; the bus
  stays within 1.4e-3 V of the rule-only run (`test_mode_pwl.py` split case rewritten to that).
- **Identity**: 70-run survey (two bridges, boost CCM / DCM, half-wave RL, Villard, the
  resistor-held bridge; five option sets; two dt): every split-off run (42) and every split
  run without a floating island (20) bit-identical in times, states, inner events, right
  limits and summaries; the 8 that moved are the two bridges' split runs, each toward 466.667 A.

## The three-phase floating bridge's peak: not a defect (2026-12-02, fix/core-three-phase-floating-bridge)

- **Report**: a three-phase bridge with a floating DC side "reads 131 / 111 / 155 A against
  about 174 A at dt = 1e-8, with or without the fix". Reconstructed: 325 V star (phases 0,
  ∓120°), 1 mΩ per phase, six PWL diodes (g_on 1e3, g_off 1e-9, V_th 0.7, no ON drop),
  470 µF ‖ 1 kΩ, DC side floating; twin tied to ground through 1 MΩ.
- **Truth**: in steady state one diode of the charging pair turns on first and alone carries
  only leakage (the tied twin: the 1 MΩ tie's 0.3 mA); the second turns on at its own V_th, closing 0.7 V onto 2 Rs + 2/g_on: 175 A.
  The exact engine's `i_peak` reads 175.000 A on the four diodes that are not in the start-up
  inrush (Dtc / Dbb: 140.7 kA, the capacitor charged from 0 V), on both circuits.
- **Readings** (`i_peak`, dt 1 / 0.1 / 0.01 µs): default 141.8 / 170.8 / 174.57 A; rule alone
  153.8 / 172.5 / 174.76; rule + split 175.000–175.017 (`'auto'` at 1 / 0.1 µs: the same). Floating
  and 1 MΩ-tied read the same to 1e-3 A. Every exact conduction onset above 1 A (36 per run,
  inrush included) lies inside the rule + split run's bracketing step at 1 and 0.1 µs; the bus at 60 ms agrees to 4e-12 V.
- **The reported numbers** are `max(res.i)` of the rule + split run at dt = 1 µs (131.0,
  154.8, and 110.8 A over 20–30 ms), not at 0.01 µs (174.1–174.8 A there). After the jump the
  current decays on 2 Rs + 2/g_on against 470 µF (τ 1.9 µs), so a row 0–1 µs after the event
  reads 106–175 A depending on where the event falls; those rows equal the 0.1 µs run's
  waveform at the same instants within 0.76 A (0.01 µs run: 0.82 A). The exact engine's own
  rows peak at 106.5 A. The peak is the event's right limit, which `i_peak` takes
  (`docs/losses-and-thermal.md`). The guess (three-diode islands break the pair invariant)
  did not hold: no fixed-engine decision departs from the exact engine's here.
- **What is wrong**: only the options without the split, whose turn-on is first order in dt
  (a known property, now with this bridge's numbers in `docs/known-limitations.md`). No code
  change; pinned by `test_split_floating_island_rows.py::test_three_phase_bridge_peak_is_the_second_diode_turn_on`.
