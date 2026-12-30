# Tasks: per-variable nominal values and units on results

Each phase is sized for one builder, about 150k tokens, with the full gate from `AGENT_RULES.md`.
Every phase ends with the undeclared path bit-identical: pwl every cell, trbdf2 380/380, exact
36/36, rows and call dumps. Row numbers (L1, T1, …) refer to the inventory in `design.md` §2.
Tick a task only when its whole text holds with a test.

## 1. Units on results (B), with no numerics touched

- [x] 1.1 Add `state_units` to `SimulationResult`, filled by the kernel from the circuit
  domain tables where it fills state names, on all four configurations. Add `res.unit(probe)`
  in the binding for `v(node)`, `v(a,b)`, `i(dev)`, `p(dev)` and state names. A cross-domain
  `v(a,b)` or a multi-reading expression raises `ValueError` naming it.
  Done as decided in `design.md` §5.4: both are computed when read from the run's circuit
  (`ir/units.hpp`, `_pulsim.probe_unit` / `state_units`), not stored by the kernel, so every
  engine's result (the dsed one assembled in Python too) has them at no run cost.
  Test: `test_result_units.py` (buck, thermal, PMSM, magnetic on all four configurations).
  Review 2026-12-28 fixes (design §5.4, "a wrong unit is worse than none"): through unit follows
  the across unit, `?` where the circuit does not establish it; induction-machine flux nodes
  `V*s`, DC-machine shaft `rad/s` / `rad`, magnetic and mechanical loss entries `W` / `J`,
  thermal `p(dev)` `degC*W` everywhere; tests `test_result_units.py` (reference set x 4 engines).
- [x] 1.2 Add a `"units"` map to `device_loss_summary` entries, through the new module
  `pulsim/_units.py`. Check the summary's bytecode against its ratchet, and wire through an
  existing helper if needed. No ratchet on the summary exists in the tests; measured on the
  2-switch buck (trbdf2, 4 entries): 10 064 -> 11 969 opcodes per call (one call at the end);
  a device in a thermal / mechanical network takes that domain's units (a thermal resistor's
  `i_rms` W, `P_avg` degC*W);
  `simulate()`'s ratchet is unchanged (the summary does not run in it).
- [x] 1.3 Add a `unit` field to the members of `commutation_events` / `reinit_records`. Make
  the scope and the AI-guide line read `res.unit`, swapping a line in the guide so it stays
  within 32 KiB. Done as a `units` map (member -> unit) on each record, the loss summary's
  shape; the scope labels each axis from `state_units`, the table `res.unit` reads; the guide
  went from 32 026 to 32 001 bytes.
- [ ] 1.4 Docs: remove the "Result traces carry no unit" row from `docs/known-limitations.md`
  (Node domains) and the matching row in the 3.2 list. Add a CHANGELOG entry and the stubs.
  partial: the known-limitations row, `docs/domains.md` "Units on results", the CHANGELOG and
  the stubs (`_pulsim.pyi`, `scripts/stubs_overlay.pyi`) are done; the 3.2 list
  (`pulsim_wt/LIMITACOES_3.2.md` §3.5) is outside this tree and is not edited.
- **Oracle:** the Node-domains row disappears. Expected units:
  - a thermal node reads `degC`, its heat flow `W`;
  - a PMSM speed node reads `rad/s`;
  - a magnetic pin reads `A` / `V`;
  - every loss key has a unit.
- **Pinning test:** `python/tests/test_result_units.py`, covering one circuit per domain and
  all four engines. All references stay identical (no numerics).
- **Risks:**
  - ratchets on `device_loss_summary`;
  - a stub-surface change (CI runs `--check`);
  - dsed results built in Python (`_dsed_dispatch`) need the table too.

## 2. Nominal declaration, storage and the acceptance battery

- [x] 2.1 Add `CircuitBuilder.set_nominal(name, value, *, through=None)`, with validation
  (finite, > 0, a state-less device refused by name), `Circuit.nominal_of`, the YAML
  `nominal:` key both ways (loader and emitter), and `value_hash` folding nominals in only when
  some are declared. Done as decided in `design.md` §5.1 "Phase 2 decisions": YAML key
  `nominals:` (IR document list both ways; netlist `circuit.nominals:` map, read);
  test `test_nominal_declaration.py`; the 114 references' value / structure hashes unchanged.
- [x] 2.2 Lowered tables: `nominal` (per unknown) and `row_nominal` (per residual row, by the
  ρ rule of `design.md` §5.1), both empty when undeclared. Add `NominalView` in
  `SimulationOptions`, `TrBdf2Options` and the dsed adapter. No consumer yet.
  `Circuit::nominal()` / `row_nominal()` (`Circuit.nominal_tables()` in Python); branch rows
  by the rule recorded in §5.1; `simulate()` does not fill the view yet (§5.1).
- [x] 2.3 Add `pulsim.suggest_nominals(builder)` in the new module `pulsim/nominals.py`. It
  returns `{name: (value, reason)}` and applies nothing.
- [x] 2.4 Add `python/tests/test_scale_invariance.py`, the battery of `design.md` §4. Today's
  failing cells enter as `xfail(strict=False)` with their measured values (the kz = 1e6 bridge
  refusals on three engines; the trbdf2 kv = 1e-6 loss +2.1e-3; the count spread; the pwl
  10 MV warning). Add the undeclared-path control.
  As built (§5.1 "Phase 2 decisions"): 120 cells, 63 pinned (+1 round-off decided); the bridge refuses on all four
  engines; the µV loss shift is inside the §4 band (the cell fails on counts); the 10 MV
  warning does not appear at the battery's kv = 1e4; no nA flyback (phase 3's clamp test).
- [x] 2.5 Copy the battery's circuits into `pulsim_wt/tools/battery`.
  Done (N7): `tools/battery/scale_cases.py` (added, nothing there edited): the four circuits,
  `grade`, and a table of the worst per-unit deviation per engine and voltage level.
- **Oracle:** the hash of all 114 references is unchanged, YAML round-trips with nominals, and
  the battery runs with every xfail reproducing its recorded value.
- **Pinning tests:** `test_nominal_declaration.py` and the battery.
- **Risks:**
  - a binding-surface change;
  - a builder that renumbers unknowns must carry nominals by name (test with a coupled winding
    and a saturable core).

## 3. Local error and output tolerances per state (first numeric relief)

- [ ] 3.1 trbdf2 / esdirk43: `est_sc_k = atol·ν_k + rtol·max|y_k|` (T1), and the same for T3,
  T4, T5, T7, T8 and N12. T6 takes a per-variable floor.
  - partial (N7, 2026-12-29): T1 only, on SDIRK22 / TR-BDF2 / ESDIRK4(3) (`est_at[i]`, the
    floor per differential state: a capacitor takes the larger nominal of its two nodes, an
    inductor its current's; `sim::Simulation` fills `TrBdf2Options::nominal`). Missing: T3,
    T4, T5, T7, T8, N12, T6 (still the scalar atol), so the nanoampere clamp oracle (no
    differential state: T8 decides it) is not reached; the q rows keep `atol·q_atol` (T2).
    Measured against the oracle below (scaling battery, worst per-unit reading at kz = 1):
    trbdf2 2.1e-3 -> 4.1e-5 at kv = 1e-6 (the halfwave's freewheel-diode loss: the 1e-5
    oracle is not met), 1.6e-4 -> 1.8e-6 at 1e-3, 1.2e-5 -> 1.6e-7 at 1e3, 1.5e-5 -> 1.9e-6
    at 1e6; esdirk43 5.7e-6 -> 3.0e-7, 1.3e-7 -> 2.3e-8, 1.8e-8 -> 6.3e-9, 1.7e-8 -> 6.3e-9.
    Halfwave steps 1091 .. 2665 -> 1930 .. 2046 (base 1991): within 5 %; reject counts are
    not (trbdf2 bridge 63 .. 111 against 84; 4 .. 8 rejects where the base has 0 on the buck
    and the thermal RC at kv = 1e-6). 62 -> 42 failing battery cells, re-pinned as measured.
  - partial (N8, 2026-12-30): T3, T4, T7, T8, N12 and the event tolerances E24 .. E26 read
    `atol x nominal` too (`atol_u` per unknown, `atol_r` per row; a current is judged at its
    row's nominal). Left on the scalar: T2 (the q rows, already per row), T5 (transmission
    lines), T6. The nominal is capped at 10x the largest magnitude of its kind (review of
    N7, M1; no absolute term, so the cap is the same per unit at every level).
    Battery, worst per-unit reading at kz = 1 (kv = 1e-6, 1e-3, 1e3, 1e6): trbdf2
    3.2e-09, 8.7e-09, 8.9e-09, 7.8e-10 (N7: 4.1e-5, 1.8e-6, 1.6e-7, 1.9e-6; the halfwave oracle 1e-5 at kv = 1e-6 is met);
    esdirk43 6.5e-09, 2.2e-09, 2.3e-10, 2.3e-10 (N7: 3.0e-7, 2.3e-8, 6.3e-9, 6.3e-9). The tables are set up before the start code
    (after it, the thermal RC rejected its first 7 trial steps at kv <= 1e-5: review L3, cured). The
    microampere buck (kz = 1e6, kv = 1e-6) still rejects hundreds of steps: its Newton tests are
    absolute (5.2 on trbdf2, not started).
  - N9 (2026-12-30): the nominal is used as declared over the run's first 1e-6 of its span (a
    cap that followed a zero start down left the error test relative only: forced steps on 80
    runs declared at twice their peaks 30 -> 3, all 3 also forced undeclared; left: 1 on the
    tests' half-wave at the diode's first turn-on, undeclared 0); the cap warning names declared nominals only (16 of 80
    honestly declared runs named a default `i(V)`, now 0). Battery: every cell passes or
    matches its pin (132 passed, fuzz seeds 0..60 clean); its worst-per-unit table was not
    re-measured.
- [ ] 3.2 dsed: the output rule's per-state `atol·ν_k` (D1–D3).
  Not started: `output_tol_` is per dsed state and per output row; it needs the map from a
  mode's states (`state_row_indices`) to the unknowns' nominals and the adapter's `nominal`
  view filled from `_dsed_dispatch`.
  Still not started in N8 (the dsed adapter now receives the nominals for its pivot test
  only, 4.1). The clamp oracle was not run either.
- [ ] 3.3 Run the cost gate on the undeclared path: LTO, ≥ 7 interleaved rounds, control copy.
  - N7 (2026-12-29): measured for this round's C++ (44c652acf against 6195a81b8, archive
    builds with LTO, 15 interleaved rounds, a byte copy of the base as control; fixed-engine
    and trbdf2 cases, instructions per step). The run ended after this text was committed:
    its numbers are in the handover's N7 section. Not ticked: the later phases' cost is theirs.
  - N9 (2026-12-30): N8 cost the undeclared `trbdf2` / esdirk43 path up to +1.44 % per step
    (carried by a714b07dd's per-unknown branch in the interpolation test); now at most +0.30 %
    on the review's five circuits per engine and the two N-line cases (LTO archive builds
    against fbe92e9b8, 11 interleaved rounds, control within 0.03 %; the handover's N9
    section). Not ticked: the later phases' cost is theirs.
- **Oracle:**
  - Battery cells: the trbdf2 halfwave at kv = 1e-6 within 1e-5 of the kv = 1 run (today
    +2.1e-3).
  - Step and reject counts within ±5 % across kz × kv (today trbdf2 rejects 111..191,
    esdirk43 43..140, dsed rows 10 669..11 575).
  - The nanoampere clamp case (`known-limitations.md`: 244 rejects) at ≤ 69 rejects, with a
    nominal on the clamp branch.
- **Pinning tests:** the flipped battery cells, plus a new test on the clamp case with
  nominals declared.
- **Risks:**
  - The tolerance tightens on small states: a nominal set too small multiplies the steps.
    The docs say a nominal is a magnitude, not a precision, and the battery's cost bound
    catches it.
  - The cost of per-state loads: use form (b) branches out of line.

## 4. Linear solver and weak-conductance tests on the scaled matrix

- [ ] 4.1 Pivot tests L1 and L2 become `|pivot| < 1e-14·ρ_r/ν_c` when nominals are declared.
  Pivot choice is unchanged.
  - partial (N8, 2026-12-30): L1, the full factor's test (`sparse::PivotNominal`, set on
    every factor of the cache by `sim::Simulation` and by the dsed adapter): a pivot under
    the absolute 1e-14 passes at `1e-14·ρ_r/ν_c`, only where `ρ_r/ν_c < 1` (a nominal never
    tightens it). L2, the partial refactor's test, is unchanged: it falls back to the full
    factor. Direct LU test: `test_pulsim_lu_solver.cpp` (a matrix scaled by 1e-15: refused
    bare, factored with nominals, a pivot 1e-15 of its row still refused). Battery: the
    bridge at kz = 1e6 runs on pwl, trbdf2, esdirk43 and dsed and reads v_C within 1e-6 of
    its kz = 1 copy (`test_nominal_cap_and_derived.py`); undeclared it is refused as before.
    kz = 1e9 was not run.
- [ ] 4.2 `kWeak` / `kWeakResistor` / `find_islands` (L3–L5) become `1e-6·ρ/ν`. Apply the
  rcond test (L9) and the right-limit QR (L11) to scaled rows.
  - partial (N7, 2026-12-29): the `1e-6·ρ/ν` weak rule exists at one call site only, the
    fixed engine's Newton step test (5.2's N7 note: `NewtonWorkspace::dx_weak_g`). `kWeak`,
    `kWeakResistor`, `find_islands`, L9 and L11 are untouched. 4.1 and 4.3 not started.
- [ ] 4.3 Diagnose the dsed refusal at kz = 1e6 ("settled diode mode violates the law of D4")
  before converting it: likely D10 / D11, but confirm the mechanism with numbers. Convert the
  band that decides it.
  - done (N8, 2026-12-30): not D10 / D11. The refusal is the cache's LU pivot test at node
    n (pivot about 1e-15 S under the absolute 1e-14): dsed's port problem (`port_solve_` ->
    `cache_.solve_at`) factors through the same cache and `refuse_on_island_` relabels the
    singular factor as a floating island. pwl, trbdf2 and esdirk43 fail at the same pivot.
    Cured by 4.1 on all four engines; no dsed band was converted.
- **Oracle:** the 1e4 Ω bridge at kz = 1e6 and 1e9 runs on pwl, trbdf2, esdirk43 and dsed
  with nominals declared, taking 10 of 10 recharges, with v_C per unit within the battery band
  (today all three engines refuse). With no nominal declared it still refuses with the same
  message (bit-identity of the undeclared path).
- **Pinning tests:** the battery cells; a direct LU test on a matrix scaled by 1e-15 that is
  refused undeclared and factored declared.
- **Risks:**
  - accepting a near-singular matrix whose solution is round-off (keep 1e-14 on the scaled
    matrix; compare against `pwl` at g_off 1e-13);
  - the ON-group ratio 1e16 row (3.2 §3.3) may move: report it.

## 5. Newton tests per unknown and per row, opt-in per call site

- [ ] 5.1 Diagnosis first, capped at 30k tokens: rebuild the "near-floating subnet with a
  Newton device aborts at dt 2 ns" and "saturable primary refused at t = 0" cases. Measure
  whether the absolute `tol_dx` / `tol_res` or the 2L/h residual decides them. Record the
  result either way. The relief is a hypothesis until measured.
- [ ] 5.2 Add a `NewtonScaling` flag on the solve config: `|dx_k| < tol_dx·ν_k`,
  `|r_r| < tol_res·ρ_r`, and the `4·eps·max(|x_k|,ν_k)` floor (N1–N6, N10). Turn it on at the
  pwl transient step and the trbdf2 stage solves only when nominals are declared. The DC
  cascade (N9) stays absolute.
  - partial (N5, 2026-12-29): the step test only, on the fixed engine only
    (`NewtonWorkspace::dx_scale`, filled by `run_transient` from the declared nu): a step also
    passes when every `|dx_k| < tol_dx·min(max(1, ν_k), 10·max(1, ‖x‖∞))` (never tighter than
    today; nothing declared or every ν ≤ 1: bit for bit). Pinned by
    `test_newton_nominal_scaling.py` (the floating-island stall, ν ≤ 1 identity, a 1e6x nominal,
    the DC chain untouched). Missing: the per-row residual test `|r_r| < tol_res·ρ_r`, the
    `4·eps·max(|x_k|, ν_k)` floor (moot while the test only widens), the trbdf2 stage solves.
  - N7 (2026-12-29): the weak island. With nominals declared, a step that fails the test
    on node voltages only passes when those nodes form an island (couplings above
    `1e-6·ρ/ν` inside, at or below it to the rest, read from the iteration's Jacobian: 4.2's
    rule at this call site), they moved together within the per-unknown test, the step
    changes the island's summed KCL by at most 16 eps of what its rows sum, and the common
    step is within 1e-4 of its kind's magnitude (`pwl::newton_nominal_island_dx_ok`,
    `res.newton.nominal_island_accepts`). A branch row with its own current (an inductor)
    ties its two nodes only when its node coefficient over its own coefficient exceeds the
    weak conductance (on a restart or split sub-step `h/2L` falls below it and the node
    past the inductor is an island of one); plain Newton steps only (a damped step's `J`
    is not the one solved). The common mode is not pinned by the summed KCL
    (`step/island_cm.hpp` is trbdf2's): the stored island voltage keeps its round-off.
    Measured on the 12-device cut (`test_weak_island_newton_stall.py`, xfail removed):
    2433 of 72 306 solves at the budget and 184 round-off accepts before; 0 and 0 after
    (72 136 solves, 23 424 island accepts, 213 248 iterations); the bus equals the
    undeclared run within 1e-6 and the tied control within 1e-5 of 400 V.
    PulsimGUI example 22 (0.5 s, dt 0.5 us) with 400 V on its eleven voltage nodes runs to
    0.5 s: 16 of 2 882 098 solves at the budget, 0 round-off accepts, 0 dt halvings (N6:
    0.3647 s at the 1150 s cap, 4.7 % at the budget). With the three motor phases left
    undeclared: 0.2976 s at the cap, 1.2 % at the budget (the failing step is on an
    undeclared node: the rule needs a nominal on every node of the island).
  - N8 (2026-12-30), derived nominals: an undeclared node follows the largest nominal declared
    on a same-unit node of its galvanic network, a node row the largest declared current
    (`CircuitBuilder::nominal_tables(node_unit)`; only on the declared path). Example 22 with
    the DC bus alone declared: tables equal to the eleven-node declaration; 0.5 s reached,
    16 of 2 882 098 solves at the budget (0.00056 %), every state's rms / average / last /
    max equal to the fully declared run (difference 0). Known cost (review, 2026-12-30): a
    95 uV sense node beside a declared 325 V bus is judged at 325 on trbdf2 (4.2e-4 against
    3.4e-5 undeclared) until it is declared; documented, no per-unknown cap yet.
- [ ] 5.3 The trbdf2 "unresolvable" test becomes per node (N11).
- [ ] 5.4 Run the device × range matrix: MOSFET L1, IGBT, Shockley, Lauritzen, saturable
  inductor, at nA, µA, A and kA, with nominals from `suggest_nominals`. Grade each reading
  against dsed (value oracle) before landing. Fuzz seeds 0..60 at 1e-12.
  - N8 (2026-12-30): run UNDECLARED as the bit-identity control (MOSFET L1, IGBT, Shockley,
    saturable inductor x nA / uA / A / kA x pwl / trbdf2 / esdirk43; `.scratch/n8/matrix54.py`):
    48 of 48 cells equal to the N7 package. Not run with `suggest_nominals`, not graded
    against dsed, Lauritzen not in the matrix.
- **Oracle:**
  - the battery's Newton-device circuits (buck MOSFET L1) are per-unit invariant across
    kz × kv;
  - the "rows of minute steps after an edge" KCL (3.2 §3.1: 1.2e-7 A) is at the ordinary
    rows' level (4.0e-10 A, scaled) with nominals declared;
  - 5.1's cases move as 5.1 measured, or are reported as not touched.
- **Pinning tests:** the battery; `test_newton_nominal_scaling.py` (the DC cascade's 10.7 V
  spurious-root circuit still converges to the physical root with nominals declared).
- **Risks:**
  - trap 1 (spurious root) if a large nominal loosens a test; mitigated by the DC exclusion
    and the root test;
  - trap 4 (device laws smooth to 1e-12) on tightened nA tests; mitigated by the floor and the
    device × range matrix.
  - Biggest risk of the change.

## 6. Commutation, hold and restart bands

- [ ] 6.1 `held_tolerance` (E1, E2, E4): the `1` becomes the port's ν. V_f enters the current
  band through g. Update all call sites (E17, E23).
- [ ] 6.2 Per-port `CircuitScale` (E5–E8, E10–E16, E30–E35). The 1 V / 1e-12 A floors become
  ν_v / ν_i.
- [ ] 6.3 First locate the band that skips 6 of the battery buck's 100 gate-edge right limits at
  kv = 1e4 (its pwl P_D +3.4e-4: design §5.1 "Correction (N4)"). pwl restart floors R1–R7 and right-limit tests E18–E22. Convert the trbdf2 bracket
  tolerances E24–E29 and the consistent restart N13–N17.
- [ ] 6.4 dsed significance and law bands D4–D11, and the Illinois value stop E36.
- [ ] 6.5 Trace the pwl 10 MV "held in a state its commutation rule forbids" warning to its
  band and convert it.
  - traced, not converted (N7, 2026-12-29): the text comes from the reader
    `python/pulsim/_diode_state.py` (`off_fwd` / `on_rev`, absolute 1e-3 V bands), emitted in
    `python/pulsim/__init__.py`. Not reproduced on today's head: the battery's halfwave
    (V_f form and V_th = 0.7·kv form) and bridge on pwl at kv = 1, 1e3, 1e4, 1e5, 1e6 give no
    warning and 0 rule violations. 6.1 .. 6.4 not started.
  - done (N8, 2026-12-30): reproduced with the design's own script (halfwave, V_th form,
    pwl at dt = 1e-7: one sample 1.7 mV past the 70 kV threshold at kv = 1e5 and 1e6, eleven
    samples at 1e7; nothing at dt = 1e-6, which is why N7 saw none). The reader's bands are
    1e-3 of the diode's nominal when nominals are declared (`_scale.node_nominal`, read only
    where a violation was found): no warning at kv = 1e5 .. 1e7 declared
    (`test_readers_nominal.py`). Undeclared: unchanged. 6.1 .. 6.4 not started.
- **Oracle:**
  - the battery's commutation counts are per-unit invariant;
  - the pwl kv = 1e5 warning is gone;
  - the dsed projection record lists the forward secondary (3.2 §3.4: 7–9 % of dW unlisted
    today);
  - the references with honest nominals move only within round-off, or are graded against
    dsed.
- **Pinning tests:** the battery; a forward-converter record test; the mixed-scale netlist
  (µA copy beside kA copy) is invariant to ≤ 1e-6 on trbdf2 (today 1.2e-4).
- **Risks:**
  - Commutation decisions flip at round-off. Fuzz seeds 0..60, `strict=False` where round-off
    decides, and compare derived readings on every reference (feature on versus off) against
    dsed.
  - This phase may need splitting into a shared/pwl half (6.1–6.3) and a dsed half (6.4–6.5)
    if it exceeds the budget.

## 7. Readers, warnings and documentation

- [ ] 7.1 Readers P1–P5, R8 and L10 read ν from the result through the new module
  `pulsim/_scale.py`. The implausible-voltage warning judges a declared node against its own
  nominal (O4, P6). Hints (D12) are in the node's nominal.
  - partial (N8, 2026-12-30): `pulsim/_scale.py` exists (`node_nominal`, declared or
    derived) with one reader on it, the diode forbidden-state check (6.5). P1 .. P5, R8, L10,
    the implausible-voltage warning and the hints are untouched.
- [ ] 7.2 Add a "Scaling and units" docs page. Tolerance pages state "per unit of nominal"
  when declared. Update `known-limitations.md` rows by their measured outcome. Add a CHANGELOG
  entry.
  - partial (N7, 2026-12-29): the page (`docs/scaling-and-units.md`, three worked examples
    with the reading before and after declaring), the CHANGELOG entry and the floating-island
    row are written. The tolerance pages do not say "per unit of nominal": only the Newton
    step test and the local-error floor are (the page's table says which).
- [ ] 7.3 Remove every remaining battery xfail, or keep it with its measured reason.
  - partial (N7): the weak-island xfail is removed. The battery has no xfail: its 42 failing
    cells (of 141) are pinned in `MEASURED` with the measured number. 7.1 not started.
  - N8: 45 pinned cells -> 32 failing of 141 (35 pinned: three pass unperturbed and are kept as
    round-off pins). Cured: the six refused bridge cells at kz = 1e6 (4.1), the thermal RC's
    rejects, the halfwave drifts. Left: step / reject counts beyond 5 % (dsed rows, the bridge and
    halfwave rejects, the microampere buck) and the bridge's diode-state warning on trbdf2 / esdirk43.
- **Oracle:** the battery is green or every xfail is justified. No reader floors at 1 pA or
  1 mV on a declared nominal (diode forbidden-state check at a 1 µV, 1 nA diode with nominals
  declared).
- **Pinning tests:** the battery; `test_readers_nominal.py`.
- **Risks:** reader bytecode ratchets; the cost of the post-run diode check (measure the whole
  `simulate()` on trbdf2).
