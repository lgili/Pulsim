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
- [ ] 2.5 Copy the battery's circuits into `pulsim_wt/tools/battery`.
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
- [ ] 3.2 dsed: the output rule's per-state `atol·ν_k` (D1–D3).
- [ ] 3.3 Run the cost gate on the undeclared path: LTO, ≥ 7 interleaved rounds, control copy.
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
- [ ] 4.2 `kWeak` / `kWeakResistor` / `find_islands` (L3–L5) become `1e-6·ρ/ν`. Apply the
  rcond test (L9) and the right-limit QR (L11) to scaled rows.
- [ ] 4.3 Diagnose the dsed refusal at kz = 1e6 ("settled diode mode violates the law of D4")
  before converting it: likely D10 / D11, but confirm the mechanism with numbers. Convert the
  band that decides it.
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
- [ ] 5.3 The trbdf2 "unresolvable" test becomes per node (N11).
- [ ] 5.4 Run the device × range matrix: MOSFET L1, IGBT, Shockley, Lauritzen, saturable
  inductor, at nA, µA, A and kA, with nominals from `suggest_nominals`. Grade each reading
  against dsed (value oracle) before landing. Fuzz seeds 0..60 at 1e-12.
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
- [ ] 7.2 Add a "Scaling and units" docs page. Tolerance pages state "per unit of nominal"
  when declared. Update `known-limitations.md` rows by their measured outcome. Add a CHANGELOG
  entry.
- [ ] 7.3 Remove every remaining battery xfail, or keep it with its measured reason.
- **Oracle:** the battery is green or every xfail is justified. No reader floors at 1 pA or
  1 mV on a declared nominal (diode forbidden-state check at a 1 µV, 1 nA diode with nominals
  declared).
- **Pinning tests:** the battery; `test_readers_nominal.py`.
- **Risks:** reader bytecode ratchets; the cost of the post-run diode check (measure the whole
  `simulate()` on trbdf2).
