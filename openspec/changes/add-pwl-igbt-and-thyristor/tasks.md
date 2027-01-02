Status (closeout 2026-11-19): open boxes — 1 release (8.1), 4 blocked (4.3 by the exact-engine track's ownership of `dsed/scheduler.hpp`; 4.4 and 5.7 for their dsed column only, by 4.3; 9.1 by the integration batch's full ctest). No box is open for work this track can do.

## 1. Law and stamp
- [x] 1.1 (done in `models/switched_diode.hpp`: `Params::Gate {None, Held, Latching}`, `I_H`, gate bit `g`; reverse blocking is the diode itself, no field) `models/gated_diode.hpp`: `Params {g_on, g_off, V_f, V_th, I_H, mode, reverse_blocking}`; `turn_on_voltage`, `branch_current`, `decide(c, g, v)`, `crossing_signal(c, g, v)`; validation by name
- [x] 1.2 (Held and Latching rows of `decide` / `crossing_signal` with the gate off; no `reverse_blocking=False` row: that IGBT is `add_switch`) C++ law tables: every `(mode, c, g)` row of the design table at `V_f ± ε`, `I_H ± ε`; `reverse_blocking=False`, `V_f = 0` gives `c = g`
- [x] 1.3 Stamp through `stamp_switch_fixed(..., v_drop_on)`; C++ stamp-delta test (`J` unchanged between modes, `b` gains `∓g_on·V_f` only when `c = 1`)

## 2. Pool, mask and record
- [x] 2.1 `DevicePool::add_gated_diode`; event state carries `(c, g)`; effective-mask construction (commanded bit → `g`, cache key ← `c`)
- [x] 2.2 (`result.gate_states` = commanded gate `g`, `result.switch_states` = stamped state `c`; the missed-turn-on check of `_diode_state` reads `g` again, DECISIONS 15) Result records the commanded and the effective state per step under distinct names
- [x] 2.3 Test: `SwitchStateMask(num_switches)` with `.set(i, True)` for the gate; control case proves forward conduction before any blocking assertion

## 3. IGBT
- [x] 3.1 `CircuitBuilder::add_igbt(..., V_ce0, reverse_blocking, V_th)`; `FutureWarning` when `reverse_blocking` is left at its (stage-1) default
- [x] 3.2 Test: +10 A, `V_ce0 = 0.9 V`, `R_on = 10 mΩ` → `v_CE = 1.000 V`, 10.0 W (DC op, `pwl`, `trbdf2`), 1e-9
- [x] 3.3 Test: −100 V applied, gate on → `i = −1e-7 A`; gate off with +100 V → `i = +1e-7 A`
- [x] 3.4 (tautological: `reverse_blocking=False` IS `add_switch`; ungated circuits WITH diodes are covered by the 45-checkpoint golden compare, ALL IDENTICAL) Test: `reverse_blocking=False`, `V_ce0 = 0` bit-identical to the pre-change `add_igbt` on a three-phase VSI (states, mask record, loss summary)
- [x] 3.5 Test: hold at `V_ce0 ± ε` with the gate on, `min(i) ≥ −1e-9 A` on every engine
- [x] 3.6 Preflight / abort message names the IGBT when an inductive current has no path

## 4. Decision sites
- [x] 4.1 `pwl`: event iteration, sub-step watcher, seeding, DC operating point
- [x] 4.2 `trbdf2`: crossing signal, held tolerance, forbidden-state check
- [ ] 4.3 `dsed`: predicates and settle — BLOCKED BY the exact-engine track: `dsed/scheduler.hpp` (its diode list, zero-band settle and event decisions) is owned by that track and nobody else edits it (STATE.md); the specification it needs is DECISIONS 12. Until then dsed refuses gated devices by name (`feature='gated_diode'`), DECISIONS 2
- [ ] 4.4 Per-site test: gate held off under forward bias → `|i| ≤ g_off·|v|` on `pwl`, `trbdf2`, `dsed` — BLOCKED BY 4.3 for the `dsed` column only. pwl and trbdf2 done (closeout, `test_igbt_thyristor.py`): `test_gate_off_device_never_turns_on_under_a_rising_forward_voltage` (sine ramp crossing V_th inside a 7 µs step: event iteration / sub-step watcher on pwl, crossing signal on trbdf2; control conducts 9.1 mA) and `test_gate_turned_off_on_a_step_boundary_blocks_the_inductive_current` (hard turn-off at a declared edge with 8.6 A in an RL load, freewheel diode: the `combine` edge on pwl, the boundary settle on trbdf2; every sample decided with the gate off passes ≤ g_off·v_CE); the DC site is `test_gated_device_dc_operating_point`
- [x] 4.5 Conformance rows (`add-engine-conformance-matrix`): `igbt[gated]`, `thyristor`, `gto`, `triac` × {pwl, trbdf2, dsed, DC, AC} — GateHeld / Latching cells × pwl, trbdf2 (run), dsed, bdf1 (refused by name — a by-name refusal is a valid conformance cell, whereas 4.4 and 5.7 need a measured dsed value, hence still open), gate held on and with gate edges (`test_gated_cell`, `test_gated_cell_with_gate_edges`); closeout: AC for all four devices against the closed-form clamp impedance with the device as g_on (bit on) / g_off (bit off), the TRIAC as two branches, 1e-9 (`test_gated_device_on_the_ac_sweep`); DC for all four, gate on → V_f + i/g_on, gate off → blocked (1 MOhm ∥ g_off ∥ the 1e-12 S DC floor), 1e-9 (`test_gated_device_dc_operating_point`)

## 5. Thyristor, GTO, TRIAC
- [x] 5.1 `add_thyristor`, `add_gto`, `add_triac`; `switch_indices_of`
- [x] 5.2 Half-wave rectifier, 100 V peak, 10 Ω, 60 Hz, dt = 10 µs: mean 29.699 V (α = 30°) and 15.915 V (α = 90°) within 0.5 %; load voltage never below −1e-6 V (the case in which the Python closure gives −2.140 V)
- [x] 5.3 Latch test: 100 µs gate pulse into an RL load → conduction ends at the current zero
- [x] 5.4 Holding-current test: `I_H = 0.05 A`, gate removed → OFF at the first accepted state with `i ≤ 0.05 A`; with the gate held on, conduction continues down to `i = 0`
- [x] 5.5 `sources/phase_control_fn.hpp` and its binding
- [x] 5.6 Six-pulse bridge, 400 V line-to-line, 60 Hz, 20 A constant-current load, gate edges on the grid: 540.2, 467.8, 270.1 V at α = 0°, 30°, 60° within 0.5 %; with 1 mH per phase at α = 30°: 460.6 V within 0.5 %
- [ ] 5.7 Engine agreement on 5.6 within 0.5 % (`pwl`, `trbdf2`; `dsed` with a resistive-inductive load, since it rejects a current source) — BLOCKED BY 4.3 for the `dsed` comparison only; pwl vs trbdf2 agree within 1e-3 on 5.6
- [x] 5.8 TRIAC: AC phase control on a resistive load, RMS load voltage `V_rms·sqrt(1 − α/π + sin(2α)/(2π))` = 69.68 V for 100 V peak, α = 30°, within 0.5 %

## 6. Python and YAML
- [x] 6.1 (`_diode_state`: only the OFF-under-forward-bias check is switched off for gated devices — task 2.2; `device_thermal_summary` not tested with a gated device) `components()` exports the new parameters; `_diode_state` law extended to the gated modes; `res.i`, `device_loss_summary` (`V_ce0·I + R_on·I²` = 10.0 W at 10 A), `device_thermal_summary`
- [x] 6.2 Bindings, stubs
- [x] 6.3 YAML: `igbt` keys `V_ce0`, `reverse_blocking`; types `thyristor`, `gto`, `triac`; strict validation naming the device
- [x] 6.4 `make_thyristor_switch_fn` and `add_thyristor_to_chain` emit `DeprecationWarning` naming `add_thyristor`

## 7. Documentation
- [x] 7.1 `AI_GUIDE.md` (device table, the freewheel-path trap, the stopgap series composite), `docs/losses-and-thermal.md` (IGBT conduction law), `docs/known-limitations.md` and `KNOWN_LIMITATIONS.md` (non-goals; the Python closure's `i_holding = 0` failure until removal), `CHANGELOG.md` (staged BREAKING)

## 8. Default flip (next release)
- [ ] 8.1 (not doing: `reverse_blocking` keeps its 2.x default in 3.0, owner decision 2026-12-02, `docs/release-3.0-notes.md` "Not changed by this release") `reverse_blocking=True` default; update helpers and examples that relied on reverse conduction — RELEASE: flips with the number-changing release (`update-number-changing-release` 3.6); until then an unset `reverse_blocking` keeps the bidirectional switch with a `FutureWarning` (DECISIONS 4) — 2026-12-01: release-branch-only, read on `origin/release/core-next-defaults-m858` 28f658b6: not flipped there either (not in its `next_defaults.py` table)
  - decided 2026-12-10 by the maintainer under the owner's delegation of 2026-12-10: the default does not flip in a 3.x minor release. It flips in 4.0, listed in `remove-2x-legacy-paths` 9.1 (tasks, proposal and its ADDED requirement). The `FutureWarning` text in `python/bindings.cpp` now names 4.0 ("defaults to False ... in every 3.x release and to True from 4.0"); the prebuilt extension shows the new text only after the next build. The test that pins the warning matches `reverse_blocking` only and is unchanged. Left open: the flip itself is 4.0 work

## 9. Verification
- [x] 9.1 `ruff check`, `pytest`, `ctest`, `openspec validate --all --strict`, stub check — BLOCKED BY the integration batch's full ctest (track rule: one full ctest, on the integration tree); everything else in the list is run at the closeout tip (see the commit) — CLOSED: seen on the PR head a90d84b8 (2026-11-22): ruff clean, ctest 1091/1091 (Eigen 5; 17 targets on Eigen 3.4.0), pytest 7079 passed with the one failure re-pinned and its files re-run, `openspec validate --all --strict` 79 passed, stubs `--check` up to date
