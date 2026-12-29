# Design: per-variable nominal values and units on results

## 1. Context

Modelica gives every variable a `nominal` (its expected magnitude), a `unit` and a
`displayUnit`. Tools scale the unknowns by the nominal before the solver sees them, and an
absolute tolerance becomes `tolerance × nominal` per variable. Pulsim has none of this. It
has one scalar `atol` for every state, absolute Newton tests on a vector that mixes V, A and Wb,
and dozens of hard-coded bands whose literal `1` is one volt or one ampere.

Constraints (owner, 2026-12-27):
- With nothing declared, every stored row and reading is bit-identical (114 references × 4
  engine configurations are pinned).
- No tolerance, pin or ratchet is loosened.
- Python bytecode ceilings are ratchets.
- Any Newton, line-search or step-acceptance change is opt-in at its call site.

Measured traps, which this design must not repeat:
- A relative Newton `dx` test let a DC cascade stop 10.7 V off at a spurious root.
- The fixed engine's `h_min` stall is the solver's absolute tolerance.
- A 2L/h companion turns a 1e-9 V tolerance into 6e-13 A.
- Device laws must be smooth to 1e-12.

Goals:
- (A) Every absolute constant that assumes V and A of order one becomes `literal × nominal` of
  the variable it measures, when the user declares nominals.
- (B) Results know their units.
- Acceptance: the scale-invariance battery (§4).

Non-goals:
- Changing a default.
- Deriving nominals silently.
- Rescaling the time axis.
- A unit system with conversion arithmetic (`displayUnit` is only a label here).
- The DC operating-point cascade's Newton test (its absolute `dx` is load-bearing).
- Fixing round-off of large common-mode voltages, which needs differential unknowns, not
  scaling.

## 2. Inventory: absolute constants that assume volts and amperes of order one

Lines are at `a68669159` (branch `feat/structure-and-nominal`). The inventory was taken by
grepping `[0-9]e-[0-9]+`, `atol`, `rtol`, `tol`, `eps`, `band` and `floor` over
`core/include/pulsim/` and `python/pulsim/`, reading the context of each hit. The three large
engine files were not read whole. Columns:

- **Today**: what the constant scales with now.
  - abs V / abs A / abs S: a hard-coded absolute in volts, amperes or siemens.
  - opt: a user option, which is absolute.
  - glob: relative to a circuit-wide max or scale.
  - mixed: V and A pooled in one max or norm, or a `1 +` floor added to a quantity of another
    unit.
- **Natural**: the scale the constant should use. ν_k is the nominal of unknown k, ρ_r the
  nominal of residual row r, and ν_v / ν_i the across / through nominal of a device port.
- **Ph**: the task phase that converts the row (`tasks.md`). "—" means it is already relative
  per variable or dimensionless, so it is left as is.

Not listed, about 165 sites. They are time constants relative to t or h, dimensionless
iteration counts and factors, Lemke/QR ratios on already-scaled rows, exact-propagator
truncation bounds, and narrative numbers in comments.

### 2.1 Options and defaults

| # | file:line | constant | role | today | natural | Ph |
|---|---|---|---|---|---|---|
| O1 | sim/defaults.hpp:17-18 | `rtol_variable 1e-5`, `atol_variable 1e-8` | trbdf2/esdirk43 LTE | opt (one atol for V and A) | atol·ν_k | 3 |
| O2 | sim/defaults.hpp:20-21 | `rtol_exact 1e-6`, `atol_exact 1e-9` | dsed output rule | opt | atol·ν_k | 3 |
| O3 | sim/defaults.hpp:27-28 | `tol_newton_dx 1e-9`, `tol_newton_res 1e-9` | Newton (pwl, trbdf2) | opt, absolute | tol·ν_k / tol·ρ_r | 5 |
| O4 | sim/defaults.hpp:33 | `voltage_sanity_factor 100` | implausible-voltage warning | relative to the largest source | per-node ν (a node with a declared nominal is judged against it) | 7 |

### 2.2 Linear solver and topology

| # | file:line | constant | role | today | natural | Ph |
|---|---|---|---|---|---|---|
| L1 | sparse/pulsim_lu_solver.hpp:486,568 | `PIVOT_TOL = 1e-14` | full factor: singular pivot | abs (S on a KCL row) | the pivot of D_ρ⁻¹·J·D_ν | 4 |
| L2 | sparse/pulsim_lu_solver.hpp:879,943 | `PIVOT_TOL = 1e-14` | partial refactor: pivot fault | abs | same | 4 |
| L3 | pwl/cache.hpp:719 | `kWeak = 1e-6 S` | weak group / floating-island refusal | abs S | ν_i/ν_v of the island | 4 |
| L4 | dsed/builder_adapter.hpp:2961; events/islands.hpp:57 | `kWeakResistor = 1e-6 S` | weak tie, not an island member | abs S | ν_i/ν_v | 4 |
| L5 | solver/trbdf2_transient.hpp:7386 | `find_islands(…, 1e-6)` | weak conductance (S) | abs S | ν_i/ν_v | 4 |
| L6 | pwl/gmin.hpp:70,76 | `kDefaultGmin = 1e-12 S` | DC gmin floor | abs S (1 pA/V) | ν_i/ν_v per node (DC only; see §6) | — (out) |
| L7 | pwl/gmin.hpp:80 | gmin ramp `start = 1e-2 S` | DC homotopy | abs S | same | — (out) |
| L8 | pwl/gmin.hpp:111 | `max_unaugmented_residual = 1e-6` | DC point rejection | abs A | ρ_r | — (out) |
| L9 | events/islands.hpp:304 | `rcond > 1e-12` | joint-system solvability | dimensionless, but shifts with the scaling of unknowns | rcond of the scaled system | 4 |
| L10 | pwl/cache.hpp:797,1326 | `|dir_i| ≤ 1e-10`, `|W_row| > 1e-9` | rows a constraint diagnostic names | abs on mixed null vectors | scaled rows | 7 |
| L11 | solver/trbdf2_transient.hpp:3261,3273 | QR 1e-10, pivot `> 1e-8` | right-limit rank tests | assumes unit-scaled rows | scaled rows | 4 |

### 2.3 Newton (pwl, trbdf2, consistent restart)

| # | file:line | constant | role | today | natural | Ph |
|---|---|---|---|---|---|---|
| N1 | pwl/nonlinear_solve.hpp:508,581-582,1187; run_transient.hpp:908,982,2885,8343,10116 | `‖dx‖∞ < tol_dx` | update test | opt, abs over V/A/Wb | `|dx_k| < tol·ν_k` | 5 |
| N2 | pwl/nonlinear_solve.hpp:511,928,1008 | `res < tol_res` / `tol_res·max(b_scale,‖x‖∞)` | residual test | mixed | `|r_r| < tol·ρ_r` | 5 |
| N3 | pwl/nonlinear_solve.hpp:1210 | `scale = max(1,‖x‖∞,‖b‖∞)` | relative residual fallback | mixed, 1-unit floor | ρ_r | 5 |
| N4 | pwl/nonlinear_solve.hpp:294,1083,1169 | `dx_rel_max = 1e-6·max(1,‖x0‖∞)` | round-off acceptance cap | mixed | 1e-6·max(ν_k,|x_k|) | 5 |
| N5 | pwl/nonlinear_solve.hpp:1175 | `fi ≤ tol_res ? 0 : fi/sc` | per-row backward error | mixed | ρ_r | 5 |
| N6 | pwl/nonlinear_solve.hpp:286,497 | `NewtonTieRetry::G = 1e-3 S` | tie on stalled nodes | abs S | ρ_r/ν_k | 5 |
| N7 | pwl/nonlinear_solve.hpp:731-733 | `lm_lambda 1e-6`, `lm_min 1e-12`, `lm_max 1e8` | LM damping λ·I | abs on J entries | λ·diag of scaled J | — (LM opt-in, left) |
| N8 | pwl/nonlinear_solve.hpp:910,959,996 | `baseline_norm < tol_res` | LM floor accept | abs | ρ_r | — (LM, left) |
| N9 | pwl/gmin.hpp:89-90 | `tol_dx = tol_res = 1e-9` | DC homotopy Newton | abs | — | — (out, trap 1) |
| N10 | solver/trbdf2_transient.hpp:1263-1266 | `opts.tol_newton_dx / _res` passed to every stage solve | trbdf2 stages | opt, abs | per unknown / row | 5 |
| N11 | solver/trbdf2_transient.hpp:6288,8285 | `4·eps·max|v_node| > tol_newton_dx` | "unresolvable" (forces L-stable steps) | mixed: global max V against an absolute tolerance | per node: `4·eps·|v_k| > tol·ν_k` | 5 |
| N12 | solver/trbdf2_transient.hpp:6408-6409 | `fl = atol + 10·tol_newton_dx` | interpolation-test floor | opt, abs | atol·ν_k + 10·tol·ν_k | 3 |
| N13 | pwl/consistent_row.hpp:198 | `rt ≤ 1e-14` | restart line-search exit | abs (mixed rows) | ρ_r | 6 |
| N14 | pwl/consistent_row.hpp:204 | `res > 1e-8` | triggers charge-share projection | abs | ρ_r | 6 |
| N15 | pwl/consistent_row.hpp:229 | `res ≤ 1e-12` / `step ≤ 1e-12 ∧ res ≤ 1e-8`, step = `|dz|/max(|z|,1)` | restart Newton convergence | abs + 1-unit floor | ρ_r, ν_k | 6 |
| N16 | pwl/consistent_row.hpp:468 | source-branch weight `1e-6` (others 1) | least-squares weights | abs A against V | 1/ν_k | 6 |
| N17 | pwl/consistent_row.hpp:498 | `band = 1e-6·max(sv,1)` | diode mode recheck | glob, 1 V floor | ν_v of the diode | 6 |

### 2.4 Local error and step control (trbdf2 / esdirk43)

| # | file:line | constant | role | today | natural | Ph |
|---|---|---|---|---|---|---|
| T1 | solver/trbdf2_transient.hpp:5896,5920,5962 | `est_sc = atol + rtol·max|y|` | per-state LTE scale (SDIRK22, ESDIRK43, TR-BDF2) | opt: one atol for V and A | atol·ν_k + rtol·max|y| | 3 |
| T2 | solver/trbdf2_transient.hpp:6068-6070 | `atol·q_atol[r] + rtol·max|q|` | stateful q rows | already per row (`q_scales`) | — (the pattern to copy) | — |
| T3 | solver/trbdf2_transient.hpp:4438 | `|d|·h/C ≤ atol + rtol·|y|` | slot jump consistency at the start probe | opt | atol·ν_k | 3 |
| T4 | solver/trbdf2_transient.hpp:1540-1542,3337-3338 | `8·eps·|v|·2C/dt > rtol·|i| + atol` | probe / island noise test | mixed | atol·ν_i | 3 |
| T5 | solver/trbdf2_transient.hpp:5531 | `next_kink_after(t,h_max,rtol,atol)` | transmission-line kink | opt | port ν | 3 |
| T6 | solver/trbdf2_transient.hpp:6438 | `sj = max(ip_gs[g], 1e-3·sk)` | interpolation group scale floor, pooled per kind | glob per kind | max(ν_k, ·) per variable | 3 |
| T7 | solver/trbdf2_transient.hpp:2399,3488,3587,4575,4127,8070 | `|Δ| ≤ atol + rtol·max(|a|,|b|)` | "did this state move" (charge share, caps_jumped, right limit, held inductor, dedupe) | opt | atol·ν_k | 3 |
| T8 | solver/trbdf2_transient.hpp:4142 | `|i_s| > atol + rtol·ii` | material leftover current at a turn-off | opt, abs A | atol·ν_i | 3 |

### 2.5 Events, commutation, hold bands (shared and per engine)

| # | file:line | constant | role | today | natural | Ph |
|---|---|---|---|---|---|---|
| E1 | events/mode_set.hpp:74 | `1e-8·(1 + |V_f| + |i|)` | ON branch-form diode hold band (a current) | mixed: 1 A floor, V_f in volts added to amperes | 1e-8·(ν_i + g·|V_f| + |i|) | 6 |
| E2 | events/mode_set.hpp:92-94 | `g_off/g_on·(1 + |V_th| + |V_f| + |I_H|/g_on + |v_D|)` | ON conductance-form band; the `1` is 1 V, i.e. g_off × 1 V | abs V | the `1` → ν_v | 6 |
| E3 | events/mode_set.hpp:103 | `1e-3·on_peak` cap | cap on E2 | relative to the device peak | — | — |
| E4 | events/mode_set.hpp:106-108 | `1e-8·(1 + |V_th| + |V_f| + |v_a| + …)` | OFF diode band | 1 V floor | ν_v | 6 |
| E5 | events/mode_selector.hpp:297-299 | `CircuitScale{vscale=1, iscale=1}` default | LCP scale when none is given | abs V, A | per-port ν | 6 |
| E6 | events/mode_selector.hpp:305 | `tol = 1e-9` → `tol_w = tol·vscale`, `tol_i = tol·iscale + tol_w·c_max/h` (491-492,541,766,860) | complementarity bands | glob (one vscale for every port) | per-port ν_v, ν_i | 6 |
| E7 | events/mode_selector.hpp:786 | `zs = vscale/iscale` | port-row scaling | glob ratio | per-port ν_v/ν_i | 6 |
| E8 | events/mode_selector.hpp:227-252 | `enumerate_lcp tol 1e-8`, `sc = max(1,|q|)` | residual and sign tests | 1-unit floor in q's units | dimensionless after per-port scaling | 6 |
| E9 | events/mode_selector.hpp:101-145 | `scale = max(1,|M|,|q|)`, `1e-14`, `dtol = 1e-12·max(1,·)` | Lemke tie-break and pivot | floor of 1 | dimensionless after scaling | — (follows E7) |
| E10 | pwl/mode_ports.hpp:247,258-259 | `vs ≥ 1 V`, `is ≥ 1e-12 A`, `iscale ≥ vscale·G_max` | pwl CircuitScale producer | abs floors on glob max | per-port ν | 6 |
| E11 | dsed/builder_adapter.hpp:2606,2615-2616 | `vs = 1`, `is = 1e-12` (`vs0`, `is0`) | dsed CircuitScale floors | abs V / abs A | per-port ν | 6 |
| E12 | dsed/builder_adapter.hpp:2636-2641 | `iscale = max(is, vs·gmax)` | global current scale | glob | per-port ν_i | 6 |
| E13 | dsed/scheduler.hpp:3326 | `scale = 1, iscale = 1` fallback | no port scale available | abs | ν | 6 |
| E14 | solver/run_transient.hpp:1503,1511-1512; trbdf2_transient.hpp:1844,1852-1853 | `kQuietBand = 1e-8`, `band_v = 1e-8·vscale`, `band_i = 1e-8·iscale + band_v·c_max/h` | quiet-mode test | glob | per-port ν | 6 |
| E15 | solver/trbdf2_transient.hpp:2032-2035 | `tol_w = tol·vscale` vs `|Z_jj|·iscale` | ideal-port loop refusal | glob, 1 V floor | port ν_v | 6 |
| E16 | solver/run_transient.hpp:1571,1577-1579 | `band_i = g_leak·vscale` | departure band of a diode leaving its start mode | mixed glob | ν_i | 6 |
| E17 | solver/run_transient.hpp:7545-7549 | the E1/E2 formulas inline | one-way (riding the boundary) test | mixed | as E1/E2 | 6 |
| E18 | solver/run_transient.hpp:4845 | `|rl_cs| ≤ 2·gl·rl_vmax` | leakage-only cut member | mixed glob | ν_v of the cut | 6 |
| E19 | solver/run_transient.hpp:5256-5258 | `≤ 1e-9·v_sc` stall fallback (v_sc = max node voltage) | Anderson pin convergence | glob V | ρ_r | 6 |
| E20 | solver/run_transient.hpp:5327,5338 | `is = 1e-300`; `dl > 1e-6·max(is, vs·rl_gmax)` | ε-row extrapolation needed | glob | ν_i per inductor | 6 |
| E21 | solver/run_transient.hpp:5593 | `dev ≤ 3e-2·max|v_node|` | right-limit "settled" | glob V | ν_v per node | 6 |
| E22 | solver/run_transient.hpp:5665 | `|Δx_i| > 1e-8·(1 + |out_i| + |x0_i|)` | did the consistent restart move the state | 1-unit floor | ν_i | 6 |
| E23 | solver/trbdf2_transient.hpp:3837,6710,6840,6975,6993,7056,7342,7415 | `held_tolerance(…)` call sites | diode hold / crossing noise | inherits E1/E2 | ν | 6 |
| E24 | solver/trbdf2_transient.hpp:7133-7134 | `spike = sx·g_on/g_off > atol + rtol·max|x|` | floor turn-off spike | mixed: max over V and A | ν_v of the diode | 6 |
| E25 | solver/trbdf2_transient.hpp:7448-7458 | `v_tol = atol + rtol·max|x|` | turn-off bracketing acceptance | mixed | ν_v | 6 |
| E26 | solver/trbdf2_transient.hpp:7468-7475 | `i_tol = atol + rtol·max|i_branch|`, `|s|·g_on ≤ i_tol` | turn-on overshoot bracket | atol in A + run-wide max | ν_i of the branch | 6 |
| E27 | solver/trbdf2_transient.hpp:957,6781; dsed/builder_adapter.hpp:293,334 | `settle_modes(…, 1e-12)` / `settle_comparators(…, 1e-12)` | comparator settle | abs in signal units | signal ν | 6 |
| E28 | solver/trbdf2_transient.hpp:6623 | `|g0_c[j]| ≤ 1e-10` | "just fired" continuous guard | abs in guard units | guard ν | 6 |
| E29 | solver/trbdf2_transient.hpp:3264 | `residual ≤ 1e-9·max(1,|keep|)` | right-limit QR consistency | 1-unit floor | ν_k | 6 |
| E30 | dsed/scheduler.hpp:4151-4161 | `zero_band_tol_ = 1e-12·max(max_node_v, |V_th|, |V_f|)` | base zero band | glob V | ν_v of the diode | 6 |
| E31 | dsed/scheduler.hpp:3584 | `1e-12·vscale` | tie band floor | glob | ν_v | 6 |
| E32 | dsed/scheduler.hpp:4430-4434 | `band·iscale/vscale` | volt band → amperes for a current-read diode | glob ratio | ν_i/ν_v of the port | 6 |
| E33 | dsed/scheduler.hpp:3332-3333 | `tol_w = 1e-6·scale`, `tol_i = 1e-6·iscale` | settle chatter guard | glob | per-diode ν | 6 |
| E34 | dsed/scheduler.hpp:4765; dsed/period_integrals.hpp:172 | `1e-9·vscale` | v_D counted as zero (loop diode) | glob | ν_v | 6 |
| E35 | dsed/scheduler.hpp:2499 | `selector_.tol·vscale` | closure-candidate band | glob | ν_v | 6 |
| E36 | dsed/event_predictor.hpp:116,133,159,170,304 | Illinois / bisection `tol = 1e-10` on `|g(tc)|` | root stop (the comment at 192 calls it "unit-dependent") | abs in signal units | signal ν | 6 |

### 2.6 Restart and sub-step floors (pwl)

| # | file:line | constant | role | today | natural | Ph |
|---|---|---|---|---|---|---|
| R1 | solver/run_transient.hpp:1181-1191 | `g_leak = Σ g_off` | run-wide leakage resolution | abs S | input to R2 | 6 |
| R2 | solver/run_transient.hpp:3214-3216 | `tol_i = Σ g·(1 + v_island_max)` | jump/restart current floor | mixed: 1 V floor | ν_i per branch | 6 |
| R3 | solver/run_transient.hpp:1228-1249,3270-3277 | `gyr_floor = 1/g`, `v_floor = tol_i·gyr_floor` | flux / MMF floor across a gyrator | mixed | ν of the magnetic node | 6 |
| R4 | solver/run_transient.hpp:3234 | `thr = 2·tol_i + 1e-8·(1 + |i0|)` | "current stopped in stage 1" | 1 A floor | ν_i | 6 |
| R5 | solver/run_transient.hpp:3236 | `cap = 2·(r0_vsrc + r0_vres) + 1` | plausible v_L(0−) bound | +1 V abs | ν_v | 6 |
| R6 | solver/run_transient.hpp:3314,3331,3347,3448,3456,3629,3863-3892,4093,4148,4332 | `1e-8·(1 + |s0| + |s1|) + floor_of(e)` (about 20 sites) | state noise band for jump / shape / restart classification | 1 V or 1 A floor | ν_k | 6 |
| R7 | solver/run_transient.hpp:5420 | `|g_off·sg| ≤ 1e-8·rl_loc.lo` | turn-off held OFF | relative (lo not traced) | ν_i | 6 |
| R8 | solver/run_transient.hpp:9750 | `den = max(rd_peak, 1e-3·kpk)` | ringing detector, pooled per kind | glob per kind | per-variable peak or ν | 7 |

### 2.7 dsed acceptance, significance and law check

| # | file:line | constant | role | today | natural | Ph |
|---|---|---|---|---|---|---|
| D1 | dsed/scheduler.hpp:1328-1331,4898-4899 | `output_rtol_`, `output_atol_` | output-grid rule | opt: one atol for every state | atol·ν_k | 3 |
| D2 | dsed/scheduler.hpp:894,902 | `1e-3·output_tol_` | chained state vs flow | inherits D1 | per variable | 3 |
| D3 | dsed/builder_adapter.hpp:1133,1138 | `ta = tol` per state | output step bound | inherits D1 | per variable | 3 |
| D4 | dsed/builder_adapter.hpp:1311-1320 | `xs = max(|x0|, vscale or iscale)`, `1e-9·(|Kq|·xs + |kq|)` | reinit significance | glob V/A | ν_k | 6 |
| D5 | dsed/builder_adapter.hpp:1404-1405 | `1e-6·max(|x0|, vscale or iscale)` | start-projection significance | glob | ν_k | 6 |
| D6 | dsed/builder_adapter.hpp:1482 | `1e-3·max(|x0|, vscale or iscale)` | collapse significance (which states a projection record lists) | glob | ν_k | 6 |
| D7 | dsed/scheduler.hpp:3067 | `1e-6·max|x|` | which states count as cut | mixed: V and A in one max | ν_k | 6 |
| D8 | dsed/loss_port.hpp:269-275 | `1e-9·(|x0| + |x1| + mag + eps·‖x‖∞)` | loss-integral consistency | mixed floor | ν_k | 6 |
| D9 | dsed/loss_port.hpp:326-329 | `max(1, recover_from_b_scale)`, `alg > 1e-12·scale` | heat port read by an algebraic unknown | floor of 1 | ν | 6 |
| D10 | dsed/scheduler.hpp:3475,3536 | `ipk = 1e-12 A`, `vpk ≥ 1e-12 V` | law-check peak floors | abs A / V | per-diode ν | 6 |
| D11 | dsed/scheduler.hpp:3542-3543 | `max(law_rel·ipk, band·g_on)` | ON/OFF law violation test | mixed | per-diode ν | 6 |
| D12 | dsed/scheduler.hpp:4018,4143 | "V_th = V_f + 1e-3" in a message | user hint | abs V | ν_v | 7 |

### 2.8 Readers and warnings (Python and C++)

| # | file:line | constant | role | today | natural | Ph |
|---|---|---|---|---|---|---|
| P1 | python/pulsim/_diode_state.py:254 | `thr = max(1e-12, 1e-6·i_pk)` | material forward current | 1 pA floor | ν_i | 7 |
| P2 | python/pulsim/_diode_state.py:689,701,707 | `v − V_f < −1e-3`, `> 1e-3`, `v > 1e-3` | forbidden-state checks | abs 1 mV | 1e-3·ν_v | 7 |
| P3 | python/pulsim/_recorders.py:1629,1683 | `1e-9·max(1.0, max|e|)` | recorder consistency | 1-unit floor | ν | 7 |
| P4 | python/pulsim/losses.py:945 | `_RR_FLAT_FLOOR = 1e-6` | recovery flat floor | abs | ν_i of the diode | 7 |
| P5 | python/pulsim/_dsed_dispatch.py:1153,1846 | `adj > 1e-9·scale` | projection adjust | relative to a global scale | ν | 7 |
| P6 | solver/voltage_sanity.hpp:186,305 | `bound = factor·max_source_magnitude` | implausible-voltage warning | relative to the largest source | per-node ν when declared | 7 |
| P7 | solver/voltage_sanity.hpp:230 | `G ≥ 1e3·g_off_max` | "this resistor sets its node" | relative | — | — |

**Count: 103 rows** (O 4, L 11, N 17, T 8, E 36, R 8, D 12, P 7). Many rows merge several call
sites, so there are well over 150 sites. Ten rows stay as they are: T2, E3, E9 and P7 are
already relative, and L6–L8 and N7–N9 are out of scope (DC, LM). That leaves **93 rows for the
phases**. The trbdf2 interior, the pwl event code and the dsed
scheduler were grep-covered, not read whole. A band built in a helper this grep did not open
(`signal_scale_`, `exact_step_error`, `recover_from_b_scale`) may hold more floors (§9).

## 3. Pain map

### 3.1 Experiments (no code change)

Build: `/Users/lgili/pulsim_wt/review_2026-12-27i/py`. Scripts: `/Users/lgili/pulsim_wt/modelica_work/`
(`scale_inv.py`, `mixed_scale.py`, `extremes.py`, `pivot_probe.py`), run under
`tools/guard.py 2500`. Each printed its `pulsim.__file__`. The scaling rules:

- Impedance level kz: R, L × kz; C, g_on, g_off ÷ kz.
- Voltage level kv: sources and V_f × kv.
- Per unit: v/kv, i·kz/kv, P·kz/kv².

Circuits:
- **Halfwave**: 100 V, 1 kHz, D1 + freewheel D2 (g_on 1e3 S, g_off 1e-9 S, V_f 0.7), 1 mH,
  10 µF, 10 Ω, 10 ms. Readings over 5–10 ms with `res.avg` / `res.rms` /
  `device_loss_summary`.
- **Bridge**: the `test_trbdf2_bridge_light_load.py` circuit at R = 1e4 Ω or 1e6 Ω, 1 mF,
  0.1 s.

| experiment | result |
|---|---|
| Halfwave, kz ∈ {1e-3, 1, 1e3}, kv ∈ {1e-3, 1e3} | Values are invariant on every engine (trbdf2 ≤ 1.7e-5 relative, esdirk43 ≤ 2e-9, pwl ≤ 2e-12, dsed ≤ 1e-13). Counts are not. trbdf2 has 1741..2358 steps and 111..174 rejects. esdirk43 has 1142..1317 steps and 43..131 rejects. dsed has 10 669..11 575 rows. |
| Same, voltage level with `atol × kv` | trbdf2, esdirk43 and dsed repeat the kv = 1 run step for step (trbdf2 2045 / 112, esdirk43 1164 / 62, dsed 11 312). **The option `atol` is the only scale dependence on these circuits.** |
| Halfwave, kv = 1e-6 (100 µV) | trbdf2 diode loss 0.065726 against 0.065590 at 100 V (**+2.1e-3**), with 1091 steps against 2045. esdirk43 +5e-6. pwl and dsed are invariant. |
| Halfwave, kv = 1e5 (10 MV) | trbdf2 has +29 % steps and +60 % rejects. **pwl warns "held in a state its commutation rule forbids … V_on = 70000 V" on one sample**, which it does at no other level. Values are invariant. |
| Bridge 1e4 Ω, kz = 1e6 or 1e9 (µA / nA, g_off 1e-15 / 1e-18 S) | **Refused by all three engines**: trbdf2 and esdirk43 "step matrix numerically singular", pwl `SingularError`, dsed "settled diode mode violates the law of D4". |
| Same, g_off floored at 1e-13 S (pivot_probe) | kz = 1e6 runs on all three engines, 10 of 10 recharges. kz = 3e5 (g_off 3.3e-15) runs as scaled. This is consistent with L1 (`PIVOT_TOL` 1e-14 S). The dsed refusal is a separate absolute band, probably D10/D11. That is my reading, not traced. |
| Bridge 1e6 Ω (ALTA), kz ∈ {1e-3, 1, 1e3}, kv ∈ {1e-3, 1e3} | trbdf2 takes 5 recharges at every impedance level, 3 at kv = 1e3, and 5 with atol × kv. esdirk43 takes 7..10, scattered as on round-off draws. pwl and dsed take 10 at every level. **Not a scale problem.** |
| Mixed: a µA / nA copy of the halfwave beside an A / kA copy in one netlist | The small copy's per-unit readings move up to 1.2e-4 on trbdf2 and 8e-6 on esdirk43. pwl and dsed are unchanged (≤ 1e-9). The copy's capacitor voltage (volts) controls its steps, so the current-only error the nominal targets is masked here. |

Side observation, not a scale effect: trbdf2 at defaults reads the halfwave's D2 loss 1.6e-3
above pwl (dt 1e-7) and dsed, which agree to 5e-7, at every level.

### 3.2 Limitations whose stated cause is scale

Verdicts:
- **cure**: a declared nominal removes the cause.
- **relieve**: it moves the threshold, so the user can reach the case.
- **no**: it does not touch it.

| limitation (source) | stated cause | verdict | evidence / oracle |
|---|---|---|---|
| Traces carry no unit (`known-limitations.md` "Node domains"; 3.2 §3.5) | no unit on the result | cure (B) | phase 1 |
| trbdf2: more rejections on diodes carrying nanoamperes (244 vs 69; `known-limitations.md` end) | scalar `atol` 1e-8 above the diode current | cure (T1, T8) | Rejects move 111..191 with level alone, and atol × kv restores them exactly. Oracle: the clamp case at ≤ 3.1.0's 69 rejects with `nominal` on the clamp branch. |
| High-impedance circuits refused (new; not listed) | `PIVOT_TOL` 1e-14 S, `kWeak` 1e-6 S | cure (L1–L5) | Bridge kz = 1e6: 3 engines refuse today. Oracle: 10 of 10 recharges on each with node nominals declared. |
| trbdf2 readings at µV levels (new) | atol 1e-8 = 1e-4 per unit at 100 µV | cure (T1) | Diode loss +2.1e-3 today. Oracle: within 1e-5 of the 100 V run. |
| pwl spurious forbidden-state warning at 10 MV (new) | absolute band in a reader or hold test (P2 or E2; not traced) | cure (6 / 7) | Oracle: no warning at kv = 1e5. |
| dsed projection record lists only states that moved > 1e-3 of the scale (3.2 §3.4; 7–9 % of dW unlisted) | D6 uses the global vscale/iscale | cure (D6) | Oracle: forward secondary listed. Not measured here. |
| C_oss turn-on cost: at `rtol` 1e-8 the default atol floors the scale at 1 V, 1092 steps (`known-limitations.md` "TR-BDF2, C_oss turn-on, cost") | scalar atol | relieve (T1) | A per-capacitor nominal sets that floor alone, not for every state. Not measured. |
| Source onto a capacitor: mismatch below `atol`, 10 µV, 2e-4 relative (3.2 §3.1) | the mismatch hides under the scalar atol | relieve (T7) | A capacitor nominal of 10 V puts it under its own band. Not measured. |
| Rows of minute steps after an edge: KCL 1.2e-7 A (3.2 §3.1) | absolute Newton residual on mixed rows | relieve (N2, N10) | Not measured. |
| ON group held only by OFF switches, g_on/g_off 1e15: error 4.6e-2; 1e16 refused (3.2 §3.3) | conditioning plus the absolute pivot | relieve (L1) for the refusal; no for the 1e15 error (round-off) | Not measured. |
| Near-floating subnet with a Newton device aborts at dt 2 ns; full bridge with saturable primary refused at t = 0 (3.2 §3.1, §3.3) | my guess: absolute Newton / pivot on 2L/h rows | relieve? (hypothesis) | Diagnose in phase 5 before claiming. |
| Light-load diode bridge on trbdf2 (ALTA) | "each diode against its own round-off bound" | no | Same 5 recharges at kz 1e-3, 1, 1e3 and with atol × kv. |
| Diode current between two ~100 V nodes carries 3e-3 A of round-off (pwl, dsed) | double precision of absolute node voltages | no | A nominal does not change the representation. It needs differential unknowns. |
| Megavolt rows, `v = i·R_off` rows of 1.4e9 V (3.2 §3.1, §3.3) | the netlist's own g_off physics | no | — |
| Extra diode commutations at a node only round-off defines; V_th = 0 bridge rails jump 44 V (1 MΩ tie) | common mode of a floating island at round-off | no | — |
| dsed critical-damping acceptance platform-dependent (7.96e-11 vs 1.2e-10, limit 1e-10) | dimensionless defect bound | no | — |

## 4. Acceptance: the scale-invariance battery

`python/tests/test_scale_invariance.py`, a new file:
- **Circuits**: halfwave; bridge at 1e4 Ω; a buck with a level-1 MOSFET from the references;
  a flyback with a clamp diode carrying nA; a thermal RC (degC) driven by a loss port.
- **Levels**: kz ∈ {1e-3, 1, 1e6} × kv ∈ {1e-6, 1, 1e4}, with nominals declared as
  ν_v = 100·kv on nodes and ν_i = 10·kv/kz on branches.
- **Configurations**: `pwl`, `trbdf2`, `esdirk43`, `dsed`.

Each cell asserts three things:
1. The run completes.
2. The per-unit readings (`res.avg`, `res.rms`, `device_loss_summary` P, commutation count)
   are within **2× the kz = kv = 1 run's own distance to the dsed reference, floored at 1e-9
   relative**. The cross-platform band rule applies (≥ 1e-6 when a reading is round-off
   decided).
3. The step and reject counts are within ±5 % of the base level, or within the same band as
   round-off draws 0..60 of the base.

Every cell failing on today's build enters as `xfail(strict=False)` with its measured value,
and each phase flips its own cells:
- the refusals (bridge kz = 1e6) in phase 4;
- the µV loss shift and the count spread in phase 3;
- the 10 MV warning in phase 6 or 7.

A control asserts that with **no** nominal declared the levels behave as today, so the battery
also pins bit-identity of the undeclared path at every level.

## 5. Design decisions

### 5.1 API: explicit only, with an offline suggester

`CircuitBuilder.set_nominal(name, value)`. `name` is one of:
- a node: its across unit, so V, degC, rad/s, or A on a magnetic node;
- a device with one state branch: an inductor's current, a winding's current, a saturable
  core's flux, a machine's speed state;
- `"i(dev)"` / `"v(node)"` spelled as a probe, which is accepted as an alias.

Validation:
- `value` must be finite and > 0.
- A device without a state branch is refused by name ("R1 has no state; set the nominal on
  its nodes").
- A second call replaces the first.

YAML takes `nominal:` on a node entry or a device entry. `Circuit.nominal_of(name)` returns
the declared value or `None`. `value_hash` folds nominals in only when at least one is
declared, so the hash of every existing circuit is unchanged.

**Default: explicit only.** A default derived from sources, ICs and ratings would change
every pinned reading the day it lands. It would also tie the engine's tolerances to a
heuristic the user never sees, and a wrong guess is a tolerance 1000× too loose on a node the
heuristic misjudged (a gate node beside a bus). `pulsim.suggest_nominals(builder)` (new
module `pulsim/nominals.py`) returns a dict `{name: (value, reason)}`. Its reasoning:
- a node takes the largest source magnitude reaching it through closed paths, or its declared
  IC;
- a branch takes the source over the smallest series impedance, or the device rating where a
  datasheet part gives one;
- a thermal node takes the ambient plus the declared rating.

The user applies it with `for k, (v, _) in s.items(): b.set_nominal(k, v)`. Whether to make
derived nominals a default is a later decision. The battery is the evidence it would need.

**Through nominal of a node (residual rows).** A KCL row's scale ρ is a current, and it
cannot be inferred from the node's voltage nominal without an impedance. The 2L/h trap shows
how far off that inference can be. ρ is therefore taken, in order, from:
1. the largest declared nominal among the branch currents incident on that node;
2. if none is declared, ν_v × 1 S, which is today's implied ratio (a 1e-9 V tolerance
   corresponds to 1e-9 A).

`set_nominal(node, v, through=i)` overrides it.

**Phase 2 decisions (2026-12-28, where the text above is silent).**
- Storage: `CircuitBuilder` keeps the declarations by canonical name (node or device),
  so a renumbering (winding, saturable core) carries them; `ir::Circuit` lowers them once,
  lazily, with its other tables. Spellings: `"out"`, `"L1"`, `"v(out)"`, `"i(L1)"`; a bare
  name that is both a node and a device is refused (spell it), ground is refused,
  `through=` on a device is refused.
- YAML: not on node / device entries (netlist nodes are implicit and a nominal may be
  spelled `v()` / `i()`). The IR document takes a top-level `nominals:` list of
  `{node | device, value, through}`; the netlist format takes `circuit.nominals:`, a map
  name -> magnitude (no `through`).
- ρ of a branch's own row (a voltage equation; the rule above covers KCL rows only): the
  larger ν_v of its two pins, 1 if both are ground. Revisit when phase 4/5 consumes it.
- `NominalView` is a member of `SimulationOptions`, `TrBdf2Options` and the dsed adapter,
  but `simulate()` does not fill it in phase 2 (nothing reads it; filling it would be work
  per run for no effect). The phase that first consumes it fills it from
  `Circuit::nominal()` / `row_nominal()`.
- `suggest_nominals`: a "network" is the nodes joined by branches other than through
  ground; the node rule takes the largest voltage-like source level (thermal and mechanical
  sources in their own unit) or a larger capacitor IC; the branch rule takes that level over
  the summed resistance of the network (N4: the smallest one put ESR-limited currents
  185x-4000x high), or the largest current source; none in a network where a diode or
  switch charges a capacitor (no static estimate: a rectifier read 0.12 A for a 4.8 kA
  peak); a node with no across source takes I x the summed resistance. No device rating
  is read (no kind carries one), so the thermal "ambient plus rating" rule reduces to the
  ambient source. Keys are spelled `v()` / `i()`, so applying them is never ambiguous.
- Battery (§4) as built: halfwave, bridge 1e4 Ω, a buck with a level-1 MOSFET, a thermal
  RC; 120 cells. The flyback with a nA clamp is not built (the 244-reject clamp case is
  phase 3's own pinning test). The MOSFET has no body diode (its fixed 1e3 S does not
  scale) and the buck is graded against pwl (dsed refuses level-1 MOSFETs). The thermal RC
  is driven by a VCCS from a PWM source (a loss port's electrical side does not scale).
  pwl runs at dt 1e-6 / 1e-5 / 1e-7 (its invariance does not depend on dt). Counts pass
  within max(5 %, 2). A "forbids" warning at a level is a failure.
- Measured on today's build (63 of 120 cells fail, pinned as `xfail(strict=False)`; a 64th,
  thermal RC on trbdf2 at kz = 1e6 / kv = 1e4, takes 0 or 52 rejects by round-off on the fuzz
  seeds and is pinned too):
  refusals at kz = 1e6 on the bridge, all four engines; trbdf2 halfwave 1081..2647 steps
  and 46..188 rejects (base 2045 / 112); esdirk43 20..140 rejects (base 62); dsed rows
  10 062..10 422 (halfwave), 3 900..9 898 (bridge), 441 vs 2 668 (thermal RC at
  kv = 1e-6); per-unit value drift: pwl up to 5.6e-4, trbdf2 2.0e-5, esdirk43 1.1e-3, all
  on the level-1 MOSFET buck; trbdf2 / esdirk43 warn
  "held diode ... forbids" on the bridge at kz = 1e-3 and kv = 1e4. The halfwave µV loss
  shift (+1.4e-4 absolute on trbdf2) is inside the §4 band (2x its 1.0e-4 distance to dsed),
  so that cell fails on its counts only. The pwl 10 MV warning of §3.1 does not appear at
  the battery's kv = 1e4.
- Correction (N4, review of 6844e6f66): the pwl buck drift is NOT Newton (with
  `tol_newton_dx=1e-13` it grows, +3.4e-4 -> +6.0e-4). Measured at kz = 1, kv = 1 vs 1e4
  (`.scratch/n4/buck4-6.py`): same time grid, same switch rows, every stored state and the
  `p(D)` samples equal per unit to 1e-9, and the plain trapezoid of `p(D)` equal
  (0.3034919485 both); the drift is in the reading. `res.avg` / the loss summary read the
  stored right limits, and the run stores 100 of them at kv = 1 but 94 at kv = 1e4: the
  gate-edge right limits at t = 160, 420, 620, 720, 940, 960 us (the MOSFET turn-on, V(sw)
  -0.70 -> 7.87 V per unit) are not taken at kv = 1e4. Whether a right limit is taken is
  decided by a band that does not scale with the voltage level, so the cell belongs to
  phase 6.3 (restart floors R1-R7, right-limit tests E18-E22), not phase 5. The exact line
  that decides it is not located yet (phase 6.3's first item).

### 5.2 Where the scale vector lives

`ir::Circuit` stores two vectors in the lowered tables, beside `unit`: `nominal` (one per MNA
unknown, size `state_size`) and `row_nominal` (one per residual row). Both are empty when
nothing is declared. Each one, once declared, is filled with ones except the declared entries
(plus the ρ rule above). Engines receive a `NominalView { std::span<const Real> nu, rho; }`
through `SimulationOptions` / `TrBdf2Options` and the dsed builder adapter. An empty view is
the undeclared path.

**Bit-identity argument.** Every consumer has one of two forms. (a) Multiplying an existing
literal by ν: this is exact when ν = 1.0, since IEEE `x·1.0 == x`, so even a filled vector of
ones changes nothing. (b) Branching on `nu.empty()`: this keeps the old expression verbatim.
Form (b) is required wherever the code today pools a max over unknowns (`max|x|`, `vscale`).
There a per-variable version is a different expression, not a multiplication by one. Form (a)
is allowed only where the cost gate shows the extra load inside the control's spread.
Otherwise use (b) with the per-variable branch out of line (`PULSIM_STEP_DRIVER`).

### 5.3 How each engine consumes it

- **Local error (T1–T8, N12, D1–D3).** `est_sc_k = atol·ν_k + rtol·max|y_k|`. This is the
  existing `q_atol` pattern (T2) extended to every state.
- **Linear solver (L1–L5, L9, L11).** The factorization keeps J as is. The pivot test becomes
  `|pivot| < 1e-14 · ρ_r/ν_c`, i.e. the test on D_ρ⁻¹·J·D_ν, applied to the pivot's row and
  column. The weak-conductance thresholds become `1e-6 · ρ/ν` of the island's nodes. Pivot
  *choice* is unchanged, so the factors are bit-identical whenever no pivot is near the
  threshold.
- **Newton (N1–N6, N10, N11).** The tests are `|dx_k| < tol_dx·ν_k` and
  `|r_r| < tol_res·ρ_r`. They stay **absolute per unknown**: a fixed scale, never relative to
  the iterate. The relative-dx trap does not recur, because ν is a constant the user chose.
  Opt-in per call site through `NewtonScaling` on the solve's config: pwl transient step,
  trbdf2 stage, consistent restart (N13–N17, phase 6). The DC cascade (N9, L6–L8) is
  **excluded**. It keeps its absolute 1e-9 test even with nominals declared. A floor keeps a
  tightened test reachable: `tol·ν_k` is never below `4·eps·max(|x_k|, ν_k)` (the existing
  round-off acceptance N4/N5, applied per unknown).
  N5 (2026-12-29, first slice, fixed engine only): the test is `|dx_k| < tol_dx·min(max(1, ν_k),
  10·max(1, ‖x‖∞))`, an alternative to the absolute test (never tighter, so the floor is moot),
  `rel = tol_dx` as above. The accepted error is at most `|dx|·q/(1−q)` for a contraction rate
  q: N4 measured q ≈ 0.54 (16 iterations from 2.7e-5 to 1.44e-9 V) on the six-step drive, so
  ≤ 1.2·tol·ν = 4.7e-7 V on a 400 V node (1.2e-9 of it). The 10·‖x‖∞ cap is the answer to a
  nominal declared far too large: the residual tests alone did not hold a floating island's
  common mode (4e8 on 400 V nodes moved its peak 515 → 409 V without the cap).
- **Bands (E*, R*, D4–D11).** The literal `1` in `1e-8·(1 + |s|)` becomes ν_k of that state.
  The `1` in `g_off/g_on·(1 + …)` becomes ν_v of the device's anode. `CircuitScale` gains
  per-port vectors `vscale_p`, `iscale_p`, used in place of the global pair when given. The
  1 V / 1e-12 A floors become `ν_v` / `ν_i` of the port.
- **Readers and warnings (P*, O4, R8, D12).** These read ν from the result, which carries the
  vector (§5.4). This is a new module `pulsim/_scale.py`, called from the readers' existing
  helper functions. Any reader at its bytecode ceiling gets the call through a helper that
  replaces an existing literal, so the bytecode count does not grow.

### 5.4 Units on results

The units live in C++ (`ir/units.hpp`, bound as `_pulsim.probe_unit` / `_pulsim.state_units`).
`SimulationResult` gains `state_units` and `unit(probe) -> str`. Decided in phase 1: both are
computed when read, from the run's circuit (`res._builder`, set on every engine's result),
not stored by the kernel. The kernel fills no state names to sit beside; the dsed result is
assembled in Python; and a read-time table costs nothing per run or per step and adds no
`simulate()` bytecode. `state_nominals` follows the same rule in phase 2. `unit(probe)`:
- `v(node)` and `v(a,b)` take the node's domain unit; across two domains the call raises.
- `i(dev)` takes the through unit of the device's domain:
  - electrical: A;
  - thermal: W (a heat flow);
  - mechanical rotational: N·m;
  - magnetic: V, the flux rate, as the magnetic pins already state.
- `p(dev)`: W.
- A state branch name takes its state unit.
- A probe expression of several readings raises `ValueError` naming it. Products of units are
  not computed (non-goal).

Decided after the phase-1 review (2026-12-28), on the owner's rule **a wrong unit is worse than
none**:
- The through unit follows the node's across unit, not only its domain (`through_of` in
  `ir/units.hpp`): `V`→`A`, `degC`→`W`, `rad/s`→`N·m`, MMF `A`→`V`, `rad`→`rad/s` (a PMSM's 1 F
  angle capacitor carries the speed), `V*s`→`V` (an induction machine's rotor flux nodes, typed
  `V*s` at the source; their 1 F capacitors carry dψ/dt). Anything else reads the unknown
  marker `?`, never a default `V` / `A`; an external device with internal unknowns reads `?`
  on its branches; `scope` then prints no unit.
- A DC machine's speed / angle node (`add_dc_machine`, recorded as a composite) reads `rad/s` /
  `rad`: unit only, the node keeps its domain (no new refusal, no hash change). A node of plain
  primitives cannot be told from an electrical one: it reads electrical units unless declared,
  and `docs/known-limitations.md` (Node domains) says so. A stated non-electrical unit spreads along
  generic devices to undecided nodes (two stated units in one group: `?`); a device between two
  nodes of different units reads `?`.
- **Deviation from the spec text** ("`p(dev)` W"): `p(dev)` reads `W` only for a power pair
  (V·A, MMF·flux rate, speed·torque) and the product otherwise. A thermal element's `p(Rjc)` is
  ΔT·Q (46.08 on the review's circuit): not a power, so it reads `degC*W` in `res.unit` and in
  the loss summary alike — one answer everywhere (owner, 2026-12-28).
- Loss-summary units come from one `_pulsim.branch_units(builder)` call per summary and a map
  cached per (kind, units, numeric keys), so the per-call cost stays within 2 %.

Then:
- `res.avg` / `rms` / `integral` keep returning floats. `res.unit("integral:…")` is not added;
  the docs state that an integral's unit is unit·s.
- `device_loss_summary` entries gain `"units": {"P_avg": "W", "E_on": "J", "i_rms": "A",
  …}`. This is built in `pulsim/_units.py`, and the summary function gets one call that
  replaces an existing dict literal (the ratchet is checked in phase 1).
- `commutation_events` / `reinit_records` members gain a `units` map (member name to unit, the
  shape of the loss summary's map) over their value members.
- The scope and the AI guide label from `res.unit`. The AI guide stays within 32 KiB: the
  line is swapped, not added.

### 5.5 Migration

Nothing breaks. A user with a mixed-scale circuit adds `set_nominal` calls, or applies
`suggest_nominals`. The docs gain a "Scaling and units" page: what a nominal does, the
per-unit invariance claim, and how to read `res.unit`. The tolerance pages say `atol` is
"per unit of nominal" when nominals are declared and "absolute" otherwise. Snapshots
(`SolverSnapshot`) carry the nominal vector. A snapshot without one, from before this change,
resumes on the undeclared path.

## 6. Left out, on purpose

- **The DC cascade's Newton test, gmin and homotopy (N9, L6–L8).** The absolute `dx` is
  load-bearing (trap 1).
- **Levenberg-Marquardt (N7, N8).** It is opt-in, aborts on 8 references, and changes nothing
  for users at defaults.
- **Time scaling.** The time epsilons are relative to t and h already.
- **Unit arithmetic and conversion (`displayUnit` beyond a label).**
- **Derived nominals as a default.** A later decision, with the battery as its evidence.
- **Round-off at large common-mode voltages.** That needs differential (branch-voltage)
  unknowns, which is a separate change.

## 7. Risks

| risk | where | mitigation |
|---|---|---|
| A declared nominal loosens a test that guarded a spurious root or a commutation | Newton (phase 5), bands (phase 6) | Opt-in per call site. The battery plus the reference set run with "honest" nominals (from `suggest_nominals`) on all 114 × 4 cells, and every reading that moves is graded against dsed before landing (value oracle). |
| Tightening on a nA node demands more than the device law's smoothness (1e-12) | Newton | `4·eps·max(|x|,ν)` floor; the device × range matrix (nA..kA) in the phase-5 brief. |
| Cost of the extra loads per step on the undeclared path | trbdf2 LTE, LU pivot | Form (b) branches hoisted out of the step loop; LTO cost gate with a control copy. |
| Commutation decisions flip at round-off when bands change | phase 6 | Fuzz seeds 0..60 at 1e-12 before landing; `strict=False` where round-off decides. |
| A pivot threshold relative to ρ/ν accepts a matrix that is truly singular | phase 4 | The test keeps the absolute 1e-14 on the scaled matrix, not a looser one. A structurally singular matrix is still caught by the symbolic pass. |
| Python ratchets | phase 1, phase 7 | New logic only in new modules, wired through existing helpers. Bytecode counts are checked in each phase. |

## 8. Open questions (mine to decide, recorded)

- Should `res.unit` live on `SimulationResult` only, or also on `Circuit`? Decision: on
  `SimulationResult`, plus `Circuit.unit_of`, which exists; no third place.
- Should the magnetic through unit be "V" or "Wb/s"? Decision: "V", as the device docs state.

## 9. What this design did not check

- The trbdf2 interior, the pwl event code and the dsed scheduler were grep-covered, not read
  whole. Helpers (`signal_scale_`, `exact_step_error`, `recover_from_b_scale`, `rl_loc.lo`)
  were not opened.
- The dsed refusal at kz = 1e6 was not traced to its band.
- The 10 MV pwl warning was not traced to E2 or P2.
- No switch-driven converter was scaled; the battery adds one.
- The nanoampere clamp case (244 rejects) was not rebuilt.
